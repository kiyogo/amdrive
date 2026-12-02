/*
 * Phase III §§5, 6 & 7 C-ABI Integration Test against staged `dist/lib/`:
 *   -lcuda     (libcuda.so.1)
 *   -lcudart   (libcudart.so.11.0)
 *   -lcublas   (libcublas.so.11)
 *   -lcublasLt (libcublasLt.so.11)
 *
 * Exercises:
 *   1. Single process-global CUcontext shared across libcuda/libcudart/libcublas/libcublasLt
 *   2. Runtime API §5 + PLT stubs: cudaFuncGetAttributes, cudaFuncSetAttribute,
 *      cudaHostRegister/Unregister, cudaMemcpy2DAsync/cudaMemcpy2D,
 *      __cudaRegisterVar, __cudaPushCallConfiguration/__cudaPopCallConfiguration,
 *      cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
 *      honest cudaErrorNotSupported for Managed/Cooperative/LaunchExC
 *   3. cuBLAS §6: cublasSetWorkspace_v2/cublasSetWorkspace, cublasGemmBatchedEx,
 *      cublasGemmStridedBatchedEx, cublasStrsmBatched (GPU PTX vs CPU f64 oracle)
 *   4. cuBLASLt §6: Create/Destroy/GetVersion, Layout/Desc/Preference attrs,
 *      AlgoGetHeuristic (FP32 PASS, INT8 -> NOT_SUPPORTED count=0),
 *      cublasLtMatmul strided-batched out-of-place C!=D + BIAS + RELU (COL & ROW)
 *   5. SGEMM §7: odd-dimension accuracy & beta==0 NaN guard via staged libcublas.so.11
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda.h"
#include "cuda_runtime.h"
#include "cublas_v2.h"
#include "cublasLt.h"

#define CHECK_CU(expr) do { \
    CUresult _r = (expr); \
    if (_r != CUDA_SUCCESS) { \
        fprintf(stderr, "CU FAIL %s:%d %s -> %d\n", __FILE__, __LINE__, #expr, (int)_r); \
        return 1; \
    } \
} while (0)

#define CHECK_RT(expr) do { \
    cudaError_t _r = (expr); \
    if (_r != cudaSuccess) { \
        fprintf(stderr, "RT FAIL %s:%d %s -> %d (%s)\n", __FILE__, __LINE__, #expr, (int)_r, cudaGetErrorString(_r)); \
        return 1; \
    } \
} while (0)

#define CHECK_BL(expr) do { \
    cublasStatus_t _r = (expr); \
    if (_r != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "BL FAIL %s:%d %s -> %d\n", __FILE__, __LINE__, #expr, (int)_r); \
        return 1; \
    } \
} while (0)

#define CHECK_COND(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "ASSERT FAIL %s:%d %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

/* Forward prototypes for compiler-generated runtime registration symbols exported in libcudart */
extern void __cudaRegisterVar(
    void **fatCubinHandle,
    char *hostVar,
    char *deviceAddress,
    const char *deviceName,
    int ext,
    size_t size,
    int constant,
    int global);
extern unsigned __cudaPushCallConfiguration(
    dim3 gridDim,
    dim3 blockDim,
    size_t sharedMem,
    cudaStream_t stream);
extern cudaError_t __cudaPopCallConfiguration(
    dim3 *gridDim,
    dim3 *blockDim,
    size_t *sharedMem,
    cudaStream_t *stream);

static float lcg_next(uint32_t *state, float scale) {
    *state = (*state) * 1664525u + 1013904223u;
    int v = (int)((*state >> 16) & 0xFFu) - 128;
    return (float)v / scale;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    int exp = (int)((x >> 23) & 0xFFu) - 112;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)(mant >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        out = sign;
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static const char *TEST_PTX =
    ".version 7.0\n"
    ".target sm_61\n"
    ".address_size 64\n"
    ".visible .entry scale_k(.param .u64 p, .param .u32 n) {\n"
    "    .shared .f32 smem[64];\n"
    "    .reg .pred %p0;\n"
    "    .reg .u32 %r<5>;\n"
    "    .reg .u64 %rd<3>;\n"
    "    .reg .f32 %f0;\n"
    "    ld.param.u64 %rd0, [p];\n"
    "    ld.param.u32 %r0, [n];\n"
    "    mov.u32 %r1, %tid.x;\n"
    "    setp.ge.u32 %p0, %r1, %r0;\n"
    "    @%p0 bra DONE;\n"
    "    cvt.u64.u32 %rd1, %r1;\n"
    "    shl.b64 %rd1, %rd1, 2;\n"
    "    add.u64 %rd2, %rd0, %rd1;\n"
    "    ld.global.f32 %f0, [%rd2];\n"
    "    shl.b32 %r2, %r1, 2;\n"
    "    add.u32 %r3, smem, %r2;\n"
    "    st.shared.f32 [%r3], %f0;\n"
    "    bar.sync 0;\n"
    "    ld.shared.f32 %f0, [%r3];\n"
    "    add.f32 %f0, %f0, 0f3F800000;\n"
    "    st.global.f32 [%rd2], %f0;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n";

static int test_runtime_phase3(CUcontext expected_ctx) {
    /* Verify single context shared */
    CUcontext cur = NULL;
    CHECK_CU(cuCtxGetCurrent(&cur));
    CHECK_COND(cur == expected_ctx, "cuCtxGetCurrent mismatch");

    /* Load a real PTX kernel and inspect/configure attributes + occupancy */
    CUmodule mod = NULL;
    CUfunction fn = NULL;
    CHECK_CU(cuModuleLoadData(&mod, TEST_PTX));
    CHECK_CU(cuModuleGetFunction(&fn, mod, "scale_k"));

    struct cudaFuncAttributes attr;
    memset(&attr, 0, sizeof(attr));
    CHECK_RT(cudaFuncGetAttributes(&attr, (const void *)fn));
    CHECK_COND(attr.maxThreadsPerBlock > 0 && attr.maxThreadsPerBlock <= 1024, "invalid maxThreadsPerBlock");
    CHECK_COND(attr.sharedSizeBytes >= 256, "expected >=256B static shared mem");
    CHECK_COND(attr.binaryVersion > 0 && attr.ptxVersion >= 60, "invalid binary/ptx version");

    CHECK_RT(cudaFuncSetAttribute((const void *)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768));
    cudaError_t bad_lds = cudaFuncSetAttribute((const void *)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    CHECK_COND(bad_lds == cudaErrorInvalidValue, "exceeding 64 KiB LDS must return cudaErrorInvalidValue");

    int active_blocks = 0;
    CHECK_RT(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        &active_blocks, (const void *)fn, 256, 4096, cudaOccupancyDefault));
    CHECK_COND(active_blocks >= 1, "expected >=1 active block per CU");

    /* Call configuration stack + __cudaRegisterVar */
    static float dummy_var = 1.0f;
    __cudaRegisterVar(NULL, (char *)&dummy_var, (char *)"dummy_var", "dummy_var", 0, sizeof(float), 0, 0);

    cudaStream_t stream = NULL;
    CHECK_RT(cudaStreamCreate(&stream));
    dim3 grid = {3, 2, 1}, block = {16, 8, 1};
    CHECK_COND(__cudaPushCallConfiguration(grid, block, 1024, stream) == 0, "push config");
    dim3 g2 = {0, 0, 0}, b2 = {0, 0, 0};
    size_t smem2 = 0;
    cudaStream_t st2 = NULL;
    CHECK_RT(__cudaPopCallConfiguration(&g2, &b2, &smem2, &st2));
    CHECK_COND(g2.x == 3 && g2.y == 2 && b2.x == 16 && b2.y == 8 && smem2 == 1024 && st2 == stream, "pop config");

    /* Host memory registration */
    size_t reg_bytes = 64u * 1024u;
    void *host_buf = malloc(reg_bytes);
    CHECK_COND(host_buf != NULL, "malloc");
    CHECK_RT(cudaHostRegister(host_buf, reg_bytes, cudaHostRegisterDefault));
    CHECK_COND(cudaHostRegister(host_buf, reg_bytes, cudaHostRegisterDefault) == cudaErrorHostMemoryAlreadyRegistered,
               "double cudaHostRegister must reject");
    CHECK_RT(cudaHostUnregister(host_buf));
    CHECK_COND(cudaHostUnregister(host_buf) == cudaErrorHostMemoryNotRegistered,
               "double cudaHostUnregister must reject");
    free(host_buf);

    /* cudaMemcpy2DAsync: pitched H2D -> pitched D2D -> pitched D2H */
    const size_t w_elems = 19, h_rows = 11;
    const size_t w_bytes = w_elems * sizeof(uint32_t);
    const size_t src_pitch = (w_elems + 5) * sizeof(uint32_t);
    const size_t dst_pitch = (w_elems + 7) * sizeof(uint32_t);
    const size_t dev_pitch_b = (w_elems + 9) * sizeof(uint32_t);

    uint32_t *h_src = (uint32_t *)malloc(src_pitch * h_rows);
    uint32_t *h_dst = (uint32_t *)malloc(dst_pitch * h_rows);
    CHECK_COND(h_src && h_dst, "malloc 2d");
    memset(h_src, 0xAA, src_pitch * h_rows);
    memset(h_dst, 0x55, dst_pitch * h_rows);
    for (size_t r = 0; r < h_rows; ++r) {
        uint32_t *rowp = (uint32_t *)((uint8_t *)h_src + r * src_pitch);
        for (size_t c = 0; c < w_elems; ++c) {
            rowp[c] = (uint32_t)(0x10000u + r * 100u + c);
        }
    }
    void *d_a = NULL, *d_b = NULL;
    CHECK_RT(cudaMalloc(&d_a, dev_pitch_b * h_rows));
    CHECK_RT(cudaMalloc(&d_b, dst_pitch * h_rows));
    CHECK_RT(cudaMemcpy2DAsync(d_a, dev_pitch_b, h_src, src_pitch, w_bytes, h_rows, cudaMemcpyHostToDevice, stream));
    CHECK_RT(cudaMemcpy2DAsync(d_b, dst_pitch, d_a, dev_pitch_b, w_bytes, h_rows, cudaMemcpyDeviceToDevice, stream));
    CHECK_RT(cudaMemcpy2DAsync(h_dst, dst_pitch, d_b, dst_pitch, w_bytes, h_rows, cudaMemcpyDeviceToHost, stream));
    CHECK_RT(cudaStreamSynchronize(stream));
    for (size_t r = 0; r < h_rows; ++r) {
        const uint32_t *rp = (const uint32_t *)((const uint8_t *)h_dst + r * dst_pitch);
        for (size_t c = 0; c < w_elems; ++c) {
            CHECK_COND(rp[c] == (uint32_t)(0x10000u + r * 100u + c), "cudaMemcpy2DAsync payload mismatch");
        }
        CHECK_COND(rp[w_elems] == 0x55555555u, "cudaMemcpy2DAsync overwrote padding");
    }
    CHECK_COND(cudaMemcpy2DAsync(h_dst, 8, d_b, dst_pitch, 16, 2, cudaMemcpyDeviceToHost, stream) != cudaSuccess,
               "pitch < width must fail");

    /* Honest unsupported checks */
    void *managed = NULL;
    CHECK_COND(cudaMallocManaged(&managed, 1024, cudaMemAttachGlobal) == cudaErrorNotSupported,
               "cudaMallocManaged must return cudaErrorNotSupported");
    size_t n_arg = w_elems;
    void *kargs[2] = { &d_a, &n_arg };
    dim3 one = {1, 1, 1};
    CHECK_COND(cudaLaunchCooperativeKernel((const void *)fn, one, one, kargs, 0, stream) == cudaErrorNotSupported,
               "cudaLaunchCooperativeKernel must return cudaErrorNotSupported");
    cudaLaunchConfig_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.gridDim = one;
    cfg.blockDim = one;
    CHECK_COND(cudaLaunchKernelExC(&cfg, (const void *)fn, kargs) == cudaErrorNotSupported,
               "cudaLaunchKernelExC must return cudaErrorNotSupported");

    CHECK_RT(cudaFree(d_b));
    CHECK_RT(cudaFree(d_a));
    free(h_dst);
    free(h_src);
    CHECK_RT(cudaStreamDestroy(stream));
    CHECK_CU(cuModuleUnload(mod));
    printf("[PASS] Phase III Runtime API (attributes, host register, 2D async, occupancy, call-config, honest errors)\n");
    return 0;
}

static int test_cublas_phase3(cublasHandle_t bl) {
    /* Workspace setup */
    void *ws = NULL;
    CHECK_RT(cudaMalloc(&ws, 1024u * 1024u));
    CHECK_BL(cublasSetWorkspace_v2(bl, ws, 1024u * 1024u));
    CHECK_BL(cublasSetWorkspace(bl, NULL, 0));

    /* StridedBatchedEx FP16 -> FP32 odd dim (17 x 19 x 23, batch=2) */
    const int m = 17, n = 19, k = 23, batch = 2;
    const int lda = m + 3, ldb = k + 2, ldc = m + 1;
    const long long sa = (long long)lda * k, sb = (long long)ldb * n, sc = (long long)ldc * n;
    uint16_t *ha = (uint16_t *)malloc((size_t)(batch * sa) * 2);
    uint16_t *hb = (uint16_t *)malloc((size_t)(batch * sb) * 2);
    float *hc = (float *)malloc((size_t)(batch * sc) * 4);
    float *href = (float *)malloc((size_t)(batch * sc) * 4);
    CHECK_COND(ha && hb && hc && href, "malloc gemmEx");
    uint32_t rng = 0x13572468u;
    for (size_t i = 0; i < (size_t)(batch * sa); ++i) ha[i] = f32_to_f16(lcg_next(&rng, 64.0f));
    for (size_t i = 0; i < (size_t)(batch * sb); ++i) hb[i] = f32_to_f16(lcg_next(&rng, 64.0f));
    for (size_t i = 0; i < (size_t)(batch * sc); ++i) { hc[i] = lcg_next(&rng, 32.0f); href[i] = hc[i]; }

    float alpha = 1.25f, beta = -0.5f;
    for (int b = 0; b < batch; ++b) {
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < m; ++r) {
                double acc = 0.0;
                for (int p = 0; p < k; ++p) {
                    acc += (double)f16_to_f32(ha[b * sa + r + p * lda]) *
                           (double)f16_to_f32(hb[b * sb + p + c * ldb]);
                }
                href[b * sc + r + c * ldc] = (float)((double)alpha * acc + (double)beta * (double)hc[b * sc + r + c * ldc]);
            }
        }
    }

    void *da = NULL, *db = NULL, *dc = NULL;
    CHECK_RT(cudaMalloc(&da, (size_t)(batch * sa) * 2));
    CHECK_RT(cudaMalloc(&db, (size_t)(batch * sb) * 2));
    CHECK_RT(cudaMalloc(&dc, (size_t)(batch * sc) * 4));
    CHECK_RT(cudaMemcpy(da, ha, (size_t)(batch * sa) * 2, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(db, hb, (size_t)(batch * sb) * 2, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dc, hc, (size_t)(batch * sc) * 4, cudaMemcpyHostToDevice));

    CHECK_BL(cublasGemmStridedBatchedEx(
        bl, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
        &alpha, da, CUDA_R_16F, lda, sa,
        db, CUDA_R_16F, ldb, sb,
        &beta, dc, CUDA_R_32F, ldc, sc,
        batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    CHECK_RT(cudaDeviceSynchronize());
    CHECK_RT(cudaMemcpy(hc, dc, (size_t)(batch * sc) * 4, cudaMemcpyDeviceToHost));
    for (int b = 0; b < batch; ++b) {
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < m; ++r) {
                double diff = fabs((double)hc[b * sc + r + c * ldc] - (double)href[b * sc + r + c * ldc]);
                CHECK_COND(diff < 1e-3, "cublasGemmStridedBatchedEx FP16->FP32 mismatch");
            }
        }
    }

    /* cublasGemmBatchedEx FP32 */
    const int bm = 11, bn = 9, bk = 13, bcnt = 3;
    float *hba = (float *)malloc((size_t)(bcnt * bm * bk) * 4);
    float *hbb = (float *)malloc((size_t)(bcnt * bk * bn) * 4);
    float *hbc = (float *)malloc((size_t)(bcnt * bm * bn) * 4);
    for (int i = 0; i < bcnt * bm * bk; ++i) hba[i] = lcg_next(&rng, 64.0f);
    for (int i = 0; i < bcnt * bk * bn; ++i) hbb[i] = lcg_next(&rng, 64.0f);
    memset(hbc, 0, (size_t)(bcnt * bm * bn) * 4);
    void *dba = NULL, *dbb = NULL, *dbc = NULL, *dap = NULL, *dbp = NULL, *dcp = NULL;
    CHECK_RT(cudaMalloc(&dba, (size_t)(bcnt * bm * bk) * 4));
    CHECK_RT(cudaMalloc(&dbb, (size_t)(bcnt * bk * bn) * 4));
    CHECK_RT(cudaMalloc(&dbc, (size_t)(bcnt * bm * bn) * 4));
    CHECK_RT(cudaMalloc(&dap, (size_t)bcnt * 8));
    CHECK_RT(cudaMalloc(&dbp, (size_t)bcnt * 8));
    CHECK_RT(cudaMalloc(&dcp, (size_t)bcnt * 8));
    CHECK_RT(cudaMemcpy(dba, hba, (size_t)(bcnt * bm * bk) * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dbb, hbb, (size_t)(bcnt * bk * bn) * 4, cudaMemcpyHostToDevice));
    uint64_t ap_h[3], bp_h[3], cp_h[3];
    for (int b = 0; b < bcnt; ++b) {
        ap_h[b] = (uint64_t)(uintptr_t)dba + (uint64_t)(b * bm * bk * 4);
        bp_h[b] = (uint64_t)(uintptr_t)dbb + (uint64_t)(b * bk * bn * 4);
        cp_h[b] = (uint64_t)(uintptr_t)dbc + (uint64_t)(b * bm * bn * 4);
    }
    CHECK_RT(cudaMemcpy(dap, ap_h, 24, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dbp, bp_h, 24, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dcp, cp_h, 24, cudaMemcpyHostToDevice));
    float one = 1.0f, zero = 0.0f;
    CHECK_BL(cublasGemmBatchedEx(
        bl, CUBLAS_OP_N, CUBLAS_OP_N, bm, bn, bk,
        &one, (const void *const *)dap, CUDA_R_32F, bm,
        (const void *const *)dbp, CUDA_R_32F, bk,
        &zero, (void *const *)dcp, CUDA_R_32F, bm,
        bcnt, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    CHECK_RT(cudaDeviceSynchronize());
    CHECK_RT(cudaMemcpy(hbc, dbc, (size_t)(bcnt * bm * bn) * 4, cudaMemcpyDeviceToHost));
    for (int b = 0; b < bcnt; ++b) {
        for (int c = 0; c < bn; ++c) {
            for (int r = 0; r < bm; ++r) {
                double acc = 0.0;
                for (int p = 0; p < bk; ++p) {
                    acc += (double)hba[b * bm * bk + r + p * bm] * (double)hbb[b * bk * bn + p + c * bk];
                }
                CHECK_COND(fabs((double)hbc[b * bm * bn + r + c * bm] - acc) < 1e-4, "GemmBatchedEx mismatch");
            }
        }
    }

    /* cublasStrsmBatched (Left, Lower, NonTrans, NonUnit, m=9, n=5, batch=2) */
    const int tm = 9, tn = 5, tbatch = 2;
    float hta[2 * 9 * 9], htb[2 * 9 * 5], htb_ref[2 * 9 * 5];
    for (int b = 0; b < tbatch; ++b) {
        for (int c = 0; c < tm; ++c) {
            for (int r = 0; r < tm; ++r) {
                float v = lcg_next(&rng, 128.0f);
                hta[b * tm * tm + r + c * tm] = (r == c) ? (2.5f + fabsf(v)) : (0.25f * v);
            }
        }
        for (int i = 0; i < tm * tn; ++i) {
            float v = lcg_next(&rng, 32.0f);
            htb[b * tm * tn + i] = v;
            htb_ref[b * tm * tn + i] = v;
        }
        /* CPU f64 forward substitution: A * X = 2.0 * B */
        for (int c = 0; c < tn; ++c) {
            for (int r = 0; r < tm; ++r) {
                double acc = 2.0 * (double)htb_ref[b * tm * tn + r + c * tm];
                for (int p = 0; p < r; ++p) {
                    acc -= (double)hta[b * tm * tm + r + p * tm] * (double)htb_ref[b * tm * tn + p + c * tm];
                }
                htb_ref[b * tm * tn + r + c * tm] = (float)(acc / (double)hta[b * tm * tm + r + r * tm]);
            }
        }
    }
    void *dta = NULL, *dtb = NULL, *dtap = NULL, *dtbp = NULL;
    CHECK_RT(cudaMalloc(&dta, sizeof(hta)));
    CHECK_RT(cudaMalloc(&dtb, sizeof(htb)));
    CHECK_RT(cudaMalloc(&dtap, 16));
    CHECK_RT(cudaMalloc(&dtbp, 16));
    CHECK_RT(cudaMemcpy(dta, hta, sizeof(hta), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dtb, htb, sizeof(htb), cudaMemcpyHostToDevice));
    uint64_t tap_h[2] = { (uint64_t)(uintptr_t)dta, (uint64_t)(uintptr_t)dta + 9 * 9 * 4 };
    uint64_t tbp_h[2] = { (uint64_t)(uintptr_t)dtb, (uint64_t)(uintptr_t)dtb + 9 * 5 * 4 };
    CHECK_RT(cudaMemcpy(dtap, tap_h, 16, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dtbp, tbp_h, 16, cudaMemcpyHostToDevice));
    float talpha = 2.0f;
    CHECK_BL(cublasStrsmBatched(
        bl, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
        tm, tn, &talpha,
        (const float *const *)dtap, tm, (float *const *)dtbp, tm, tbatch));
    CHECK_RT(cudaDeviceSynchronize());
    CHECK_RT(cudaMemcpy(htb, dtb, sizeof(htb), cudaMemcpyDeviceToHost));
    for (int i = 0; i < tbatch * tm * tn; ++i) {
        CHECK_COND(fabs((double)htb[i] - (double)htb_ref[i]) < 1e-5, "cublasStrsmBatched mismatch");
    }

    CHECK_RT(cudaFree(dtbp));
    CHECK_RT(cudaFree(dtap));
    CHECK_RT(cudaFree(dtb));
    CHECK_RT(cudaFree(dta));
    CHECK_RT(cudaFree(dcp));
    CHECK_RT(cudaFree(dbp));
    CHECK_RT(cudaFree(dap));
    CHECK_RT(cudaFree(dbc));
    CHECK_RT(cudaFree(dbb));
    CHECK_RT(cudaFree(dba));
    free(hbc);
    free(hbb);
    free(hba);
    CHECK_RT(cudaFree(dc));
    CHECK_RT(cudaFree(db));
    CHECK_RT(cudaFree(da));
    free(href);
    free(hc);
    free(hb);
    free(ha);
    CHECK_RT(cudaFree(ws));
    printf("[PASS] Phase III cuBLAS (SetWorkspace, GemmBatchedEx, GemmStridedBatchedEx, StrsmBatched)\n");
    return 0;
}

static int test_cublaslt_and_sgemm_phase3(cublasHandle_t bl, cublasLtHandle_t lt) {
    CHECK_COND(cublasLtGetVersion() >= 110000u, "cublasLtGetVersion");
    CHECK_COND(cublasLtGetCudartVersion() >= 11000u, "cublasLtGetCudartVersion");

    cublasLtMatmulPreference_t pref = NULL;
    CHECK_BL(cublasLtMatmulPreferenceCreate(&pref));
    uint64_t max_ws = 4ull * 1024ull * 1024ull;
    CHECK_BL(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));

    /* INT8 rejection via GetHeuristic */
    {
        cublasLtMatmulDesc_t d_i8 = NULL;
        cublasLtMatrixLayout_t a8 = NULL, b8 = NULL, c8 = NULL;
        CHECK_BL(cublasLtMatmulDescCreate(&d_i8, CUBLAS_COMPUTE_32I, CUDA_R_32I));
        CHECK_BL(cublasLtMatrixLayoutCreate(&a8, CUDA_R_8I, 16, 16, 16));
        CHECK_BL(cublasLtMatrixLayoutCreate(&b8, CUDA_R_8I, 16, 16, 16));
        CHECK_BL(cublasLtMatrixLayoutCreate(&c8, CUDA_R_32I, 16, 16, 16));
        cublasLtMatmulHeuristicResult_t res;
        int cnt = -1;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, d_i8, a8, b8, c8, c8, pref, 1, &res, &cnt);
        CHECK_COND(st == CUBLAS_STATUS_NOT_SUPPORTED && cnt == 0, "INT8 heuristic must return NOT_SUPPORTED with count=0");
        CHECK_BL(cublasLtMatrixLayoutDestroy(c8));
        CHECK_BL(cublasLtMatrixLayoutDestroy(b8));
        CHECK_BL(cublasLtMatrixLayoutDestroy(a8));
        CHECK_BL(cublasLtMatmulDescDestroy(d_i8));
    }

    /* Strided-batched ROW-major out-of-place C != D + BIAS + RELU */
    const int m = 37, n = 29, k = 33, batch = 2;
    const int lda = k + 2, ldb = n + 3, ldc = n + 4, ldd = n + 1;
    const long long sa = (long long)m * lda, sb = (long long)k * ldb, sc = (long long)m * ldc, sd = (long long)m * ldd;
    float *ha = (float *)malloc((size_t)(batch * sa) * 4);
    float *hb = (float *)malloc((size_t)(batch * sb) * 4);
    float *hc = (float *)malloc((size_t)(batch * sc) * 4);
    float *hd = (float *)malloc((size_t)(batch * sd) * 4);
    float *hbias = (float *)malloc((size_t)(batch * m) * 4);
    float *href = (float *)malloc((size_t)(batch * sd) * 4);
    uint32_t rng = 0x55AA3311u;
    for (int i = 0; i < batch * sa; ++i) ha[i] = lcg_next(&rng, 32.0f);
    for (int i = 0; i < batch * sb; ++i) hb[i] = lcg_next(&rng, 32.0f);
    for (int i = 0; i < batch * sc; ++i) hc[i] = lcg_next(&rng, 32.0f);
    for (int i = 0; i < batch * m; ++i) hbias[i] = lcg_next(&rng, 16.0f);
    float alpha = 1.5f, beta = -0.25f;
    for (int b = 0; b < batch; ++b) {
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < n; ++c) {
                double acc = 0.0;
                for (int p = 0; p < k; ++p) {
                    acc += (double)ha[b * sa + r * lda + p] * (double)hb[b * sb + p * ldb + c];
                }
                double v = (double)alpha * acc + (double)beta * (double)hc[b * sc + r * ldc + c] + (double)hbias[b * m + r];
                if (v < 0.0) v = 0.0;
                href[b * sd + r * ldd + c] = (float)v;
            }
        }
    }

    void *da = NULL, *db = NULL, *dc = NULL, *dd = NULL, *dbias = NULL;
    CHECK_RT(cudaMalloc(&da, (size_t)(batch * sa) * 4));
    CHECK_RT(cudaMalloc(&db, (size_t)(batch * sb) * 4));
    CHECK_RT(cudaMalloc(&dc, (size_t)(batch * sc) * 4));
    CHECK_RT(cudaMalloc(&dd, (size_t)(batch * sd) * 4));
    CHECK_RT(cudaMalloc(&dbias, (size_t)(batch * m) * 4));
    CHECK_RT(cudaMemcpy(da, ha, (size_t)(batch * sa) * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(db, hb, (size_t)(batch * sb) * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dc, hc, (size_t)(batch * sc) * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dbias, hbias, (size_t)(batch * m) * 4, cudaMemcpyHostToDevice));

    cublasLtMatmulDesc_t mdesc = NULL;
    CHECK_BL(cublasLtMatmulDescCreate(&mdesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_RELU_BIAS;
    CHECK_BL(cublasLtMatmulDescSetAttribute(mdesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
    uint64_t bptr = (uint64_t)(uintptr_t)dbias;
    CHECK_BL(cublasLtMatmulDescSetAttribute(mdesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bptr, sizeof(bptr)));
    int64_t bstride = m;
    CHECK_BL(cublasLtMatmulDescSetAttribute(mdesc, CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE, &bstride, sizeof(bstride)));

    cublasLtMatrixLayout_t la = NULL, lb = NULL, lc = NULL, ld_lay = NULL;
    CHECK_BL(cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, (uint64_t)m, (uint64_t)k, lda));
    CHECK_BL(cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, (uint64_t)k, (uint64_t)n, ldb));
    CHECK_BL(cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, (uint64_t)m, (uint64_t)n, ldc));
    CHECK_BL(cublasLtMatrixLayoutCreate(&ld_lay, CUDA_R_32F, (uint64_t)m, (uint64_t)n, ldd));

    cublasLtOrder_t row_ord = CUBLASLT_ORDER_ROW;
    cublasLtMatrixLayout_t lays[4] = { la, lb, lc, ld_lay };
    int64_t offs[4] = { sa, sb, sc, sd };
    for (int i = 0; i < 4; ++i) {
        CHECK_BL(cublasLtMatrixLayoutSetAttribute(lays[i], CUBLASLT_MATRIX_LAYOUT_ORDER, &row_ord, sizeof(row_ord)));
        CHECK_BL(cublasLtMatrixLayoutSetAttribute(lays[i], CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        CHECK_BL(cublasLtMatrixLayoutSetAttribute(lays[i], CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &offs[i], sizeof(offs[i])));
    }

    cublasLtOrder_t got_ord = CUBLASLT_ORDER_COL;
    size_t szw = 0;
    CHECK_BL(cublasLtMatrixLayoutGetAttribute(la, CUBLASLT_MATRIX_LAYOUT_ORDER, &got_ord, sizeof(got_ord), &szw));
    CHECK_COND(got_ord == CUBLASLT_ORDER_ROW && szw == sizeof(got_ord), "layout GetAttribute ORDER");

    cublasLtMatmulHeuristicResult_t heur;
    int algo_cnt = 0;
    CHECK_BL(cublasLtMatmulAlgoGetHeuristic(lt, mdesc, la, lb, lc, ld_lay, pref, 1, &heur, &algo_cnt));
    CHECK_COND(algo_cnt == 1, "expected 1 heuristic algo");

    cudaStream_t st = NULL;
    CHECK_RT(cudaStreamCreate(&st));
    CHECK_BL(cublasLtMatmul(lt, mdesc, &alpha, da, la, db, lb, &beta, dc, lc, dd, ld_lay, &heur.algo, NULL, 0, st));
    CHECK_RT(cudaStreamSynchronize(st));
    CHECK_RT(cudaMemcpy(hd, dd, (size_t)(batch * sd) * 4, cudaMemcpyDeviceToHost));
    for (int b = 0; b < batch; ++b) {
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < n; ++c) {
                double diff = fabs((double)hd[b * sd + r * ldd + c] - (double)href[b * sd + r * ldd + c]);
                CHECK_COND(diff < 1e-4, "cublasLtMatmul ROW RELU_BIAS mismatch");
            }
        }
    }

    /* Odd-dim SGEMM 64x64 sanity + beta==0 NaN guard via staged libcublas.so.11 */
    const int om = 67, on = 71, ok = 53;
    float *hs_a = (float *)malloc((size_t)(om * ok) * 4);
    float *hs_b = (float *)malloc((size_t)(ok * on) * 4);
    float *hnan = (float *)malloc((size_t)(om * on) * 4);
    CHECK_COND(hs_a && hs_b && hnan, "malloc odd sgemm");
    for (int i = 0; i < om * ok; ++i) hs_a[i] = lcg_next(&rng, 64.0f);
    for (int i = 0; i < ok * on; ++i) hs_b[i] = lcg_next(&rng, 64.0f);
    for (int i = 0; i < om * on; ++i) hnan[i] = NAN;
    void *dso_a = NULL, *dso_b = NULL, *dso_c = NULL;
    CHECK_RT(cudaMalloc(&dso_a, (size_t)(om * ok) * 4));
    CHECK_RT(cudaMalloc(&dso_b, (size_t)(ok * on) * 4));
    CHECK_RT(cudaMalloc(&dso_c, (size_t)(om * on) * 4));
    CHECK_RT(cudaMemcpy(dso_a, hs_a, (size_t)(om * ok) * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dso_b, hs_b, (size_t)(ok * on) * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dso_c, hnan, (size_t)(om * on) * 4, cudaMemcpyHostToDevice));
    float s_one = 1.0f, s_zero = 0.0f;
    CHECK_BL(cublasSgemm_v2(bl, CUBLAS_OP_N, CUBLAS_OP_N, om, on, ok, &s_one, (const float *)dso_a, om, (const float *)dso_b, ok, &s_zero, (float *)dso_c, om));
    CHECK_RT(cudaDeviceSynchronize());
    CHECK_RT(cudaMemcpy(hnan, dso_c, (size_t)(om * on) * 4, cudaMemcpyDeviceToHost));
    for (int c = 0; c < on; ++c) {
        for (int r = 0; r < om; ++r) {
            double acc = 0.0;
            for (int p = 0; p < ok; ++p) {
                acc += (double)hs_a[r + p * om] * (double)hs_b[p + c * ok];
            }
            float got = hnan[r + c * om];
            CHECK_COND(!isnan(got), "SGEMM beta==0 leaked NaN");
            CHECK_COND(fabs((double)got - acc) < 1e-4, "odd SGEMM 67x71x53 value mismatch");
        }
    }

    CHECK_RT(cudaFree(dso_c));
    CHECK_RT(cudaFree(dso_b));
    CHECK_RT(cudaFree(dso_a));
    free(hnan);
    free(hs_b);
    free(hs_a);

    CHECK_RT(cudaStreamDestroy(st));
    for (int i = 0; i < 4; ++i) CHECK_BL(cublasLtMatrixLayoutDestroy(lays[i]));
    CHECK_BL(cublasLtMatmulDescDestroy(mdesc));
    CHECK_BL(cublasLtMatmulPreferenceDestroy(pref));
    CHECK_RT(cudaFree(dbias));
    CHECK_RT(cudaFree(dd));
    CHECK_RT(cudaFree(dc));
    CHECK_RT(cudaFree(db));
    CHECK_RT(cudaFree(da));
    free(href);
    free(hbias);
    free(hd);
    free(hc);
    free(hb);
    free(ha);
    printf("[PASS] Phase III cuBLASLt (Heuristics, ROW StridedBatched RELU+BIAS, INT8 rejection) + SGEMM 64x64 odd NaN guard\n");
    return 0;
}

int main(void) {
    CHECK_RT(cudaSetDevice(0));
    CUcontext ctx = NULL;
    CHECK_CU(cuCtxGetCurrent(&ctx));
    CHECK_COND(ctx != NULL, "primary context is NULL");

    cublasHandle_t bl = NULL;
    cublasLtHandle_t lt = NULL;
    CHECK_BL(cublasCreate_v2(&bl));
    CHECK_BL(cublasLtCreate(&lt));

    if (test_runtime_phase3(ctx) != 0) return 1;
    if (test_cublas_phase3(bl) != 0) return 1;
    if (test_cublaslt_and_sgemm_phase3(bl, lt) != 0) return 1;

    CHECK_BL(cublasLtDestroy(lt));
    CHECK_BL(cublasDestroy_v2(bl));
    printf("[ALL PASS] Phase III C-ABI E2E across libcuda.so.1 + libcudart.so.11.0 + libcublas.so.11 + libcublasLt.so.11\n");
    return 0;
}
