/*
 * End-to-End LLaMA Transformer Decoder Layer Differential Test & Benchmark
 * executed on AMD Radeon RX 590 GME via amdrive standard CUDA libraries:
 *   - dist/lib/libcuda.so.1
 *   - dist/lib/libcudart.so.11.0
 *   - dist/lib/libcublas.so.11
 *
 * Layer architecture (matches ggml/llama.cpp F32 inference math):
 *   Dimensions: seq_len S = 64, d_model D = 256, n_heads H = 4, head_dim Dh = 64, d_ff F = 512
 *   1. X_norm1 = RMSNorm(X, W_norm1, eps=1e-5)               [PTX .shared LDS kernel]
 *   2. Q, K, V = X_norm1 * W_q, W_k, W_v                     [cublasSgemm_v2 LDS-tiled 16x16]
 *   3. Scores_h = (Q_h * K_h^T) * (1 / sqrt(Dh))             [cublasSgemmStridedBatched, 4 heads]
 *   4. Attn_h = Softmax_row(Scores_h)                        [PTX .shared LDS Softmax kernel]
 *   5. Ctx_h = Attn_h * V_h                                  [cublasSgemmStridedBatched, 4 heads]
 *   6. X1 = X + Ctx * W_o                                    [cublasSgemm_v2 + cublasSaxpy_v2]
 *   7. X_norm2 = RMSNorm(X1, W_norm2, eps=1e-5)              [PTX .shared LDS kernel]
 *   8. Gate = X_norm2 * W_gate, Up = X_norm2 * W_up          [cublasSgemm_v2]
 *   9. Hidden = SiLU(Gate) * Up                              [PTX SwiGLU kernel]
 *  10. Out = X1 + Hidden * W_down                            [cublasSgemm_v2 + cublasSaxpy_v2]
 *
 * Compared elementwise against an independent CPU f64 reference oracle.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda.h"
#include "cuda_runtime.h"
#include "cublas_v2.h"

#define CHECK_CU(e) do { CUresult _r = (e); if (_r != CUDA_SUCCESS) { fprintf(stderr, "CU ERR %d at %s:%d\n", (int)_r, __FILE__, __LINE__); return 1; } } while (0)
#define CHECK_RT(e) do { cudaError_t _r = (e); if (_r != cudaSuccess) { fprintf(stderr, "RT ERR %d (%s) at %s:%d\n", (int)_r, cudaGetErrorName(_r), __FILE__, __LINE__); return 1; } } while (0)
#define CHECK_BL(e) do { cublasStatus_t _r = (e); if (_r != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "BL ERR %d at %s:%d\n", (int)_r, __FILE__, __LINE__); return 1; } } while (0)

/* Row-major [S x D] matrix stored in memory; note cuBLAS column-major view of row-major
 * C = A[M x K] * B[K x N] is C^T[N x M] = B^T[N x K] * A^T[K x M]! */
static cublasStatus_t gemm_rowmajor(
    cublasHandle_t h,
    int transA, int transB,
    int M, int N, int K,
    float alpha,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc)
{
    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    return cublasSgemm_v2(h, opB, opA, N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc);
}

/* Built-in PTX 7.0 kernels: RMSNorm (block=64, D=256), Softmax (block=64, cols=64), SwiGLU SiLU*Up */
static const char *LLAMA_KERNELS_PTX =
    ".version 7.0\n"
    ".target sm_61\n"
    ".address_size 64\n\n"
    // 1. RMSNorm over rows of length D (multiple of 64; 1 block of 64 threads per row)
    ".visible .entry llama_rmsnorm_f32(\n"
    "    .param .u64 p_x,\n"
    "    .param .u64 p_w,\n"
    "    .param .u64 p_out,\n"
    "    .param .u32 p_d,\n"
    "    .param .f32 p_eps\n"
    ") {\n"
    "    .shared .align 4 .f32 sdata[64];\n"
    "    .reg .pred %p<5>;\n"
    "    .reg .u32 %r<16>;\n"
    "    .reg .u64 %rd<10>;\n"
    "    .reg .f32 %f<10>;\n"
    "    ld.param.u64 %rd1, [p_x];\n"
    "    ld.param.u64 %rd2, [p_w];\n"
    "    ld.param.u64 %rd3, [p_out];\n"
    "    ld.param.u32 %r1, [p_d];\n"
    "    ld.param.f32 %f1, [p_eps];\n"
    "    mov.u32 %r2, %ctaid.x;\n"       // row
    "    mov.u32 %r3, %tid.x;\n"         // tid (0..63)
    "    mul.lo.u32 %r4, %r2, %r1;\n"    // row_base = row * D
    "    mov.f32 %f2, 0.0;\n"            // partial sum_sq
    "    mov.u32 %r5, %r3;\n"            // col = tid
    "L_SUM:\n"
    "    setp.ge.u32 %p1, %r5, %r1;\n"
    "    @%p1 bra L_SUM_DONE;\n"
    "    add.u32 %r6, %r4, %r5;\n"
    "    mad.wide.u32 %rd4, %r6, 4, %rd1;\n"
    "    ld.global.f32 %f3, [%rd4];\n"
    "    fma.rn.f32 %f2, %f3, %f3, %f2;\n"
    "    add.u32 %r5, %r5, 64;\n"
    "    bra L_SUM;\n"
    "L_SUM_DONE:\n"
    "    mov.u32 %r7, sdata;\n"
    "    shl.b32 %r8, %r3, 2;\n"
    "    add.u32 %r9, %r7, %r8;\n"
    "    st.shared.f32 [%r9], %f2;\n"
    "    bar.sync 0;\n"
    "    mov.u32 %r10, 32;\n"
    "L_RED:\n"
    "    setp.eq.u32 %p2, %r10, 0;\n"
    "    @%p2 bra L_RED_DONE;\n"
    "    setp.ge.u32 %p3, %r3, %r10;\n"
    "    @%p3 bra L_RED_STEP;\n"
    "    add.u32 %r11, %r3, %r10;\n"
    "    shl.b32 %r12, %r11, 2;\n"
    "    add.u32 %r12, %r7, %r12;\n"
    "    ld.shared.f32 %f4, [%r9];\n"
    "    ld.shared.f32 %f5, [%r12];\n"
    "    add.f32 %f4, %f4, %f5;\n"
    "    st.shared.f32 [%r9], %f4;\n"
    "L_RED_STEP:\n"
    "    bar.sync 0;\n"
    "    shr.u32 %r10, %r10, 1;\n"
    "    bra L_RED;\n"
    "L_RED_DONE:\n"
    "    ld.shared.f32 %f6, [%r7];\n"
    "    cvt.rn.f32.u32 %f7, %r1;\n"
    "    div.rn.f32 %f6, %f6, %f7;\n"
    "    add.f32 %f6, %f6, %f1;\n"
    "    rsqrt.approx.f32 %f6, %f6;\n"   // inv_rms
    "    mov.u32 %r5, %r3;\n"
    "L_NORM:\n"
    "    setp.ge.u32 %p4, %r5, %r1;\n"
    "    @%p4 bra L_NORM_DONE;\n"
    "    add.u32 %r6, %r4, %r5;\n"
    "    mad.wide.u32 %rd4, %r6, 4, %rd1;\n"
    "    mad.wide.u32 %rd5, %r5, 4, %rd2;\n"
    "    mad.wide.u32 %rd6, %r6, 4, %rd3;\n"
    "    ld.global.f32 %f3, [%rd4];\n"
    "    ld.global.f32 %f8, [%rd5];\n"
    "    mul.f32 %f9, %f3, %f6;\n"
    "    mul.f32 %f9, %f9, %f8;\n"
    "    st.global.f32 [%rd6], %f9;\n"
    "    add.u32 %r5, %r5, 64;\n"
    "    bra L_NORM;\n"
    "L_NORM_DONE:\n"
    "    ret;\n"
    "}\n\n"
    // 2. Row-wise Softmax over 64-element rows (1 block of 64 threads per row)
    ".visible .entry llama_softmax_64_f32(\n"
    "    .param .u64 p_buf\n"
    ") {\n"
    "    .shared .align 4 .f32 smax[64];\n"
    "    .shared .align 4 .f32 ssum[64];\n"
    "    .reg .pred %p<5>;\n"
    "    .reg .u32 %r<16>;\n"
    "    .reg .u64 %rd<4>;\n"
    "    .reg .f32 %f<10>;\n"
    "    ld.param.u64 %rd1, [p_buf];\n"
    "    mov.u32 %r1, %ctaid.x;\n"       // row
    "    mov.u32 %r2, %tid.x;\n"         // col (0..63)
    "    shl.b32 %r3, %r1, 6;\n"
    "    add.u32 %r3, %r3, %r2;\n"
    "    mad.wide.u32 %rd2, %r3, 4, %rd1;\n"
    "    ld.global.f32 %f1, [%rd2];\n"   // x
    "    mov.u32 %r4, smax;\n"
    "    mov.u32 %r5, ssum;\n"
    "    shl.b32 %r6, %r2, 2;\n"
    "    add.u32 %r7, %r4, %r6;\n"
    "    add.u32 %r8, %r5, %r6;\n"
    "    st.shared.f32 [%r7], %f1;\n"
    "    bar.sync 0;\n"
    "    mov.u32 %r9, 32;\n"
    "L_MAX:\n"
    "    setp.eq.u32 %p1, %r9, 0;\n"
    "    @%p1 bra L_MAX_DONE;\n"
    "    setp.ge.u32 %p2, %r2, %r9;\n"
    "    @%p2 bra L_MAX_STEP;\n"
    "    add.u32 %r10, %r2, %r9;\n"
    "    shl.b32 %r11, %r10, 2;\n"
    "    add.u32 %r11, %r4, %r11;\n"
    "    ld.shared.f32 %f2, [%r7];\n"
    "    ld.shared.f32 %f3, [%r11];\n"
    "    max.f32 %f2, %f2, %f3;\n"
    "    st.shared.f32 [%r7], %f2;\n"
    "L_MAX_STEP:\n"
    "    bar.sync 0;\n"
    "    shr.u32 %r9, %r9, 1;\n"
    "    bra L_MAX;\n"
    "L_MAX_DONE:\n"
    "    ld.shared.f32 %f4, [%r4];\n"    // row_max
    "    sub.f32 %f5, %f1, %f4;\n"
    "    // exp(z) = 2^(z * log2(e)), log2(e) = 1.4426950408889634f = 0f3fb8aa3b\n"
    "    mul.f32 %f5, %f5, 0f3fb8aa3b;\n"
    "    ex2.approx.f32 %f5, %f5;\n"
    "    st.shared.f32 [%r8], %f5;\n"
    "    bar.sync 0;\n"
    "    mov.u32 %r9, 32;\n"
    "L_SUM:\n"
    "    setp.eq.u32 %p3, %r9, 0;\n"
    "    @%p3 bra L_SUM_DONE;\n"
    "    setp.ge.u32 %p4, %r2, %r9;\n"
    "    @%p4 bra L_SUM_STEP;\n"
    "    add.u32 %r10, %r2, %r9;\n"
    "    shl.b32 %r11, %r10, 2;\n"
    "    add.u32 %r11, %r5, %r11;\n"
    "    ld.shared.f32 %f6, [%r8];\n"
    "    ld.shared.f32 %f7, [%r11];\n"
    "    add.f32 %f6, %f6, %f7;\n"
    "    st.shared.f32 [%r8], %f6;\n"
    "L_SUM_STEP:\n"
    "    bar.sync 0;\n"
    "    shr.u32 %r9, %r9, 1;\n"
    "    bra L_SUM;\n"
    "L_SUM_DONE:\n"
    "    ld.shared.f32 %f8, [%r5];\n"
    "    rcp.approx.f32 %f8, %f8;\n"
    "    mul.f32 %f9, %f5, %f8;\n"
    "    st.global.f32 [%rd2], %f9;\n"
    "    ret;\n"
    "}\n\n"
    // 3. SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
    ".visible .entry llama_swiglu_f32(\n"
    "    .param .u64 p_gate,\n"
    "    .param .u64 p_up,\n"
    "    .param .u64 p_out,\n"
    "    .param .u32 p_n\n"
    ") {\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .u32 %r<6>;\n"
    "    .reg .u64 %rd<7>;\n"
    "    .reg .f32 %f<7>;\n"
    "    ld.param.u64 %rd1, [p_gate];\n"
    "    ld.param.u64 %rd2, [p_up];\n"
    "    ld.param.u64 %rd3, [p_out];\n"
    "    ld.param.u32 %r1, [p_n];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.u32 %p1, %r5, %r1;\n"
    "    @%p1 bra L_SG_EXIT;\n"
    "    mad.wide.u32 %rd4, %r5, 4, %rd1;\n"
    "    mad.wide.u32 %rd5, %r5, 4, %rd2;\n"
    "    mad.wide.u32 %rd6, %r5, 4, %rd3;\n"
    "    ld.global.f32 %f1, [%rd4];\n"
    "    ld.global.f32 %f2, [%rd5];\n"
    "    neg.f32 %f3, %f1;\n"
    "    mul.f32 %f3, %f3, 0f3fb8aa3b;\n"
    "    ex2.approx.f32 %f3, %f3;\n"
    "    add.f32 %f3, %f3, 1.0;\n"
    "    rcp.approx.f32 %f4, %f3;\n"
    "    mul.f32 %f5, %f1, %f4;\n"
    "    mul.f32 %f6, %f5, %f2;\n"
    "    st.global.f32 [%rd6], %f6;\n"
    "L_SG_EXIT:\n"
    "    ret;\n"
    "}\n\n"
    // 4. Split/merge heads: [S, H, Dh] <-> [H, S, Dh]
    ".visible .entry llama_transpose_shd_to_hsd(\n"
    "    .param .u64 p_in,\n"
    "    .param .u64 p_out,\n"
    "    .param .u32 p_s,\n"
    "    .param .u32 p_h,\n"
    "    .param .u32 p_dh\n"
    ") {\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .u32 %r<16>;\n"
    "    .reg .u64 %rd<5>;\n"
    "    .reg .f32 %f<2>;\n"
    "    ld.param.u64 %rd1, [p_in];\n"
    "    ld.param.u64 %rd2, [p_out];\n"
    "    ld.param.u32 %r1, [p_s];\n"
    "    ld.param.u32 %r2, [p_h];\n"
    "    ld.param.u32 %r3, [p_dh];\n"
    "    mul.lo.u32 %r4, %r1, %r2;\n"
    "    mul.lo.u32 %r4, %r4, %r3;\n"
    "    mov.u32 %r5, %ctaid.x;\n"
    "    mov.u32 %r6, %ntid.x;\n"
    "    mov.u32 %r7, %tid.x;\n"
    "    mad.lo.u32 %r8, %r5, %r6, %r7;\n"
    "    setp.ge.u32 %p1, %r8, %r4;\n"
    "    @%p1 bra L_TR1_EXIT;\n"
    "    // idx = s*(H*Dh) + h*Dh + d\n"
    "    rem.u32 %r9, %r8, %r3;\n"        // d
    "    div.u32 %r10, %r8, %r3;\n"
    "    rem.u32 %r11, %r10, %r2;\n"      // h
    "    div.u32 %r12, %r10, %r2;\n"      // s
    "    // dst = h*(S*Dh) + s*Dh + d\n"
    "    mul.lo.u32 %r13, %r11, %r1;\n"
    "    add.u32 %r13, %r13, %r12;\n"
    "    mad.lo.u32 %r13, %r13, %r3, %r9;\n"
    "    mad.wide.u32 %rd3, %r8, 4, %rd1;\n"
    "    mad.wide.u32 %rd4, %r13, 4, %rd2;\n"
    "    ld.global.f32 %f1, [%rd3];\n"
    "    st.global.f32 [%rd4], %f1;\n"
    "L_TR1_EXIT:\n"
    "    ret;\n"
    "}\n\n"
    ".visible .entry llama_transpose_hsd_to_shd(\n"
    "    .param .u64 p_in,\n"
    "    .param .u64 p_out,\n"
    "    .param .u32 p_s,\n"
    "    .param .u32 p_h,\n"
    "    .param .u32 p_dh\n"
    ") {\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .u32 %r<16>;\n"
    "    .reg .u64 %rd<5>;\n"
    "    .reg .f32 %f<2>;\n"
    "    ld.param.u64 %rd1, [p_in];\n"
    "    ld.param.u64 %rd2, [p_out];\n"
    "    ld.param.u32 %r1, [p_s];\n"
    "    ld.param.u32 %r2, [p_h];\n"
    "    ld.param.u32 %r3, [p_dh];\n"
    "    mul.lo.u32 %r4, %r1, %r2;\n"
    "    mul.lo.u32 %r4, %r4, %r3;\n"
    "    mov.u32 %r5, %ctaid.x;\n"
    "    mov.u32 %r6, %ntid.x;\n"
    "    mov.u32 %r7, %tid.x;\n"
    "    mad.lo.u32 %r8, %r5, %r6, %r7;\n"
    "    setp.ge.u32 %p1, %r8, %r4;\n"
    "    @%p1 bra L_TR2_EXIT;\n"
    "    // idx = h*(S*Dh) + s*Dh + d\n"
    "    rem.u32 %r9, %r8, %r3;\n"        // d
    "    div.u32 %r10, %r8, %r3;\n"
    "    rem.u32 %r11, %r10, %r1;\n"      // s
    "    div.u32 %r12, %r10, %r1;\n"      // h
    "    // dst = s*(H*Dh) + h*Dh + d\n"
    "    mul.lo.u32 %r13, %r11, %r2;\n"
    "    add.u32 %r13, %r13, %r12;\n"
    "    mad.lo.u32 %r13, %r13, %r3, %r9;\n"
    "    mad.wide.u32 %rd3, %r8, 4, %rd1;\n"
    "    mad.wide.u32 %rd4, %r13, 4, %rd2;\n"
    "    ld.global.f32 %f1, [%rd3];\n"
    "    st.global.f32 [%rd4], %f1;\n"
    "L_TR2_EXIT:\n"
    "    ret;\n"
    "}\n";

static void fill_lcg(float *dst, int n, uint32_t seed, float scale) {
    uint32_t x = seed;
    for (int i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        dst[i] = ((float)((int32_t)(x & 0xFF) - 128) / 128.0f) * scale;
    }
}

static void cpu_rmsnorm(const double *x, const double *w, double *out, int S, int D, double eps) {
    for (int s = 0; s < S; ++s) {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += x[s * D + d] * x[s * D + d];
        double inv = 1.0 / sqrt(ss / (double)D + eps);
        for (int d = 0; d < D; ++d) out[s * D + d] = x[s * D + d] * inv * w[d];
    }
}

static void cpu_matmul(const double *A, const double *B, double *C, int M, int N, int K, int transB, double scale) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                double b = transB ? B[j * K + k] : B[k * N + j];
                acc += A[i * K + k] * b;
            }
            C[i * N + j] = acc * scale;
        }
    }
}

int main(void) {
    const int S = 64, D = 256, H = 4, Dh = 64, F = 512;
    const float eps = 1e-5f;
    const float attn_scale = 1.0f / sqrtf((float)Dh);

    CHECK_RT(cudaSetDevice(0));
    size_t vram_free_before = 0, vram_total = 0;
    CHECK_RT(cudaMemGetInfo(&vram_free_before, &vram_total));

    cublasHandle_t blas = NULL;
    CHECK_BL(cublasCreate_v2(&blas));

    CUmodule mod = NULL;
    CUfunction fn_rmsnorm = NULL, fn_softmax = NULL, fn_swiglu = NULL, fn_tr1 = NULL, fn_tr2 = NULL;
    CHECK_CU(cuModuleLoadData(&mod, LLAMA_KERNELS_PTX));
    CHECK_CU(cuModuleGetFunction(&fn_rmsnorm, mod, "llama_rmsnorm_f32"));
    CHECK_CU(cuModuleGetFunction(&fn_softmax, mod, "llama_softmax_64_f32"));
    CHECK_CU(cuModuleGetFunction(&fn_swiglu, mod, "llama_swiglu_f32"));
    CHECK_CU(cuModuleGetFunction(&fn_tr1, mod, "llama_transpose_shd_to_hsd"));
    CHECK_CU(cuModuleGetFunction(&fn_tr2, mod, "llama_transpose_hsd_to_shd"));

    /* Allocate host weights & inputs */
    float *hX = (float *)malloc(S * D * sizeof(float));
    float *hW1 = (float *)malloc(D * sizeof(float));
    float *hW2 = (float *)malloc(D * sizeof(float));
    float *hWq = (float *)malloc(D * D * sizeof(float));
    float *hWk = (float *)malloc(D * D * sizeof(float));
    float *hWv = (float *)malloc(D * D * sizeof(float));
    float *hWo = (float *)malloc(D * D * sizeof(float));
    float *hWgate = (float *)malloc(D * F * sizeof(float));
    float *hWup = (float *)malloc(D * F * sizeof(float));
    float *hWdown = (float *)malloc(F * D * sizeof(float));
    float *hOut = (float *)malloc(S * D * sizeof(float));

    fill_lcg(hX, S * D, 0x1001, 0.5f);
    fill_lcg(hW1, D, 0x1002, 1.0f);
    fill_lcg(hW2, D, 0x1003, 1.0f);
    fill_lcg(hWq, D * D, 0x2001, 0.1f);
    fill_lcg(hWk, D * D, 0x2002, 0.1f);
    fill_lcg(hWv, D * D, 0x2003, 0.1f);
    fill_lcg(hWo, D * D, 0x2004, 0.1f);
    fill_lcg(hWgate, D * F, 0x3001, 0.1f);
    fill_lcg(hWup, D * F, 0x3002, 0.1f);
    fill_lcg(hWdown, F * D, 0x3003, 0.1f);

    /* Allocate GPU buffers via libcudart */
    float *dX, *dNorm, *dW1, *dW2, *dWq, *dWk, *dWv, *dWo, *dWgate, *dWup, *dWdown;
    float *dQ, *dK, *dV, *dQh, *dKh, *dVh, *dScores, *dCtxH, *dCtx, *dX1, *dGate, *dUp, *dHid, *dOut;
    CHECK_RT(cudaMalloc((void **)&dX, S * D * 4));
    CHECK_RT(cudaMalloc((void **)&dNorm, S * D * 4));
    CHECK_RT(cudaMalloc((void **)&dW1, D * 4));
    CHECK_RT(cudaMalloc((void **)&dW2, D * 4));
    CHECK_RT(cudaMalloc((void **)&dWq, D * D * 4));
    CHECK_RT(cudaMalloc((void **)&dWk, D * D * 4));
    CHECK_RT(cudaMalloc((void **)&dWv, D * D * 4));
    CHECK_RT(cudaMalloc((void **)&dWo, D * D * 4));
    CHECK_RT(cudaMalloc((void **)&dWgate, D * F * 4));
    CHECK_RT(cudaMalloc((void **)&dWup, D * F * 4));
    CHECK_RT(cudaMalloc((void **)&dWdown, F * D * 4));
    CHECK_RT(cudaMalloc((void **)&dQ, S * D * 4));
    CHECK_RT(cudaMalloc((void **)&dK, S * D * 4));
    CHECK_RT(cudaMalloc((void **)&dV, S * D * 4));
    CHECK_RT(cudaMalloc((void **)&dQh, H * S * Dh * 4));
    CHECK_RT(cudaMalloc((void **)&dKh, H * S * Dh * 4));
    CHECK_RT(cudaMalloc((void **)&dVh, H * S * Dh * 4));
    CHECK_RT(cudaMalloc((void **)&dScores, H * S * S * 4));
    CHECK_RT(cudaMalloc((void **)&dCtxH, H * S * Dh * 4));
    CHECK_RT(cudaMalloc((void **)&dCtx, S * D * 4));
    CHECK_RT(cudaMalloc((void **)&dX1, S * D * 4));
    CHECK_RT(cudaMalloc((void **)&dGate, S * F * 4));
    CHECK_RT(cudaMalloc((void **)&dUp, S * F * 4));
    CHECK_RT(cudaMalloc((void **)&dHid, S * F * 4));
    CHECK_RT(cudaMalloc((void **)&dOut, S * D * 4));

    size_t vram_free_after = 0;
    CHECK_RT(cudaMemGetInfo(&vram_free_after, &vram_total));

    CHECK_RT(cudaMemcpy(dX, hX, S * D * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dW1, hW1, D * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dW2, hW2, D * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dWq, hWq, D * D * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dWk, hWk, D * D * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dWv, hWv, D * D * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dWo, hWo, D * D * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dWgate, hWgate, D * F * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dWup, hWup, D * F * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dWdown, hWdown, F * D * 4, cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CHECK_RT(cudaEventCreate(&ev0));
    CHECK_RT(cudaEventCreate(&ev1));

    /* Run 2 passes (warmup + timed) */
    float layer_ms = 0.0f;
    for (int iter = 0; iter < 2; ++iter) {
        CHECK_RT(cudaEventRecord(ev0, NULL));

        /* 1. Pre-Attention RMSNorm */
        CUdeviceptr pX = (CUdeviceptr)(uintptr_t)dX, pW1 = (CUdeviceptr)(uintptr_t)dW1, pNorm = (CUdeviceptr)(uintptr_t)dNorm;
        uint32_t uD = (uint32_t)D;
        float fEps = eps;
        void *a_rms1[5] = { &pX, &pW1, &pNorm, &uD, &fEps };
        CHECK_CU(cuLaunchKernel(fn_rmsnorm, S, 1, 1, 64, 1, 1, 256, NULL, a_rms1, NULL));

        /* 2. Q, K, V projections */
        CHECK_BL(gemm_rowmajor(blas, 0, 0, S, D, D, 1.0f, dNorm, D, dWq, D, 0.0f, dQ, D));
        CHECK_BL(gemm_rowmajor(blas, 0, 0, S, D, D, 1.0f, dNorm, D, dWk, D, 0.0f, dK, D));
        CHECK_BL(gemm_rowmajor(blas, 0, 0, S, D, D, 1.0f, dNorm, D, dWv, D, 0.0f, dV, D));

        /* 3. Reshape [S, H, Dh] -> [H, S, Dh] */
        uint32_t uS = (uint32_t)S, uH = (uint32_t)H, uDh = (uint32_t)Dh;
        CUdeviceptr pQ = (CUdeviceptr)(uintptr_t)dQ, pQh = (CUdeviceptr)(uintptr_t)dQh;
        CUdeviceptr pK = (CUdeviceptr)(uintptr_t)dK, pKh = (CUdeviceptr)(uintptr_t)dKh;
        CUdeviceptr pV = (CUdeviceptr)(uintptr_t)dV, pVh = (CUdeviceptr)(uintptr_t)dVh;
        void *a_tq[5] = { &pQ, &pQh, &uS, &uH, &uDh };
        void *a_tk[5] = { &pK, &pKh, &uS, &uH, &uDh };
        void *a_tv[5] = { &pV, &pVh, &uS, &uH, &uDh };
        CHECK_CU(cuLaunchKernel(fn_tr1, (S * D + 63) / 64, 1, 1, 64, 1, 1, 0, NULL, a_tq, NULL));
        CHECK_CU(cuLaunchKernel(fn_tr1, (S * D + 63) / 64, 1, 1, 64, 1, 1, 0, NULL, a_tk, NULL));
        CHECK_CU(cuLaunchKernel(fn_tr1, (S * D + 63) / 64, 1, 1, 64, 1, 1, 0, NULL, a_tv, NULL));

        /* 4. Multi-head Scores = (Q_h * K_h^T) / sqrt(Dh) via cublasSgemmStridedBatched */
        float zero = 0.0f, one = 1.0f, scale_s = attn_scale;
        CHECK_BL(cublasSgemmStridedBatched(
            blas, CUBLAS_OP_T, CUBLAS_OP_N,
            S, S, Dh,
            &scale_s,
            dKh, Dh, (long long)(S * Dh),
            dQh, Dh, (long long)(S * Dh),
            &zero,
            dScores, S, (long long)(S * S),
            H));

        /* 5. Row-wise Softmax over all H*S rows of length S=64 */
        CUdeviceptr pScores = (CUdeviceptr)(uintptr_t)dScores;
        void *a_sm[1] = { &pScores };
        CHECK_CU(cuLaunchKernel(fn_softmax, H * S, 1, 1, 64, 1, 1, 512, NULL, a_sm, NULL));

        /* 6. Multi-head Context = Attn_h * V_h via cublasSgemmStridedBatched */
        CHECK_BL(cublasSgemmStridedBatched(
            blas, CUBLAS_OP_N, CUBLAS_OP_N,
            Dh, S, S,
            &one,
            dVh, Dh, (long long)(S * Dh),
            dScores, S, (long long)(S * S),
            &zero,
            dCtxH, Dh, (long long)(S * Dh),
            H));

        /* 7. Merge heads [H, S, Dh] -> [S, D] */
        CUdeviceptr pCtxH = (CUdeviceptr)(uintptr_t)dCtxH, pCtx = (CUdeviceptr)(uintptr_t)dCtx;
        void *a_tc[5] = { &pCtxH, &pCtx, &uS, &uH, &uDh };
        CHECK_CU(cuLaunchKernel(fn_tr2, (S * D + 63) / 64, 1, 1, 64, 1, 1, 0, NULL, a_tc, NULL));

        /* 8. Output Projection + Residual Add: X1 = X + Ctx * W_o */
        CHECK_BL(gemm_rowmajor(blas, 0, 0, S, D, D, 1.0f, dCtx, D, dWo, D, 0.0f, dX1, D));
        CHECK_BL(cublasSaxpy_v2(blas, S * D, &one, dX, 1, dX1, 1));

        /* 9. Post-Attention RMSNorm */
        CUdeviceptr pX1 = (CUdeviceptr)(uintptr_t)dX1, pW2 = (CUdeviceptr)(uintptr_t)dW2;
        void *a_rms2[5] = { &pX1, &pW2, &pNorm, &uD, &fEps };
        CHECK_CU(cuLaunchKernel(fn_rmsnorm, S, 1, 1, 64, 1, 1, 256, NULL, a_rms2, NULL));

        /* 10. SwiGLU FFN: Gate = Norm * W_gate, Up = Norm * W_up, Hid = SiLU(Gate)*Up, Out = X1 + Hid * W_down */
        CHECK_BL(gemm_rowmajor(blas, 0, 0, S, F, D, 1.0f, dNorm, D, dWgate, F, 0.0f, dGate, F));
        CHECK_BL(gemm_rowmajor(blas, 0, 0, S, F, D, 1.0f, dNorm, D, dWup, F, 0.0f, dUp, F));

        CUdeviceptr pGate = (CUdeviceptr)(uintptr_t)dGate, pUp = (CUdeviceptr)(uintptr_t)dUp, pHid = (CUdeviceptr)(uintptr_t)dHid;
        uint32_t uSF = (uint32_t)(S * F);
        void *a_sg[4] = { &pGate, &pUp, &pHid, &uSF };
        CHECK_CU(cuLaunchKernel(fn_swiglu, (S * F + 63) / 64, 1, 1, 64, 1, 1, 0, NULL, a_sg, NULL));

        CHECK_BL(gemm_rowmajor(blas, 0, 0, S, D, F, 1.0f, dHid, F, dWdown, D, 0.0f, dOut, D));
        CHECK_BL(cublasSaxpy_v2(blas, S * D, &one, dX1, 1, dOut, 1));

        CHECK_RT(cudaEventRecord(ev1, NULL));
        CHECK_RT(cudaEventSynchronize(ev1));
        CHECK_RT(cudaEventElapsedTime(&layer_ms, ev0, ev1));
    }

    CHECK_RT(cudaMemcpy(hOut, dOut, S * D * 4, cudaMemcpyDeviceToHost));

    /* Independent CPU f64 Reference Oracle */
    double *rX = (double *)malloc(S * D * 8);
    double *rW1 = (double *)malloc(D * 8), *rW2 = (double *)malloc(D * 8);
    double *rWq = (double *)malloc(D * D * 8), *rWk = (double *)malloc(D * D * 8);
    double *rWv = (double *)malloc(D * D * 8), *rWo = (double *)malloc(D * D * 8);
    double *rWgate = (double *)malloc(D * F * 8), *rWup = (double *)malloc(D * F * 8), *rWdown = (double *)malloc(F * D * 8);
    for (int i = 0; i < S * D; ++i) rX[i] = hX[i];
    for (int i = 0; i < D; ++i) { rW1[i] = hW1[i]; rW2[i] = hW2[i]; }
    for (int i = 0; i < D * D; ++i) { rWq[i] = hWq[i]; rWk[i] = hWk[i]; rWv[i] = hWv[i]; rWo[i] = hWo[i]; }
    for (int i = 0; i < D * F; ++i) { rWgate[i] = hWgate[i]; rWup[i] = hWup[i]; }
    for (int i = 0; i < F * D; ++i) rWdown[i] = hWdown[i];

    double *rNorm = (double *)malloc(S * D * 8);
    double *rQ = (double *)malloc(S * D * 8), *rK = (double *)malloc(S * D * 8), *rV = (double *)malloc(S * D * 8);
    double *rCtx = (double *)malloc(S * D * 8), *rX1 = (double *)malloc(S * D * 8);
    double *rGate = (double *)malloc(S * F * 8), *rUp = (double *)malloc(S * F * 8), *rHid = (double *)malloc(S * F * 8);
    double *rOut = (double *)malloc(S * D * 8);

    cpu_rmsnorm(rX, rW1, rNorm, S, D, (double)eps);
    cpu_matmul(rNorm, rWq, rQ, S, D, D, 0, 1.0);
    cpu_matmul(rNorm, rWk, rK, S, D, D, 0, 1.0);
    cpu_matmul(rNorm, rWv, rV, S, D, D, 0, 1.0);

    for (int h = 0; h < H; ++h) {
        double qh[64 * 64], kh[64 * 64], vh[64 * 64], sc[64 * 64], ch[64 * 64];
        for (int s = 0; s < S; ++s)
            for (int d = 0; d < Dh; ++d) {
                qh[s * Dh + d] = rQ[s * D + h * Dh + d];
                kh[s * Dh + d] = rK[s * D + h * Dh + d];
                vh[s * Dh + d] = rV[s * D + h * Dh + d];
            }
        cpu_matmul(qh, kh, sc, S, S, Dh, 1, 1.0 / sqrt((double)Dh));
        for (int s = 0; s < S; ++s) {
            double mx = sc[s * S];
            for (int j = 1; j < S; ++j) if (sc[s * S + j] > mx) mx = sc[s * S + j];
            double sm = 0.0;
            for (int j = 0; j < S; ++j) { sc[s * S + j] = exp(sc[s * S + j] - mx); sm += sc[s * S + j]; }
            for (int j = 0; j < S; ++j) sc[s * S + j] /= sm;
        }
        cpu_matmul(sc, vh, ch, S, Dh, S, 0, 1.0);
        for (int s = 0; s < S; ++s)
            for (int d = 0; d < Dh; ++d)
                rCtx[s * D + h * Dh + d] = ch[s * Dh + d];
    }
    cpu_matmul(rCtx, rWo, rX1, S, D, D, 0, 1.0);
    for (int i = 0; i < S * D; ++i) rX1[i] += rX[i];

    cpu_rmsnorm(rX1, rW2, rNorm, S, D, (double)eps);
    cpu_matmul(rNorm, rWgate, rGate, S, F, D, 0, 1.0);
    cpu_matmul(rNorm, rWup, rUp, S, F, D, 0, 1.0);
    for (int i = 0; i < S * F; ++i) {
        double g = rGate[i];
        rHid[i] = (g / (1.0 + exp(-g))) * rUp[i];
    }
    cpu_matmul(rHid, rWdown, rOut, S, D, F, 0, 1.0);
    for (int i = 0; i < S * D; ++i) rOut[i] += rX1[i];

    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    for (int i = 0; i < S * D; ++i) {
        double a = fabs((double)hOut[i] - rOut[i]);
        double rel = a / fmax(fabs(rOut[i]), 1e-6);
        if (a > max_abs) max_abs = a;
        if (rel > max_rel) max_rel = rel;
        if (!isfinite(hOut[i]) || a > 1e-4) bad++;
    }

    double vram_used_mb = (double)(vram_free_before - vram_free_after) / (1024.0 * 1024.0);
    printf("[%s] LLaMA Transformer Decoder Layer (S=%d, D=%d, H=%d, F=%d) on RX 590 GME\n"
           "  libraries:   dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}\n"
           "  gpu_latency: %.3f ms (25 MHz HW timestamp events)\n"
           "  vram_used:   %.2f MiB\n"
           "  max_abs_err: %.3e | max_rel_err: %.3e | mismatches(>1e-4): %d / %d\n",
           bad == 0 ? "NUMERICAL PASS" : "NUMERICAL FAIL",
           S, D, H, F, layer_ms, vram_used_mb, max_abs, max_rel, bad, S * D);

    CHECK_RT(cudaEventDestroy(ev1));
    CHECK_RT(cudaEventDestroy(ev0));
    CHECK_CU(cuModuleUnload(mod));
    CHECK_BL(cublasDestroy_v2(blas));
    return bad == 0 ? 0 : 1;
}
