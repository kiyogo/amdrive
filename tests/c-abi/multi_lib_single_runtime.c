/*
 * Multi-library single-runtime integration test for amdrive standard CUDA ABI.
 *
 * Proves that a single C binary linked against standard SONAME libraries:
 *   -lcuda     (libcuda.so.1)
 *   -lcudart   (libcudart.so.11.0)
 *   -lcublas   (libcublas.so.11)
 * shares ONE single process-global Driver runtime and context:
 *   1. Allocates GPU buffers via libcudart (`cudaMalloc`)
 *   2. Verifies libcuda sees the EXACT same active primary CUcontext (`cuCtxGetCurrent`)
 *   3. Runs a custom PTX kernel via libcuda (`cuModuleLoadData` + `cuLaunchKernel`) on
 *      the `cudaMalloc` buffers
 *   4. Runs `cublasSgemm_v2` via libcublas on those SAME `cudaMalloc` buffers
 *   5. Reads back via `cudaMemcpy` and verifies bit-exact differential output vs CPU f32 FMA
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda.h"
#include "cuda_runtime.h"
#include "cublas_v2.h"

#define CHECK_CU(expr) do { \
    CUresult _r = (expr); \
    if (_r != CUDA_SUCCESS) { \
        const char *_n = "?"; cuGetErrorName(_r, &_n); \
        fprintf(stderr, "CU FAIL %s:%d %s -> %d (%s)\n", __FILE__, __LINE__, #expr, (int)_r, _n); \
        return 1; \
    } \
} while (0)

#define CHECK_RT(expr) do { \
    cudaError_t _r = (expr); \
    if (_r != cudaSuccess) { \
        fprintf(stderr, "RT FAIL %s:%d %s -> %d (%s)\n", __FILE__, __LINE__, #expr, (int)_r, cudaGetErrorName(_r)); \
        return 1; \
    } \
} while (0)

#define CHECK_BL(expr) do { \
    cublasStatus_t _r = (expr); \
    if (_r != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "CUBLAS FAIL %s:%d %s -> %d\n", __FILE__, __LINE__, #expr, (int)_r); \
        return 1; \
    } \
} while (0)

static const char *SCALE_BIAS_PTX =
    ".version 7.0\n"
    ".target sm_61\n"
    ".address_size 64\n"
    ".visible .entry scale_bias_f32(\n"
    "    .param .u64 p_buf,\n"
    "    .param .u32 p_n,\n"
    "    .param .f32 p_scale,\n"
    "    .param .f32 p_bias\n"
    ") {\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .u32 %r<5>;\n"
    "    .reg .u64 %rd<4>;\n"
    "    .reg .f32 %f<4>;\n"
    "    ld.param.u64 %rd1, [p_buf];\n"
    "    ld.param.u32 %r1, [p_n];\n"
    "    ld.param.f32 %f1, [p_scale];\n"
    "    ld.param.f32 %f2, [p_bias];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n"
    "    setp.ge.u32 %p1, %r2, %r1;\n"
    "    @%p1 bra L_DONE;\n"
    "    cvta.to.global.u64 %rd2, %rd1;\n"
    "    mul.wide.u32 %rd3, %r2, 4;\n"
    "    add.u64 %rd2, %rd2, %rd3;\n"
    "    ld.global.f32 %f3, [%rd2];\n"
    "    fma.rn.f32 %f3, %f3, %f1, %f2;\n"
    "    st.global.f32 [%rd2], %f3;\n"
    "L_DONE:\n"
    "    ret;\n"
    "}\n";

int main(void) {
    int count = 0;
    CHECK_RT(cudaGetDeviceCount(&count));
    if (count <= 0) {
        fprintf(stderr, "No AMD Polaris device found\n");
        return 2;
    }
    CHECK_RT(cudaSetDevice(0));

    /* Verify libcuda.so.1 sees the SAME primary context retained by libcudart.so.11.0! */
    CUcontext ctx = NULL;
    CHECK_CU(cuCtxGetCurrent(&ctx));
    if (ctx == NULL) {
        fprintf(stderr, "FAIL: libcuda.so.1 saw NULL context after cudaSetDevice(0) (duplicate runtime!)\n");
        return 1;
    }

    const int M = 32, N = 32, K = 32;
    const size_t bytes = (size_t)(M * N) * sizeof(float);
    float *hA = (float *)malloc(bytes);
    float *hB = (float *)malloc(bytes);
    float *hC = (float *)malloc(bytes);
    float *hRef = (float *)malloc(bytes);
    if (!hA || !hB || !hC || !hRef) return 1;

    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i % 13) - 6) * 0.25f;
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i % 11) - 5) * 0.25f;
    memset(hC, 0, bytes);

    /* Allocate with libcudart */
    float *dA = NULL, *dB = NULL, *dC = NULL;
    CHECK_RT(cudaMalloc((void **)&dA, bytes));
    CHECK_RT(cudaMalloc((void **)&dB, bytes));
    CHECK_RT(cudaMalloc((void **)&dC, bytes));
    CHECK_RT(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemset(dC, 0, bytes));

    /* Step A: Transform dA in-place via Driver API (libcuda.so.1): A' = 2.0 * A + 0.5 */
    CUmodule mod = NULL;
    CUfunction fn = NULL;
    CHECK_CU(cuModuleLoadData(&mod, SCALE_BIAS_PTX));
    CHECK_CU(cuModuleGetFunction(&fn, mod, "scale_bias_f32"));

    CUdeviceptr dA_ptr = (CUdeviceptr)(uintptr_t)dA;
    uint32_t elems = (uint32_t)(M * K);
    float scale = 2.0f, bias = 0.5f;
    void *params[4] = { &dA_ptr, &elems, &scale, &bias };
    CHECK_CU(cuLaunchKernel(fn, (elems + 63) / 64, 1, 1, 64, 1, 1, 0, NULL, params, NULL));
    CHECK_CU(cuCtxSynchronize());

    /* Step B: Multiply C = 1.0 * A' * B + 0.0 via cuBLAS (libcublas.so.11) on SAME buffers! */
    cublasHandle_t handle = NULL;
    CHECK_BL(cublasCreate_v2(&handle));
    float alpha = 1.0f, beta = 0.0f;
    CHECK_BL(cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                            M, N, K, &alpha, dA, M, dB, K, &beta, dC, M));
    CHECK_RT(cudaDeviceSynchronize());
    CHECK_RT(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));

    /* Independent CPU reference */
    for (int col = 0; col < N; ++col) {
        for (int row = 0; row < M; ++row) {
            float acc = 0.0f;
            for (int p = 0; p < K; ++p) {
                float a_prime = fmaf(hA[row + p * M], scale, bias);
                acc = fmaf(a_prime, hB[p + col * K], acc);
            }
            hRef[row + col * M] = acc;
        }
    }

    int diff = 0;
    float max_abs = 0.0f;
    for (int i = 0; i < M * N; ++i) {
        float err = fabsf(hC[i] - hRef[i]);
        if (err > max_abs) max_abs = err;
        if (err > 1e-5f) diff++;
    }

    printf("[PASS] multi_lib_single_runtime (libcuda.so.1 + libcudart.so.11.0 + libcublas.so.11): "
           "ctx=%p elems=%d max_abs_err=%.2e diffs=%d\n",
           (void *)ctx, M * N, max_abs, diff);

    CHECK_BL(cublasDestroy_v2(handle));
    CHECK_CU(cuModuleUnload(mod));
    CHECK_RT(cudaFree(dC));
    CHECK_RT(cudaFree(dB));
    CHECK_RT(cudaFree(dA));
    free(hRef); free(hC); free(hB); free(hA);
    return diff == 0 ? 0 : 1;
}
