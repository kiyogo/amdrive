/*
 * Live AMD Radeon RX 590 GME Hardware Benchmark Suite via amdrive Standard CUDA ABI
 * (`dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}` — Track A SAFE Vulkan backend).
 *
 * SAFETY: Strictly read-only workloads at stock host clocks/thermals; zero clock/voltage/fan changes.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cuda.h"
#include "cuda_runtime.h"
#include "cublas_v2.h"

#define CHECK_RT(e) do { cudaError_t _r = (e); if (_r != cudaSuccess) { fprintf(stderr, "RT ERR %d at %s:%d\n", (int)_r, __FILE__, __LINE__); return 1; } } while (0)
#define CHECK_BL(e) do { cublasStatus_t _r = (e); if (_r != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "BL ERR %d at %s:%d\n", (int)_r, __FILE__, __LINE__); return 1; } } while (0)

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median5(double v[5]) {
    double tmp[5];
    memcpy(tmp, v, sizeof(tmp));
    qsort(tmp, 5, sizeof(double), cmp_double);
    return tmp[2];
}

int main(void) {
    CHECK_RT(cudaSetDevice(0));
    cudaDeviceProp prop;
    CHECK_RT(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (CUs=%d, VRAM=%.2f GiB, CC=%d.%d)\n\n",
           prop.name, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           prop.major, prop.minor);

    /* 1. Memory Transfer Bandwidth Benchmarks (32 MiB & 128 MiB) */
    printf("=== 1. Memory Transfer Bandwidth (median of 5 runs) ===\n");
    const size_t sizes[2] = { 32ULL * 1024 * 1024, 128ULL * 1024 * 1024 };
    for (int s = 0; s < 2; ++s) {
        size_t bytes = sizes[s];
        double gib = (double)bytes / (1024.0 * 1024.0 * 1024.0);
        void *h_page = malloc(bytes);
        void *h_pin = NULL;
        void *d_a = NULL, *d_b = NULL;
        memset(h_page, 0x5A, bytes);
        CHECK_RT(cudaHostAlloc(&h_pin, bytes, cudaHostAllocDefault));
        memset(h_pin, 0xA5, bytes);
        CHECK_RT(cudaMalloc(&d_a, bytes));
        CHECK_RT(cudaMalloc(&d_b, bytes));

        /* Warmup */
        CHECK_RT(cudaMemcpy(d_a, h_page, bytes, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(d_b, d_a, bytes, cudaMemcpyDeviceToDevice));
        CHECK_RT(cudaMemcpy(h_page, d_b, bytes, cudaMemcpyDeviceToHost));

        double t_h2d[5], t_d2h[5], t_pin_h2d[5], t_pin_d2h[5], t_d2d[5];
        for (int i = 0; i < 5; ++i) {
            double t0 = wall_ms();
            CHECK_RT(cudaMemcpy(d_a, h_page, bytes, cudaMemcpyHostToDevice));
            t_h2d[i] = wall_ms() - t0;

            t0 = wall_ms();
            CHECK_RT(cudaMemcpy(h_page, d_a, bytes, cudaMemcpyDeviceToHost));
            t_d2h[i] = wall_ms() - t0;

            t0 = wall_ms();
            CHECK_RT(cudaMemcpy(d_a, h_pin, bytes, cudaMemcpyHostToDevice));
            t_pin_h2d[i] = wall_ms() - t0;

            t0 = wall_ms();
            CHECK_RT(cudaMemcpy(h_pin, d_a, bytes, cudaMemcpyDeviceToHost));
            t_pin_d2h[i] = wall_ms() - t0;

            cudaEvent_t ev0, ev1;
            CHECK_RT(cudaEventCreate(&ev0));
            CHECK_RT(cudaEventCreate(&ev1));
            CHECK_RT(cudaEventRecord(ev0, NULL));
            CHECK_RT(cudaMemcpy(d_b, d_a, bytes, cudaMemcpyDeviceToDevice));
            CHECK_RT(cudaEventRecord(ev1, NULL));
            CHECK_RT(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
            t_d2d[i] = (double)ms;
            CHECK_RT(cudaEventDestroy(ev1));
            CHECK_RT(cudaEventDestroy(ev0));
        }

        double m_h2d = median5(t_h2d), m_d2h = median5(t_d2h);
        double m_ph2d = median5(t_pin_h2d), m_pd2h = median5(t_pin_d2h);
        double m_d2d = median5(t_d2d);
        printf("  %3zu MiB | Pageable H2D: %6.2f ms (%6.2f GiB/s) | D2H: %6.2f ms (%6.2f GiB/s)\n",
               bytes >> 20, m_h2d, gib / (m_h2d * 1e-3), m_d2h, gib / (m_d2h * 1e-3));
        printf("  %3zu MiB | Pinned   H2D: %6.2f ms (%6.2f GiB/s) | D2H: %6.2f ms (%6.2f GiB/s)\n",
               bytes >> 20, m_ph2d, gib / (m_ph2d * 1e-3), m_pd2h, gib / (m_pd2h * 1e-3));
        printf("  %3zu MiB | VRAM     D2D: %6.2f ms (%6.2f GiB/s effective R+W=%6.2f GiB/s)\n",
               bytes >> 20, m_d2d, gib / (m_d2d * 1e-3), (2.0 * gib) / (m_d2d * 1e-3));

        CHECK_RT(cudaFree(d_b));
        CHECK_RT(cudaFree(d_a));
        CHECK_RT(cudaFreeHost(h_pin));
        free(h_page);
    }

    /* 2. cuBLAS LDS-Tiled 16x16 SGEMM & Odd-Dimension Differential Check */
    printf("\n=== 2. cuBLAS LDS-Tiled 16x16 SGEMM (25 MHz HW Event Timestamps, median of 5) ===\n");
    cublasHandle_t blas = NULL;
    CHECK_BL(cublasCreate_v2(&blas));
    cudaEvent_t ev0, ev1;
    CHECK_RT(cudaEventCreate(&ev0));
    CHECK_RT(cudaEventCreate(&ev1));

    const int dims[4] = { 256, 512, 1024, 2048 };
    for (int d = 0; d < 4; ++d) {
        int N = dims[d];
        size_t bytes = (size_t)N * (size_t)N * sizeof(float);
        float *ha = (float *)malloc(bytes);
        float *hb = (float *)malloc(bytes);
        for (size_t i = 0; i < (size_t)N * (size_t)N; ++i) {
            ha[i] = ((float)((int)(i % 17) - 8)) * 0.0625f;
            hb[i] = ((float)((int)(i % 13) - 6)) * 0.0625f;
        }
        float *da = NULL, *db = NULL, *dc = NULL;
        CHECK_RT(cudaMalloc((void **)&da, bytes));
        CHECK_RT(cudaMalloc((void **)&db, bytes));
        CHECK_RT(cudaMalloc((void **)&dc, bytes));
        CHECK_RT(cudaMemcpy(da, ha, bytes, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(db, hb, bytes, cudaMemcpyHostToDevice));

        float alpha = 1.0f, beta = 0.0f;
        /* Warmup */
        CHECK_BL(cublasSgemm_v2(blas, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, da, N, db, N, &beta, dc, N));
        CHECK_RT(cudaDeviceSynchronize());

        double runs[5];
        for (int i = 0; i < 5; ++i) {
            CHECK_RT(cudaEventRecord(ev0, NULL));
            CHECK_BL(cublasSgemm_v2(blas, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, da, N, db, N, &beta, dc, N));
            CHECK_RT(cudaEventRecord(ev1, NULL));
            CHECK_RT(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
            runs[i] = (double)ms;
        }
        double med = median5(runs);
        double gflops = (2.0 * (double)N * (double)N * (double)N) / (med * 1e6);
        printf("  SGEMM %4dx%4dx%4d | median: %7.3f ms | throughput: %8.2f GFLOP/s\n", N, N, N, med, gflops);

        CHECK_RT(cudaFree(dc));
        CHECK_RT(cudaFree(db));
        CHECK_RT(cudaFree(da));
        free(hb);
        free(ha);
    }

    /* 3. Odd-dimension SGEMM bit-exactness verification (1x1x1, 7x13x19, 33x65x49) */
    printf("\n=== 3. Odd-Dimension SGEMM Differential Verification ===\n");
    const int odd_cases[3][3] = { {1, 1, 1}, {7, 13, 19}, {33, 65, 49} };
    for (int c = 0; c < 3; ++c) {
        int M = odd_cases[c][0], N = odd_cases[c][1], K = odd_cases[c][2];
        float *ha = (float *)malloc(M * K * 4);
        float *hb = (float *)malloc(K * N * 4);
        float *hc = (float *)malloc(M * N * 4);
        for (int i = 0; i < M * K; ++i) ha[i] = (float)((i % 11) - 5) * 0.25f;
        for (int i = 0; i < K * N; ++i) hb[i] = (float)((i % 7) - 3) * 0.5f;
        float *da, *db, *dc;
        CHECK_RT(cudaMalloc((void **)&da, M * K * 4));
        CHECK_RT(cudaMalloc((void **)&db, K * N * 4));
        CHECK_RT(cudaMalloc((void **)&dc, M * N * 4));
        CHECK_RT(cudaMemcpy(da, ha, M * K * 4, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(db, hb, K * N * 4, cudaMemcpyHostToDevice));
        float alpha = 1.0f, beta = 0.0f;
        CHECK_BL(cublasSgemm_v2(blas, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, da, M, db, K, &beta, dc, M));
        CHECK_RT(cudaDeviceSynchronize());
        CHECK_RT(cudaMemcpy(hc, dc, M * N * 4, cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < M; ++i) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double)ha[i + k * M] * (double)hb[k + j * K];
                double e = fabs((double)hc[i + j * M] - acc);
                if (e > max_err) max_err = e;
            }
        }
        printf("  Odd SGEMM %2dx%2dx%2d | max_abs_err: %.3e (%s)\n",
               M, N, K, max_err, max_err == 0.0 ? "STRICT PASS" : (max_err < 1e-5 ? "NUMERICAL PASS" : "FAIL"));
        CHECK_RT(cudaFree(dc));
        CHECK_RT(cudaFree(db));
        CHECK_RT(cudaFree(da));
        free(hc);
        free(hb);
        free(ha);
        if (max_err >= 1e-5) return 1;
    }

    CHECK_RT(cudaEventDestroy(ev1));
    CHECK_RT(cudaEventDestroy(ev0));
    CHECK_BL(cublasDestroy_v2(blas));
    return 0;
}
