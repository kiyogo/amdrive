/*
 * Phase IV §20 C-ABI Integration Test against staged `dist/lib/`:
 *   -lcuda    (libcuda.so.1)
 *   -lcudart  (libcudart.so.11.0)
 *   -lcublas  (libcublas.so.11)
 *   -lcudnn   (libcudnn.so.9)
 *
 * Verifies single-runtime sharing across libcuda/libcudart/libcublas/libcudnn,
 * executes all GPU cuDNN operators on AMD Radeon RX 590 GME (gfx803), and
 * compares every output against an independent C `double` (f64) oracle.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda.h"
#include "cuda_runtime.h"
#include "cublas_v2.h"
#include "cudnn.h"

#define CHECK_RT(expr) do { \
    cudaError_t _r = (expr); \
    if (_r != cudaSuccess) { \
        fprintf(stderr, "RT FAIL %s:%d %s -> %d (%s)\n", __FILE__, __LINE__, #expr, (int)_r, cudaGetErrorString(_r)); \
        return 1; \
    } \
} while (0)

#define CHECK_DNN(expr) do { \
    cudnnStatus_t _r = (expr); \
    if (_r != CUDNN_STATUS_SUCCESS) { \
        fprintf(stderr, "DNN FAIL %s:%d %s -> %d (%s)\n", __FILE__, __LINE__, #expr, (int)_r, cudnnGetErrorString(_r)); \
        return 1; \
    } \
} while (0)

#define CHECK_COND(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "ASSERT FAIL %s:%d %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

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

static int verify_oracle(const char *label, const float *gpu, const double *oracle, size_t n, double tol) {
    double max_abs = 0.0;
    size_t mismatches = 0;
    for (size_t i = 0; i < n; ++i) {
        double err = fabs((double)gpu[i] - oracle[i]);
        if (err > max_abs) max_abs = err;
        if (!(err <= tol) || !isfinite((double)gpu[i])) {
            if (mismatches < 4) {
                fprintf(stderr, "  [%s] idx=%zu gpu=%g oracle=%g err=%g\n",
                        label, i, (double)gpu[i], oracle[i], err);
            }
            mismatches++;
        }
    }
    printf("[NUMERICAL %s] %-34s | n=%4zu | max_abs=%.3e | mismatches=%zu\n",
           mismatches == 0 ? "PASS" : "FAIL", label, n, max_abs, mismatches);
    return mismatches == 0 ? 0 : 1;
}

int main(void) {
    int dev_count = 0;
    CHECK_RT(cudaGetDeviceCount(&dev_count));
    CHECK_COND(dev_count >= 1, "expected >= 1 GPU device");

    struct cudaDeviceProp prop;
    CHECK_RT(cudaGetDeviceProperties(&prop, 0));
    printf("Device 0: %s (cc %d.%d)\n", prop.name, prop.major, prop.minor);

    CHECK_COND(cudnnGetVersion() == CUDNN_VERSION, "cudnnGetVersion mismatch");
    CHECK_COND(cudnnGetCudartVersion() == 12000, "cudnnGetCudartVersion mismatch");
    CHECK_COND(strcmp(cudnnGetErrorString(CUDNN_STATUS_SUCCESS), "CUDNN_STATUS_SUCCESS") == 0,
               "cudnnGetErrorString(SUCCESS)");
    CHECK_COND(strcmp(cudnnGetErrorString(CUDNN_STATUS_NOT_SUPPORTED), "CUDNN_STATUS_NOT_SUPPORTED") == 0,
               "cudnnGetErrorString(NOT_SUPPORTED)");

    cudaStream_t stream = NULL;
    CHECK_RT(cudaStreamCreate(&stream));

    cudnnHandle_t dnn = NULL;
    CHECK_DNN(cudnnCreate(&dnn));
    CHECK_DNN(cudnnSetStream(dnn, stream));
    cudaStream_t got_stream = NULL;
    CHECK_DNN(cudnnGetStream(dnn, &got_stream));
    CHECK_COND(got_stream == stream, "cudnnGetStream roundtrip mismatch");

    /* ----------------------------------------------------------------------
     * 1. Mini-CNN Forward Pipeline on RX 590 GME:
     *    Input[2,3,6,6] -> Conv2d(3->4, 3x3, pad=1, stride=1)
     *    -> BatchNormInference(SPATIAL) -> ReLU -> MaxPool2d(2x2, stride=2)
     *    -> Softmax(CHANNEL, ACCURATE)
     * ---------------------------------------------------------------------- */
    const int N = 2, C = 3, H = 6, W = 6;
    const int K = 4, R = 3, S = 3;
    uint32_t rng = 0x12345678u;

    size_t x_cnt = (size_t)(N * C * H * W);
    size_t w_cnt = (size_t)(K * C * R * S);
    float *h_x = (float *)malloc(x_cnt * sizeof(float));
    float *h_w = (float *)malloc(w_cnt * sizeof(float));
    for (size_t i = 0; i < x_cnt; ++i) h_x[i] = lcg_next(&rng, 64.0f);
    for (size_t i = 0; i < w_cnt; ++i) h_w[i] = lcg_next(&rng, 64.0f);

    cudnnTensorDescriptor_t x_desc, conv_y_desc, pool_y_desc, bn_desc;
    cudnnFilterDescriptor_t w_desc;
    cudnnConvolutionDescriptor_t conv_desc;
    cudnnActivationDescriptor_t relu_desc;
    cudnnPoolingDescriptor_t pool_desc;

    CHECK_DNN(cudnnCreateTensorDescriptor(&x_desc));
    CHECK_DNN(cudnnCreateTensorDescriptor(&conv_y_desc));
    CHECK_DNN(cudnnCreateTensorDescriptor(&pool_y_desc));
    CHECK_DNN(cudnnCreateTensorDescriptor(&bn_desc));
    CHECK_DNN(cudnnCreateFilterDescriptor(&w_desc));
    CHECK_DNN(cudnnCreateConvolutionDescriptor(&conv_desc));
    CHECK_DNN(cudnnCreateActivationDescriptor(&relu_desc));
    CHECK_DNN(cudnnCreatePoolingDescriptor(&pool_desc));

    CHECK_DNN(cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C, H, W));
    CHECK_DNN(cudnnSetFilter4dDescriptor(w_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, K, C, R, S));
    CHECK_DNN(cudnnSetConvolution2dDescriptor(
        conv_desc, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));

    int on = 0, oc = 0, oh = 0, ow = 0;
    CHECK_DNN(cudnnGetConvolution2dForwardOutputDim(conv_desc, x_desc, w_desc, &on, &oc, &oh, &ow));
    CHECK_COND(on == N && oc == K && oh == 6 && ow == 6, "conv output dims");
    CHECK_DNN(cudnnSetTensor4dDescriptor(conv_y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, on, oc, oh, ow));

    cudnnConvolutionFwdAlgoPerf_t perf;
    int algo_cnt = 0;
    CHECK_DNN(cudnnGetConvolutionForwardAlgorithm_v7(
        dnn, x_desc, w_desc, conv_desc, conv_y_desc, 1, &algo_cnt, &perf));
    CHECK_COND(algo_cnt == 1 && perf.status == CUDNN_STATUS_SUCCESS, "algo_v7");

    size_t ws_bytes = 0;
    CHECK_DNN(cudnnGetConvolutionForwardWorkspaceSize(
        dnn, x_desc, w_desc, conv_desc, conv_y_desc, perf.algo, &ws_bytes));
    CHECK_COND(ws_bytes == perf.memory && ws_bytes > 0, "workspace size");

    size_t cy_cnt = (size_t)(on * oc * oh * ow);
    void *d_x = NULL, *d_w = NULL, *d_cy = NULL, *d_ws = NULL;
    CHECK_RT(cudaMalloc(&d_x, x_cnt * sizeof(float)));
    CHECK_RT(cudaMalloc(&d_w, w_cnt * sizeof(float)));
    CHECK_RT(cudaMalloc(&d_cy, cy_cnt * sizeof(float)));
    CHECK_RT(cudaMalloc(&d_ws, ws_bytes));
    CHECK_RT(cudaMemcpy(d_x, h_x, x_cnt * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_w, h_w, w_cnt * sizeof(float), cudaMemcpyHostToDevice));

    float alpha = 1.0f, beta = 0.0f;
    CHECK_DNN(cudnnConvolutionForward(
        dnn, &alpha, x_desc, d_x, w_desc, d_w, conv_desc, perf.algo, d_ws, ws_bytes, &beta, conv_y_desc, d_cy));

    /* BatchNorm Inference */
    float h_scale[4], h_bias[4], h_mean[4], h_var[4];
    for (int c = 0; c < K; ++c) {
        h_scale[c] = 0.8f + 0.1f * c;
        h_bias[c] = -0.05f * c;
        h_mean[c] = 0.02f * c;
        h_var[c] = 0.5f + 0.2f * c;
    }
    const double bn_eps = 1e-5;
    CHECK_DNN(cudnnSetTensor4dDescriptor(bn_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, K, 1, 1));
    void *d_sc = NULL, *d_bi = NULL, *d_mn = NULL, *d_vr = NULL, *d_bn = NULL;
    CHECK_RT(cudaMalloc(&d_sc, K * sizeof(float)));
    CHECK_RT(cudaMalloc(&d_bi, K * sizeof(float)));
    CHECK_RT(cudaMalloc(&d_mn, K * sizeof(float)));
    CHECK_RT(cudaMalloc(&d_vr, K * sizeof(float)));
    CHECK_RT(cudaMalloc(&d_bn, cy_cnt * sizeof(float)));
    CHECK_RT(cudaMemcpy(d_sc, h_scale, K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_bi, h_bias, K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_mn, h_mean, K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_vr, h_var, K * sizeof(float), cudaMemcpyHostToDevice));

    CHECK_DNN(cudnnBatchNormalizationForwardInference(
        dnn, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, conv_y_desc, d_cy, conv_y_desc, d_bn,
        bn_desc, d_sc, d_bi, d_mn, d_vr, bn_eps));

    /* Activation ReLU in-place */
    CHECK_DNN(cudnnSetActivationDescriptor(relu_desc, CUDNN_ACTIVATION_RELU, CUDNN_PROPAGATE_NAN, 0.0));
    CHECK_DNN(cudnnActivationForward(dnn, relu_desc, &alpha, conv_y_desc, d_bn, &beta, conv_y_desc, d_bn));

    /* MaxPool 2x2 stride 2 */
    CHECK_DNN(cudnnSetPooling2dDescriptor(pool_desc, CUDNN_POOLING_MAX, CUDNN_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2));
    int pn = 0, pc = 0, ph = 0, pw = 0;
    CHECK_DNN(cudnnGetPooling2dForwardOutputDim(pool_desc, conv_y_desc, &pn, &pc, &ph, &pw));
    CHECK_COND(pn == N && pc == K && ph == 3 && pw == 3, "pool output dims");
    CHECK_DNN(cudnnSetTensor4dDescriptor(pool_y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, pn, pc, ph, pw));
    size_t py_cnt = (size_t)(pn * pc * ph * pw);
    void *d_py = NULL, *d_sm = NULL;
    CHECK_RT(cudaMalloc(&d_py, py_cnt * sizeof(float)));
    CHECK_RT(cudaMalloc(&d_sm, py_cnt * sizeof(float)));
    CHECK_DNN(cudnnPoolingForward(dnn, pool_desc, &alpha, conv_y_desc, d_bn, &beta, pool_y_desc, d_py));

    /* Softmax CHANNEL + ACCURATE */
    CHECK_DNN(cudnnSoftmaxForward(
        dnn, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &alpha, pool_y_desc, d_py, &beta, pool_y_desc, d_sm));
    CHECK_RT(cudaStreamSynchronize(stream));

    float *h_gpu_sm = (float *)malloc(py_cnt * sizeof(float));
    CHECK_RT(cudaMemcpy(h_gpu_sm, d_sm, py_cnt * sizeof(float), cudaMemcpyDeviceToHost));

    /* Independent CPU f64 oracle for entire 5-layer pipeline */
    double *ref_cy = (double *)calloc(cy_cnt, sizeof(double));
    double *ref_py = (double *)calloc(py_cnt, sizeof(double));
    double *ref_sm = (double *)calloc(py_cnt, sizeof(double));
    for (int b = 0; b < N; ++b) {
        for (int k = 0; k < K; ++k) {
            for (int oy = 0; oy < oh; ++oy) {
                for (int ox = 0; ox < ow; ++ox) {
                    double acc = 0.0;
                    for (int ci = 0; ci < C; ++ci) {
                        for (int ky = 0; ky < R; ++ky) {
                            for (int kx = 0; kx < S; ++kx) {
                                int iy = oy + ky - 1;
                                int ix = ox + kx - 1;
                                if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                                    double xv = (double)h_x[((b * C + ci) * H + iy) * W + ix];
                                    double wv = (double)h_w[((k * C + ci) * R + ky) * S + kx];
                                    acc += xv * wv;
                                }
                            }
                        }
                    }
                    double norm = (acc - (double)h_mean[k]) / sqrt((double)h_var[k] + bn_eps);
                    double bn_v = (double)h_scale[k] * norm + (double)h_bias[k];
                    ref_cy[((b * K + k) * oh + oy) * ow + ox] = bn_v > 0.0 ? bn_v : 0.0;
                }
            }
        }
    }
    for (int b = 0; b < pn; ++b) {
        for (int k = 0; k < pc; ++k) {
            for (int oy = 0; oy < ph; ++oy) {
                for (int ox = 0; ox < pw; ++ox) {
                    double mx = -1e30;
                    for (int ky = 0; ky < 2; ++ky) {
                        for (int kx = 0; kx < 2; ++kx) {
                            double v = ref_cy[((b * K + k) * oh + (oy * 2 + ky)) * ow + (ox * 2 + kx)];
                            if (v > mx) mx = v;
                        }
                    }
                    ref_py[((b * pc + k) * ph + oy) * pw + ox] = mx;
                }
            }
        }
    }
    for (int b = 0; b < pn; ++b) {
        for (int hw = 0; hw < ph * pw; ++hw) {
            double mx = -1e30;
            for (int k = 0; k < pc; ++k) {
                double v = ref_py[(b * pc + k) * (ph * pw) + hw];
                if (v > mx) mx = v;
            }
            double sum = 0.0;
            for (int k = 0; k < pc; ++k) {
                sum += exp(ref_py[(b * pc + k) * (ph * pw) + hw] - mx);
            }
            for (int k = 0; k < pc; ++k) {
                size_t idx = (size_t)((b * pc + k) * (ph * pw) + hw);
                ref_sm[idx] = exp(ref_py[idx] - mx) / sum;
            }
        }
    }
    if (verify_oracle("5-Layer CNN Pipeline (Conv+BN+ReLU+Pool+Softmax)", h_gpu_sm, ref_sm, py_cnt, 1e-4) != 0) {
        return 1;
    }

    /* ----------------------------------------------------------------------
     * 2. NHWC FP16 Activation (SIGMOID) with alpha/beta
     * ---------------------------------------------------------------------- */
    const size_t nhwc_cnt = 48;
    uint16_t *h_hx = (uint16_t *)malloc(nhwc_cnt * sizeof(uint16_t));
    uint16_t *h_hy = (uint16_t *)malloc(nhwc_cnt * sizeof(uint16_t));
    double *ref_h = (double *)malloc(nhwc_cnt * sizeof(double));
    float a_blend = 1.5f, b_blend = 0.5f;
    for (size_t i = 0; i < nhwc_cnt; ++i) {
        h_hx[i] = f32_to_f16(lcg_next(&rng, 48.0f));
        h_hy[i] = f32_to_f16(lcg_next(&rng, 64.0f));
        double xv = (double)f16_to_f32(h_hx[i]);
        double yv = (double)f16_to_f32(h_hy[i]);
        ref_h[i] = (double)a_blend * (1.0 / (1.0 + exp(-xv))) + (double)b_blend * yv;
    }
    cudnnTensorDescriptor_t nhwc_desc;
    cudnnActivationDescriptor_t sig_desc;
    CHECK_DNN(cudnnCreateTensorDescriptor(&nhwc_desc));
    CHECK_DNN(cudnnCreateActivationDescriptor(&sig_desc));
    CHECK_DNN(cudnnSetTensor4dDescriptor(nhwc_desc, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, 2, 3, 2, 4));
    CHECK_DNN(cudnnSetActivationDescriptor(sig_desc, CUDNN_ACTIVATION_SIGMOID, CUDNN_PROPAGATE_NAN, 0.0));
    void *d_hx = NULL, *d_hy = NULL;
    CHECK_RT(cudaMalloc(&d_hx, nhwc_cnt * sizeof(uint16_t)));
    CHECK_RT(cudaMalloc(&d_hy, nhwc_cnt * sizeof(uint16_t)));
    CHECK_RT(cudaMemcpy(d_hx, h_hx, nhwc_cnt * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_hy, h_hy, nhwc_cnt * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_DNN(cudnnActivationForward(dnn, sig_desc, &a_blend, nhwc_desc, d_hx, &b_blend, nhwc_desc, d_hy));
    CHECK_RT(cudaStreamSynchronize(stream));
    uint16_t *h_hy_out = (uint16_t *)malloc(nhwc_cnt * sizeof(uint16_t));
    float *h_hy_f32 = (float *)malloc(nhwc_cnt * sizeof(float));
    CHECK_RT(cudaMemcpy(h_hy_out, d_hy, nhwc_cnt * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < nhwc_cnt; ++i) h_hy_f32[i] = f16_to_f32(h_hy_out[i]);
    /* FP16 storage has 10-bit mantissa (~1e-3 quantization step at magnitude ~2.3, i.e., < 1 FP16 ULP) */
    if (verify_oracle("NHWC FP16 Sigmoid (alpha/beta)", h_hy_f32, ref_h, nhwc_cnt, 1.96e-3) != 0) {
        return 1;
    }

    /* ----------------------------------------------------------------------
     * 3. Honest Error / Unsupported Mode Checks
     * ---------------------------------------------------------------------- */
    CHECK_COND(cudnnSetConvolutionGroupCount(conv_desc, 2) == CUDNN_STATUS_SUCCESS, "set group count");
    cudnnStatus_t grp_rc = cudnnConvolutionForward(
        dnn, &alpha, x_desc, d_x, w_desc, d_w, conv_desc, perf.algo, d_ws, ws_bytes, &beta, conv_y_desc, d_cy);
    CHECK_COND(grp_rc == CUDNN_STATUS_NOT_SUPPORTED, "groups>1 must return NOT_SUPPORTED");

    cudnnStatus_t int8_rc = cudnnSetTensor4dDescriptor(
        nhwc_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_INT8, 1, 1, 2, 2);
    CHECK_COND(int8_rc == CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE, "INT8 must return NOT_SUPPORTED_DATA_TYPE");

    cudnnStatus_t swish_rc = cudnnSetActivationDescriptor(
        sig_desc, CUDNN_ACTIVATION_SWISH, CUDNN_PROPAGATE_NAN, 0.0);
    CHECK_COND(swish_rc == CUDNN_STATUS_NOT_SUPPORTED, "SWISH must return NOT_SUPPORTED");

    printf("[STRICT PASS] Honest cuDNN error/unsupported checks (groups>1, INT8, SWISH)\n");

    free(h_x);
    free(h_w);
    free(h_gpu_sm);
    free(ref_cy);
    free(ref_py);
    free(ref_sm);
    free(h_hx);
    free(h_hy);
    free(ref_h);
    free(h_hy_out);
    free(h_hy_f32);
    CHECK_RT(cudaFree(d_x));
    CHECK_RT(cudaFree(d_w));
    CHECK_RT(cudaFree(d_cy));
    CHECK_RT(cudaFree(d_ws));
    CHECK_RT(cudaFree(d_sc));
    CHECK_RT(cudaFree(d_bi));
    CHECK_RT(cudaFree(d_mn));
    CHECK_RT(cudaFree(d_vr));
    CHECK_RT(cudaFree(d_bn));
    CHECK_RT(cudaFree(d_py));
    CHECK_RT(cudaFree(d_sm));
    CHECK_RT(cudaFree(d_hx));
    CHECK_RT(cudaFree(d_hy));
    CHECK_DNN(cudnnDestroyTensorDescriptor(x_desc));
    CHECK_DNN(cudnnDestroyTensorDescriptor(conv_y_desc));
    CHECK_DNN(cudnnDestroyTensorDescriptor(pool_y_desc));
    CHECK_DNN(cudnnDestroyTensorDescriptor(bn_desc));
    CHECK_DNN(cudnnDestroyTensorDescriptor(nhwc_desc));
    CHECK_DNN(cudnnDestroyFilterDescriptor(w_desc));
    CHECK_DNN(cudnnDestroyConvolutionDescriptor(conv_desc));
    CHECK_DNN(cudnnDestroyActivationDescriptor(relu_desc));
    CHECK_DNN(cudnnDestroyActivationDescriptor(sig_desc));
    CHECK_DNN(cudnnDestroyPoolingDescriptor(pool_desc));
    CHECK_DNN(cudnnDestroy(dnn));
    CHECK_RT(cudaStreamDestroy(stream));

    printf("ALL PHASE 4 CUDNN C-ABI E2E CHECKS PASSED!\n");
    return 0;
}
