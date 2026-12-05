# cuDNN 9 Foundation Report (`amdrive-cudnn`, Phase IV §20)

- **Date:** 2026-12-05
- **Target Hardware:** AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, Polaris 10 / GCN 4.0 `gfx803`, 36 active CUs, 8 GiB VRAM)
- **Status:** **`HARDWARE_PASS`** (Core cuDNN 9 forward inference operators verified live on RX 590 GME against independent `f64` oracles; unsupported modes honestly return `CUDNN_STATUS_NOT_SUPPORTED*`)

---

## 1. Architecture & ABI Compliance

- **Crate:** `crates/amdrive-cudnn` (`rlib` + `cdylib`)
- **C Header & Version Script:** [`include/cudnn.h`](../include/cudnn.h), [`tools/abi/libcudnn.ver`](../tools/abi/libcudnn.ver)
- **Staged Shared Library:** `dist/lib/libcudnn.so.9` (`DT_SONAME=libcudnn.so.9`, `DT_NEEDED=libcuda.so.1`, `DT_NEEDED=libcublas.so.11`, `DT_RUNPATH=$ORIGIN`, symlinked from `libcudnn.so`)
- **Exported Symbols:** **40** `cudnn*` C-ABI symbols (verified via `nm -D --defined-only dist/lib/libcudnn.so.9 | grep -c ' T cudnn'`).
- **Dual Feature Modes:**
  - `static-driver` (default for `cargo test --workspace`): links `amdrive-cuda` and `amdrive-cublas` as Rust rlibs.
  - `dynamic-driver` (used by `tools/build_cuda_abi_libs.sh`): links dynamically against `libcuda.so.1` and `libcublas.so.11` so the entire process shares **one** `DriverRuntime` and `CUcontext` (zero duplicate runtime initialization).
- **cuDNN 9 ABI Alignment:**
  - Verified against `chelsea0x3b/cudarc@ec1cac71` (`cudnn-09010` / `cudnn-09021`) and `vosen/ZLUDA@eb89ae3b` (`cuda_types/src/cudnn9.rs`).
  - Uses authentic cuDNN 9 `cudnnStatus_t` codes (`CUDNN_STATUS_SUCCESS = 0`, `CUDNN_STATUS_NOT_INITIALIZED = 1001`, `CUDNN_STATUS_BAD_PARAM = 2000`, `CUDNN_STATUS_BAD_PARAM_NULL_POINTER = 2002`, `CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT = 2006`, `CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH = 2008`, `CUDNN_STATUS_NOT_SUPPORTED = 3000`, `CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE = 3003`, `CUDNN_STATUS_NOT_SUPPORTED_LAYOUT = 3004`, `CUDNN_STATUS_INTERNAL_ERROR = 4000`, `CUDNN_STATUS_EXECUTION_FAILED_* = 5000..5002`).
  - `cudnnGetVersion() == 90100` (`9.1.0`), `cudnnGetCudartVersion() == 12000`.

---

## 2. GPU Execution Pipeline (Zero CPU Compute Fallback)

Every operator executes 100% on the RX 590 GME via PTX 7.0 kernels (`crates/amdrive-cudnn/src/kernels.rs`, compiled by `amdrive-ptx` -> AMDGPU LLVM IR + SPIR-V 1.5) and `cublasSgemm_v2` (`amdrive-cublas` 64×64 register-blocked LDS GEMM):

1. **Format & Precision Staging (`FP32` / `FP16`, `NCHW` / `NHWC`):**
   - `amdrive_cudnn_f16_to_f32` / `amdrive_cudnn_f32_to_f16`: hardware `cvt.f32.f16` / `cvt.rn.f16.f32` (`v_cvt_f32_f16` / `v_cvt_f16_f32` on Polaris `gfx803`).
   - `amdrive_cudnn_reorder_4d_f32`: GPU `NCHW <-> NHWC` permutation kernel.
2. **2D Convolution (`cudnnConvolutionForward`):**
   - Computes exact output dims via `cudnnGetConvolution2dForwardOutputDim`, reports algorithm via `cudnnGetConvolutionForwardAlgorithm_v7` (`CUDNN_CONVOLUTION_FWD_ALGO_GEMM`), and workspace bounds via `cudnnGetConvolutionForwardWorkspaceSize` (`C * R * S * H_out * W_out * 4` bytes).
   - Executes GPU `amdrive_cudnn_im2col_f32` (arbitrary `pad_h/w`, `stride_h/w`, `dilation_h/w`, `CUDNN_CROSS_CORRELATION` and flipped `CUDNN_CONVOLUTION`) followed by `cublasSgemm_v2` with native `alpha` / `beta` accumulation (`Y^T[HW_out, K] = alpha * Col^T[HW_out, CRS] * W^T[CRS, K] + beta * Y^T`).
3. **Activations (`cudnnActivationForward`):**
   - GPU `amdrive_cudnn_activation_f32` supporting `SIGMOID`, `RELU`, `TANH` (overflow-safe clamping for `|x| >= 10`), `CLIPPED_RELU`, `ELU`, `IDENTITY`, with `beta == 0` NaN-safe `alpha * act(x) + beta * y` blending.
4. **2D Pooling (`cudnnPoolingForward`):**
   - GPU `amdrive_cudnn_pooling_f32` supporting `MAX`, `MAX_DETERMINISTIC`, `AVERAGE_COUNT_INCLUDE_PADDING`, and `AVERAGE_COUNT_EXCLUDE_PADDING` with `alpha`/`beta` scaling.
5. **Normalization (`cudnnBatchNormalizationForwardInference` & `cudnnSoftmaxForward`):**
   - GPU `amdrive_cudnn_batchnorm_infer_f32`: `SPATIAL`, `SPATIAL_PERSISTENT`, and `PER_ACTIVATION` modes (`alpha * (scale * (x - mean) * rsqrt(var + eps) + bias) + beta * y`).
   - GPU `amdrive_cudnn_softmax_f32`: `INSTANCE` and `CHANNEL` modes with `FAST`, `ACCURATE` (max-shifted), and `LOG` (max-shifted log-softmax) algorithms.

---

## 3. Differential Verification Results on RX 590 GME

### 3.1 Rust Workspace Test (`cargo test -p amdrive-cudnn`)

All operators compared against independent `f64` CPU oracles (`exceeding=0` on every test):

| Operator / Case | Elements (`n`) | Max Abs Error | Max Rel Error | Verdict |
|---|---:|---:|---:|---|
| `Activation RELU` (FP32, `alpha=1.5, beta=0.25`) | 128 | `2.98e-8` | `9.54e-7` | `NUMERICAL PASS` |
| `Activation CLIPPED_RELU` (FP32, `coef=1.25`) | 128 | `2.98e-8` | `9.54e-7` | `NUMERICAL PASS` |
| `Activation SIGMOID` (FP32) | 128 | `1.79e-7` | `9.98e-7` | `NUMERICAL PASS` |
| `Activation TANH` (FP32) | 128 | `1.19e-7` | `6.94e-6` | `NUMERICAL PASS` |
| `Activation ELU` (FP32) | 128 | `1.19e-7` | `9.54e-7` | `NUMERICAL PASS` |
| `Activation IDENTITY` (FP32) | 128 | `2.98e-8` | `9.54e-7` | `NUMERICAL PASS` |
| `Conv2d NCHW` (`pad=1, stride=(2,1), dil=(1,2), alpha=1.25, beta=0.5`) | 128 | `0.00e0` | `0.00e0` | `NUMERICAL PASS` |
| `Pooling MAX` (3×3, pad=1, stride=2) | 36 | `0.00e0` | `0.00e0` | `NUMERICAL PASS` |
| `Pooling AVG_INCLUDE_PADDING` | 36 | `1.19e-7` | `9.92e-8` | `NUMERICAL PASS` |
| `Pooling AVG_EXCLUDE_PADDING` | 36 | `2.38e-7` | `1.09e-7` | `NUMERICAL PASS` |
| `BatchNormInference SPATIAL` (`eps=1e-5`) | 72 | `2.38e-7` | `8.80e-7` | `NUMERICAL PASS` |
| `Softmax CHANNEL ACCURATE` | 72 | `5.96e-8` | `3.58e-7` | `NUMERICAL PASS` |
| `Softmax INSTANCE LOG` | 72 | `4.77e-7` | `2.53e-7` | `NUMERICAL PASS` |
| `NHWC FP16 ReLU` | 72 | `0.00e0` | `0.00e0` | `NUMERICAL PASS` |

### 3.2 Standalone C-ABI E2E (`tests/c-abi/phase4_cudnn_e2e.c`)

Linked dynamically against `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11, libcudnn.so.9}` on RX 590 GME:
- **5-Layer CNN Pipeline (`Conv2d -> BatchNormInference -> ReLU -> MaxPool2d -> Softmax`):** `n=72`, `max_abs=1.270e-07`, `mismatches=0` -> **`NUMERICAL PASS`**
- **NHWC FP16 Sigmoid (`alpha=1.5, beta=0.5`):** `n=48`, `max_abs=1.579e-03` (< 1 FP16 ULP at magnitude `~2.3`), `mismatches=0` -> **`NUMERICAL PASS`**
- **Error / Unsupported Mode Verification (`groups > 1`, `CUDNN_DATA_INT8`, `CUDNN_ACTIVATION_SWISH`):** -> **`STRICT PASS`**

---

## 4. Honest Gaps & Unsupported Surfaces

- **Convolution:** `groupCount > 1` (grouped/depthwise), 3D/ND convolutions (`nbDims != 4`), `FFT`/`WINOGRAD`/`DIRECT` specialized algorithms, and backward convolution (`cudnnConvolutionBackwardData`/`Filter`) return `CUDNN_STATUS_NOT_SUPPORTED` (or are not yet exported).
- **Data Types & Layouts:** `INT8`, `INT8x4`, `INT8x32`, `BF16`, `FP8`, `FP64`, and non-packed strided 4D tensors return `CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE` or `CUDNN_STATUS_NOT_SUPPORTED_LAYOUT`.
- **cuDNN v9 Graph / Backend API (`cudnnBackend*`):** Not yet implemented; needed later for PyTorch cuDNN SDPA / fused Conv-Bias-Act graph execution plans.
- **Training / Backward Ops:** `cudnnActivationBackward`, `cudnnPoolingBackward`, `cudnnBatchNormalizationForwardTraining` / `Backward`, and `cudnnSoftmaxBackward` are not yet implemented.
