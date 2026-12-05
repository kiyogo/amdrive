# PyTorch & ComfyUI Readiness Plan (Phase IV §19)

- **Date:** 2026-12-05
- **Target Hardware:** AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, Polaris 10 / `gfx803`, 36 CUs, 8 GiB VRAM, cc `6.1`)
- **Audited Upstreams:**
  - `pytorch/pytorch@c9eda4ee05e949a9f37e26226612fb28a8491fcf` (BSD-3-Clause)
  - `Comfy-Org/ComfyUI@82994d9cb928d3d88cbf1c0e02d87a715aca6398` (GPL-3.0)
- **Overall Milestone G (PyTorch) / Milestone H (ComfyUI) Status:** **`BLOCKED`** (Foundations actively landing in Phase IV; host lacks `torch` wheel & CUDA 12 SONAME suite not yet built)

---

## 1. Phase IV Progress Against PyTorch Dependency Stack

| Layer / Component | Required by PyTorch | Phase IV Status | Concrete Evidence / Remaining Gap |
|---|---|---|---|
| **cuDNN 9 Foundation (`libcudnn.so.9`)** | `Conv2d`, `BatchNorm`, `Pooling`, `Activation`, `Softmax` | **`IMPLEMENTED` & `HARDWARE_PASS` (Core v9 Ops)** | `crates/amdrive-cudnn` + `dist/lib/libcudnn.so.9` (40 exports). Real GPU PTX + `cublasSgemm_v2` verified on RX 590 GME (`NUMERICAL PASS`, `max_abs <= 4.77e-7` FP32). Missing: backward ops, `groups > 1`, cuDNN v9 Graph/Backend API (`cudnnBackend*`) used by cuDNN SDPA. |
| **cuBLAS & cuBLASLt (`libcublas*.so.11`)** | `torch.nn.Linear`, `bmm`, `matmul`, `_scaled_mm` | **Partial (`HARDWARE_PASS` for 11.x subset)** | `libcublas.so.11` (22 exports) & `libcublasLt.so.11` (20 exports) pass live RX 590 tests. Missing: `.12` SONAMEs, `cublasDgemm`/`Cgemm`/`Zgemm`, `cublasLt` `GELU` epilogue. |
| **Driver VMM, MemPools & Graphs** | `expandable_segments`, `cudaMallocAsync`, `CUDAGraph` | **In Progress (Phase IV §§11–13)** | Required by `CUDACachingAllocator` and `torch.cuda.CUDAGraph`. |
| **PTX Compiler (Warp-32 & ZSTD Fatbin)** | `ATen` reductions/sort/softmax, `cu12x` pip wheels | **In Progress (Phase IV §§3–10)** | `ATen` relies on `shfl.sync`, `vote.sync`, `bar.warp.sync`, bit-ops, and ZSTD-compressed fatbinaries (`flags & 0x4000`). |
| **CUDA 12 Runtime / BLAS SONAMEs** | `libtorch_cuda.so` `DT_NEEDED` resolution | **`NOT_STARTED` (Specified in §14)** | `libcudart.so.12` (`cudaGetDeviceProperties_v2`, 3-arg `cudaGraphInstantiate`), `libcublas.so.12`, `libcublasLt.so.12` must be built cleanly (never symlinked from `.11`). |
| **Secondary CUDA Math Libraries** | `libtorch_cuda.so` `dlopen` (`DT_NEEDED`) | **`NOT_STARTED`** | `libcufft.so.11`, `libcurand.so.10`, `libcusparse.so.12`, `libcusolver.so.11` (and `libnvrtc.so.12` for `torch.compile`). |

---

## 2. Prioritized Roadmap to Unblock PyTorch & ComfyUI

### Priority 0 — `import torch` & Tensor Arithmetic (`Stage G1`)
1. Merge Phase IV `compiler-ptx` (Warp-32 Wave64 lowering + ZSTD fatbin decompression) and `cuda-vmm-graph` (VMM/MemPools/Graphs + `cuGetProcAddress_v2`).
2. Implement true CUDA 12 ABI cdylib targets:
   - `libcudart.so.12` with exact 95-field `cudaDeviceProp` in `cudaGetDeviceProperties_v2` and 3-arg `cudaGraphInstantiate`.
   - `libcublas.so.12` and `libcublasLt.so.12` exposing CUDA 12 `VERDEF` tags and `GELU` epilogue support.
3. Add minimal, honest math-library crates (`amdrive-curand`, `amdrive-cufft`, `amdrive-cusparse`, `amdrive-cusolver`) returning `*_STATUS_NOT_SUPPORTED` for unimplemented routines so `dlopen("libtorch_cuda.so")` succeeds without fake `SUCCESS` stubs; prioritize `curandCreateGenerator`/`curandGenerateUniform`/`curandGenerateNormal` for PyTorch RNG if needed (note: PyTorch primarily uses its own Philox PTX kernels via `torch.randn`).

### Priority 1 — Neural Network Inference (`Stage G2`: `Linear`, `Conv2d`, `GroupNorm`, `Softmax`)
1. Extend `amdrive-cudnn` (`libcudnn.so.9`):
   - Add `groups > 1` grouped/depthwise convolution support (used in MobileNet/ConvNeXt/grouped UNet blocks).
   - Add `cudnnConvolutionBiasActivationForward` and v9 `cudnnBackend*` minimal plan execution if PyTorch cu12x routes `Conv2d` through Backend API (otherwise `torch.backends.cudnn.enabled = True` v8/v9 legacy path uses `cudnnConvolutionForward`, `cudnnBatchNormalizationForwardInference`, `cudnnPoolingForward`, `cudnnActivationForward`, `cudnnSoftmaxForward` — all implemented in Phase IV §20!).
   - Keep `torch.backends.cuda.enable_cudnn_sdp(False)` or return `CUDNN_STATUS_NOT_SUPPORTED` for cuDNN SDPA graph patterns so PyTorch cleanly selects the math SDPA backend (`attention_pytorch` / `attention_sub_quad`).
2. Add `CUBLASLT_EPILOGUE_GELU` / `GELU_BIAS` to `amdrive-cublaslt` for Transformer MLP fusion.

### Priority 2 — ComfyUI SD 1.5 End-to-End Validation (`Stage H`)
- **Hardware constraint on RX 590 GME (`gfx803`, cc `6.1`, 8 GiB VRAM):**
  - `v12.shaderFloat16 = 0` -> FP16 storage works via `v_cvt_f32_f16`/`v_cvt_f16_f32`, arithmetic runs in FP32.
  - `is_bf16_supported() == False` (`cc 6.1`).
  - Target initial ComfyUI validation command (once Stage G1+G2 complete):
    `python main.py --force-fp32 --use-quad-cross-attention --disable-xformers` on **SD 1.5 (512×512)** (~4.0 GiB weights, fits in 8 GiB VRAM) with deterministic seed differential comparison against CPU PyTorch / Mesa RADV Vulkan.

---

## 3. Honest Readiness Verdict

- **What works today on live RX 590 GME:** `libcudnn.so.9` forward inference primitives (`Conv2d`, `Activation`, `Pooling`, `BatchNormInference`, `Softmax`, `NCHW`/`NHWC`, `FP32`/`FP16`) + `libcuda.so.1` + `libcudart.so.11.0` + `libcublas.so.11` + `libcublasLt.so.11`.
- **What blocks `import torch` right now:** Missing CUDA 12 SONAMEs (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, `libcufft.so.11`, `libcurand.so.10`, `libcusparse.so.12`, `libcusolver.so.11`), ZSTD fatbin + Warp-32 PTX completion, and `torch` wheel installation in the test environment.
