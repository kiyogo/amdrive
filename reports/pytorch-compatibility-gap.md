# PyTorch CUDA Compatibility Gap Report (Milestone G)

- **Date:** 2026-12-03
- **Audited Upstream Commit:** `pytorch/pytorch@c9eda4ee05e949a9f37e26226612fb28a8491fcf` (BSD-3-Clause)
- **Target Hardware:** AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, Polaris 10 / GCN 4.0 `gfx803`, 36 active CUs, 8 GiB VRAM)
- **Milestone G Status:** **`BLOCKED`** (Researched & specified; host does not have `torch` installed and `amdrive` does not yet implement the required CUDA 12 math library ecosystem, VMM allocator, or Warp-32 PTX lowering)

---

## 1. Machine-Verified Upstream PyTorch CUDA Surface Audit

A static scan of **293** CUDA core/ATen files under `c10/cuda/` and `aten/src/ATen/cuda/` at commit `c9eda4ee05e949a9f37e26226612fb28a8491fcf` (excluding `aten/src/ATen/native/cudnn/` & `cufft`/`curand` native kernels, which add further library calls) shows the full breadth of PyTorch's CUDA dependency surface compared against `amdrive`'s current isolated `dist/lib/` exports (`90` Driver, `45` Runtime, `17` cuBLAS):

| Library / Subsystem | SONAME Expected (PyTorch cu118 / cu12x) | Distinct APIs in `c10/cuda` + `ATen/cuda` | `amdrive` Status | Gap Assessment |
|---|---|---:|---|---|
| CUDA Driver | `libcuda.so.1` | 28 | **Partial (90 exports)** | Missing `cuMemCreate`/`cuMemAddressReserve`/`cuMemMap`/`cuMemSetAccess` (VMM `expandable_segments`), `cuLaunchCooperativeKernel`, IPC handles |
| CUDA Runtime | `libcudart.so.11.0` / `libcudart.so.12` | 87 | **Partial (45 exports)** | Missing `cudaMallocAsync`/`cudaFreeAsync`/MemPools, CUDA Graphs, `cudaDeviceGetStreamPriorityRange`, `cudaFuncSetAttribute`, `cudaMemcpy2DAsync`/`3DAsync`, `cudaIpc*` |
| cuBLAS | `libcublas.so.11` / `libcublas.so.12` | 57 | **Partial (17 exports)** | Missing FP64/Complex (`Dgemm`/`Cgemm`/`Zgemm`), `GemmBatchedEx`/`GemmStridedBatchedEx`, triangular/batched LU/QR (`Trsm`/`Getrf`/`Geqrf`), workspace control |
| cuBLASLt | `libcublasLt.so.11` / `libcublasLt.so.12` | 18 | **Not Implemented (0)** | Required for `torch.nn.Linear` / `_scaled_mm` / epilogue fusion (Bias + GELU/ReLU) on modern PyTorch |
| cuDNN | `libcudnn.so.8` / `libcudnn.so.9` | 4 (+ hundreds in `native/cudnn/`) | **Not Implemented (0)** | Required for `Conv2d`, `BatchNorm`, `RNN`, and cuDNN SDPA unless `torch.backends.cudnn.enabled = False` |
| cuSPARSE | `libcusparse.so.11` / `libcusparse.so.12` | 64 | **Not Implemented (0)** | Required by `torch.sparse` / CSR/BSR ops (`ATen/cuda` links directly!) |
| cuFFT / cuRAND / cuSOLVER | `libcufft.so` / `libcurand.so` / `libcusolver.so` | Linked by `libtorch_cuda.so` | **Not Implemented (0)** | Required at `dlopen` time by upstream `libtorch_cuda.so` wheels (`DT_NEEDED` symbols) |
| NVRTC | `libnvrtc.so.11.2` / `libnvrtc.so.12` | 2 (+ TorchInductor/nvFuser) | **Not Implemented (0)** | Runtime CUDA C++ -> PTX compilation for JIT kernels |
| NCCL | `libnccl.so.2` | Distributed only | **Not Implemented (0)** | Not needed for single-GPU RX 590 inference |

---

## 2. Critical Technical Blockers for Running Unmodified PyTorch on `amdrive`

### 2.1 Binary Format & SASS CUBIN vs PTX Fatbinaries
- Official PyTorch pip wheels ship fatbinaries containing **NVIDIA SASS CUBINs** for architectures `sm_50..sm_90` (cu118) or `sm_70..sm_120` (cu126+), and typically embed **PTX only for the highest compiled architecture** (e.g. `sm_90` / PTX ISA 8.x) compressed with **ZSTD** (`flags & 0x4000`) or **LZ4** (`flags & 0x2000`).
- `amdrive-ptx` currently supports uncompressed & **LZ4** fatbinary PTX (Milestone C/Step 7), and honestly returns `CUDA_ERROR_NO_BINARY_FOR_GPU` for SASS-only fatbinaries and `CUDA_ERROR_NOT_SUPPORTED` for ZSTD-compressed fatbinaries.
- Running official PyTorch wheels requires: (a) ZSTD fatbinary decompression, (b) PTX 8.x parser coverage, and (c) forcing PTX JIT fallback cleanly (just like ZLUDA does by advertising a compute capability higher than the embedded CUBINs or filtering CUBINs so PyTorch falls back to embedded PTX).

### 2.2 `CUDACachingAllocator` Memory Lifecycle (`c10/cuda/CUDACachingAllocator.cpp`)
- PyTorch's default native caching allocator uses `cudaMalloc`/`cudaFree`, `cudaMemGetInfo`, `cudaStreamQuery`, `cudaEventCreateWithFlags(cudaEventDisableTiming)`, `cudaEventRecord`, `cudaEventQuery`, `cudaStreamWaitEvent`, and `cudaDeviceGetAttribute`. Most of these primitives now exist in `amdrive-cudart`!
- However, modern PyTorch features also require:
  - **`expandable_segments:True`:** Driver VMM APIs (`cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, `cuMemUnmap`, `cuMemRelease`).
  - **`backend:cudaMallocAsync`:** Stream-ordered memory pool APIs (`cudaMallocAsync`, `cudaFreeAsync`, `cudaDeviceGetDefaultMemPool`, `cudaMemPoolSetAttribute`).
  - **Pinned host transfers:** `cudaHostRegister` / `cudaHostUnregister` (for `tensor.pin_memory()` on existing NumPy/CPU buffers).

### 2.3 Warp-32 Intrinsics & ATen Elementwise/Reduction Kernels
- ATen's core `ReduceOps.cuh`, `Sort.cuh`, `SoftMax.cu`, `LayerNormKernel.cu`, and `IndexKernel.cu` unconditionally assume `WARP_SIZE == 32` and emit `shfl.sync.{down,up,bfly,idx}`, `vote.{ballot,any,all}.sync`, `bar.warp.sync`, `brev.b32`, `popc.b32`, `clz.b32`, and `bfi`/`bfe` PTX instructions.
- On Polaris `gfx803` (strictly Wave64 hardware), these require a full Wave64-emulated Warp-32 lowering pass in `amdrive-ptx`.

### 2.4 `gfx803` Hardware Limitations vs Modern PyTorch Defaults
- **No native FP16 ALU (`v12.shaderFloat16 = 0` on RX 590 GME):** FP16 tensors can be stored in VRAM and converted via hardware `v_cvt_f32_f16`/`v_cvt_f16_f32`, but arithmetic runs in FP32.
- **No native BF16 or Tensor Cores:** `torch.cuda.is_bf16_supported()` MUST return `False` (consistent with `cc 6.1` reported by `amdrive`), and TF32 / `mma.sync` paths must stay disabled.
- **Dynamic Library Loader Requirements:** Prebuilt `libtorch_cuda.so` hard-links `DT_NEEDED` entries for `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, `libcudnn.so.9`, `libcufft.so.11`, `libcurand.so.10`, `libcusparse.so.12`, `libcusolver.so.11`. Every missing SONAME fails at `import torch` before any kernel executes.

---

## 3. Staged Engineering Plan to Unblock Milestone G

1. **Stage G1 (Minimal `import torch` + `torch.cuda.is_available()` + `a + b` + `a @ b`):**
   - Implement ZSTD fatbinary decompression + Wave64-emulated Warp-32 PTX lowering (`shfl.sync`, `vote.sync`, `bar.warp.sync`, bit-manipulation ops).
   - Provide CUDA 12 SONAME shims (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12` routed to `amdrive-cublas`) and honest `NOT_SUPPORTED`-returning stub SONAMEs only for unused optional libraries during source-built minimal PyTorch testing (never returning fake `SUCCESS`).
   - Add `cudaHostRegister`/`Unregister`, `cudaFuncGetAttributes`/`SetAttribute`, `cudaDeviceGetStreamPriorityRange`, `cudaMemcpy2DAsync`.
2. **Stage G2 (Neural Network Layers: `Linear`, `LayerNorm`, `Softmax`, `Conv2d`):**
   - Implement `libcublasLt` GEMM + epilogue fusion and either `torch.backends.cudnn.enabled=False` ATen native `im2col` + GEMM convolutions or a minimal Rust `libcudnn` Conv2d/GroupNorm implementation backed by `amdrive-cublas`.
3. **Stage G3 (Memory Efficiency):**
   - Implement Driver VMM (`cuMem*`) or `cudaMallocAsync` pool semantics for `CUDACachingAllocator`.
