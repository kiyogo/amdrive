# CUDA 11 vs CUDA 12 ABI Differential Matrix (Phase IV §14)

- **Date:** 2026-12-05
- **Target Hardware:** AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, Polaris 10 / `gfx803`, cc `6.1`)
- **Primary Reference Evidence:**
  - `chelsea0x3b/cudarc@ec1cac71dab29498240704a9e4a264fbbec19495` (`src/{driver,runtime,cublaslt,cudnn}/sys/mod.rs`)
  - `vosen/ZLUDA@eb89ae3b23b2abaf8480e496fdd5d51f0651d330` (`cuda_types/src/cudnn9.rs`)
  - `pytorch/pytorch@c9eda4ee05e949a9f37e26226612fb28a8491fcf` (`c10/cuda/`, `aten/src/ATen/cuda/`)
  - Local `amdrive` implementation (`crates/amdrive-{cuda,cudart,cublas,cublaslt,cudnn}/`, `tools/build_cuda_abi_libs.sh`)

> [!IMPORTANT]
> **No Fake Symlinks Policy:** CUDA 11 (`libcudart.so.11.0`, `libcublas.so.11`, `libcublasLt.so.11`, `libcudnn.so.8`) and CUDA 12 (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, `libcudnn.so.9`) are **ABI-incompatible across major versions**. Symlinking `*.so.12` to `*.so.11` causes stack corruption (`cudaDeviceProp` size/offset mismatch), signature mismatch (`cudaGraphInstantiate`, `cuGetProcAddress_v2`), and enum numeric mismatch (`cudnnStatus_t` in cuDNN 8 vs 9). Every CUDA 12 SONAME must be built with its exact CUDA 12 ABI signatures and `VERDEF` tags.

---

## 1. ELF `SONAME`, `DT_NEEDED` & `VERDEF` Matrix

| Library | CUDA 11 SONAME / VERDEF | CUDA 12 SONAME / VERDEF | `amdrive` Current `dist/lib/` Status | Required Action for Unmodified CUDA 12 Wheels |
|---|---|---|---|---|
| **CUDA Driver** | `libcuda.so.1` | `libcuda.so.1` (R525+ entrypoints) | **Present** (`libcuda.so.1`, 90 `cu*` exports) | Add `cuGetProcAddress_v2`, `cuCtxCreate_v4`, VMM (`cuMemCreate` et al.), `cuGraph*` |
| **CUDA Runtime** | `libcudart.so.11.0` (`VERDEF`: `libcudart.so.11.0`) | `libcudart.so.12` (`VERDEF`: `libcudart.so.12`) | **CUDA 11.0 present** (58 exports); CUDA 12 **Not Built** | Dedicated `libcudart.so.12` cdylib/version-script with `cudaGetDeviceProperties_v2` & 3-arg `cudaGraphInstantiate` |
| **cuBLAS** | `libcublas.so.11` | `libcublas.so.12` | **CUDA 11 present** (22 exports); CUDA 12 **Not Built** | Separate `libcublas.so.12` SONAME + `VERDEF`, plus `Dgemm`/`Gemm*Ex`/workspace/batched BLAS gaps |
| **cuBLASLt** | `libcublasLt.so.11` | `libcublasLt.so.12` | **CUDA 11 present** (20 exports); CUDA 12 **Not Built** | Separate `libcublasLt.so.12` SONAME + CUDA 12 attributes (`31..41`) & `GELU` epilogues |
| **cuDNN** | `libcudnn.so.8` (`cudnnStatus_t` `0..14`) | `libcudnn.so.9` (`cudnnStatus_t` `0, 1001..5004`) | **`libcudnn.so.9` BUILT** (`amdrive-cudnn`, 40 exports) | Expand beyond Phase IV §20 core ops (backward ops, RNN/SDPA, v9 graph backend) |
| **cuFFT / cuRAND / cuSPARSE / cuSOLVER** | `libcufft.so.10`, `libcurand.so.10`, `libcusparse.so.11`, `libcusolver.so.11` | `libcufft.so.11`, `libcurand.so.10`, `libcusparse.so.12`, `libcusolver.so.11` | **Not Implemented (0)** | Required by `libtorch_cuda.so` `DT_NEEDED` at `dlopen` time |
| **NVRTC** | `libnvrtc.so.11.2` | `libnvrtc.so.12` | **Not Implemented (0)** | Required for TorchInductor / runtime CUDA C++ JIT |

---

## 2. Exact C-ABI Breaking Changes: CUDA 11 vs CUDA 12

### 2.1 `cudaGetDeviceProperties` vs `cudaGetDeviceProperties_v2` (`libcudart.so.12`)

Inspection of `chelsea0x3b/cudarc@ec1cac71` (`src/runtime/sys/mod.rs`) confirms:
- **CUDA 11.4–11.8 (`cudaGetDeviceProperties`):** `struct cudaDeviceProp` contains **81 fields**, ending at `reservedSharedMemPerBlock: usize`.
- **CUDA 12.0–12.9 (`cudaGetDeviceProperties_v2`):** CUDA 12 removes the default unversioned `cudaGetDeviceProperties` symbol from the runtime ABI (header inline-redirects `cudaGetDeviceProperties` -> `cudaGetDeviceProperties_v2`) and expands `struct cudaDeviceProp` to **95–97 fields**, appending 14 new fields after `reservedSharedMemPerBlock`:
  1. `hostRegisterSupported: c_int`
  2. `sparseCudaArraySupported: c_int`
  3. `hostRegisterReadOnlySupported: c_int`
  4. `timelineSemaphoreInteropSupported: c_int`
  5. `memoryPoolsSupported: c_int`
  6. `gpuDirectRDMASupported: c_int`
  7. `gpuDirectRDMAFlushWritesOptions: c_uint`
  8. `gpuDirectRDMAWritesOrdering: c_int`
  9. `memoryPoolSupportedHandleTypes: c_uint`
  10. `deferredMappingCudaArraySupported: c_int`
  11. `ipcEventSupported: c_int`
  12. `clusterLaunch: c_int`
  13. `unifiedFunctionPointers: c_int`
  14. `reserved: [c_int; 63]` (shrinking to `[c_int; 61]` in 12.1–12.2 / `[c_int; 60]` in 12.3–12.6, and `[c_int; 56]` in 13.0).
- **Audit of current `amdrive-cudart/src/abi.rs`:** Currently defines **22 fields + `reserved_pad: [u8; 512]`** (total ~824 bytes) for CUDA 11 compatibility tests. Before running unmodified prebuilt PyTorch `cu12x` binaries, `amdrive-cudart` must expose exact byte-for-byte `cudaDeviceProp_v11` (for `cudaGetDeviceProperties` in `.11.0`) and `cudaDeviceProp_v12` (for `cudaGetDeviceProperties_v2` in `.12`), because writing past a caller's stack buffer or shifting field offsets corrupts caller state.
- **Note on CUDA 13.0:** `clockRate`, `memoryClockRate`, and `singleToDoublePrecisionPerfRatio` are removed from `cudaDeviceProp` in CUDA 13.0 (present in both CUDA 11 and CUDA 12, deprecated in 12).

### 2.2 Driver API (`libcuda.so.1`) Versioned Entrypoints

| Symbol | CUDA 11 Signature | CUDA 12 Signature | `amdrive-cuda` Impact |
|---|---|---|---|
| `cuGetProcAddress` / `_v2` | `cuGetProcAddress(symbol, pfn, cudaVersion, flags)` (4 args) | `cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, symbolStatus)` (5 args, writes `CUdriverProcAddressQueryResult`) | **Critical for PyTorch & cuBLAS 12:** CUDA 12 runtime & math libs probe driver entrypoints via `cuGetProcAddress_v2`; calling 4-arg `_v1` with 5 args or missing `_v2` breaks symbol lookup |
| `cuCtxCreate_v3` / `_v4` | `cuCtxCreate_v3(pctx, paramsArray, numParams, flags, dev)` | `cuCtxCreate_v4(pctx, ctxCreateParams, flags, dev)` (`CUctxCreateParams *`, added CUDA 12.5) | Must not alias `_v4` to `_v3` directly; parse `CUctxCreateParams` safely |
| `cuGraphInstantiate*` | `cuGraphInstantiateWithFlags(phGraphExec, hGraph, flags)` | Adds `cuGraphInstantiateWithParams(phGraphExec, hGraph, CUDA_GRAPH_INSTANTIATE_PARAMS *)` | PyTorch CUDA Graph capture uses `_v2`/WithFlags/WithParams depending on toolkit version |

### 2.3 Runtime Graph API Breaking Change (`libcudart.so.11.0` vs `.12`)

- **CUDA 11.4–11.8:** `cudaGraphInstantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, cudaGraphNode_t *pErrorNode, char *pLogBuffer, size_t bufferSize)` (**5 arguments**).
- **CUDA 12.0+:** `cudaGraphInstantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags)` (**3 arguments**), plus `cudaGraphInstantiateWithParams(...)`.
- Calling CUDA 11's 5-argument symbol from a CUDA 12 caller leaves registers `%rcx`/`%r8` (`pLogBuffer`/`bufferSize`) uninitialized garbage, guaranteeing a segfault if unseparated.

### 2.4 `cublasLt` Descriptor & Epilogue Changes (`libcublasLt.so.11` vs `.12`)

Audited from `chelsea0x3b/cudarc@ec1cac71` (`src/cublaslt/sys/mod.rs`):
- `cublasLtMatrixLayoutAttribute_t`: grows from **8 variants** (`0..7` in CUDA 11.x) to **9–14 variants** in CUDA 12 (`CUBLASLT_MATRIX_LAYOUT_BATCH_MODE = 8`, grouped GEMM layout attributes `9..13`).
- `cublasLtMatmulDescAttributes_t`: grows from **14 variants** (CUDA 11.4) to **29–36 variants** in CUDA 12 (`CUBLASLT_MATMUL_DESC_FAST_ACCUM = 25`, `BIAS_DATA_TYPE = 26`, FP8 scale/amax pointers `16..24`, scale modes `31..37`, `ALPHA_BATCH_STRIDE = 39`, `BETA_BATCH_STRIDE = 40`).
- `cublasLtEpilogue_t`: adds `CUBLASLT_EPILOGUE_DRELU = 136`, `CUBLASLT_EPILOGUE_DGELU = 192` alongside `GELU = 32`, `GELU_BIAS = 36`, `BGRADA = 256`, `BGRADB = 512`.

### 2.5 `libcudnn.so.8` vs `libcudnn.so.9` (`amdrive-cudnn`)

Audited from `chelsea0x3b/cudarc@ec1cac71` (`src/cudnn/sys/mod.rs`) and `vosen/ZLUDA@eb89ae3b` (`cuda_types/src/cudnn9.rs`):
- **`cudnnStatus_t` breaking numeric renumbering (MAJOR ABI BREAK):**
  - **cuDNN 8.x (`libcudnn.so.8`):** `SUCCESS = 0`, `NOT_INITIALIZED = 1`, `ALLOC_FAILED = 2`, `BAD_PARAM = 3`, `INTERNAL_ERROR = 4`, `INVALID_VALUE = 5`, `EXECUTION_FAILED = 8`, `NOT_SUPPORTED = 9`, `VERSION_MISMATCH = 14`.
  - **cuDNN 9.x (`libcudnn.so.9`):** `SUCCESS = 0`, `NOT_INITIALIZED = 1001`, `SUBLIBRARY_VERSION_MISMATCH = 1002`, `BAD_PARAM = 2000`, `INVALID_VALUE = 2001`, `BAD_PARAM_NULL_POINTER = 2002`, `BAD_PARAM_SIZE_INSUFFICIENT = 2006`, `BAD_PARAM_SHAPE_MISMATCH = 2008`, `NOT_SUPPORTED = 3000`, `NOT_SUPPORTED_DATA_TYPE = 3003`, `NOT_SUPPORTED_LAYOUT = 3004`, `INTERNAL_ERROR = 4000`, `INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED = 4004`, `EXECUTION_FAILED = 5000`.
- **Decision for `amdrive-cudnn`:** Phase IV targets `libcudnn.so.9` (`CUDNN_VERSION = 90100`, `cudnnGetCudartVersion() = 12000`) with exact cuDNN 9 status codes (`0`, `1001..5004`), matching modern PyTorch cu12x (`libcudnn.so.9`) expectations. Supporting legacy cu118 (`libcudnn.so.8`) in future would require a distinct `libcudnn.so.8` build mapping v9 internal codes to `1..14`.

---

## 3. PyTorch `libtorch_cuda.so` + `CUDACachingAllocator` + `ATen` ABI Audit

Based on `pytorch/pytorch@c9eda4ee05e949a9f37e26226612fb28a8491fcf` (`reports/pytorch-compatibility-gap.md`):
1. **`DT_NEEDED` hard link graph of upstream `libtorch_cuda.so` (cu12x):**
   - `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, `libcudnn.so.9`, `libcufft.so.11`, `libcurand.so.10`, `libcusparse.so.12`, `libcusolver.so.11` (+ optional `libnccl.so.2`, `libnvrtc.so.12`).
2. **`CUDACachingAllocator.cpp`:**
   - Default path: `cudaMalloc`, `cudaFree`, `cudaMemGetInfo`, `cudaStreamQuery`, `cudaEventCreateWithFlags(cudaEventDisableTiming)`, `cudaEventRecord`, `cudaEventQuery`, `cudaStreamWaitEvent`, `cudaDeviceGetAttribute`.
   - `expandable_segments:True`: Driver VMM (`cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, `cuMemUnmap`, `cuMemRelease`).
   - `backend:cudaMallocAsync`: `cudaMallocAsync`, `cudaFreeAsync`, `cudaDeviceGetDefaultMemPool`, `cudaMemPoolSetAttribute`.
3. **`ATen/cuda/` & `native/cudnn/`:**
   - Core kernels emit PTX 7.x/8.x in ZSTD (`flags & 0x4000`) or LZ4 (`flags & 0x2000`) fatbinaries with Warp-32 intrinsics (`shfl.sync`, `vote.sync`, `bar.warp.sync`, `brev`, `popc`, `clz`, `bfi`, `bfe`).
   - `Conv2d` / `BatchNorm` / `MaxPool` / `Softmax` dispatch to `libcudnn.so.9` when `torch.backends.cudnn.enabled == True` (v8/v9 legacy descriptors + v9 graph API for fused SDPA/Conv+Bias+Act).
