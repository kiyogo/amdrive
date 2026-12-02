# CUDA Driver & Runtime API Support Matrix (`amdrive-cuda` & `amdrive-cudart`)

Last updated: `2026-12-03`
Target Hardware: AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, `gfx803`, 36 active CUs / 2304 SPs, 8 GiB VRAM)
Backend Note:
- **Milestone A (Active Safe Development Backend)**: Executes compiled `amdrive-ptx` SPIR-V 1.5 (`PhysicalStorageBuffer64`) compute shaders, GPU DMA (`vkCmdCopyBuffer` / `vkCmdFillBuffer`), and hardware 25 MHz timestamps directly on the physical RX 590 GME via Mesa RADV Vulkan 1.2 over official Linux `amdgpu 3.64.0`. Simultaneously compiles every PTX module through `amdrive-llvm` (`libLLVM.so.21.1 -O2`) -> `gfx803` ELF64 + `amdrive-codeobject` + offline `amdrive-polaris::pm4_validator`.
- **Memory Transfer Path Distinction**: `cuMemcpyDtoD_v2` and `cuMemsetD32_v2` execute via **GPU DMA commands** (`vkCmdCopyBuffer`/`vkCmdFillBuffer`); `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuMemsetD8_v2`, `cuMemsetD16_v2`, and `cudaMemset` perform **CPU transfers into synchronized host-coherent mapped GPU VRAM/GTT memory** (not raw SDMA engine rings).
- **Milestone B (Native `amdrive.ko` + Direct Raw Polaris PM4)**: `BLOCKED` on this single-GPU desktop host per SAFE DEVELOPMENT Rule #24 and `reports/incident-pm4-001.md`.

Status values: `NOT_IMPLEMENTED`, `PARTIAL`, `OFFLINE_TESTED`, `DIFFERENTIAL_PASS`, `HARDWARE_VALIDATED`.

## 1. CUDA Driver API (`libamdrive_cuda.so` — 41 Exported C-ABI Symbols)

### Initialization & Device

| CUDA Driver API | ABI Symbol | Status | Notes |
|---|---|---|---|
| `cuInit` | `cuInit` | `HARDWARE_VALIDATED` | Probes real Polaris10 (`gfx803`) devices via read-only Linux sysfs/KFD |
| `cuDriverGetVersion` | `cuDriverGetVersion` | `OFFLINE_TESTED` | Honestly reports `11000` (CUDA 11.0 baseline target) |
| `cuDeviceGetCount` | `cuDeviceGetCount` | `HARDWARE_VALIDATED` | Verified live on RX 590 GME (`count = 1`) |
| `cuDeviceGet` | `cuDeviceGet` | `HARDWARE_VALIDATED` | Validates ordinal bounds |
| `cuDeviceGetName` | `cuDeviceGetName` | `HARDWARE_VALIDATED` | Reports authentic AMD device name (never spoofs NVIDIA) |
| `cuDeviceGetAttribute` | `cuDeviceGetAttribute` | `HARDWARE_VALIDATED` | Reports authentic `WARP_SIZE = 64` (GCN wavefront64), 36 CUs, 64 KiB LDS, live PCI BDF & clocks |
| `cuDeviceTotalMem` | `cuDeviceTotalMem_v2` | `HARDWARE_VALIDATED` | Reads live `mem_info_vram_total` (8 GiB on host RX 590 GME) |
| `cuDeviceGetUuid` | `cuDeviceGetUuid` | `OFFLINE_TESTED` | Deterministic hardware-derived 16-byte UUID from PCI IDs/BDF/CU count |

### Context Management

| CUDA Driver API | ABI Symbol | Status | Notes |
|---|---|---|---|
| `cuCtxCreate` | `cuCtxCreate_v2` | `HARDWARE_VALIDATED` | Opens isolated Milestone A Vulkan 1.2 device (`shaderInt64`, `shaderFloat64`, `bufferDeviceAddress`) + `GpuMemoryManager` |
| `cuCtxDestroy` | `cuCtxDestroy_v2` | `HARDWARE_VALIDATED` | Synchronizes GPU and destroys all owned pipelines, buffers, modules, streams, and events cleanly |
| `cuCtxSetCurrent` | `cuCtxSetCurrent` | `HARDWARE_VALIDATED` | Verified cross-context switching & isolation |
| `cuCtxGetCurrent` | `cuCtxGetCurrent` | `HARDWARE_VALIDATED` | Returns active context or NULL |
| `cuCtxSynchronize` | `cuCtxSynchronize` | `HARDWARE_VALIDATED` | Executes real `vkQueueWaitIdle` synchronization on RX 590 GME |
| `cuDevicePrimaryCtxRetain` | `cuDevicePrimaryCtxRetain` | `HARDWARE_VALIDATED` | Reference-counted per-device primary context used by `amdrive-cudart` |
| `cuDevicePrimaryCtxRelease` | `cuDevicePrimaryCtxRelease_v2` | `HARDWARE_VALIDATED` | Releases GPU resources when refcount reaches 0 |

### Memory Management

| CUDA Driver API | ABI Symbol | Status | Notes |
|---|---|---|---|
| `cuMemAlloc` | `cuMemAlloc_v2` | `HARDWARE_VALIDATED` | Allocates real RX 590 GME VRAM/GTT buffer with hardware 64-bit `vkGetBufferDeviceAddress` + isolated `amdrive-memory` VA |
| `cuMemFree` | `cuMemFree_v2` | `HARDWARE_VALIDATED` | Syncs, unmaps, destroys Vulkan buffer/memory; rejects double-free and cross-context pointers |
| `cuMemGetInfo` | `cuMemGetInfo_v2` | `OFFLINE_TESTED` | Reports tracked free & total VRAM bytes |
| `cuMemcpyHtoD` | `cuMemcpyHtoD_v2` | `DIFFERENTIAL_PASS` | Host-coherent mapped VRAM/GTT write after GPU sync; STRICT PASS across all 9 workloads |
| `cuMemcpyDtoH` | `cuMemcpyDtoH_v2` | `DIFFERENTIAL_PASS` | Host-coherent mapped VRAM/GTT read after GPU sync; STRICT PASS across all 9 workloads |
| `cuMemcpyDtoD` | `cuMemcpyDtoD_v2` | `DIFFERENTIAL_PASS` | **Real GPU DMA (`vkCmdCopyBuffer`)**; STRICT PASS (0/262,144 diff bytes) vs golden `memcpy_d2d` |
| `cuMemsetD8` | `cuMemsetD8_v2` | `HARDWARE_VALIDATED` | Synchronized host-coherent mapped byte fill |
| `cuMemsetD16` | `cuMemsetD16_v2` | `OFFLINE_TESTED` | Synchronized alignment-checked 16-bit pattern write |
| `cuMemsetD32` | `cuMemsetD32_v2` | `DIFFERENTIAL_PASS` | **Real GPU DMA (`vkCmdFillBuffer`)**; STRICT PASS (0/262,144 diff bytes) vs golden `memset_d32` |

### Module & Kernel Execution

| CUDA Driver API | ABI Symbol | Status | Notes |
|---|---|---|---|
| `cuModuleLoad` | `cuModuleLoad` | `HARDWARE_VALIDATED` | Loads PTX files from disk; verified via standalone `gcc` C-ABI test (`vector_add_i32.ptx`, STRICT PASS) |
| `cuModuleLoadData` | `cuModuleLoadData` | `HARDWARE_VALIDATED` | Compiles PTX -> LLVM 21 `-O2` `gfx803` ELF64 + offline PM4 IB validator + SPIR-V 1.5 validation; rejects CUBIN (`CUDA_ERROR_NO_BINARY_FOR_GPU`) & warp-32 (`CUDA_ERROR_INVALID_PTX`) |
| `cuModuleLoadDataEx` | `cuModuleLoadDataEx` | `HARDWARE_VALIDATED` | Delegates to `cuModuleLoadData` |
| `cuModuleGetFunction` | `cuModuleGetFunction` | `HARDWARE_VALIDATED` | Context-checked symbol lookup |
| `cuModuleGetGlobal` | `cuModuleGetGlobal_v2` | `NOT_IMPLEMENTED` | Pending module-scope `.global` lowering |
| `cuModuleUnload` | `cuModuleUnload` | `HARDWARE_VALIDATED` | Destroys cached Vulkan compute pipelines and child function handles |
| `cuLaunchKernel` | `cuLaunchKernel` | `DIFFERENTIAL_PASS` | Executes compiled PTX shaders live on RX 590 GME (Milestone A); **7/7 compute kernels STRICT PASS (0 diff bytes)** — see `reports/differential-milestone-a.md` |

### Streams, Events & Errors

| CUDA Driver API | ABI Symbol | Status | Notes |
|---|---|---|---|
| `cuStreamCreate` / `cuStreamDestroy` / `cuStreamSynchronize` / `cuStreamQuery` | `cuStreamCreate`, `cuStreamDestroy_v2`, `cuStreamSynchronize`, `cuStreamQuery` | `HARDWARE_VALIDATED` | Context-isolated stream handles bound to real GPU queue sync |
| `cuEventCreate` / `cuEventRecord` / `cuEventSynchronize` / `cuEventElapsedTime` / `cuEventDestroy` | `cuEventCreate`, `cuEventRecord`, `cuEventSynchronize`, `cuEventElapsedTime`, `cuEventDestroy_v2` | `HARDWARE_VALIDATED` | Records real RX 590 GME hardware timestamps (`VK_QUERY_TYPE_TIMESTAMP`, 25 MHz clock) |
| `cuGetErrorName` / `cuGetErrorString` | `cuGetErrorName`, `cuGetErrorString` | `HARDWARE_VALIDATED` | Static NUL-terminated error names & messages including `CUDA_ERROR_LAUNCH_FAILED` (`719`) |

## 2. CUDA Runtime API (`libamdrive_cudart.so` — 37 Exported C-ABI Symbols)

| CUDA Runtime API | Status | Notes |
|---|---|---|
| `cudaRuntimeGetVersion` / `cudaDriverGetVersion` | `OFFLINE_TESTED` | Reports `11000` |
| `cudaGetDeviceCount` / `cudaGetDevice` / `cudaSetDevice` | `HARDWARE_VALIDATED` | Auto-retains/releases primary context |
| `cudaGetDeviceProperties` | `HARDWARE_VALIDATED` | Reports authentic RX 590 GME `warpSize=64`, `multiProcessorCount=36`, `sharedMemPerBlock=65536`, live VRAM & clocks |
| `cudaDeviceSynchronize` / `cudaDeviceReset` | `HARDWARE_VALIDATED` | Syncs/tears down primary context cleanly |
| `cudaMalloc` / `cudaFree` / `cudaMemGetInfo` | `HARDWARE_VALIDATED` | Backed by `cuMemAlloc_v2` / `cuMemFree_v2` |
| `cudaMemcpy` / `cudaMemcpyAsync` (H2H, H2D, D2H, D2D) / `cudaMemset` / `cudaMemsetAsync` | `DIFFERENTIAL_PASS` | Verified live on RX 590 GME (`cudaMemcpyDefault` returns `cudaErrorInvalidMemcpyDirection`) |
| `cudaStreamCreate` / `cudaStreamCreateWithFlags` / `cudaStreamDestroy` / `cudaStreamSynchronize` / `cudaStreamQuery` / `cudaStreamWaitEvent` | `HARDWARE_VALIDATED` | Forwarded to Driver API |
| `cudaEventCreate` / `cudaEventDestroy` / `cudaEventRecord` / `cudaEventSynchronize` / `cudaEventQuery` / `cudaEventElapsedTime` | `HARDWARE_VALIDATED` | Hardware 25 MHz GPU timestamps |
| `__cudaRegisterFatBinary` / `__cudaRegisterFatBinaryEnd` / `__cudaUnregisterFatBinary` / `__cudaRegisterFunction` | `DIFFERENTIAL_PASS` | Parses authentic `__fatBinC_Wrapper_t` (`0x466243b1`) -> `0xba55ed50` -> uncompressed `FATBIN_KIND_PTX`; verified via standalone `gcc` C-ABI (`vector_mul_i32`, STRICT PASS) |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | `OFFLINE_TESTED` | Authentic Polaris 10 `gfx803` wave64 (40 waves/CU, 64 KiB LDS/CU) calculation |
| `cudaLaunchKernel` | `DIFFERENTIAL_PASS` | Resolves registered host function stubs OR direct `CUfunction`; verified live on RX 590 GME (**STRICT PASS 0 diff bytes**) |
| `cudaGetLastError` / `cudaPeekAtLastError` / `cudaGetErrorName` / `cudaGetErrorString` | `HARDWARE_VALIDATED` | Sticky per-runtime error state verified |

## 3. cuBLAS API (`libamdrive_cublas.so` — 9 Exported C-ABI Symbols)

| cuBLAS v2 API | Status | Notes |
|---|---|---|
| `cublasCreate_v2` / `cublasDestroy_v2` | `HARDWARE_VALIDATED` | Compiles and caches PTX BLAS kernels into active Polaris context |
| `cublasGetVersion_v2` / `cublasSetStream_v2` / `cublasGetStream_v2` | `HARDWARE_VALIDATED` | Reports `11000`, binds CUDA stream |
| `cublasSscal_v2` / `cublasSaxpy_v2` | `DIFFERENTIAL_PASS` | Live RX 590 GME `bit_exact=true`, `max_ulp=0` (16,384 `f32`) |
| `cublasSdot_v2` | `DIFFERENTIAL_PASS` | Live RX 590 GME `.shared` LDS tree reduction (`rel_err=0.00e0`) |
| `cublasSgemm_v2` (`NN`/`NT`/`TN`/`TT`) | `DIFFERENTIAL_PASS` | Live RX 590 GME column-major `fma.rn.f32` (`bit_exact=true`, `max_ulp=0` across all 4 transpose modes; 256³ baseline 25.40 GFLOP/s) |
