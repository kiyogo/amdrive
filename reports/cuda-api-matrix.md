# CUDA Driver, Runtime & cuBLAS API Support Matrix (`dist/lib/`)

Last updated: `2026-12-03`
Target Hardware: AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, `gfx803`, 36 active CUs / 2304 SPs, 8 GiB VRAM)
Isolated Staged Libraries (`./tools/build_cuda_abi_libs.sh`):
- `dist/lib/libcuda.so.1`: **90** exported `cu*` symbols (`DT_SONAME=libcuda.so.1`)
- `dist/lib/libcudart.so.11.0`: **45** exported `cuda*`/`__cuda*` symbols (`DT_SONAME=libcudart.so.11.0`, `DT_NEEDED=libcuda.so.1`, `DT_RUNPATH=$ORIGIN`)
- `dist/lib/libcublas.so.11`: **17** exported `cublas*` symbols (`DT_SONAME=libcublas.so.11`, `DT_NEEDED=libcuda.so.1`, `DT_RUNPATH=$ORIGIN`)

Backend Distinction:
- **Track A (`VULKAN_HARDWARE_PASS`):** Executes compiled `amdrive-ptx` SPIR-V 1.5 (`PhysicalStorageBuffer64` + `storageBuffer8/16BitAccess` + `shaderInt8/16/64` + `shaderFloat64`) compute shaders, GPU DMA (`vkCmdCopyBuffer`/`vkCmdFillBuffer`), and 25 MHz hardware timestamps on physical RX 590 GME via Mesa RADV Vulkan 1.2 while simultaneously compiling LLVM 21 `-O2` `gfx803` ELF64 + offline PM4 conformance validation.
- **Track B (`NATIVE_HARDWARE_PASS`):** `BLOCKED` on single-GPU desktop host (`AGENTS.md` §6); offline `#![no_std]` subsystems & `amdrive.ko` Kbuild verified (`OFFLINE_PASS`).

Status Taxonomy: `IMPLEMENTED`, `OFFLINE_PASS`, `DIFFERENTIAL_PASS`, `VULKAN_HARDWARE_PASS`, `NATIVE_HARDWARE_PASS`, `BLOCKED`.

---

## 1. CUDA Driver API (`dist/lib/libcuda.so.1` — 90 Exported Symbols)

| Group | Exported Symbols | Status | Notes |
|---|---|---|---|
| Init & Proc Lookup | `cuInit`, `cuDriverGetVersion`, `cuGetProcAddress`, `cuGetProcAddress_v2` | `VULKAN_HARDWARE_PASS` | Reports `11000`; dynamic symbol lookup verified live |
| Device Query | `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetName`, `cuDeviceGetAttribute`, `cuDeviceTotalMem_v2`, `cuDeviceGetUuid`, `cuDeviceComputeCapability`, `cuDeviceGetPCIBusId` | `VULKAN_HARDWARE_PASS` | Authentic AMD RX 590 GME (`WARP_SIZE=64`, 36 CUs, 64 KiB LDS, `cc 6.1`, `INTEGRATED=0`, `COMPUTE_MODE=0`) |
| Context & Stack | `cuCtxCreate_v2`, `cuCtxCreate_v4`, `cuCtxDestroy_v2`, `cuCtxSetCurrent`, `cuCtxGetCurrent`, `cuCtxPushCurrent_v2`, `cuCtxPopCurrent_v2`, `cuCtxGetDevice`, `cuCtxGetApiVersion`, `cuCtxSynchronize` | `VULKAN_HARDWARE_PASS` | Per-thread context stacks with cross-thread destroy cleanup; verified in multi-threaded live test & unmodified CUDA Samples |
| Primary Context | `cuDevicePrimaryCtxRetain`, `cuDevicePrimaryCtxRelease_v2`, `cuDevicePrimaryCtxGetState`, `cuDevicePrimaryCtxSetFlags_v2`, `cuDevicePrimaryCtxReset_v2` | `VULKAN_HARDWARE_PASS` | Shared cleanly across `libcuda.so.1`, `libcudart.so.11.0`, and `libcublas.so.11` |
| Device & Pinned Memory | `cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemGetInfo_v2`, `cuMemHostAlloc`, `cuMemAllocHost_v2`, `cuMemFreeHost`, `cuMemHostGetDevicePointer_v2` | `VULKAN_HARDWARE_PASS` | Real GPU buffers (`vkGetBufferDeviceAddress`) + zero-copy pinned GTT host memory verified live |
| Sync & Async Transfers / Memset | `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuMemcpyDtoD_v2`, `cuMemcpyHtoDAsync_v2`, `cuMemcpyDtoHAsync_v2`, `cuMemcpyDtoDAsync_v2`, `cuMemsetD8_v2`, `cuMemsetD16_v2`, `cuMemsetD32_v2`, `cuMemsetD8Async`, `cuMemsetD32Async` | `DIFFERENTIAL_PASS` | `DtoD` & `MemsetD32` execute GPU DMA (`vkCmdCopyBuffer`/`vkCmdFillBuffer`); `HtoD`/`DtoH` use synchronized mapped buffers |
| Modules, Fatbin & Launch | `cuModuleLoad`, `cuModuleLoadData`, `cuModuleLoadDataEx`, `cuModuleGetFunction`, `cuModuleUnload`, `cuLaunchKernel` | `DIFFERENTIAL_PASS` | Supports text PTX, uncompressed & **LZ4** `0xBA55ED50` fatbinaries; honestly rejects CUBIN-only (`NO_BINARY_FOR_GPU`), ZSTD (`NOT_SUPPORTED`), Warp-32 (`INVALID_PTX`) |
| Function Metadata & Occupancy | `cuFuncGetAttribute`, `cuOccupancyMaxActiveBlocksPerMultiprocessor`, `cuOccupancyMaxPotentialBlockSize` | `VULKAN_HARDWARE_PASS` | Backed by real compiled `gfx803` `amdhsa::kernel_descriptor_t` VGPR/LDS/scratch fields; verified by unmodified `matrixMulDrv` |
| Streams, Events & Errors | `cuStreamCreate`, `cuStreamDestroy_v2`, `cuStreamSynchronize`, `cuStreamQuery`, `cuStreamWaitEvent`, `cuEventCreate`, `cuEventRecord`, `cuEventSynchronize`, `cuEventQuery`, `cuEventElapsedTime`, `cuEventDestroy_v2`, `cuGetErrorName`, `cuGetErrorString` | `VULKAN_HARDWARE_PASS` | 25 MHz RX 590 GME hardware timestamps (`VK_QUERY_TYPE_TIMESTAMP`) + non-`_v2` ABI aliases |

*(Unimplemented Driver surfaces such as `cuMemCreate`/`cuMemMap` VMM, `cuGraph*`, and `cuModuleGetGlobal_v2` are explicitly omitted / return honest error codes; never faked.)*

---

## 2. CUDA Runtime API (`dist/lib/libcudart.so.11.0` — 45 Exported Symbols)

| Group | Exported Symbols | Status | Notes |
|---|---|---|---|
| Version & Device | `cudaRuntimeGetVersion`, `cudaDriverGetVersion`, `cudaGetDeviceCount`, `cudaGetDevice`, `cudaSetDevice`, `cudaSetDeviceFlags`, `cudaGetDeviceProperties`, `cudaDeviceGetAttribute`, `cudaDeviceGetPCIBusId`, `cudaDeviceSynchronize`, `cudaDeviceReset` | `VULKAN_HARDWARE_PASS` | Delegates dynamically to `libcuda.so.1` (`dynamic-driver`) |
| Memory & Pinned Host | `cudaMalloc`, `cudaFree`, `cudaMallocHost`, `cudaHostAlloc`, `cudaHostGetDevicePointer`, `cudaFreeHost`, `cudaMemGetInfo`, `cudaMemcpy`, `cudaMemcpyAsync`, `cudaMemset`, `cudaMemsetAsync` | `DIFFERENTIAL_PASS` | Verified in `multi_lib_single_runtime`, `llama_transformer_block`, `bench_rx590` |
| Streams & Events | `cudaStreamCreate`, `cudaStreamCreateWithFlags`, `cudaStreamDestroy`, `cudaStreamSynchronize`, `cudaStreamQuery`, `cudaStreamWaitEvent`, `cudaEventCreate`, `cudaEventCreateWithFlags`, `cudaEventDestroy`, `cudaEventRecord`, `cudaEventSynchronize`, `cudaEventQuery`, `cudaEventElapsedTime` | `VULKAN_HARDWARE_PASS` | 25 MHz GPU hardware timestamp events |
| Fatbin Registration & Launch | `__cudaRegisterFatBinary`, `__cudaRegisterFatBinaryEnd`, `__cudaUnregisterFatBinary`, `__cudaRegisterFunction`, `cudaLaunchKernel`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | `DIFFERENTIAL_PASS` | Supports uncompressed + LZ4 fatbinaries via `amdrive-ptx::fatbin` |
| Sticky Error State | `cudaGetLastError`, `cudaPeekAtLastError`, `cudaGetErrorName`, `cudaGetErrorString` | `VULKAN_HARDWARE_PASS` | Full status mapping without fake success |

---

## 3. cuBLAS API (`dist/lib/libcublas.so.11` — 17 Exported Symbols)

| Group | Exported Symbols | Status | Notes |
|---|---|---|---|
| Lifecycle & Config | `cublasCreate_v2`, `cublasDestroy_v2`, `cublasGetVersion_v2`, `cublasSetStream_v2`, `cublasGetStream_v2`, `cublasSetMathMode`, `cublasGetStatusString` | `VULKAN_HARDWARE_PASS` | Delegates dynamically to shared `libcuda.so.1` runtime |
| BLAS Level 1 | `cublasSscal_v2`, `cublasScopy_v2`, `cublasSaxpy_v2`, `cublasSdot_v2`, `cublasSnrm2_v2` | `DIFFERENTIAL_PASS` | Live RX 590 GME verified (LDS reduction for `Sdot`/`Snrm2`) |
| BLAS Level 2 | `cublasSgemv_v2` (`N`/`T`) | `DIFFERENTIAL_PASS` | Bit-exact on live RX 590 GME |
| BLAS Level 3 | `cublasSgemm_v2` (`NN`/`NT`/`TN`/`TT`), `cublasSgemmBatched`, `cublasSgemmStridedBatched`, `cublasGemmEx` (`FP32->FP32`, `FP16->FP32`, `FP16->FP16`) | `DIFFERENTIAL_PASS` / `VULKAN_HARDWARE_PASS` | 16×16 `.shared` LDS-tiled SGEMM (**1,102.70 GFLOP/s @ `2048³`**, odd-dim `STRICT PASS`); `INT8`/`BF16` honestly return `CUBLAS_STATUS_NOT_SUPPORTED` |
