# CUDA Driver, Runtime, cuBLAS, cuBLASLt & cuDNN API Support Matrix (`dist/lib/`)

Last updated: `2026-12-06` (Phase IV Alpha `v0.4.0-alpha`)
Target Hardware: AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, `gfx803`, 36 active CUs / 2304 SPs, 8 GiB GDDR5)
Isolated Staged Libraries (`./tools/build_cuda_abi_libs.sh` — **284 total exports**):
- `dist/lib/libcuda.so.1`: **108** exported `cu*` symbols (`DT_SONAME=libcuda.so.1`)
- `dist/lib/libcudart.so.11.0`: **94** exported `cuda*`/`__cuda*` symbols (`DT_SONAME=libcudart.so.11.0`, `DT_NEEDED=libcuda.so.1`, `DT_RUNPATH=$ORIGIN`)
- `dist/lib/libcublas.so.11`: **22** exported `cublas*` symbols (`DT_SONAME=libcublas.so.11`, `DT_NEEDED=libcuda.so.1`, `DT_RUNPATH=$ORIGIN`)
- `dist/lib/libcublasLt.so.11`: **20** exported `cublasLt*` symbols (`DT_SONAME=libcublasLt.so.11`, `VERDEF libcublasLt.so.11`, `DT_NEEDED=libcuda.so.1` & `libcublas.so.11`, `DT_RUNPATH=$ORIGIN`)
- `dist/lib/libcudnn.so.9`: **40** exported `cudnn*` symbols (`DT_SONAME=libcudnn.so.9`, `DT_NEEDED=libcuda.so.1` & `libcublas.so.11`, `DT_RUNPATH=$ORIGIN`)

> **Phase IV Extensions:** See [`vmm-pools-graph-phase4.md`](vmm-pools-graph-phase4.md) (11 Driver VMM APIs, `cuMemGetGlobal`/`cuFuncGetParamInfo`/`cuMemGetAddressRange`, MemPools, CUDA Graphs & Stream Capture, single-GPU peer APIs, 728B `cudaDeviceProp`, `warpSize=32` ABI), [`cudnn-foundation.md`](cudnn-foundation.md) (`libcudnn.so.9`), and [`cuda12-abi-matrix.md`](cuda12-abi-matrix.md) (CUDA 11 vs 12 ABI differential audit).

Backend Distinction:
- **Track A (`VULKAN_HARDWARE_PASS`):** Executes compiled `amdrive-ptx` SPIR-V 1.5 (`PhysicalStorageBuffer64`, `Subgroup` Ballot/Shuffle, `storageBuffer8/16BitAccess`, `shaderInt8/16/64`, `shaderFloat64`) compute shaders, pure `DEVICE_LOCAL` GDDR5 DMA (`vkCmdCopyBuffer`/`vkCmdFillBuffer`) via cached GTT staging pool, and 25 MHz hardware timestamps on physical RX 590 GME via Mesa RADV Vulkan 1.2 while simultaneously compiling LLVM 21 `-O2` `gfx803` ELF64 + offline PM4 conformance validation.
- **Track B (`NATIVE_HARDWARE_PASS`):** `BLOCKED` on single-GPU desktop host (`AGENTS.md` §6); offline `#![no_std]` subsystems (incl. MMIO, SDMA v3.0, 2-level GPUVM) & `amdrive.ko` Kbuild verified (`OFFLINE_PASS`).

Status Taxonomy: `IMPLEMENTED`, `OFFLINE_PASS`, `DIFFERENTIAL_PASS`, `VULKAN_HARDWARE_PASS`, `NATIVE_HARDWARE_PASS`, `BLOCKED`.

---

## 1. CUDA Driver API (`dist/lib/libcuda.so.1` — 90 Exported Symbols)

| Group | Exported Symbols | Status | Notes |
|---|---|---|---|
| Init & Proc Lookup | `cuInit`, `cuDriverGetVersion`, `cuGetProcAddress`, `cuGetProcAddress_v2` | `VULKAN_HARDWARE_PASS` | Reports `11000`; dynamic symbol lookup verified live |
| Device Query | `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetName`, `cuDeviceGetAttribute`, `cuDeviceTotalMem_v2`, `cuDeviceGetUuid`, `cuDeviceComputeCapability`, `cuDeviceGetPCIBusId` *(+ non-`_v2` aliases)* | `VULKAN_HARDWARE_PASS` | Authentic AMD RX 590 GME (`WARP_SIZE=64`, 36 CUs, 64 KiB LDS, `cc 6.1`, `INTEGRATED=0`, `COMPUTE_MODE=0`) |
| Context & Stack | `cuCtxCreate_v2`, `cuCtxCreate_v4`, `cuCtxDestroy_v2`, `cuCtxSetCurrent`, `cuCtxGetCurrent`, `cuCtxPushCurrent_v2`, `cuCtxPopCurrent_v2`, `cuCtxGetDevice`, `cuCtxGetApiVersion`, `cuCtxSynchronize` *(+ non-`_v2` aliases)* | `VULKAN_HARDWARE_PASS` | Per-thread context stacks with cross-thread destroy cleanup; verified in multi-threaded live test & unmodified CUDA Samples |
| Primary Context | `cuDevicePrimaryCtxRetain`, `cuDevicePrimaryCtxRelease_v2`, `cuDevicePrimaryCtxGetState`, `cuDevicePrimaryCtxSetFlags_v2`, `cuDevicePrimaryCtxReset_v2` *(+ non-`_v2` aliases)* | `VULKAN_HARDWARE_PASS` | Shared cleanly across `libcuda.so.1`, `libcudart.so.11.0`, `libcublas.so.11`, and `libcublasLt.so.11` |
| Device & Pinned Memory | `cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemGetInfo_v2`, `cuMemHostAlloc`, `cuMemAllocHost_v2`, `cuMemFreeHost`, `cuMemHostGetDevicePointer_v2` *(+ non-`_v2` aliases)* | `VULKAN_HARDWARE_PASS` | Pure `DEVICE_LOCAL` GDDR5 VRAM (7.75 GiB Heap 0) + cached GTT `StagingPool` (up to 64 MiB LRU) + zero-copy pinned GTT host memory (`live_rx590_memory_opt`) |
| Sync & Async Transfers / Memset | `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuMemcpyDtoD_v2`, `cuMemcpyHtoDAsync_v2`, `cuMemcpyDtoHAsync_v2`, `cuMemcpyDtoDAsync_v2`, `cuMemsetD8_v2`, `cuMemsetD16_v2`, `cuMemsetD32_v2`, `cuMemsetD8Async`, `cuMemsetD32Async` *(+ non-`_v2` aliases)* | `DIFFERENTIAL_PASS` | 4 MiB ping-pong DMA staging + zero-extra-copy direct DMA for pinned ranges + GPU `vkCmdFillBuffer` (`D2H`: `6.88–9.57 GiB/s`, `D2D`: `59–82 GiB/s`) |
| Modules, Fatbin & Launch | `cuModuleLoad`, `cuModuleLoadData`, `cuModuleLoadDataEx`, `cuModuleGetFunction`, `cuModuleUnload`, `cuLaunchKernel` | `DIFFERENTIAL_PASS` | Text PTX, uncompressed & **LZ4** `0xBA55ED50` fatbinaries (`sm_61` preferred), Warp-32 on Wave64, DP4A, bit-ops; honestly rejects CUBIN-only (`NO_BINARY_FOR_GPU`), ZSTD (`NOT_SUPPORTED`), `match.*`/`%warpid` (`INVALID_PTX`) |
| Function Metadata & Occupancy | `cuFuncGetAttribute`, `cuOccupancyMaxActiveBlocksPerMultiprocessor`, `cuOccupancyMaxPotentialBlockSize` | `VULKAN_HARDWARE_PASS` | Backed by real compiled `gfx803` `amdhsa::kernel_descriptor_t` VGPR/LDS/scratch fields; verified by unmodified `matrixMulDrv` |
| Streams, Events & Errors | `cuStreamCreate`, `cuStreamDestroy_v2`, `cuStreamSynchronize`, `cuStreamQuery`, `cuStreamWaitEvent`, `cuEventCreate`, `cuEventRecord`, `cuEventSynchronize`, `cuEventQuery`, `cuEventElapsedTime`, `cuEventDestroy_v2`, `cuGetErrorName`, `cuGetErrorString` *(+ non-`_v2` aliases)* | `VULKAN_HARDWARE_PASS` | 25 MHz RX 590 GME hardware timestamps (`VK_QUERY_TYPE_TIMESTAMP`) |

*(Unimplemented Driver surfaces such as `cuMemCreate`/`cuMemMap` VMM, `cuGraph*`, and `cuModuleGetGlobal_v2` are explicitly omitted / return honest error codes; never faked.)*

---

## 2. CUDA Runtime API (`dist/lib/libcudart.so.11.0` — 58 Exported Symbols)

| Group | Exported Symbols | Status | Notes |
|---|---|---|---|
| Version & Device | `cudaRuntimeGetVersion`, `cudaDriverGetVersion`, `cudaGetDeviceCount`, `cudaGetDevice`, `cudaSetDevice`, `cudaSetDeviceFlags`, `cudaGetDeviceProperties`, `cudaDeviceGetAttribute`, `cudaDeviceGetPCIBusId`, `cudaDeviceSynchronize`, `cudaDeviceReset` | `VULKAN_HARDWARE_PASS` | Delegates dynamically to `libcuda.so.1` (`dynamic-driver`) |
| Memory, 2D & Host Register | `cudaMalloc`, `cudaFree`, `cudaMallocHost`, `cudaHostAlloc`, `cudaHostGetDevicePointer`, `cudaFreeHost`, `cudaHostRegister`, `cudaHostUnregister`, `cudaMemGetInfo`, `cudaMemcpy`, `cudaMemcpyAsync`, `cudaMemcpy2D`, `cudaMemcpy2DAsync`, `cudaMemset`, `cudaMemsetAsync` | `DIFFERENTIAL_PASS` | `cudaMemcpy2DAsync` supports contiguous fast-path & pitched H2D/D2D/D2H/H2H; `cudaHostRegister` rejects `cudaHostRegisterMapped` honestly |
| Unsupported Memory (Honest) | `cudaMallocManaged` | `HONEST_REJECT` | Returns `cudaErrorNotSupported` (no coherent host-GPU UVM page faults in Track A) |
| Streams & Events | `cudaStreamCreate`, `cudaStreamCreateWithFlags`, `cudaStreamDestroy`, `cudaStreamSynchronize`, `cudaStreamQuery`, `cudaStreamWaitEvent`, `cudaEventCreate`, `cudaEventCreateWithFlags`, `cudaEventDestroy`, `cudaEventRecord`, `cudaEventSynchronize`, `cudaEventQuery`, `cudaEventElapsedTime` | `VULKAN_HARDWARE_PASS` | 25 MHz GPU hardware timestamp events |
| Fatbin, Func Attrs & Launch | `__cudaRegisterFatBinary`, `__cudaRegisterFatBinaryEnd`, `__cudaUnregisterFatBinary`, `__cudaRegisterFunction`, `__cudaRegisterVar`, `__cudaPushCallConfiguration`, `__cudaPopCallConfiguration`, `cudaLaunchKernel`, `cudaFuncGetAttributes`, `cudaFuncSetAttribute`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | `DIFFERENTIAL_PASS` | `cudaFuncSetAttribute` enforces 64 KiB Polaris LDS ceiling (`cudaErrorInvalidValue`); covers 47/47 non-Graph/non-Peer `libggml-cuda.so` ELF imports |
| Unsupported Launch (Honest) | `cudaLaunchCooperativeKernel`, `cudaLaunchKernelExC` | `HONEST_REJECT` | Return `cudaErrorNotSupported` honestly (no grid-wide cooperative barriers or cluster launch in Track A) |
| Sticky Error State | `cudaGetLastError`, `cudaPeekAtLastError`, `cudaGetErrorName`, `cudaGetErrorString` | `VULKAN_HARDWARE_PASS` | Full status mapping without fake success |

---

## 3. cuBLAS API (`dist/lib/libcublas.so.11` — 22 Exported Symbols)

| Group | Exported Symbols | Status | Notes |
|---|---|---|---|
| Lifecycle & Config | `cublasCreate_v2`, `cublasDestroy_v2`, `cublasGetVersion_v2`, `cublasSetStream_v2`, `cublasGetStream_v2`, `cublasSetWorkspace`, `cublasSetWorkspace_v2`, `cublasSetMathMode`, `cublasGetStatusString` | `VULKAN_HARDWARE_PASS` | Delegates dynamically to shared `libcuda.so.1` runtime; 12/12 `libggml-cuda.so` ELF imports covered |
| BLAS Level 1 | `cublasSscal_v2`, `cublasScopy_v2`, `cublasSaxpy_v2`, `cublasSdot_v2`, `cublasSnrm2_v2` | `DIFFERENTIAL_PASS` | Live RX 590 GME verified (LDS reduction for `Sdot`/`Snrm2`) |
| BLAS Level 2 | `cublasSgemv_v2` (`N`/`T`) | `DIFFERENTIAL_PASS` | Bit-exact on live RX 590 GME |
| BLAS Level 3 & Triangular | `cublasSgemm_v2` (`NN`/`NT`/`TN`/`TT`), `cublasSgemmBatched`, `cublasSgemmStridedBatched`, `cublasGemmEx`, `cublasGemmBatchedEx`, `cublasGemmStridedBatchedEx`, `cublasStrsmBatched` | `DIFFERENTIAL_PASS` / `VULKAN_HARDWARE_PASS` | `amdrive_sgemm_regblock_64x64` (**3.30–3.54 TFLOP/s @ `2048³`**, odd-dim `STRICT PASS`, `beta==0` NaN guard); `FP32` & `FP16` supported (`INT8`/`BF16` return `CUBLAS_STATUS_NOT_SUPPORTED`); GPU PTX `cublasStrsmBatched` verified across all 16 combinations |

---

## 4. cuBLASLt API (`dist/lib/libcublasLt.so.11` — 20 Exported Symbols)

| Group | Exported Symbols | Status | Notes |
|---|---|---|---|
| Lifecycle & Diagnostics | `cublasLtCreate`, `cublasLtDestroy`, `cublasLtGetVersion`, `cublasLtGetCudartVersion`, `cublasLtGetStatusName`, `cublasLtGetStatusString` | `VULKAN_HARDWARE_PASS` | Version `111103`, cudart `11080`, `.gnu.version_d` `VERDEF libcublasLt.so.11`, 12/12 `libggml-cuda.so` ELF imports covered |
| Descriptors & Preferences | `cublasLtMatrixLayoutCreate`, `cublasLtMatrixLayoutDestroy`, `cublasLtMatrixLayoutSetAttribute`, `cublasLtMatrixLayoutGetAttribute`, `cublasLtMatmulDescCreate`, `cublasLtMatmulDescDestroy`, `cublasLtMatmulDescSetAttribute`, `cublasLtMatmulDescGetAttribute`, `cublasLtMatmulPreferenceCreate`, `cublasLtMatmulPreferenceDestroy`, `cublasLtMatmulPreferenceSetAttribute`, `cublasLtMatmulPreferenceGetAttribute` | `VULKAN_HARDWARE_PASS` | Full `COL`/`ROW` ordering, batch count/stride offset, transposes, scale type, and epilogue attributes |
| Heuristics & Matmul | `cublasLtMatmulAlgoGetHeuristic`, `cublasLtMatmul` | `DIFFERENTIAL_PASS` / `VULKAN_HARDWARE_PASS` | Single & strided-batched FP32/FP16 GEMM (`3.49–3.55 TFLOP/s` @ `2048³`), GPU PTX `copy2d` (`C != D`) & `BIAS`/`RELU`/`RELU_BIAS` epilogues; INT8/BF16/`COL32`/`GELU_AUX` return `returnedAlgoCount = 0` & `CUBLAS_STATUS_NOT_SUPPORTED` |
