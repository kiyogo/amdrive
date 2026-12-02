# CUDA Driver API Support Matrix (`amdrive-cuda`)

Last updated: `2026-12-02`
Target Hardware: AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, `gfx803`, 36 CUs, 8 GiB VRAM)
Backend Note: Memory/BO operations currently run on the explicitly labeled **Development AMDGPU DRM Backend** (`/dev/dri/renderD128` via `DRM_IOCTL_AMDGPU_GEM_CREATE` / `GEM_MMAP` / `GEM_CLOSE`). Native `amdrive.ko` kernel compute dispatch is pending Phases 4–5 & 8.

Status values (per Section 12): `NOT_IMPLEMENTED`, `PARTIAL`, `OFFLINE_TESTED`, `DIFFERENTIAL_PASS`, `HARDWARE_VALIDATED`.

## Initialization & Device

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

## Context Management

| CUDA Driver API | ABI Symbol | Status | Notes |
|---|---|---|---|
| `cuCtxCreate` | `cuCtxCreate_v2` | `HARDWARE_VALIDATED` | Opens `/dev/dri/renderD128` + initializes isolated `GpuMemoryManager` |
| `cuCtxDestroy` | `cuCtxDestroy_v2` | `HARDWARE_VALIDATED` | Releases all owned DRM GEM BOs and VA spans cleanly |
| `cuCtxSetCurrent` | `cuCtxSetCurrent` | `OFFLINE_TESTED` | Validates context handle |
| `cuCtxGetCurrent` | `cuCtxGetCurrent` | `OFFLINE_TESTED` | Returns active context or NULL |
| `cuCtxSynchronize` | `cuCtxSynchronize` | `PARTIAL` | Validates active context; pending GPU queue fence sync (Phase 5/8) |
| `cuDevicePrimaryCtxRetain` | `cuDevicePrimaryCtxRetain` | `OFFLINE_TESTED` | Reference-counted per-device primary context |
| `cuDevicePrimaryCtxRelease` | `cuDevicePrimaryCtxRelease_v2` | `OFFLINE_TESTED` | Releases BOs when refcount reaches 0 |

## Memory Management

| CUDA Driver API | ABI Symbol | Status | Notes |
|---|---|---|---|
| `cuMemAlloc` | `cuMemAlloc_v2` | `HARDWARE_VALIDATED` | Allocates real RX 590 GME VRAM/GTT GEM BO via AMDGPU DRM dev backend + `amdrive-memory` VA tracking |
| `cuMemFree` | `cuMemFree_v2` | `HARDWARE_VALIDATED` | Unmaps and calls `DRM_IOCTL_GEM_CLOSE`; rejects double-free/invalid VA |
| `cuMemGetInfo` | `cuMemGetInfo_v2` | `OFFLINE_TESTED` | Reports tracked free & total VRAM bytes |
| `cuMemcpyHtoD` | `cuMemcpyHtoD_v2` | `DIFFERENTIAL_PASS` | STRICT PASS (0/262,144 differing bytes) vs RX 590 GME golden capture |
| `cuMemcpyDtoH` | `cuMemcpyDtoH_v2` | `DIFFERENTIAL_PASS` | STRICT PASS (0/262,144 differing bytes) vs RX 590 GME golden capture |
| `cuMemcpyDtoD` | `cuMemcpyDtoD_v2` | `DIFFERENTIAL_PASS` | STRICT PASS (0/262,144 differing bytes) vs RX 590 GME golden `memcpy_d2d` (dev backend staging; SDMA path in Phase 5) |
| `cuMemsetD8` | `cuMemsetD8_v2` | `OFFLINE_TESTED` | Bounds-checked write into mapped DRM BO |
| `cuMemsetD16` | `cuMemsetD16_v2` | `OFFLINE_TESTED` | Alignment & bounds-checked 16-bit pattern write |
| `cuMemsetD32` | `cuMemsetD32_v2` | `DIFFERENTIAL_PASS` | STRICT PASS (0/262,144 differing bytes) vs RX 590 GME golden `memset_d32` |

## Module & Kernel Execution

| CUDA Driver API | ABI Symbol | Status | Notes |
|---|---|---|---|
| `cuModuleLoad` | `cuModuleLoad` | `NOT_IMPLEMENTED` | File-backed wrapper planned next |
| `cuModuleLoadData` | `cuModuleLoadData` | `OFFLINE_TESTED` | Compiles real PTX -> LLVM 21 -> verified `EM_AMDGPU` (`gfx803`, `0x2a`) ELF64; rejects CUBIN/SASS with `CUDA_ERROR_NO_BINARY_FOR_GPU` |
| `cuModuleLoadDataEx` | `cuModuleLoadDataEx` | `OFFLINE_TESTED` | Delegates to `cuModuleLoadData` |
| `cuModuleGetFunction` | `cuModuleGetFunction` | `OFFLINE_TESTED` | Resolves compiled `gfx803` kernel symbol names |
| `cuModuleGetGlobal` | `cuModuleGetGlobal_v2` | `NOT_IMPLEMENTED` | Pending PTX global symbol lowering |
| `cuModuleUnload` | `cuModuleUnload` | `OFFLINE_TESTED` | Releases module & child function handles |
| `cuLaunchKernel` | `cuLaunchKernel` | `PARTIAL` | Validates grid/block dims via `PolarisHal::wavefronts_per_block` and **honestly returns `CUDA_ERROR_NOT_SUPPORTED`** until native Polaris compute queue execution (Phase 5/8) is wired |

## Streams, Events & Errors

| CUDA Driver API | ABI Symbol | Status | Notes |
|---|---|---|---|
| `cuStreamCreate` / `cuStreamDestroy` / `cuStreamSynchronize` / `cuStreamQuery` | `cuStreamCreate`, `cuStreamDestroy_v2`, `cuStreamSynchronize`, `cuStreamQuery` | `PARTIAL` | Handle lifecycle implemented; hardware queue binding pending Phase 5/8 |
| `cuEventCreate` / `cuEventRecord` / `cuEventSynchronize` / `cuEventElapsedTime` / `cuEventDestroy` | `cuEventCreate`, `cuEventRecord`, `cuEventSynchronize`, `cuEventElapsedTime`, `cuEventDestroy_v2` | `PARTIAL` | Host timestamp lifecycle implemented; GPU hardware event sync pending Phase 5/8 |
| `cuGetErrorName` / `cuGetErrorString` | `cuGetErrorName`, `cuGetErrorString` | `OFFLINE_TESTED` | Verified static NUL-terminated error strings |
