# AMDRIVE Phase IV (§§11, 12 & 13): CUDA VMM, Memory Pools & CUDA Graph Report

**Target Hardware:** AMD Radeon RX 590 GME (`gfx803`, Polaris 10 `1002:6fdf`, 8 GiB GDDR5)  
**Backend:** Mesa RADV `26.0.8` Vulkan 1.2 Compute + Sparse Binding over Linux `amdgpu`  
**Branch:** `phase4/cuda-vmm-graph` (base `ba3c3d9`)

---

## 1. Vulkan Sparse Binding & Buffer Device Address Hardware Probe (RX 590 GME)

Live hardware probe on `AMD Radeon RX 590 GME (RADV POLARIS10)` (`vendor=0x1002`, `device=0x6fdf`):

| Vulkan Feature / Property | Probe Result | Notes |
|---|---|---|
| `VkPhysicalDeviceFeatures.sparseBinding` (idx 44) | `1` (Supported) | Enabled on logical `VkDevice` |
| `VkPhysicalDeviceFeatures.sparseResidencyBuffer` (idx 45) | `1` (Supported) | Enabled on logical `VkDevice` |
| `VkPhysicalDeviceFeatures.sparseResidencyAliased` (idx 52) | `1` (Supported) | Enables physical aliasing across VA offsets |
| `sparseProperties.residencyNonResidentStrict` | `1` (Supported) | Unmapped sparse reads return 0, writes discarded |
| Queue Family `0` (`G\|C\|T\|S`) | `flags=0xf` | Supports `VK_QUEUE_COMPUTE_BIT` + `VK_QUEUE_SPARSE_BINDING_BIT` |
| `VkPhysicalDeviceLimits.sparseAddressSpaceSize` | `0x100000000000` (16 TiB) | Hardware sparse VA space |
| Sparse `VkBuffer` (`SPARSE_BINDING\|RESIDENCY\|ALIASED` + `SHADER_DEVICE_ADDRESS`) | `rc=0` up to `120 GiB` | `alignment=4096`, `memoryTypeBits=0x2d` (incl. pure `DEVICE_LOCAL` Heap 0); `>= 124 GiB` returns `VK_ERROR_OUT_OF_DEVICE_MEMORY (-2)` |
| `vkGetBufferDeviceAddress` + `vkQueueBindSparse` + SPIR-V `PhysicalStorageBuffer64` | **VERIFIED LIVE** | Single sparse `VkBuffer` backs contiguous multi-chunk 2 MiB VMM mappings + aliasing + holes |

**Verdict:** True hardware-level CUDA VMM is **SUPPORTED and ACTIVE** on RX 590 GME (`CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 1`). `cuMemAddressReserve` creates a real sparse-resident `VkBuffer` with hardware 64-bit BDA, `cuMemCreate` allocates `VkDeviceMemory`, and `cuMemMap` / `cuMemUnmap` execute real `vkQueueBindSparse` page-table updates with fence synchronization.

---

## 2. API Support Matrix

### §11 CUDA Driver Virtual Memory Management (`libcuda.so.1` + `cuGetProcAddress` + `include/cuda.h`)

| Symbol / Attribute | Status | Implementation & Contract |
|---|---|---|
| `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` (`102`) | `HARDWARE_PASS` | Returns `1` iff live Vulkan sparse binding + BDA probe succeeds (required by `libggml-cuda.so`) |
| `CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED` (`103`) | `IMPLEMENTED` | Returns `0` honestly (cross-process FD export not implemented) |
| `CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED` (`115`) | `IMPLEMENTED` | Returns `1` |
| `cuMemGetAllocationGranularity` | `HARDWARE_PASS` | Returns `2 MiB` (`2_097_152` B) for `MINIMUM`/`RECOMMENDED` on `PINNED` + `DEVICE`; `NOT_SUPPORTED` for `MANAGED`/`HOST` |
| `cuMemAddressReserve` / `cuMemAddressFree` | `HARDWARE_PASS` | Reserves/frees sparse VA in `[0x0100_0000_0000, +15 TiB)` backed by sparse `VkBuffer`; rejects free while mapped |
| `cuMemCreate` / `cuMemRelease` | `HARDWARE_PASS` | Allocates `VkDeviceMemory` with refcounting (`user_refcount` + `active_mappings`); releasing while mapped keeps memory alive until `cuMemUnmap` |
| `cuMemMap` / `cuMemUnmap` | `HARDWARE_PASS` | Executes `vkQueueBindSparse`; supports multi-chunk contiguous VA, unmapped holes, sub-range unmap, aliasing; rejects overlap & unaligned ranges |
| `cuMemSetAccess` / `cuMemGetAccess` | `HARDWARE_PASS` | Enforces `PROT_NONE` (default), `PROT_READ`, `PROT_READWRITE` across transfers & kernel launches; rejects unmapped ranges |
| `cuMemGetAllocationPropertiesFromHandle` / `cuMemRetainAllocationHandle` | `HARDWARE_PASS` | Returns stored `CUmemAllocationProp`; retains handle from mapped `CUdeviceptr` |
| `cuMemAllocAsync` / `cuMemFreeAsync` | `IMPLEMENTED` | Driver stream-validated async alloc/free wrappers |
| `cuFuncGetParamInfo` | `IMPLEMENTED` | Exposes exact PTX `.param` byte offsets/sizes so `amdrive-cudart` graph capture deep-copies kernel args safely |

### §12 CUDA Memory Pools & Stream-Ordered Async Allocation (`libcudart.so.11.0` + `include/cuda_runtime.h`)

| Symbol | Status | Implementation & Contract |
|---|---|---|
| `cudaDeviceGetDefaultMemPool` / `cudaDeviceGetMemPool` / `cudaDeviceSetMemPool` | `HARDWARE_PASS` | Per-device default + custom pool selection |
| `cudaMemPoolCreate` / `cudaMemPoolDestroy` | `HARDWARE_PASS` | Validates `PINNED` + `DEVICE` + `maxSize`; defers destruction cleanly if allocations are still live |
| `cudaMemPoolTrimTo` | `HARDWARE_PASS` | Releases cached idle GPU allocations down to `max(used, minBytesToKeep)` via `cuMemFree_v2` |
| `cudaMemPoolGetAttribute` / `cudaMemPoolSetAttribute` | `HARDWARE_PASS` | Tracks `ReleaseThreshold`, `ReservedMemCurrent`/`High`, `UsedMemCurrent`/`High`, and reuse policy flags; rejects invalid writes to read-only current counters |
| `cudaMallocAsync` / `cudaMallocFromPoolAsync` / `cudaFreeAsync` | `HARDWARE_PASS` | Best-fit pool block reuse, OOM fallback flush-and-retry, `maxSize` enforcement, sync-point trimming above `ReleaseThreshold` |

### §13 CUDA Graphs & Stream Capture (`libcudart.so.11.0` + `include/cuda_runtime.h`)

| Symbol | Status | Implementation & Contract |
|---|---|---|
| `cudaGraphCreate` / `cudaGraphDestroy` | `HARDWARE_PASS` | Explicit DAG lifecycle & node index cleanup |
| `cudaGraphAddKernelNode` / `AddMemcpyNode` / `AddMemcpyNode1D` / `AddMemsetNode` / `AddEmptyNode` | `HARDWARE_PASS` | Deep parameter snapshots (`cuFuncGetParamInfo`), 1D/2D/3D linear memcpy (`cudaArray` honestly rejected `cudaErrorNotSupported`), 1B/2B/4B strided/contiguous memset |
| `cudaGraphAddDependencies` / `cudaGraphGetNodes` / `cudaGraphNodeGetType` | `HARDWARE_PASS` | Cycle detection (`cudaErrorInvalidValue`), deterministic node enumeration & type inspection |
| `cudaGraphKernelNodeGetAttribute` / `SetAttribute` / `SetParams` | `HARDWARE_PASS` | Supports `clusterDim = [1,1,1]` (needed by `libggml-cuda.so`), `priority`, `accessPolicyWindow`; honestly rejects `cooperative != 0` or `clusterDim > 1` with `cudaErrorNotSupported` |
| `cudaGraphInstantiate` / `cudaGraphInstantiateWithFlags` | `HARDWARE_PASS` | Kahn topological sort + cycle detection; decoupled snapshot |
| `cudaGraphExecUpdate` | `HARDWARE_PASS` | Isomorphic topology & node-type verification; updates parameters in-place or returns `cudaErrorGraphExecUpdateFailure` (`910`) with `TopologyChanged`/`NodeTypeChanged` |
| `cudaGraphLaunch` / `cudaGraphExecDestroy` | `HARDWARE_PASS` | Executes topologically sorted nodes on live RX 590 GME |
| `cudaStreamBeginCapture` / `EndCapture` / `IsCapturing` / `GetCaptureInfo` | `HARDWARE_PASS` | Captures `cudaLaunchKernel`, `cudaMemcpyAsync`, `cudaMemcpy2DAsync`, `cudaMemsetAsync`; supports `cudaEventRecord` + `cudaStreamWaitEvent` fork/join; rejects legacy stream 0 (`cudaErrorStreamCaptureUnsupported`), unjoined forks (`Unjoined`), wrong thread (`WrongThread`), invalidated captures (`Invalidated`) |

---

## 3. Honest Limitations

1. **Synchronous Queue Submission:** Current Milestone A Vulkan submissions (`DevelopmentVulkanComputeBackend::submit_one_shot`) wait on the command fence per operation. Stream ordering & MemPool reuse semantics are strictly validated, and stream capture records true DAG dependency edges, but independent streams do not yet overlap asynchronously in hardware.
2. **Single Sparse `VkBuffer` Reservation Limit:** On RX 590 GME RADV, `vkCreateBuffer` with sparse flags succeeds up to `120 GiB` and returns `VK_ERROR_OUT_OF_DEVICE_MEMORY (-2)` at `>= 124 GiB`, which `cuMemAddressReserve` surfaces honestly as `CUDA_ERROR_OUT_OF_MEMORY` (consistent with `llama.cpp`'s `ggml_cuda_pool_vmm` `32 GiB` / halving logic). Two separate `cuMemAddressReserve` calls receive distinct Vulkan BDA addresses and are not stitched into a single hardware-contiguous pointer.
3. **Unsupported Advanced Features (Honest Rejection):**
   - `CU_MEM_ALLOCATION_TYPE_MANAGED`, `CU_MEM_LOCATION_TYPE_HOST` / `HOST_NUMA`, POSIX FD / Win32 shareable handles -> `CUDA_ERROR_NOT_SUPPORTED`.
   - `cudaArray_t` in `cudaMemcpy3DParms`, cooperative kernel graph nodes (`cooperative != 0`), cluster dims `> 1`, and `cudaMallocAsync`/`cudaFreeAsync` inside stream capture -> `cudaErrorNotSupported` / `cudaErrorStreamCaptureUnsupported`.
   - Host-side `CU_MEM_ACCESS_FLAGS_PROT_*` memory protection is enforced on driver copy/memset/launch APIs; Polaris hardware MMU page-fault traps inside arbitrary pointer-offsetted shader arithmetic cannot be intercepted separately on RADV.

---

## 4. Verification Evidence (Live RX 590 GME)

All checks executed on branch `phase4/cuda-vmm-graph` inside isolated worktree `/tmp/amdrive-wt-cuda-vmm-graph`:

- `cargo fmt --all --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS** (0 warnings)
- `cargo clippy -p amdrive-{cudart,cublas,cublaslt} --no-default-features --features dynamic-driver -- -D warnings`: **PASS** (0 warnings)
- `cargo test -p amdrive-cuda -p amdrive-cudart`:
  - `amdrive-cuda` unit + integration tests (including `live_rx590_vmm_graph::driver_vmm_live_rx590_sparse_mapping_kernel_and_validation`): **PASS** (`STRICT PASS` 0 differing bytes across 6 MiB 3-chunk sparse VMM kernel)
  - `amdrive-cudart` unit + integration tests (including `live_rx590_mempool_graph::{cudart_phase4_mempool_and_async_alloc_live_rx590, cudart_phase4_graph_dag_and_stream_capture_live_rx590}`): **PASS** (`STRICT PASS` 0 differing bytes for MemPool async pipeline, explicit diamond DAG, and 3× captured graph relaunches)
