# AMD Radeon RX 590 GME (`gfx803`) Phase III §4 Memory Architecture & Bandwidth Report

- **Date:** 2026-12-03
- **Branch / Baseline:** `phase3/mem-opt` vs Phase II baseline `5331151`
- **Hardware:** AMD Radeon RX 590 GME (`1002:6fdf`, rev `0xe7`, Polaris 10 `gfx803`, 36 CUs, 8 GiB GDDR5, PCIe Gen3 x16 `8.0 GT/s`, stock clocks/thermals)
- **Backend Track:** Track A — SAFE Milestone A Mesa RADV Vulkan 1.2 (`libvulkan.so.1`) over stock Linux `amdgpu` (Milestone B native `amdrive.ko` remains `BLOCKED` and untouched)
- **Timing Method:** Host-visible H2D/D2H measured with `CLOCK_MONOTONIC` wall time (median of 5 iterations after warmup); VRAM D2D measured with 25 MHz Polaris hardware event timestamps (`cudaEventElapsedTime`).

---

## 1. RX 590 GME Vulkan Memory Heap & Type Audit

Direct `vkGetPhysicalDeviceMemoryProperties` probing on `AMD Radeon RX 590 GME (RADV POLARIS10)` reports 3 physical heaps and 7 memory types (`VkBuffer` `memoryTypeBits = 0x2d` -> types `{0, 2, 3, 5}`, `maxMemoryAllocationSize = 4,294,967,292` bytes):

| Component | Index | Size | Flags (`propertyFlags` / `heapFlags`) | Architectural Role |
|---|---:|---:|---|---|
| **Heap 0** | `0` | `8,321,499,136 B` (`7.750 GiB` / `7936.0 MiB`) | `0x1` (`DEVICE_LOCAL`) | Dedicated full-speed GDDR5 VRAM |
| **Heap 1** | `1` | `16,233,451,520 B` (`15.119 GiB` / `15481.4 MiB`) | `0x0` (`HOST`) | System RAM mapped into GPU GTT |
| **Heap 2** | `2` | `268,435,456 B` (`0.250 GiB` / `256.0 MiB`) | `0x1` (`DEVICE_LOCAL`) | CPU-visible Write-Combining BAR2 aperture |
| **MemType 0, 1** | `0, 1` | Heap `0` (`7.750 GiB`) | `0x1` (`DEVICE_LOCAL`) | **Target for `cuMemAlloc_v2` (unmapped VRAM)** |
| **MemType 2** | `2` | Heap `1` (`15.119 GiB`) | `0x6` (`HOST_VISIBLE \| HOST_COHERENT`) | Uncached WC GTT |
| **MemType 3, 4** | `3, 4` | Heap `2` (`256.0 MiB`) | `0x7` (`DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT`) | BAR2 WC VRAM (catastrophic CPU read cliff) |
| **MemType 5, 6** | `5, 6` | Heap `1` (`15.119 GiB`) | `0xe` (`HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED`) | **Target for `cuMemHostAlloc` & Staging Pool** |

### Why Phase II (`5331151`) Hit the 0.05 GiB/s Cliff
In Phase II (`5331151`), `cuMemAlloc_v2` requested `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (`MemType 3`, Heap `2`) with persistent CPU mapping:
1. Allocations up to 256 MiB landed in Write-Combining BAR2 (`Heap 2`). CPU reads of WC BAR2 during `cuMemcpyDtoH_v2` collapsed to **`0.05–0.07 GiB/s`** (`621–626 ms` for 32 MiB).
2. Two 128 MiB or 256 MiB buffers exceeded the 256 MiB BAR2 aperture and silently spilled into `HOST_VISIBLE` GTT (`Heap 1`), forcing `cuMemcpyDtoD_v2` (`vkCmdCopyBuffer`) to traverse PCIe Gen3 twice at **`2.50–2.57 GiB/s`** (`5.01–5.15 GiB/s` R+W).

---

## 2. Phase III §4 Memory Architecture Implemented

Implemented in [`crates/amdrive-cuda/src/vulkan_dev_backend.rs`](../crates/amdrive-cuda/src/vulkan_dev_backend.rs) and [`crates/amdrive-cuda/src/lib.rs`](../crates/amdrive-cuda/src/lib.rs):

1. **Pure `DEVICE_LOCAL` Allocations (`cuMemAlloc_v2`):**
   - Strictly selects `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` **without** `HOST_VISIBLE_BIT` (`MemType 0`, `Heap 0`, 7.75 GiB GDDR5) with `SHADER_DEVICE_ADDRESS_BIT` and zero CPU `vkMapMemory`.
   - Falls back to `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` only if pure `DEVICE_LOCAL` is exhausted, and still never CPU-maps device buffers (preventing accidental WC BAR2 reads).
2. **Reusable Cached GTT Staging Pool (`StagingPool`):**
   - Per-context pool of persistently mapped `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (`MemType 5`, `Heap 1`) staging buffers using tiered buckets (`64 KiB`, `256 KiB`, `1 MiB`, `4 MiB`, `8 MiB`).
   - Strict MRU exact-bucket / smallest-fit reuse, LRU eviction bounded by a `64 MiB` byte cap, and complete `vkUnmapMemory`/`vkDestroyBuffer`/`vkFreeMemory` teardown on `cuCtxDestroy_v2`.
   - Pre-allocated reusable `CommandSlot`s (`general_slot` and `transfer_slots[0..2]`) eliminate per-transfer `VkFence`/`VkCommandBuffer` creation/destruction overhead.
3. **DMA Transfers & GPU Memsets (`H2D`, `D2H`, `D2D`, `MemsetD8`/`D16`/`D32`):**
   - **Pageable H2D / D2H (`<= 4 MiB`):** Single pooled cached GTT staging buffer + `vkCmdCopyBuffer` + barrier (`emit_post_transfer_barrier` on H2D, `emit_d2h_staging_barrier` on D2H).
   - **Pageable H2D / D2H (`> 4 MiB`):** Ping-pong double-buffered `4 MiB` streaming across `transfer_slots[0..2]` overlapping CPU `memcpy` (within 30 MiB L3 cache) and GPU PCIe DMA.
   - **Pinned Host Memory (`cuMemHostAlloc`):** Retains `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` + `SHADER_DEVICE_ADDRESS` for direct zero-copy GPU kernel access, AND `cuMemcpyHtoD_v2` / `cuMemcpyDtoH_v2` recognizing any registered `[base, base + size)` pinned host range issue **zero-extra-copy direct `vkCmdCopyBuffer` DMA**.
   - **Overlapping Intra-Buffer D2D:** Directional chunked staging bounce protects overlapping `cuMemcpyDtoD_v2` within the same `VkBuffer`.
   - **GPU `MemsetD8` / `MemsetD16` / `MemsetD32`:** `vkCmdFillBuffer` (4-byte aligned bulk) combined with a 4-byte staging copy for unaligned head/tail bytes in one submission, requiring zero CPU mapping of VRAM and `O(1)` host staging memory.
4. **Explicit Memory Budget Tracking & Telemetry:**
   - Separately tracks `vram_total_bytes`, `device_vram_allocated`, `pinned_host_bytes`, `staging_pool.current_bytes`, `pure_device_local_allocs`, `bar2_fallback_allocs`, and transfer path counters (`staged_h2d_transfers`, `staged_d2h_transfers`, `direct_pinned_dma_transfers`).
   - `cuMemGetInfo_v2` reports `free = vram_total_bytes - device_vram_allocated` without deducting `cuMemHostAlloc` GTT buffers from VRAM free capacity.

---

## 3. Real Before vs After RX 590 GME Benchmarks

### 3.1 Four-Size Transfer Matrix (`1 MiB`, `32 MiB`, `128 MiB`, `256 MiB`, median of 5 runs after warmup)

| Size | Path | Before (`5331151`) Latency | Before Throughput | After (`phase3/mem-opt`) Latency | After Throughput | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| `1 MiB` | Pageable H2D | `0.135 ms` | `7.26 GiB/s` | `0.338 ms` | `2.89 GiB/s` | `0.40×` *(1)* |
| `1 MiB` | **Pageable D2H** | `15.911 ms` | **`0.06 GiB/s`** | `0.339 ms` | **`2.88 GiB/s`** | **`48.0×`** |
| `1 MiB` | Pinned H2D | `0.141 ms` | `6.91 GiB/s` | `0.214 ms` | `4.56 GiB/s` | `0.66×` *(1)* |
| `1 MiB` | **Pinned D2H** | `15.744 ms` | **`0.06 GiB/s`** | `0.194 ms` | **`5.04 GiB/s`** | **`84.0×`** |
| `1 MiB` | **VRAM D2D** | `0.186 ms` | `5.24 GiB/s` (`10.48` R+W) | `0.142 ms` | **`6.87 GiB/s` (`13.75` R+W)** | **`1.31×`** |
| `32 MiB` | Pageable H2D | `3.494 ms` | `8.94 GiB/s` | `6.093 ms` | `5.13 GiB/s` | `0.57×` *(1)* |
| `32 MiB` | **Pageable D2H** | `621.150 ms` | **`0.05 GiB/s`** | `4.413 ms` | **`7.08 GiB/s`** | **`141.6×`** |
| `32 MiB` | Pinned H2D | `3.363 ms` | `9.29 GiB/s` | `3.424 ms` | **`9.13 GiB/s`** | `0.98×` |
| `32 MiB` | **Pinned D2H** | `425.538 ms` | **`0.07 GiB/s`** | `3.483 ms` | **`8.97 GiB/s`** | **`128.1×`** |
| `32 MiB` | **VRAM D2D** | `5.790 ms` | `5.40 GiB/s` (`10.79` R+W) | `0.558 ms` | **`55.98 GiB/s` (`111.96` R+W)** | **`10.37×`** |
| `128 MiB` | Pageable H2D | `15.551 ms` | `8.04 GiB/s` | `20.548 ms` | `6.08 GiB/s` | `0.76×` *(1,2)* |
| `128 MiB` | Pageable D2H | `15.050 ms` | `8.31 GiB/s` *(GTT)* | `15.445 ms` | **`8.09 GiB/s`** *(VRAM)* | `0.97×` |
| `128 MiB` | Pinned H2D | `14.696 ms` | `8.51 GiB/s` | `13.359 ms` | **`9.36 GiB/s`** | `1.10×` |
| `128 MiB` | Pinned D2H | `14.827 ms` | `8.43 GiB/s` *(GTT)* | `12.912 ms` | **`9.68 GiB/s`** *(VRAM)* | `1.15×` |
| `128 MiB` | **VRAM D2D** | `48.563 ms` | `2.57 GiB/s` (`5.15` R+W) | `1.687 ms` | **`74.10 GiB/s` (`148.20` R+W)** | **`28.8×`** |
| `256 MiB` | Pageable H2D | `30.165 ms` | `8.29 GiB/s` | `40.747 ms` | `6.14 GiB/s` | `0.74×` *(1,2)* |
| `256 MiB` | Pageable D2H | `30.832 ms` | `8.11 GiB/s` *(GTT)* | `29.553 ms` | **`8.46 GiB/s`** *(VRAM)* | `1.04×` |
| `256 MiB` | Pinned H2D | `28.419 ms` | `8.80 GiB/s` | `26.714 ms` | **`9.36 GiB/s`** | `1.06×` |
| `256 MiB` | Pinned D2H | `27.808 ms` | `8.99 GiB/s` *(GTT)* | `27.266 ms` | **`9.17 GiB/s`** *(VRAM)* | `1.02×` |
| `256 MiB` | **VRAM D2D** | `99.897 ms` | `2.50 GiB/s` (`5.01` R+W) | `3.041 ms` | **`82.22 GiB/s` (`164.44` R+W)** | **`32.9×`** |

*(1) In Phase II `5331151`, `cuMemAlloc_v2` CPU-mapped BAR2/GTT directly so H2D bypassed `vkCmdCopyBuffer` at the cost of the `0.05 GiB/s` WC D2H cliff and `2.50–5.40 GiB/s` D2D. In Phase III, pure `DEVICE_LOCAL` buffers are never CPU-mapped: Pageable H2D pays one host-RAM `memcpy` into cached GTT staging (~8.77 GiB/s single-thread) overlapped with 4 MiB PCIe DMA chunks (`5.13–6.14 GiB/s`), while Pinned H2D (`cuMemHostAlloc`) reaches full **`9.13–9.36 GiB/s`** via zero-extra-copy DMA.*  
*(2) At 128–256 MiB in Phase II, both buffers exceeded the 256 MiB BAR2 aperture and spilled to GTT, artificially boosting CPU readback at the expense of device bandwidth (`5.01–5.15 GiB/s` R+W D2D).*

### 3.2 Standard `tests/c-abi/bench_rx590.c` Results (`dist/lib/` Release Build)

| Metric | Before (`5331151`) | After (`phase3/mem-opt`) |
|---|---|---|
| `32 MiB` Pageable H2D / D2H | `8.91 GiB/s` / **`0.05 GiB/s`** | `5.50 GiB/s` / **`7.30 GiB/s`** (**146.0× D2H**) |
| `32 MiB` Pinned H2D / D2H | `9.11 GiB/s` / **`0.07 GiB/s`** | `9.08 GiB/s` / **`8.82 GiB/s`** (**126.0× D2H**) |
| `32 MiB` VRAM D2D | `5.35 GiB/s` (`10.71` R+W) | **`57.58 GiB/s` (`115.16 GiB/s` R+W, 10.8×)** |
| `128 MiB` Pageable H2D / D2H | `8.60 GiB/s` / `9.43 GiB/s` *(GTT)* | `5.87 GiB/s` / **`8.46 GiB/s`** *(VRAM)* |
| `128 MiB` Pinned H2D / D2H | `9.36 GiB/s` / `9.41 GiB/s` *(GTT)* | `9.35 GiB/s` / **`9.63 GiB/s`** *(VRAM)* |
| `128 MiB` VRAM D2D | `2.56 GiB/s` (`5.12` R+W) | **`76.45 GiB/s` (`152.90 GiB/s` R+W, 29.9×)** |
| SGEMM `256³ / 512³ / 1024³ / 2048³` | `153.4 / 605.7 / 916.5 / 1087.8 GFLOP/s` | `157.44 / 513.38 / 921.64 / 1074.86 GFLOP/s` |
| Odd-Dim SGEMM (`1×1×1`, `7×13×19`, `33×65×49`) | 3/3 `STRICT PASS` | 3/3 `STRICT PASS` (`0.000e+00`) |

---

## 4. Verification Summary & Remaining Limitations

All live RX 590 GME correctness and regression suites ran after the final edit:
- `cargo test -p amdrive-cuda --test live_rx590_memory_opt`: **PASS** (pure `DEVICE_LOCAL` placement across `1 B..=256 MiB`, `STRICT PASS` bit-exact H2D/D2H/D2D/MemsetD8/D16/D32, unaligned offsets, overlapping D2D, pinned zero-copy + direct DMA, async stream sync, staging pool reuse & 64 MiB cap, `cuMemGetInfo_v2` VRAM-only accounting, OOM handling, and context teardown).
- `cargo test -p amdrive-cuda -p amdrive-cudart -p amdrive-cublas`: **ALL PASS** (including `live_rx590_differential` 9/9 golden `STRICT PASS`, `live_rx590_driver_api_phase2`, `live_rx590_multiseed_differential`, `live_rx590_ptx_phase2`, `live_rx590_ml_kernels`, `live_rx590_fatbin_lz4`).
- `multi_lib_single_runtime`: **PASS** (`max_abs_err=0.00e+00`, `diffs=0`).
- `llama_transformer_block`: **NUMERICAL PASS** (`3.229 ms`, `3.70 MiB` VRAM, `max_abs_err=5.343e-07`, `0 / 16384` mismatches).
- Unmodified `NVIDIA/cuda-samples@0ec046d5` (`vectorAddDrv` + `matrixMulDrv` `2.741 ms`): **PASS**.
- `libcuda.so.1` exported symbol count preserved at **90** (`T cu*`).

### Known Limitations
1. Track A uses Mesa RADV Vulkan 1.2 (`vkCmdCopyBuffer` / `vkCmdFillBuffer`) over Linux `amdgpu`; native `amdrive.ko` + hardware SDMA v3.0 ring submission (Milestone B) remains `BLOCKED` on this single-GPU desktop host.
2. Pageable H2D throughput (`5.13–6.14 GiB/s` at 32–256 MiB) is bounded by single-threaded host `memcpy` into cached GTT (`~8.77 GiB/s`) contending on DRAM bandwidth alongside PCIe Gen3 x16 DMA; callers seeking peak ~9.1–9.4 GiB/s H2D bandwidth should use `cuMemHostAlloc` / `cudaHostAlloc` pinned buffers.
3. Vulkan queue submissions in `DevelopmentVulkanComputeBackend` remain serialized under the runtime Mutex (`queue_wait_idle`/fence wait per operation); true concurrent multi-stream async overlap across multiple Vulkan queues is future work.
