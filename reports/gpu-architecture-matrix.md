# AMD GPU Architecture Capability Matrix (`amdrive-core` §21)

- **Date:** 2026-12-06
- **Branch:** `phase5/native-driver-track-b`
- **Implementation:** [`crates/amdrive-core/src/arch.rs`](../crates/amdrive-core/src/arch.rs), [`crates/amdrive-core/src/device.rs`](../crates/amdrive-core/src/device.rs), [`crates/amdrive-core/src/lib.rs`](../crates/amdrive-core/src/lib.rs)
- **Constraints:** Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero heap allocation (`const`-evaluated static registry `GpuArchRegistry`).

> [!IMPORTANT]
> **Honest Hardware Verification Policy (`AGENTS.md` §5):**
> Only **`gfx803`** (Polaris 10/20, RX 590 GME `1002:6fdf` rev `0xe7`) has been tested on physical hardware, and **strictly on Track A (Mesa RADV Vulkan)**.
> Track B native kernel driver (`amdrive.ko`) remains **`BLOCKED`** on the single-GPU host.
> **`gfx900`, `gfx906`, `gfx1030`, and `gfx1100` are specification profiles ONLY (`UNVERIFIED`)** — no physical Vega, RDNA 2, or RDNA 3 hardware exists on this host and none is claimed as verified.

---

## 1. Upstream Evidence Sources (`reference/manifest.toml`)

Every hardware constant in `GpuArchProfile` and the matrix below is verified verbatim against pinned upstream commits:

| Repository | Pinned Commit SHA | Verified Artifacts |
|---|---|---|
| `llvm/llvm-project` | `2158560ac7fe8ad97dd59ac845a3cc74da0be4d5` | `llvm/include/llvm/BinaryFormat/ELF.h` (`EF_AMDGPU_MACH_AMDGCN_*`), `llvm/lib/Target/AMDGPU/GCNProcessors.td`, `llvm/lib/Target/AMDGPU/GCNFeatures.td` |
| `torvalds/linux` | `693c2e04e3f1d4c59af236e1211b7b8cb165a790` | `drivers/gpu/drm/amd/amdgpu/gmc_v8_0.c`, `gmc_v9_0.c`, `gmc_v10_0.c`, `gmc_v11_0.c`, `amdgpu_drv.c` |
| `mesa/mesa` | `111f037ed505dd4a3676ea050036468902b27e2f` | `src/amd/common/ac_gpu_info.c` (SIMDs/CU, LDS limits, VGPR/SGPR counts, packed 16-bit flags) |

---

## 2. Capability Matrix (`gfx803` through `gfx1100`)

### 2.1 Identity, LLVM Codegen & Honest Verification Status

| Property | `gfx803` (Polaris 10/20) | `gfx900` (Vega 10) | `gfx906` (Vega 20) | `gfx1030` (RDNA 2) | `gfx1100` (RDNA 3) |
|---|---|---|---|---|---|
| **Architecture Family** | `PolarisGcn4` (GCN 4.0 / VI) | `VegaGcn5` (GCN 5.0) | `Vega20Gcn51` (GCN 5.1) | `Rdna2` (GFX10.3) | `Rdna3` (GFX11.0) |
| **Representative GPUs** | RX 480/580/590/590 GME | RX Vega 56/64, MI25 | Instinct MI50/MI60, Radeon VII | RX 6800/6900 XT | RX 7900 XT/XTX, PRO W7900 |
| **LLVM Target / Triple** | `gfx803` / `amdgcn-amd-amdhsa` | `gfx900` / `amdgcn-amd-amdhsa` | `gfx906` / `amdgcn-amd-amdhsa` | `gfx1030` / `amdgcn-amd-amdhsa` | `gfx1100` / `amdgcn-amd-amdhsa` |
| **ELF `e_flags` (`EF_AMDGPU_MACH`)** | `0x2a` | `0x2c` | `0x2f` | `0x36` | `0x41` |
| **Track A Status (Vulkan/RADV)** | **`VULKAN_HARDWARE_VERIFIED`** | **`UNVERIFIED`** | **`UNVERIFIED`** | **`UNVERIFIED`** | **`UNVERIFIED`** |
| **Track B Status (Native Driver)** | **`BLOCKED`** | **`UNVERIFIED`** | **`UNVERIFIED`** | **`UNVERIFIED`** | **`UNVERIFIED`** |

### 2.2 Wavefront vs. Virtual CUDA Warp Separation

| Property | `gfx803` | `gfx900` | `gfx906` | `gfx1030` | `gfx1100` |
|---|---|---|---|---|---|
| **Default Physical Wavefront Size** | `64` (Wave64 only) | `64` (Wave64 only) | `64` (Wave64 only) | `32` (Wave32 default) | `32` (Wave32 default) |
| **Virtual CUDA Warp Size** | `32` | `32` | `32` | `32` | `32` |
| **Dual Wave32 / Wave64 Mode** | No (`Wave64` only) | No (`Wave64` only) | No (`Wave64` only) | **Yes** (`Wave32` + `Wave64`) | **Yes** (`Wave32` + `Wave64`) |
| **Requires Warp-32 Emulation in Default Mode** | **Yes** (half-wave masking) | **Yes** (half-wave masking) | **Yes** (half-wave masking) | **No** (1:1 Wave32) | **No** (1:1 Wave32) |

### 2.3 Numeric Dtypes & Hardware Atomics

| Capability | `gfx803` | `gfx900` | `gfx906` | `gfx1030` | `gfx1100` |
|---|---|---|---|---|---|
| **FP16 Storage (`Feature16BitInsts`)** | Yes | Yes | Yes | Yes | Yes |
| **Packed 2xFP16 Math (`VOP3P` / `v_pk_*_f16`)** | No | Yes | Yes | Yes | Yes |
| **Hardware BF16 (`WMMA` / `Dot8/9`)** | No | No | No | No | **Yes** |
| **FP64 (`FeatureFP64`)** | Yes (1/16 rate) | Yes (1/16 rate) | **Yes (Half-rate 1:2)** | Yes (1/16 rate) | Yes (1/16 rate) |
| **Hardware DP4A (`v_dot4_i32_i8` / `v_dot4_i32_iu8`)** | No (emulated) | No (emulated) | **Yes (`FeatureDot2/7`)** | **Yes (`FeatureDot2/7`)** | **Yes (`FeatureDot7/8/12`)** |
| **Hardware WMMA (`FeatureWMMA256bInsts`)** | No | No | No | No | **Yes** |
| **Global/LDS `i32`/`i64` Atomics** | Yes | Yes | Yes | Yes | Yes |
| **Global/Flat FP32 Hardware `atomicAdd`** | No (CAS loop) | No (CAS loop) | No (CAS loop) | No (CAS loop) | **Yes (`FeatureAtomicFadd*`)** |
| **LDS FP32 Hardware `ds_add_f32`** | Yes | Yes | Yes | Yes | Yes |
| **Global Packed FP16 Hardware `atomicAdd`** | No | No | No | No | No |

### 2.4 LDS, Workgroup & Execution Resource Limits

| Limit | `gfx803` | `gfx900` | `gfx906` | `gfx1030` | `gfx1100` |
|---|---|---|---|---|---|
| **LDS per CU / per Workgroup** | 64 KiB / 64 KiB | 64 KiB / 64 KiB | 64 KiB / 64 KiB | 64 KiB / 64 KiB | 64 KiB / 64 KiB |
| **LDS Allocation Granularity** | 512 B | 512 B | 512 B | 1024 B | 1024 B |
| **Max Threads per Workgroup** | 1024 | 1024 | 1024 | 1024 | 1024 |
| **Max Workgroup Dimensions `[x,y,z]`** | `[1024, 1024, 1024]` | `[1024, 1024, 1024]` | `[1024, 1024, 1024]` | `[1024, 1024, 1024]` | `[1024, 1024, 1024]` |
| **SIMDs per CU** | 4 | 4 | 4 | 2 (4 / WGP) | 2 (4 / WGP) |
| **Max Waves per SIMD** | 10 | 10 | 10 | 16 | 16 |
| **Wave64-eq VGPRs per SIMD** | 256 | 256 | 256 | 512 | 768 (`Feature1536VGPRs`) |
| **SGPRs per SIMD** | 800 | 800 | 800 | 1728 | 1728 |

### 2.5 GPUVM & Memory Capabilities

| Capability | `gfx803` | `gfx900` | `gfx906` | `gfx1030` | `gfx1100` |
|---|---|---|---|---|---|
| **GPUVM Virtual Address Bits** | **40-bit** (1 TiB) | **48-bit** (256 TiB) | **48-bit** (256 TiB) | **48-bit** (256 TiB) | **48-bit** (256 TiB) |
| **Page Table Levels** | 2 (GMC v8.1) | 4 (GMC v9.0) | 4 (GMC v9.0) | 4 (GMC v10.0) | 4 (GMC v11.0) |
| **Base Page Size** | 4096 B | 4096 B | 4096 B | 4096 B | 4096 B |
| **Sparse VMM / PRT Support** | Yes | Yes | Yes | Yes | Yes |
| **XNACK Page-Fault Replay** | No | Yes | Yes | No | No |
| **SRAM ECC Support** | No | No | Yes | No | No |

---

## 3. Architectural Separation Rules for Higher Crates

1. **Compiler (`amdrive-ptx`, `amdrive-llvm`):** Query `GpuArchRegistry::lookup(isa)` instead of hardcoding `gfx803` assumptions — e.g. select hardware `v_dot4_i32_i8` iff `profile.dtypes.dp4a_hw`, emit Wave32 natively iff `!profile.wavefront.requires_warp32_emulation_in_default_mode()`, and select CAS-loop vs. native FP32 global atomics via `profile.atomics.f32_global_hw`.
2. **Runtime (`amdrive-cuda`):** Report virtual CUDA `WARP_SIZE = profile.wavefront.virtual_cuda_warp_size` (`32`) to CUDA applications while sizing physical occupancy/LDS rounding via `profile.workgroup` and `profile.align_lds_allocation()`.
3. **Never confuse specification with verification:** Any runtime or test harness targeting `gfx900`/`gfx906`/`gfx1030`/`gfx1100` must check `profile.is_track_a_hardware_verified()` / `profile.is_track_b_hardware_verified()` and honestly report `UNVERIFIED` until real hardware tests run.
