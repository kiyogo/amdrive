# Hardware Specification: Polaris 10 (`gfx803`) Device Lifecycle, BO Ownership, & Timeline Sync

Status: **EVIDENCE-BACKED SPECIFICATION**
Primary Reference: `torvalds/linux` commit `693c2e04e3f1d4c59af236e1211b7b8cb165a790` (2026-12-01) under `drivers/gpu/drm/amd/` & `include/uapi/drm/amdgpu_drm.h`.
Methodology Reference: `QuixiAI/nvdriver` commit `db720ba4a63275b30f604d574908a641638ff354` (`#![no_std]` Rust core + thin C kernel shim, zero-SIMD/zero-GOT/stack-safe kernel object audits).

---

## 1. Polaris 10 (`CHIP_POLARIS10`) IP Block Bring-up & Teardown Ordering

Verified directly in `drivers/gpu/drm/amd/amdgpu/vi.c` (`vi_set_ip_blocks`, lines 2109–2127) and `drivers/gpu/drm/amd/amdgpu/amdgpu_device.c` (`amdgpu_device_ip_init` lines 2390–2501, `amdgpu_device_ip_fini_early` lines 2899–2930, `amdgpu_device_ip_fini` lines 2969–3010):

1. **PCI Identification & HAL Validation** (`amdgpu_drv.c`): `1002:67DF`, `1002:6FDF`, and revision-gated `1002:67FF` (`0xE3`, `0xE7`, `0xF3`, `0xF7`), plus `PolarisHal` capability invariants (`wavefront_size=64`, `page_size=4096`, `vm_address_bits<=40`).
2. **`vi_common_ip_block` (`MmioMapped`)**: Validates BAR5 MMIO bus access and confirms `MM_BIF_FB_EN` (`0x1524`, `bif_5_0_d.h`) has `FB_READ_EN` (`0x1`) and `FB_WRITE_EN` (`0x2`) active.
3. **Microcode Validation (`UcodeValidated`)**: Parses & IEEE CRC-32 verifies `common_firmware_header` + engine-specific headers (`gfx_v1_0` for `MEC`, `sdma_v1` / `v1_1` for `SDMA0/1`, `rlc_v2_0` for `RLC`) matching `amdgpu_ucode.c:amdgpu_ucode_validate`.
4. **`gmc_v8_1_ip_block` (`GmcV8Ready`)**: Initializes `Gmc8GpuVm` (2-level 40-bit GPUVM, `PAGE_TABLE_DEPTH=1`, `PAGE_TABLE_BLOCK_SIZE=9`), programs `MM_VM_CONTEXT<vmid>_PAGE_TABLE_BASE_ADDR`, enables `MM_VM_CONTEXT1_CNTL` (`0x0505`), and issues `MM_VM_INVALIDATE_REQUEST` (`0x051E`) / reads `MM_VM_INVALIDATE_RESPONSE` (`0x051F`).
5. **`tonga_ih_ip_block` (`IhV3Ready`)**: Programs `MM_IH_RB_BASE` (`0x0E31`), zeros `MM_IH_RB_RPTR`/`WPTR` (`0x0E32`/`0x0E33`), and enables ring + interrupts in `MM_IH_RB_CNTL` (`0x0E30`) per `tonga_ih.c:tonga_ih_enable_interrupts()`.
6. **`sdma_v3_1_ip_block` (`SdmaV3Ready`)**: Halts `MM_SDMA0_F32_CNTL` (`0x3412`), programs `MM_SDMA0_GFX_RB_BASE/_HI` (`0x3481`/`0x3482`), enables `MM_SDMA0_GFX_IB_CNTL` (`0x348A`), enables doorbell (`MM_SDMA0_GFX_DOORBELL = 0x3492`, bit `28` `SDMA0_GFX_DOORBELL__ENABLE_MASK = 0x1000_0000` + `0x1E0`), sets `MM_SDMA0_GFX_RB_CNTL` (`0x3480`), and unhalts `MM_SDMA0_F32_CNTL = 0`.
7. **`gfx_v8_0_ip_block` (`GfxMecReady` -> `Operational`)**: Unhalts MEC compute micro-engines (`MM_CP_MEC_CNTL = 0x208D` written `0` per `gfx_v8_0.c:gfx_v8_0_cp_compute_enable(adev, true)`).

### Rollback, Suspend/Resume, and Teardown Invariants

- **Fail-Safe Bring-up Rollback:** Failure at any stage `K` executes `rollback_partial_init()` in strict reverse IP order (`GfxMec` -> `SdmaV3` -> `IhV3` -> `GmcV8` -> `Ucode` -> `Mmio` -> `Pci`), halting `MM_CP_MEC_CNTL` (`CP_MEC_CNTL__MEC_ME1_HALT_MASK = 0x4000_0000 | CP_MEC_CNTL__MEC_ME2_HALT_MASK = 0x1000_0000`, `gfx_8_0_sh_mask.h:2767,2771`), disabling SDMA0 (`SDMA0_F32_CNTL__HALT_MASK = 0x1`, `oss_3_0_sh_mask.h:1615`), disabling IH (`tonga_ih_disable_interrupts`), clearing `MM_VM_CONTEXT1_CNTL`, tearing down GPUVM/BOs/syncobjs, and transitioning to `DeviceLifecycleState::Stopped`.
- **Suspend / Resume:** `suspend()` refuses if fences remain pending, halts MEC -> SDMA0 -> IH (`Suspending`), and `resume()` re-programs GMC v8 + flushes TLB -> IH -> SDMA0 -> MEC (`Operational`).

---

## 2. Verified Newly Added Register Offsets & Bitmasks (`torvalds/linux@693c2e04`)

| Constant | File & Line | Hex Value | Purpose |
|---|---|---:|---|
| `mmCP_MEC_CNTL` | `include/asic_reg/gca/gfx_8_0_d.h:357` | `0x208D` | MEC ME1/ME2 halt/unhalt control |
| `mmCP_HQD_ACTIVE` | `include/asic_reg/gca/gfx_8_0_d.h:632` | `0x3247` | HQD active status register |
| `CP_MEC_CNTL__MEC_ME2_HALT_MASK` | `include/asic_reg/gca/gfx_8_0_sh_mask.h:2767` | `0x1000_0000` | Halt compute micro-engine 2 |
| `CP_MEC_CNTL__MEC_ME1_HALT_MASK` | `include/asic_reg/gca/gfx_8_0_sh_mask.h:2771` | `0x4000_0000` | Halt compute micro-engine 1 |
| `SDMA0_F32_CNTL__HALT_MASK` | `include/asic_reg/oss/oss_3_0_sh_mask.h:1615` | `0x0000_0001` | Halt SDMA0 F32 microcontroller |
| `SDMA0_GFX_IB_CNTL__IB_ENABLE_MASK` | `include/asic_reg/oss/oss_3_0_sh_mask.h:1943` | `0x0000_0001` | Enable SDMA0 IB execution |
| `SDMA0_GFX_DOORBELL__ENABLE_MASK` | `include/asic_reg/oss/oss_3_0_sh_mask.h:1981` | `0x1000_0000` | Enable SDMA0 PCIe doorbell |

---

## 3. Buffer Object Ownership & Placement Domains (`crates/amdrive-polaris/src/bo.rs`)

Modeled on `include/uapi/drm/amdgpu_drm.h`, `amdgpu_gem.c`, `amdgpu_bo_list.c`, and `amdgpu_object.c`:
- **Placements:** `BoPlacement::Vram` (`0x04` = `AMDGPU_GEM_DOMAIN_VRAM`), `BoPlacement::Gtt` (`0x02` = `AMDGPU_GEM_DOMAIN_GTT`, forces `PteFlags::SYSTEM | PteFlags::SNOOPED`), `BoPlacement::Doorbell` (`0x40` = `AMDGPU_GEM_DOMAIN_DOORBELL`).
- **Fence Residency Protection:** `pin_to_fence()` binds up to `MAX_BO_FENCE_PINS` concurrent `(ring, fence_seq)` pins; `unmap_bo()` and final `release_bo()` (`refcount == 1`) return `Err(DriverError::PermissionDenied)` until `retire_fences()` observes `is_seq_signaled(hw_seq, pin.fence_seq)`.
- **`VRAM_LOST` Semantics:** `handle_vram_lost()` clears GPUVM mappings and marks only `BoPlacement::Vram` entries `vram_lost = true` (`DeviceLost` on future map), preserving `Gtt` and `Doorbell` backing objects.

---

## 4. DRM-Style Timeline Syncobjs & Cross-Ring Gating (`crates/amdrive-polaris/src/sync.rs`)

Modeled on `include/uapi/drm/amdgpu_drm.h` (`AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT = 0x08`, `SIGNAL = 0x09`) and `amdgpu_cs.c` (`amdgpu_cs_process_syncobj_timeline_{in,out}_dep`):
- `SyncTimelineTable` tracks monotonic 64-bit `completed_point` / `submitted_point` per `SyncObjHandle` and binds GPU ring fences `(PolarisRingKind, u32)` to target timeline points.
- `can_admit_job(wait_deps)` blocks ring submission (`Ok(false)`) until `completed_point >= dep.point`, and fails waiters with `Err(DriverError::DeviceLost)` if a producing fence was canceled on GPU reset.
- `process_ih_completion()` routes `VISLANDS30_IV_SRCID_SDMA_TRAP` (`224`) and `VISLANDS30_IV_SRCID_CP_EOP` (`181`) simultaneously through `FenceTimeline::process_hw_seq()` and `SyncTimelineTable::on_ring_fence_signaled()`, enabling deterministic cross-ring SDMA-before-Compute ordering.
