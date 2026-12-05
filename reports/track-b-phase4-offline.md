# Track B Report — Phase IV §21 Native Rust AMD Polaris 10 Driver Lifecycle, BO Ownership & Timeline Sync

- **Date:** 2026-12-05
- **Branch:** `phase4/native-driver` (base `ba3c3d9`)
- **Track:** Track B — Native Rust AMD Polaris 10 (`gfx803`) Kernel/HAL Driver (strictly separated from Track A Mesa RADV Vulkan backend)
- **Track B Offline Gate Status:** **`UNIT_PASS` / `BUILD_PASS`** (`OFFLINE_PASS`)
- **Milestone B (Live Native `amdrive.ko` Hardware Bind / Raw PM4 Execution):** **`BLOCKED`** (single display-driving host GPU `0000:03:00.0`; `MockMmioBus` and offline `amdrive.ko` builds are never equated with `NATIVE_HARDWARE_PASS` per `AGENTS.md` §§5–6)

---

## 1. Implemented Subsystems & Upstream Evidence

All Track B HAL code in `crates/amdrive-polaris` remains strictly `#![no_std]`, `#![forbid(unsafe_code)]`, `#![deny(clippy::unwrap_used)]`, and zero-heap. Upstream hardware facts were verified against `torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790` (`vi.c`, `amdgpu_device.c`, `tonga_ih.c`, `gfx_v8_0.c`, `sdma_v3_0.c`, `gmc_v8_0.c`, `amdgpu_cs.c`, `amdgpu_gem.c`, `amdgpu_bo_list.c`, `gfx_8_0_d.h`, `gfx_8_0_sh_mask.h`, `oss_3_0_sh_mask.h`) and `QuixiAI/nvdriver@db720ba4a63275b30f604d574908a641638ff354`.

| Deliverable | Files | Verified Capabilities | Status |
|---|---|---|---|
| **Device Lifecycle & Bring-Up FSM** | [`crates/amdrive-polaris/src/lifecycle.rs`](../crates/amdrive-polaris/src/lifecycle.rs), [`crates/amdrive-polaris/src/mmio.rs`](../crates/amdrive-polaris/src/mmio.rs), [`crates/amdrive-polaris/src/gpuvm.rs`](../crates/amdrive-polaris/src/gpuvm.rs) | `PolarisDeviceController` implementing `Unprobed -> PciValidated -> MmioMapped -> UcodeValidated -> GmcV8Ready -> IhV3Ready -> SdmaV3Ready -> GfxMecReady -> Operational -> Suspending/Resetting -> Stopped`, strict reverse-order rollback (`BringupFaultInjection`), `Gmc8GpuVm::placeholder()` / `reinit()` in-place zero-stack init, `MockMmioBus::reset()`, and newly verified `MM_CP_MEC_CNTL`, `MM_CP_HQD_ACTIVE`, `CP_MEC_CNTL_MEC_ME{1,2}_HALT_MASK`, `SDMA_F32_CNTL_HALT_MASK`, `SDMA_GFX_IB_CNTL_IB_ENABLE_MASK`, `SDMA_GFX_DOORBELL_ENABLE_MASK` | `UNIT_PASS` |
| **BO Ownership & Fence Residency Table** | [`crates/amdrive-polaris/src/bo.rs`](../crates/amdrive-polaris/src/bo.rs) | Fixed-capacity `BoTable<MAX_BOS>` supporting `Vram` (`0x4`), `Gtt` (`0x2`, auto `SYSTEM\|SNOOPED`), `Doorbell` (`0x40`), per-context ownership checks, refcounting, `Gmc8GpuVm` mapping linkage, fence pinning (`pin_to_fence` / `retire_fences`) refusing premature unmap/free while fenced, `VRAM_LOST` selective invalidation, and deterministic `teardown_context` / `teardown_all` | `UNIT_PASS` |
| **Syncobj / Timeline Semaphore Model** | [`crates/amdrive-polaris/src/sync.rs`](../crates/amdrive-polaris/src/sync.rs) | `SyncTimelineTable` enforcing monotonic 64-bit timeline points, cross-ring wait gating (`can_admit_job`), `process_ih_completion` routing `SDMA_TRAP` (`224`) & `CP_EOP` (`181`) to `FenceTimeline` + timeline advancement, and reset cancellation faulting pending waiters with `DeviceLost` | `UNIT_PASS` |
| **End-to-End Offline Bring-Up & Sync Test** | [`crates/amdrive-polaris/tests/offline_device_bringup_and_sync.rs`](../crates/amdrive-polaris/tests/offline_device_bringup_and_sync.rs) | Exercises rollback on `FailAtGfxMec`, full bring-up, multi-placement BO alloc/map/TLB flush, cross-ring SDMA-before-Compute wait refusal & unblocking via `SDMA_TRAP`, premature BO free refusal while fenced, `CP_EOP` completion, `GFX_PAGE_INV_FAULT` (`146`) + `VRAM_LOST` recovery (guilty ban & GTT survivor preservation), suspend/resume, and clean shutdown on `MockMmioBus` | `UNIT_PASS` |
| **Linux 7.0 `amdrive.ko` Kbuild Extensions** | [`crates/amdrive-kmod/src/lib.rs`](../crates/amdrive-kmod/src/lib.rs), [`kernel/linux/amdrive_shim.c`](../kernel/linux/amdrive_shim.c), [`kernel/linux/Makefile`](../kernel/linux/Makefile) | Added `#![no_std]` C-ABI entry points `amdrive_rust_device_lifecycle_self_test` and `amdrive_rust_bo_sync_self_test` (total **12** exported Rust symbols), `.bss`-backed scratch (`KmodBssCell` guarded by `AtomicBool` lock) keeping all kernel stack frames `<= 216 B`, wired `-u` flags and `amdrive_init` self-checks | `BUILD_PASS` |
| **Phase IV Lifecycle Hardware Spec** | [`reverse-engineering/hardware-specifications/polaris10-lifecycle-v4.md`](../reverse-engineering/hardware-specifications/polaris10-lifecycle-v4.md) | Complete IP block ordering, rollback, newly verified register constants, BO placement & timeline sync specification | `SPECIFIED` |

---

## 2. Offline Verification & Kernel Object Audit Results

### 2.1 Rust Formatting, Clippy & Tests
- `cargo fmt --all --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS** (0 warnings; `#![forbid(unsafe_code)]` and `#![deny(clippy::unwrap_used)]` enforced in `amdrive-polaris`)
- `cargo test -p amdrive-polaris -p amdrive-kmod`:
  - `amdrive-polaris` unit tests: **44/44 PASS**
  - `host_firmware_header_validation`: **1/1 PASS**
  - `offline_driver_lifecycle`: **1/1 PASS**
  - `offline_device_bringup_and_sync`: **1/1 PASS**
  - `amdrive-kmod` unit tests: **1/1 PASS**

### 2.2 Linux `7.0.0-44-generic` Kbuild & Static Binary Audit
Executed `make -C kernel/linux modules` without ever loading `amdrive.ko` (`insmod`/`modprobe` strictly forbidden), followed by `make -C kernel/linux clean`:
- **`modinfo kernel/linux/amdrive.ko`:**
  - `name`: `amdrive`
  - `vermagic`: `7.0.0-44-generic SMP preempt mod_unload modversions`
  - `license`: `Dual MIT/GPL`
  - `retpoline`: `Y`
  - `parm`: `allow_unsafe_bind` (`bool`, defaults to `false`; no PCI `alias:` / `MODULE_DEVICE_TABLE`)
- **`nm kernel/linux/amdrive.ko | grep amdrive_rust_`:** All **12** `amdrive_rust_*` symbols present as `T`:
  - `amdrive_rust_bo_sync_self_test`, `amdrive_rust_classify_polaris10`, `amdrive_rust_decode_gmc8_fault_status`, `amdrive_rust_decode_ih_iv`, `amdrive_rust_device_lifecycle_self_test`, `amdrive_rust_encode_gmc8_pte`, `amdrive_rust_recovery_self_test`, `amdrive_rust_validate_compute_ib`, `amdrive_rust_validate_polaris_va`, `amdrive_rust_validate_sdma_v3_ib`, `amdrive_rust_validate_ucode_common_hdr`, `amdrive_rust_wavefronts_per_block`.
- **Zero-SIMD Audit (`objdump -d`):**
  - `kernel/linux/amdrive_kmod_rust.o_shipped`: **0** `xmm`/`ymm`/`zmm` instructions.
  - `kernel/linux/amdrive.ko`: **0** `xmm`/`ymm`/`zmm` instructions.
- **Zero-GOT, Section Size & Undefined Symbol Audit:**
  - `readelf -S kernel/linux/amdrive_kmod_rust.o_shipped | grep -i got`: **0** GOT sections.
  - `size`: `amdrive_kmod_rust.o_shipped` (`text = 25581`, `data = 23680`, `bss = 1`, `dec = 49262`); `amdrive.ko` (`text = 29693`, `data = 25392`, `bss = 2`, `dec = 55087`).
  - `nm -u kernel/linux/amdrive_kmod_rust.o_shipped`: strictly `bcmp`, `memcmp`, `memcpy`, `memset`.
- **Stack Frame Audit (`objdump -d`):**
  - Initial prototype placed `Gmc8GpuVm` on the stack (`0x3b90` B); refactored to in-place `Gmc8GpuVm::reinit()` + `.bss`-backed `KmodBssCell` scratch.
  - Post-refactor maximum single-function stack allocations in `amdrive_kmod_rust.o_shipped`: `amdrive_rust_device_lifecycle_self_test` (`0xd8` = 216 B), `PolarisDeviceController::bring_up` (`0xd8` = 216 B), `validate_polaris_compute_ib` (`0x98` = 152 B), `amdrive_rust_bo_sync_self_test` (`0x78` = 120 B), `amdrive_rust_validate_compute_ib` (`0x78` = 120 B) — every function strictly `<= 216 B` (well under Linux's `1024 B` frame limit).
- **Safety Cleanup:** `make -C kernel/linux clean` removed `amdrive.ko`, `.o_shipped`, and `Module.symvers`.

---

## 3. Remaining Milestone B Blockers (`BLOCKED`)

1. **Host Display GPU Safety (`0000:03:00.0`):** Host has a single RX 590 GME actively driving the desktop via stock `amdgpu`; live `amdrive.ko` PCI probe/bind remains `BLOCKED` pending an isolated secondary GPU or VFIO QEMU pass-through VM.
2. **Real Hardware Kernel Adapters Still Deferred:** BAR5 `pci_iomap` adapter implementing `MmioBus`, `request_firmware()` loader, `dma_alloc_coherent()` page-table/ring backing, MSI IRQ bottom-half hook, and `MITIGATION_RETHUNK` kernel `rustc` objtool alignment.
