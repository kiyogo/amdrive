# Track B Report — Phase III §10 Native Rust AMD Polaris 10 Offline Driver

- **Date:** 2026-12-03
- **Branch:** `phase3/driver-native` (base `5331151`)
- **Track:** Track B — Native Rust AMD Polaris 10 (`gfx803`) Kernel/HAL Driver (strictly separated from Track A Mesa RADV Vulkan backend)
- **Track B Offline Gate Status:** **`UNIT_PASS` / `BUILD_PASS`** (`OFFLINE_PASS`)
- **Milestone B (Live Native `amdrive.ko` Hardware Bind / Raw PM4 Execution):** **`BLOCKED`** (single display-driving host GPU `0000:03:00.0`; requires an isolated secondary Polaris GPU or VFIO pass-through VM per `AGENTS.md` §6)

---

## 1. Implemented Subsystems & Upstream Verification

All new Track B HAL code in `amdrive-polaris` is strictly `#![no_std]`, `#![forbid(unsafe_code)]`, `#![deny(clippy::unwrap_used)]`, and zero-heap. Upstream hardware facts were verified directly against `torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790` (`drivers/gpu/drm/amd/`).

| Deliverable | Files | Verified Evidence & Capabilities | Status |
|---|---|---|---|
| **Typed Mockable MMIO & Register Spec** | [`crates/amdrive-polaris/src/mmio.rs`](../crates/amdrive-polaris/src/mmio.rs), [`reverse-engineering/hardware-specifications/polaris10-sdma-gpuvm-mmio.md`](../reverse-engineering/hardware-specifications/polaris10-sdma-gpuvm-mmio.md) | `RegOffset` newtype (`dword()` / `byte_offset()`), verified Polaris DWORD offsets from `gmc_8_1_d.h`, `gfx_8_0_d.h`, `oss_3_0_d.h`, `bif_5_0_d.h` (`mmGRBM_STATUS=0x2004`, `mmSRBM_STATUS=0x0394`, `mmVM_CONTEXT1_PROTECTION_FAULT_{ADDR=0x053F,STATUS=0x0537,DEFAULT_ADDR=0x0547}`, `mmIH_RB_{CNTL=0x0E30,RPTR=0x0E32,WPTR=0x0E33}`, `mmSDMA0_GFX_RB_CNTL=0x3480`), safe `MmioBus` trait, `MockMmioBus`, `decode_gmc8_fault_status()`, `program_vmid_page_table_base()`, `trigger_vm_tlb_invalidate()`, `read_and_clear_gmc8_vm_fault()` | `UNIT_PASS` |
| **SDMA v3.0 Builder & Conformance Validator** | [`crates/amdrive-polaris/src/sdma.rs`](../crates/amdrive-polaris/src/sdma.rs) | Verified against `tonga_sdma_pkt_open.h` & `sdma_v3_0.c` (**empirical finding:** SDMA v3.0 encodes raw `byte_count`/`dw_count` up to `0x3fffe0`, unlike SDMA v4.0 `count - 1`; only burst `SDMA_OP_NOP` uses `count - 1`). Supports `NOP` (`0`), `COPY_LINEAR` (`1/0`), `WRITE_LINEAR` (`2/0`), `INDIRECT` (`4`), `FENCE` (`5`), `TRAP` (`6`), `CONST_FILL` (`11`), `validate_sdma_v3_ib()`, and `PolarisRing` (`PolarisRingKind::Sdma(0\|1)`) integration returning byte-addressed `DoorbellCommit` | `UNIT_PASS` |
| **GMC v8 2-Level 40-bit GPUVM Manager** | [`crates/amdrive-polaris/src/gpuvm.rs`](../crates/amdrive-polaris/src/gpuvm.rs) | Pure `#![no_std]` fixed-capacity `Gmc8GpuVm<MAX_PT_BLOCKS>`: `encode_pde`/`decode_pde` (with bits `5:1 == 0` invariant per `gmc_v8_0.c:664`), atomic `map_range`/`unmap_range` across 2 MiB PDE boundaries (`512` × 4 KiB PTEs), overlap & unaligned rejection with zero partial mutation, `translate()`, `check_access()`, dirty TLB window + epoch tracking, `flush_tlb(&mut impl MmioBus)`, and `clear_all_on_vram_lost()` | `UNIT_PASS` |
| **End-to-End Offline Driver Lifecycle Test** | [`crates/amdrive-polaris/tests/offline_driver_lifecycle.rs`](../crates/amdrive-polaris/tests/offline_driver_lifecycle.rs) | Simulates full driver lifecycle on `MockMmioBus`: PCI classify (`1002:6FDF` rev `0xE7`) → `PolarisHal` → firmware header + CRC-32 validation → `Gmc8GpuVm` map + TLB flush → `SDMA v3.0` copy IB emit/validate/ring push/doorbell/`SDMA_TRAP` (`224`) → PM4 compute IB emit/validate/ring push/doorbell/`CP_EOP` (`181`) → fault simulation `GFX_PAGE_INV_FAULT` (`146`) + `decode_gmc8_fault_status` → `RecoveryController` reset & `VRAM_LOST` → `QueueScheduler` guilty context ban & innocent survivor continuation | `UNIT_PASS` |
| **Linux 7.0 `amdrive.ko` Kbuild FFI Extensions** | [`crates/amdrive-kmod/src/lib.rs`](../crates/amdrive-kmod/src/lib.rs), [`kernel/linux/amdrive_shim.c`](../kernel/linux/amdrive_shim.c), [`kernel/linux/Makefile`](../kernel/linux/Makefile) | Added `#![no_std]` C-ABI entry points `amdrive_rust_validate_sdma_v3_ib` and `amdrive_rust_decode_gmc8_fault_status` (total **10** exported Rust symbols), wired `-u` flags in `Makefile`, and added `amdrive_init` self-checks in `amdrive_shim.c` | `BUILD_PASS` |

---

## 2. Offline Verification & Binary Audit Results

### 2.1 Rust Formatting, Clippy & Tests
- `cargo fmt --all --check`: **PASS**
- `cargo clippy -p amdrive-polaris -p amdrive-kmod --all-targets -- -D warnings`: **PASS** (0 warnings, `#![deny(clippy::unwrap_used)]` enforced in `amdrive-polaris`)
- `cargo test -p amdrive-polaris -p amdrive-kmod`:
  - `amdrive-polaris` unit tests: **38/38 PASS**
  - `host_firmware_header_validation` (read-only system `/lib/firmware/amdgpu/polaris10_*.bin.zst` parse + CRC-32): **1/1 PASS**
  - `offline_driver_lifecycle` end-to-end simulation: **1/1 PASS**
  - `amdrive-kmod` unit tests: **1/1 PASS**

### 2.2 Linux `7.0.0-44-generic` Kbuild & Static Binary Audit
Executed `make -C kernel/linux modules` without ever loading `amdrive.ko` (`insmod`/`modprobe` strictly forbidden), followed by `make -C kernel/linux clean`:
- **`modinfo kernel/linux/amdrive.ko`:**
  - `vermagic`: `7.0.0-44-generic SMP preempt mod_unload modversions`
  - `license`: `Dual MIT/GPL`
  - `retpoline`: `Y`
  - `parm`: `allow_unsafe_bind` (`bool`, defaults to `false`; no PCI `alias:` / `MODULE_DEVICE_TABLE` emitted)
- **`nm kernel/linux/amdrive.ko | grep amdrive_rust_`:** All **10** `amdrive_rust_*` symbols present as `T`:
  - `amdrive_rust_classify_polaris10`, `amdrive_rust_decode_gmc8_fault_status`, `amdrive_rust_decode_ih_iv`, `amdrive_rust_encode_gmc8_pte`, `amdrive_rust_recovery_self_test`, `amdrive_rust_validate_compute_ib`, `amdrive_rust_validate_polaris_va`, `amdrive_rust_validate_sdma_v3_ib`, `amdrive_rust_validate_ucode_common_hdr`, `amdrive_rust_wavefronts_per_block`.
- **`objdump -d` SIMD & FPU Audit:**
  - `kernel/linux/amdrive_kmod_rust.o_shipped`: **0** `xmm`/`ymm`/`zmm` instructions.
  - `kernel/linux/amdrive.ko`: **0** `xmm`/`ymm`/`zmm` instructions.
- **Stack Frame & GOT Audit (`objdump -d` / `readelf -S` / `size`):**
  - `amdrive_kmod_rust.o_shipped` section sizes: `text = 7284`, `data = 0`, `bss = 0`; `amdrive.ko`: `text = 10701`, `data = 1712`, `bss = 1`.
  - **0** GOT sections in `amdrive_kmod_rust.o_shipped`.
  - Largest single-function stack allocations in `amdrive_kmod_rust.o_shipped`: `validate_polaris_compute_ib` (`0x98` = 152 B), `amdrive_rust_validate_compute_ib` (`0x78` = 120 B), `amdrive_rust_validate_sdma_v3_ib` (`0x68` = 104 B), `validate_sdma_v3_ib` (`0x58` = 88 B), `amdrive_rust_recovery_self_test` (`0x40` = 64 B) — well below Linux kernel's 1024 B stack-frame warning threshold.
  - Undefined symbols in `amdrive_kmod_rust.o_shipped`: strictly `bcmp`, `memcmp`, `memcpy`, `memset` (all four confirmed `EXPORT_SYMBOL` in `/usr/src/linux-headers-7.0.0-44-generic/Module.symvers`).
- **Safety Cleanup:** `make -C kernel/linux clean` completed cleanly (`amdrive.ko` and `.o_shipped` removed).

---

## 3. Known Limitations & Remaining Blockers for Milestone B

1. **Hardware Safety Block (`BLOCKED`):** Only one GPU (`0000:03:00.0`, Radeon RX 590 GME) is present on the host and actively drives the desktop via `amdgpu`. Native `amdrive.ko` PCI bind remains strictly **`BLOCKED`** pending an isolated secondary GPU or VFIO QEMU testbed.
2. **Kernel Bring-Up Remaining Items:** Real PCI BAR0/BAR2/BAR5 `pci_iomap` adapter implementing `MmioBus`, `request_firmware()` DMA ring/ucode loading, `dma_alloc_coherent` VRAM/GTT page-table backing for `Gmc8GpuVm`, MSI IRQ registration + `IhRingCursor` bottom-half wiring, and matching the kernel build's `CONFIG_RUSTC_VERSION` / `MITIGATION_RETHUNK` objtool plugin to silence out-of-tree `objtool` retpoline/rethunk warnings.
