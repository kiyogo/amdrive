# Milestone F — Track B Native Rust AMD Driver Offline Subsystems

- **Date:** 2026-12-03
- **Track:** Track B — Native Rust AMD Polaris 10 (`gfx803`) Driver (strictly separated from Track A Mesa RADV Vulkan backend)
- **Milestone F Status (Offline `#![no_std]` Driver Subsystems & `amdrive.ko` Kbuild):** `OFFLINE_PASS` / `IMPLEMENTED`
- **Milestone B Status (Live Native `amdrive.ko` Hardware Bind / Raw PM4 Execution):** **`BLOCKED`** (single display-driving host GPU `0000:03:00.0`; requires an isolated secondary Polaris GPU or VFIO VM per `AGENTS.md` §6)

---

## 1. Evidence-Backed `#![no_std]` `#![forbid(unsafe_code)]` Subsystems Implemented

All 6 new subsystems live in [`crates/amdrive-polaris/src/`](../crates/amdrive-polaris/src/) under `#![no_std]` + `#![forbid(unsafe_code)]` + zero heap allocation + `-D clippy::unwrap-used`:

| Module | Upstream Reference (`torvalds/linux@693c2e04`) | Implemented Capabilities | Status |
|---|---|---|---|
| [`ring.rs`](../crates/amdrive-polaris/src/ring.rs) | `amdgpu_doorbell.h`, `amdgpu_ring.h`, `vid.h` | Power-of-two circular GFX / MEC0..7 / SDMA0..1 rings, wrap-around `wptr`/`rptr` accounting, 8-DWORD PM4 (`0xFFFF_1000`) / SDMA (`0x0000_0000`) NOP padding, verified Polaris doorbell offsets (`0x010`, `0x020`, `0x1E0`, `0x1E1`), pure `DoorbellCommit` descriptors (no raw MMIO) | `OFFLINE_PASS` |
| [`fence.rs`](../crates/amdrive-polaris/src/fence.rs) | `amdgpu_fence.c` | Fixed-capacity monotonic 32-bit fence timeline, wrap-safe signed modular signaling (`(hw_seq.wrapping_sub(target) as i32) >= 0`), oldest-fence watchdog timeout detection, reset cancellation tagging `guilty` vs `innocent` contexts | `OFFLINE_PASS` |
| [`ih.rs`](../crates/amdrive-polaris/src/ih.rs) | `tonga_ih.c`, `ivsrcid_vislands30.h` | Bit-exact 16-byte (4-DWORD) Polaris 10 / VI IH v3.0 Interrupt Vector decoder (`src_id`, 28-bit `src_data`, `ring_id`, `vmid`, `pasid`), verified source classification (`CP_EOP=181`, `SDMA_TRAP=224`, `SYS_MEM_PROT_FAULT=141`, `GFX_PAGE_INV_FAULT=146`, `GFX_MEM_PROT_FAULT=147`), byte-addressed circular `IhRingCursor` | `OFFLINE_PASS` |
| [`ucode.rs`](../crates/amdrive-polaris/src/ucode.rs) | `amdgpu_ucode.h`, `amdgpu_ucode.c` | `CommonFirmwareHeader` (32B), `GfxFirmwareHeaderV1_0` (44B), `SdmaFirmwareHeader` v1.0/v1.1 (48B/52B), `RlcFirmwareHeaderV2_0` (104B) bounds + jump-table + register-list validation, plus pure-Rust `#![no_std]` IEEE 802.3 CRC-32 (`0xEDB88320`) over `image[32..size_bytes]` | `OFFLINE_PASS` |
| [`scheduler.rs`](../crates/amdrive-polaris/src/scheduler.rs) | `drm_sched` / `amdgpu_ctx` | Zero-heap fixed-capacity per-context priority scheduler (`High > Normal > Low`), round-robin fairness within equal priority tiers, FIFO within context, guilty-context ban & queued-job purge | `OFFLINE_PASS` |
| [`recovery.rs`](../crates/amdrive-polaris/src/recovery.rs) | `amdgpu_device_gpu_recover()`, `incident-pm4-001.md` | Deterministic GPU hang & VM-fault recovery FSM (`Idle -> Submitted -> Running -> TimedOut/VmFaulted -> Resetting -> VramLost -> Recovered -> Idle` or `UnrecoverableFatal`), strict submission gating while faulted/resetting/`VramLost`, `vram_lost_counter`, reset retry budget | `OFFLINE_PASS` |

---

## 2. Empirical Read-Only Validation of Official AMD Polaris 10 Firmware Headers

Without ever copying or redistributing any proprietary firmware binary into the repository, [`crates/amdrive-polaris/tests/host_firmware_header_validation.rs`](../crates/amdrive-polaris/tests/host_firmware_header_validation.rs) reads system `/lib/firmware/amdgpu/polaris10_*.bin.zst` read-only and validates all 6 Polaris 10 microcode images via our `#![no_std]` parser:

| System Firmware File | Total Bytes | Header Size & Ver | IP Ver | Ucode Size & Offset | IEEE CRC-32 (`[32..size_bytes]`) | Result |
|---|---:|---|---|---|---|---|
| `polaris10_pfp.bin` | 17,044 | 44 B (`v1.0`) | GFX 8.0 | 16,788 B @ 256 | `0x2f2973a1` (exact match) | `OFFLINE_PASS` |
| `polaris10_me.bin` | 17,044 | 44 B (`v1.0`) | GFX 8.0 | 16,788 B @ 256 | `0x7a6a4b41` (exact match) | `OFFLINE_PASS` |
| `polaris10_mec.bin` | 262,824 | 44 B (`v1.0`) | GFX 8.0 | 262,568 B @ 256 | `0x8b5643b0` (exact match) | `OFFLINE_PASS` |
| `polaris10_rlc.bin` | 23,488 | 104 B (`v2.0`) | GFX 8.0 | 16,404 B @ 256 | `0x5a59a0f9` (exact match) | `OFFLINE_PASS` |
| `polaris10_sdma.bin` | 12,692 | 52 B (`v1.1`) | SDMA 3.1 | 12,436 B @ 256 | `0x67458532` (exact match) | `OFFLINE_PASS` |
| `polaris10_sdma1.bin` | 12,692 | 52 B (`v1.1`) | SDMA 3.1 | 12,436 B @ 256 | `0xab8d7af7` (exact match) | `OFFLINE_PASS` |

---

## 3. Offline Linux `7.0.0-44-generic` Kernel Module (`amdrive.ko`) Build Audit

- Extended [`crates/amdrive-kmod/src/lib.rs`](../crates/amdrive-kmod/src/lib.rs), [`kernel/linux/amdrive_shim.c`](../kernel/linux/amdrive_shim.c), and [`kernel/linux/Makefile`](../kernel/linux/Makefile) to export and self-check **8** `#![no_std]` Rust C-ABI symbols inside `amdrive.ko`:
  `amdrive_rust_classify_polaris10`, `amdrive_rust_decode_ih_iv`, `amdrive_rust_encode_gmc8_pte`, `amdrive_rust_recovery_self_test`, `amdrive_rust_validate_compute_ib`, `amdrive_rust_validate_polaris_va`, `amdrive_rust_validate_ucode_common_hdr`, `amdrive_rust_wavefronts_per_block`.
- Verified `make -C kernel/linux modules` succeeds against `/lib/modules/7.0.0-44-generic/build`:
  - `vermagic`: `7.0.0-44-generic SMP preempt mod_unload modversions`
  - `objdump -d` SIMD audit on `amdrive_kmod_rust.o_shipped`: **0 XMM/YMM/ZMM instructions**
  - Safety guards preserved: `MODULE_DEVICE_TABLE(pci, ...)` omitted and `allow_unsafe_bind=false` by default
  - Module was **NEVER loaded (`insmod`/`modprobe`)** on the host and build artifacts were cleaned via `make -C kernel/linux clean`.

---

## 4. Honest Remaining Blockers for `NATIVE_HARDWARE_PASS` (Milestone B)

1. **Physical Isolation Requirement:** Host has only a single Polaris GPU (`0000:03:00.0`) driving the active desktop via `amdgpu`. Native `amdrive.ko` PCI bind remains **`BLOCKED`** until an isolated secondary GPU or VFIO pass-through VM with recovery console is available.
2. **Additional Kernel Subsystems Needed Before Live Native Compute:** PCI BAR0/BAR2/BAR5 MMIO & doorbell mapping, `request_firmware()` DMA upload to Polaris PFP/ME/MEC/RLC/SDMA microcontrollers, GMC v8 40-bit page-table allocation in real VRAM, IRQ registration + real IH ring DMA, and `objtool` retpoline/rethunk clean Rust target JSON (notice Linux 7.0 `objtool` flagged retpoline/rethunk warnings on generic `x86_64-unknown-linux-gnu` Rust codegen).
