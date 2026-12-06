# Track B Report — Phase V §20 Native Rust AMD Polaris 10 Queue Lifecycle, Doorbell Isolation & Linux 7.0 Rust Header Audit

- **Date:** 2026-12-06
- **Branch:** `phase5/native-driver-track-b` (base `472de95`)
- **Track:** Track B — Native Rust AMD Polaris 10 (`gfx803`) Kernel/HAL Driver (strictly separated from Track A Mesa RADV Vulkan backend)
- **Track B Offline Gate Status:** **`UNIT_PASS` / `BUILD_PASS`** (`OFFLINE_PASS`)
- **Milestone B (Live Native `amdrive.ko` Hardware Bind / Raw PM4 Execution):** **`BLOCKED`** (single display-driving host GPU `0000:03:00.0`; `MockMmioBus` and offline `amdrive.ko` builds are NEVER equated with `NATIVE_HARDWARE_PASS` per `AGENTS.md` §§5–6 & Rule #24)

---

## 1. Implemented Subsystems & Upstream Evidence

All Track B HAL code in `crates/amdrive-polaris` and `crates/amdrive-core` remains strictly `#![no_std]`, `#![forbid(unsafe_code)]`, `#![deny(clippy::unwrap_used)]` (in `amdrive-polaris`), and zero-heap. Upstream hardware facts were verified verbatim against `torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790` (`gfx_8_0_d.h`, `gfx_8_0_sh_mask.h`, `oss_3_0_d.h`, `oss_3_0_sh_mask.h`, `amdgpu_amdkfd_gfx_v8.c`, `amdgpu_doorbell.h`).

| Deliverable | Files | Verified Capabilities | Status |
|---|---|---|---|
| **GFX8 HQD & SRBM Register Specs** | [`crates/amdrive-polaris/src/mmio.rs`](../crates/amdrive-polaris/src/mmio.rs) | Verified `MM_SRBM_GFX_CNTL` (`0x0391`), `MM_CP_HQD_VMID` (`0x3248`), `MM_CP_HQD_PIPE_PRIORITY` (`0x324A`), `MM_CP_HQD_QUEUE_PRIORITY` (`0x324B`), `MM_CP_HQD_PQ_BASE` (`0x324D`), `MM_CP_HQD_PQ_BASE_HI` (`0x324E`), `MM_CP_HQD_PQ_RPTR` (`0x324F`), `MM_CP_HQD_PQ_DOORBELL_CONTROL` (`0x3254`), `MM_CP_HQD_PQ_WPTR` (`0x3255`), `MM_CP_HQD_PQ_CONTROL` (`0x3256`), `MM_CP_HQD_DEQUEUE_REQUEST` (`0x325D`), plus bitfield masks/shifts and `encode_srbm_gfx_cntl()` | `UNIT_PASS` |
| **Compute / SDMA Queue Lifecycle FSM & Isolation** | [`crates/amdrive-polaris/src/queue.rs`](../crates/amdrive-polaris/src/queue.rs), [`crates/amdrive-polaris/src/lib.rs`](../crates/amdrive-polaris/src/lib.rs) | `PolarisQueueManager`: strict FSM (`Created -> Mapped -> Active -> Draining -> Preempted / Faulted -> Destroyed` + `Preempted -> Mapped` re-map), exclusive HQD & doorbell slot allocator (8 Compute MEC slots `0x010..0x017` + 2 SDMA slots `0x1E0..0x1E1`), cross-context doorbell ownership enforcement (`PermissionDenied` + violation counter), fair multi-queue priority scheduling (`High > Normal > Low` + round-robin + anti-starvation burst cap), IH v3.0 interrupt routing (`CP_EOP=181`, `SDMA_TRAP=224`, VM faults `141`/`146`/`147`), and queue-level error propagation + fault isolation without poisoning unrelated contexts | `UNIT_PASS` |
| **Offline Queue Isolation & Recovery Integration Test** | [`crates/amdrive-polaris/tests/offline_queue_isolation_and_recovery.rs`](../crates/amdrive-polaris/tests/offline_queue_isolation_and_recovery.rs) | Exhausts all 8 MEC + 2 SDMA doorbell slots, verifies cross-context & mismatched doorbell rejection, tests `Active -> Preempted -> Mapped -> Active -> Destroyed` + slot reuse, tests anti-starvation priority fairness, routes IH ring `GFX_MEM_PROT_FAULT` (`147`) to isolate ONLY guilty Context A while innocent Contexts B & C keep dispatching and completing via `CP_EOP` (`181`) and `SDMA_TRAP` (`224`), and verifies Context A queue recreation on `MockMmioBus` | `UNIT_PASS` |
| **Linux 7.0 `amdrive.ko` Kbuild Extension (13 Rust Symbols)** | [`crates/amdrive-kmod/src/lib.rs`](../crates/amdrive-kmod/src/lib.rs), [`kernel/linux/amdrive_shim.c`](../kernel/linux/amdrive_shim.c), [`kernel/linux/Makefile`](../kernel/linux/Makefile) | Added `.bss`-backed `amdrive_rust_queue_lifecycle_self_test` (`128 B` stack frame), bringing exported Rust C-ABI symbols to **13**; wired `-u amdrive_rust_queue_lifecycle_self_test` and `amdrive_init` self-check; never loaded on host | `BUILD_PASS` |
| **GPU Architecture Capability Registry (§21)** | [`crates/amdrive-core/src/arch.rs`](../crates/amdrive-core/src/arch.rs), [`crates/amdrive-core/src/device.rs`](../crates/amdrive-core/src/device.rs), [`reports/gpu-architecture-matrix.md`](gpu-architecture-matrix.md) | `#![no_std]` `#![forbid(unsafe_code)]` `GpuArchProfile` + `GpuArchRegistry` covering `gfx803`, `gfx900`, `gfx906`, `gfx1030`, `gfx1100` with explicit Wave64/Wave32 vs. CUDA Warp32 separation and honest verification states | `UNIT_PASS` |

---

## 2. Linux `7.0.0-44-generic` Rust-for-Linux Kernel Header Audit

Audited `/usr/src/linux-headers-7.0.0-44-generic` directly on the host (`uname -r = 7.0.0-44-generic`):

### 2.1 Present in Kernel Build & `Module.symvers`
- **Kernel Kconfig (`.config`):**
  - `CONFIG_RUST=y`, `CONFIG_RUST_IS_AVAILABLE=y`
  - `CONFIG_RUSTC_VERSION=109301` (`CONFIG_RUSTC_VERSION_TEXT="rustc 1.93.1 (01f6ddf75 2026-02-11) (built from a source tarball)"`)
  - `CONFIG_RUSTC_LLVM_VERSION=210108`
  - `CONFIG_RUST_FW_LOADER_ABSTRACTIONS=y`, `CONFIG_RUST_PHYLIB_ABSTRACTIONS=y`
  - `CONFIG_DRM=y`, `CONFIG_MITIGATION_RETHUNK=y`
- **Exported Rust ABI symbols in `Module.symvers`:**
  - **770** Rust-mangled `_RNv*` symbols and **364** `rust_helper_*` C-inline wrappers exported by `vmlinux`.
  - Present kernel Rust subsystems in `vmlinux`: `kernel::pci` (`Device`, `io::iomap_region`, `irq::alloc_irq_vectors`), `kernel::io::mem::IoRequest::{iomap, iomap_exclusive}`, `kernel::irq::request`, `kernel::firmware::Firmware::{request, request_nowarn}`, `kernel::sync`, and C-inline helpers `rust_helper_dma_alloc_attrs`, `rust_helper_dma_free_attrs`, `rust_helper_readl`, `rust_helper_writel`, `rust_helper_request_irq`, `rust_helper_drm_gem_object_{get,put}`.

### 2.2 Absent on Host & Why Minimal `kernel/linux/amdrive_shim.c` Remains Necessary
1. **Missing `linux-lib-rust-7.0.0-44-generic` package (dangling symlink):**
   - `/usr/src/linux-headers-7.0.0-44-generic/rust` is a **broken symlink** targeting `../linux-lib-rust-7.0.0-44-generic/rust` (`dpkg-query` confirms `linux-lib-rust*` is not installed).
   - Consequently, the kernel's precompiled `libcore.rlib`, `libkernel.rlib`, `libbindings.rlib`, `libmacros.so`, and generated `bindings_generated.rs` required by native Kbuild Rust modules (`obj-m += *.o` from `.rs`) are absent on this host.
2. **Strict `rustc` ABI mismatch:**
   - The host `vmlinux` was built with **`rustc 1.93.1` (`2026-02-11`)**, whereas the active developer toolchain on this host is **`rustc 1.100.0` (`2026-11-09`)**. Because Rust `.rlib`/`.rmeta` crate metadata has no cross-version ABI stability, out-of-tree Kbuild Rust modules cannot link against `vmlinux`'s `kernel` crate without an exact `rustc 1.93.1` + `linux-lib-rust-7.0.0-44-generic` match.
3. **Zero exported `kernel::drm` GPU-driver Rust abstractions in `vmlinux`:**
   - `grep '_RNv.*6kernel.*drm' Module.symvers` returns **0** symbols. High-level GPU driver abstractions (`drm::device`, `drm_sched`, `drm_gpuvm`, `drm_syncobj`, `ttm`) are not exported as Rust `kernel` crate APIs in this stock Ubuntu 7.0 kernel image (only low-level `rust_helper_drm_gem_object_{get,put}` and `rust_helper_drm_vma_node_offset_addr` C wrappers exist).
4. **Conclusion:** Keeping all Polaris 10 driver logic inside `#![no_std]` Rust (`amdrive-core` + `amdrive-polaris` + `amdrive-kmod` staticlib) linked behind the minimal 130-line `kernel/linux/amdrive_shim.c` Kbuild adapter remains the only portable, zero-external-package way to build and statically audit `amdrive.ko` against `7.0.0-44-generic` on this host.

---

## 3. Offline Verification & `amdrive.ko` Static Binary Audit Results

### 3.1 Rust Formatting, Clippy & Test Gate
- `cargo fmt --all --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS** (0 warnings; `#![forbid(unsafe_code)]` enforced in `amdrive-core` and `amdrive-polaris`, `#![deny(clippy::unwrap_used)]` enforced in `amdrive-polaris`)
- `cargo test -p amdrive-core -p amdrive-polaris -p amdrive-kmod`:
  - `amdrive-core` unit tests: **8/8 PASS**
  - `amdrive-polaris` unit tests: **47/47 PASS**
  - `host_firmware_header_validation`: **1/1 PASS**
  - `offline_driver_lifecycle`: **1/1 PASS**
  - `offline_device_bringup_and_sync`: **1/1 PASS**
  - `offline_queue_isolation_and_recovery`: **2/2 PASS**
  - `amdrive-kmod` unit tests: **1/1 PASS**

### 3.2 Linux `7.0.0-44-generic` Kbuild & Static Binary Audit
Executed `make -C kernel/linux modules` strictly offline (**NEVER** loaded via `insmod`/`modprobe`), followed by `make -C kernel/linux clean`:
- **`modinfo kernel/linux/amdrive.ko`:**
  - `name`: `amdrive`
  - `vermagic`: `7.0.0-44-generic SMP preempt mod_unload modversions`
  - `license`: `Dual MIT/GPL`
  - `retpoline`: `Y`
  - `parm`: `allow_unsafe_bind` (`bool`, defaults to `false`; no PCI `alias:` / `MODULE_DEVICE_TABLE`)
- **`nm kernel/linux/amdrive.ko | grep amdrive_rust_`:** All **13** `amdrive_rust_*` symbols present as `T`:
  - `amdrive_rust_bo_sync_self_test`
  - `amdrive_rust_classify_polaris10`
  - `amdrive_rust_decode_gmc8_fault_status`
  - `amdrive_rust_decode_ih_iv`
  - `amdrive_rust_device_lifecycle_self_test`
  - `amdrive_rust_encode_gmc8_pte`
  - `amdrive_rust_queue_lifecycle_self_test` *(new in Phase V)*
  - `amdrive_rust_recovery_self_test`
  - `amdrive_rust_validate_compute_ib`
  - `amdrive_rust_validate_polaris_va`
  - `amdrive_rust_validate_sdma_v3_ib`
  - `amdrive_rust_validate_ucode_common_hdr`
  - `amdrive_rust_wavefronts_per_block`
- **Zero-SIMD Audit (`objdump -d`):**
  - `kernel/linux/amdrive_kmod_rust.o_shipped`: **0** `xmm`/`ymm`/`zmm` instructions.
  - `kernel/linux/amdrive.ko`: **0** `xmm`/`ymm`/`zmm` instructions.
- **Zero-GOT & Undefined Symbol Audit:**
  - `readelf -S kernel/linux/amdrive_kmod_rust.o_shipped | grep -ic got`: **0** GOT sections.
  - `nm -u kernel/linux/amdrive_kmod_rust.o_shipped`: strictly `bcmp`, `memcmp`, `memcpy`, `memset`.
  - `size`: `amdrive_kmod_rust.o_shipped` (`text = 37365`, `data = 25776`, `bss = 1`, `dec = 63142`); `amdrive.ko` (`text = 41910`, `data = 27488`, `bss = 2`, `dec = 69400`).
- **Stack Frame Audit (`objdump -d`):**
  - Maximum single-function stack frame across all functions in `amdrive_kmod_rust.o_shipped`: **232 B (`0xe8`)** (`PolarisDeviceController::bring_up`), strictly **`<= 256 B`**!
  - Top frames: `bring_up` (`232 B`), `amdrive_rust_device_lifecycle_self_test` (`216 B`), `validate_polaris_compute_ib` (`152 B`), `amdrive_rust_queue_lifecycle_self_test` (`128 B`), `amdrive_rust_bo_sync_self_test` (`120 B`), `amdrive_rust_validate_compute_ib` (`120 B`).
- **Safety Cleanup:** `make -C kernel/linux clean` removed `amdrive.ko`, `.o_shipped`, and `Module.symvers`.

---

## 4. Remaining Milestone B Blockers (`BLOCKED`)

1. **Host Display GPU Safety Gate (Rule #24 / `AGENTS.md` §6):** Host GPU `0000:03:00.0` (RX 590 GME) drives the active desktop via stock `amdgpu`. Live `amdrive.ko` load/bind and raw PM4/SDMA hardware execution remain **`BLOCKED`** until an isolated secondary GPU or VFIO QEMU pass-through VM is provided.
2. **Kernel Hardware Adapter & Toolchain Gaps:** Real BAR5 `pci_iomap` `MmioBus` adapter, `dma_alloc_coherent` ring/PT allocator, `request_firmware` loader, MSI IRQ handler, `MITIGATION_RETHUNK` rustc objtool alignment, and (for pure Rust-for-Linux Kbuild without `amdrive_shim.c`) installing `linux-lib-rust-7.0.0-44-generic` with matching `rustc 1.93.1`.
