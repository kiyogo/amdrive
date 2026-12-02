# `amdrive.ko` — Linux 7.0 Rust Kernel Driver (Phase 4 Offline Build)

> **HARDWARE SAFETY WARNING (Rules #6 & #24):**
> **NEVER** run `insmod`, `modprobe`, or unbind `amdgpu` on a desktop host where `amdgpu` drives the primary display GPU (`0000:03:00.0`).
> `amdrive.ko` intentionally omits `MODULE_DEVICE_TABLE(pci, ...)` and defaults `allow_unsafe_bind=0` so it cannot auto-load or claim a host GPU by accident.

## Architecture

- **Rust `#![no_std]` Driver Core (`crates/amdrive-kmod` -> `amdrive-polaris` + `amdrive-core`)**:
  All Polaris 10 (`gfx803`) PCI classification (including the `0x67FF` revision gate), 40-bit GMC v8 PTE encoding, GPU VA validation, GCN wavefront64 sizing, and PM4 Type-3 compute IB conformance validation live in Rust (`#![no_std]`).
- **Minimal C Kbuild Shim (`amdrive_shim.c`)**:
  Bridges Linux 7.0 `pci_driver` lifecycle hooks (`module_init`, `module_exit`, `pci_probe`, `pci_remove`) into the Rust staticlib compiled with `-C code-model=kernel -C relocation-model=static -C no-redzone=y -C panic=abort -C target-feature=-mmx,-sse,-sse2,-avx,-avx2`.

## Offline Build Verification (Safe — Does NOT Load Into Host Kernel)

```sh
make -C kernel/linux modules
modinfo kernel/linux/amdrive.ko
nm kernel/linux/amdrive.ko | grep amdrive_rust_
make -C kernel/linux clean
```

## Current Status & Known Limitations

- **Status:** `BUILD_PASS` against Linux `7.0.0-44-generic` kernel headers (`vermagic: 7.0.0-44-generic SMP preempt mod_unload modversions`).
- **Live Hardware Bind (`Milestone B`):** `BLOCKED` on single-GPU desktop host; requires an isolated secondary Polaris GPU or VFIO passthrough QEMU VM.
- **Known Build Notes:** Because host `rustc 1.100.0` builds out-of-tree without Linux's `MITIGATION_RETHUNK` rustc plugin, `objtool` emits non-fatal rethunk/retpoline warnings on the Rust object; resolving these requires matching the kernel's `CONFIG_RUSTC_VERSION` (`1.93.1`) + kernel `rust/` crate build in an isolated VM bring-up environment.
