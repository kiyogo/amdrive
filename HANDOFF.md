# HANDOFF.md — Engineering Checkpoint

Last updated: `2026-12-02`

## 1. Completed Work

- Cloned repository `https://github.com/kiyogo/amdrive` and configured incremental commit-and-push workflow.
- Completed read-only host & GPU hardware survey:
  - `reports/environment.json`
  - `reports/hardware.md`
  - `reports/dependency-status.md`
  - Critical finding: physical card `0000:03:00.0` (`1002:6fdf` rev `0xe7`, Sapphire `1da2:e353`, VBIOS `113-4E353GU-S80`) is labeled `RX 580 2048SP` by `lspci` pci.ids, **but** KFD + AMDGPU DRM `AMDGPU_INFO_DEV_INFO` + Mesa RADV prove it is an **AMD Radeon RX 590 GME** with **36 active CUs (144 SIMDs / 2304 SPs)**, `gfx803`, 8 GiB GDDR5, 1380 MHz max compute clock.
  - Verified `/dev/dri/renderD128` (`amdgpu 3.64.0`), `/dev/kfd` (`1.22`), Mesa RADV Vulkan `1.4.335`, `/usr/lib/x86_64-linux-gnu/libLLVM.so.21.1` (exports full `LLVMInitializeAMDGPU*` + `LLVMTargetMachineEmitToMemoryBuffer`), Linux `7.0.0-44-generic` with `CONFIG_RUST=y`, Rust `1.100.0`, QEMU `10.2.1`, and REA `6.9.0`.
- Completed initial OSS reference research and pinned 15 upstream repos with exact commit SHAs and licenses in `reference/manifest.toml`.
- Authored evidence-backed Polaris10 (`gfx803`) hardware spec (`reverse-engineering/hardware-specifications/polaris10-gfx803.md`) and OSS architecture comparison (`reverse-engineering/reports/oss-architecture-comparison.md`).
- Authored project governance documents: `AGENTS.md`, `ROADMAP.md`, `STATUS.md`, `SECURITY.md`, `README.md`.

## 2. In Progress

- Initializing the minimal, real Rust workspace (Phase 1 & Phase 3 core crates) with zero empty stubs.

## 3. Known Blockers

- **OpenCL ICD missing (`CL_PLATFORM_NOT_FOUND_KHR`)**: Mesa RADV Vulkan Compute is used immediately for real RX 590 GME golden reference execution on official `amdgpu`; OpenCL backend will be enabled as soon as an ICD (`mesa-opencl-icd` / RustiCL) is installed.
- **Ghidra unconfigured**: `GHIDRA_INSTALL_DIR` not set.
- **Single-GPU host safety boundary**: Native kernel driver bind on `0000:03:00.0` is `BLOCKED` on this desktop machine.

## 4. Next Immediate Steps

1. Create `Cargo.toml`, `rust-toolchain.toml`, `.gitignore`, and minimal real crates: `amdrive-core`, `amdrive-polaris`, `amdrive-memory`, `amdrive-validation`, `amdrive-cli`.
2. Build and run real RX 590 GME compute reference workload (`vector_add_i32`, `vector_mul_i32`, `vector_add_f32`) via Mesa RADV Vulkan Compute over native `amdgpu` and capture immutable golden artifacts under `artifacts/reference/`.
3. Implement `amdrive-ptx` + `amdrive-llvm` (`libLLVM.so.21.1` FFI) to compile real PTX kernels into verified `amdgcn-amd-amdhsa` (`gfx803`) ELF code objects (`EM_AMDGPU`, `EF_AMDGPU_MACH_AMDGCN_GFX803 = 0x2a`).
4. Implement `amdrive-cuda` core CUDA Driver API + ABI layout tests + CUDA API support matrix.

## 5. Files to Read First

- `AGENTS.md`
- `STATUS.md`
- `reports/hardware.md`
- `reports/dependency-status.md`
- `reference/manifest.toml`
- `reverse-engineering/hardware-specifications/polaris10-gfx803.md`
