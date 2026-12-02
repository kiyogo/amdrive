# amdrive Project Status

Last updated: `2026-12-02`
Target GPU on host: `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, `gfx803`, 36 CUs, 8 GiB VRAM, active `amdgpu 3.64.0` + KFD `1.22`).

Allowed states: `NOT_STARTED`, `RESEARCHING`, `SPECIFIED`, `IMPLEMENTED`, `BUILD_PASS`, `UNIT_PASS`, `ORACLE_PASS`, `DIFFERENTIAL_PASS`, `HARDWARE_PASS`, `BLOCKED`, `FAILED`.

## Subsystem Status Matrix

| Subsystem | Implementation | Build | Unit Tests | Differential Tests | Hardware Validation | Overall Status | Notes |
|---|---|---|---|---|---|---|---|
| Environment & Hardware Survey | SPECIFIED | N/A | N/A | N/A | READ-ONLY VERIFIED | **SPECIFIED** | `reports/environment.json`, `reports/hardware.md`, `reports/dependency-status.md` |
| Reference Manifest & License Audit | SPECIFIED | N/A | N/A | N/A | N/A | **SPECIFIED** | 15 OSS repos pinned in `reference/manifest.toml` |
| `amdrive-core` (`no_std` types, errors, ABI) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | **NOT_STARTED** | Next milestone |
| `amdrive-polaris` (Polaris10 / `gfx803` HAL) | SPECIFIED | NOT_RUN | NOT_RUN | NOT_RUN | BLOCKED (kernel swap) | **SPECIFIED** | Spec in `reverse-engineering/hardware-specifications/polaris10-gfx803.md` |
| `amdrive-memory` (typed VA & BO allocator) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | **NOT_STARTED** | Next milestone |
| `amdrive-validation` (golden & strict/numerical diff) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | **NOT_STARTED** | Phase 1 target |
| `amdrive-cli` (`doctor`, `info`, `compare`, `status`) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | **NOT_STARTED** | Phase 1 target |
| Reference GPU Compute Runner (RADV Vulkan / OpenCL) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | **NOT_STARTED** | RADV Vulkan ready; OpenCL ICD missing |
| `amdrive-ptx` (PTX Lexer/Parser/IR/LLVM IR) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | **NOT_STARTED** | Phase 7 target |
| `amdrive-llvm` (`libLLVM.so.21.1` `gfx803` codegen) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | **NOT_STARTED** | `libLLVM.so.21.1` AMDGPU symbols verified |
| `amdrive-cuda` (CUDA Driver API) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | **NOT_STARTED** | Phase 6 target |
| Linux Kernel Module (`amdrive.ko`) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | BLOCKED (single display GPU) | **BLOCKED** | Host has `CONFIG_RUST=y`; live bind requires isolated GPU/VM |

## Active Blockers

1. **OpenCL ICD not installed**: `libOpenCL.so.1` returns `-1001` (`CL_PLATFORM_NOT_FOUND_KHR`). Mesa RADV Vulkan Compute on the same real RX 590 GME (`amdgpu` DRM) is available immediately as an AMD reference backend while OpenCL remains ready to plug in once `mesa-opencl-icd` is installed.
2. **Ghidra not configured**: `GHIDRA_INSTALL_DIR` is unset and JDK is not installed, so REA Ghidra decompilation is `BLOCKED`. Upstream Linux `amdgpu`, LLVM, Mesa, and ZLUDA open-source repositories + binutils + `rea` CLI cover current research needs.
3. **Host GPU drives primary display**: `0000:03:00.0` is actively used by `amdgpu` (refcount 145). Unloading/replacing `amdgpu` on this machine is `BLOCKED` by hardware safety rules.
