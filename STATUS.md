# amdrive Project Status

Last updated: `2026-12-03`
Target GPU on host: `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, `gfx803`, 36 active CUs / 2304 SPs, 8 GiB VRAM, active Linux `amdgpu 3.64.0` + KFD `1.22`).

Allowed states: `NOT_STARTED`, `RESEARCHING`, `SPECIFIED`, `IMPLEMENTED`, `BUILD_PASS`, `UNIT_PASS`, `ORACLE_PASS`, `DIFFERENTIAL_PASS`, `HARDWARE_PASS`, `BLOCKED`, `FAILED`.

## Subsystem Status Matrix

| Subsystem | Implementation | Build | Unit Tests | Differential Tests | Hardware Validation | Overall Status | Notes |
|---|---|---|---|---|---|---|---|
| Environment & Hardware Survey | SPECIFIED | N/A | N/A | N/A | READ-ONLY VERIFIED | **HARDWARE_PASS** | `reports/environment.json`, `reports/hardware.md`, `reports/dependency-status.md` |
| Reference Manifest & License Audit | SPECIFIED | N/A | N/A | N/A | N/A | **SPECIFIED** | 15 OSS repos pinned with SHAs & licenses in `reference/manifest.toml` |
| `amdrive-core` (`no_std`, `forbid(unsafe)`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (4/4) | N/A | N/A | **UNIT_PASS** | Strongly typed address domains (`HostAddr`, `GpuVa`, `PhysAddr`, `CuDevicePtr`, `BufferHandle`) & `GpuHal` |
| `amdrive-polaris` (`no_std`, `forbid(unsafe)`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (10/10) | N/A | BLOCKED (kernel swap) | **UNIT_PASS** | Upstream-verified Polaris10 PCI table (`0x67DF`/`0x6FDF`/`0x67FF` rev gate), 40-bit GMC v8 PTEs, PM4 Type-3 builder |
| `amdrive-memory` (`no_std+alloc`, `forbid(unsafe)`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (4/4) | N/A | N/A | **UNIT_PASS** | Context-isolated VA/BO allocator with bounds, OOM, double-free, and coalescing verification |
| `amdrive-validation` (Golden & Diff Engine) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (6/6) | STRICT + NUMERICAL READY | N/A | **UNIT_PASS** | Pure-Rust FIPS 180-4 SHA-256, STRICT byte-exact diff, NUMERICAL f32 ULP/NaN/Inf/signed-zero, immutable `GoldenStore` |
| `amdrive-cli` (`amdrive`) | IMPLEMENTED | BUILD_PASS | BUILD_PASS | VERIFIED | READ-ONLY VERIFIED | **BUILD_PASS** | `doctor`, `info`, `compare --strict/--numerical`, `test --offline/--hardware` (safe refusal guard), `status`, `report` |
| AMD Reference Capture (`tools/capture/`) | IMPLEMENTED | N/A | N/A | DIFFERENTIAL_PASS (6/6 vs CPU oracle) | HARDWARE_PASS (RADV/amdgpu) | **HARDWARE_PASS** | 6 golden 256 KiB artifacts captured on live RX 590 GME (0/1,572,864 differing bytes); OpenCL ICD pending |
| `amdrive-ptx` (PTX -> LLVM 21 AMDGPU IR) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (2/2) | N/A | N/A | **UNIT_PASS** | Lexer, parser, typed AST, semantic checks, `amdgpu_kernel` IR; rejects CUBIN & unlowered warp-32 ops |
| `amdrive-llvm` (`libLLVM.so.21.1` `gfx803` codegen) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (2/2) | N/A | N/A | **UNIT_PASS** | Compiles PTX -> real `gfx803` GCN ISA (`v_add_u32`, `v_add_f32`, `flat_load/store`, `s_endpgm`) + verified `EM_AMDGPU` (`0x2a`) ELF64 |
| `amdrive-cuda` (CUDA Driver API `libamdrive_cuda.so`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (2/2) | DIFFERENTIAL_PASS (`memset_d32`, `memcpy_d2d`) | PARTIAL (DRM dev backend VRAM; `cuLaunchKernel` returns `NOT_SUPPORTED`) | **DIFFERENTIAL_PASS** | 39 C-ABI symbols verified via `nm -D`; see `reports/cuda-api-matrix.md` |
| Native Polaris Compute Dispatch (Phase 5 / 8) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | **NOT_STARTED** | Required before `cuLaunchKernel` can execute `gfx803` ELF kernels on RX 590 |
| Linux Kernel Module (`amdrive.ko`, Phase 4) | NOT_STARTED | NOT_RUN | NOT_RUN | NOT_RUN | BLOCKED (host display GPU) | **BLOCKED** | Host Linux 7.0 has `CONFIG_RUST=y`; live bind requires isolated secondary GPU or VFIO VM |

## Active Blockers

1. **OpenCL ICD not installed**: `libOpenCL.so.1` returns `-1001` (`CL_PLATFORM_NOT_FOUND_KHR`). Mesa RADV Vulkan Compute over official `amdgpu 3.64.0` was used to capture real RX 590 GME golden references; `tools/capture/kernels.cl` is ready as soon as `mesa-opencl-icd` (RustiCL) is installed.
2. **Ghidra not configured**: `GHIDRA_INSTALL_DIR` is unset and JDK is not installed, so REA Ghidra decompilation is `BLOCKED`.
3. **Host GPU drives primary display**: `0000:03:00.0` is actively used by `amdgpu` (refcount 145). Native kernel driver hardware bind (`amdrive.ko`) is `BLOCKED` on this desktop host for safety.
