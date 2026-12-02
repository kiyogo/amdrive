# Changelog

All notable verifiable milestones in `amdrive` are documented here.

## Unreleased (2026-12-02)

### Environment & Research (Phase 0)
- Completed read-only host and live GPU survey (`reports/environment.json`, `reports/hardware.md`, `reports/dependency-status.md`), verifying live `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, 36 active CUs / 2304 SPs, `gfx803`, 8 GiB VRAM).
- Pinned 15 upstream OSS reference repositories and license compatibility matrix in `reference/manifest.toml`.
- Authored evidence-backed Polaris10 (`gfx803`) hardware specification (`reverse-engineering/hardware-specifications/polaris10-gfx803.md`) and OSS architecture comparison (`reverse-engineering/reports/oss-architecture-comparison.md`).

### Validation & Reference Capture (Phases 1–2)
- Implemented `amdrive-validation` (pure-Rust FIPS 180-4 SHA-256, STRICT byte-exact comparator, NUMERICAL f32 ULP/NaN/Inf/signed-zero comparator, immutable `GoldenStore`).
- Implemented `amdrive-cli` (`doctor`, `info`, `compare --strict/--numerical`, `test --offline/--hardware`, `status`, `report`).
- Captured 6 immutable real-hardware golden reference artifacts (`vector_add_i32`, `vector_sub_i32`, `vector_mul_i32`, `vector_add_f32`, `memcpy_d2d`, `memset_d32`, 256 KiB each, 0-byte diff vs CPU oracle) directly on RX 590 GME via Mesa RADV Vulkan over Linux `amdgpu 3.64.0`.

### Core Driver, PTX Compiler & CUDA Driver API (Phases 3, 6, 7 Foundations)
- Implemented `#![no_std]` `#![forbid(unsafe_code)]` crates `amdrive-core`, `amdrive-polaris`, and `amdrive-memory`.
- Implemented `amdrive-ptx` (PTX lexer, parser, AST, semantic validator, LLVM 21 `amdgcn-amd-amdhsa` IR lowerer) and `amdrive-llvm` (in-process `libLLVM.so.21.1` AMDGPU codegen + zero-unsafe `EM_AMDGPU` / `gfx803` ELF64 verifier).
- Implemented `amdrive-cuda` Rust CUDA Driver API (`libamdrive_cuda.so`) with live RX 590 GME discovery, AMDGPU DRM development backend for real VRAM BOs, and real PTX -> `gfx803` module loading.
