# amdrive Roadmap

Target Hardware: **AMD Radeon RX 590 / Polaris (`gfx803`, GCN 4.0)** — observed host device: `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, 36 CUs, 8 GiB VRAM).

| Phase | Milestone | Dependencies | Exit Criteria | Current State |
|---|---|---|---|---|
| Phase 0 | Research & Environment | None | `reports/environment.json`, `reports/hardware.md`, `reports/dependency-status.md`, `reference/manifest.toml`, Polaris10 spec, `AGENTS.md`, `ROADMAP.md`, `STATUS.md`, `HANDOFF.md` | **IN_PROGRESS** |
| Phase 1 | Test Infrastructure & CLI | Phase 0 | `amdrive-validation` (strict byte-exact + SHA-256 + numerical ULP/NaN comparator, immutable golden format) & `amdrive-cli` (`doctor`, `info`, `compare`, `test`, `status`, `report`) passing `cargo test` | **PENDING** |
| Phase 2 | AMD Reference Backend & Golden Capture | Phase 1 | Deterministic workload runner executing on real RX 590 GME over native Linux `amdgpu` (Mesa RADV Vulkan Compute immediately; OpenCL once ICD is installed) producing immutable `artifacts/reference/*` | **PENDING** |
| Phase 3 | Rust Driver Core (`no_std`) | Phase 0 | `amdrive-core`, `amdrive-polaris` (PCI IDs, gfx803 topology, GMC v8 PTEs, PM4 packets), `amdrive-memory` (typed addresses, GPU VA allocator, bounds/OOM/double-free safety) passing unit & ABI tests | **PENDING** |
| Phase 4 | Linux Kernel Integration | Phase 3 | `no_std` kernel crate + Linux 7.0 Kbuild/Rust integration, device lifecycle, offline QEMU guest validation (no host display disruption) | **NOT_STARTED** |
| Phase 5 | Native Polaris Compute Path | Phase 3, 4 | Userspace DRM/KFD compute submission path + native Polaris compute queue/ring/sync HAL validated in isolated test environment | **NOT_STARTED** |
| Phase 6 | CUDA Driver API (`libcuda.so.1`) | Phase 3, 5 | Core CUDA Driver API (`cuInit`, device, context, memory, module, launch, stream, event, error) with ABI version suffixes and honest CUDA API support matrix | **NOT_STARTED** |
| Phase 7 | PTX Compiler -> LLVM AMDGPU `gfx803` | Phase 0 | `amdrive-ptx` (lexer, parser, AST, semantic validator, IR, LLVM IR emission) + `amdrive-llvm` (`libLLVM.so.21.1` FFI targeting `amdgcn-amd-amdhsa` `-mcpu=gfx803`) emitting verified `EM_AMDGPU` (`0x2a`) ELF code objects | **NOT_STARTED** |
| Phase 8 | First Native CUDA Kernel on RX 590 | Phase 2, 5, 6, 7 | Real CUDA vector-add PTX compiled to `gfx803` and executed natively on RX 590 GME with **STRICT PASS (0 differing bytes)** vs real AMD driver golden reference | **NOT_STARTED** |
| Phase 9 | CUDA Runtime API (`libcudart.so`) | Phase 8 | `cudaMalloc`, `cudaMemcpy`, `cudaLaunchKernel`, fatbinary/module registration, streams, events | **NOT_STARTED** |
| Phase 10 | CUDA Libraries | Phase 9 | cuBLAS, cuFFT, cuRAND, cuDNN, cuSPARSE compatibility layers with numerical & differential test suites | **NOT_STARTED** |
| Phase 11 | Real Applications | Phase 10 | Level 2 CUDA samples -> Level 3 `llama.cpp` -> Level 4 PyTorch -> Level 5 ComfyUI executing on RX 590 | **NOT_STARTED** |
| Phase 12 | Performance Optimization | Phase 11 | Measured benchmarks (never fabricated) vs native AMD OpenCL/Vulkan | **NOT_STARTED** |
| Phase 13 | Linux Packaging & Distribution | Phase 12 | `amdrive.ko`, `libamdrive.so`, `libcuda.so.1`, `libcudart.so`, `amdrive-cli`, installer/uninstaller, recovery docs | **NOT_STARTED** |
| Phase 14 | Windows Port | Phase 13 | Native Windows driver architecture (never reusing Linux `.ko` or disabling signing) | **NOT_STARTED** |
