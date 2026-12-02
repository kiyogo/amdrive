# amdrive Roadmap

Target Hardware: **AMD Radeon RX 590 / Polaris (`gfx803`, GCN 4.0)** — observed host device: `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, 36 CUs, 8 GiB VRAM).

| Phase | Milestone | Dependencies | Exit Criteria | Current State |
|---|---|---|---|---|
| Phase 0 | Research & Environment | None | Environment/hardware/dependency reports, 15-repo `reference/manifest.toml`, Polaris10 spec, governance docs | **HARDWARE_PASS (Read-Only) / SPECIFIED** |
| Phase 1 | Test Infrastructure & CLI | Phase 0 | `amdrive-validation` + `amdrive-cli` (`doctor`, `info`, `compare`, `test`, `status`, `report`) passing offline gate | **UNIT_PASS** |
| Phase 2 | AMD Reference Backend & Golden Capture | Phase 1 | Deterministic workloads run on real RX 590 GME over official Linux `amdgpu`, storing immutable `artifacts/reference/*` | **HARDWARE_PASS (RADV/amdgpu; OpenCL ICD pending)** |
| Phase 3 | Rust Driver Core (`no_std`) | Phase 0 | `amdrive-core`, `amdrive-polaris`, `amdrive-memory` passing `fmt`, `clippy -D warnings`, and unit tests | **UNIT_PASS** |
| Phase 4 | Linux Kernel Integration | Phase 3 | `no_std` kernel crate + Linux 7.0 Kbuild/Rust integration + QEMU guest validation | **NOT_STARTED (live host bind BLOCKED)** |
| Phase 5 | Native Polaris Compute Path | Phase 3, 4 | Userspace DRM/KFD AQL/PM4 compute queue submission + native Polaris HAL | **NOT_STARTED** |
| Phase 6 | CUDA Driver API (`libcuda.so.1`) | Phase 3, 5 | Core CUDA Driver API symbols, ABI layout tests, real VRAM memory parity (`memcpy_d2d`/`memset_d32`), honest matrix | **DIFFERENTIAL_PASS (Memory/Module/Device; `cuLaunchKernel` pending Phase 5/8)** |
| Phase 7 | PTX Compiler -> LLVM AMDGPU `gfx803` | Phase 0 | `amdrive-ptx` + `amdrive-llvm` emitting verified `EM_AMDGPU` (`0x2a`) ELF64 code objects & GCN ISA | **UNIT_PASS (Core arithmetic/load/store/branch; warp/shared/atomics next)** |
| Phase 8 | First Native CUDA Kernel on RX 590 | Phase 2, 5, 6, 7 | `vector_add_i32` PTX compiled to `gfx803` and executed natively on RX 590 GME achieving **STRICT PASS (0 differing bytes)** vs `artifacts/reference/vector_add_i32/output.bin` | **NOT_STARTED (Next Major Milestone)** |
| Phase 9 | CUDA Runtime API (`libcudart.so`) | Phase 8 | `cudaMalloc`, `cudaMemcpy`, `cudaLaunchKernel`, module/fatbinary registration | **NOT_STARTED** |
| Phase 10 | CUDA Libraries | Phase 9 | cuBLAS, cuFFT, cuRAND, cuDNN, cuSPARSE | **NOT_STARTED** |
| Phase 11 | Real Applications | Phase 10 | CUDA samples -> `llama.cpp` -> PyTorch -> ComfyUI on RX 590 | **NOT_STARTED** |
| Phase 12 | Performance Optimization | Phase 11 | Verified benchmarks vs native AMD OpenCL/Vulkan | **NOT_STARTED** |
| Phase 13 | Linux Packaging & Distribution | Phase 12 | `amdrive.ko`, `libamdrive.so`, `libcuda.so.1`, `libcudart.so`, CLI, installer/uninstaller, recovery docs | **NOT_STARTED** |
| Phase 14 | Windows Port | Phase 13 | Native Windows driver architecture (signed properly) | **NOT_STARTED** |
