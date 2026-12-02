# amdrive Roadmap

Target Hardware: **AMD Radeon RX 590 / Polaris (`gfx803`, GCN 4.0)** — observed host device: `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, 36 CUs, 8 GiB VRAM).

| Phase | Milestone | Dependencies | Exit Criteria | Current State |
|---|---|---|---|---|
| Phase 0 | Research & Environment | None | Environment/hardware/dependency reports, 15-repo `reference/manifest.toml`, Polaris10 specs, governance docs | **HARDWARE_PASS (Read-Only) / SPECIFIED** |
| Phase 1 | Test Infrastructure & CLI | Phase 0 | `amdrive-validation` + `amdrive-cli` (`doctor`, `info`, `compare`, `test`, `status`, `report`) passing offline gate | **UNIT_PASS** |
| Phase 2 | AMD Reference Backend & Golden Capture | Phase 1 | Deterministic workloads run on real RX 590 GME over official Linux `amdgpu`, storing immutable `artifacts/reference/*` | **HARDWARE_PASS (9/9 golden artifacts captured via RADV/amdgpu; OpenCL ICD pending)** |
| Phase 3 | Rust Driver Core (`no_std`) | Phase 0 | `amdrive-core`, `amdrive-polaris` (incl. `pm4_validator`), `amdrive-memory` passing `fmt`, `clippy -D warnings`, and unit tests | **UNIT_PASS (25/25 tests)** |
| Phase 4 | Linux Kernel Integration (`amdrive.ko`) | Phase 3 | `no_std` kernel crate (`amdrive-kmod`) + Linux 7.0 Kbuild `amdrive.ko` build + isolated VM validation | **BUILD_PASS (Linux 7.0 `amdrive.ko` built offline; live host bind BLOCKED)** |
| Phase 5 | Polaris Compute Dispatch | Phase 3 | **Milestone A (Safe Dev Backend)**: Vulkan 1.2 RADV compute execution on RX 590 GME + offline Polaris PM4 IB conformance validation; **Milestone B (Native Raw PM4)**: isolated hardware ring submission | **Milestone A: HARDWARE_PASS / Milestone B: BLOCKED (Rule #24, `incident-pm4-001`)** |
| Phase 6 | CUDA Driver API (`libamdrive_cuda.so`) | Phase 3, 5 | Core CUDA Driver API (41 exported symbols incl. `cuModuleLoad`), ABI tests, real VRAM + GPU DMA, streams, hardware events, context isolation, standalone C-ABI test | **HARDWARE_PASS / DIFFERENTIAL_PASS (9/9 STRICT PASS + C-ABI E2E PASS)** |
| Phase 7 | PTX Compiler -> `gfx803` ELF64 & SPIR-V 1.5 | Phase 0 | `amdrive-ptx` + `amdrive-llvm` + `amdrive-codeobject` compiling PTX (`.shared` LDS, `fma`, `div`/`rem`, `cvt`, `sqrt`/`rsqrt`/`ex2`, `selp`, `atom`, loops, 2D indexing) to zero-scratch `gfx803` ELF64 AND SPIR-V 1.5 | **HARDWARE_PASS (10/10 kernels verified on both targets)** |
| Phase 8 | First CUDA Kernels on RX 590 GME | Phase 2, 5, 6, 7 | `vector_add_i32` (65,536 elems, 262,144 B) + `sub`/`mul`/`add_f32`/`matmul_i32`/`shared_reverse_i32`/`reduce_sum_i32`/`gemm_f32`/`atomic_sum_i32`/`rmsnorm_f32` on real RX 590 GME | **HARDWARE_PASS (Milestone A — 9/9 STRICT PASS + ML/atomic kernels PASS)** |
| Phase 9 | CUDA Runtime API (`libamdrive_cudart.so`) | Phase 8 | `cudaMalloc`, `cudaMemcpy`/`Async`, `cudaLaunchKernel`, `__cudaRegisterFatBinary`/`__cudaRegisterFunction`, streams, events, occupancy, sticky errors | **HARDWARE_PASS (37 symbols; standalone `gcc` C-ABI Fatbin STRICT PASS)** |
| Phase 10 | CUDA Libraries (`libamdrive_cublas.so`, ...) | Phase 9 | cuBLAS (`SSCAL`, `SAXPY`, `SDOT`, `SGEMM` NN/NT/TN/TT), then cuFFT, cuRAND, cuDNN, cuSPARSE | **IN_PROGRESS (`amdrive-cublas` HARDWARE_PASS on RX 590 GME; 25.40 GFLOP/s naive baseline)** |
| Phase 11 | Real Applications | Phase 10 | CUDA samples -> `llama.cpp` -> PyTorch -> ComfyUI on RX 590 | **NOT_STARTED** |
| Phase 12 | Performance Optimization | Phase 11 | Verified benchmarks vs native AMD OpenCL/Vulkan | **NOT_STARTED** |
| Phase 13 | Linux Packaging & Distribution | Phase 12 | `amdrive.ko`, `libamdrive.so`, `libcuda.so.1`, `libcudart.so`, CLI, installer/uninstaller, recovery docs | **NOT_STARTED** |
| Phase 14 | Windows Port | Phase 13 | Native Windows driver architecture (signed properly) | **NOT_STARTED** |
