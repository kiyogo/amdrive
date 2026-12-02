# amdrive Roadmap

Target Hardware: **AMD Radeon RX 590 / Polaris (`gfx803`, GCN 4.0)** — observed host device: `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, 36 CUs, 8 GiB VRAM).

Phase II maintains **two strictly separated parallel tracks**:
- **Track A (CUDA Application Compatibility):** Live RX 590 GME compute via SAFE Milestone A Mesa RADV Vulkan 1.2 backend (`VULKAN_HARDWARE_PASS`).
- **Track B (Native Rust AMD Driver):** `#![no_std]` Polaris 10 kernel driver (`amdrive-polaris` + `amdrive-kmod` + `amdrive.ko`, `OFFLINE_PASS`; live native bind `NATIVE_HARDWARE_PASS` remains `BLOCKED` on single-GPU host).

| Phase | Milestone | Dependencies | Exit Criteria | Current State |
|---|---|---|---|---|
| Phase 0 | Research & Environment | None | Host/GPU survey, 16-repo `reference/manifest.toml`, Polaris10 & Warp32-vs-Wave64 specs | **`OFFLINE_PASS` (Read-Only Verified)** |
| Phase 1 | Validation Engine & CLI | Phase 0 | `amdrive-validation` (STRICT/NUMERICAL/SHA-256) + `amdrive-cli` (`doctor`, `info`, `compare`, `test`, `status`, `report`) | **`OFFLINE_PASS`** |
| Phase 2 | AMD Reference Capture | Phase 1 | 9 immutable real-hardware golden artifacts (`artifacts/reference/*`, `0` oracle diff bytes) | **`VULKAN_HARDWARE_PASS`** |
| Phase 3 | Track B Native Rust Core (`no_std`) | Phase 0 | `amdrive-core`, `amdrive-memory`, `amdrive-polaris` (`pci`, `vm`, `pm4`, `pm4_validator`, `ring`, `fence`, `ih`, `ucode`, `scheduler`, `recovery`) | **`OFFLINE_PASS` (38/38 tests + 6/6 host ucode CRC-32)** |
| Phase 4 | Track B Linux Kernel Module (Milestone F / B) | Phase 3 | **Milestone F:** Offline Linux 7.0 `amdrive.ko` build (8 Rust symbols, 0 SIMD); **Milestone B:** Isolated VM/secondary-GPU live bind | **Milestone F: `OFFLINE_PASS` / Milestone B: `BLOCKED`** |
| Phase 5 | Compute Dispatch | Phase 3 | **Milestone A:** Safe Vulkan 1.2 compute + offline PM4 validator; **Milestone B:** Native raw PM4 ring submission | **Milestone A: `VULKAN_HARDWARE_PASS` / Milestone B: `BLOCKED`** |
| Phase 6 | Standard CUDA Library ABI & Driver API | Phase 3, 5 | Isolated `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}` sharing one Driver runtime; 90 `cu*` exports (per-thread ctx stack, `cuGetProcAddress`, pinned GTT, async, occupancy) | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** |
| Phase 7 | Dual-Target PTX Compiler & LZ4 Fatbin | Phase 0 | PTX -> LLVM 21 `gfx803` ELF64 AND SPIR-V 1.5 (`pred`, `.v2/.v4`, native 8/16-bit, FP16, `.local`, `.func`/`call`, `GLSL_EXP2=29`, LZ4 fatbin parser) | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** |
| Phase 8 | Live RX 590 Kernels & Multi-Seed Suite | Phase 2, 5, 6, 7 | 9/9 golden STRICT PASS + ML/atomic kernels + multi-seed/IEEE edge/unaligned-length differential suite | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** |
| Phase 9 | CUDA Runtime API (`libcudart.so.11.0`) | Phase 8 | 45 `cuda*` exports (`DT_NEEDED=libcuda.so.1`), fatbinary registration, pinned host, async streams/events, occupancy | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** |
| Phase 10 | cuBLAS & LDS-Tiled Optimization | Phase 9 | 17 `cublas*` exports (`Scopy`, `Snrm2`, `Sgemv`, `Sgemm` 16×16 LDS-tiled **1.10 TFLOP/s @ 2048³**, `Batched`, `StridedBatched`, `GemmEx` FP32/FP16) | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** |
| Phase 11 | Real Third-Party CUDA Applications | Phase 10 | **Milestone C:** Unmodified `NVIDIA/cuda-samples@0ec046d5` (`vectorAddDrv` + `matrixMulDrv` PASS); **Milestone D:** `llama.cpp@ee467158` audit + live 10-stage LLaMA Transformer layer (`2.817 ms`, `5.343e-07` err); **Milestones E/G/H:** `llama-cli` / PyTorch / ComfyUI | **Milestones C & D: `VULKAN_HARDWARE_PASS` / Milestones E, G, H: `BLOCKED`** |
| Phase 12 | Performance Optimization & Benchmarks | Phase 11 | Live RX 590 GME compute & memory benchmarks (`reports/benchmarks-rx590.md`); next: pure `DEVICE_LOCAL` + SDMA staging ring & Wave64 Warp-32 lowering | **Phase II Baseline `VULKAN_HARDWARE_PASS`** |
| Phase 13 | Linux Packaging & Distribution | Phase 12 | Package isolated CUDA ABI libraries, CLI, recovery docs, and isolated `amdrive.ko` DKMS | **`IMPLEMENTED` (staged `dist/lib/` only)** |
| Phase 14 | Windows Port | Phase 13 | Native Windows WDDM/WDM Rust driver architecture | **`BLOCKED` (awaits Linux Track B stability)** |
