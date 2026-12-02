# amdrive Roadmap

Target Hardware: **AMD Radeon RX 590 / Polaris (`gfx803`, GCN 4.0)** — observed host device: `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, 36 CUs, 8 GiB VRAM).

`amdrive` maintains **two strictly separated parallel tracks**:
- **Track A (CUDA Application Compatibility):** Live RX 590 GME compute via SAFE Milestone A Mesa RADV Vulkan 1.2 backend (`VULKAN_HARDWARE_PASS`).
- **Track B (Native Rust AMD Driver):** `#![no_std]` Polaris 10 kernel driver (`amdrive-polaris` + `amdrive-kmod` + `amdrive.ko`, `OFFLINE_PASS`; live native bind `NATIVE_HARDWARE_PASS` remains `BLOCKED` on single-GPU host).

| Phase | Milestone | Dependencies | Exit Criteria | Current State |
|---|---|---|---|---|
| Phase 0 | Research & Environment | None | Host/GPU survey, 16-repo `reference/manifest.toml`, Polaris10 & Warp32-vs-Wave64 specs | **`OFFLINE_PASS` (Read-Only Verified)** |
| Phase 1 | Validation Engine & CLI | Phase 0 | `amdrive-validation` (STRICT/NUMERICAL/SHA-256) + `amdrive-cli` (`doctor`, `info`, `compare`, `test`, `status`, `report`) | **`OFFLINE_PASS`** |
| Phase 2 | AMD Reference Capture | Phase 1 | 9 immutable real-hardware golden artifacts (`artifacts/reference/*`, `0` oracle diff bytes) | **`VULKAN_HARDWARE_PASS`** |
| Phase 3 | Track B Native Rust Core (`no_std`) | Phase 0 | `amdrive-core`, `amdrive-memory`, `amdrive-polaris` (`pci`, `vm`, `gpuvm`, `mmio`, `sdma`, `pm4`, `pm4_validator`, `ring`, `fence`, `ih`, `ucode`, `scheduler`, `recovery`) + `MockMmioBus` lifecycle | **`OFFLINE_PASS` (44/44 core+polaris tests + 6/6 host ucode CRC-32)** |
| Phase 4 | Track B Linux Kernel Module (Milestone F / B) | Phase 3 | **Milestone F:** Offline Linux 7.0 `amdrive.ko` build (10 Rust symbols, 0 SIMD); **Milestone B:** Isolated VM/secondary-GPU live bind | **Milestone F: `OFFLINE_PASS` / Milestone B: `BLOCKED`** |
| Phase 5 | Compute Dispatch | Phase 3 | **Milestone A:** Safe Vulkan 1.2 compute + offline PM4/SDMA v3.0 validators; **Milestone B:** Native raw PM4/SDMA ring submission | **Milestone A: `VULKAN_HARDWARE_PASS` / Milestone B: `BLOCKED`** |
| Phase 6 | Standard CUDA Library ABI & Driver API | Phase 3, 5 | Isolated `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11, libcublasLt.so.11}` sharing one Driver runtime; 90 `cu*` exports + pure `DEVICE_LOCAL` VRAM + cached GTT staging pool | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** |
| Phase 7 | Dual-Target PTX Compiler & Fatbin Loader | Phase 0 | PTX -> LLVM 21 `gfx803` ELF64 AND SPIR-V 1.5 (Warp-32 on Wave64, all 4 `dp4a`, bit-ops, predication, `.v2/.v4`, `.local`, `.func`, `sm_61` LZ4 fatbin selection); remaining NVCC `.global`/`.extern`/CFG work continues | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** |
| Phase 8 | Live RX 590 Kernels & Multi-Seed Suite | Phase 2, 5, 6, 7 | 9/9 golden STRICT PASS + Warp-32/DP4A + memory-opt + multi-seed/IEEE edge/unaligned-length differential suite | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** |
| Phase 9 | CUDA Runtime API (`libcudart.so.11.0`) | Phase 8 | 58 `cuda*`/`__cuda*` exports (`DT_NEEDED=libcuda.so.1`), `FuncGetAttributes`/`SetAttribute`, `HostRegister`/`Unregister`, `Memcpy2DAsync`, `__cudaPushCallConfiguration`, `__cudaRegisterVar` | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** |
| Phase 10 | cuBLAS & cuBLASLt (`libcublas.so.11`, `libcublasLt.so.11`) | Phase 9 | 22 `cublas*` + 20 `cublasLt*` exports (`VERDEF libcublasLt.so.11`), `GemmBatchedEx`/`StridedBatchedEx`, GPU PTX `StrsmBatched`, `cuBLASLt` epilogues, `64×64` reg-blocked SGEMM (**3.30–3.55 TFLOP/s @ 2048³**) | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** |
| Phase 11 | Real Third-Party CUDA Applications | Phase 10 | **Milestone C:** Unmodified `NVIDIA/cuda-samples@0ec046d5` (`vectorAddDrv` + `matrixMulDrv` `PASS`); **Milestone D & Standalone `ggml`:** LLaMA Layer + 12-stage `SmolLM2` `Q4_0`/`Q8_0` DP4A + Warp-32 (`DIFFERENTIAL_PASS`); **Milestones E/G/H:** Unmodified `llama-cli` / PyTorch / ComfyUI | **Milestones C & D + Standalone `ggml`: `VULKAN_HARDWARE_PASS` / Milestones E, G, H: `BLOCKED`** |
| Phase 12 | Performance Optimization & Benchmarks | Phase 11 | Pure `DEVICE_LOCAL` + GTT staging (**>135×** D2H, **10.7–32.9×** D2D up to `164.44 GiB/s` R+W) & `64×64` SGEMM (**3.30–3.55 TFLOP/s**, **3.0×** vs Phase II); `llama.cpp` CPU baseline (`SmolLM2-135M`) | **`VULKAN_HARDWARE_PASS`** *(Phase III targets complete)* |
| Phase 13 | Linux Alpha Packaging & Distribution | Phase 12 | `tools/package_alpha_release.sh` -> isolated `dist/alpha-release/` tarball (`lib/`, `include/`, `bin/amdrive`, `docs/ALPHA_RELEASE.md`, matrices, notices; zero `amdrive.ko` or system overwrites) | **`VULKAN_HARDWARE_PASS`** *(Alpha Release `v0.3.0-alpha`)* |
| Phase 14 | Windows Port | Phase 13 | Native Windows WDDM/WDM Rust driver architecture | **`BLOCKED`** *(awaits Linux Track B stability — AMDRIVE DEVELOPMENT CONTINUES)* |
