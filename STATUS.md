# amdrive Project Status

Last updated: `2026-12-03`
Target GPU on host: `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, `gfx803`, 36 active CUs / 2304 SPs, 8 GiB VRAM, active Linux `amdgpu 3.64.0` + KFD `1.22` + Mesa RADV Vulkan `1.4.335`).
Active Development Policy: **SAFE DEVELOPMENT MODE** (Rule #24 — ZERO raw PM4 submitted to host primary display GPU; Track A runs on real RX 590 GME via Mesa RADV Vulkan 1.2 Compute; Track B native Rust Polaris driver is verified offline and never loaded on host).

Phase II Status Taxonomy: `IMPLEMENTED`, `OFFLINE_PASS`, `DIFFERENTIAL_PASS`, `VULKAN_HARDWARE_PASS`, `NATIVE_HARDWARE_PASS`, `BLOCKED`.
*(Track A `VULKAN_HARDWARE_PASS` is NEVER equated with Track B `NATIVE_HARDWARE_PASS`.)*

## Parallel Track Summary

| Track / Milestone | Scope | Current Status | Evidence |
|---|---|---|---|
| **Track A — Milestone A** | Live RX 590 GME CUDA execution via Mesa RADV Vulkan 1.2 (9/9 golden + ML + multi-seed) | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** | `reports/differential-milestone-a.md`, `reports/benchmarks-rx590.md` |
| **Track A — Standard CUDA ABI** | Isolated `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}` sharing ONE Driver runtime (`90 + 45 + 17 = 152` exports) | **`VULKAN_HARDWARE_PASS`** | `tools/build_cuda_abi_libs.sh`, `tests/c-abi/multi_lib_single_runtime.c` |
| **Track A — Milestone C** | 100% unmodified upstream `NVIDIA/cuda-samples@0ec046d5` (`vectorAddDrv` + `matrixMulDrv`) + LZ4 fatbinaries | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** | `reports/milestone-c-third-party-app.md`, `live_rx590_fatbin_lz4.rs` |
| **Track A — Milestone D** | `ggml-org/llama.cpp@ee467158` 312-file audit + end-to-end 10-stage LLaMA Transformer Decoder Layer (`2.817 ms`, `max_abs_err=5.343e-07`) | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** | `reports/llama-cpp-compatibility-gap.md`, `tests/c-abi/llama_transformer_block.c` |
| **Track A — Milestone E** | Unmodified upstream `llama-cli` (`GGML_CUDA=ON` vs `GGML_VULKAN=ON`) | **`BLOCKED`** | Host lacks `nvcc`/`clang++`/`glslc`/`vulkan-headers`; `amdrive-ptx` lacks Warp-32 (`shfl`/`vote`) & `dp4a` |
| **Track A — Milestones G & H** | Upstream `pytorch/pytorch@c9eda4ee` & `Comfy-Org/ComfyUI@82994d9c` CUDA compatibility audits | **`BLOCKED`** *(Researched)* | `reports/pytorch-compatibility-gap.md`, `reports/comfyui-compatibility-gap.md` |
| **Track B — Milestone F** | `#![no_std]` native Polaris 10 driver subsystems (`ring`, `fence`, `ih`, `ucode`, `scheduler`, `recovery`) + Linux 7.0 offline `amdrive.ko` build | **`OFFLINE_PASS`** | `reports/milestone-f-native-driver-offline.md` (30 tests incl. 6/6 read-only system firmware CRC-32) |
| **Track B — Milestone B** | Live native `amdrive.ko` hardware bind & direct raw Polaris PM4 ring submission | **`BLOCKED`** | Single display-driving host GPU `0000:03:00.0` (`AGENTS.md` §6, `reports/incident-pm4-001.md`) |

## Crate & Subsystem Status Matrix (68/68 Workspace Tests PASS)

| Subsystem | Tests | Build / Offline | Differential | Hardware Validation | Overall Status | Notes |
|---|---|---|---|---|---|---|
| Environment & Reference Manifest | N/A | `OFFLINE_PASS` | N/A | Read-Only Verified | **`OFFLINE_PASS`** | 16 OSS repos pinned with SHAs & licenses in `reference/manifest.toml` |
| `amdrive-core` (`no_std`, `forbid(unsafe)`) | 4/4 | `OFFLINE_PASS` | N/A | N/A | **`OFFLINE_PASS`** | Address newtypes (`HostAddr`, `GpuVa`, `PhysAddr`, `CuDevicePtr`, `BufferHandle`) & `GpuHal` |
| `amdrive-polaris` (`no_std`, `forbid(unsafe)`) | 30/30 | `OFFLINE_PASS` | N/A | Read-only 6/6 host ucode CRC-32; live PM4 `BLOCKED` | **`OFFLINE_PASS`** | `pci`, `vm`, `pm4`, `pm4_validator`, `ring`, `fence`, `ih` (v3.0), `ucode` (IEEE CRC-32), `scheduler`, `recovery` |
| `amdrive-kmod` + `kernel/linux/amdrive.ko` (`no_std`) | 1/1 | `OFFLINE_PASS` (Linux 7.0.0-44) | N/A | **`BLOCKED`** (never loaded on host) | **`OFFLINE_PASS`** | 8 Rust C-ABI symbols, 0 SIMD instructions, `allow_unsafe_bind=false` safety gate |
| `amdrive-memory` (`no_std+alloc`, `forbid(unsafe)`) | 4/4 | `OFFLINE_PASS` | N/A | N/A | **`OFFLINE_PASS`** | Context-isolated VA/BO allocator with OOM, bounds, double-free & coalescing checks |
| `amdrive-validation` | 6/6 | `OFFLINE_PASS` | STRICT + NUMERICAL | N/A | **`OFFLINE_PASS`** | Pure-Rust SHA-256, STRICT 0-byte diff, NUMERICAL f32 ULP/NaN/Inf/signed-zero |
| `amdrive-cli` | CLI checks | `OFFLINE_PASS` | 10/10 compares PASS | Read-Only Verified | **`OFFLINE_PASS`** | `doctor`, `info`, `compare --strict/--numerical`, `test --offline/--hardware`, `status`, `report` |
| `amdrive-codeobject` (`forbid(unsafe)`) | 2/2 | `OFFLINE_PASS` | N/A | N/A | **`OFFLINE_PASS`** | AMDGPU `gfx803` ELF64 parser, 64B `amdhsa::kernel_descriptor_t` decoder, COv5/v6 kernarg ABI |
| `amdrive-ptx` (`forbid(unsafe)` fatbin + dual backend) | 5/5 | `OFFLINE_PASS` | Verified live | `VULKAN_HARDWARE_PASS` | **`VULKAN_HARDWARE_PASS`** | Predication, `.v2`/`.v4`, native 8/16-bit, FP16 (`UnpackHalf2x16`/`PackHalf2x16`), `.local`, `.func`/`call` inlining, `GLSL_EXP2=29` fix, pure-Rust LZ4 fatbin parser; rejects CUBIN/ZSTD/Warp-32 |
| `amdrive-llvm` (`libLLVM.so.21.1` `gfx803`) | 5/5 | `OFFLINE_PASS` | N/A | N/A | **`OFFLINE_PASS`** | LLVM 21 `-O2` zero-scratch `gfx803` ELF64 (`addrspace(5)` `.local` promotion, `ds_*` LDS) + PM4 conformance |
| `amdrive-cuda` (`dist/lib/libcuda.so.1`) | 8/8 | `OFFLINE_PASS` | `DIFFERENTIAL_PASS` | **`VULKAN_HARDWARE_PASS`** | **`VULKAN_HARDWARE_PASS`** | 90 `cu*` exports: per-thread ctx stack, `cuGetProcAddress`, pinned GTT zero-copy, async copies, `cuOccupancyMaxPotentialBlockSize`, LZ4 fatbin, multi-seed/edge-value suite |
| `amdrive-cudart` (`dist/lib/libcudart.so.11.0`) | 1/1 | `OFFLINE_PASS` | `DIFFERENTIAL_PASS` | **`VULKAN_HARDWARE_PASS`** | **`VULKAN_HARDWARE_PASS`** | 45 `cuda*` exports (`DT_NEEDED=libcuda.so.1`, `dynamic-driver` single runtime), pinned host, `cudaDeviceGetAttribute`/`PCIBusId`, fatbin registration |
| `amdrive-cublas` (`dist/lib/libcublas.so.11`) | 2/2 | `OFFLINE_PASS` | `DIFFERENTIAL_PASS` | **`VULKAN_HARDWARE_PASS`** | **`VULKAN_HARDWARE_PASS`** | 17 `cublas*` exports (`DT_NEEDED=libcuda.so.1`): 16×16 LDS-tiled SGEMM (**1.10 TFLOP/s @ 2048³**), `Scopy`/`Snrm2`/`Sgemv`/`Batched`/`StridedBatched`/`GemmEx` FP32/FP16 |

## Active Blockers (Honest)

1. **Milestone B (`NATIVE_HARDWARE_PASS`)**: `0000:03:00.0` drives the active host display via `amdgpu`. Native `amdrive.ko` bind & raw PM4 ring submission stay `BLOCKED` until an isolated secondary Polaris GPU or VFIO pass-through VM is available.
2. **Milestone E (`llama.cpp` unmodified `GGML_CUDA=ON`)**: Host lacks `nvcc`/`clang++`/`glslc`/`vulkan-headers` AND `amdrive-ptx` requires Wave64-emulated Warp-32 (`shfl.sync`/`vote.sync`) + `dp4a.s32.s32` lowering.
3. **Milestones G & H (PyTorch & ComfyUI)**: Host lacks Python `torch`/`comfyui` AND requires Warp-32 PTX, ZSTD fatbinary decompression, CUDA 12 SONAMEs, `libcublasLt`/`libcudnn`/ATen `Conv2d`, and VMM/`cudaMallocAsync`.
4. **Optional Host Tools**: OpenCL ICD (`mesa-opencl-icd`) and Ghidra/JDK remain absent on host; external NTFS `/dev/sdc1` (`New Volume`) remains untouched.
