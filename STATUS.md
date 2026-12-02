# amdrive Project Status

Last updated: `2026-12-03` (Phase III Alpha Release `v0.3.0-alpha`)
Target GPU on host: `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, `gfx803`, 36 active CUs / 2304 SPs, 8 GiB VRAM, active Linux `amdgpu 3.64.0` + KFD `1.22` + Mesa RADV Vulkan `26.0.8` / `1.4.341`).
Active Development Policy: **SAFE DEVELOPMENT MODE** (Rule #24 — ZERO raw PM4 submitted to host primary display GPU; Track A runs on real RX 590 GME via Mesa RADV Vulkan 1.2 Compute; Track B native Rust Polaris driver is verified offline and never loaded on host or bundled in Alpha Release).

Status Taxonomy: `IMPLEMENTED`, `OFFLINE_PASS`, `DIFFERENTIAL_PASS`, `VULKAN_HARDWARE_PASS`, `NATIVE_HARDWARE_PASS`, `BLOCKED`.
*(Track A `VULKAN_HARDWARE_PASS` is NEVER equated with Track B `NATIVE_HARDWARE_PASS`; `STANDALONE_OPERATOR_VALIDATION` is NEVER equated with unmodified `llama-cli` Milestone E.)*

## Parallel Track Summary

| Track / Milestone | Scope | Current Status | Evidence |
|---|---|---|---|
| **Track A — Milestone A** | Live RX 590 GME CUDA execution via Mesa RADV Vulkan 1.2 (9/9 golden + ML + multi-seed) | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** | `reports/differential-milestone-a.md`, `reports/benchmarks-rx590.md` |
| **Track A — Standard CUDA ABI & Alpha Release** | Isolated `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11, libcublasLt.so.11}` (**190** exports) + `dist/alpha-release/` tarball | **`VULKAN_HARDWARE_PASS`** | `tools/build_cuda_abi_libs.sh`, `tools/package_alpha_release.sh`, `docs/ALPHA_RELEASE.md`, `tests/c-abi/{multi_lib_single_runtime.c,phase3_rt_blas_lt.c}` |
| **Track A — Phase III Memory, PTX & BLAS** | Pure `DEVICE_LOCAL` VRAM + cached GTT staging (`75–82 GiB/s` D2D, `6.9–9.6 GiB/s` D2H), Warp-32 on Wave64 + DP4A + bit-ops, `64×64` SGEMM (`3.30–3.55 TFLOP/s`), GPU `StrsmBatched`, `cuBLASLt` | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** | `reports/memory-optimization-rx590.md`, `reports/sgemm-cublaslt-phase3.md`, `reverse-engineering/hardware-specifications/warp32-dp4a-spec.md`, `live_rx590_memory_opt.rs`, `live_rx590_warp32_dp4a.rs` |
| **Track A — Milestone C** | 100% unmodified upstream `NVIDIA/cuda-samples@0ec046d5` (`vectorAddDrv` + `matrixMulDrv` `0.360 ms`) + LZ4 `sm_61` fatbinaries | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** | `reports/milestone-c-third-party-app.md`, `live_rx590_fatbin_lz4.rs` |
| **Track A — Milestone D & Standalone `ggml` Ops** | `ggml-org/llama.cpp@ee467158` audit + LLaMA Transformer Layer (`tests/c-abi/llama_transformer_block.c`) + 12-stage `SmolLM2-135M` `ggml-cuda`-style RX 590 validation (`42,951/42,951` elems PASS) | **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** | `reports/llama-cpp-compatibility-gap.md`, `reports/milestone-e-llama-inference.md`, `tools/run_milestone_e_llama.py` |
| **Track A — Milestone E** | Unmodified upstream `llama-cli` (`GGML_CUDA=ON` vs `GGML_VULKAN=ON`; CPU baseline `BUILD_PASS`) | **`BLOCKED`** | Host lacks `nvcc`/`g++-13`/`glslc`/`libvulkan-dev`/`spirv-headers`; `0/150` NVCC `sm_61` containers pass `cuModuleLoadData` (`.global={...}`, `.extern`, `>128B` params, CFGs); `cuMemCreate` VMM missing unless `-DGGML_CUDA_NO_VMM=ON` |
| **Track A — Milestones G & H** | Upstream `pytorch/pytorch@c9eda4ee` & `Comfy-Org/ComfyUI@82994d9c` CUDA compatibility audits | **`BLOCKED`** *(Researched)* | `reports/pytorch-compatibility-gap.md`, `reports/comfyui-compatibility-gap.md` |
| **Track B — Milestone F & Phase III Offline** | `#![no_std]` Polaris 10 subsystems (`mmio`, `sdma`, `gpuvm`, `ring`, `fence`, `ih`, `ucode`, `scheduler`, `recovery`) + Linux 7.0 offline `amdrive.ko` build (10 Rust symbols, 0 SIMD) | **`OFFLINE_PASS`** | `reports/milestone-f-native-driver-offline.md`, `reports/track-b-phase3-offline.md`, `reverse-engineering/hardware-specifications/polaris10-sdma-gpuvm-mmio.md` |
| **Track B — Milestone B** | Live native `amdrive.ko` hardware bind & direct raw Polaris PM4/SDMA ring submission | **`BLOCKED`** | Single display-driving host GPU `0000:03:00.0` (`AGENTS.md` §6, `reports/incident-pm4-001.md`) |

## Crate & Subsystem Status Matrix (87/87 Workspace Tests PASS Across 13 Crates)

| Subsystem | Tests | Build / Offline | Differential | Hardware Validation | Overall Status | Notes |
|---|---|---|---|---|---|---|
| Environment & Reference Manifest | N/A | `OFFLINE_PASS` | N/A | Read-Only Verified | **`OFFLINE_PASS`** | 16 OSS repos pinned with SHAs & licenses in `reference/manifest.toml` |
| `amdrive-core` (`no_std`, `forbid(unsafe)`) | 4/4 | `OFFLINE_PASS` | N/A | N/A | **`OFFLINE_PASS`** | Address newtypes (`HostAddr`, `GpuVa`, `PhysAddr`, `CuDevicePtr`, `BufferHandle`) & `GpuHal` |
| `amdrive-polaris` (`no_std`, `forbid(unsafe)`, `deny(unwrap)`) | 40/40 | `OFFLINE_PASS` | N/A | Read-only 6/6 host ucode CRC-32; live PM4 `BLOCKED` | **`OFFLINE_PASS`** | `pci`, `vm`, `gpuvm`, `mmio`, `sdma`, `pm4`, `pm4_validator`, `ring`, `fence`, `ih`, `ucode`, `scheduler`, `recovery` + full `MockMmioBus` lifecycle |
| `amdrive-kmod` + `kernel/linux/amdrive.ko` (`no_std`) | 1/1 | `OFFLINE_PASS` (Linux 7.0.0-44) | N/A | **`BLOCKED`** (never loaded/bundled) | **`OFFLINE_PASS`** | 10 Rust C-ABI symbols, 0 SIMD, 0 GOT, max stack 152 B, `allow_unsafe_bind=false` |
| `amdrive-memory` (`no_std+alloc`, `forbid(unsafe)`) | 4/4 | `OFFLINE_PASS` | N/A | N/A | **`OFFLINE_PASS`** | Context-isolated VA/BO allocator with OOM, bounds, double-free & coalescing checks |
| `amdrive-validation` | 6/6 | `OFFLINE_PASS` | STRICT + NUMERICAL | N/A | **`OFFLINE_PASS`** | Pure-Rust SHA-256, STRICT 0-byte diff, NUMERICAL f32 ULP/NaN/Inf/signed-zero |
| `amdrive-cli` | CLI checks | `OFFLINE_PASS` | 10/10 compares PASS | Read-Only Verified | **`OFFLINE_PASS`** | `doctor`, `info`, `compare --strict/--numerical`, `test --offline/--hardware`, `status`, `report` |
| `amdrive-codeobject` (`forbid(unsafe)`) | 2/2 | `OFFLINE_PASS` | N/A | N/A | **`OFFLINE_PASS`** | AMDGPU `gfx803` ELF64 parser, 64B `amdhsa::kernel_descriptor_t` decoder, COv5/v6 kernarg ABI |
| `amdrive-ptx` (`forbid(unsafe)` fatbin + dual backend) | 6/6 | `OFFLINE_PASS` | Verified live | `VULKAN_HARDWARE_PASS` | **`VULKAN_HARDWARE_PASS`** | Warp-32 on Wave64 (`shfl`/`vote`/`bar.warp`/`activemask`/`%lane*`), 4× `dp4a`, `popc`/`clz`/`brev`/`bfe`/`bfi`/`prmt`/`exit`, `sm_61` fatbin selection; rejects CUBIN/ZSTD/`match.*`/`%warpid` |
| `amdrive-llvm` (`libLLVM.so.21.1` `gfx803`) | 6/6 | `OFFLINE_PASS` | N/A | N/A | **`OFFLINE_PASS`** | LLVM 21 `-O2` zero-scratch `gfx803` ELF64 (`mbcnt`, `ds_bpermute`, `wave.barrier`, `addrspace(5)`) + PM4 conformance |
| `amdrive-cuda` (`dist/lib/libcuda.so.1`) | 10/10 | `OFFLINE_PASS` | `DIFFERENTIAL_PASS` | **`VULKAN_HARDWARE_PASS`** | **`VULKAN_HARDWARE_PASS`** | 90 `cu*` exports; pure `DEVICE_LOCAL` VRAM + cached GTT staging pool (`150×` D2H, `32.9×` D2D); Warp-32 + DP4A + multi-seed differential suites |
| `amdrive-cudart` (`dist/lib/libcudart.so.11.0`) | 2/2 | `OFFLINE_PASS` | `DIFFERENTIAL_PASS` | **`VULKAN_HARDWARE_PASS`** | **`VULKAN_HARDWARE_PASS`** | 58 exports (`DT_NEEDED=libcuda.so.1`); `FuncGetAttributes`/`SetAttribute`, `HostRegister`/`Unregister`, `Memcpy2DAsync`, `__cudaPushCallConfiguration`, `__cudaRegisterVar`; honest `NotSupported` |
| `amdrive-cublas` (`dist/lib/libcublas.so.11`) | 4/4 | `OFFLINE_PASS` | `DIFFERENTIAL_PASS` | **`VULKAN_HARDWARE_PASS`** | **`VULKAN_HARDWARE_PASS`** | 22 exports: `amdrive_sgemm_regblock_64x64` (**3.30–3.54 TFLOP/s @ 2048³**), `GemmBatchedEx`/`StridedBatchedEx`, `SetWorkspace_v2`, GPU PTX `cublasStrsmBatched` |
| `amdrive-cublaslt` (`dist/lib/libcublasLt.so.11`) | 2/2 | `OFFLINE_PASS` | `DIFFERENTIAL_PASS` | **`VULKAN_HARDWARE_PASS`** | **`VULKAN_HARDWARE_PASS`** | 20 exports (`VERDEF libcublasLt.so.11`, `NEEDED=libcuda.so.1,libcublas.so.11`): FP32/FP16 `COL`/`ROW` matmul (**3.49–3.55 TFLOP/s @ 2048³**) + `BIAS`/`RELU`/`RELU_BIAS` epilogues |

## Active Blockers (Honest — AMDRIVE DEVELOPMENT CONTINUES)

1. **Milestone B (`NATIVE_HARDWARE_PASS`)**: `0000:03:00.0` drives the active host display via `amdgpu`. Native `amdrive.ko` bind & raw PM4/SDMA ring submission stay `BLOCKED` until an isolated secondary Polaris GPU or VFIO passthrough VM is available.
2. **Milestone E (`llama.cpp` unmodified `GGML_CUDA=ON`)**: Host lacks `nvcc`/`g++-13`/`glslc`/`libvulkan-dev`/`spirv-headers`, AND prebuilt NVCC 11.8 `sm_61` PTX 7.8 modules hit `0/150` `cuModuleLoadData` passes due to module-scope `.global = { ... }` LUTs (`150/150`), `.extern vprintf/.shared` (`114/150`), `{lo,hi}` pack/unpack, `setp.*u`, irreducible CFGs, and `>128B` parameter blocks.
3. **Milestones G & H (PyTorch & ComfyUI)**: Host lacks Python `torch`/`comfyui` AND requires CUDA 12 SONAMEs, `cuMemCreate` VMM, `cudaMallocAsync`, ZSTD fatbinaries, `libcudnn`, and the PTX extensions above.
4. **Optional Host Tools**: OpenCL ICD (`mesa-opencl-icd`) and Ghidra/JDK remain absent on host; external NTFS `/dev/sdc1` (`New Volume`) remains untouched.
