# Changelog

All notable verifiable milestones in `amdrive` are documented here.

## Unreleased — Phase II (2026-12-03)

### Track A — Real CUDA Application Compatibility (`VULKAN_HARDWARE_PASS`)
- **Standard CUDA Library ABI (`a6879d3`):** Added `static-driver` / `dynamic-driver` features with `driver_bridge.rs` to `amdrive-cudart` and `amdrive-cublas`, staged isolated `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}` (`DT_SONAME`, `DT_NEEDED=libcuda.so.1`, `DT_RUNPATH=$ORIGIN`), added standard headers `include/{cuda.h,cuda_runtime.h,cublas_v2.h,builtin_types.h}`, and proved single shared `DriverRuntime` across all 3 `.so` libraries on RX 590 GME (`tests/c-abi/multi_lib_single_runtime.c`).
- **Expanded CUDA Driver API (`40f2632`):** Per-thread context stacks, `cuGetProcAddress`/`_v2`, `cuCtxPushCurrent_v2`/`PopCurrent_v2`/`GetDevice`/`GetApiVersion`, primary context state/flags/reset, pinned GTT zero-copy host memory (`cuMemHostAlloc`/`cuMemHostGetDevicePointer_v2` + `cudaMallocHost`/`cudaHostAlloc`/`cudaFreeHost`), stream-validated async transfers/memsets, `cuStreamWaitEvent`/`cuEventQuery`, and `gfx803`-descriptor-backed `cuFuncGetAttribute`/`cuOccupancyMaxActiveBlocksPerMultiprocessor` (`live_rx590_driver_api_phase2.rs`).
- **Expanded Dual-Target PTX Compiler (`a589d77`):** Full parity across `llvm_ir.rs` (LLVM 21 `gfx803`) and `spirv.rs` (SPIR-V 1.5) for predicated non-branch instructions, `.v2`/`.v4` vector loads/stores, native 8/16-bit global ops, FP16 (`UnpackHalf2x16`/`PackHalf2x16`), `.local` zero-scratch arrays, `.func`/`call` non-recursive AST inlining, `nvcc` hex float literals & metadata, 64-bit shifts, `mad.wide`, `rcp`/`lg2`/`sin`/`cos`/`not`, `membar`, and `%nctaid` (`live_rx590_ptx_phase2.rs`, `reports/ptx-instruction-matrix.md`, `reverse-engineering/hardware-specifications/warp32-vs-wave64.md`).
- **LDS-Tiled 16×16 cuBLAS SGEMM & Extended BLAS (`5ae034b`):** Added `.shared` LDS-tiled `amdrive_sgemm_tiled16` (achieving **1.10 TFLOP/s @ `2048³`** and up to 17× speedup over naive `8×8`) plus `cublasScopy_v2`, `cublasSnrm2_v2`, `cublasSgemv_v2`, `cublasSgemmBatched`, `cublasSgemmStridedBatched`, and `cublasGemmEx` (`FP32->FP32`, `FP16->FP32`, `FP16->FP16`).
- **Milestone C — Unmodified Upstream CUDA Samples & LZ4 Fatbinaries (`86f6275`):** Implemented `#![forbid(unsafe_code)]` NVIDIA `0xBA55ED50` fatbinary parser & LZ4 decompressor (`crates/amdrive-ptx/src/fatbin.rs`, `live_rx590_fatbin_lz4.rs`), added `cuCtxCreate_v4` & `cuOccupancyMaxPotentialBlockSize` (`90` `libcuda.so.1` exports), and executed **100% unmodified** upstream `NVIDIA/cuda-samples@0ec046d5` `vectorAddDrv.cpp` and `matrixMulDrv.cpp` live on RX 590 GME (`Result = PASS`, `reports/milestone-c-third-party-app.md`).
- **Milestone D — `llama.cpp` Audit, SPIR-V `Exp2` Bugfix & Live LLaMA Transformer Layer (`4771590`):** Audited all 312 `ggml-cuda` files at `ggml-org/llama.cpp@ee467158` (`reports/llama-cpp-compatibility-gap.md`), added 7 Runtime/cuBLAS APIs (`45` `libcudart` + `17` `libcublas` exports), fixed real SPIR-V bug `GLSL_EXP2 = 29` (was `28` = `Log`), and validated a full 10-stage LLaMA Transformer Decoder Layer (`tests/c-abi/llama_transformer_block.c`) on RX 590 GME (`2.817 ms`, `max_abs_err = 5.343e-07`, `0/16384` mismatches).
- **Milestones G & H — PyTorch & ComfyUI Gap Audits (`2d8002f`):** Audited 293 files in `pytorch/pytorch@c9eda4ee` and `Comfy-Org/ComfyUI@82994d9c` (`reports/pytorch-compatibility-gap.md`, `reports/comfyui-compatibility-gap.md`).
- **Multi-Seed Differential Suite & RX 590 Benchmarks (`8dfcf96`):** Added `live_rx590_multiseed_differential.rs` (3 seeds, IEEE-754 corner values, unaligned lengths `1..65537`) and `tests/c-abi/bench_rx590.c` (`reports/benchmarks-rx590.md`).

### Track B — Native Rust AMD Driver Offline Subsystems (`OFFLINE_PASS`; Milestone B `BLOCKED`)
- **Milestone F (`dc7aba0`):** Added 6 `#![no_std]` `#![forbid(unsafe_code)]` Polaris 10 subsystems to `amdrive-polaris` (`ring.rs`, `fence.rs`, `ih.rs`, `ucode.rs`, `scheduler.rs`, `recovery.rs`), validated read-only IEEE CRC-32 on all 6 system `/lib/firmware/amdgpu/polaris10_*.bin.zst` headers (zero blobs redistributed), exported 8 Rust C-ABI symbols in `amdrive-kmod`, and verified offline Linux 7.0 `amdrive.ko` build with 0 SIMD (`reports/milestone-f-native-driver-offline.md`).

---

## Unreleased — Phase I (2026-12-02 – 2026-12-03)

### SAFE Milestone A — Live RX 590 GME CUDA Execution & Differential Verification (Phases 0–9)
- Completed read-only host/GPU survey (`reports/environment.json`, `reports/hardware.md`, `reports/dependency-status.md`), pinned upstream reference repos in `reference/manifest.toml`, and documented `reports/incident-pm4-001.md` establishing SAFE DEVELOPMENT Rule #24.
- Implemented `#![no_std]` `#![forbid(unsafe_code)]` driver core (`amdrive-core`, `amdrive-polaris` incl. `pm4_validator`, `amdrive-memory`), `amdrive-validation`, `amdrive-cli`, `amdrive-codeobject`, `amdrive-llvm`, and initial `amdrive-ptx`, `amdrive-cuda`, `amdrive-cudart`, `amdrive-cublas`, and `amdrive-kmod`.
- Captured 9 immutable real-hardware golden artifacts on RX 590 GME (`artifacts/reference/*`) and passed 9/9 live differential workloads with `STRICT PASS` (`0` differing bytes, exact SHA-256).
