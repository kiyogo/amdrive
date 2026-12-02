# Changelog

All notable verifiable milestones in `amdrive` are documented here.

## Unreleased (2026-12-03)

### SAFE Milestone A — Live RX 590 GME CUDA Execution & Differential Verification (Phases 5A, 6, 7, 8, 9)
- Added offline Polaris 10 (`gfx803`) PM4 Type-3 compute IB disassembler & conformance validator (`amdrive_polaris::pm4_validator`) and 7-kernel offline conformance tests (`crates/amdrive-llvm/tests/offline_conformance.rs`).
- Extended `amdrive-ptx` with `.shared` LDS memory (`addrspace(3)`), `ld.shared`/`st.shared`, 8-bit types, and a zero-`unsafe` PTX AST -> Khronos SPIR-V 1.5 (`PhysicalStorageBuffer64` + `Workgroup` LDS + structured CFG) compute compiler (`crates/amdrive-ptx/src/spirv.rs`).
- Added `shared_reverse_i32.ptx` and `reduce_sum_i32.ptx` fixtures; verified LLVM 21 `-O2` emits real `gfx803` `ds_write_b32`/`ds_read_b32`/`s_barrier` with `private_segment_fixed_size = 0` and `group_segment_fixed_size = 256`.
- Captured 3 additional immutable real-hardware golden references on RX 590 GME (`matmul_i32`, `shared_reverse_i32`, `reduce_sum_i32`, `oracle_diff = 0`), bringing the golden suite to 9 immutable workloads.
- Wired SAFE Milestone A Vulkan 1.2 compute backend (`crates/amdrive-cuda/src/vulkan_dev_backend.rs`) into `amdrive-cuda` (40 exported `cu*` symbols), executing real compiled PTX shaders, GPU DMA (`vkCmdCopyBuffer`/`vkCmdFillBuffer`), and hardware 25 MHz GPU timestamp queries on RX 590 GME with ZERO CPU fallback and ZERO raw PM4 submission to the display GPU.
- Passed all **9/9 live RX 590 GME differential workloads with STRICT PASS (0 differing bytes, exact SHA-256 match)** plus multi-kernel VRAM chaining, CUDA streams, CUDA hardware-timestamp events, cross-context isolation, and negative error handling (`reports/differential-milestone-a.md`).
- Implemented `crates/amdrive-cudart` (`libamdrive_cudart.so`, 37 exported `cuda*`/`__cuda*` C-ABI symbols incl. `__cudaRegisterFatBinary` / `__cudaRegisterFunction` PTX extraction, async APIs, occupancy) and verified standalone `gcc` C-ABI dynamic-link E2E (`tests/c-abi/cuda_c_e2e.c`, STRICT PASS).
- Extended `amdrive-ptx` (`llvm_ir` + `spirv` with `GLSL.std.450`) with `fma`, `div`, `rem`, `neg`, `abs`, `min`, `max`, `sqrt`, `rsqrt`, `ex2`, `selp`, `cvt`, and 32-bit global/shared `atom.{add,min,max,exch}`; verified live on RX 590 GME (`gemm_f32` bit-exact, `atomic_sum_i32` STRICT PASS, `rmsnorm_f32` NUMERICAL_PASS max ULP=2).
- Implemented `crates/amdrive-cublas` (`libamdrive_cublas.so`, 9 exported `cublas*` symbols: `SSCAL`, `SAXPY`, `SDOT`, `SGEMM` NN/NT/TN/TT) passing bit-exact live RX 590 GME verification and establishing 256³ SGEMM baseline (`25.40 GFLOP/s`).
- Added `crates/amdrive-kmod` (`#![no_std]`) and `kernel/linux/` building a real Linux `7.0.0-44-generic` `amdrive.ko` offline (`allow_unsafe_bind=0` safety gate, NEVER loaded on host).
- Documented `reports/incident-pm4-001.md` and `reverse-engineering/reports/pm4-vs-radv-comparison.md` establishing SAFE DEVELOPMENT Rule #24.

## Unreleased (2026-12-02)

### Environment & Research (Phase 0)
- Completed read-only host and live GPU survey (`reports/environment.json`, `reports/hardware.md`, `reports/dependency-status.md`), verifying live `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, 36 active CUs / 2304 SPs, `gfx803`, 8 GiB VRAM).
- Pinned 15 upstream OSS reference repositories and license compatibility matrix in `reference/manifest.toml`.
- Authored evidence-backed Polaris10 (`gfx803`) hardware specifications (`reverse-engineering/hardware-specifications/polaris10-gfx803.md`, `polaris10-compute-dispatch.md`) and OSS architecture comparison (`reverse-engineering/reports/oss-architecture-comparison.md`).

### Validation & Reference Capture (Phases 1–2)
- Implemented `amdrive-validation` (pure-Rust FIPS 180-4 SHA-256, STRICT byte-exact comparator, NUMERICAL f32 ULP/NaN/Inf/signed-zero comparator, immutable `GoldenStore`).
- Implemented `amdrive-cli` (`doctor`, `info`, `compare --strict/--numerical`, `test --offline/--hardware`, `status`, `report`).
- Captured initial 6 immutable real-hardware golden reference artifacts (`vector_add_i32`, `vector_sub_i32`, `vector_mul_i32`, `vector_add_f32`, `memcpy_d2d`, `memset_d32`, 256 KiB each, 0-byte diff vs CPU oracle) directly on RX 590 GME via Mesa RADV Vulkan over Linux `amdgpu 3.64.0`.

### Core Driver, PTX Compiler, Code Object & CUDA Driver API Foundations (Phases 3, 6, 7)
- Implemented `#![no_std]` `#![forbid(unsafe_code)]` crates `amdrive-core`, `amdrive-polaris`, and `amdrive-memory`.
- Implemented `amdrive-ptx`, `amdrive-codeobject` (`amdhsa::kernel_descriptor_t` + COv5/v6 kernarg ABI), `amdrive-llvm` (`libLLVM.so.21.1 -O2` -> `gfx803` ELF64), and initial `amdrive-cuda`.
