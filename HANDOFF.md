# HANDOFF.md — Engineering Checkpoint

Last updated: `2026-12-03`
Active Repository Path: `/home/ngson/source/amdrive` (native `ext4`, synced with `https://github.com/kiyogo/amdrive`, `main` branch).
Latest Verified Gate: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace -- --test-threads=1` (**48/48 PASS across 12 crates**, 0 warnings), standalone `gcc` C-ABI dynamic-link E2E (`tests/c-abi/cuda_c_e2e.c` **STRICT PASS**), offline `make -C kernel/linux modules` (`amdrive.ko` **BUILD_PASS**), and `amdrive-cli compare` (**10/10 PASS**, 0 differing bytes).

## 1. Completed & Verified Work

1. **Read-Only Hardware & Environment Survey** (`reports/environment.json`, `reports/hardware.md`, `reports/dependency-status.md`, `reports/incident-pm4-001.md`):
   - Live GPU: **AMD Radeon RX 590 GME** (`0000:03:00.0`, PCI `1002:6fdf` rev `0xe7`, Sapphire `1da2:e353`, VBIOS `113-4E353GU-S80`, 36 active CUs / 2304 SPs, `gfx803`, wavefront 64, 64 KiB LDS/CU, 8 GiB VRAM, 25 MHz timestamp clock).
   - Forensic root-cause report `reports/incident-pm4-001.md` and `reverse-engineering/reports/pm4-vs-radv-comparison.md` established **SAFE DEVELOPMENT MODE (Rule #24)**: NEVER submit raw PM4 IBs onto the host display GPU.
2. **No-Std Driver Core & Offline PM4 Conformance** (`amdrive-core`, `amdrive-polaris`, `amdrive-memory`, `amdrive-codeobject`):
   - All `#![forbid(unsafe_code)]`; `amdrive-core`, `amdrive-polaris`, `amdrive-memory` are `#![no_std]`.
   - Added offline Polaris 10 (`gfx803`) PM4 Type-3 compute IB disassembler & validator (`crates/amdrive-polaris/src/pm4_validator.rs`), verifying 32B IB alignment, cache barriers, SH register ranges, 40-bit shader VA bounds, `RSRC2` user-SGPR count match, 64 KiB LDS limit, scratch-vs-`TMPRING_SIZE` safety, and `CS_PARTIAL_FLUSH`.
   - Verified end-to-end offline conformance across all 7 PTX fixtures (`crates/amdrive-llvm/tests/offline_conformance.rs`).
3. **Dual-Target PTX Compiler (`amdrive-ptx`, `amdrive-llvm`)**:
   - Added `.shared` LDS declarations, `ld.shared`/`st.shared`, `bar.sync 0`, and 8-bit PTX types.
   - Target 1 (Native `gfx803`): Lowers PTX -> LLVM 21 `amdgcn-amd-amdhsa` IR -> `-O2` -> verified `EM_AMDGPU` (`0x2a`) ELF64 with `private_segment_fixed_size = 0`, `SCRATCH_EN = 0`, and real GCN `ds_write_b32`/`ds_read_b32`/`s_barrier` for LDS kernels.
   - Target 2 (SAFE Milestone A): Zero-`unsafe` PTX AST -> Khronos SPIR-V 1.5 (`PhysicalStorageBuffer64` + `Int64` + `Workgroup` LDS + structured `OpSelectionMerge`/`OpLoopMerge` CFG) compiler in `crates/amdrive-ptx/src/spirv.rs`.
4. **9 Immutable Real-Hardware Golden References (`artifacts/reference/`, `tools/capture/amd_reference_runner.py`)**:
   - Captured on real RX 590 GME (`oracle_diff = 0` on all 9): `vector_add_i32`, `vector_sub_i32`, `vector_mul_i32`, `vector_add_f32`, `matmul_i32`, `shared_reverse_i32`, `reduce_sum_i32`, `memcpy_d2d`, `memset_d32`.
5. **Milestone A LIVE RX 590 GME CUDA Execution (`amdrive-cuda`, `amdrive-cudart`, `amdrive-cublas`)**:
   - `libamdrive_cuda.so` (41 exported `cu*` symbols incl. `cuModuleLoad`), `libamdrive_cudart.so` (37 exported `cuda*`/`__cuda*` symbols incl. `__cudaRegisterFatBinary`/`__cudaRegisterFunction`), and `libamdrive_cublas.so` (9 exported `cublas*` symbols: `SSCAL`, `SAXPY`, `SDOT`, `SGEMM` NN/NT/TN/TT).
   - **ALL 9 golden workloads achieved STRICT PASS (0 diff bytes)** + `gemm_f32` (`bit_exact=true`), `atomic_sum_i32` (`STRICT PASS`), `rmsnorm_f32` (`NUMERICAL_PASS, max_ulp=2`), standalone `gcc` C-ABI dynamic-link test (`tests/c-abi/cuda_c_e2e.c`, **STRICT PASS**), and `cublasSgemm_v2` 256³ baseline (`25.40 GFLOP/s`).
6. **Phase 4 Offline Linux 7.0 Kernel Driver (`amdrive-kmod` + `kernel/linux/amdrive.ko`)**:
   - Compiles cleanly offline against `/lib/modules/7.0.0-44-generic/build` linking all 5 `#![no_std]` Rust Polaris 10 HAL/PM4 entry points into `amdrive.ko` (`allow_unsafe_bind=0` safety gate, NEVER loaded on host).

## 2. Current Blockers (Honest)

- **Milestone B (`amdrive.ko` live bind & direct raw PM4)**: `BLOCKED` on this single-GPU desktop host (Rule #24). Requires an isolated secondary GPU or VFIO passthrough VM.
- **OpenCL ICD**: `/etc/OpenCL/vendors/` missing (`CL_PLATFORM_NOT_FOUND_KHR`).
- **Ghidra/JDK**: Not installed (`GHIDRA_INSTALL_DIR` unset).
- **External NTFS `/dev/sdc1` (`New Volume`)**: Left untouched after `incident-pm4-001` `$Bitmap` error; requires Windows `chkdsk /f`.

## 3. Recommended Next Steps

1. **LDS-Tiled SGEMM (`16×16` `.shared` tiling) in `amdrive-cublas` + Phase 12 Benchmark**: Measure speedup vs the `25.40 GFLOP/s` naive baseline on RX 590 GME, and add `cublasSgemmStridedBatched` + `cublasGemmEx` needed by `llama.cpp`.
2. **Compressed Fatbinary Decompression (LZ4/ZSTD) & Clang `--cuda-gpu-arch=sm_61` Integration**: Decompress real `nvcc`/`clang` compressed PTX fatbins directly inside `crates/amdrive-cudart/src/fatbin.rs`.
3. **QEMU Guest Kernel Validation (Phase 4B)**: Boot a minimal Linux 7.0 QEMU guest (`qemu-system-x86_64`) to test `insmod amdrive.ko` / `rmmod amdrive` self-checks in full isolation (never touching host `amdgpu`).

## 4. Quick Verification Commands

```sh
cargo run -p amdrive-cli -- test --offline
cargo test -p amdrive-cuda --test live_rx590_differential -- --nocapture --test-threads=1
cargo run -p amdrive-cli -- compare --strict vector_add_i32
cargo run -p amdrive-cli -- compare --numerical vector_add_f32
cargo run -p amdrive-cli -- doctor
cargo run -p amdrive-cli -- info
```
