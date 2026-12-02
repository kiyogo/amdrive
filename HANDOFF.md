# HANDOFF.md — Engineering Checkpoint

Last updated: `2026-12-03`
Active Repository Path: `/home/ngson/source/amdrive` (native `ext4`, synced with `https://github.com/kiyogo/amdrive`, `main` branch).
Latest Verified Gate: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace -- --test-threads=1` (**44/44 PASS**, 0 warnings) + `amdrive-cli compare --strict` across all 9 workloads + `--numerical vector_add_f32` (**10/10 PASS**, 0 differing bytes).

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
5. **Milestone A LIVE RX 590 GME CUDA Execution (`amdrive-cuda` & `amdrive-cudart`)**:
   - `libamdrive_cuda.so` (40 exported `cu*` C symbols) & `libamdrive_cudart.so` (28 exported `cuda*` C symbols).
   - **ALL 9 workloads achieved STRICT PASS (0 differing bytes, exact SHA-256 match)** directly on RX 590 GME silicon (`reports/differential-milestone-a.md`), with `vector_add_f32` passing both `STRICT` (`bit_exact=true`) and `NUMERICAL` (`max_ulp=0`), plus multi-kernel VRAM chaining, CUDA streams, hardware 25 MHz GPU timestamp events, cross-context isolation, and negative error handling.

## 2. Current Blockers (Honest)

- **Milestone B (`amdrive.ko` & live raw PM4)**: `BLOCKED` on this single-GPU desktop host (Rule #24). Requires an isolated secondary GPU or VFIO passthrough VM.
- **OpenCL ICD**: `/etc/OpenCL/vendors/` missing (`CL_PLATFORM_NOT_FOUND_KHR`).
- **Ghidra/JDK**: Not installed (`GHIDRA_INSTALL_DIR` unset).
- **External NTFS `/dev/sdc1` (`New Volume`)**: Left untouched after `incident-pm4-001` `$Bitmap` error; requires Windows `chkdsk /f`.

## 3. Recommended Next Steps

1. **Expand `amdrive-ptx` Instruction Coverage**: Add atomics (`atom.global.add`), `div`/`rem`, `cvt` (int<->float, width casts), `selp`, `min`/`max`, `fma.rn.f32`, `sqrt`/`rsqrt`, and `.global` module symbols to both `llvm_ir.rs` and `spirv.rs`.
2. **CUDA Fatbinary / Compiler Integration (`amdrive-cudart`)**: Implement `__cudaRegisterFatBinary` / `__cudaRegisterFunction` PTX extraction and `cuModuleLoad` so unmodified `nvcc -ptx` / `clang --cuda-gpu-arch=sm_61` CUDA C++ binaries run against `libamdrive_cuda.so` + `libamdrive_cudart.so`.
3. **Offline Linux 7.0 `amdrive.ko` Build & QEMU Guest Skeleton (Phase 4)**: Build a minimal `no_std` Rust kernel module against `/lib/modules/7.0.0-44-generic/build` (`CONFIG_RUST=y`) verified strictly inside QEMU (`qemu-system-x86_64`), never bound to the host's primary display GPU.

## 4. Quick Verification Commands

```sh
cargo run -p amdrive-cli -- test --offline
cargo test -p amdrive-cuda --test live_rx590_differential -- --nocapture --test-threads=1
cargo run -p amdrive-cli -- compare --strict vector_add_i32
cargo run -p amdrive-cli -- compare --numerical vector_add_f32
cargo run -p amdrive-cli -- doctor
cargo run -p amdrive-cli -- info
```
