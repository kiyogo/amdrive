# HANDOFF.md — Phase II Engineering Checkpoint

Last updated: `2026-12-03`
Active Repository Path: `/home/ngson/source/amdrive` (native `ext4`, synced with `https://github.com/kiyogo/amdrive`, `main` branch).
Latest Verified Gate:
- `cargo fmt --all --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings` + `dynamic-driver` feature checks (`amdrive-cudart`, `amdrive-cublas`): **PASS (0 warnings)**
- `cargo test --workspace`: **68/68 PASS across 12 crates (0 failed, 0 ignored)**
- Staged isolated standard CUDA ABI libraries (`AMDRIVE_PROFILE=release ./tools/build_cuda_abi_libs.sh` -> `dist/lib/`): **152 exported symbols** (`libcuda.so.1`: 90, `libcudart.so.11.0`: 45, `libcublas.so.11`: 17)
- Live RX 590 GME C-ABI executables: `multi_lib_single_runtime` (**STRICT PASS**), unmodified `NVIDIA/cuda-samples@0ec046d5` `vectorAddDrv` & `matrixMulDrv` (**`Result = PASS`**), `llama_transformer_block` (**`NUMERICAL PASS`, `2.817 ms`, `max_abs_err = 5.343e-07`, `0/16384` mismatches**), `bench_rx590` (**`1,102.70 GFLOP/s` @ `2048³`**, odd-dim SGEMM **`STRICT PASS`**)
- Track B offline kernel build (`make -C kernel/linux modules && modinfo && make -C kernel/linux clean`): **Linux `7.0.0-44-generic` `amdrive.ko` `OFFLINE_PASS` (8 Rust symbols, 0 SIMD, NEVER loaded on host)**

---

## 1. Completed Phase II Deliverables (Track A vs Track B Strictly Separated)

### Track A — CUDA Application Compatibility (SAFE Milestone A Mesa RADV Vulkan 1.2 Backend)
1. **Standard CUDA Library ABI (`tools/build_cuda_abi_libs.sh`, `include/*.h`):**
   - Built `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}` with proper `DT_SONAME`, `DT_NEEDED=libcuda.so.1`, `DT_RUNPATH=$ORIGIN`, and `dynamic-driver` feature so all 3 libraries share ONE process-global `DriverRuntime` (`tests/c-abi/multi_lib_single_runtime.c`).
2. **Expanded CUDA Driver, Runtime & cuBLAS APIs (`90 + 45 + 17 = 152` exports):**
   - Driver (`crates/amdrive-cuda`): per-thread context stacks, `cuGetProcAddress`/`_v2`, `cuCtxCreate_v4`, primary context state/flags/reset, pinned GTT zero-copy host memory (`cuMemHostAlloc`/`cuMemHostGetDevicePointer_v2`), stream-validated async transfers/memsets, `cuStreamWaitEvent`/`cuEventQuery`, `cuFuncGetAttribute`, `cuOccupancyMaxActiveBlocksPerMultiprocessor`, `cuOccupancyMaxPotentialBlockSize` backed by real compiled `gfx803` descriptor metadata.
   - Runtime (`crates/amdrive-cudart`): 45 exports incl. `cudaMallocHost`/`cudaHostAlloc`/`cudaHostGetDevicePointer`/`cudaFreeHost`, `cudaDeviceGetAttribute`, `cudaDeviceGetPCIBusId`, `cudaSetDeviceFlags`, `cudaEventCreateWithFlags`.
   - cuBLAS (`crates/amdrive-cublas`): 17 exports incl. 16×16 `.shared` LDS-tiled SGEMM (`1,102.70 GFLOP/s` @ `2048³`, up to **17×** speedup over naive `8×8`), `cublasScopy_v2`, `cublasSnrm2_v2`, `cublasSgemv_v2`, `cublasSgemmBatched`, `cublasSgemmStridedBatched`, `cublasGemmEx` (`FP32->FP32`, `FP16->FP32`, `FP16->FP16`), `cublasSetMathMode`, `cublasGetStatusString`.
3. **Expanded Dual-Target PTX Compiler & Pure-Rust LZ4 Fatbinary Parser (`crates/amdrive-ptx`):**
   - Added predicated non-branch instructions, `.v2`/`.v4` vector loads/stores, native 8/16-bit global memory ops, FP16 (`UnpackHalf2x16`/`PackHalf2x16`), `.local` memory (zero-scratch `addrspace(5)` LLVM promotion + SPIR-V `Function` array), `.func`/`call` non-recursive AST inlining, `nvcc` hex floats & metadata, `mad.wide`, `rcp`/`lg2`/`sin`/`cos`/`not`, `membar`, `%nctaid`.
   - Caught & fixed real SPIR-V bug on live RX 590 Softmax: `GLSL_EXP2` was `28` (`Log`) instead of `29` (`Exp2`), locked with regression test in `live_rx590_ptx_phase2.rs`.
   - Implemented `#![forbid(unsafe_code)]` NVIDIA `0xBA55ED50` fatbinary parser + LZ4 block decompressor (`crates/amdrive-ptx/src/fatbin.rs`).
4. **Milestone C — Unmodified Upstream Third-Party CUDA Applications (`reports/milestone-c-third-party-app.md`):**
   - Compiled and ran **100% unmodified** upstream `NVIDIA/cuda-samples@0ec046d5` `vectorAddDrv.cpp` and `matrixMulDrv.cpp` (`320×640×320`, 4.933 ms) live on RX 590 GME -> both printed **`Result = PASS`**!
5. **Milestones D, E, G, H — ML Framework Audits & End-to-End LLaMA Decoder Layer:**
   - Audited 312 `ggml-cuda` files in `ggml-org/llama.cpp@ee467158` (`reports/llama-cpp-compatibility-gap.md`) and executed a complete 10-stage LLaMA Transformer Decoder Layer (`tests/c-abi/llama_transformer_block.c`) on RX 590 GME (`2.817 ms`, `3.70 MiB`, `max_abs_err = 5.343e-07`, `0/16384` mismatches).
   - Audited 293 files in `pytorch/pytorch@c9eda4ee` (`reports/pytorch-compatibility-gap.md`) and `Comfy-Org/ComfyUI@82994d9c` (`reports/comfyui-compatibility-gap.md`).
6. **Multi-Seed Differential Suite & Live RX 590 Benchmarks (`reports/benchmarks-rx590.md`):**
   - Verified 3 seeds, IEEE-754 edge values, and unaligned lengths `N ∈ {1, 7, 63, 64, 65, 1000, 65537}` in `live_rx590_multiseed_differential.rs`; exposed Polaris `v_mad_f32` vs `v_fma_f32` behavior and the BAR2 WC CPU-read cliff (`0.05 GiB/s` @ 32 MiB vs `9.91 GiB/s` @ 128 MiB cached GTT).

### Track B — Native Rust AMD Driver (Milestone F `OFFLINE_PASS`; Milestone B `BLOCKED`)
- Added 6 `#![no_std]` `#![forbid(unsafe_code)]` Polaris 10 subsystems to `crates/amdrive-polaris/src/`: `ring.rs`, `fence.rs`, `ih.rs`, `ucode.rs`, `scheduler.rs`, `recovery.rs` (30 tests incl. read-only IEEE CRC-32 validation of all 6 system `/lib/firmware/amdgpu/polaris10_*.bin.zst` headers — zero firmware blobs redistributed).
- Exposed 8 `#![no_std]` Rust C-ABI entry points in `amdrive-kmod` / `kernel/linux/amdrive_shim.c`; verified offline Linux 7.0 `amdrive.ko` build with 0 SIMD instructions (`reports/milestone-f-native-driver-offline.md`).

---

## 2. Honest Remaining Blockers & Phase III Priorities

1. **Pure `DEVICE_LOCAL` VRAM + SDMA Staging Ring (Top Track A Performance Win):** Eliminates the 32 MiB BAR2 WC read cliff (`0.05 GiB/s` -> ~10 GiB/s) and unlocks ~200+ GiB/s internal GDDR5 D2D bandwidth.
2. **Wave64-Emulated Warp-32 PTX Lowering + `dp4a` + ZSTD Fatbinaries:** Primary engineering prerequisite to unblock unmodified `llama.cpp` (`Milestone E`) and PyTorch (`Milestone G`), alongside operator installation of `clang++`/`nvcc`/`glslc`/`vulkan-headers`.
3. **Isolated Secondary Polaris GPU / VFIO VM (`Milestone B`):** Required before ever binding `amdrive.ko` or submitting raw Polaris PM4 packets (`AGENTS.md` §6).

---

## 3. Verification Commands

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p amdrive-cudart --no-default-features --features dynamic-driver -- -D warnings
cargo clippy -p amdrive-cublas --no-default-features --features dynamic-driver -- -D warnings
cargo test --workspace
AMDRIVE_PROFILE=release ./tools/build_cuda_abi_libs.sh
./dist/multi_lib_single_runtime
./dist/llama_transformer_block
./dist/bench_rx590
python3 tools/run_milestone_c_cuda_samples.py
make -C kernel/linux modules && modinfo kernel/linux/amdrive.ko && make -C kernel/linux clean
cargo run -p amdrive-cli -- doctor
cargo run -p amdrive-cli -- status
```
