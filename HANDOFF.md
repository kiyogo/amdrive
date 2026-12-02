# HANDOFF.md — Phase III Alpha Release Checkpoint (`v0.3.0-alpha`)

Last updated: `2026-12-03`
Active Repository Path: `/home/ngson/source/amdrive` (native `ext4`, synced with `https://github.com/kiyogo/amdrive`, `main` branch).
Latest Verified Gate:
- `cargo fmt --all --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings` + `dynamic-driver` feature checks (`amdrive-cudart`, `amdrive-cublas`, `amdrive-cublaslt`): **PASS (0 warnings)**
- `cargo test --workspace`: **87/87 PASS across 13 crates (0 failed, 0 ignored)**
- Staged isolated standard CUDA ABI libraries (`AMDRIVE_PROFILE=release ./tools/build_cuda_abi_libs.sh` -> `dist/lib/`): **190 exported symbols** (`libcuda.so.1`: 90, `libcudart.so.11.0`: 58, `libcublas.so.11`: 22, `libcublasLt.so.11`: 20 w/ `VERDEF`)
- Alpha Release bundle (`./tools/package_alpha_release.sh` -> `dist/alpha-release/` + `dist/amdrive-alpha-linux-x86_64.tar.gz`): **PASS** (smoke-checked extracted bundle live on RX 590 GME; zero `.ko` or system modifications)
- Live RX 590 GME C-ABI executables: `multi_lib_single_runtime` (**STRICT PASS**), `phase3_rt_blas_lt` (**ALL PASS**), unmodified `NVIDIA/cuda-samples@0ec046d5` `vectorAddDrv` & `matrixMulDrv` (**`Result = PASS`**, `0.360 ms`), `llama_transformer_block` (**`NUMERICAL PASS`**, `max_abs_err = 5.343e-07`, `0/16384` mismatches), `bench_rx590` (`2048³ SGEMM = 3,299.56 GFLOP/s`, `32 MiB` D2H `6.88`/`9.57 GiB/s`, `128 MiB` D2D `75.08 GiB/s` / `150.17 GiB/s` R+W, odd-dim SGEMM **`STRICT PASS`**)
- `python3 tools/run_milestone_e_llama.py`: CPU baseline `BUILD_PASS`, unmodified `llama-cli` Milestone E honestly **`BLOCKED`**, 12-stage `SmolLM2-135M` `STANDALONE_OPERATOR_VALIDATION` **`DIFFERENTIAL_PASS` / `VULKAN_HARDWARE_PASS`** (`42,951/42,951` elements, `0.00 MiB` leaked)
- Track B offline kernel build (`make -C kernel/linux modules && modinfo && make -C kernel/linux clean`): **Linux `7.0.0-44-generic` `amdrive.ko` `OFFLINE_PASS` (10 Rust symbols, 0 SIMD, NEVER loaded on host)**

---

## 1. Completed Phase III Deliverables (Track A vs Track B Strictly Separated)

### Track A — CUDA Application Compatibility (SAFE Milestone A Mesa RADV Vulkan 1.2 Backend)
1. **Pure `DEVICE_LOCAL` VRAM & Cached GTT Staging Pool (`crates/amdrive-cuda`, `reports/memory-optimization-rx590.md`):**
   - `cuMemAlloc_v2` allocates pure unmapped `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` GDDR5 (Heap 0, 7.75 GiB); `StagingPool` manages reusable `HOST_CACHED` GTT staging chunks (up to 64 MiB LRU) + 4 MiB ping-pong streaming + zero-extra-copy direct DMA for `cuMemHostAlloc` + `vkCmdFillBuffer` `MemsetD8/D16/D32`.
   - Eliminated the `0.05 GiB/s` BAR2 WC D2H read cliff (`6.88–9.57 GiB/s`, **>135×**) and boosted VRAM D2D from `2.50–5.53 GiB/s` to **`59.19–82.22 GiB/s` (`118–164 GiB/s` R+W, up to 32.9×)**.
2. **Virtual Warp-32 on Wave64, DP4A & Bit-Ops (`crates/amdrive-ptx`, `crates/amdrive-llvm`, `reverse-engineering/hardware-specifications/warp32-dp4a-spec.md`):**
   - Full dual-target (`spirv.rs` `OpGroupNonUniform{Ballot,Shuffle}` + `llvm_ir.rs` `mbcnt.{lo,hi}`/`ds.bpermute`/`wave.barrier`) lowering of `shfl.sync.{idx,up,down,bfly}.b32` (with `d|p`, clamp/segmask `c`, `.f32`), `vote.sync.{ballot,any,all,uni}` + aliases, `bar.warp.sync`, `activemask.b32`, `%laneid`, `%lanemask_*`, all 4 `dp4a.{s32,u32}.{s32,u32}` variants, `popc`/`clz`/`brev`/`bfe`/`bfi`/`prmt.b32`/`exit`, and `sm_61` fatbin preference.
   - `WARP_SIZE` stays `64`; unimplemented `match.*`/`redux.*`/`%warpid` fail fast with `CUDA_ERROR_INVALID_PTX`.
3. **Runtime Expansion, cuBLAS Batched/TRSM, `libcublasLt.so.11` & `64×64` SGEMM (`reports/sgemm-cublaslt-phase3.md`):**
   - `libcudart.so.11.0` expanded from 45 -> **58** exports (`cudaFuncGetAttributes`/`SetAttribute` w/ 64 KiB LDS ceiling, `cudaHostRegister`/`Unregister`, `cudaMemcpy2DAsync`, `__cudaPushCallConfiguration`/`Pop`, `__cudaRegisterVar`, `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags`, honest `cudaErrorNotSupported` for `cudaMallocManaged`/`cudaLaunchCooperativeKernel`/`cudaLaunchKernelExC`).
   - `libcublas.so.11` expanded from 17 -> **22** exports (`cublasGemmBatchedEx`, `cublasGemmStridedBatchedEx`, `cublasSetWorkspace_v2`, GPU PTX `cublasStrsmBatched`) plus `amdrive_sgemm_regblock_64x64` (`16×16` CTA, `4×4` register tile, `8704 B` bank-padded LDS, `49` VGPRs, `0` spills) reaching **`3,299.56 GFLOP/s`** end-to-end (`bench_rx590`) and **`3,474–3,554 GFLOP/s`** pure GPU dispatch at `2048³` (**~3.0–3.15×** over `16×16`).
   - New `crates/amdrive-cublaslt` (`dist/lib/libcublasLt.so.11`, **20** exports, `VERDEF libcublasLt.so.11`, `DT_NEEDED=libcuda.so.1,libcublas.so.11`) executing GPU matmul + `copy2d` + `BIAS`/`RELU`/`RELU_BIAS` epilogues.
4. **`llama.cpp` Milestone E Audit, CPU Baseline & Standalone Operator Validation (`tools/run_milestone_e_llama.py`, `reports/milestone-e-llama-inference.md`):**
   - Verified `12/12` `libcublas.so.11`, `12/12` `libcublasLt.so.11`, and `47/47` non-Graph/non-Peer `libcudart.so.11.0` imports against prebuilt `libggml-cuda.so`; audited all 150 NVCC `sm_61` PTX 7.8 modules (`99.90%` base-mnemonic coverage, `0/150` `cuModuleLoadData` passes due to `.global = { ... }` LUTs, `.extern vprintf/.shared`, `{lo,hi}` pack/unpack, `setp.ltu`, irreducible CFGs, `>128B` params).
   - Verified CPU baseline (`SmolLM2-135M-Instruct-Q4_0.gguf`) and 12-stage `STANDALONE_OPERATOR_VALIDATION` on RX 590 GME (`42,951/42,951` elements `DIFFERENTIAL_PASS`, `0.00 MiB` leaked).
5. **Isolated Alpha Release Packaging (`tools/package_alpha_release.sh`, `docs/ALPHA_RELEASE.md`):**
   - Stages reproducible `dist/alpha-release/amdrive-alpha-linux-x86_64/` + `.tar.gz` + `.sha256` with `lib/` (4 `.so`s + symlinks), `include/*.h`, `bin/amdrive`, docs/reports/specs, and `licenses/NOTICE.md` (zero `.ko`, zero system touches).

### Track B — Native Rust AMD Driver (`OFFLINE_PASS`; Milestone B `BLOCKED`)
- Added `#![no_std]` `#![forbid(unsafe_code)]` `#![deny(clippy::unwrap_used)]` subsystems `mmio.rs` (`MmioBus`, `MockMmioBus`, `decode_gmc8_fault_status`), `sdma.rs` (`SdmaV3Builder` + `validate_sdma_v3_ib` verified against `torvalds/linux@693c2e04` raw `byte_count` encoding), `gpuvm.rs` (2-level 40-bit `Gmc8GpuVm` + TLB epoch/flush), and `offline_driver_lifecycle.rs` (`reports/track-b-phase3-offline.md`).
- Extended `amdrive-kmod` / `kernel/linux` to **10** `amdrive_rust_*` symbols (`0` XMM/YMM/ZMM, `0` GOT, max stack 152 B, `allow_unsafe_bind=false`, NEVER loaded on host).

---

## 2. Honest Remaining Blockers & Next Phase Priorities (AMDRIVE DEVELOPMENT CONTINUES)

1. **Unblock Unmodified `llama-cli` (`Milestone E`) & `PyTorch` (`Milestones G & H`):**
   - PTX compiler gaps identified by `run_milestone_e_llama.py`: module-scope initialized `.global ... = { ... };` tables, `.extern` declarations (`vprintf`/dynamic `.shared`), `{lo,hi}` register-pair pack/unpack, `setp.*u`, irreducible CFGs in `spirv.rs` (e.g., structurizer / `LLVM -> SPIR-V`), and `>128B` parameter storage-buffer fallback.
   - Driver/Runtime gaps: `cuMem*` VMM (`cuMemCreate`/`Reserve`/`Map`), CUDA Graphs, CUDA 12 SONAMEs, `cudaMallocAsync`, ZSTD fatbinaries (`fatbin.rs`).
   - Host compiler approval (operator decision): `nvidia-cuda-toolkit` + `g++-13`, `libvulkan-dev` + `glslc` + `spirv-headers`.
2. **Track A Multi-Queue Async Concurrency & `fp16` `64×64` GEMM:** Replace global Mutex-serialized queue waits with per-stream Vulkan fences/timelines and add register-blocked FP16 GEMM.
3. **Isolated Secondary Polaris GPU / VFIO VM (`Milestone B`):** Required before ever binding `amdrive.ko` or submitting raw Polaris PM4/SDMA packets (`AGENTS.md` §6).

---

## 3. Verification Commands

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p amdrive-cudart --no-default-features --features dynamic-driver -- -D warnings
cargo clippy -p amdrive-cublas --no-default-features --features dynamic-driver -- -D warnings
cargo clippy -p amdrive-cublaslt --no-default-features --features dynamic-driver -- -D warnings
cargo test --workspace
./tools/package_alpha_release.sh
./dist/multi_lib_single_runtime
./dist/phase3_rt_blas_lt
./dist/llama_transformer_block
./dist/bench_rx590
python3 tools/run_milestone_c_cuda_samples.py
python3 tools/run_milestone_e_llama.py
make -C kernel/linux modules && modinfo kernel/linux/amdrive.ko && make -C kernel/linux clean
cargo run -p amdrive-cli -- doctor
cargo run -p amdrive-cli -- status
```
