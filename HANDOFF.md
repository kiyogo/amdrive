# HANDOFF.md — Phase IV Alpha Release Checkpoint (`v0.4.0-alpha`)

Last updated: `2026-12-06`
Active Repository Path: `/home/ngson/source/amdrive` (native `ext4`, synced with `https://github.com/kiyogo/amdrive`, `main` branch).
Latest Verified Gate:
- `cargo fmt --all --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings` + all **4** `dynamic-driver` feature checks (`amdrive-cudart`, `amdrive-cublas`, `amdrive-cublaslt`, `amdrive-cudnn`): **PASS (0 warnings)**
- `cargo test --workspace`: **122/122 PASS across 14 crates (0 failed, 0 ignored)**
- Staged isolated CUDA & cuDNN ABI libraries (`AMDRIVE_PROFILE=release ./tools/build_cuda_abi_libs.sh` -> `dist/lib/`): **284 exported symbols** (`libcuda.so.1`: 108, `libcudart.so.11.0`: 94, `libcublas.so.11`: 22, `libcublasLt.so.11`: 20 w/ `VERDEF`, `libcudnn.so.9`: 40)
- Alpha Release bundle (`./tools/package_alpha_release.sh` -> `dist/alpha-release/` + `dist/amdrive-alpha-linux-x86_64.tar.gz`): **PASS** (smoke-checked extracted bundle in `/tmp/amdrive-alpha-smoke/` with `sha256sum -c MANIFEST.sha256`, `./bin/amdrive doctor`, `./bin/amdrive status`; zero `.ko`/`.gguf`/fake `.so.12` symlinks)
- PTX Corpus (`python3 tools/run_ptx_corpus.py`): MIT fixtures **10/10**; read-only host `libggml-cuda.so` **150/150 `PARSE_PASS`**, **146/146 kernel-bearing (`7,839/7,839` kernels)** `LLVM_IR_PASS` & `SPIRV_PASS` (`0` `OpSwitch` fallbacks), **`150/150` live `cuModuleLoadData` PASS** (`live_rx590_phase4_ptx_runtime.rs`)
- Live RX 590 GME Unmodified `llama.cpp 2.83.0` (`python3 tools/run_phase4_llama_e2e.py`): **`VULKAN_HARDWARE_PASS`** (`SmolLM2-135M`: `31/31` offload, `Q4_0` & `f16` `32/32` exact vs CPU & Vulkan, `Q8_0` `32/32` vs Vulkan, `Q4_K_M` coherent, Graphs ON==OFF `0.0` diff, coding `18/18` exact; bonus `Qwen3.5-4B-Q4_K_M` `33/33` offload, `16/16` exact vs CPU; `0.0 MiB` leaked)
- Live RX 590 GME C-ABI executables & CUDA Samples: `multi_lib_single_runtime`, `phase3_rt_blas_lt`, `phase4_cudnn_e2e`, `llama_transformer_block`, `bench_rx590`, and unmodified `NVIDIA/cuda-samples@0ec046d5` (`vectorAddDrv` + `matrixMulDrv`): **ALL PASS**
- Track B offline kernel build (`make -C kernel/linux modules && modinfo && make -C kernel/linux clean`): **Linux `7.0.0-44-generic` `amdrive.ko` `OFFLINE_PASS` (12 Rust symbols, 0 SIMD, 0 GOT, max stack 216 B, NEVER loaded on host)**

---

## 1. Completed Phase IV Deliverables (Track A vs Track B Strictly Separated)

### Track A — Unmodified `llama.cpp`, Sparse VMM, CUDA Graphs, `libcudnn.so.9` & Production PTX (Mesa RADV Vulkan 1.2)
1. **Production PTX Compiler & Pure-Rust ZSTD Fatbin (`crates/amdrive-ptx`, `crates/amdrive-llvm`, `reports/ptx-corpus-phase4.md`):**
   - Hierarchical reducible CFG structurizer (`cfg.rs` + `spirv.rs` `LoopNest`/`ScopeGraph`/`OpLoopMerge`/`OpSelectionMerge`) cutting `OpSwitch` state-machine fallbacks to **`0`** across all `7,839` real `ggml-cuda` kernels (resolving `rms_norm_f32` warp divergence).
   - Initialized `.global`/`.const` LUTs (`PtxGlobal`, `ModuleGlobalLayout`), `.extern .func vprintf` (unused vs assert/trap), `.extern .shared` (`SpecId=0`), `{lo,hi}` pack/unpack, `.f16x2` arithmetic, unordered `setp.*u`, `ArgAbi::StorageBuffer` `>128B` arg buffers, struct `.param` `ptr_suboffsets`, pure-Rust RFC 8878 ZSTD decompressor (`zstd_dec.rs`), and per-kernel `compile_single_ptx_kernel_to_gfx803`.
2. **Hardware Sparse Vulkan VMM, MemPools & CUDA Graphs (`crates/amdrive-cuda`, `crates/amdrive-cudart`, `reports/vmm-pools-graph-phase4.md`):**
   - Real RADV `vkQueueBindSparse` VMM (`2 MiB` granularity, `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED=1`, refcounted handles, holes, aliasing, `PROT_*`), disjoint 16 TiB `GpuMemoryManager` aperture + `bda_index` raw BDA resolution, `cuModuleGetGlobal{_v2}`, `CU_STREAM_LEGACY`/`CU_STREAM_PER_THREAD` sentinels, exact 728B CUDA 11 `cudaDeviceProp`, single-GPU peer APIs, `warpSize=32` CUDA ABI (`wavefront_size=64` HAL), MemPools (`cudaMallocAsync`/`FreeAsync`), and CUDA Graphs + Stream Capture (`cudaGraph*`, `cudaStreamBeginCapture`/`EndCapture`).
3. **Unmodified `llama.cpp` Milestone E E2E (`tools/run_phase4_llama_e2e.py`, `reports/llama-phase4-inference.md`):**
   - Verified prebuilt unmodified `llama.cpp 2.83.0` (`libggml-cuda.so` + `llama-server`) live on RX 590 GME across `SmolLM2-135M` (`Q4_0`, `Q4_K_M`, `Q8_0`, `f16`) and `Qwen3.5-4B-Q4_K_M`, matching CPU/Vulkan outputs with `0 MiB` leaked VRAM.
4. **cuDNN 9 Foundation & CUDA 12 Readiness (`crates/amdrive-cudnn`, `reports/cudnn-foundation.md`, `reports/cuda12-abi-matrix.md`, `reports/pytorch-readiness-phase4.md`):**
   - `dist/lib/libcudnn.so.9` (**40** exports) executing GPU PTX + `cublasSgemm_v2` `Conv2d`, `Activation`, `Pooling`, `BatchNormInference`, `Softmax` (`NCHW`/`NHWC`, `FP32`/`FP16`), plus full CUDA 11 vs 12 ABI differential audit.

### Track B — Native Rust AMD Driver (`OFFLINE_PASS`; Milestone B `BLOCKED`)
- Added `#![no_std]` `#![forbid(unsafe_code)]` `#![deny(clippy::unwrap_used)]` `lifecycle.rs` (`PolarisDeviceController`), `bo.rs` (`BoTable`), `sync.rs` (`SyncTimelineTable`), and `offline_device_bringup_and_sync.rs` (`reports/track-b-phase4-offline.md`, `reverse-engineering/hardware-specifications/polaris10-lifecycle-v4.md`).
- Extended `amdrive-kmod` / `kernel/linux` to **12** `amdrive_rust_*` symbols (`0` SIMD, `0` GOT, max stack 216 B, `allow_unsafe_bind=false`, never loaded on host).

---

## 2. Honest Remaining Blockers & Next Phase Priorities (AMDRIVE DEVELOPMENT CONTINUES)

1. **Unblock PyTorch (`Milestone G`) & ComfyUI (`Milestone H`):**
   - Implement genuine CUDA 12 ABI cdylibs (`libcudart.so.12` w/ `cudaGetDeviceProperties_v2` + 3-arg `cudaGraphInstantiate`, `libcublas.so.12`, `libcublasLt.so.12` w/ `GELU` epilogues) + secondary math libraries (`libcufft`, `libcurand`, `libcusparse`, `libcusolver`, `libnvrtc`) + backward/grouped/Backend cuDNN ops, then validate `torch` & ComfyUI SD 1.5.
2. **Track A Performance & `llama.cpp` Coverage:**
   - Replace synchronous per-dispatch `vkQueueWaitIdle` submission with asynchronous per-stream Vulkan fences/timelines and command batching to lift decode throughput from `~3.4–10.5 tok/s` toward native RADV, and validate FlashAttention (`-fa on`) + local `nvcc` source builds if operator installs `nvidia-cuda-toolkit` + `g++-13`.
3. **Isolated Secondary Polaris GPU / VFIO VM (`Milestone B`):**
   - Required before ever binding `amdrive.ko` or submitting raw Polaris PM4/SDMA packets (`AGENTS.md` §6).

---

## 3. Verification Commands

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p amdrive-cudart --no-default-features --features dynamic-driver -- -D warnings
cargo clippy -p amdrive-cublas --no-default-features --features dynamic-driver -- -D warnings
cargo clippy -p amdrive-cublaslt --no-default-features --features dynamic-driver -- -D warnings
cargo clippy -p amdrive-cudnn --no-default-features --features dynamic-driver -- -D warnings
cargo test --workspace
./tools/package_alpha_release.sh
./dist/multi_lib_single_runtime
./dist/phase3_rt_blas_lt
./dist/phase4_cudnn_e2e
./dist/llama_transformer_block
./dist/bench_rx590
python3 tools/run_milestone_c_cuda_samples.py
python3 tools/run_ptx_corpus.py
python3 tools/run_phase4_llama_e2e.py --mode smoke --verify
make -C kernel/linux modules && modinfo kernel/linux/amdrive.ko && make -C kernel/linux clean
cargo run -p amdrive-cli -- doctor
cargo run -p amdrive-cli -- status
```
