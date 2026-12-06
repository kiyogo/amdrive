# AMDRIVE Phase IV Alpha Release (`v0.4.0-alpha`, Linux `x86_64`)

> **CRITICAL BACKEND & SAFETY DISCLOSURE:**
> - **Track A (Userspace CUDA & cuDNN Compatibility — This Bundle):** Executes live on AMD Radeon RX 590 GME (`gfx803`, GCN 4.0) through **Mesa RADV Vulkan 1.2 Compute + Sparse Binding** on top of the stock Linux kernel `amdgpu` DRM driver.
> - **Track B (Native Rust Kernel Driver — NOT Bundled):** `amdrive.ko` is an offline-verified (`OFFLINE_PASS`) `#![no_std]` kernel module for isolated testbeds only. This Alpha Release **never** bundles, installs, loads, or binds `amdrive.ko`, and **never** replaces your host `amdgpu` display driver (**Milestone B remains `BLOCKED`** on single-GPU hosts).
> - **Strictly Isolated Staging:** Do **NOT** copy libraries from this bundle into `/usr/lib*`, `/lib*`, or `/usr/local/cuda*`. Run applications using `LD_LIBRARY_PATH` or `DT_RUNPATH=$ORIGIN`.
> - **CUDA 11 vs CUDA 12 ABI Honesty:** `libcudart.so.11.0`, `libcublas.so.11`, and `libcublasLt.so.11` are intentionally **NOT** symlinked to `.so.12` due to breaking major-version ABI layout/signature differences documented in [`reports/cuda12-abi-matrix.md`](reports/cuda12-abi-matrix.md). `libcudnn.so.9` implements the authentic cuDNN 9.1 status/descriptor ABI.

---

## 1. Release Scope & Hardware Matrix

| Item | Verified Status | Details |
|---|---|---|
| **Target GPU** | **`VULKAN_HARDWARE_PASS`** *(Track A)* | AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, `gfx803`, Polaris 10 / GCN 4.0, 36 CUs / 2304 SPs, 8.00 GiB GDDR5, 256 MiB BAR2) |
| **Host OS / Kernel** | Verified on Ubuntu `26.04.1 LTS` | Linux `7.0.0-44-generic` `x86_64`, stock `amdgpu` `3.64.0`, Mesa RADV `26.0.8` (`libvulkan.so.1` `1.4.341.0`), `libLLVM.so.21.1` (`21.1.8`) |
| **Driver API** | `libcuda.so.1` (**108** exports) | Real hardware Vulkan sparse VMM (`vkQueueBindSparse`, `2 MiB` granularity, `102=1`), pure `DEVICE_LOCAL` GDDR5 VRAM + cached GTT staging pool, disjoint 16 TiB aperture + BDA reverse lookup, `cuModuleGetGlobal{_v2}`, `StorageBuffer` `>128B` arg ABI, `SpecId=0` dynamic `.shared`, `CU_STREAM_LEGACY`/`PER_THREAD` sentinels, `warpSize=32` ABI (`wavefront_size=64` HAL) |
| **Runtime API** | `libcudart.so.11.0` (**94** exports) | `DT_NEEDED=libcuda.so.1`, exact 728B CUDA 11 `cudaDeviceProp`, Memory Pools (`cudaMemPool*`, `cudaMallocAsync`/`FreeAsync`), CUDA Graphs & Stream Capture (`cudaGraph*`, `cudaStreamBeginCapture`/`EndCapture`), single-GPU peer APIs (`cudaDeviceCanAccessPeer`/`EnablePeerAccess`/`MemcpyPeerAsync`), 2D async, host register |
| **cuBLAS API** | `libcublas.so.11` (**22** exports) | `amdrive_sgemm_regblock_64x64` (`3.30–3.70 TFLOP/s` @ `2048³`), `GemmEx`/`BatchedEx`/`StridedBatchedEx` (FP32/FP16, incl. GPU-written raw BDA pointer arrays), GPU PTX `cublasStrsmBatched`, `SetWorkspace_v2` |
| **cuBLASLt API** | `libcublasLt.so.11` (**20** exports) | `VERDEF libcublasLt.so.11`, `DT_NEEDED=libcuda.so.1` + `libcublas.so.11`, FP32/FP16 `COL`/`ROW` single & strided-batched matmul, `BIAS`/`RELU`/`RELU_BIAS` epilogues |
| **cuDNN API** | `libcudnn.so.9` (**40** exports) | `DT_NEEDED=libcuda.so.1` + `libcublas.so.11`, real GPU PTX + cuBLAS `Conv2d` (`im2col` + `cublasSgemm_v2`), `Activation` (`RELU`/`SIGMOID`/`TANH`/`ELU`/`CLIPPED_RELU`/`IDENTITY`), `Pooling` (`MAX`/`AVG`), `BatchNormInference`, `Softmax`, `NCHW`/`NHWC`, `FP32`/`FP16` |
| **PTX Compiler & Fatbin** | `amdrive-ptx` (`#![forbid(unsafe_code)]`) | Dual target: LLVM 21 `gfx803` ELF64 (`amdrive-llvm`) + SPIR-V 1.5 (`amdrive-cuda`); **`150/150` `PARSE_PASS`**, **`146/146` kernel-bearing (`7,839/7,839` kernels)** `LLVM_IR_PASS` & `SPIRV_PASS` (`0` `OpSwitch` fallbacks via hierarchical CFG structurizer) + **`150/150` live `cuModuleLoadData`**, `.global`/`.const` LUTs, `.extern .shared` + `vprintf` assert paths, `{lo,hi}` pack/unpack, `.f16x2`, unordered `setp.*u`, pure-Rust RFC 8878 ZSTD & LZ4 fatbins |
| **Unmodified `llama.cpp`** | **`VULKAN_HARDWARE_PASS`** *(Prebuilt `2.83.0`)* | Real unmodified `llama-server` (`libggml-cuda.so`) offloads `31/31` layers (`SmolLM2-135M`: `Q4_0` & `f16` `32/32` exact vs CPU & Vulkan, `Q8_0` `32/32` vs Vulkan, `Q4_K_M` coherent `tok0` match, Graphs ON==OFF `0.0` logprob diff) & `33/33` layers (`Qwen3.5-4B-Q4_K_M` `16/16` exact vs CPU) with `0 MiB` VRAM leaked |
| **CLI (`bin/amdrive`)** | **`OFFLINE_PASS`** | `doctor`, `info`, `compare --strict/--numerical`, `test --offline`, `status`, `report` |
| **Native Kernel Module** | **`OFFLINE_PASS` / `BLOCKED`** | Track B `amdrive.ko` (12 Rust symbols, 0 SIMD, 0 GOT, max stack 216 B; lifecycle FSM, BO ownership, timeline syncobj) builds cleanly offline; **NOT included** in this bundle |

Other GCN / Polaris (`gfx803` / `gfx8xx`) GPUs and RDNA/CDNA architectures are **untested** in this release.

---

## 2. Isolated Usage (Zero System Pollution)

Extract the tarball into any user directory (e.g. `~/amdrive-alpha`):

```sh
tar -xzf amdrive-alpha-linux-x86_64.tar.gz
cd amdrive-alpha-linux-x86_64
sha256sum -c MANIFEST.sha256
```

Run diagnostic inspection (read-only):

```sh
./bin/amdrive doctor
./bin/amdrive status
```

Compile and run a C/C++ CUDA + cuDNN application against the isolated bundle:

```sh
gcc -O2 your_app.c \
  -I"$(pwd)/include" \
  -L"$(pwd)/lib" \
  -Wl,-rpath,"$(pwd)/lib" \
  -lcuda -lcudart -lcublas -lcublasLt -lcudnn \
  -o your_app
./your_app
```

Or run a pre-linked CUDA 11.x executable (such as prebuilt `llama.cpp` `libggml-cuda.so`) without installing anything system-wide:

```sh
LD_LIBRARY_PATH="$(pwd)/lib" ./your_cuda_binary
```

---

## 3. Compatibility & PTX Summary

- **CUDA Driver/Runtime/cuBLAS/cuBLASLt/cuDNN Matrix:** See [`reports/cuda-api-matrix.md`](reports/cuda-api-matrix.md), [`reports/vmm-pools-graph-phase4.md`](reports/vmm-pools-graph-phase4.md), [`reports/cudnn-foundation.md`](reports/cudnn-foundation.md), and [`reports/cuda12-abi-matrix.md`](reports/cuda12-abi-matrix.md) (**284** exported symbols across 5 shared libraries sharing ONE process-global `DriverRuntime`).
- **PTX ISA & 150-Module Corpus:** See [`reports/ptx-instruction-matrix.md`](reports/ptx-instruction-matrix.md) and [`reports/ptx-corpus-phase4.md`](reports/ptx-corpus-phase4.md):
  - Hierarchical reducible CFG structurizer (`cfg.rs` + `OpLoopMerge`/`OpSelectionMerge` in `spirv.rs`) eliminates `OpSwitch` divergence across `7,839/7,839` real NVCC `sm_61` kernels.
  - Pure-Rust zero-`unsafe` RFC 8878 ZSTD (`zstd_dec.rs`) and LZ4 fatbin decompression with `sm_61` preference.
  - Virtual 32-lane sub-warp partitioning on Polaris Wave64 (`shfl.sync`/`vote.sync`/`bar.warp.sync`/`activemask`/`%lane*`) and software-emulated `dp4a.{s32,u32}.{s32,u32}` on `gfx803`.
  - **CUDA `warpSize=32` ABI vs GCN `wavefront_size=64` HAL Disclosure:** `cuDeviceGetAttribute(WARP_SIZE)` and `cudaDeviceProp.warpSize` report `32` by default so unmodified NVCC kernels (`WARP_SIZE=32`, `.maxntid 128`) launch with valid grid/block shapes (set `AMDRIVE_REPORT_HW_WAVEFRONT_SIZE=1` for raw hardware width), while `PolarisHal` / `DeviceCapabilities::wavefront_size` honestly reports `64`.

---

## 4. Measured Live RX 590 GME Performance & E2E Highlights

| Workload (`RX 590 GME`) | Measured Result | Report |
|---|---|---|
| `150`-Module `libggml-cuda.so` Corpus (`cuModuleLoadData`) | **`150/150` `PARSE_PASS`**, **`146/146` (`7,839` kernels)** LLVM IR & SPIR-V, **`150/150` live `cuModuleLoadData` PASS** (`0` failed) | [`reports/ptx-corpus-phase4.md`](reports/ptx-corpus-phase4.md) |
| Unmodified `llama-server` `2.83.0` (`SmolLM2-135M`, `-ngl 99 -fa off`) | `Q4_0` & `f16`: **`32/32` exact match** vs CPU & Vulkan (`9.87`/`35.57` pp, `5.55`/`10.47` tg tok/s, `graphs reused=30`, `0 MiB` leak); `Q8_0`: **`32/32` vs Vulkan**; `Q4_K_M`: coherent English; Graphs ON==OFF (`0.0` diff) | [`reports/llama-phase4-inference.md`](reports/llama-phase4-inference.md) |
| Unmodified `llama-server` `2.83.0` (`Qwen3.5-4B-Q4_K_M`, 2.52 GiB) | **`33/33` layers offloaded** (`2,829 MiB` VRAM, `graphs reused=14`), **`16/16` exact token/text match** vs CPU (`4.24` pp / `3.38` tg tok/s) | [`reports/llama-phase4-inference.md`](reports/llama-phase4-inference.md) |
| `libcudnn.so.9` Differential Suite (`Conv2d`, `BN`, `Act`, `Pool`, `Softmax`) | `14/14` Rust operators + `phase4_cudnn_e2e` 5-layer CNN (`n=72`, `max_abs=1.270e-07`, `0` mismatches) & NHWC FP16 (`0` mismatches) | [`reports/cudnn-foundation.md`](reports/cudnn-foundation.md) |
| Sparse Vulkan VMM, MemPools & CUDA Graphs | `2 MiB` `vkQueueBindSparse` multi-chunk VMM (`STRICT PASS`), `cudaMallocAsync` pool reuse, diamond DAG & stream capture (`STRICT PASS`) | [`reports/vmm-pools-graph-phase4.md`](reports/vmm-pools-graph-phase4.md) |
| `2048³` SGEMM (`bench_rx590` / `amdrive-cublas`) & Memory BW | **`3.18–3.70 TFLOP/s`**, `32 MiB` D2H `7.0–9.6 GiB/s`, `128 MiB` D2D `75–78 GiB/s` (`150–157 GiB/s` R+W), odd SGEMM `STRICT PASS` | [`reports/benchmarks-rx590.md`](reports/benchmarks-rx590.md) |
| Unmodified `NVIDIA/cuda-samples@0ec046d5` | `vectorAddDrv` + `matrixMulDrv` **`Result = PASS`** | [`reports/milestone-c-third-party-app.md`](reports/milestone-c-third-party-app.md) |

---

## 5. Building & Packaging From Source

Prerequisites: Rust toolchain pinned by `rust-toolchain.toml`, `libLLVM.so.21.1`, `gcc`, `libvulkan.so.1` + Mesa RADV (`/dev/dri/renderD128`). See [`docs/BUILD_AND_TEST.md`](docs/BUILD_AND_TEST.md).

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./tools/package_alpha_release.sh
```

---

## 6. Known Limitations & Active Blockers (Honest Status)

1. **Milestone B (`amdrive.ko` Live Bind): `BLOCKED`.** Requires an isolated secondary Polaris GPU or VFIO passthrough VM; single display-driving GPU `0000:03:00.0` must stay on stock `amdgpu`.
2. **Milestones G & H (`PyTorch` / `ComfyUI`): `BLOCKED`.** Requires dedicated CUDA 12 ABI cdylibs (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`), secondary CUDA math libraries (`cufft`, `curand`, `cusparse`, `cusolver`, `nvrtc`), backward/grouped cuDNN ops, and Python `torch` wheel validation.
3. **`llama.cpp` Throughput & Scope Limits:** Prebuilt `llama-server` `2.83.0` runs coherently (`-fa off`), while token generation (`3.4–10.5 tok/s`) is slower than native RADV `ggml-vulkan` (`189–223 tok/s`) due to synchronous per-dispatch Vulkan submission/staging overhead; FlashAttention (`-fa on`) and local `nvcc`/`g++-13` source builds remain untested on this host.
4. **Unsupported Runtime/cuDNN Operations (Fail Honestly):**
   - `cudaMallocManaged`, `cudaLaunchCooperativeKernel`, `cudaLaunchKernelExC`, `cudaDeviceEnablePeerAccess` (`cudaErrorPeerAccessUnsupported`), `cudaArray_t` graph copies, and `clusterDim > 1` return explicit unsupported errors.
   - `cudnnConvolutionForward` with `groups > 1`, `INT8`, and `SWISH` return `CUDNN_STATUS_NOT_SUPPORTED*`.
5. **Hardware Clock/Power Safety:** No clocks, voltages, fan curves, or thermal limits are altered.

---

## 7. Licensing & Third-Party Notices

- **Userspace `amdrive` crates & headers:** Licensed under **MIT** (`LICENSE`).
- **Linux kernel C shim (`kernel/linux/amdrive_shim.c`):** Licensed under **GPL-2.0-only** and **excluded** from this userspace Alpha Release bundle.
- **No Proprietary Blobs or Weights:** Zero proprietary AMD firmware, NVIDIA runtime/PTX binaries, or GGUF model weights are redistributed.
- **Upstream References:** See `licenses/NOTICE.md` and [`reference/manifest.toml`](reference/manifest.toml) for all pinned reference repositories, commit SHAs, and licenses.
