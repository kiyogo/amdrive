# AMDRIVE Phase III Alpha Release (`v0.3.0-alpha`, Linux `x86_64`)

> **CRITICAL BACKEND & SAFETY DISCLOSURE:**
> - **Track A (Userspace CUDA Compatibility — This Bundle):** Executes live on AMD Radeon RX 590 GME (`gfx803`, GCN 4.0) through **Mesa RADV Vulkan 1.2** on top of the stock Linux kernel `amdgpu` DRM driver.
> - **Track B (Native Rust Kernel Driver — NOT Bundled):** `amdrive.ko` is an offline-verified (`OFFLINE_PASS`) `#![no_std]` kernel module for isolated testbeds only. This Alpha Release **never** bundles, installs, loads, or binds `amdrive.ko`, and **never** replaces your host `amdgpu` display driver (**Milestone B remains `BLOCKED`** on single-GPU hosts).
> - **Strictly Isolated Staging:** Do **NOT** copy libraries from this bundle into `/usr/lib*`, `/lib*`, or `/usr/local/cuda*`. Run applications using `LD_LIBRARY_PATH` or `DT_RUNPATH=$ORIGIN`.

---

## 1. Release Scope & Hardware Matrix

| Item | Verified Status | Details |
|---|---|---|
| **Target GPU** | **`VULKAN_HARDWARE_PASS`** *(Track A)* | AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, `gfx803`, Polaris 10 / GCN 4.0, 36 CUs / 2304 SPs, 8.00 GiB GDDR5, 256 MiB BAR2) |
| **Host OS / Kernel** | Verified on Ubuntu `26.04.1 LTS` | Linux `7.0.0-44-generic` `x86_64`, stock `amdgpu` `3.64.0`, Mesa RADV `26.0.8` (`libvulkan.so.1` `1.4.341.0`), `libLLVM.so.21.1` (`21.1.8`) |
| **Driver API** | `libcuda.so.1` (**90** exports) | Pure `DEVICE_LOCAL` GDDR5 VRAM + cached GTT staging pool, per-thread context stack, `cuGetProcAddress`, LZ4 `sm_61` fatbin loader, 25 MHz HW timestamps |
| **Runtime API** | `libcudart.so.11.0` (**58** exports) | `DT_NEEDED=libcuda.so.1`, `cudaFuncGetAttributes`/`SetAttribute`, `cudaHostRegister`/`Unregister`, `cudaMemcpy2DAsync`, `__cudaPushCallConfiguration`, `__cudaRegisterVar` |
| **cuBLAS API** | `libcublas.so.11` (**22** exports) | `amdrive_sgemm_regblock_64x64` (**3.30–3.54 TFLOP/s** @ `2048³`), `GemmEx`/`BatchedEx`/`StridedBatchedEx` (FP32/FP16), GPU PTX `cublasStrsmBatched`, `SetWorkspace_v2` |
| **cuBLASLt API** | `libcublasLt.so.11` (**20** exports) | `VERDEF libcublasLt.so.11`, `DT_NEEDED=libcuda.so.1` + `libcublas.so.11`, FP32/FP16 `COL`/`ROW` single & strided-batched matmul, `BIAS`/`RELU`/`RELU_BIAS` epilogues |
| **PTX Compiler** | `amdrive-ptx` (`#![forbid(unsafe_code)]`) | Dual target: LLVM 21 `gfx803` ELF64 (`amdrive-llvm`) + SPIR-V 1.5 (`amdrive-cuda`); Warp-32 on Wave64 (`shfl.sync`/`vote.sync`/`bar.warp.sync`), all 4 `dp4a`, bit-ops |
| **CLI (`bin/amdrive`)** | **`OFFLINE_PASS`** | `doctor`, `info`, `compare --strict/--numerical`, `test --offline`, `status`, `report` |
| **Native Kernel Module** | **`OFFLINE_PASS` / `BLOCKED`** | Track B `amdrive.ko` (10 Rust symbols, 0 SIMD, MMIO/SDMA v3.0/GPUVM) builds cleanly offline; **NOT included** in this bundle |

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
./bin/amdrive info
```

Compile and run a C/C++ CUDA application against the isolated bundle:

```sh
gcc -O2 your_app.c \
  -I"$(pwd)/include" \
  -L"$(pwd)/lib" \
  -Wl,-rpath,"$(pwd)/lib" \
  -lcuda -lcudart -lcublas -lcublasLt \
  -o your_app
./your_app
```

Or run a pre-linked CUDA 11.x executable without installing anything system-wide:

```sh
LD_LIBRARY_PATH="$(pwd)/lib" ./your_cuda_binary
```

---

## 3. Compatibility & PTX Support Summary

- **CUDA C/C++ ABI Matrix:** See [`reports/cuda-api-matrix.md`](reports/cuda-api-matrix.md) (**190** exported symbols across 4 shared libraries sharing ONE process-global `DriverRuntime`).
- **PTX ISA Matrix:** See [`reports/ptx-instruction-matrix.md`](reports/ptx-instruction-matrix.md) and [`reverse-engineering/hardware-specifications/warp32-dp4a-spec.md`](reverse-engineering/hardware-specifications/warp32-dp4a-spec.md):
  - Virtual 32-lane sub-warp partitioning on Polaris Wave64 (zero lane `0..31` / `32..63` cross-contamination, no workgroup-barrier deadlock).
  - Software-emulated `dp4a.{s32,u32}.{s32,u32}` (exact `i8`/`u8` extension and 32-bit wrapping accumulate on `gfx803`).
  - Bit/byte ops (`popc`, `clz`, `brev`, `bfe`, `bfi`, `prmt.b32`, `exit`) and multi-arch `sm_61` fatbinary selection.
  - Unsupported warp collectives (`match.any.sync`, `match.all.sync`, `redux.sync`, `%warpid`) and unsupported PTX directives/opcodes fail fast with `CUDA_ERROR_INVALID_PTX`.

---

## 4. Measured Live RX 590 GME Performance Highlights

Full benchmark methodology and raw tables are included in [`reports/memory-optimization-rx590.md`](reports/memory-optimization-rx590.md), [`reports/sgemm-cublaslt-phase3.md`](reports/sgemm-cublaslt-phase3.md), [`reports/benchmarks-rx590.md`](reports/benchmarks-rx590.md), and [`reports/milestone-e-llama-inference.md`](reports/milestone-e-llama-inference.md):

| Benchmark (`RX 590 GME`, Median of 5 Runs) | Phase II Baseline (`5331151`) | Phase III Alpha (`fb2a175`+) | Improvement |
|---|---:|---:|---:|
| `32 MiB` Pageable D2H (`bench_rx590`) | `0.05 GiB/s` *(BAR2 WC cliff)* | **`6.88–7.54 GiB/s`** *(VRAM -> cached GTT)* | **`>137×`** |
| `32 MiB` Pinned D2H (`bench_rx590`) | `0.07 GiB/s` *(BAR2 WC cliff)* | **`9.43–9.57 GiB/s`** *(direct DMA)* | **`>134×`** |
| `32 MiB` VRAM D2D (`bench_rx590`) | `5.53 GiB/s` (`11.06` R+W) | **`59.19 GiB/s` (`118.37 GiB/s` R+W)** | **`10.7×`** |
| `128 MiB` VRAM D2D (`bench_rx590`) | `2.61 GiB/s` (`5.21` R+W) | **`75.08 GiB/s` (`150.17 GiB/s` R+W)** | **`28.8×`** |
| `256 MiB` VRAM D2D (`live_rx590_memory_opt`) | `2.50 GiB/s` (`5.01` R+W) | **`82.22 GiB/s` (`164.44 GiB/s` R+W)** | **`32.9×`** |
| `2048³` SGEMM End-to-End (`bench_rx590`) | `1,101.96 GFLOP/s` (`15.590 ms`) | **`3,299.56 GFLOP/s` (`5.207 ms`)** | **`3.0×`** |
| `2048³` SGEMM Pure GPU (`amdrive-cublas` / `lt`) | `1,124.14 GFLOP/s` | **`3,474.22` / `3,492.41–3,554.14 GFLOP/s`** | **`3.1×`** |
| Unmodified `NVIDIA/cuda-samples@0ec046d5` | `vectorAddDrv` + `matrixMulDrv` `PASS` | `vectorAddDrv` + `matrixMulDrv` **`PASS` (`0.360 ms`)** | Verified |
| Standalone `ggml-cuda`-Style Ops (`SmolLM2-135M`) | Not implemented | **12/12 stages `DIFFERENTIAL_PASS` (`0.00 MiB` leaked)** | New in Phase III |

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
2. **Milestone E (`llama.cpp` Unmodified `llama-cli`): `BLOCKED`.**
   - Host lacks CUDA/Vulkan shader compilers (`nvidia-cuda-toolkit` + `g++-13`, `libvulkan-dev` + `glslc` + `spirv-headers`).
   - `0/150` real NVCC 11.8 `sm_61` PTX 7.8 containers from prebuilt `libggml-cuda.so` load cleanly today (`CUDA_ERROR_INVALID_PTX`) because `amdrive-ptx` does not yet lower module-scope initialized `.global ... = { ... }` LUTs (`150/150`), `.extern vprintf`/`.shared` (`114/150`), `{lo,hi}` pack/unpack `mov.b64`, unordered `setp.*u`, irreducible CFGs in `spirv.rs`, or `>128`-byte parameter blocks.
3. **Milestones G & H (`PyTorch` / `ComfyUI`): `BLOCKED`.** Requires CUDA 12 SONAMEs, `cuMemCreate` VMM, `cudaMallocAsync`, ZSTD fatbinaries, `libcudnn`, and missing PTX features above.
4. **Unsupported Runtime/BLAS Operations (Fail Honestly):**
   - `cudaMallocManaged`, `cudaLaunchCooperativeKernel`, `cudaLaunchKernelExC` return `cudaErrorNotSupported`.
   - `cudaHostRegister` rejects `cudaHostRegisterMapped` cleanly; does not fake device addresses for arbitrary `malloc` ranges.
   - `cuMemCreate`/`cuMemMap` VMM, CUDA Graphs, Multi-GPU Peer, INT8/BF16/FP64 GEMM, `COL32`, and `GELU_AUX` epilogues return explicit unsupported errors (`returnedAlgoCount = 0`).
5. **Small-Matrix Latency:** `amdrive_sgemm_regblock_64x64` maximizes large-GEMM throughput (`3.3–3.5 TFLOP/s` @ `2048³`), while very small `M <= 64` workloads (e.g., `S=64` `llama_transformer_block`) launch fewer workgroups per dispatch (`11.89 ms` vs `3.56 ms` with `16×16` tiles).
6. **Hardware Clock/Power Safety:** No clocks, voltages, fan curves, or thermal limits are altered.

---

## 7. Licensing & Third-Party Notices

- **Userspace `amdrive` crates & headers:** Licensed under **MIT** (`LICENSE`).
- **Linux kernel C shim (`kernel/linux/amdrive_shim.c`):** Licensed under **GPL-2.0-only** and **excluded** from this userspace Alpha Release bundle.
- **No Proprietary Blobs:** Zero proprietary AMD firmware or NVIDIA runtime/PTX binaries are redistributed. Linux kernel firmware remains under host `/lib/firmware/amdgpu/` (`linux-firmware`).
- **Upstream References:** See `licenses/NOTICE.md` and [`reference/manifest.toml`](reference/manifest.toml) for all 16 pinned reference repositories, commit SHAs, and licenses.
