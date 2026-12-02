# Milestone A Differential Validation Report (AMD Radeon RX 590 GME / `gfx803`)

Date: `2026-12-03`
Target GPU: **AMD Radeon RX 590 GME** (`0000:03:00.0`, PCI `1002:6fdf` rev `0xe7`, Sapphire `1da2:e353`, Polaris 10 / GCN 4.0 `gfx803`, 36 active CUs / 2304 SPs, wavefront 64, 64 KiB LDS/CU, 8 GiB GDDR5)
Host Stack: Ubuntu 26.04.1 LTS, Linux `7.0.0-44-generic`, `amdgpu 3.64.0`, `KFD 1.22`, `Mesa 26.0.8` RADV Vulkan `1.4.335`, `/usr/lib/x86_64-linux-gnu/libLLVM.so.21.1`, `rustc 1.100.0`

## 1. Architectural Transparency: Milestone A vs Milestone B

| Track | Backend Path | Status | Safety & Evidence Notes |
|---|---|---|---|
| **Milestone A — Safe Development Compute Backend** | `PTX -> amdrive-ptx (SPIR-V 1.5 PhysicalStorageBuffer64) -> Mesa RADV Vulkan 1.2 -> Linux amdgpu 3.64.0 -> RX 590 GME 36 CUs` | **HARDWARE_PASS / DIFFERENTIAL_PASS (9/9 STRICT PASS)** | 100% real GPU execution on RX 590 GME silicon with real 64-bit hardware BDA pointers, GPU DMA (`vkCmdCopyBuffer`/`vkCmdFillBuffer`), hardware 25 MHz GPU timestamps, ZERO CPU fallback, ZERO hardcoded outputs, ZERO raw PM4 submitted to display GPU. |
| **Offline Native Polaris 10 Compiler & PM4 Conformance** | `PTX -> amdrive-ptx (LLVM IR) -> libLLVM.so.21.1 (-O2) -> gfx803 ELF64 -> amdrive-codeobject -> amdrive-polaris (Pm4Builder + pm4_validator)` | **UNIT_PASS (7/7 kernels verified offline)** | Every module loaded via `cuModuleLoadData` compiles to native `EM_AMDGPU` (`0x2a`, `gfx803`) ELF64 with `private_segment_fixed_size = 0`, `SCRATCH_EN = 0`, verified `ds_write_b32`/`ds_read_b32`/`s_barrier` for LDS kernels, and validated 32B-aligned PM4 compute IBs. |
| **Milestone B — Native `amdrive.ko` + Direct Raw Polaris PM4 Rings** | Native Rust kernel driver replacing `amdgpu` / direct raw PM4 IB submission | **BLOCKED (Host Display GPU Safety — Rule #24)** | Blocked on this single-GPU desktop host following `reports/incident-pm4-001.md`. Requires an isolated secondary Polaris GPU or VFIO passthrough VM before live hardware bring-up. |

## 2. Differential Parity Matrix (9 Immutable Golden References vs `amdrive-cuda`)

All golden references under `artifacts/reference/<test>/output.bin` were captured independently on the RX 590 GME via `tools/capture/amd_reference_runner.py` (independent SPIR-V 1.0 reference shaders + independent CPU scalar oracle with `cpu_oracle_diff_bytes = 0`). Candidate outputs were executed through `amdrive-cuda` (`cuModuleLoadData` -> `cuModuleGetFunction` -> `cuLaunchKernel` -> `cuCtxSynchronize` -> `cuMemcpyDtoH_v2`) and verified via both Rust integration tests (`crates/amdrive-cuda/tests/live_rx590_differential.rs`) and `amdrive-cli compare`.

| Workload | Elements / Shape | Bytes | Mode | Diff Bytes | Bit-Exact | GPU Hardware Time (25 MHz TS) | Verified Reference & Candidate SHA-256 | Result |
|---|---|---|---|---:|---:|---:|---|---|
| **`vector_add_i32`** (Primary Gate) | 65,536 `i32` | 262,144 | `STRICT` | **0** | `true` | 9,600 ns (9.60 µs) | `bda3f30bc353d1ee0cb75ee22af1a0763ebf848e33c0a26404be99373fbabb33` | **STRICT PASS** |
| `vector_sub_i32` | 65,536 `i32` | 262,144 | `STRICT` | **0** | `true` | 14,080 ns (14.08 µs) | `1121434c35da95a64ad8033edcfb80b95e909004b9f80cf2b6d6eefb608ddc7e` | **STRICT PASS** |
| `vector_mul_i32` | 65,536 `i32` | 262,144 | `STRICT` | **0** | `true` | 9,600 ns (9.60 µs) | `6252d564243f6c09be4f1a9d1d835bdc2f4b3a6873df0fd56b67da92c3e901bb` | **STRICT PASS** |
| `vector_add_f32` | 65,536 `f32` | 262,144 | `STRICT` + `NUMERICAL` | **0** | `true` (max ULP=0, abs=0, rel=0, NaN/Inf/±0 diff=0) | 14,400 ns (14.40 µs) | `f3c6a16f65bff2385d0f1f624e122af4487cdb4eadebc803689f00445b440d12` | **STRICT PASS + NUMERICAL_PASS** |
| `matmul_i32` | 64×64 `i32` (2D grid 8×8, block 8×8) | 16,384 | `STRICT` | **0** | `true` | 69,600 ns (69.60 µs) | `0a89972042cf0404d6d84f5594802d7689b0b4545cc18ea7e770b105158fcee5` | **STRICT PASS** |
| `shared_reverse_i32` | 65,536 `i32` (`.shared` 256B LDS + `bar.sync 0`) | 262,144 | `STRICT` | **0** | `true` | 13,440 ns (13.44 µs) | `cfe910c0a5b37eb3cbcbe1633742b7df858e825dfe24ffd42b60806f090f98d4` | **STRICT PASS** |
| `reduce_sum_i32` | 65,536 -> 1,024 `i32` (`.shared` tree reduction + `bar.sync 0`) | 4,096 | `STRICT` | **0** | `true` | 8,160 ns (8.16 µs) | `efacc69bd690d60d3be4ddb629bb70f3c3d9c325d68fe195953de695d416f314` | **STRICT PASS** |
| `memcpy_d2d` | 65,536 `i32` | 262,144 | `STRICT` | **0** | `true` | GPU DMA (`vkCmdCopyBuffer`) | `92f576470ba33c4a153d505d95a285ee4b7a3ea7ad6471189f4d056386a1f3b3` | **STRICT PASS** |
| `memset_d32` | 65,536 × `0xCAFEBABE` | 262,144 | `STRICT` | **0** | `true` | GPU DMA (`vkCmdFillBuffer`) | `9b8e2abfcf524dec1bf1d202c1c9169d73f7c3682c88beec76d719ae9c9e5b40` | **STRICT PASS** |

## 3. Extended Runtime & Driver Verification

- **Multiple Chained GPU Kernel Launches**: Chained `vector_add_i32(a, b -> tmp)` directly into `vector_mul_i32(tmp, b -> out)` on GPU VRAM with zero host round-trip; all 65,536 output `i32` elements matched `(a[i] + b[i]) * b[i]` bit-for-bit (`0` mismatches).
- **CUDA Streams & Events**: Verified `cuStreamCreate(CU_STREAM_NON_BLOCKING)`, explicit stream launches, `cuStreamSynchronize`, `cuStreamQuery`, `cuEventRecord` (real RX 590 GME `VK_QUERY_TYPE_TIMESTAMP`), and `cuEventElapsedTime` (`0.8088 ms` measured over chained 65,536-element dispatches).
- **Context Isolation**: Verified simultaneous `ctx1` and `ctx2`; `ctx2` is blocked from freeing `ctx1`'s `CUdeviceptr` (`CUDA_ERROR_INVALID_VALUE`), syncing `ctx1`'s `CUstream` (`CUDA_ERROR_INVALID_CONTEXT`), or launching `ctx1`'s `CUfunction` (`CUDA_ERROR_INVALID_CONTEXT`).
- **Negative Error Handling**: Verified `CUDA_ERROR_NO_BINARY_FOR_GPU` on CUBIN/fatbin magic, `CUDA_ERROR_INVALID_PTX` on warp-32 PTX (`%laneid`), `CUDA_ERROR_OUT_OF_MEMORY` on oversized `cuMemAlloc_v2`, `CUDA_ERROR_INVALID_VALUE` on double-free and null kernel parameter arrays.
- **CUDA Runtime API (`amdrive-cudart` / `libamdrive_cudart.so`)**: Verified 37 exported C-ABI symbols (`nm -D`), authentic RX 590 GME `cudaDeviceProp` (`warpSize=64`, `multiProcessorCount=36`, `sharedMemPerBlock=65536`), sticky `cudaGetLastError`/`cudaPeekAtLastError`, NVIDIA fatbinary registration (`__cudaRegisterFatBinary`, `__cudaRegisterFunction`), and end-to-end `cudaMalloc` -> `cudaMemcpy` -> `cudaLaunchKernel(vector_add_i32)` -> `cudaDeviceSynchronize` -> `STRICT PASS (0 diff bytes)`.
- **Extended PTX ISA & ML Kernels (`crates/amdrive-cuda/tests/live_rx590_ml_kernels.rs`)**:
  - `gemm_f32` (64×64×64, `fma.rn.f32`): **NUMERICAL_PASS** (`bit_exact = true`, `max_ulp = 0`, `max_abs = 0.000e0`, GPU = `69,600 ns`).
  - `atomic_sum_i32` (65,536 parallel `atom.global.add.s32`): **STRICT PASS** (`-32768 == -32768`, GPU = `10,400 ns`).
  - `rmsnorm_f32` (256×64 LLM RMSNorm, `.shared` LDS + `cvt` + `div` + `rsqrt`): **NUMERICAL_PASS** (`bit_exact = false`, `max_ulp = 2`, `max_abs = 2.384e-7`, `max_rel = 1.519e-7`, GPU = `11,360 ns`).
- **Standalone C-ABI Dynamic-Link Verification (`tests/c-abi/cuda_c_e2e.c`, `gcc -Wall -Wextra -Werror`)**:
  - Pure C client dynamically linked against `libamdrive_cuda.so` + `libamdrive_cudart.so` (zero Rust code in test binary) passed `cuModuleLoad(vector_add_i32.ptx)` (`262,144 B, diff=0 -> STRICT PASS`) AND authentic `__fatBinC_Wrapper_t` (`0x466243b1` -> `0xba55ed50` -> `FATBIN_KIND_PTX`) `vector_mul_i32.ptx` via `__cudaRegisterFatBinary` + `__cudaRegisterFunction` + `cudaLaunchKernel` (`262,144 B, diff=0 -> STRICT PASS`).
- **Rust cuBLAS Library (`amdrive-cublas` / `libamdrive_cublas.so`, 9 exported C symbols)**:
  - `cublasSscal_v2` + `cublasSaxpy_v2` (16,384 `f32`): **NUMERICAL_PASS (`bit_exact = true`, `max_ulp = 0`)**.
  - `cublasSdot_v2` (16,384 `f32`, `.shared` LDS reduction): **NUMERICAL_PASS (`rel_err = 0.00e0`)**.
  - `cublasSgemm_v2` column-major `NN`, `NT`, `TN`, `TT` (48×64×32): **ALL 4 NUMERICAL_PASS (`bit_exact = true`, `max_ulp = 0`)**.
  - `cublasSgemm_v2` 256×256×256 baseline benchmark (naive untiled PTX): `1,320,960 ns` (`1.321 ms`, `25.40 GFLOP/s`) on RX 590 GME.
- **Offline Linux 7.0 Kernel Module (`amdrive-kmod` + `kernel/linux/amdrive.ko`)**:
  - Built cleanly offline against `/lib/modules/7.0.0-44-generic/build` (`vermagic: 7.0.0-44-generic SMP preempt mod_unload modversions`), linking all 5 `#![no_std]` Rust Polaris 10 HAL & PM4 validator symbols (`amdrive_rust_*`); NEVER loaded on host display GPU (`allow_unsafe_bind=0` safety gate).

## 4. Honest Memory Transfer Path Audit

| API | Physical Execution Path (Milestone A) |
|---|---|
| `cuMemcpyDtoD_v2` / `cudaMemcpy(..., DeviceToDevice)` | **GPU DMA** (`vkCmdCopyBuffer` on RX 590 GME queue) |
| `cuMemsetD32_v2` | **GPU DMA** (`vkCmdFillBuffer` on RX 590 GME queue) |
| `cuMemcpyHtoD_v2` / `cuMemcpyDtoH_v2` / `cuMemsetD8_v2` / `cuMemsetD16_v2` | **Host-coherent mapped GPU VRAM/GTT** (`vkMapMemory` persistent coherent BAR/GTT mapping after `vkQueueWaitIdle` barrier — NOT SDMA DMA ring) |
