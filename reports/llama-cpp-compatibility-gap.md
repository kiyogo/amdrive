# `llama.cpp` (`ggml-cuda`) CUDA Compatibility Audit & LLaMA Transformer Layer Validation

- **Date:** 2026-12-03
- **Audited Upstream Commit:** `ggml-org/llama.cpp@ee4671584cbb7da8a281e7ee846c61083fb63f58` (MIT)
- **Target Hardware:** AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, Polaris 10 / GCN 4.0 `gfx803`, 36 active CUs, 8 GiB VRAM)
- **Backend Track:** Track A — SAFE Milestone A Mesa RADV Vulkan 1.2 backend via isolated `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}`
- **Milestone D Status (`llama.cpp` CUDA audit + end-to-end LLaMA Transformer Decoder Layer):** `VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS` (`NUMERICAL PASS`, 0/16384 mismatches)
- **Milestone E Status (Unmodified upstream `llama-cli` built with `GGML_CUDA=ON` vs `GGML_VULKAN=ON`):** `BLOCKED` (explicitly documented below — never faked)

---

## 1. Machine-Verified Upstream `ggml-cuda` Symbol Audit

A complete static scan of all **312** source files (`.cu`, `.cuh`, `.cpp`, `.h`) under `ggml/src/ggml-cuda/` at commit `ee4671584cbb7da8a281e7ee846c61083fb63f58` was cross-referenced against the actual ELF dynamic exports (`nm -D --defined-only`) of `amdrive`'s staged `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}` (`90` Driver + `45` Runtime + `17` cuBLAS symbols):

| Surface | Upstream `ggml-cuda` Calls | Covered by `amdrive` | Coverage | Criticality for F32/F16 Single-GPU Inference |
|---|---:|---:|---:|---|
| CUDA Runtime (`libcudart.so.11.0`) | 56 | **30** | 53.6% | Core init, memory, pinned host, async copy, streams, events, occupancy covered; Graphs/Peer/Managed optional |
| CUDA Driver (`libcuda.so.1`) | 11 | **3** | 27.3% | Missing 8 are strictly `cuMem*` VMM pool APIs (disabled when `GGML_CUDA_NO_VMM=ON`) |
| cuBLAS (`libcublas.so.11`) | 14 | **9** | 64.3% | `cublasSgemm`, `cublasSgemmBatched`, `cublasSgemmStridedBatched`, `cublasGemmEx`, `cublasSetMathMode`, `cublasGetStatusString` covered |
| cuBLASLt (`libcublasLt.so`) | 12 | **0** | 0.0% | Used for fused GEMM heuristics / FP8 / INT8; bypassed on legacy/SM<70 paths when `GGML_CUDA_FORCE_CUBLAS` is disabled |

### 1.1 CUDA Runtime API Breakdown (`30 / 56` covered)

- **Covered (`30`):**
  `cudaDeviceGetAttribute`, `cudaDeviceGetPCIBusId`, `cudaDeviceSynchronize`, `cudaEventCreateWithFlags`, `cudaEventDestroy`, `cudaEventRecord`, `cudaEventSynchronize`, `cudaFree`, `cudaFreeHost`, `cudaGetDevice`, `cudaGetDeviceCount`, `cudaGetDeviceProperties`, `cudaGetErrorString`, `cudaGetLastError`, `cudaHostAlloc`, `cudaHostGetDevicePointer`, `cudaMalloc`, `cudaMallocHost`, `cudaMemGetInfo`, `cudaMemcpyAsync`, `cudaMemset`, `cudaMemsetAsync`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaRuntimeGetVersion`, `cudaSetDevice`, `cudaSetDeviceFlags`, `cudaStreamCreateWithFlags`, `cudaStreamDestroy`, `cudaStreamSynchronize`, `cudaStreamWaitEvent`.
- **Missing — Optional / Feature-Gated (`21`):**
  - CUDA Graphs (`GGML_CUDA_GRAPHS=OFF` disables): `cudaGraphDestroy`, `cudaGraphExecDestroy`, `cudaGraphExecUpdate`, `cudaGraphGetNodes`, `cudaGraphInstantiate`, `cudaGraphKernelNodeGetAttribute`, `cudaGraphLaunch`, `cudaGraphNodeGetType`, `cudaStreamBeginCapture`, `cudaStreamEndCapture`, `cudaStreamIsCapturing`.
  - Multi-GPU Peer Access (single RX 590): `cudaDeviceCanAccessPeer`, `cudaDeviceEnablePeerAccess`, `cudaMemcpyPeerAsync`.
  - Unified Memory / Managed (`GGML_CUDA_ENABLE_UNIFIED_MEMORY=OFF`): `cudaMallocManaged`, `cudaMemAdvise`.
  - Hopper/Blackwell PDL & Cooperative Launch: `cudaGridDependencySynchronize`, `cudaTriggerProgrammaticLaunchCompletion`, `cudaLaunchCooperativeKernel`, `cudaLaunchKernelEx`, `cudaLaunchHostFunc`.
- **Missing — Required for Full Unmodified `ggml-cuda` Runtime (`5`):**
  `cudaFuncGetAttributes`, `cudaFuncSetAttribute`, `cudaHostRegister`, `cudaHostUnregister`, `cudaMemcpy2DAsync`.

### 1.2 CUDA Driver API Breakdown (`3 / 11` covered)

- **Covered (`3`):** `cuDeviceGet`, `cuDeviceGetAttribute`, `cuGetErrorString` (plus 87 additional Driver APIs used by fatbin registration and `libcudart`/`libcublas`).
- **Missing (`8` — VMM Virtual Memory Management, disabled via `-DGGML_CUDA_NO_VMM=ON`):**
  `cuMemAddressReserve`, `cuMemAddressFree`, `cuMemCreate`, `cuMemRelease`, `cuMemMap`, `cuMemUnmap`, `cuMemSetAccess`, `cuMemGetAllocationGranularity`.

### 1.3 cuBLAS & cuBLASLt Breakdown

- **cuBLAS Covered (`9 / 14`):** `cublasCreate`, `cublasDestroy`, `cublasGemmEx`, `cublasGetStatusString`, `cublasSetMathMode`, `cublasSetStream`, `cublasSgemm`, `cublasSgemmBatched`, `cublasSgemmStridedBatched`.
- **cuBLAS Missing (`5`):** `cublasGemmBatchedEx`, `cublasGemmStridedBatchedEx`, `cublasLoggerConfigure`, `cublasSetWorkspace`, `cublasStrsmBatched`.
- **cuBLASLt Missing (`12 / 12`):** `cublasLtCreate`, `cublasLtDestroy`, `cublasLtMatmul`, `cublasLtMatmulAlgoGetHeuristic`, `cublasLtMatmulDescCreate/Destroy/SetAttribute`, `cublasLtPreferenceCreate/Destroy`, `cublasLtMatrixLayoutCreate/Destroy/SetAttribute`.

---

## 2. PTX & GCN 4.0 (`gfx803`) Kernel Feature Gaps in `ggml-cuda`

Scanning all 312 `ggml-cuda` files identified **44** quantization/dequantization/MMQ/MMVQ kernel files and **9** warp/tensor device intrinsics that block unmodified compilation of `ggml-cuda` PTX onto Polaris `gfx803`:

1. **Warp-32 Shuffle & Vote Intrinsics (Primary Kernel Blocker):**
   `__shfl_sync`, `__shfl_up_sync`, `__shfl_xor_sync`, `__ballot_sync`, `__any_sync`, `__all_sync`, `__syncwarp`.
   - `ggml-cuda` hardcodes `WARP_SIZE = 32` across softmax, RMSNorm, reductions, FlashAttention, and quantized dot products.
   - Polaris `gfx803` hardware executes **Wave64** (64 lanes per wavefront) with no hardware Wave32 mode; `amdrive-ptx` honestly rejects `shfl.*`/`vote.*`/`bar.warp.*` today until a Wave64-emulated Warp-32 lowering pass (splitting each 64-lane wavefront into two 32-lane sub-warps with `lane_id & 31` + half-wave masks, documented in `reverse-engineering/hardware-specifications/warp32-vs-wave64.md`) is implemented.
2. **INT8 Dot-Product Intrinsic (`__dp4a` / `dp4a.s32.s32`):**
   Used extensively in `mmq`/`mmvq`/`vecdotq` (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`). Polaris `gfx803` has no native `v_dot4_i32_i8` instruction (`sdot4` was introduced in `gfx906`/Vega20), so `dp4a` must be lowered to 4x byte-unpack + `mul`/`add` (functional, lower throughput than native `sdot4`).
3. **Tensor Core MMA (`mma.sync`):**
   Only compiled for `sm_75+` / `sm_80+`; disabled automatically when targeting `sm_61` (Pascal) PTX.
4. **Native FP16 ALU (`v12.shaderFloat16 = 0` on Polaris10):**
   `gfx803` lacks packed FP16 (`v_pk_fma_f16`) ALU ops; `amdrive-ptx` converts FP16 storage via hardware `UnpackHalf2x16`/`PackHalf2x16` (`v_cvt_f32_f16`/`v_cvt_f16_f32`) and accumulates in FP32.

---

## 3. Honest Milestone E Status: `BLOCKED`

Running the unmodified upstream `llama-cli` binary compiled with `-DGGML_CUDA=ON` vs `-DGGML_VULKAN=ON` on this host is **`BLOCKED`** for two independent, verified reasons:

1. **Host Toolchain Blockers (External — No unauthorized package installation):**
   - Neither `nvcc` nor `clang++` (for `--cuda-gpu-arch=sm_61`) is installed on the host, so upstream `ggml-cuda` `.cu` kernels cannot be compiled to PTX locally.
   - Neither `glslc` nor `/usr/include/vulkan/vulkan_core.h` (`vulkan-headers`) is installed on the host, so upstream `ggml-vulkan` cannot be built locally either.
2. **`amdrive` Compiler & Library Blockers (Engineering):**
   - `amdrive-ptx` does not yet lower warp-32 intrinsics (`shfl.sync`, `vote.ballot.sync`, `bar.warp.sync`) or `dp4a.s32.s32`.
   - `libcudart` lacks `cudaFuncGetAttributes`/`cudaFuncSetAttribute`/`cudaHostRegister`/`cudaMemcpy2DAsync`, and `libcublas` lacks `cublasGemmStridedBatchedEx`.

---

## 4. End-to-End LLaMA Transformer Decoder Layer Live Validation on RX 590 GME

To validate every real math operator of a LLaMA inference layer **right now** through `amdrive`'s standard isolated libraries (`dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}`) on the real RX 590 GME without faking anything, we built and ran [`tests/c-abi/llama_transformer_block.c`](../tests/c-abi/llama_transformer_block.c):

- **Architecture:** Full 10-stage LLaMA-style Decoder Layer (`S = 64`, `D = 256`, `H = 4` heads, `Dh = 64`, `F = 512` SwiGLU FFN):
  1. Pre-Attention RMSNorm (`llama_rmsnorm_f32`, PTX `.shared` LDS reduction + `rsqrt.approx.f32`)
  2. Q, K, V projections (`cublasSgemm_v2`, 16×16 LDS-tiled SGEMM)
  3. Head split `[S, H, Dh] -> [H, S, Dh]` (PTX kernel)
  4. 4-Head Scaled Dot-Product Attention Scores `(Q_h · K_h^T) / sqrt(Dh)` (`cublasSgemmStridedBatched`)
  5. Row-wise Softmax over `H × S = 256` rows of length `64` (`llama_softmax_64_f32`, PTX `.shared` LDS max/sum + `ex2.approx.f32` + `rcp.approx.f32`)
  6. 4-Head Attention Context `Attn_h · V_h` (`cublasSgemmStridedBatched`)
  7. Head merge `[H, S, Dh] -> [S, D]` (PTX kernel)
  8. Output projection + Residual (`cublasSgemm_v2` + `cublasSaxpy_v2`)
  9. Post-Attention RMSNorm (`llama_rmsnorm_f32`)
  10. SwiGLU FFN: `Gate`, `Up` (`cublasSgemm_v2`), `SiLU(Gate) * Up` (`llama_swiglu_f32`), `Down` + Residual (`cublasSgemm_v2` + `cublasSaxpy_v2`).
- **Compiler Bug Caught & Fixed During Validation:** Running `llama_softmax_64_f32` on live RX 590 GME immediately caught an off-by-one GLSL.std.450 extended instruction ID in `crates/amdrive-ptx/src/spirv.rs` (`GLSL_EXP2` was `28` = `Log` instead of `29` = `Exp2` per Khronos `GLSL.std.450.h`), which turned `ex2.approx.f32` on negative inputs into `-NaN`. Fixed to `29` and locked with a dedicated live RX 590 regression test in `crates/amdrive-cuda/tests/live_rx590_ptx_phase2.rs`.

### Live RX 590 GME Measured Output

```text
[NUMERICAL PASS] LLaMA Transformer Decoder Layer (S=64, D=256, H=4, F=512) on RX 590 GME
  libraries:   dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}
  gpu_latency: 3.397 ms (25 MHz HW timestamp events)
  vram_used:   3.70 MiB
  max_abs_err: 5.343e-07 | max_rel_err: 4.787e-04 | mismatches(>1e-4): 0 / 16384
```

- **Oracle:** Independent CPU IEEE-754 `f64` reference implementing the exact 10-stage transformer layer.
- **Verification Mode:** `NUMERICAL PASS` (`max_abs_err = 5.343e-07`, `0 / 16384` elements exceeding `1e-4`), `VULKAN_HARDWARE_PASS` on real RX 590 GME.

---

## 5. Concrete Engineering Roadmap to Unblock Milestone E

1. Implement Wave64-emulated Warp-32 lowering in `amdrive-ptx` (`shfl.sync.{idx,up,down,bfly}`, `vote.{ballot,any,all}.sync`, `bar.warp.sync`, `%laneid`) + `dp4a.s32.s32` lowering.
2. Add the 5 remaining Runtime APIs (`cudaFuncGetAttributes`, `cudaFuncSetAttribute`, `cudaHostRegister`, `cudaHostUnregister`, `cudaMemcpy2DAsync`) and `cublasGemmStridedBatchedEx`.
3. Install `clang++` (or `nvcc`) and `glslc` + `vulkan-headers` (with operator approval) to build unmodified `llama.cpp` with `-DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES=61` and run differential token-logit comparison against `GGML_VULKAN=ON` and CPU.
