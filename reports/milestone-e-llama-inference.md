# AMDRIVE Phase III §§8 & 9: `llama.cpp` Integration, Host Toolchain Audit & Standalone Operator Validation (`Milestone E`)

- **Date:** 2026-12-03
- **Target Hardware:** AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, Polaris 10 `gfx803`, 36 active CUs, 8.00 GiB GDDR5) on Ubuntu 26.04.1 LTS (`Linux 7.0.0-44-generic` `x86_64`)
- **AMDRIVE Base Commit:** `f19f7e6` *(Phase III checkpoint; **Phase IV Update `2026-12-06`:** Unmodified prebuilt `llama.cpp 2.83.0` Milestone E reached **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** on RX 590 GME via `150/150` `cuModuleLoadData`, sparse VMM, CUDA Graphs, and `warpSize=32` ABI — see [`llama-phase4-inference.md`](llama-phase4-inference.md))*
- **Audited Upstream `llama.cpp` Commit:** `ggml-org/llama.cpp@ee4671584cbb7da8a281e7ee846c61083fb63f58` (MIT)
- **Backend Track:** Track A — SAFE Milestone A Mesa RADV Vulkan (`26.0.8`, `libvulkan.so.1` `1.4.341.0`) via isolated `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11, libcublasLt.so.11}`
- **Unmodified `llama-cli` Milestone E Status (Historical Phase III `f19f7e6` -> Phase IV `v0.4.0-alpha`):** **`BLOCKED` (Phase III) -> `VULKAN_HARDWARE_PASS` (Phase IV prebuilt `llama.cpp 2.83.0`, see [`llama-phase4-inference.md`](llama-phase4-inference.md); local `nvcc`/`g++-13` source compilation remains absent on host)**
- **CPU Baseline (`llama-completion` / `llama-bench` on `SmolLM2-135M-Instruct-Q4_0.gguf`):** **`BUILD_PASS`** (`OFFLINE_PASS`)
- **Standalone `ggml-cuda`-Style Quantized & Warp-32 Operator Validation (RX 590 GME):** **`VULKAN_HARDWARE_PASS` / `DIFFERENTIAL_PASS`** *(42,951/42,951 elements across 12 stages within tolerance; explicitly separate from unmodified `llama-cli` Milestone E)*

---

## 1. Exhaustive Host Toolchain Probe & Reproducible Build Prerequisites

A read-only audit of `$PATH`, `/usr/local/cuda*`, `/opt`, `/usr/lib/llvm-*`, `/usr/bin/clang*`, `/usr/include/vulkan`, `~/.local`, and `dpkg-query` / `apt-cache policy` was executed via [`tools/run_milestone_e_llama.py`](../tools/run_milestone_e_llama.py).

| Component | Host Status | Exact Path / Details | Required By |
|---|---|---|---|
| `g++` / `gcc` | **Present** (`15.2.0`) | `~/.local/bin/{g++,gcc}` -> `~/.local/usr/bin/x86_64-linux-gnu-g++-15` *(1)* | `llama.cpp` CPU build (`BUILD_PASS`) |
| `cmake` / `ninja` | **Present** (`4.4.5` / `1.13.2`) | `~/.local/bin/{cmake,ninja}` | CMake build system |
| `libvulkan1` + RADV | **Present** (`1.4.341` / `26.0.8`) | `/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so` | Track A runtime execution |
| `libllvm21` / `libclang-cpp21` | **Present** (`21.1.8`) | `/usr/lib/x86_64-linux-gnu/` (shared libs only, no `clang++` binary) | `amdrive-llvm` |
| `emsdk` `clang++` | **Present (No NVPTX)** (`19.0.0git`) | `~/.local/share/catchim-toolchains/emsdk/upstream/bin/clang++` (`wasm32/wasm64/x86/x86-64` only) | Cannot compile CUDA to PTX |
| `nvcc` / `ptxas` / CUDA headers | **MISSING** | `/usr/local/cuda*`, `nvcc`, `ptxas`, `cuda_runtime.h` absent | Unmodified `GGML_CUDA=ON` build |
| `glslc` / `vulkan_core.h` / `SPIRV-Headers` | **MISSING** | `/usr/include/vulkan`, `glslc`, `glslangValidator` absent | Unmodified `GGML_VULKAN=ON` build |

*(1) Note: `~/.local/usr/lib/gcc/x86_64-linux-gnu/15/libgomp.a` is compiled non-PIC (`R_X86_64_TPOFF32`), so `BUILD_SHARED_LIBS=ON` fails linking `libggml-base.so` against OpenMP unless `-DBUILD_SHARED_LIBS=OFF` or `-DGGML_OPENMP=OFF` is passed.*

### Operator Installation & Exact Unmodified `llama.cpp` Build Commands (Ubuntu 26.04 Resolute)

Verified available in Ubuntu 26.04 repositories via `apt-cache policy` (not installed without operator approval):

```sh
# 1. Install missing CUDA-to-PTX and Vulkan build dependencies (requires operator sudo approval)
sudo apt update && sudo apt install -y \
  nvidia-cuda-toolkit g++-13 \
  libvulkan-dev glslc spirv-headers vulkan-tools

# 2. Build unmodified upstream llama.cpp (CUDA targeting Pascal sm_61 PTX without VMM/Graphs/Peer)
cmake -S /tmp/amdrive-llama-e/llama.cpp -B /tmp/amdrive-llama-e/build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-virtual \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
  -DLLAMA_OPENSSL=OFF -DCUDAToolkit_ROOT="$(pwd)/dist"
cmake --build /tmp/amdrive-llama-e/build-cuda --target llama-completion llama-bench -j"$(nproc)"

# 3. Build unmodified upstream llama.cpp (Vulkan baseline)
cmake -S /tmp/amdrive-llama-e/llama.cpp -B /tmp/amdrive-llama-e/build-vulkan -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_VULKAN=ON -DLLAMA_OPENSSL=OFF
cmake --build /tmp/amdrive-llama-e/build-vulkan --target llama-completion llama-bench -j"$(nproc)"

# 4. Run against amdrive's staged dist/lib/ (once PTX parser gaps in §2.2 are closed)
LD_LIBRARY_PATH="$(pwd)/dist/lib" /tmp/amdrive-llama-e/build-cuda/bin/llama-completion \
  -m /tmp/amdrive-llama-e/models/SmolLM2-135M-Instruct-Q4_0.gguf \
  -ngl 99 -n 32 -s 42 --temp 0 --no-conversation --no-display-prompt
```

*(Note: `GGML_CUDA_F16` does not exist in `ggml-org/llama.cpp@ee467158`; `g++-13` is required for `-DCMAKE_CUDA_HOST_COMPILER=g++-13` because NVCC `12.4.131` rejects default host `g++ 15.2.0`.)*

---

## 2. Stage 2 Re-Audit Against Post-Merge `dist/lib/` (`f19f7e6`)

Rebuilding `dist/lib/` from `f19f7e6` (`AMDRIVE_PROFILE=release ./tools/build_cuda_abi_libs.sh`) staged **190 exported symbols** across all 4 standard SONAME libraries with `RUNPATH=$ORIGIN` and `.gnu.version_d` `VERDEF` tag `libcublasLt.so.11`:

### 2.1 Dynamic Symbol Coverage (`Phase II 5331151` vs `Phase III f19f7e6`)

Cross-checked against both the **312** upstream source files in `ggml-org/llama.cpp@ee467158/ggml/src/ggml-cuda/` and the real CUDA 11.8 ELF binary `/home/ngson/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.83.0/libggml-cuda.so` (`nm -D -u`):

| Library (`dist/lib/`) | Total Exports (`f19f7e6`) | `libggml-cuda.so` ELF Coverage (Phase II -> Phase III) | Upstream Source Coverage | Remaining Missing Symbols & Mitigation |
|---|---:|---|---|---|
| `libcuda.so.1` | **90** | `3/11` -> `3/11` (`27.3%`) | `3/11` | `8` `cuMem*` VMM pool APIs (eliminated by `-DGGML_CUDA_NO_VMM=ON`) |
| `libcudart.so.11.0` | **58** | `35/61` -> **`47/61` (`77.0%`)** | `37/56` | `14` ELF missing = `11` CUDA Graphs (`-DGGML_CUDA_GRAPHS=OFF`) + `3` Multi-GPU Peer (`-DGGML_CUDA_NO_PEER_COPY=ON`). **47/47 (`100%`) of all non-Graph, non-Peer ELF imports are covered.** |
| `libcublas.so.11` | **22** | `8/12` -> **`12/12` (`100.0%`)** | `13/14` | `0` ELF missing (`cublasLoggerConfigure` optional debug logging in source only) |
| `libcublasLt.so.11` | **20** | `0/12` -> **`12/12` (`100.0%`)** | `12/12` | `0` missing; `VERDEF libcublasLt.so.11` verified via `readelf -V` |

**Read-Only `dlopen(RTLD_NOW)` Diagnostic on Prebuilt `libggml-cuda.so`:**
Loading `libggml-cuda.so` against `dist/lib/` resolves all `libcudart.so.11.0`, `libcublas.so.11`, and `libcublasLt.so.11` symbols (including `VERDEF` bindings) and stops specifically at `undefined symbol: cuMemCreate`, proving that third-party binaries built with default `GGML_CUDA_NO_VMM=OFF` require either a `-DGGML_CUDA_NO_VMM=ON` source build or implementing the 8 `cuMem*` VMM Driver APIs.

### 2.2 Real NVCC 11.8 `sm_61` PTX 7.8 Compatibility Audit (`150` Fatbinary Containers)

Inspecting all **150** `.nv_fatbin` containers (`7,839` kernels, `3,228,979` PTX instructions, zero `f16x2`/`bf16`/MMA instructions) inside `libggml-cuda.so` after `ptx-warp` landed:

- **Base-Mnemonic Instruction Coverage:** **`3,225,681 / 3,228,979` (`99.90%`)** of individual instruction mnemonics (covering `dp4a.s32.s32` `116,448×`, `shfl.sync.*` `54,660×`, `prmt.b32` `25,486×`, `bfe` `4,794×`, `vote.*` `1,715×`, `popc` `1,541×`, `bar.warp.sync` `792×`, `bfi` `572×`, `clz` `80×`, `brev` `20×`, `exit` `2×`, leaving only `trap` `3,298×`).
- **Live `cuModuleLoadData` Module Pass Rate:** **`0 / 150` containers pass** (`CUDA_ERROR_INVALID_PTX` = `218` on all `150/150`).
- **Exact Root Causes (measured directly via `amdrive-ptx` `parse_ptx` + `lower_kernel_to_spirv`):**
  1. **Primary Parse Blocker (`150 / 150` modules):** Every translation unit emits module-scope initialized lookup tables (e.g. `.global .align 1 .b8 kmask_iq2xs[8] = { ... };`) where `amdrive-ptx` lexer rejects `=`.
  2. **Secondary Blockers (probed by filtering out `.global ... = { ... };` lines -> `36/150` parse, `8/150` full-module SPIR-V pass, `70/299` parsed kernels pass):**
     - `114 / 150` modules declare `.extern .func (.param .b32 func_retval0) vprintf(...)` or `.extern .shared` dynamic shared memory.
     - `27` kernels use vector pack/unpack `mov.b32 %r, {0, %rs4}` / `mov.b64 %rd, {%r1, %r2}`.
     - `7` kernels use unordered float comparisons (`setp.ltu`).
     - NVCC `-O3` produces multi-exit / inverted CFGs rejected by `spirv.rs` (`irreducible branch` on `$L__BB*` labels).
     - Implicit `U32 -> U64` value conversions (`mod_002.ptx`) and kernel parameter blocks exceeding Vulkan's 128-byte minimum `PushConstant` ceiling (`144` bytes in `mod_034.ptx` `im2col_kernel`).

---

## 3. Unmodified Upstream `llama.cpp` CPU Baseline (`SmolLM2-135M-Instruct-Q4_0.gguf`)

- **Model:** `bartowski/SmolLM2-135M-Instruct-GGUF` / `SmolLM2-135M-Instruct-Q4_0.gguf` (`96,356,096` bytes / `91.89 MiB`, SHA-256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`, `D=576`, `H=9`, `Hkv=3`, `Dh=64`, `F=1536`, `30` layers, `rope_freq_base=100000.0`, `rms_eps=1e-5`, stored transiently in `/tmp/amdrive-llama-e/models/`).
- **Binary:** Static CPU build (`-DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_OPENSSL=OFF`) with host `GNU 15.2.0`: `version: 1.1.0-dev (build 1, commit ee46715)`.
- **Deterministic Prompt (`seed=42`, `--temp 0`, `-n 32`, `--no-conversation`):**
  - Prompt: `"<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"`
  - Output: `"The capital of France is Paris. Paris is a city that has been a major cultural, economic, and historical center for centuries. It is the largest city in"`
  - `llama-completion` timing: `load = 215.37 ms`, `prompt eval = 1005.21 tok/s` (16 tokens), `eval = 223.12 tok/s` (31 tokens).
- **`llama-bench` (`-p 64,128 -n 32,64 -r 3`):**
  - `pp64`: **`1515.10 ± 3.08 tok/s`**
  - `pp128`: **`1747.76 ± 51.02 tok/s`**
  - `tg32`: **`231.25 ± 2.57 tok/s`**
  - `tg64`: **`228.21 ± 1.25 tok/s`**

---

## 4. Standalone `ggml-cuda`-Style Operator Differential Validation on RX 590 GME

> [!IMPORTANT]
> The tests in this section validate **standalone `ggml-cuda`-style PTX 7.0 + cuBLAS/cuBLASLt kernels** through `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11, libcublasLt.so.11}` on the live RX 590 GME using **real `SmolLM2-135M-Instruct-Q4_0.gguf` Layer-0 weights** and an independent C `double` (`f64`) CPU reference oracle. This is **`STANDALONE_OPERATOR_VALIDATION`**, NOT unmodified `llama-cli` Milestone E.

All 11 PTX kernels compile cleanly through **both** AMDRIVE's LLVM 21 `gfx803` ELF64 backend and SPIR-V 1.5 RADV backend inside an LZ4-compressed `0xBA55ED50` fatbinary, link simultaneously against all 4 `dist/lib/*.so` libraries in a single process, and execute on pure `DEVICE_LOCAL` VRAM:

| Stage / Kernel (`tools/run_milestone_e_llama.py`) | Features Exercised | Elements | Max Abs Error | Max Rel Error | Mismatches | Status |
|---|---|---:|---:|---:|---:|---|
| `SmolLM2_Q8_0_emb_dequant` (real `token_embd.weight`) | `ld.global.{f16,s8}`, `cvt.f32.f16` | `576` | `0.000e+00` | `0.000e+00` | `0` (`>1e-5`) | **`DIFFERENTIAL_PASS`** |
| `SmolLM2_RMSNorm_Warp32` (real `blk.0.attn_norm`) | `shfl.sync.bfly.b32` + 2-warp Wave64 LDS + `rsqrt` | `576` | `1.490e-08` | `1.558e-07` | `0` (`>1e-4`) | **`DIFFERENTIAL_PASS`** |
| `SmolLM2_Q4_0_DP4A_attn_q` (real `blk.0.attn_q`) | `dp4a.s32.s32` + `%laneid` + 2-warp `shfl.sync.bfly` | `576` | `4.768e-07` | `4.715e-06` | `0` (`>1e-4`) | **`DIFFERENTIAL_PASS`** |
| `SmolLM2_Q4_0_DP4A_attn_k` (real `blk.0.attn_k`) | `dp4a.s32.s32` + `Q4_0 × Q8_1` (`18B` 2B-aligned) | `192` | `2.384e-07` | `8.000e-06` | `0` (`>1e-4`) | **`DIFFERENTIAL_PASS`** |
| `SmolLM2_Q4_0_DP4A_attn_v` (real `blk.0.attn_v`) | `dp4a.s32.s32` + `Q4_0 × Q8_1` (`18B` 2B-aligned) | `192` | `7.451e-09` | `7.042e-06` | `0` (`>1e-4`) | **`DIFFERENTIAL_PASS`** |
| `SmolLM2_RoPE_Q_theta100k` (`pos=7`, `H=9`, `Dh=64`) | `lg2.approx`, `ex2.approx`, `sin/cos.approx` | `576` | `5.066e-07` | `5.992e-06` | `0` (`>2e-4`) | **`DIFFERENTIAL_PASS`** |
| `SmolLM2_Q4_0_attn_out_res` (real `blk.0.attn_output`) | GQA `3:1` ctx + `dp4a.s32.s32` + residual | `576` | `2.980e-08` | `1.073e-05` | `0` (`>1e-4`) | **`DIFFERENTIAL_PASS`** |
| `SmolLM2_RMSNorm2_Warp32` (real `blk.0.ffn_norm`) | Dual-subwarp Wave64 reduction | `576` | `1.192e-07` | `1.086e-05` | `0` (`>1e-4`) | **`DIFFERENTIAL_PASS`** |
| `SmolLM2_SwiGLU_F1536` (real `ffn_{gate,up}` `Q4_0`) | `dp4a.s32.s32` (`M=1536, K=576`) + `ex2` + `rcp` | `1,536` | `4.768e-07` | `2.109e-07` | `0` (`>1e-4`) | **`DIFFERENTIAL_PASS`** |
| `SmolLM2_Layer0_S1_Q4_1_out` (real `blk.0.ffn_down`) | `Q4_1 × Q8_1` `dp4a.s32.s32` + residual (`20B` block) | `576` | `9.537e-07` | `4.315e-04` | `0` (`>1e-4`) | **`DIFFERENTIAL_PASS`** |
| `Q8_0_x_Q8_1_DP4A_odd_M135` (partial Wave64 CTA) | `Q8_0 × Q8_1` `dp4a.s32.s32` + inactive 2nd sub-warp | `135` | `1.907e-06` | `4.825e-05` | `0` (`>1e-4`) | **`DIFFERENTIAL_PASS`** |
| `SmolLM2_Prefill_Layer_S64` (`S=64, D=576, H=9, F=1536`) | `cublasLtMatmul` (`64×64` SGEMM), `cublasGemmStridedBatchedEx`, Warp-32 Causal Softmax, RoPE, RMSNorm | `36,864` | `7.057e-05` | `1.427e-02` | `0` (`>5e-4`) | **`DIFFERENTIAL_PASS`** |

- **Measured RX 590 GME Timings & VRAM (`cudaEventElapsedTime` / `cudaMemGetInfo`):**
  - `Q4_0 × Q8_1` DP4A MMVQ (`M=1536, K=576`): **`0.190 ms`** (`9.32 GOp/s` effective including Vulkan submit overhead)
  - Full `SmolLM2-135M`-dim `S=64` Prefill Transformer Layer: **`18.397 ms`**, **`20.18 MiB`** peak VRAM allocated
  - VRAM cleanup: `free_start = 8192.00 MiB` -> `free_end = 8192.00 MiB` (**0.00 MiB leaked**).

---

## 5. Honest Verdict & Concrete Steps to Unblock Unmodified `llama-cli`

1. **Unmodified `llama-cli` Milestone E remains `BLOCKED`** for two verified reasons:
   - **External Host Toolchain:** Neither `nvcc`/`g++-13` nor `glslc`/`libvulkan-dev`/`spirv-headers` is installed on the host.
   - **PTX Compiler Compatibility (`0/150` NVCC `sm_61` modules compiling today):** Even though `amdrive-ptx` now supports `dp4a`, Warp-32 `shfl`/`vote`/`bar.warp`, and `prmt`/`bfe`/`bfi`/`popc`/`clz`/`brev`/`exit` (`99.90%` of base mnemonics), NVCC `11.8` PTX `7.8` modules in `ggml-cuda` still require:
     1. Parsing/allocating module-scope initialized `.global ... = { ... };` constant LUT tables (`150/150` modules).
     2. Handling `.extern .func vprintf` & `.extern .shared` declarations (`114/150` modules) plus `trap`.
     3. Lowering `{lo, hi}` register-pair pack/unpack `mov.b32`/`mov.b64`, unordered `setp.*u`, implicit `U32 -> U64`, `>128`-byte parameter blocks (via storage buffer fallback), and irreducible CFGs in `spirv.rs` (e.g., via CFG structurizer / `LLVM -> SPIR-V` or Vulkan `SPV_KHR_*`).
2. **All standalone `ggml-cuda` math primitives** (`Q4_0`/`Q4_1`/`Q8_0` DP4A quantized matvec, Warp-32 `RMSNorm`, `RoPE`, Causal Softmax, SwiGLU, `cublasLtMatmul`, `cublasGemmStridedBatchedEx`) are **`VULKAN_HARDWARE_PASS`** on real RX 590 GME hardware through AMDRIVE's staged `dist/lib/` libraries.
