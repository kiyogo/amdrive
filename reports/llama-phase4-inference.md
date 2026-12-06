# AMDRIVE Phase IV §§15–18: Unmodified `llama.cpp` Real Multi-Backend Inference Report

**Status:** `HARDWARE_PASS` (Real unmodified `llama.cpp` 2.83.0 `libggml-cuda.so` + `llama-server` executes end-to-end on AMD Radeon RX 590 GME `gfx803` through `amdrive`)
**Verified Commit (`main`):** `8aa8565` (branch `phase4/llama-e2e`)
**Hardware Target:** AMD Radeon RX 590 GME (`Polaris 20`, `gfx803`, PCI `0000:03:00.0`, 36 CUs, 8,192 MiB VRAM, Mesa RADV `26.0.8`, Linux x86_64)
**Harness Script:** [`tools/run_phase4_llama_e2e.py`](../tools/run_phase4_llama_e2e.py)

---

## 1. Executive Summary & Strict Honesty Statement

- **Zero `llama.cpp` modifications & zero CPU fallback:** All CUDA runs executed the **unmodified prebuilt upstream `llama.cpp` `2.83.0`** (`commit 33aeb17`) binary and `libggml-cuda.so` from `/home/ngson/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.83.0/` dynamically linked against `amdrive`'s staged release libraries (`dist/lib/{libcuda.so.1,libcudart.so.11.0,libcublas.so.11,libcublasLt.so.11,libcudnn.so.9}`, 284 exported symbols), with **zero `LD_PRELOAD` shims** and `-ngl 99` offloading **`31/31` layers** (`SmolLM2-135M-Instruct`) and **`33/33` layers** (`Qwen3.5-4B-Q4_K_M`).
- **150-Module Fatbin Gate:** All **`150/150`** `.nv_fatbin` PTX containers embedded in `libggml-cuda.so` (`7,839` device kernels) loaded via `cuModuleLoadData` on `RX 590 GME` in **`33.78s`** with **`0` failures**.
- **3-Backend Differential Parity (`SmolLM2-135M-Instruct`, 4 quantizations):**
  - **`Q4_0`:** **32/32 exact token & text match** against both CPU and Mesa RADV Vulkan (`tok0_lp_diff = 0.001814` vs CPU, `0.002918` vs Vulkan; `5/5` top-5 token overlap).
  - **`f16`:** **32/32 exact token & text match** against both CPU and Vulkan (`tok0_lp_diff = 0.000047` vs CPU, `max_prefix_lp_diff = 0.002337`; `5/5` top-5 overlap).
  - **`Q8_0`:** **32/32 exact token & text match** against Vulkan (`tok0_lp_diff = 0.004256`; `5/5` top-5 overlap) and `20/32` prefix match against CPU (`tok0_lp_diff = 0.018375`).
  - **`Q4_K_M`:** Coherent English completion matching `tok0` (`'The'`, `tok0_lp_diff = 0.001161` vs CPU, `0.001253` vs Vulkan; `5/5` top-5 overlap; `11/32` prefix match vs Vulkan).
- **CUDA Graphs ON vs OFF (`Q4_0`):** `GGML_CUDA_DISABLE_GRAPHS=1` vs default CUDA Graphs enabled (`graphs reused = 30`) produced **32/32 exact token & text match with `0.0` logprob delta** across all 32 tokens.
- **Multi-Prompt Coding/Reasoning (`Q4_0`, `n_predict=48`):** Python `add(a, b)` prompt produced **18/18 exact token & text match** across CPU, Vulkan, and CUDA-on-amdrive (`5/5` top-5 overlap).
- **Bonus 4B Hybrid Model (`Qwen3.5-4B-Q4_K_M`, 2.52 GiB GGUF):** Offloaded **`33/33` layers** (`2,829.26 MiB` total device VRAM: `2,571.63` model + `8.00` KV + `201.00` RS + `48.63` compute; `graphs reused = 14`), matching CPU **16/16 tokens** (`'<think>\nThinking Process:\n\n1.  **Analyze the Request:** The'`, `lp0 = -6.20e-6` vs CPU `-4.41e-6`).
- **Zero VRAM Leak:** `cuMemGetInfo_v2` reported `(8192.0, 8192.0) MiB` before and `(8192.0, 8192.0) MiB` after the full 12-run + extra-checks verification suite.

---

## 2. §15 Host Toolchain & Prebuilt Upstream Artifact Inventory

| Component | Status | Observed Details |
| --- | --- | --- |
| `nvcc` / CUDA Toolkit | Absent (`false`) | Not installed on host; not required for prebuilt `.nv_fatbin` execution |
| `g++-13` | Absent (`false`) | Host has `g++ 15.2.0` (`/home/ngson/.local/bin/g++`), `gcc 15.2.0` |
| `cmake` / `ninja` | Present (`true`) | `cmake 4.4.5`, `ninja 1.13.2` |
| `libvulkan-dev` / `glslc` / `spirv-headers` | Absent (`false`) | Runtime Mesa RADV ICD `libvulkan1 1.4.341` / Mesa `26.0.8` present |
| Prebuilt `llama.cpp` `2.83.0` (`33aeb17`) | Present (`true`) | CPU (`avx2`), Vulkan (`vulkan-avx2`), CUDA 11.8 (`nvidia-cuda-avx2`) under `/home/ngson/.lmstudio/extensions/backends/` |
| `amdrive` staged `dist/lib/` | Built (`release`) | `libcuda.so.1` (108 exports), `libcudart.so.11.0` (94), `libcublas.so.11` (22), `libcublasLt.so.11` (20), `libcudnn.so.9` (40) |
| `libggml-cuda.so` `RTLD_NOW` load | `PASS` (`true`) | Loaded cleanly against `dist/lib/` with zero missing symbols |

---

## 3. §16 Automated Repair Loop History (`#1`–`#7`)

Every discrepancy encountered when bringing up unmodified `libggml-cuda.so` + `llama-server` was isolated to a minimal reproducer, fixed in Rust, verified via workspace/live gates, and merged to `main`:

1. **Loop #1 (`0be9282`):** Fixed `VkPhysicalDeviceProperties` / `VkPhysicalDeviceIDProperties` FFI struct layout (`824` bytes, `align(8)`) preventing stack corruption in `vulkan_dev_backend.rs` during `--list-devices`.
2. **Loop #2 (`6953061`):** Added `cudaDevAttrCooperativeLaunch = 95`, peer-access query stubs (`cudaDeviceCanAccessPeer`, etc.), and matched `728`-byte `cudaDeviceProp` ABI layout.
3. **Loop #3 (`efa03f9`):** Handled `CU_STREAM_LEGACY = 0x1` and `CU_STREAM_PER_THREAD = 0x2` sentinel stream handles in `cuStreamSynchronize` / `cuStreamQuery` / `cuLaunchKernel`.
4. **Loop #4 (`f4c9587`):** Switched `cuModuleGetFunction` + `cuLaunchKernel` compilation to lazy per-kernel PTX->SPIR-V (`compile_single_ptx_kernel_to_gfx803`), cutting `llama-server` startup from `>180s` timeout to `~5–8s`.
5. **Loop #5A (`98cf492`, merged `c2fd1ce`):** Replaced flat `lower_cfg_state_machine` fallback on reducible NVCC CFGs (`rms_norm_f32` early-exit + diamond + `bar.sync`/`shfl.sync`) with hierarchical dominator/post-dominator CFG structurization (`OpSelectionMerge`/`OpLoopMerge`, `0` `OpSwitch` state-machines across `7,839` kernels).
6. **Loop #5B (`c5d485f`, merged `e6067d0`):** Moved `GpuMemoryManager` aperture from `0x0001_0000_0000` (which collided with RADV `vkGetBufferDeviceAddress` range) to `0x1000_0000_0000` (16 TiB, disjoint from VMM `1 TiB..16 TiB`) and added `bda_index` + VMM BDA fallback for GPU-written `set_tensor_ptrs` arrays passed into `cublasGemmBatchedEx` during multi-token prefill.
7. **Loop #6 (`a9bbf7d`, merged `02ffccc`):** Added `SpirvParamField::ptr_suboffsets` scanning `ld.param.{u64,s64,b64}` on aggregate `.align 8 .b8 param[80]` structs (`ggml_cuda_mm_fusion_args_device` across `3,028` kernels), translated embedded pointers inside `cuLaunchKernel`, and fixed `cuFuncGetParamInfo` aggregate byte sizing for CUDA Graph capture.
8. **Loop #7 (`bf9236e`, merged `8aa8565`):** Updated `CU_DEVICE_ATTRIBUTE_WARP_SIZE` / `cudaDeviceProp.warpSize` to report CUDA ABI virtual `32` (matching `amdrive-ptx`'s Warp-32 execution model and unmodified NVCC kernels' hardcoded `WARP_SIZE=32` / `tmp_shared[1536]` / `.maxntid 128`, eliminating `blk=(64,4,1)` launches on `.maxntid 128` quantized GEMV/GEMM kernels) while keeping physical `DeviceCaps::wavefront_size == 64` honest at the HAL layer.

---

## 4. §17–18 Multi-Backend Benchmark & Parity Matrix (`SmolLM2-135M-Instruct`)

**Models (under `/tmp/amdrive-llama-p4/models/`, never committed):**
- `SmolLM2-135M-Instruct-Q4_0.gguf` (`sha256: bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`)
- `SmolLM2-135M-Instruct-Q4_K_M.gguf` (`sha256: 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`)
- `SmolLM2-135M-Instruct-Q8_0.gguf` (`sha256: 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`)
- `SmolLM2-135M-Instruct-f16.gguf` (`sha256: f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57`)

**Prompt:** `<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n` (`seed=42`, `temperature=0.0`, `n_predict=32`, `-c 512 -fa off --no-warmup`, `-ngl 99` on Vulkan & CUDA).

### 4.1 Per-Backend Performance, Offload & VRAM

| Quant | Backend | Offload | Load (ms) | Warm TTFT (ms) | Prompt (tok/s) | Decode (tok/s) | Device VRAM (MiB) | Graphs Reused |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_0` | CPU (`avx2`) | `0` (`None`) | 516.19 | 21.69 | 614.63 | 149.09 | 0.00 | 30 |
| `Q4_0` | Vulkan (`RADV`) | `31/31` | 755.78 | 30.50 | 561.76 | 197.27 | 112.44 | 30 |
| `Q4_0` | **CUDA (`amdrive`)** | **`31/31`** | 8,289.82 | 868.67 | 9.87 | 5.55 | 113.61 | 30 |
| `Q4_K_M` | CPU (`avx2`) | `0` (`None`) | 503.56 | 34.09 | 299.77 | 127.69 | 0.00 | 30 |
| `Q4_K_M` | Vulkan (`RADV`) | `31/31` | 504.14 | 33.05 | 503.89 | 190.76 | 125.38 | 30 |
| `Q4_K_M` | **CUDA (`amdrive`)** | **`31/31`** | 8,297.09 | 486.35 | 6.55 | 6.14 | 126.56 | 30 |
| `Q8_0` | CPU (`avx2`) | `0` (`None`) | 506.71 | 34.68 | 437.45 | 105.60 | 0.00 | 30 |
| `Q8_0` | Vulkan (`RADV`) | `31/31` | 503.81 | 30.74 | 701.23 | 195.41 | 162.91 | 30 |
| `Q8_0` | **CUDA (`amdrive`)** | **`31/31`** | 7,789.36 | 508.09 | 19.09 | 6.20 | 164.12 | 30 |
| `f16` | CPU (`avx2`) | `0` (`None`) | 503.90 | 26.77 | 545.91 | 56.30 | 0.00 | 30 |
| `f16` | Vulkan (`RADV`) | `31/31` | 755.29 | 28.53 | 771.20 | 203.49 | 283.14 | 30 |
| `f16` | **CUDA (`amdrive`)** | **`31/31`** | 5,277.95 | 601.65 | 35.57 | 10.47 | 284.26 | 30 |

### 4.2 Differential Output & Logit Parity (`NUMERICAL MODE`)

| Quant | Comparison | Exact Text Match | Token Prefix | `tok0` Logprob Abs Diff | `tok0` Top-5 Overlap | Top-5 Max Logprob Diff | Prefix Max Logprob Diff |
| --- | --- | --- | --- | ---: | --- | ---: | ---: |
| `Q4_0` | `CUDA vs CPU` | **`true`** | **`32/32`** | `0.001814` | `5/5` | `0.265365` | `0.070585` |
| `Q4_0` | `CUDA vs Vulkan` | **`true`** | **`32/32`** | `0.002918` | `5/5` | `0.088581` | `0.077563` |
| `Q4_K_M` | `CUDA vs CPU` | `false` | `9/32` | `0.001161` | `5/5` | `0.306619` | `0.020746` |
| `Q4_K_M` | `CUDA vs Vulkan` | `false` | `11/32` | `0.001253` | `5/5` | `0.097692` | `0.059775` |
| `Q8_0` | `CUDA vs CPU` | `false` | `20/32` | `0.018375` | `5/5` | `0.348558` | `0.070445` |
| `Q8_0` | `CUDA vs Vulkan` | **`true`** | **`32/32`** | `0.004256` | `5/5` | `0.174861` | `0.053386` |
| `f16` | `CUDA vs CPU` | **`true`** | **`32/32`** | `0.000047` | `5/5` | `0.002445` | `0.002337` |
| `f16` | `CUDA vs Vulkan` | **`true`** | **`32/32`** | `0.000120` | `5/5` | `0.002184` | `0.002550` |

*Note on `Q4_K_M` prefix divergence at token 12:* Even between upstream `Vulkan` and `CPU`, `Q4_K_M` diverges at token 10 (`9/32` prefix match, `tok0_top5_max_logprob_abs_diff = 0.208926`) due to `F32`/`F16`/`Q8_1` accumulation order differences across nearly tied continuation tokens (`"It is located..."` vs `"It is a city..."`). All 3 backends generate coherent English starting `"The capital of France is Paris. It is..."`.

### 4.3 Generated Output Samples (`n_predict=32`)

- **`Q4_0` (CPU == Vulkan == CUDA):** `"The capital of France is Paris. Paris is a city that has been a major cultural, economic, and historical center for centuries. It is the largest city in"`
- **`f16` (CPU == Vulkan == CUDA):** `"The capital of France is Paris. Paris is a city located in the northern part of the country, and it is known for its historical landmarks, cultural institutions,"`
- **`Q8_0` (Vulkan == CUDA):** `"The capital of France is Paris. Paris is a city located in the northern part of the country, and it is known for its historical landmarks, cultural institutions,"`
- **`Q4_K_M` (CUDA):** `"The capital of France is Paris. It is a city that has been a center of culture, politics, and art for centuries. Paris is known for its iconic"`

---

## 5. Additional E2E Verification Runs

### 5.1 CUDA Graphs ON vs `GGML_CUDA_DISABLE_GRAPHS=1` (`Q4_0`, `n_predict=32`)

| Mode | Offload | Prompt (tok/s) | Decode (tok/s) | Graphs Reused | Exact Token Match vs Graphs ON | Max Logprob Diff |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Graphs ON (default) | `31/31` | 9.87 | 5.55 | 30 | ref | ref |
| `GGML_CUDA_DISABLE_GRAPHS=1` | `31/31` | 11.88 | 6.47 | 30 | **`32/32` (`true`)** | **`0.000000`** |

### 5.2 Multi-Prompt Coding/Reasoning Check (`Q4_0`, `n_predict=48`)

Prompt: `<|im_start|>user\nWrite a Python function add(a, b) that returns their sum, and explain in one short sentence.<|im_end|>\n<|im_start|>assistant\n`

- **Output (CPU == Vulkan == CUDA):** ```` ```python\ndef add(a, b):\n    return a + b\n``` ```` (`stop_type=eos`, `18/18` exact token match).
- **Timings & Parity:** CPU `634.36 pp / 135.80 tg` (`lp0=-1.427294`), Vulkan `979.28 pp / 208.49 tg` (`lp0=-1.363674`), CUDA `17.75 pp / 6.31 tg` (`lp0=-1.385206`, `tok0_lp_diff = 0.042088` vs CPU, `0.021532` vs Vulkan, `5/5` top-5 overlap).

### 5.3 Bonus Cached 4B Model Smoke Check (`Qwen3.5-4B-Q4_K_M.gguf`, 2.52 GiB)

- **Model:** `/home/ngson/.lmstudio/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (`-ngl 99 -fa off -c 256 --no-warmup`, `n_predict=16`, `seed=42`, `temp=0.0`).
- **CUDA-on-amdrive:** Offloaded **`33/33` layers** (`CUDA0 model = 2,571.63 MiB`, `CUDA0 KV = 8.00 MiB`, `CUDA0 RS = 201.00 MiB`, `CUDA0 compute = 48.63 MiB`, total device `2,829.26 MiB`; `graphs reused = 14`; `4.24 tok/s` pp, `3.38 tok/s` tg).
- **Output Parity vs CPU (`15.32 pp / 7.29 tg`, `graphs reused = 14`):** **16/16 exact text match** (`"<think>\nThinking Process:\n\n1.  **Analyze the Request:** The"`), `lp0 = -6.1989e-6` vs CPU `-4.4108e-6` (`diff = 1.79e-6`).

---

## 6. Architectural Disclosure & Honest Limitations

1. **CUDA `warpSize=32` ABI vs Physical GCN `wavefront_size=64`:**
   - Precompiled NVIDIA `.nv_fatbin` PTX kernels in `libggml-cuda.so` hardcode `WARP_SIZE = 32` at NVCC compile time (`tmp_shared[1536]`, `.maxntid 128`, 32-lane `shfl.sync` / `vote.ballot`). `amdrive-cuda` reports `CU_DEVICE_ATTRIBUTE_WARP_SIZE = 32` (and `prop.warpSize = 32`, with opt-in `AMDRIVE_REPORT_HW_WAVEFRONT_SIZE=1`) to match `amdrive-ptx`'s Warp-32 emulation semantics, while `PolarisHal` / `DeviceCaps::wavefront_size` honestly reports physical `64`.
2. **Decode / Prefill Throughput vs Native Mesa Vulkan (`~3–10 tok/s` vs `~190–203 tok/s`):**
   - Functional correctness is verified, while throughput is currently bottlenecked by per-launch host/Vulkan submission & staging overhead (per-dispatch descriptor/buffer submission, graph replay overhead, and scalarized PTX-to-SPIR-V `dp4a`/`f16` codegen relative to native RADV `ggml-vulkan` shaders).
3. **FlashAttention Disabled (`-fa off`):**
   - All runs explicitly used `-fa off`; FlashAttention (`-fa on`) CUDA PTX kernels and larger context lengths (`>512`) / multi-turn KV growth were not benchmarked in this pass.
4. **Toolchain Scope:**
   - Because `nvcc` and `g++-13` are not installed on the host, upstream `llama.cpp` was tested via the prebuilt unmodified `llama.cpp` `2.83.0` (`33aeb17`) CUDA/Vulkan/CPU binaries rather than compiling `llama.cpp` from source locally.

---

## 7. Reproducible Verification Commands

```bash
# 1. Build release amdrive CUDA ABI libraries into dist/lib/
AMDRIVE_PROFILE=release ./tools/build_cuda_abi_libs.sh

# 2. Run full Phase IV multi-backend E2E verification + 150-module gate + VRAM leak check
python3 tools/run_phase4_llama_e2e.py --mode verify --json-out /tmp/amdrive-llama-p4/full_e2e.json

# 3. Quick CUDA-only smoke check (Q4_0 + f16)
python3 tools/run_phase4_llama_e2e.py --mode smoke --verify
```
