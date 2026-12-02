# ComfyUI CUDA Compatibility Gap Report (Milestone H)

- **Date:** 2026-12-03
- **Audited Upstream Commit:** `Comfy-Org/ComfyUI@82994d9cb928d3d88cbf1c0e02d87a715aca6398` (GPL-3.0)
- **Target Hardware:** AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, Polaris 10 / GCN 4.0 `gfx803`, 36 active CUs, 8 GiB VRAM)
- **Milestone H Status:** **`BLOCKED`** (Transitively blocked by Milestone G PyTorch CUDA compatibility plus Polaris 10 8 GiB VRAM & diffusion kernel requirements detailed below)

---

## 1. Evidence-Based Audit of ComfyUI's GPU Runtime Layer

Inspection of [`comfy/model_management.py`](https://github.com/Comfy-Org/ComfyUI/blob/82994d9cb928d3d88cbf1c0e02d87a715aca6398/comfy/model_management.py) and [`comfy/ldm/modules/attention.py`](https://github.com/Comfy-Org/ComfyUI/blob/82994d9cb928d3d88cbf1c0e02d87a715aca6398/comfy/ldm/modules/attention.py) at commit `82994d9c` confirms that ComfyUI does **not** call CUDA C APIs directly — it delegates 100% of GPU execution to **PyTorch (`torch.cuda.*`)** plus optional third-party CUDA extensions (`xformers`, `flash-attn`, `sageattention`).

### 1.1 Direct `torch.cuda.*` APIs Invoked by `comfy/model_management.py` (`21` APIs)
- **Device discovery & capabilities:** `torch.cuda.is_available`, `device_count`, `current_device`, `set_device`, `get_device_name`, `get_device_capability`, `get_device_properties`, `is_bf16_supported`, `cudart`.
- **VRAM budgeting & offloading:** `mem_get_info`, `empty_cache`, `ipc_collect`, `memory`, `memory_stats`, `get_allocator_backend`, `OutOfMemoryError`.
- **Synchronization & streams:** `Stream`, `stream`, `current_stream`, `synchronize`.

### 1.2 Attention Backends in `comfy/ldm/modules/attention.py` (`9` Backends)

| ComfyUI Attention Backend | Underlying Requirement | Feasibility on RX 590 GME (`gfx803`, `cc 6.1`) via `amdrive` |
|---|---|---|
| `attention_flash` | FlashAttention-2/3 (`sm_80+`, Tensor Cores, BF16/FP16 MMA) | **Hardware-incompatible** on Polaris `gfx803` |
| `attention_sage` | SageAttention INT8/FP8 MMA (`sm_80+`) | **Hardware-incompatible** on Polaris `gfx803` |
| `attention_xformers` | CUTLASS memory-efficient attention (`sm_70+` optimal, heavy warp-32/MMA) | **Impractical / unsupported** on `gfx803` |
| `attention_comfy_kitchen_int8` / `_sol` | Quantized Tensor Core CUDA extensions | **Hardware-incompatible** on `gfx803` |
| `attention_pytorch` | PyTorch SDPA (`F.scaled_dot_product_attention` math backend: batched GEMM + Softmax) | **Primary viable path** once Milestone G lands |
| `attention_sub_quad` | Chunked sub-quadratic memory-efficient attention (pure PyTorch GEMM + Softmax) | **Primary low-VRAM viable path** for 8 GiB RX 590 |
| `attention_split` / `attention_basic` | Pure PyTorch `bmm` + `softmax` | **Viable fallback** (higher peak VRAM) |

---

## 2. Core Diffusion Operators Needed Beyond Basic PyTorch

Running an end-to-end Stable Diffusion (UNet + CLIP + VAE) workflow in ComfyUI exercises a specific operator profile:

1. **2D Convolutions (`Conv2d`, `ConvTranspose2d`, 3×3 & 1×1, NHWC/NCHW):** Dominates UNet and VAE latency (~50–65% of total compute). Requires either `libcudnn` or `torch.backends.cudnn.enabled = False` falling back to ATen's `im2col` + `cublasSgemm` / `cublasGemmEx`.
2. **Linear Projections & Cross-Attention (`Linear`, `bmm`, `Softmax`):** Already mathematically proven on RX 590 GME in `amdrive`'s `tests/c-abi/llama_transformer_block.c` (1.04 TFLOP/s LDS-tiled `cublasSgemm` + `cublasSgemmStridedBatched` + LDS Softmax), awaiting Milestone G PyTorch wiring.
3. **Normalization & Activations (`GroupNorm`, `LayerNorm`, `SiLU`, `GeGLU`, `GELU`):** Requires Warp-32-lowered reduction kernels (`GroupNorm` across 32 groups is hot in every ResNet block of SD 1.5 / SDXL UNet and VAE).
4. **Image Resampling & RNG (`Upsample nearest/bilinear`, `AvgPool2d`, `torch.randn` Philox RNG):** Requires ATen elementwise + `curand` / PyTorch Philox CUDA kernels.

---

## 3. Polaris 10 (`gfx803`, 8 GiB VRAM) Practical Hardware Constraints

| Diffusion Model Family | Typical Weight Size | RX 590 GME (8 GiB VRAM) Feasibility | Required ComfyUI Flags on Polaris 10 |
|---|---:|---|---|
| **SD 1.5 (512×512)** | ~2.0 GiB (FP16) / ~4.0 GiB (FP32) | **Fits comfortably in 8 GiB VRAM** | `--force-fp32` (or `--fp16-unet --force-upcast-attention`) `--use-quad-cross-attention` `--disable-xformers` |
| **SDXL (1024×1024)** | ~6.5 GiB (FP16) / ~13 GiB (FP32) | **Tight — requires `LOW_VRAM` streaming** | `--lowvram --fp16-unet --fp32-vae --use-quad-cross-attention` |
| **FLUX.1 / SD 3.5 Large** | 12–24 GiB (BF16/FP8) | **Exceeds 8 GiB VRAM**; no native BF16/FP8 hardware | Requires GGUF/Q4 offloading (`--lowvram` / `--novram`), heavily PCIe-bound |

- **Precision Honesty:** Because Polaris 10 reports `v12.shaderFloat16 = 0` and has no native BF16 hardware, `amdrive` reports compute capability `6.1` (`is_bf16_supported() == False`). ComfyUI's `model_management.py` automatically avoids BF16 and routes FP16 through manual-cast / FP32 upcast attention when `cc < 7.0`, preventing NaN black-image overflow common on Pascal/Polaris cards.

---

## 4. Concrete Path to Unblock Milestone H

1. Complete **Milestone G (PyTorch Stage G1 + G2)** — specifically Warp-32 PTX lowering, ZSTD fatbinary extraction, CUDA 12 SONAMEs, `CUDACachingAllocator`, and `Conv2d` (`im2col` + `amdrive-cublas` or `libcudnn`).
2. Validate **SD 1.5 512×512** first (`--force-fp32 --use-quad-cross-attention --disable-xformers`) with fixed deterministic latent seed against CPU PyTorch / Mesa Vulkan reference (comparing per-step UNet denoised latents and decoded VAE output via `NUMERICAL` tolerances).
3. Only after SD 1.5 passes deterministically, scale to `--lowvram` SDXL memory-streaming stress tests.
