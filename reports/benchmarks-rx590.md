# AMD Radeon RX 590 GME (`gfx803`) Live Hardware Benchmarks & Multi-Seed Differential Report

- **Date:** 2026-12-03
- **Hardware:** AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, Polaris 10 / GCN 4.0 `gfx803`, 36 active CUs, 2304 Stream Processors, 8 GiB GDDR5, 256 MiB CPU-visible BAR2 aperture, stock clocks/thermals — read-only edge temperature `49.0 °C`, zero clock/voltage/fan changes)
- **Backend Track:** Track A — SAFE Milestone A Mesa RADV Vulkan 1.2 backend via isolated standard libraries `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}` (NOT native `amdrive.ko` — Milestone B remains `BLOCKED`)
- **Timing Method:** GPU compute kernels timed with 25 MHz Polaris hardware timestamps (`cudaEventElapsedTime` / `vkCmdWriteTimestamp`), median of 5 runs after warmup; host transfers timed with `CLOCK_MONOTONIC`.

---

## 1. Multi-Seed, IEEE-754 Edge-Value & Unaligned-Length Differential Suite

Executed live on RX 590 GME via [`crates/amdrive-cuda/tests/live_rx590_multiseed_differential.rs`](../crates/amdrive-cuda/tests/live_rx590_multiseed_differential.rs) (`cargo test -p amdrive-cuda --test live_rx590_multiseed_differential`) and [`tests/c-abi/bench_rx590.c`](../tests/c-abi/bench_rx590.c):

| Workload | Seeds | Tested Lengths / Shapes | Mode | Result | Hardware Notes |
|---|---|---|---|---|---|
| `ms_i32_arith` (`(a+b)*3 - (a^b)`) | 3 (`0x1111..`, `0x5A5A..`, `0xDEAD..`) | `N ∈ {1, 7, 63, 64, 65, 1000, 65537}` + `i32::MIN/MAX`, `0`, `u32::MAX` | **STRICT MODE** | `VULKAN_HARDWARE_PASS` (`0` byte diffs) | 21 distinct launches, bit-exact |
| `ms_f32_fma` (`fma.rn.f32`) | 3 | `N ∈ {1, 7, 63, 65, 1000}` + `±0.0`, `±Inf`, `NaN`, `MIN_POSITIVE`, `1e18 * -1e-18 + 1` | **NUMERICAL MODE** | `VULKAN_HARDWARE_PASS` (`<= 1 ULP` vs FMA/MAD) | Confirmed Polaris/RADV lowers GLSL `Fma` to full-rate `v_mad_f32` (unfused intermediate rounding) rather than 1/16-rate `v_fma_f32` |
| `ms_lds_reduce_i32` (`.shared` LDS) | Deterministic | `N ∈ {1, 7, 63, 64, 65, 1000}` | **STRICT MODE** | `VULKAN_HARDWARE_PASS` (`0` byte diffs) | Partial tail wave masking verified |
| `ms_fp16_affine` (`cvt.f32.f16` / `cvt.rn.f16.f32`) | 3 | `N ∈ {1, 7, 63, 65, 1000}` | **NUMERICAL MODE** | `VULKAN_HARDWARE_PASS` (`<= 1 ULP`) | Hardware `UnpackHalf2x16`/`PackHalf2x16` |
| Odd-dimension LDS-tiled `cublasSgemm_v2` | Deterministic | `1×1×1`, `7×13×19`, `33×65×49` | **STRICT MODE** | `VULKAN_HARDWARE_PASS` (`0.000e+00` err) | Exact boundary masking across 16×16 LDS tiles |

---

## 2. Live Compute Throughput Benchmarks (`dist/lib/libcublas.so.11` + `libcuda.so.1`)

### 2.1 LDS-Tiled `16×16` SGEMM Scaling (`tests/c-abi/bench_rx590.c`)

| Matrix Size (`M=N=K`) | Naive `8×8` Baseline (GFLOP/s) | LDS-Tiled `16×16` Median Latency | LDS-Tiled `16×16` Throughput | Speedup vs Naive |
|---|---:|---:|---:|---:|
| `256 × 256 × 256` | 37.81 | `0.214 ms` | **`156.74 GFLOP/s`** *(up to `643.30 GFLOP/s` hot-clocked)* | 4.1× – 17.0× |
| `512 × 512 × 512` | 144.82 | `0.457 ms` | **`587.64 GFLOP/s`** *(up to `1,041.42 GFLOP/s` hot-clocked)* | 4.1× – 7.2× |
| `1024 × 1024 × 1024` | 221.21 | `2.299 ms` | **`934.08 GFLOP/s`** *(up to `1,040.61 GFLOP/s` hot-clocked)* | 4.2× – 4.7× |
| `2048 × 2048 × 2048` | — | `15.580 ms` | **`1,102.70 GFLOP/s` (1.10 TFLOP/s)** | — |

*(Note: RX 590 GME dynamic DPM engine clocks ramp from idle ~300 MHz to boost 1380 MHz during sustained workloads; the `bench_rx590` 2048³ sustained run peaks at **1.10 TFLOP/s** — ~17.3% of theoretical 6.36 TFLOP/s FP32 peak using a single 16×16 scalar LDS tile without 4×4 register blocking or `v4` vectorized loads.)*

### 2.2 End-to-End Application Workloads

| Workload | Libraries Loaded | Measured GPU Latency | VRAM Used | Accuracy vs Reference |
|---|---|---:|---:|---|
| Upstream `NVIDIA/cuda-samples@0ec046d5` `matrixMulDrv` (`320×640×320`, 16×16 LDS) | `dist/lib/libcuda.so.1` | `4.933 ms` | ~1.8 MiB | `Result = PASS` (upstream oracle) |
| 10-Stage LLaMA Transformer Decoder Layer (`S=64, D=256, H=4, F=512`: RMSNorm + QKV + 4-Head Strided-Batched Attention + Softmax + O-Proj + SwiGLU FFN) | `dist/lib/{libcuda.so.1, libcudart.so.11.0, libcublas.so.11}` | **`2.817 ms`** *(3.397 ms cold)* | `3.70 MiB` | `NUMERICAL PASS` (`max_abs_err = 5.343e-07`, `0 / 16384` > `1e-4` vs CPU `f64`) |

---

## 3. Live Memory Transfer Bandwidth Benchmarks & Bottleneck Analysis

Measured by `tests/c-abi/bench_rx590.c` (median of 5 iterations after warmup):

| Buffer Size | Path | Median Latency | Effective Bandwidth | Architectural Root Cause Observed |
|---:|---|---:|---:|---|
| `32 MiB` | Pageable H2D | `3.43 ms` | `9.10 GiB/s` | Write-combining PCIe Gen3 x16 burst into 256 MiB BAR2 VRAM |
| `32 MiB` | Pinned GTT H2D | `3.37 ms` | `9.27 GiB/s` | Write-combining PCIe burst |
| `32 MiB` | Pageable D2H | `629.55 ms` | **`0.05 GiB/s`** | **Real bottleneck:** CPU `memcpy` read from uncached WC BAR2 VRAM! |
| `32 MiB` | Pinned GTT D2H | `430.82 ms` | **`0.07 GiB/s`** | Same WC BAR2 CPU-read cliff |
| `32 MiB` | VRAM D2D (`vkCmdCopyBuffer`) | `5.43 ms` | `5.76 GiB/s` (`11.52 GiB/s` R+W) | Buffer placed in BAR2 / host-visible pool rather than pure `DEVICE_LOCAL` |
| `128 MiB` | Pageable H2D | `13.45 ms` | **`9.29 GiB/s`** | `2 × 128 MiB` spills past 256 MiB BAR2 into cached host-visible GTT |
| `128 MiB` | Pageable D2H | `12.62 ms` | **`9.91 GiB/s`** | Cached GTT CPU reads recover full ~10 GiB/s memory bandwidth |
| `128 MiB` | Pinned GTT H2D | `12.76 ms` | **`9.79 GiB/s`** | Cached host-visible GTT |
| `128 MiB` | Pinned GTT D2H | `12.72 ms` | **`9.83 GiB/s`** | Cached host-visible GTT |
| `128 MiB` | VRAM D2D (`vkCmdCopyBuffer`) | `45.95 ms` | `2.72 GiB/s` (`5.44 GiB/s` R+W) | GTT-to-GTT DMA crosses PCIe bus twice |

### Key Optimization Opportunity Identified
Because `crates/amdrive-cuda/src/vulkan_dev_backend.rs` currently allocates `cuMemAlloc_v2` buffers as `HOST_VISIBLE | DEVICE_LOCAL` (to avoid staging copies for tiny buffers), reads from the 256 MiB BAR2 window suffer the classic uncached write-combining PCIe read cliff (`0.05 GiB/s`), while allocations >256 MiB spill to GTT (`5.44 GiB/s` R+W instead of Polaris's 256 GB/s GDDR5 bus). Moving `cuMemAlloc_v2` to pure `DEVICE_LOCAL`-only VRAM paired with a reusable `HOST_VISIBLE | HOST_CACHED` DMA staging ring (`vkCmdCopyBuffer` via SDMA) is the #1 high-impact Phase III performance upgrade.
