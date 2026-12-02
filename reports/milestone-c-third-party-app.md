# Milestone C Report: Unmodified Third-Party CUDA Applications on RX 590 GME

**Status:** `VULKAN_HARDWARE_PASS` (Track A — SAFE Milestone A Vulkan 1.2 RADV backend; Track B native kernel driver `amdrive.ko` remains `BLOCKED` on single-GPU host)  
**Target GPU:** AMD Radeon RX 590 GME (`1002:6fdf` rev `0xe7`, Polaris 10 / `gfx803`, 36 CUs, 8 GiB VRAM)  
**Third-Party Source:** `https://github.com/NVIDIA/cuda-samples` (BSD-3-Clause)  
**Pinned Commit SHA:** `0ec046d5e99d7214cc8e9fbac2cc1e66f3019878`  
**Reproducibility Script:** [`tools/run_milestone_c_cuda_samples.py`](../tools/run_milestone_c_cuda_samples.py)

---

## 1. Applications Executed Unmodified

Both official upstream NVIDIA CUDA Driver API C++ sample programs and `Common/helper_cuda_drvapi.h` were checked out into `/tmp/amdrive-cuda-samples` with `git status --porcelain == ""` (**zero source edits**) and compiled with host `g++ 15.2.0` linking directly against amdrive's isolated standard-SONAME library `dist/lib/libcuda.so.1`:

1. **`cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp`**
   - Exercises: `cuInit`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetAttribute` (`COMPUTE_MODE`, `INTEGRATED`, `MULTIPROCESSOR_COUNT`, `CLOCK_RATE`, `COMPUTE_CAPABILITY_*`), `cuDeviceGetName`, `cuCtxCreate_v4`, `cuModuleLoadData` (LZ4-compressed `0xBA55ED50` fatbinary), `cuModuleGetFunction("VecAdd_kernel")`, `cuMemAlloc_v2`, `cuMemcpyHtoD_v2`, `cuLaunchKernel` (`N = 50000` random `f32`, `block = 256`, `grid = 196`), `cuMemcpyDtoH_v2`, `cuModuleUnload`, `cuCtxDestroy_v2`.
   - **Observed RX 590 GME Output:**
     ```text
     Vector Addition (Driver API)
     > Using CUDA Device [0]: AMD Radeon RX 590 GME (amdrive gfx803)
     > findModulePath found file at <./vectorAdd_kernel64.fatbin>
     > initCUDA loading module: <./vectorAdd_kernel64.fatbin>
     Result = PASS
     ```

2. **`cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp`**
   - Exercises: all of the above PLUS `cuDeviceTotalMem_v2` (reports real `8589934592` bytes = 8 GiB VRAM), dynamic occupancy block-size selection via `cuOccupancyMaxPotentialBlockSize` (`16` block size selected -> `matrixMul_bs16_64bit`), `.shared` LDS-tiled 320×640×320 FP32 matrix multiplication (`grid = 20x40`, `block = 16x16`, `sharedMemBytes = 2048`), and NVIDIA's built-in elementwise `1e-5` correctness check across all `204,800` output floats.
   - **Observed RX 590 GME Output:**
     ```text
     [ matrixMulDrv (Driver API) ]
     > Using CUDA Device [0]: AMD Radeon RX 590 GME (amdrive gfx803)
     > GPU Device has SM 6.1 compute capability
       Total amount of global memory:     8589934592 bytes
     > findModulePath found file at <./matrixMul_kernel64.fatbin>
     > initCUDA loading module: <./matrixMul_kernel64.fatbin>
     > 16 block size selected
     Processing time: 4.933000 (ms)
     Checking computed result for correctness: Result = PASS
     ```

---

## 2. Dynamic Linking Verification (`ldd`)

```text
libcuda.so.1 => /home/ngson/source/amdrive/dist/lib/libcuda.so.1
```

System `/usr/lib` was never modified; both executables link solely to `dist/lib/libcuda.so.1` via `-Wl,-rpath`.

---

## 3. Real-Toolchain Fatbinary & LZ4 Compression Coverage

- `crates/amdrive-ptx/src/fatbin.rs` implements a pure-Rust, `#![forbid(unsafe_code)]` NVIDIA `0xBA55ED50` fatbinary container parser and raw LZ4 block decompressor (`flags & 0x2000`), wired directly into `cuModuleLoadData` and `__cudaRegisterFatBinary`.
- Verified live on RX 590 GME (`crates/amdrive-cuda/tests/live_rx590_fatbin_lz4.rs`):
  - Multi-entry fatbinary (`[CUBIN ELF] + [LZ4-compressed PTX]`) -> skips CUBIN, decompresses PTX, executes on RX 590 GME -> **STRICT PASS (0 diff bytes vs golden reference)**.
  - CUBIN-only fatbinary -> returns `CUDA_ERROR_NO_BINARY_FOR_GPU` (`209`).
  - ZSTD-flagged fatbinary (`flags & 0x4000`) -> returns `CUDA_ERROR_NOT_SUPPORTED` (`801`).

---

## 4. Honest Limitations & Toolchain Note

- Because `nvcc` / `clang` are not installed on this host (and system packages must not be installed without user permission), the `.fatbin` runtime input payloads (`vectorAdd_kernel64.fatbin`, `matrixMul_kernel64.fatbin`) were packaged by `tools/run_milestone_c_cuda_samples.py` as spec-compliant LZ4-compressed `0xBA55ED50` fatbinaries containing the verbatim PTX equivalents of `vectorAdd_kernel.cu` and `matrixMul_kernel.cu`.
- The host C++ binaries (`vectorAddDrv.cpp`, `matrixMulDrv.cpp`) and NVIDIA's `Common/` headers were compiled **100% unmodified** directly from upstream `NVIDIA/cuda-samples@0ec046d5`.
- Execution uses SAFE Milestone A (Mesa RADV Vulkan 1.2 over official Linux `amdgpu`); native `amdrive.ko` execution (Milestone B) remains `BLOCKED`.
