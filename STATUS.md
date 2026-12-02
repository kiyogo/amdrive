# amdrive Project Status

Last updated: `2026-12-03`
Target GPU on host: `AMD Radeon RX 590 GME` (`1002:6fdf` rev `0xe7`, `gfx803`, 36 active CUs / 2304 SPs, 8 GiB VRAM, active Linux `amdgpu 3.64.0` + KFD `1.22` + Mesa RADV Vulkan `1.4.335`).
Active Development Policy: **SAFE DEVELOPMENT MODE** (Rule #24 — ZERO raw PM4 submitted to host primary display GPU; Milestone A runs via safe Mesa RADV Vulkan 1.2 Compute; native Polaris PM4 verified offline).

Allowed states: `NOT_STARTED`, `RESEARCHING`, `SPECIFIED`, `IMPLEMENTED`, `BUILD_PASS`, `UNIT_PASS`, `ORACLE_PASS`, `DIFFERENTIAL_PASS`, `HARDWARE_PASS`, `BLOCKED`, `FAILED`.

## Subsystem Status Matrix

| Subsystem | Implementation | Build | Unit Tests | Differential Tests | Hardware Validation | Overall Status | Notes |
|---|---|---|---|---|---|---|---|
| Environment & Hardware Survey | SPECIFIED | N/A | N/A | N/A | READ-ONLY VERIFIED | **HARDWARE_PASS** | `reports/environment.json`, `reports/hardware.md`, `reports/dependency-status.md` |
| Reference Manifest & License Audit | SPECIFIED | N/A | N/A | N/A | N/A | **SPECIFIED** | 15 OSS repos pinned with SHAs & licenses in `reference/manifest.toml` |
| `amdrive-core` (`no_std`, `forbid(unsafe)`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (4/4) | N/A | N/A | **UNIT_PASS** | Strongly typed address domains (`HostAddr`, `GpuVa`, `PhysAddr`, `CuDevicePtr`, `BufferHandle`) & `GpuHal` |
| `amdrive-polaris` (`no_std`, `forbid(unsafe)`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (17/17) | N/A | OFFLINE CONFORMANCE PASS (live raw PM4 BLOCKED) | **UNIT_PASS** | Verified Polaris10 PCI table, 40-bit GMC v8 PTEs, PM4 Type-3 compute IB builder & offline `pm4_validator` |
| `amdrive-kmod` + `kernel/linux/amdrive.ko` (`no_std`) | IMPLEMENTED | **BUILD_PASS (Linux 7.0.0-44)** | UNIT_PASS (1/1) | N/A | **BLOCKED (host display GPU)** | **BUILD_PASS** | Offline Linux 7.0 `.ko` linking 5 Rust Polaris10 HAL/PM4 symbols (`allow_unsafe_bind=0` safety gate; NEVER loaded on host) |
| `amdrive-memory` (`no_std+alloc`, `forbid(unsafe)`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (4/4) | N/A | N/A | **UNIT_PASS** | Context-isolated VA/BO allocator with bounds, OOM, double-free, and coalescing verification |
| `amdrive-validation` (Golden & Diff Engine) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (6/6) | STRICT + NUMERICAL VERIFIED | N/A | **UNIT_PASS** | Pure-Rust FIPS 180-4 SHA-256, STRICT byte-exact diff, NUMERICAL f32 ULP/NaN/Inf/signed-zero, immutable `GoldenStore` |
| `amdrive-cli` (`amdrive`) | IMPLEMENTED | BUILD_PASS | BUILD_PASS | VERIFIED (10/10 CLI compares PASS) | READ-ONLY VERIFIED | **BUILD_PASS** | `doctor`, `info`, `compare --strict/--numerical`, `test --offline/--hardware` (safe refusal guard), `status`, `report` |
| AMD Reference Capture (`tools/capture/`) | IMPLEMENTED | N/A | N/A | DIFFERENTIAL_PASS (9/9 vs CPU oracle) | HARDWARE_PASS (RADV/amdgpu) | **HARDWARE_PASS** | 9 immutable golden artifacts captured on live RX 590 GME (`vector_add/sub/mul_i32`, `vector_add_f32`, `matmul_i32`, `shared_reverse_i32`, `reduce_sum_i32`, `memcpy_d2d`, `memset_d32`, 0 oracle diff bytes) |
| `amdrive-ptx` (PTX -> LLVM 21 IR + SPIR-V 1.5) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (3/3) | VERIFIED (10/10 kernels) | HARDWARE_PASS (Milestone A) | **HARDWARE_PASS** | `.shared` LDS, `fma`/`div`/`rem`/`neg`/`abs`/`min`/`max`/`sqrt`/`rsqrt`/`ex2`/`selp`/`cvt`/`atom` lowering to BOTH LLVM 21 IR and SPIR-V 1.5 (`GLSL.std.450` + `PhysicalStorageBuffer64`); rejects CUBIN & warp-32 |
| `amdrive-codeobject` (`forbid(unsafe)`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (2/2) | N/A | N/A | **UNIT_PASS** | Zero-unsafe AMDGPU `gfx803` ELF64 parser, 64B `amdhsa::kernel_descriptor_t` decoder, User SGPR packer, COv5/v6 kernarg ABI builder |
| `amdrive-llvm` (`libLLVM.so.21.1` `gfx803` codegen) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (5/5 incl. 10-kernel offline conformance) | N/A | N/A | **UNIT_PASS** | LLVM 21 `-O2` -> zero-scratch `gfx803` ELF64 (`v_fma_f32`, `flat_atomic_add`, `ds_write_b32`/`ds_read_b32`/`s_barrier`) + offline PM4 validator pass across all 10 PTX fixtures |
| `amdrive-cuda` (Driver API `libamdrive_cuda.so`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (4/4 incl. live suites) | **DIFFERENTIAL_PASS (9/9 STRICT + gemm/atomic/rmsnorm)** | **HARDWARE_PASS (Milestone A RX 590 GME)** | **HARDWARE_PASS** | 41 C-ABI symbols (`nm -D`), real RX 590 GPU dispatches, `cuModuleLoad`, GPU DMA, streams, hardware timestamp events, context isolation, standalone `gcc` C-ABI PASS |
| `amdrive-cudart` (Runtime API `libamdrive_cudart.so`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (1/1 live RX 590) | **DIFFERENTIAL_PASS (Rust + gcc C-ABI Fatbin STRICT PASS)** | **HARDWARE_PASS (Milestone A RX 590 GME)** | **HARDWARE_PASS** | 37 C-ABI symbols (`nm -D`) incl. `__cudaRegisterFatBinary` / `__cudaRegisterFunction`, async APIs, occupancy, sticky error state |
| `amdrive-cublas` (cuBLAS `libamdrive_cublas.so`) | IMPLEMENTED | BUILD_PASS | UNIT_PASS (1/1 live RX 590) | **DIFFERENTIAL_PASS (SSCAL/SAXPY/SDOT + SGEMM NN/NT/TN/TT)** | **HARDWARE_PASS (Milestone A RX 590 GME)** | **HARDWARE_PASS** | 9 C-ABI symbols (`nm -D`), bit-exact `SSCAL`/`SAXPY`/`SGEMM` (48×64×32 all 4 transposes), `SDOT` `rel_err=0`, 256³ baseline 25.40 GFLOP/s |
| Milestone B: Native Polaris Raw PM4 & Live `amdrive.ko` Bind (Phases 4B–5B) | SPECIFIED / OFFLINE BUILT | **BUILD_PASS** | OFFLINE PASS | N/A | **BLOCKED (host display GPU)** | **BLOCKED** | Raw PM4 submission permanently disabled on primary display GPU after `reports/incident-pm4-001.md`; requires isolated secondary GPU or VFIO VM |

## Active Blockers

1. **Milestone B single-GPU desktop host boundary**: `0000:03:00.0` drives the active desktop display via `amdgpu`. Native `amdrive.ko` bind and direct raw PM4 ring submission remain `BLOCKED` until an isolated secondary Polaris GPU or VFIO VM is available.
2. **OpenCL ICD not installed**: `libOpenCL.so.1` returns `-1001` (`CL_PLATFORM_NOT_FOUND_KHR`). Mesa RADV Vulkan Compute over official `amdgpu 3.64.0` serves as the verified reference & Milestone A development backend; `tools/capture/kernels.cl` is ready if `mesa-opencl-icd` is installed later.
3. **Ghidra/JDK not installed**: `GHIDRA_INSTALL_DIR` is unset and JDK is absent, so REA Ghidra decompilation remains `BLOCKED`.
4. **External NTFS `/dev/sdc1` (`New Volume`) unmounted**: Left untouched after `incident-pm4-001` NTFS `$Bitmap` inconsistency (requires Windows `chkdsk /f`); active clean workspace lives on native `ext4` at `/home/ngson/source/amdrive`.
