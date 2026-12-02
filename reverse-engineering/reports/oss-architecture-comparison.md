# Open-Source Architecture Comparison for `amdrive`

Collected: `2026-12-02` prior to designing the `amdrive` Rust workspace (per mandatory OSS research rule).

## 1. Driver Methodology & Kernel Architecture: `QuixiAI/nvdriver` vs `torvalds/linux` AMDGPU vs `Rust-for-Linux`

| Dimension | `QuixiAI/nvdriver` (`db720ba4`) | `torvalds/linux` AMDGPU (`693c2e04`) | `amdrive` Design Choice |
|---|---|---|---|
| Core Logic Language | `#![no_std]` Rust (`forbid(unsafe)` in `abi` & `core`) | C (`amdgpu`, `amdkfd`) | `#![no_std]` Rust for `amdrive-core`, `amdrive-polaris`, `amdrive-memory`, `amdrive-command` with explicit `unsafe` invariants |
| Kernel Adapter | Thin C shim (`kernel-open/`) linking Rust static object (`rust-core.o`) — works with or without `CONFIG_RUST` | Native Linux DRM + TTM + KFD kernel module | Start with strict `#![no_std]` Rust driver core + dual integration path (Linux `CONFIG_RUST=y` verified on host 7.0 kernel OR thin C shim fallback) |
| Hardware Evidence | REA decompilation + Unicorn binary oracles + golden stock captures | Open-source register headers & IP blocks (`vi`, `gmc_v8`, `gfx_v8`, `sdma_v3`) | Evidence-backed specifications citing exact upstream Linux AMDGPU files + live RX 590 GME hardware queries |
| Safety & Validation Gates | Strict static `.ko` check (0 GOT, 0 SIMD, stack <= 1024B), QEMU tests, VFIO-only live GPU bring-up | DRM/KFD kselftests | Strict offline validation gates + never unload primary display `amdgpu` on host; VFIO/secondary GPU required for kernel hardware bind |

## 2. CUDA Compatibility & PTX Compilation: `vosen/ZLUDA` vs `LLVM AMDGPU` vs `amdrive`

| Dimension | `vosen/ZLUDA` (`eb89ae3b`) | `amdrive` Design Choice |
|---|---|---|
| Execution Backend | Wraps ROCm/HIP (`ext/hip_runtime-sys`, `rocblas-sys`, `miopen-sys`) — breaks on RX 590 (`gfx803`) because modern ROCm dropped `gfx803` | Decoupled runtime trait (`ComputeBackend`): native AMDGPU DRM/KFD & future `amdrive.ko` kernel path, plus temporary development reference backends (Vulkan RADV / OpenCL) clearly labeled non-final |
| PTX Compilation Pipeline | `ptx_parser` -> typed AST -> multi-pass IR normalization (`normalize_identifiers`, `normalize_predicates`, `insert_explicit_load_store`, `fix_special_registers`, etc.) -> LLVM IR -> AMDGPU backend | Same proven staged compiler architecture (`amdrive-ptx`: Lexer -> Parser -> AST -> Semantic Validator -> Typed IR -> LLVM IR) feeding host `libLLVM.so.21.1` AMDGPU (`amdgcn-amd-amdhsa`, `gfx803`) via `amdrive-llvm` |
| Warp 32 vs Wavefront 64 | Must lower warp-level intrinsics (`shfl`, `vote`, `ballot`, `lanemask`) carefully for 64-lane GCN wavefronts | Explicitly track `WavefrontModel::Wave64` vs CUDA `Warp32`; reject unsupported PTX warp ops loudly with `UnsupportedInstruction` instead of silently miscompiling |
| Distribution | Separate external ZLUDA install relying on ROCm | Self-contained Rust workspace producing `libcuda.so.1`, `libcudart.so`, `libamdrive.so`, `amdrive-cli`, and `amdrive.ko` |

## 3. Compute Reference Execution on RX 590 GME (`gfx803`)

- **ROCm / HIP**: Modern ROCm 6.x/7.x dropped official `gfx803` support, and ROCm is not installed on this host.
- **OpenCL**: `libOpenCL.so.1` loader is installed, but no OpenCL ICD (`mesa-opencl-icd` / RustiCL) is currently registered (`CL_PLATFORM_NOT_FOUND_KHR`).
- **Mesa RADV Vulkan Compute (`libvulkan_radeon.so`)**: Installed and verified live (`AMD Radeon RX 590 GME (RADV POLARIS10)`, Vulkan `1.4.335`) running directly over the host's official Linux `amdgpu 3.64.0` kernel driver.
- **Decision**: Build the golden reference harness (`amdrive-validation` + reference runner) with pluggable backends:
  1. `cpu-oracle` (deterministic bit-exact scalar oracle for offline verification),
  2. `vulkan-radv-amdgpu` (real GPU execution on RX 590 GME over official Linux `amdgpu` driver — **works immediately today**),
  3. `opencl-amd` (ready for OpenCL ICD once installed).

## 4. Key Risks & Edge Cases Identified from OSS Study

1. **Polaris PCI ID Variant Trap**: `1002:6fdf` can be either 32-CU (RX 580 2048SP) or 36-CU (RX 590 GME, observed live!). Always query hardware/topology rather than hardcoding CU count by PCI ID.
2. **CUDA ABI Version Suffixes**: Real CUDA binaries link versioned symbols (`cuMemAlloc_v2`, `cuMemcpyHtoD_v2`, `cuCtxCreate_v2`, `cuCtxDestroy_v2`, `cuDeviceTotalMem_v2`, `cuModuleGetGlobal_v2`, etc.) as well as unversioned symbols (`cuInit`, `cuLaunchKernel`). Both ABI aliases must be verified and exported accurately.
3. **Host-vs-Device Pointer Type Safety**: Mixing host pointers, GPU virtual addresses, physical addresses, and GEM/BO handles is a primary source of driver memory corruption. Enforce distinct Rust newtypes (`HostPtr`, `GpuVa`, `PhysAddr`, `BufferHandle`, `CuDevicePtr`).
4. **LLVM AMDGPU `gfx803` ELF ABI**: Must emit `amdgcn-amd-amdhsa` with `-mcpu=gfx803`, `amdgpu_kernel` calling convention, explicit address spaces (`addrspace(1)` global, `addrspace(3)` LDS), and verify `EM_AMDGPU (224)` + `EF_AMDGPU_MACH_AMDGCN_GFX803 (0x2a)` in emitted ELF headers.
