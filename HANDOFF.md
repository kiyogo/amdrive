# HANDOFF.md — Engineering Checkpoint

Last updated: `2026-12-03`
Latest verified offline gate: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (**30/30 PASS**, 0 warnings).

## 1. Completed & Verified Work

1. **Read-Only Environment & Live Hardware Survey** (`reports/environment.json`, `reports/hardware.md`, `reports/dependency-status.md`):
   - Observed real GPU: **AMD Radeon RX 590 GME** (`0000:03:00.0`, PCI `1002:6fdf` rev `0xe7`, Sapphire `1da2:e353`, VBIOS `113-4E353GU-S80`, **36 active CUs / 144 SIMDs / 2304 SPs**, `gfx803`, 8 GiB VRAM, 1380 MHz max engine clock).
   - Caught PCI ID variant trap: `lspci` labels `1002:6fdf` as `RX 580 2048SP` (32 CUs), whereas live KFD + `AMDGPU_INFO_DEV_INFO` + Mesa RADV prove 36 active CUs (`RX 590 GME`).
   - Verified Linux `7.0.0-44-generic` (`CONFIG_RUST=y`), `amdgpu 3.64.0`, `KFD 1.22`, `Mesa RADV Vulkan 1.4.335`, `/usr/lib/x86_64-linux-gnu/libLLVM.so.21.1` (AMDGPU backend built in), Rust `1.100.0`, QEMU `10.2.1`, REA `6.9.0`.
2. **OSS Research & License Manifest** (`reference/manifest.toml`, `reverse-engineering/hardware-specifications/polaris10-gfx803.md`, `reverse-engineering/reports/oss-architecture-comparison.md`):
   - Pinned 15 reference repositories with exact inspected commit SHAs and licenses (`QuixiAI/nvdriver`, `morluto/rea`, `torvalds/linux`, `vosen/ZLUDA`, `ROCm/rocm-systems`, `llvm/llvm-project`, `mesa/mesa`, `mesa/drm`, `Rust-for-Linux/linux`, `unicorn`, `qemu`, `ghidra`, `llama.cpp`, `pytorch`, `ComfyUI`).
3. **No-Std Driver Core Crates** (`amdrive-core`, `amdrive-polaris`, `amdrive-memory`):
   - `#![no_std]` + `#![forbid(unsafe_code)]`, 18/18 unit tests PASS.
   - Upstream-verified Polaris10 PCI table (`0x67DF`, `0x6FDF`, revision-gated `0x67FF`), 40-bit GMC v8 PTE codec, PM4 Type-3 packet builder, context-isolated GPU VA/BO allocator.
4. **Differential Validation & CLI** (`amdrive-validation`, `amdrive-cli`):
   - Pure-Rust FIPS 180-4 SHA-256 (NIST vectors verified), STRICT byte-exact diffing, NUMERICAL f32 ULP/NaN/Inf/signed-zero diffing, immutable `GoldenStore`.
   - `amdrive doctor`, `amdrive info`, `amdrive compare --strict/--numerical`, `amdrive test --offline`, `amdrive test --hardware` (safely refuses with exit code `3` / `BLOCKED`), `amdrive status`, `amdrive report`.
5. **Real RX 590 GME Golden Reference Capture** (`tools/capture/amd_reference_runner.py`, `artifacts/reference/*`):
   - Executed 6 deterministic 65,536-element (256 KiB) workloads directly on the real RX 590 GME via Mesa RADV over official Linux `amdgpu 3.64.0` (`vector_add_i32`, `vector_sub_i32`, `vector_mul_i32`, `vector_add_f32`, `memcpy_d2d`, `memset_d32`).
   - All 6 matched the independent CPU oracle with **0 differing bytes** out of 1,572,864 total bytes.
6. **PTX -> LLVM 21 -> Verified `gfx803` Compiler** (`amdrive-ptx`, `amdrive-llvm`):
   - Lexes, parses, validates, lowers PTX to `amdgcn-amd-amdhsa` LLVM 21 IR, and compiles in-process via `libLLVM.so.21.1` into real AMD Polaris (`gfx803`) GCN assembly (`v_add_u32`, `v_add_f32`, `flat_load_dword`, `flat_store_dword`, `s_endpgm`) and verified `EM_AMDGPU` (`224`) / `EF_AMDGPU_MACH_AMDGCN_GFX803` (`0x2a`) ELF64 code objects.
   - Explicitly rejects CUBIN/SASS binaries and unlowered warp-32 PTX instructions.
7. **Rust CUDA Driver API** (`amdrive-cuda`, `reports/cuda-api-matrix.md`):
   - Exports 39 verified C-ABI CUDA Driver symbols (`libamdrive_cuda.so`).
   - Live RX 590 GME VRAM BO allocations via explicitly labeled Linux AMDGPU DRM development backend (`GEM_CREATE`/`GEM_MMAP`/`GEM_CLOSE`) achieving **STRICT PASS (0/262,144 differing bytes)** for `cuMemsetD32_v2` and `cuMemcpyHtoD/DtoD/DtoH_v2` against golden artifacts.
   - `cuModuleLoadData` compiles PTX -> `gfx803` ELF64 live; `cuLaunchKernel` honestly returns `CUDA_ERROR_NOT_SUPPORTED` until Phase 5/8 compute dispatch is implemented.

## 2. Current Blockers

- **OpenCL ICD missing (`CL_PLATFORM_NOT_FOUND_KHR`)**: Install `mesa-opencl-icd` (RustiCL) + `clinfo` to add OpenCL alongside Mesa RADV Vulkan as a second reference backend.
- **Ghidra not installed**: `GHIDRA_INSTALL_DIR` unset and JDK not present.
- **Single-GPU host safety boundary**: Native kernel module (`amdrive.ko`) hardware bind on `0000:03:00.0` is `BLOCKED` on this desktop host.

## 3. Exact Next Steps (Phase 5 & Phase 8 — First Native CUDA Kernel on RX 590)

1. **Research & Specify AMD `gfx803` Code Object Linking & Dispatch**:
   - Inspect `torvalds/linux/drivers/gpu/drm/amd/amdgpu/gfx_v8_0.c`, `amdgpu_cs.c`, `kfd_chardev.c`, and Mesa `src/amd/vulkan/radv_cmd_buffer.c` / `src/gallium/drivers/radeonsi/si_compute.c` for exact Polaris10 (`gfx803`) compute ring PM4 command submission (`COMPUTE_PGM_LO/HI`, `COMPUTE_PGM_RSRC1/2`, `COMPUTE_NUM_THREAD_X/Y/Z`, `COMPUTE_USER_DATA_0..15`, `PACKET3_DISPATCH_DIRECT`) OR `/dev/kfd` HSA AQL user-mode compute queue creation (`AMDKFD_IOC_CREATE_QUEUE`, `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU`, `AMDKFD_IOC_MAP_MEMORY_TO_GPU`)!
   - Note: `/dev/kfd` (version `1.22`) AND `/dev/dri/renderD128` (`amdgpu 3.64.0`) are both readable/writable right now, AND LLVM 21 already emits `amdgcn-amd-amdhsa` relocatable ELF objects (`amdhsa_kernel` descriptors)! Linking the emitted `.o` into a loadable HSA code object (`lld` or pure-Rust ELF relocation linker for `R_AMDGPU_*`) and submitting an AQL/PM4 compute dispatch to RX 590 GME will unlock **Phase 8: First Native CUDA `vector_add_i32` Kernel Running on RX 590 GME with STRICT 0-Byte Diff vs `artifacts/reference/vector_add_i32/output.bin`**!
2. **Expand `amdrive-ptx` Coverage**:
   - Add `sub.s32`, `mul.lo.s32`, shared memory (`.shared` -> `addrspace(3)`), local memory (`addrspace(5)`), atomics (`atom.global.add`), and `f32` comparisons/conversions.
3. **Phase 4 Offline Kernel Integration**:
   - Scaffold `kernel/linux/` Rust `no_std` module building against `/lib/modules/7.0.0-44-generic/build` (`CONFIG_RUST=y`) + offline QEMU guest load/unload validation (never loading against live host display GPU).

## 4. Files to Read & Commands to Run First

Read: `AGENTS.md`, `STATUS.md`, `reports/hardware.md`, `reports/cuda-api-matrix.md`, `reverse-engineering/hardware-specifications/polaris10-gfx803.md`.

Verify workspace health:
```sh
cargo run -p amdrive-cli -- test --offline
cargo run -p amdrive-cli -- doctor
cargo run -p amdrive-cli -- info
```
