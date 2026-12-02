# Dependency & Environment Readiness Report

Generated: `2026-12-02` (read-only environment inspection).

## Summary Matrix

| Component | Status | Observed Version / Path | Impact & Remediation |
|---|---|---|---|
| Rust Toolchain (`rustc`, `cargo`, `rustfmt`, `clippy`) | READY | `rustc 1.100.0` (LLVM 23.1.5), `rust-src` installed | Ready for workspace, `no_std`, clippy, fmt, unit tests |
| C/C++ Build Tools (`gcc`, `g++`, `make`, `cmake`, `ninja`) | READY | `gcc 15.2.0`, `make 4.4.1`, `cmake 4.4.5` | Ready for FFI tests, C/C++ harnesses, kernel Kbuild |
| Linux Kernel Headers + Rust for Linux | READY | Linux `7.0.0-44-generic`, `CONFIG_RUST=y`, `/usr/src/linux-headers-7.0.0-44-generic` | Ready for Phase 4 kernel module integration & build testing |
| QEMU (`qemu-system-x86_64`) | READY | QEMU `10.2.1` | Ready for offline kernel integration testing (requires rootfs/kernel image setup in Phase 4) |
| LLVM AMDGPU (`gfx803`) Codegen Library | READY (via FFI) | `/usr/lib/x86_64-linux-gnu/libLLVM.so.21.1` (`LLVMInitializeAMDGPU*` + `LLVMTargetMachineEmitToMemoryBuffer` verified) | Can emit real `amdgcn-amd-amdhsa` `gfx803` ISA & ELF code objects in-process via `dlopen` without needing `llc` CLI |
| LLVM CLI (`clang`, `llc`, `lld`, `llvm-config`) | MISSING | Not found in `PATH` | Optional convenience for CLI compilation; install `llvm-21` / `clang-21` / `lld-21` if CLI tools are desired |
| Mesa RADV Vulkan Compute (`libvulkan.so.1` + `libvulkan_radeon.so`) | READY | Vulkan `1.4.335` on `AMD Radeon RX 590 GME (RADV POLARIS10)` | Immediately usable real-GPU compute reference backend on native `amdgpu` driver |
| OpenCL ICD (`libOpenCL.so.1`) | PARTIAL / MISSING ICD | Loader present, `clGetPlatformIDs` returns `-1001` (`CL_PLATFORM_NOT_FOUND_KHR`) | Install `mesa-opencl-icd` (RustiCL, `RUSTICL_ENABLE=radeonsi`) + `clinfo` + `ocl-icd-opencl-dev` for OpenCL reference backend |
| ROCm / HIP (`rocminfo`, `hipcc`) | NOT INSTALLED | Not present; note official ROCm dropped `gfx803` after ROCm 5.x/early 6.x | Documented compatibility note; do not assume modern ROCm supports RX 590 |
| DRM & KFD Access (`/dev/dri/renderD128`, `/dev/kfd`) | READY | Readable & writable by current user; headers `/usr/include/drm/amdgpu_drm.h` & `/usr/include/linux/kfd_ioctl.h` present | Enables native userspace DRM/KFD inspection & compute path development |
| REA (`morluto/rea`) | PARTIAL | `/home/ngson/.local/bin/rea` v`6.9.0` installed (Node `24.22.3`); `ghidra` provider unconfigured | CLI static analysis works; Ghidra decompilation requires installing Ghidra >= 12.1 + JDK and setting `GHIDRA_INSTALL_DIR` |
| Ghidra | MISSING | `GHIDRA_INSTALL_DIR` unset, `java` not found | Install OpenJDK 21 + Ghidra 12.x if closed-binary decompilation is needed |
| Unicorn Engine (`unicorn`) | MISSING | Not installed in system libs or Python | Can use Rust `unicorn-engine` crate (or install `libunicorn`) when building CPU routine binary oracles |
| GNU Binutils & GDB (`objdump`, `readelf`, `gdb`) | READY | Binutils `2.46`, GDB `17.1` | Ready for ELF/ABI/symbol inspection |

## Current Blockers & Workarounds

1. **OpenCL ICD Missing (`CL_PLATFORM_NOT_FOUND_KHR`)**:
   - Impact: Cannot capture OpenCL golden references until an OpenCL ICD (e.g., Mesa RustiCL) is installed.
   - Immediate non-blocking path: Mesa RADV **Vulkan Compute** runs directly on the exact same physical RX 590 GME over the official Linux `amdgpu` kernel driver and is ready now for real-hardware golden reference capture (while keeping the reference harness pluggable so OpenCL drops straight in once installed).
2. **Ghidra Missing (`GHIDRA_INSTALL_DIR` unset)**:
   - Impact: Automated Ghidra decompilation via REA is `BLOCKED`.
   - Immediate non-blocking path: All primary AMD Polaris (`gfx803`) hardware documentation, Linux `amdgpu` kernel sources, Mesa RADV/ACO/NIR sources, LLVM AMDGPU backend, and ZLUDA are **open source** and directly inspectable alongside `readelf`/`objdump`/`rea` CLI tools.
3. **Host GPU Drives Primary Display**:
   - Impact: Native kernel driver (`amdrive.ko`) hardware bind test on `0000:03:00.0` is `BLOCKED` on this live desktop host for safety.
   - Immediate non-blocking path: Full offline development, unit/ABI/state-machine tests, `no_std` core + Polaris HAL + VM/allocator + PTX->LLVM->`gfx803` compiler + CUDA Driver API + userspace DRM/KFD compute path & differential tests against real RX 590 GME hardware!
