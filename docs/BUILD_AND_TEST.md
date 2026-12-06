# Building, Testing, and Safety Recovery Guide

## 1. Prerequisites (Verified on Ubuntu 26.04 LTS x86_64)

- Rust `1.100+` (`rustfmt`, `clippy`, `rust-src` via `rust-toolchain.toml`).
- System `libLLVM.so.21.1` (with AMDGPU target) for `amdrive-llvm` `gfx803` codegen.
- Optional for live RX 590 GME reference capture & DRM development backend tests:
  - `/dev/dri/renderD128` accessible by current user (`amdgpu` DRM).
  - Mesa RADV (`libvulkan.so.1`, `libvulkan_radeon.so`) for Vulkan Compute golden capture.
  - OpenCL ICD (`mesa-opencl-icd` / RustiCL) when capturing OpenCL golden references.

## 2. Offline Verification Gate

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
AMDRIVE_PROFILE=release ./tools/build_cuda_abi_libs.sh
./tools/package_alpha_release.sh
python3 tools/run_ptx_corpus.py
python3 tools/run_phase4_llama_e2e.py --mode smoke --verify
```

Or through the project CLI:

```sh
cargo run -p amdrive-cli -- test --offline
```

## 3. Read-Only Diagnostics & Live Inspection

```sh
cargo run -p amdrive-cli -- doctor
cargo run -p amdrive-cli -- info
cargo run -p amdrive-cli -- report
cargo run -p amdrive-cli -- status
```

## 4. Golden Reference Capture & Differential Comparison

Capture immutable golden references on real RX 590 GME hardware over official Linux `amdgpu`:

```sh
timeout 30 python3 tools/capture/amd_reference_runner.py --artifacts artifacts --n 65536
```

Compare candidate outputs against golden references:

```sh
cargo run -p amdrive-cli -- compare --strict vector_add_i32
cargo run -p amdrive-cli -- compare --numerical vector_add_f32
```

## 5. Hardware Safety & Recovery Boundaries

- `amdrive test --hardware` is **disabled by default** (exits with status `3` / `BLOCKED`) to prevent accidental replacement of the host display GPU driver (`amdgpu`).
- Never unload `amdgpu` (`rmmod amdgpu`) on a single-GPU desktop machine.
- Future native kernel module (`amdrive.ko`) testing requires an isolated secondary GPU or VFIO passthrough VM with verified rollback to stock `amdgpu`.
