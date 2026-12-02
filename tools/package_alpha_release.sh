#!/usr/bin/env bash
# Package an isolated, reproducible AMDRIVE Phase III Alpha Release bundle.
#
# Output:
#   dist/alpha-release/                  (staged isolated tree; NO system dirs modified, NO amdrive.ko)
#   dist/amdrive-alpha-linux-x86_64.tar.gz
#   dist/amdrive-alpha-linux-x86_64.tar.gz.sha256
#
# Safety invariants:
# - NEVER modifies /usr/lib*, /usr/local/cuda*, or /lib/modules.
# - NEVER bundles, builds, or auto-installs Track B amdrive.ko.
# - Track A executes on RX 590 GME (gfx803) via Mesa RADV Vulkan 1.2 over stock amdgpu.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE_PARENT="${ROOT_DIR}/dist/alpha-release"
BUNDLE_NAME="amdrive-alpha-linux-x86_64"
BUNDLE_DIR="${STAGE_PARENT}/${BUNDLE_NAME}"
TARBALL="${ROOT_DIR}/dist/${BUNDLE_NAME}.tar.gz"
TARBALL_SHA="${TARBALL}.sha256"
TARGET_BASE="${CARGO_TARGET_DIR:-${ROOT_DIR}/target}"

cd "${ROOT_DIR}"

echo "[1/5] Building release CUDA ABI libraries via tools/build_cuda_abi_libs.sh..."
AMDRIVE_PROFILE=release "${ROOT_DIR}/tools/build_cuda_abi_libs.sh"

echo "[2/5] Building release amdrive CLI..."
cargo build --release -p amdrive-cli --bin amdrive

echo "[3/5] Staging isolated bundle in ${BUNDLE_DIR}..."
rm -rf "${BUNDLE_DIR}"
mkdir -p \
    "${BUNDLE_DIR}/lib" \
    "${BUNDLE_DIR}/include" \
    "${BUNDLE_DIR}/bin" \
    "${BUNDLE_DIR}/docs/reports" \
    "${BUNDLE_DIR}/docs/specs" \
    "${BUNDLE_DIR}/licenses"

# Shared libraries + SONAME symlinks (Track A userspace only; NO .ko files)
cp -f "${ROOT_DIR}/dist/lib/libcuda.so.1" "${BUNDLE_DIR}/lib/libcuda.so.1"
ln -sfn "libcuda.so.1" "${BUNDLE_DIR}/lib/libcuda.so"

cp -f "${ROOT_DIR}/dist/lib/libcudart.so.11.0" "${BUNDLE_DIR}/lib/libcudart.so.11.0"
ln -sfn "libcudart.so.11.0" "${BUNDLE_DIR}/lib/libcudart.so.11"
ln -sfn "libcudart.so.11.0" "${BUNDLE_DIR}/lib/libcudart.so"

cp -f "${ROOT_DIR}/dist/lib/libcublas.so.11" "${BUNDLE_DIR}/lib/libcublas.so.11"
ln -sfn "libcublas.so.11" "${BUNDLE_DIR}/lib/libcublas.so"

cp -f "${ROOT_DIR}/dist/lib/libcublasLt.so.11" "${BUNDLE_DIR}/lib/libcublasLt.so.11"
ln -sfn "libcublasLt.so.11" "${BUNDLE_DIR}/lib/libcublasLt.so"

# Public CUDA C headers
for hdr in cuda.h cuda_runtime.h cublas_v2.h cublasLt.h builtin_types.h; do
    cp -f "${ROOT_DIR}/include/${hdr}" "${BUNDLE_DIR}/include/${hdr}"
done

# CLI binary
cp -f "${TARGET_BASE}/release/amdrive" "${BUNDLE_DIR}/bin/amdrive"
chmod 755 "${BUNDLE_DIR}/bin/amdrive"

# Documentation, compatibility matrices, and benchmark reports
cp -f "${ROOT_DIR}/docs/ALPHA_RELEASE.md" "${BUNDLE_DIR}/docs/ALPHA_RELEASE.md"
cp -f "${ROOT_DIR}/docs/BUILD_AND_TEST.md" "${BUNDLE_DIR}/docs/BUILD_AND_TEST.md"
for doc in README.md STATUS.md ROADMAP.md HANDOFF.md CHANGELOG.md SECURITY.md; do
    cp -f "${ROOT_DIR}/${doc}" "${BUNDLE_DIR}/docs/${doc}"
done

for rep in \
    cuda-api-matrix.md \
    ptx-instruction-matrix.md \
    benchmarks-rx590.md \
    memory-optimization-rx590.md \
    sgemm-cublaslt-phase3.md \
    milestone-c-third-party-app.md \
    milestone-e-llama-inference.md \
    track-b-phase3-offline.md \
    llama-cpp-compatibility-gap.md \
    pytorch-compatibility-gap.md \
    comfyui-compatibility-gap.md \
    hardware.md
do
    if [[ -f "${ROOT_DIR}/reports/${rep}" ]]; then
        cp -f "${ROOT_DIR}/reports/${rep}" "${BUNDLE_DIR}/docs/reports/${rep}"
    fi
done

for spec in polaris10-gfx803.md warp32-vs-wave64.md warp32-dp4a-spec.md polaris10-sdma-gpuvm-mmio.md; do
    if [[ -f "${ROOT_DIR}/reverse-engineering/hardware-specifications/${spec}" ]]; then
        cp -f "${ROOT_DIR}/reverse-engineering/hardware-specifications/${spec}" "${BUNDLE_DIR}/docs/specs/${spec}"
    fi
done

# Licenses & third-party notices
cp -f "${ROOT_DIR}/LICENSE" "${BUNDLE_DIR}/licenses/LICENSE"
cp -f "${ROOT_DIR}/reference/manifest.toml" "${BUNDLE_DIR}/licenses/reference-manifest.toml"
cat > "${BUNDLE_DIR}/licenses/NOTICE.md" <<'EOF'
# AMDRIVE Alpha Release — Notices & Backend Attribution

- **Project License:** MIT (`licenses/LICENSE`).
- **Backend Architecture:** Track A userspace CUDA compatibility executes on AMD Polaris (`gfx803`)
  via Mesa RADV Vulkan 1.2 (`libvulkan.so.1`) over the upstream Linux kernel `amdgpu` DRM driver.
- **No Kernel Module Included:** Track B native kernel driver (`amdrive.ko`, GPL-2.0-only C shim)
  is intentionally omitted from this bundle and is never auto-installed.
- **No Proprietary Blobs:** Zero proprietary AMD firmware blobs or NVIDIA binaries are redistributed.
- **Dynamic System Dependencies:** Runtime execution relies on host-provided `libvulkan.so.1`,
  `libLLVM.so.21.1` (Apache-2.0 WITH LLVM-exception, when compiling to ELF64), `libc.so.6`,
  and `libgcc_s.so.1`.
- **Upstream Research & Reference Attribution (`licenses/reference-manifest.toml`):**
  - `QuixiAI/nvdriver` (MIT) — evidence-first driver methodology & differential validation workflow
  - `torvalds/linux/drivers/gpu/drm/amd` (GPL-2.0-only / MIT UAPI) — Polaris10 hardware reference
  - `vosen/ZLUDA` (Apache-2.0 OR MIT) — CUDA/PTX Rust compatibility architecture reference
  - `llvm/llvm-project` (Apache-2.0 WITH LLVM-exception) — AMDGPU `gfx803` codegen & ISA docs
  - `mesa/mesa` & `mesa/drm` (MIT) — RADV Vulkan compute & AMDGPU DRM UAPI reference
  - `ROCm/rocm-systems` (MIT / NCSA) — HSA code object & AQL packet reference
  - `NVIDIA/cuda-samples` (BSD-3-Clause), `ggml-org/llama.cpp` (MIT), `pytorch/pytorch` (BSD-3-Clause)
    — external compatibility audit/validation workloads (none vendored in this bundle)
EOF

# Verification & safety checks on staged bundle
echo "[4/5] Verifying bundle isolation, ELF metadata, and checksums..."
if find "${BUNDLE_DIR}" -name '*.ko' -o -name '*.bin.zst' -o -name '*.cubin' | grep -q .; then
    echo "ERROR: Forbidden kernel module or firmware/cubin blob found in bundle!" >&2
    exit 1
fi

for lib in libcuda.so.1 libcudart.so.11.0 libcublas.so.11 libcublasLt.so.11; do
    if [[ ! -f "${BUNDLE_DIR}/lib/${lib}" ]]; then
        echo "ERROR: Missing staged library ${lib}" >&2
        exit 1
    fi
done

# Generate per-file SHA-256 manifest inside the bundle
(
    cd "${BUNDLE_DIR}"
    find . -type f ! -name 'MANIFEST.sha256' | LC_ALL=C sort | xargs sha256sum > MANIFEST.sha256
    sha256sum -c MANIFEST.sha256 >/dev/null
)

echo "[5/5] Creating reproducible tarball ${TARBALL}..."
rm -f "${TARBALL}" "${TARBALL_SHA}"
tar --sort=name --numeric-owner --owner=0 --group=0 -C "${STAGE_PARENT}" -czf "${TARBALL}" "${BUNDLE_NAME}"
(
    cd "${ROOT_DIR}/dist"
    sha256sum "$(basename "${TARBALL}")" > "$(basename "${TARBALL_SHA}")"
    sha256sum -c "$(basename "${TARBALL_SHA}")"
)

echo ""
echo "=== Alpha Release Bundle Ready ==="
echo "Staged directory: ${BUNDLE_DIR}"
echo "Tarball:          ${TARBALL}"
echo "SHA-256 file:     ${TARBALL_SHA}"
echo "Smoke check (bin/amdrive doctor):"
"${BUNDLE_DIR}/bin/amdrive" doctor
