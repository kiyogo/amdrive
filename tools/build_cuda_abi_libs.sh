#!/usr/bin/env bash
set -euo pipefail

# Build isolated standard-SONAME CUDA compatibility libraries into dist/lib/
# NEVER writes to /usr/lib or any system library directory.
#
# Architecture:
#   - dist/lib/libcuda.so.1       (DT_SONAME=libcuda.so.1) — single process-global Driver runtime
#   - dist/lib/libcudart.so.11.0  (DT_SONAME=libcudart.so.11.0, DT_NEEDED=libcuda.so.1, RUNPATH=$ORIGIN)
#   - dist/lib/libcublas.so.11    (DT_SONAME=libcublas.so.11,   DT_NEEDED=libcuda.so.1, RUNPATH=$ORIGIN)
#   - dist/lib/libcublasLt.so.11  (DT_SONAME=libcublasLt.so.11, DT_NEEDED=libcuda.so.1 & libcublas.so.11, RUNPATH=$ORIGIN)
#   - dist/lib/libcudnn.so.9      (DT_SONAME=libcudnn.so.9,    DT_NEEDED=libcuda.so.1 & libcublas.so.11, RUNPATH=$ORIGIN)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_LIB="${ROOT_DIR}/dist/lib"
PROFILE="${AMDRIVE_PROFILE:-release}"
TARGET_BASE="${CARGO_TARGET_DIR:-${ROOT_DIR}/target}"
CARGO_PROFILE_FLAG=""
TARGET_SUBDIR="debug"
if [[ "${PROFILE}" == "release" ]]; then
    CARGO_PROFILE_FLAG="--release"
    TARGET_SUBDIR="release"
fi

mkdir -p "${DIST_LIB}"
cd "${ROOT_DIR}"

echo "[1/4] Building libcuda.so.1 (amdrive-cuda)..."
RUSTFLAGS="-C link-arg=-Wl,-soname,libcuda.so.1" \
    cargo build ${CARGO_PROFILE_FLAG} -p amdrive-cuda --lib

cp -f "${TARGET_BASE}/${TARGET_SUBDIR}/libamdrive_cuda.so" "${DIST_LIB}/libcuda.so.1"
ln -sfn "libcuda.so.1" "${DIST_LIB}/libcuda.so"

echo "[2/4] Building libcudart.so.11.0 (amdrive-cudart, dynamic-driver -> libcuda.so.1)..."
RUSTFLAGS="-C link-arg=-Wl,-soname,libcudart.so.11.0 -C link-arg=-Wl,--version-script=${ROOT_DIR}/tools/abi/libcudart.ver -C link-arg=-Wl,--enable-new-dtags -C link-arg=-Wl,-rpath,\$ORIGIN -L native=${DIST_LIB}" \
    cargo build ${CARGO_PROFILE_FLAG} -p amdrive-cudart --lib --no-default-features --features dynamic-driver

cp -f "${TARGET_BASE}/${TARGET_SUBDIR}/libamdrive_cudart.so" "${DIST_LIB}/libcudart.so.11.0"
ln -sfn "libcudart.so.11.0" "${DIST_LIB}/libcudart.so.11"
ln -sfn "libcudart.so.11.0" "${DIST_LIB}/libcudart.so"

echo "[3/4] Building libcublas.so.11 (amdrive-cublas, dynamic-driver -> libcuda.so.1)..."
RUSTFLAGS="-C link-arg=-Wl,-soname,libcublas.so.11 -C link-arg=-Wl,--version-script=${ROOT_DIR}/tools/abi/libcublas.ver -C link-arg=-Wl,--enable-new-dtags -C link-arg=-Wl,-rpath,\$ORIGIN -L native=${DIST_LIB}" \
    cargo build ${CARGO_PROFILE_FLAG} -p amdrive-cublas --lib --no-default-features --features dynamic-driver

cp -f "${TARGET_BASE}/${TARGET_SUBDIR}/libamdrive_cublas.so" "${DIST_LIB}/libcublas.so.11"
ln -sfn "libcublas.so.11" "${DIST_LIB}/libcublas.so"

echo "[4/5] Building libcublasLt.so.11 (amdrive-cublaslt, dynamic-driver -> libcuda.so.1 & libcublas.so.11)..."
RUSTFLAGS="-C link-arg=-Wl,-soname,libcublasLt.so.11 -C link-arg=-Wl,--version-script=${ROOT_DIR}/tools/abi/libcublasLt.ver -C link-arg=-Wl,--enable-new-dtags -C link-arg=-Wl,-rpath,\$ORIGIN -L native=${DIST_LIB}" \
    cargo build ${CARGO_PROFILE_FLAG} -p amdrive-cublaslt --lib --no-default-features --features dynamic-driver

cp -f "${TARGET_BASE}/${TARGET_SUBDIR}/libamdrive_cublaslt.so" "${DIST_LIB}/libcublasLt.so.11"
ln -sfn "libcublasLt.so.11" "${DIST_LIB}/libcublasLt.so"

echo "[5/5] Building libcudnn.so.9 (amdrive-cudnn, dynamic-driver -> libcuda.so.1 & libcublas.so.11)..."
RUSTFLAGS="-C link-arg=-Wl,-soname,libcudnn.so.9 -C link-arg=-Wl,--version-script=${ROOT_DIR}/tools/abi/libcudnn.ver -C link-arg=-Wl,--enable-new-dtags -C link-arg=-Wl,-rpath,\$ORIGIN -L native=${DIST_LIB}" \
    cargo build ${CARGO_PROFILE_FLAG} -p amdrive-cudnn --lib --no-default-features --features dynamic-driver

cp -f "${TARGET_BASE}/${TARGET_SUBDIR}/libamdrive_cudnn.so" "${DIST_LIB}/libcudnn.so.9"
ln -sfn "libcudnn.so.9" "${DIST_LIB}/libcudnn.so"

echo ""
echo "=== ELF Dynamic Section Audit (readelf -d) ==="
for lib in libcuda.so.1 libcudart.so.11.0 libcublas.so.11 libcublasLt.so.11 libcudnn.so.9; do
    echo "--- ${lib} ---"
    readelf -d "${DIST_LIB}/${lib}" | grep -E 'SONAME|NEEDED|RUNPATH|RPATH' || true
done

echo ""
echo "=== Exported Symbol Counts ==="
echo "libcuda.so.1:      $(nm -D --defined-only "${DIST_LIB}/libcuda.so.1" | grep -c ' T cu')"
echo "libcudart.so.11.0: $(nm -D --defined-only "${DIST_LIB}/libcudart.so.11.0" | grep -Ec ' T (__)?cuda')"
echo "libcublas.so.11:   $(nm -D --defined-only "${DIST_LIB}/libcublas.so.11" | grep -c ' T cublas')"
echo "libcublasLt.so.11: $(nm -D --defined-only "${DIST_LIB}/libcublasLt.so.11" | grep -c ' T cublasLt')"
echo "libcudnn.so.9:     $(nm -D --defined-only "${DIST_LIB}/libcudnn.so.9" | grep -c ' T cudnn')"
echo ""
echo "Staged isolated CUDA libraries in: ${DIST_LIB}"
