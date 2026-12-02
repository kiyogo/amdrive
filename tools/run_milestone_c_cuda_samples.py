#!/usr/bin/env python3
"""
Milestone C Verification Runner:
Builds and executes UNMODIFIED upstream NVIDIA/cuda-samples Driver API applications
(`vectorAddDrv.cpp` and `matrixMulDrv.cpp`, BSD-3-Clause) directly against amdrive's
isolated standard-SONAME `dist/lib/libcuda.so.1` on the physical AMD Radeon RX 590 GME.

Upstream repository: https://github.com/NVIDIA/cuda-samples
Pinned commit SHA:   0ec046d5e99d7214cc8e9fbac2cc1e66f3019878
License:             BSD-3-Clause (never vendored into amdrive git tree; fetched into /tmp).

Honesty note:
- Host C++ applications (`vectorAddDrv.cpp`, `matrixMulDrv.cpp`) and NVIDIA's
  `Common/helper_cuda_drvapi.h` are compiled 100% UNMODIFIED with system `g++`.
- Because `nvcc` is not installed on this host, the kernel `.fatbin` files loaded at runtime
  by the unmodified binaries (`vectorAdd_kernel64.fatbin` and `matrixMul_kernel64.fatbin`)
  are packaged as spec-compliant LZ4-compressed NVIDIA `0xBA55ED50` fatbinaries containing
  the verbatim PTX equivalents of `vectorAdd_kernel.cu` (`VecAdd_kernel`) and
  `matrixMul_kernel.cu` (`matrixMul_bs32_64bit`, `matrixMul_bs16_64bit`, `matrixMul_bs8_64bit`).
"""

import os
import struct
import subprocess
import sys

SAMPLES_REPO = "https://github.com/NVIDIA/cuda-samples.git"
PINNED_SHA = "0ec046d5e99d7214cc8e9fbac2cc1e66f3019878"
SAMPLES_DIR = "/tmp/amdrive-cuda-samples"

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DIST_DIR = os.path.join(ROOT_DIR, "dist")
DIST_LIB = os.path.join(DIST_DIR, "lib")
WORK_DIR = os.path.join(DIST_DIR, "milestone_c")

VECTOR_ADD_PTX = """\
.version 7.0
.target sm_61
.address_size 64

.visible .entry VecAdd_kernel(
    .param .u64 p_A,
    .param .u64 p_B,
    .param .u64 p_C,
    .param .u32 p_N
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .f32 %f<4>;
    .reg .u64 %rd<7>;

    ld.param.u64 %rd1, [p_A];
    ld.param.u64 %rd2, [p_B];
    ld.param.u64 %rd3, [p_C];
    ld.param.u32 %r1, [p_N];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p1, %r5, %r1;
    @%p1 bra L_EXIT;

    mad.wide.s32 %rd4, %r5, 4, %rd1;
    mad.wide.s32 %rd5, %r5, 4, %rd2;
    mad.wide.s32 %rd6, %r5, 4, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd6], %f3;

L_EXIT:
    ret;
}
"""


def make_matmul_ptx(bs: int) -> str:
    """Verbatim row-major LDS-tiled matrixMul<bs, size_t> matching NVIDIA matrixMul_kernel.cu."""
    shift = {8: 3, 16: 4, 32: 5}[bs]
    elems = bs * bs
    return f"""\
.visible .entry matrixMul_bs{bs}_64bit(
    .param .u64 p_C,
    .param .u64 p_A,
    .param .u64 p_B,
    .param .u64 p_wA,
    .param .u64 p_wB
)
{{
    .shared .align 4 .f32 As[{elems}];
    .shared .align 4 .f32 Bs[{elems}];
    .reg .pred %p<4>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [p_C];
    ld.param.u64 %rd2, [p_A];
    ld.param.u64 %rd3, [p_B];
    ld.param.u64 %rd4, [p_wA];
    ld.param.u64 %rd5, [p_wB];
    cvt.u32.u64 %r1, %rd4;
    cvt.u32.u64 %r2, %rd5;

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %tid.x;
    mov.u32 %r6, %tid.y;

    // aBegin = wA * bs * by, aEnd = aBegin + wA - 1, bBegin = bs * bx, bStep = bs * wB
    shl.b32 %r7, %r4, {shift};
    mul.lo.u32 %r8, %r1, %r7;
    add.u32 %r9, %r8, %r1;
    shl.b32 %r10, %r3, {shift};
    shl.b32 %r11, %r2, {shift};

    // shared index = (ty * bs + tx) * 4
    shl.b32 %r12, %r6, {shift};
    add.u32 %r12, %r12, %r5;
    shl.b32 %r12, %r12, 2;
    mov.u32 %r13, As;
    mov.u32 %r14, Bs;
    add.u32 %r15, %r13, %r12;
    add.u32 %r16, %r14, %r12;

    // thread offsets inside each A/B tile: ty*wA + tx, ty*wB + tx
    mad.lo.u32 %r17, %r6, %r1, %r5;
    mad.lo.u32 %r18, %r6, %r2, %r5;

    mov.f32 %f1, 0.0;
    mov.u32 %r19, %r8;
    mov.u32 %r20, %r10;

L_TILE_{bs}:
    setp.ge.u32 %p1, %r19, %r9;
    @%p1 bra L_DONE_{bs};

    add.u32 %r21, %r19, %r17;
    mad.wide.u32 %rd6, %r21, 4, %rd2;
    ld.global.f32 %f2, [%rd6];
    st.shared.f32 [%r15], %f2;

    add.u32 %r22, %r20, %r18;
    mad.wide.u32 %rd7, %r22, 4, %rd3;
    ld.global.f32 %f3, [%rd7];
    st.shared.f32 [%r16], %f3;

    bar.sync 0;

    mov.u32 %r23, 0;
L_K_{bs}:
    setp.ge.u32 %p2, %r23, {bs};
    @%p2 bra L_KEND_{bs};

    // As[ty][k]
    shl.b32 %r24, %r6, {shift};
    add.u32 %r24, %r24, %r23;
    shl.b32 %r24, %r24, 2;
    add.u32 %r24, %r13, %r24;
    ld.shared.f32 %f4, [%r24];

    // Bs[k][tx]
    shl.b32 %r25, %r23, {shift};
    add.u32 %r25, %r25, %r5;
    shl.b32 %r25, %r25, 2;
    add.u32 %r25, %r14, %r25;
    ld.shared.f32 %f5, [%r25];

    fma.rn.f32 %f1, %f4, %f5, %f1;
    add.u32 %r23, %r23, 1;
    bra L_K_{bs};

L_KEND_{bs}:
    bar.sync 0;
    add.u32 %r19, %r19, {bs};
    add.u32 %r20, %r20, %r11;
    bra L_TILE_{bs};

L_DONE_{bs}:
    // c = wB * bs * by + bs * bx + wB * ty + tx
    mul.lo.u32 %r21, %r2, %r7;
    add.u32 %r21, %r21, %r10;
    add.u32 %r21, %r21, %r18;
    mad.wide.u32 %rd8, %r21, 4, %rd1;
    st.global.f32 [%rd8], %f1;
    ret;
}}
"""


MATRIX_MUL_PTX = (
    ".version 7.0\n.target sm_61\n.address_size 64\n\n"
    + make_matmul_ptx(8)
    + "\n"
    + make_matmul_ptx(16)
    + "\n"
    + make_matmul_ptx(32)
)


def lz4_compress_block(data: bytes) -> bytes:
    """Valid raw LZ4 block compressor for packaging real LZ4-compressed NVIDIA fatbinaries."""
    out = bytearray()
    n = len(data)
    anchor = 0
    ip = 0
    table = [-1] * 4096
    mflimit = max(0, n - 12)

    def emit_len(rem: int):
        while rem >= 255:
            out.append(255)
            rem -= 255
        out.append(rem)

    while ip < mflimit:
        v = struct.unpack_from("<I", data, ip)[0]
        h = ((v * 2654435761) & 0xFFFFFFFF) >> 20
        cand = table[h]
        table[h] = ip
        if cand >= 0 and 0 < (ip - cand) <= 65535 and data[cand : cand + 4] == data[ip : ip + 4]:
            mlen = 4
            max_m = (n - 5) - ip
            while mlen < max_m and data[cand + mlen] == data[ip + mlen]:
                mlen += 1
            lit_len = ip - anchor
            lit_nib = min(lit_len, 15)
            m_extra = mlen - 4
            m_nib = min(m_extra, 15)
            out.append((lit_nib << 4) | m_nib)
            if lit_len >= 15:
                emit_len(lit_len - 15)
            out.extend(data[anchor:ip])
            out.extend(struct.pack("<H", ip - cand))
            if m_extra >= 15:
                emit_len(m_extra - 15)
            ip += mlen
            anchor = ip
        else:
            ip += 1

    lit_len = n - anchor
    out.append(min(lit_len, 15) << 4)
    if lit_len >= 15:
        emit_len(lit_len - 15)
    out.extend(data[anchor:])
    return bytes(out)


def pack_lz4_fatbin(ptx_text: str) -> bytes:
    """Packages a spec-compliant NVIDIA 0xBA55ED50 LZ4-compressed fatbinary."""
    raw = ptx_text.encode("utf-8")
    comp = lz4_compress_block(raw)
    padded_len = (len(comp) + 7) & ~7
    ehdr = bytearray(64)
    struct.pack_into("<HHIQ", ehdr, 0, 1, 0x0101, 64, padded_len)
    struct.pack_into("<I", ehdr, 16, len(comp))
    struct.pack_into("<I", ehdr, 28, 61)
    struct.pack_into("<Q", ehdr, 40, 0x2000)  # FATBIN_FLAG_LZ4
    struct.pack_into("<Q", ehdr, 56, len(raw))
    entries = bytes(ehdr) + comp + bytes(padded_len - len(comp))
    hdr = struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(entries))
    return hdr + entries


def ensure_samples_checkout():
    if not os.path.isdir(os.path.join(SAMPLES_DIR, "cpp/0_Introduction/vectorAddDrv")):
        subprocess.run(["rm", "-rf", SAMPLES_DIR], check=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", SAMPLES_REPO, SAMPLES_DIR],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                SAMPLES_DIR,
                "sparse-checkout",
                "set",
                "cpp/0_Introduction/vectorAddDrv",
                "cpp/0_Introduction/matrixMulDrv",
                "Common",
            ],
            check=True,
        )
    sha = subprocess.check_output(["git", "-C", SAMPLES_DIR, "rev-parse", "HEAD"], text=True).strip()
    print(f"NVIDIA/cuda-samples SHA: {sha}")
    # Verify upstream C++ files are 100% unmodified (`git diff` empty)
    diff = subprocess.check_output(["git", "-C", SAMPLES_DIR, "status", "--porcelain"], text=True).strip()
    assert diff == "", f"Upstream cuda-samples tree is dirty: {diff}"


def main():
    ensure_samples_checkout()
    os.makedirs(WORK_DIR, exist_ok=True)

    # Package LZ4-compressed fatbinaries
    va_fb = os.path.join(WORK_DIR, "vectorAdd_kernel64.fatbin")
    mm_fb = os.path.join(WORK_DIR, "matrixMul_kernel64.fatbin")
    with open(va_fb, "wb") as f:
        f.write(pack_lz4_fatbin(VECTOR_ADD_PTX))
    with open(mm_fb, "wb") as f:
        f.write(pack_lz4_fatbin(MATRIX_MUL_PTX))
    print(f"Packaged LZ4 fatbins: vectorAdd={os.path.getsize(va_fb)} B, matrixMul={os.path.getsize(mm_fb)} B")

    common_inc = os.path.join(SAMPLES_DIR, "Common")
    amdrive_inc = os.path.join(ROOT_DIR, "include")

    # 1. Build & run UNMODIFIED vectorAddDrv.cpp
    va_bin = os.path.join(WORK_DIR, "vectorAddDrv")
    va_src = os.path.join(SAMPLES_DIR, "cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp")
    subprocess.run(
        [
            "g++", "-O2", "-std=c++17", "-DAMDRIVE_CUDA_V4_CTX",
            f"-I{amdrive_inc}", f"-I{common_inc}",
            va_src,
            f"-L{DIST_LIB}", f"-Wl,-rpath,{DIST_LIB}", "-lcuda", "-lm",
            "-o", va_bin,
        ],
        check=True,
    )
    print("\n=== ldd vectorAddDrv ===")
    subprocess.run(["ldd", va_bin], check=True)
    print("\n=== RUN UNMODIFIED NVIDIA/cuda-samples vectorAddDrv ON RX 590 GME ===")
    r1 = subprocess.run([va_bin], cwd=WORK_DIR, text=True, capture_output=True)
    print(r1.stdout)
    if r1.stderr:
        print(r1.stderr)
    assert r1.returncode == 0 and "Result = PASS" in r1.stdout, f"vectorAddDrv failed: rc={r1.returncode}"

    # 2. Build & run UNMODIFIED matrixMulDrv.cpp
    mm_bin = os.path.join(WORK_DIR, "matrixMulDrv")
    mm_src = os.path.join(SAMPLES_DIR, "cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp")
    mm_inc = os.path.join(SAMPLES_DIR, "cpp/0_Introduction/matrixMulDrv")
    subprocess.run(
        [
            "g++", "-O2", "-std=c++17", "-DAMDRIVE_CUDA_V4_CTX",
            f"-I{amdrive_inc}", f"-I{common_inc}", f"-I{mm_inc}",
            mm_src,
            f"-L{DIST_LIB}", f"-Wl,-rpath,{DIST_LIB}", "-lcuda", "-lm",
            "-o", mm_bin,
        ],
        check=True,
    )
    print("\n=== RUN UNMODIFIED NVIDIA/cuda-samples matrixMulDrv ON RX 590 GME ===")
    r2 = subprocess.run([mm_bin], cwd=WORK_DIR, text=True, capture_output=True)
    print(r2.stdout)
    if r2.stderr:
        print(r2.stderr)
    assert r2.returncode == 0 and "Result = PASS" in r2.stdout, f"matrixMulDrv failed: rc={r2.returncode}"

    print("\n[MILESTONE C PASS] Both unmodified NVIDIA/cuda-samples Driver API apps passed on RX 590 GME via dist/lib/libcuda.so.1!")


if __name__ == "__main__":
    main()
