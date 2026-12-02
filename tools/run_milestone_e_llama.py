#!/usr/bin/env python3
"""
Milestone E (`llama.cpp`) Host Toolchain Probe, Compatibility Audit, CPU Baseline,
and Standalone `ggml-cuda`-Style Operator Validation Harness for AMDRIVE.

Honesty & Reporting Policy:
1. Unmodified upstream `ggml-org/llama.cpp` Milestone E (`-DGGML_CUDA=ON` vs
   `-DGGML_VULKAN=ON` vs CPU) is ONLY marked `PASS` if a real CUDA-to-PTX compiler
   (`nvcc` or NVPTX-capable `clang++`) compiles unmodified upstream `llama.cpp`
   and runs `llama-completion` / `llama-bench` against `dist/lib/` with verified
   token/logit agreement on RX 590 GME (`gfx803`).
2. When no CUDA-to-PTX compiler exists on the host (and unauthorized package
   installation is forbidden), Milestone E is honestly reported as `BLOCKED`,
   together with exact missing Ubuntu packages, exact CMake flags, and exact PTX
   compilation gap counts from real NVCC `sm_61` PTX 7.8 modules.
3. The standalone `ggml-cuda`-style differential validation suite (`Q4_0xQ8_1`
   and `Q8_0xQ8_1` and `Q4_1xQ8_1` via `dp4a.s32.s32` + Warp-32 `shfl.sync`,
   Warp-32 `RMSNorm`, `RoPE`, Warp-32 Causal `Softmax`, `cublasLtMatmul`,
   `cublasGemmStridedBatchedEx`, and `SmolLM2-135M` real GGUF Layer-0 weights)
   is explicitly labeled `STANDALONE_OPERATOR_VALIDATION` and is NEVER
   conflated with unmodified `llama-cli` Milestone E.
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp.git"
PINNED_LLAMA_COMMIT = "ee4671584cbb7da8a281e7ee846c61083fb63f58"

SMOLLM2_FILENAME = "SmolLM2-135M-Instruct-Q4_0.gguf"
SMOLLM2_URL = (
    "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/"
    + SMOLLM2_FILENAME
)
SMOLLM2_SHA256 = "bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03"

DETERMINISTIC_PROMPT = (
    "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
)

WORK_BASE = Path("/tmp/amdrive-llama-e")
ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_LIB = ROOT_DIR / "dist" / "lib"
INCLUDE_DIR = ROOT_DIR / "include"

LMSTUDIO_GGML_CUDA = Path(
    "/home/ngson/.lmstudio/extensions/backends/"
    "llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.83.0/libggml-cuda.so"
)

CUDA_CMAKE_FLAGS = [
    "-DGGML_CUDA=ON",
    "-DCMAKE_CUDA_ARCHITECTURES=61-virtual",
    "-DGGML_CUDA_GRAPHS=OFF",
    "-DGGML_CUDA_NO_VMM=ON",
    "-DGGML_CUDA_NO_PEER_COPY=ON",
    "-DGGML_CUDA_NCCL=OFF",
    "-DLLAMA_OPENSSL=OFF",
]

VULKAN_CMAKE_FLAGS = [
    "-DGGML_VULKAN=ON",
    "-DLLAMA_OPENSSL=OFF",
]


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        text=True,
        capture_output=True,
        check=check,
    )


def first_line(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s:
            return s
    return ""


def probe_host_toolchain() -> dict[str, Any]:
    """Read-only probe of host compilers, Vulkan headers/tools, and staged dist/lib."""
    cmds = [
        "nvcc",
        "ptxas",
        "clang",
        "clang++",
        "gcc",
        "g++",
        "cmake",
        "ninja",
        "make",
        "glslc",
        "glslangValidator",
        "spirv-val",
        "llc",
        "curl",
        "wget",
        "vulkaninfo",
    ]
    found: dict[str, dict[str, Any]] = {}
    for c in cmds:
        path = shutil.which(c)
        if path:
            res = run_cmd([path, "--version"], check=False)
            ver = first_line(res.stdout or res.stderr)
            found[c] = {"present": True, "path": path, "version": ver}
        else:
            found[c] = {"present": False, "path": None, "version": None}

    # Check if an emsdk or hidden clang++ exists and whether ANY clang supports nvptx64
    emsdk_clang = Path(
        "/home/ngson/.local/share/catchim-toolchains/emsdk/upstream/bin/clang++"
    )
    clang_candidates = []
    if found["clang++"]["present"]:
        clang_candidates.append(Path(found["clang++"]["path"]))
    if emsdk_clang.exists():
        clang_candidates.append(emsdk_clang)

    nvptx_clang: str | None = None
    extra_clangs: list[dict[str, Any]] = []
    for cc in clang_candidates:
        targets_res = run_cmd([str(cc), "--print-targets"], check=False)
        targets_txt = (targets_res.stdout or "") + (targets_res.stderr or "")
        has_nvptx = "nvptx64" in targets_txt
        ver_res = run_cmd([str(cc), "--version"], check=False)
        extra_clangs.append(
            {
                "path": str(cc),
                "version": first_line(ver_res.stdout or ver_res.stderr),
                "has_nvptx64": has_nvptx,
            }
        )
        if has_nvptx and nvptx_clang is None:
            nvptx_clang = str(cc)

    vulkan_core_h = Path("/usr/include/vulkan/vulkan_core.h").exists()
    spirv_headers = any(
        p.exists()
        for p in [
            Path("/usr/include/spirv/unified1/spirv.h"),
            Path("/usr/share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake"),
            Path("/usr/lib/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake"),
        ]
    )
    cuda_dirs = [str(p) for p in sorted(Path("/usr/local").glob("cuda*"))]

    has_cuda_ptx_compiler = bool(found["nvcc"]["present"] or nvptx_clang)
    has_vulkan_build_deps = bool(
        found["glslc"]["present"] and vulkan_core_h and spirv_headers
    )

    missing_cuda_pkgs = []
    if not found["nvcc"]["present"]:
        missing_cuda_pkgs.extend(["nvidia-cuda-toolkit", "g++-13"])
    missing_vulkan_pkgs = []
    if not vulkan_core_h:
        missing_vulkan_pkgs.append("libvulkan-dev")
    if not found["glslc"]["present"]:
        missing_vulkan_pkgs.append("glslc")
    if not spirv_headers:
        missing_vulkan_pkgs.append("spirv-headers")

    return {
        "commands": found,
        "extra_clangs": extra_clangs,
        "nvptx_clang": nvptx_clang,
        "cuda_dirs": cuda_dirs,
        "vulkan_core_h": vulkan_core_h,
        "spirv_headers": spirv_headers,
        "has_cuda_ptx_compiler": has_cuda_ptx_compiler,
        "has_vulkan_build_deps": has_vulkan_build_deps,
        "missing_cuda_packages": missing_cuda_pkgs,
        "missing_vulkan_packages": missing_vulkan_pkgs,
        "dist_lib_exists": all(
            (DIST_LIB / lib).exists()
            for lib in [
                "libcuda.so.1",
                "libcudart.so.11.0",
                "libcublas.so.11",
                "libcublasLt.so.11",
            ]
        ),
    }


def ensure_llama_cpp() -> Path:
    llama_dir = WORK_BASE / "llama.cpp"
    WORK_BASE.mkdir(parents=True, exist_ok=True)
    if not (llama_dir / ".git").exists():
        run_cmd(["git", "clone", "--depth", "1", LLAMA_CPP_REPO, str(llama_dir)])
    sha = run_cmd(["git", "-C", str(llama_dir), "rev-parse", "HEAD"]).stdout.strip()
    dirty = run_cmd(
        ["git", "-C", str(llama_dir), "status", "--porcelain"]
    ).stdout.strip()
    if dirty:
        raise RuntimeError(f"Transient llama.cpp tree is dirty: {dirty}")
    return llama_dir


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def ensure_smollm2_gguf() -> Path:
    models_dir = WORK_BASE / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = models_dir / SMOLLM2_FILENAME
    if not gguf_path.exists():
        print(f"Downloading {SMOLLM2_FILENAME} to {gguf_path}...")
        req = urllib.request.Request(
            SMOLLM2_URL, headers={"User-Agent": "amdrive-milestone-e/1.0"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp, open(
            gguf_path, "wb"
        ) as out:
            shutil.copyfileobj(resp, out)
    digest = sha256_file(gguf_path)
    if digest != SMOLLM2_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch for {gguf_path}: got {digest}, expected {SMOLLM2_SHA256}"
        )
    return gguf_path


def nm_defined_symbols(so_path: Path) -> set[str]:
    out = run_cmd(["nm", "-D", "--defined-only", str(so_path)]).stdout
    syms: set[str] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in ("T", "W"):
            syms.add(parts[2].split("@")[0])
    return syms


def lz4_decompress_block(src: bytes, expected_len: int) -> bytes:
    out = bytearray()
    i = 0
    n = len(src)
    while i < n:
        token = src[i]
        i += 1
        lit_len = token >> 4
        if lit_len == 15:
            while i < n:
                b = src[i]
                i += 1
                lit_len += b
                if b != 255:
                    break
        out.extend(src[i : i + lit_len])
        i += lit_len
        if i >= n or len(out) >= expected_len:
            break
        offset = src[i] | (src[i + 1] << 8)
        i += 2
        if offset == 0:
            break
        match_len = (token & 0x0F) + 4
        if (token & 0x0F) == 15:
            while i < n:
                b = src[i]
                i += 1
                match_len += b
                if b != 255:
                    break
        start = len(out) - offset
        for k in range(match_len):
            out.append(out[start + k])
    return bytes(out[:expected_len])


def lz4_compress_block(data: bytes) -> bytes:
    """Pure-Python RFC LZ4 block compressor for packaging spec-compliant fatbinaries."""
    out = bytearray()
    n = len(data)
    anchor = 0
    ip = 0
    table = [-1] * 4096
    mflimit = max(0, n - 12)

    def emit_len(rem: int) -> None:
        while rem >= 255:
            out.append(255)
            rem -= 255
        out.append(rem)

    while ip < mflimit:
        v = struct.unpack_from("<I", data, ip)[0]
        h = ((v * 2654435761) & 0xFFFFFFFF) >> 20
        cand = table[h]
        table[h] = ip
        if (
            cand >= 0
            and 0 < (ip - cand) <= 65535
            and data[cand : cand + 4] == data[ip : ip + 4]
        ):
            mlen = 4
            max_m = (n - 5) - ip
            while mlen < max_m and data[cand + mlen] == data[ip + mlen]:
                mlen += 1
            lit_len = ip - anchor
            m_extra = mlen - 4
            out.append((min(lit_len, 15) << 4) | min(m_extra, 15))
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
    raw = ptx_text.encode("utf-8")
    comp = lz4_compress_block(raw)
    padded_len = (len(comp) + 7) & ~7
    ehdr = bytearray(64)
    struct.pack_into("<HHIQ", ehdr, 0, 1, 0x0101, 64, padded_len)
    struct.pack_into("<I", ehdr, 16, len(comp))
    struct.pack_into("<I", ehdr, 28, 61)
    struct.pack_into("<Q", ehdr, 40, 0x2000)
    struct.pack_into("<Q", ehdr, 56, len(raw))
    entries = bytes(ehdr) + comp + bytes(padded_len - len(comp))
    hdr = struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(entries))
    return hdr + entries


def audit_dist_lib_and_ggml_cuda(
    llama_dir: Path, *, probe_fatbins: bool
) -> dict[str, Any]:
    libs = [
        "libcuda.so.1",
        "libcudart.so.11.0",
        "libcublas.so.11",
        "libcublasLt.so.11",
    ]
    exports = {lib: nm_defined_symbols(DIST_LIB / lib) for lib in libs}
    verdef_lt = run_cmd(["readelf", "-V", str(DIST_LIB / "libcublasLt.so.11")]).stdout

    # Scan upstream ggml/src/ggml-cuda/ source files
    src_dir = llama_dir / "ggml" / "src" / "ggml-cuda"
    src_files = []
    for root, _, fnames in os.walk(src_dir):
        if "/vendors/" in root:
            continue
        for fn in fnames:
            if fn.endswith((".cu", ".cuh", ".cpp", ".h")):
                src_files.append(Path(root) / fn)

    src_calls: dict[str, set[str]] = collections.defaultdict(set)
    pat = re.compile(
        r"\b(cu[A-Z][A-Za-z0-9_]*|cuda[A-Z][A-Za-z0-9_]*|"
        r"cublasLt[A-Z][A-Za-z0-9_]*|cublas[A-Z][A-Za-z0-9_]*)\s*\("
    )
    for fp in src_files:
        txt = fp.read_text(errors="ignore")
        for m in pat.finditer(txt):
            sym = m.group(1)
            if sym.startswith("cublasLt"):
                src_calls["libcublasLt.so.11"].add(sym)
            elif sym.startswith("cublas"):
                if not sym.endswith("_t"):
                    src_calls["libcublas.so.11"].add(sym)
            elif sym.startswith("cuda"):
                if not sym.endswith("_t"):
                    src_calls["libcudart.so.11.0"].add(sym)
            elif sym.startswith("cu"):
                if sym not in ("cuBLAS", "cuDNN", "cuRAND") and not sym.endswith("_t"):
                    src_calls["libcuda.so.1"].add(sym)

    source_coverage: dict[str, Any] = {}
    for lib in libs:
        req = src_calls[lib]
        cur_with_v2 = exports[lib] | {
            s[:-3] for s in exports[lib] if s.endswith("_v2")
        }
        covered = sorted(req & cur_with_v2)
        missing = sorted(req - cur_with_v2)
        source_coverage[lib] = {
            "required": len(req),
            "covered": len(covered),
            "missing": missing,
        }

    prebuilt_probe: dict[str, Any] = {"present": LMSTUDIO_GGML_CUDA.exists()}
    if LMSTUDIO_GGML_CUDA.exists():
        nm_u = run_cmd(["nm", "-D", "-u", str(LMSTUDIO_GGML_CUDA)]).stdout
        needed: dict[str, set[str]] = collections.defaultdict(set)
        for line in nm_u.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "U":
                raw = parts[1]
                if "@" in raw:
                    sym, ver = raw.split("@", 1)
                    if ver in ("libcudart.so.11.0", "libcublas.so.11", "libcublasLt.so.11"):
                        needed[ver].add(sym)
                elif raw.startswith("cu") and len(raw) > 2 and raw[2].isupper():
                    needed["libcuda.so.1"].add(raw)

        elf_cov: dict[str, Any] = {}
        for lib in libs:
            req = needed[lib]
            cur = exports[lib]
            elf_cov[lib] = {
                "required": len(req),
                "covered": len(req & cur),
                "missing": sorted(req - cur),
            }
        prebuilt_probe["elf_symbol_coverage"] = elf_cov

        # Subprocess dlopen(RTLD_NOW) probe against dist/lib
        dl_code = (
            "import ctypes, os\n"
            f"for p in { [str(DIST_LIB / l) for l in libs] + [str(LMSTUDIO_GGML_CUDA.parent / 'libggml-base.so')] }:\n"
            "    ctypes.CDLL(p, mode=os.RTLD_NOW | os.RTLD_GLOBAL)\n"
            f"ctypes.CDLL({str(LMSTUDIO_GGML_CUDA)!r}, mode=os.RTLD_NOW | os.RTLD_GLOBAL)\n"
            "print('DLOPEN_OK')\n"
        )
        dl_res = run_cmd([sys.executable, "-c", dl_code], check=False)
        prebuilt_probe["dlopen_rtld_now_ok"] = "DLOPEN_OK" in dl_res.stdout
        prebuilt_probe["dlopen_rtld_now_error"] = first_line(
            dl_res.stderr.splitlines()[-1] if dl_res.stderr else ""
        )

        if probe_fatbins:
            sw = run_cmd(["readelf", "-SW", str(LMSTUDIO_GGML_CUDA)]).stdout
            off = sz = 0
            for line in sw.splitlines():
                if ".nv_fatbin" in line:
                    parts = line.split()
                    idx = parts.index(".nv_fatbin")
                    off = int(parts[idx + 3], 16)
                    sz = int(parts[idx + 4], 16)
                    break

            libcuda = ctypes.CDLL(str(DIST_LIB / "libcuda.so.1"), mode=os.RTLD_GLOBAL)
            libcuda.cuModuleLoadData.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
            ]
            libcuda.cuModuleLoadData.restype = ctypes.c_int
            libcuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
            libcuda.cuModuleUnload.restype = ctypes.c_int

            assert libcuda.cuInit(0) == 0
            dev = ctypes.c_int(0)
            assert libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
            ctx = ctypes.c_void_p()
            assert libcuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0

            with open(LMSTUDIO_GGML_CUDA, "rb") as f:
                f.seek(off)
                data = f.read(sz)

            pos = 0
            total = 0
            ok = 0
            errs: collections.Counter[int] = collections.Counter()
            while pos + 16 <= len(data):
                magic, _, hdr_size, fat_size = struct.unpack_from("<IHHQ", data, pos)
                if magic != 0xBA55ED50:
                    pos += 8
                    continue
                total += 1
                end = pos + hdr_size + fat_size
                blob = data[pos:end]
                buf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
                mod = ctypes.c_void_p()
                rc = libcuda.cuModuleLoadData(
                    ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)
                )
                if rc == 0:
                    ok += 1
                    libcuda.cuModuleUnload(mod)
                else:
                    errs[rc] += 1
                pos = (end + 7) & ~7
            libcuda.cuCtxDestroy_v2(ctx)
            prebuilt_probe["fatbin_cuModuleLoadData"] = {
                "total_containers": total,
                "passed": ok,
                "error_counts": {str(k): v for k, v in errs.items()},
            }

    return {
        "export_counts": {lib: len(syms) for lib, syms in exports.items()},
        "cublasLt_verdef_present": "libcublasLt.so.11" in verdef_lt,
        "upstream_source_files_scanned": len(src_files),
        "upstream_source_coverage": source_coverage,
        "prebuilt_ggml_cuda_probe": prebuilt_probe,
    }


def build_and_run_cpu_baseline(
    llama_dir: Path, gguf_path: Path, *, skip_build: bool
) -> dict[str, Any]:
    build_dir = WORK_BASE / "build-cpu-static"
    comp_bin = build_dir / "bin" / "llama-completion"
    bench_bin = build_dir / "bin" / "llama-bench"

    if not (skip_build and comp_bin.exists() and bench_bin.exists()):
        run_cmd(
            [
                "cmake",
                "-S",
                str(llama_dir),
                "-B",
                str(build_dir),
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_SHARED_LIBS=OFF",
                "-DGGML_CUDA=OFF",
                "-DGGML_VULKAN=OFF",
                "-DGGML_OPENMP=ON",
                "-DLLAMA_OPENSSL=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_SERVER=OFF",
                "-DLLAMA_BUILD_TOOLS=ON",
                "-DLLAMA_BUILD_APP=OFF",
            ]
        )
        run_cmd(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--target",
                "llama-completion",
                "llama-bench",
                "-j",
                str(os.cpu_count() or 8),
            ]
        )

    ver_proc = run_cmd([str(comp_bin), "--version"], check=False)
    ver_txt = " | ".join(
        line.strip()
        for line in (ver_proc.stdout + "\n" + ver_proc.stderr).splitlines()
        if line.strip()
    )
    comp_res = subprocess.run(
        [
            str(comp_bin),
            "-m",
            str(gguf_path),
            "-p",
            DETERMINISTIC_PROMPT,
            "-n",
            "32",
            "-s",
            "42",
            "--temp",
            "0",
            "--no-conversation",
            "--no-display-prompt",
        ],
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        check=True,
    )
    bench_res = run_cmd(
        [
            str(bench_bin),
            "-m",
            str(gguf_path),
            "-p",
            "64,128",
            "-n",
            "32,64",
            "-r",
            "3",
            "-o",
            "json",
        ]
    )
    bench_rows = json.loads(bench_res.stdout)
    bench_summary = [
        {
            "n_prompt": r.get("n_prompt"),
            "n_gen": r.get("n_gen"),
            "avg_ts": round(r.get("avg_ts", 0.0), 2),
            "stddev_ts": round(r.get("stddev_ts", 0.0), 2),
        }
        for r in bench_rows
    ]

    return {
        "status": "BUILD_PASS",
        "version": ver_txt,
        "completion_stdout": comp_res.stdout.strip(),
        "completion_stderr_tail": "\n".join(comp_res.stderr.splitlines()[-10:]),
        "llama_bench": bench_summary,
    }


def try_build_and_run_unmodified_cuda(
    llama_dir: Path, gguf_path: Path, toolchain: dict[str, Any]
) -> dict[str, Any]:
    if not toolchain["has_cuda_ptx_compiler"]:
        return {
            "status": "BLOCKED",
            "reason": (
                "No CUDA-to-PTX compiler (`nvcc` or NVPTX-capable `clang++`) on host; "
                "cannot compile upstream `ggml-cuda` `.cu` kernels without operator "
                "approval to install `nvidia-cuda-toolkit` + `g++-13`."
            ),
            "missing_packages": toolchain["missing_cuda_packages"],
            "recommended_cmake_flags": CUDA_CMAKE_FLAGS,
        }

    build_dir = WORK_BASE / "build-cuda"
    cmake_args = [
        "cmake",
        "-S",
        str(llama_dir),
        "-B",
        str(build_dir),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        *CUDA_CMAKE_FLAGS,
        f"-DCUDAToolkit_ROOT={DIST_LIB.parent}",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=OFF",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_BUILD_APP=OFF",
    ]
    if shutil.which("g++-13"):
        cmake_args.append("-DCMAKE_CUDA_HOST_COMPILER=g++-13")
    cfg = subprocess.run(cmake_args, text=True, capture_output=True)
    if cfg.returncode != 0:
        return {
            "status": "FAILED",
            "stage": "cmake_configure",
            "stderr": cfg.stderr[-2000:],
        }
    bld = subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--target",
            "llama-completion",
            "llama-bench",
            "-j",
            str(os.cpu_count() or 8),
        ],
        text=True,
        capture_output=True,
    )
    if bld.returncode != 0:
        return {
            "status": "FAILED",
            "stage": "cmake_build",
            "stderr": bld.stderr[-2000:],
        }

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{DIST_LIB}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    comp_bin = build_dir / "bin" / "llama-completion"
    comp = subprocess.run(
        [
            str(comp_bin),
            "-m",
            str(gguf_path),
            "-ngl",
            "99",
            "-p",
            DETERMINISTIC_PROMPT,
            "-n",
            "32",
            "-s",
            "42",
            "--temp",
            "0",
            "--no-conversation",
            "--no-display-prompt",
        ],
        stdin=subprocess.DEVNULL,
        env=env,
        text=True,
        capture_output=True,
    )
    if comp.returncode != 0:
        return {
            "status": "FAILED",
            "stage": "runtime",
            "returncode": comp.returncode,
            "stderr": comp.stderr[-2000:],
        }
    return {
        "status": "VULKAN_HARDWARE_PASS",
        "completion_stdout": comp.stdout.strip(),
        "completion_stderr_tail": "\n".join(comp.stderr.splitlines()[-10:]),
    }


def try_build_and_run_unmodified_vulkan(
    llama_dir: Path, gguf_path: Path, toolchain: dict[str, Any]
) -> dict[str, Any]:
    if not toolchain["has_vulkan_build_deps"]:
        return {
            "status": "BLOCKED",
            "reason": (
                "Host lacks Vulkan build dependencies (`glslc`, `libvulkan-dev` / "
                "`vulkan_core.h`, `spirv-headers`); cannot compile `ggml-vulkan`."
            ),
            "missing_packages": toolchain["missing_vulkan_packages"],
            "recommended_cmake_flags": VULKAN_CMAKE_FLAGS,
        }

    build_dir = WORK_BASE / "build-vulkan"
    cfg = subprocess.run(
        [
            "cmake",
            "-S",
            str(llama_dir),
            "-B",
            str(build_dir),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF",
            *VULKAN_CMAKE_FLAGS,
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=OFF",
            "-DLLAMA_BUILD_TOOLS=ON",
            "-DLLAMA_BUILD_APP=OFF",
        ],
        text=True,
        capture_output=True,
    )
    if cfg.returncode != 0:
        return {"status": "FAILED", "stage": "cmake_configure", "stderr": cfg.stderr[-2000:]}
    bld = subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--target",
            "llama-completion",
            "llama-bench",
            "-j",
            str(os.cpu_count() or 8),
        ],
        text=True,
        capture_output=True,
    )
    if bld.returncode != 0:
        return {"status": "FAILED", "stage": "cmake_build", "stderr": bld.stderr[-2000:]}
    comp = subprocess.run(
        [
            str(build_dir / "bin" / "llama-completion"),
            "-m",
            str(gguf_path),
            "-ngl",
            "99",
            "-p",
            DETERMINISTIC_PROMPT,
            "-n",
            "32",
            "-s",
            "42",
            "--temp",
            "0",
            "--no-conversation",
            "--no-display-prompt",
        ],
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
    )
    if comp.returncode != 0:
        return {"status": "FAILED", "stage": "runtime", "stderr": comp.stderr[-2000:]}
    return {
        "status": "VULKAN_HARDWARE_PASS",
        "completion_stdout": comp.stdout.strip(),
        "completion_stderr_tail": "\n".join(comp.stderr.splitlines()[-10:]),
    }


def extract_smollm2_layer0_blob(gguf_path: Path, out_bin: Path) -> dict[str, Any]:
    """Reads actual SmolLM2-135M Layer-0 quantized weights & norms from GGUF."""
    with open(gguf_path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def rval(vt: int) -> Any:
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
            if vt in fmts:
                sz = struct.calcsize(fmts[vt])
                return struct.unpack(fmts[vt], f.read(sz))[0]
            if vt == 8:
                return rstr()
            if vt == 9:
                et = struct.unpack("<I", f.read(4))[0]
                cnt = struct.unpack("<Q", f.read(8))[0]
                return [rval(et) for _ in range(cnt)]
            raise ValueError(f"Unsupported GGUF value type {vt}")

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            meta[k] = rval(vt)

        tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, offset)

        align = int(meta.get("general.alignment", 32))
        data_start = ((f.tell() + align - 1) // align) * align

        wanted = [
            ("token_embd.weight", 8, (576 // 32) * 34),  # row 42 of Q8_0 token_embd
            ("blk.0.attn_norm.weight", 0, 576 * 4),
            ("blk.0.attn_q.weight", 2, 576 * (576 // 32) * 18),
            ("blk.0.attn_k.weight", 2, 192 * (576 // 32) * 18),
            ("blk.0.attn_v.weight", 2, 192 * (576 // 32) * 18),
            ("blk.0.attn_output.weight", 2, 576 * (576 // 32) * 18),
            ("blk.0.ffn_norm.weight", 0, 576 * 4),
            ("blk.0.ffn_gate.weight", 2, 1536 * (576 // 32) * 18),
            ("blk.0.ffn_up.weight", 2, 1536 * (576 // 32) * 18),
            ("blk.0.ffn_down.weight", 3, 576 * (1536 // 32) * 20),
        ]
        blobs: list[bytes] = []
        summary: dict[str, Any] = {}
        for name, exp_type, nbytes in wanted:
            dims, ttype, off = tensors[name]
            assert ttype == exp_type, f"{name}: expected type {exp_type}, got {ttype}"
            extra_off = 42 * (576 // 32) * 34 if name == "token_embd.weight" else 0
            f.seek(data_start + off + extra_off)
            raw = f.read(nbytes)
            assert len(raw) == nbytes
            blobs.append(raw)
            summary[name] = {"dims": list(dims), "ggml_type": ttype, "bytes": nbytes}

    out_bin.write_bytes(b"".join(blobs))
    return summary


STANDALONE_OPS_PTX = """\
.version 7.0
.target sm_61
.address_size 64

// 1. Dequantize Q8_0 (34B: f16 d + 32x i8 qs) -> F32
// Launch: grid = n_blocks, block = 32
.visible .entry ggml_q8_0_dequant_f32(
    .param .u64 p_src,
    .param .u64 p_dst
) {
    .reg .s8 %bs<2>;
    .reg .f16 %h<2>;
    .reg .u32 %r<8>;
    .reg .s32 %rs<3>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_dst];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;

    mul.wide.u32 %rd3, %r1, 34;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;

    cvt.u64.u32 %rd5, %r2;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.s8 %bs0, [%rd4+2];
    cvt.s32.s8 %rs1, %bs0;
    cvt.rn.f32.s32 %f2, %rs1;
    mul.f32 %f3, %f2, %f1;

    shl.b32 %r4, %r1, 5;
    add.u32 %r4, %r4, %r2;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd5, %rd2, %rd3;
    st.global.f32 [%rd5], %f3;
    ret;
}

// 2. Q4_0 x Q8_1 DP4A MatVec with 2 independent 32-lane sub-warps per Wave64 CTA
// Launch: grid = ceil(M / 2), block = 64
.visible .entry ggml_q4_0_x_q8_1_dp4a_mmvq(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_nblocks
) {
    .reg .pred %p<4>;
    .reg .u16 %hu<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<24>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_m];
    ld.param.u32 %r2, [p_nblocks];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;       // warp_id in CTA (0 or 1)
    mov.u32 %r6, %laneid;      // lane in 32-lane sub-warp (0..31)
    shl.b32 %r7, %r3, 1;
    add.u32 %r7, %r7, %r5;     // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_Q40_EXIT;

    mul.lo.u32 %r8, %r7, %r2;
    mul.wide.u32 %rd4, %r8, 18;
    add.u64 %rd4, %rd1, %rd4;  // row base in W_q4_0

    mov.f32 %f1, 0.0;          // acc
    mov.u32 %r9, %r6;          // b = lane
    mov.f32 %f8, 8.0;

L_Q40_LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra L_Q40_REDUCE;

    mul.wide.u32 %rd5, %r9, 18;
    add.u64 %rd6, %rd4, %rd5;  // w_blk
    mul.wide.u32 %rd7, %r9, 36;
    add.u64 %rd8, %rd2, %rd7;  // x_blk (4B aligned)

    ld.global.f16 %h0, [%rd6];
    cvt.f32.f16 %f2, %h0;      // d4
    ld.global.f16 %h1, [%rd8];
    cvt.f32.f16 %f3, %h1;      // d8
    ld.global.f16 %h2, [%rd8+2];
    cvt.f32.f16 %f4, %h2;      // s8

    mov.s32 %rs1, 0;           // sumi = 0

    // Unroll i = 0..3 using 2-byte-aligned u16 loads for Q4_0 qs
    ld.global.u16 %hu0, [%rd6+2];
    ld.global.u16 %hu1, [%rd6+4];
    cvt.u32.u16 %r13, %hu0;
    cvt.u32.u16 %r14, %hu1;
    shl.b32 %r14, %r14, 16;
    or.b32 %r15, %r13, %r14;
    and.b32 %r16, %r15, 0x0f0f0f0f;
    shr.u32 %r17, %r15, 4;
    and.b32 %r17, %r17, 0x0f0f0f0f;
    ld.global.u32 %r18, [%rd8+4];
    ld.global.u32 %r19, [%rd8+20];
    dp4a.s32.s32 %rs1, %r16, %r18, %rs1;
    dp4a.s32.s32 %rs1, %r17, %r19, %rs1;

    ld.global.u16 %hu0, [%rd6+6];
    ld.global.u16 %hu1, [%rd6+8];
    cvt.u32.u16 %r13, %hu0;
    cvt.u32.u16 %r14, %hu1;
    shl.b32 %r14, %r14, 16;
    or.b32 %r15, %r13, %r14;
    and.b32 %r16, %r15, 0x0f0f0f0f;
    shr.u32 %r17, %r15, 4;
    and.b32 %r17, %r17, 0x0f0f0f0f;
    ld.global.u32 %r18, [%rd8+8];
    ld.global.u32 %r19, [%rd8+24];
    dp4a.s32.s32 %rs1, %r16, %r18, %rs1;
    dp4a.s32.s32 %rs1, %r17, %r19, %rs1;

    ld.global.u16 %hu0, [%rd6+10];
    ld.global.u16 %hu1, [%rd6+12];
    cvt.u32.u16 %r13, %hu0;
    cvt.u32.u16 %r14, %hu1;
    shl.b32 %r14, %r14, 16;
    or.b32 %r15, %r13, %r14;
    and.b32 %r16, %r15, 0x0f0f0f0f;
    shr.u32 %r17, %r15, 4;
    and.b32 %r17, %r17, 0x0f0f0f0f;
    ld.global.u32 %r18, [%rd8+12];
    ld.global.u32 %r19, [%rd8+28];
    dp4a.s32.s32 %rs1, %r16, %r18, %rs1;
    dp4a.s32.s32 %rs1, %r17, %r19, %rs1;

    ld.global.u16 %hu0, [%rd6+14];
    ld.global.u16 %hu1, [%rd6+16];
    cvt.u32.u16 %r13, %hu0;
    cvt.u32.u16 %r14, %hu1;
    shl.b32 %r14, %r14, 16;
    or.b32 %r15, %r13, %r14;
    and.b32 %r16, %r15, 0x0f0f0f0f;
    shr.u32 %r17, %r15, 4;
    and.b32 %r17, %r17, 0x0f0f0f0f;
    ld.global.u32 %r18, [%rd8+16];
    ld.global.u32 %r19, [%rd8+32];
    dp4a.s32.s32 %rs1, %r16, %r18, %rs1;
    dp4a.s32.s32 %rs1, %r17, %r19, %rs1;

    cvt.rn.f32.s32 %f5, %rs1;
    mul.f32 %f6, %f5, %f3;
    mul.f32 %f7, %f4, %f8;
    sub.f32 %f6, %f6, %f7;
    fma.rn.f32 %f1, %f2, %f6, %f1;

    add.u32 %r9, %r9, 32;
    bra L_Q40_LOOP;

L_Q40_REDUCE:
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;

    setp.eq.u32 %p3, %r6, 0;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd10, %rd3, %rd9;
    @%p3 st.global.f32 [%rd10], %f1;
L_Q40_EXIT:
    ret;
}

// 3. Q4_1 x Q8_1 DP4A MatVec (20B block: f16 d + f16 m + 16B qs, 4B aligned)
// Launch: grid = ceil(M / 2), block = 64
.visible .entry ggml_q4_1_x_q8_1_dp4a_mmvq(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_nblocks
) {
    .reg .pred %p<4>;
    .reg .f16 %h<5>;
    .reg .u32 %r<22>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_m];
    ld.param.u32 %r2, [p_nblocks];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    mov.u32 %r6, %laneid;
    shl.b32 %r7, %r3, 1;
    add.u32 %r7, %r7, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_Q41_EXIT;

    mul.lo.u32 %r8, %r7, %r2;
    mul.wide.u32 %rd4, %r8, 20;
    add.u64 %rd4, %rd1, %rd4;
    mov.f32 %f1, 0.0;
    mov.u32 %r9, %r6;

L_Q41_LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra L_Q41_REDUCE;

    mul.wide.u32 %rd5, %r9, 20;
    add.u64 %rd6, %rd4, %rd5;
    mul.wide.u32 %rd7, %r9, 36;
    add.u64 %rd8, %rd2, %rd7;

    ld.global.f16 %h0, [%rd6];
    cvt.f32.f16 %f2, %h0;      // d4
    ld.global.f16 %h1, [%rd6+2];
    cvt.f32.f16 %f3, %h1;      // m4
    ld.global.f16 %h2, [%rd8];
    cvt.f32.f16 %f4, %h2;      // d8
    ld.global.f16 %h3, [%rd8+2];
    cvt.f32.f16 %f5, %h3;      // s8

    mov.s32 %rs1, 0;

    ld.global.u32 %r15, [%rd6+4];
    and.b32 %r16, %r15, 0x0f0f0f0f;
    shr.u32 %r17, %r15, 4;
    and.b32 %r17, %r17, 0x0f0f0f0f;
    ld.global.u32 %r18, [%rd8+4];
    ld.global.u32 %r19, [%rd8+20];
    dp4a.s32.s32 %rs1, %r16, %r18, %rs1;
    dp4a.s32.s32 %rs1, %r17, %r19, %rs1;

    ld.global.u32 %r15, [%rd6+8];
    and.b32 %r16, %r15, 0x0f0f0f0f;
    shr.u32 %r17, %r15, 4;
    and.b32 %r17, %r17, 0x0f0f0f0f;
    ld.global.u32 %r18, [%rd8+8];
    ld.global.u32 %r19, [%rd8+24];
    dp4a.s32.s32 %rs1, %r16, %r18, %rs1;
    dp4a.s32.s32 %rs1, %r17, %r19, %rs1;

    ld.global.u32 %r15, [%rd6+12];
    and.b32 %r16, %r15, 0x0f0f0f0f;
    shr.u32 %r17, %r15, 4;
    and.b32 %r17, %r17, 0x0f0f0f0f;
    ld.global.u32 %r18, [%rd8+12];
    ld.global.u32 %r19, [%rd8+28];
    dp4a.s32.s32 %rs1, %r16, %r18, %rs1;
    dp4a.s32.s32 %rs1, %r17, %r19, %rs1;

    ld.global.u32 %r15, [%rd6+16];
    and.b32 %r16, %r15, 0x0f0f0f0f;
    shr.u32 %r17, %r15, 4;
    and.b32 %r17, %r17, 0x0f0f0f0f;
    ld.global.u32 %r18, [%rd8+16];
    ld.global.u32 %r19, [%rd8+32];
    dp4a.s32.s32 %rs1, %r16, %r18, %rs1;
    dp4a.s32.s32 %rs1, %r17, %r19, %rs1;

    cvt.rn.f32.s32 %f6, %rs1;
    mul.f32 %f7, %f2, %f4;
    fma.rn.f32 %f1, %f6, %f7, %f1;
    fma.rn.f32 %f1, %f3, %f5, %f1;

    add.u32 %r9, %r9, 32;
    bra L_Q41_LOOP;

L_Q41_REDUCE:
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;

    setp.eq.u32 %p3, %r6, 0;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd10, %rd3, %rd9;
    @%p3 st.global.f32 [%rd10], %f1;
L_Q41_EXIT:
    ret;
}

// 4. Q8_0 x Q8_1 DP4A MatVec (34B block: f16 d + 32B i8 qs, 2B-aligned u16 loads)
// Launch: grid = ceil(M / 2), block = 64
.visible .entry ggml_q8_0_x_q8_1_dp4a_mmvq(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_nblocks
) {
    .reg .pred %p<4>;
    .reg .u16 %hu<4>;
    .reg .f16 %h<3>;
    .reg .u32 %r<22>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_m];
    ld.param.u32 %r2, [p_nblocks];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    mov.u32 %r6, %laneid;
    shl.b32 %r7, %r3, 1;
    add.u32 %r7, %r7, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_Q80_EXIT;

    mul.lo.u32 %r8, %r7, %r2;
    mul.wide.u32 %rd4, %r8, 34;
    add.u64 %rd4, %rd1, %rd4;
    mov.f32 %f1, 0.0;
    mov.u32 %r9, %r6;

L_Q80_LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra L_Q80_REDUCE;

    mul.wide.u32 %rd5, %r9, 34;
    add.u64 %rd6, %rd4, %rd5;
    mul.wide.u32 %rd7, %r9, 36;
    add.u64 %rd8, %rd2, %rd7;

    ld.global.f16 %h0, [%rd6];
    cvt.f32.f16 %f2, %h0;      // dw
    ld.global.f16 %h1, [%rd8];
    cvt.f32.f16 %f3, %h1;      // dx

    mov.s32 %rs1, 0;
    mov.u32 %r12, 0;
L_Q80_I:
    setp.ge.u32 %p3, %r12, 8;
    @%p3 bra L_Q80_I_DONE;

    shl.b32 %r13, %r12, 2;     // 4 * i
    cvt.u64.u32 %rd9, %r13;
    add.u64 %rd10, %rd6, %rd9;
    ld.global.u16 %hu0, [%rd10+2];
    ld.global.u16 %hu1, [%rd10+4];
    cvt.u32.u16 %r14, %hu0;
    cvt.u32.u16 %r15, %hu1;
    shl.b32 %r15, %r15, 16;
    or.b32 %r16, %r14, %r15;
    add.u64 %rd11, %rd8, %rd9;
    ld.global.u32 %r17, [%rd11+4];
    dp4a.s32.s32 %rs1, %r16, %r17, %rs1;

    add.u32 %r12, %r12, 1;
    bra L_Q80_I;
L_Q80_I_DONE:
    cvt.rn.f32.s32 %f4, %rs1;
    mul.f32 %f5, %f2, %f3;
    fma.rn.f32 %f1, %f4, %f5, %f1;

    add.u32 %r9, %r9, 32;
    bra L_Q80_LOOP;

L_Q80_REDUCE:
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f9;

    setp.eq.u32 %p3, %r6, 0;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd10, %rd3, %rd9;
    @%p3 st.global.f32 [%rd10], %f1;
L_Q80_EXIT:
    ret;
}

// 5. Warp-32 RMSNorm (block = 64 = 2 sub-warps, intra-warp shfl.sync + 2-float LDS merge)
// Launch: grid = S (rows), block = 64
.visible .entry ggml_rms_norm_warp32_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_d,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 s_warp[2];
    .reg .pred %p<5>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_d];
    ld.param.f32 %f1, [p_eps];

    mov.u32 %r2, %ctaid.x;     // row
    mov.u32 %r3, %tid.x;       // 0..63
    shr.u32 %r4, %r3, 5;       // warp_id (0 or 1)
    mov.u32 %r5, %laneid;      // 0..31
    mul.lo.u32 %r6, %r2, %r1;  // row_base

    mov.f32 %f2, 0.0;
    mov.u32 %r7, %r3;
L_RMS_SUM:
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_RMS_SHFL;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.f32 %f3, [%rd4];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r7, %r7, 64;
    bra L_RMS_SUM;

L_RMS_SHFL:
    shfl.sync.bfly.b32 %f9, %f2, 16, 31, 0xffffffff;
    add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 8, 31, 0xffffffff;
    add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 4, 31, 0xffffffff;
    add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 2, 31, 0xffffffff;
    add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 1, 31, 0xffffffff;
    add.f32 %f2, %f2, %f9;

    mov.u32 %r9, s_warp;
    shl.b32 %r10, %r4, 2;
    add.u32 %r10, %r9, %r10;
    setp.eq.u32 %p2, %r5, 0;
    @%p2 st.shared.f32 [%r10], %f2;
    bar.sync 0;

    ld.shared.f32 %f4, [%r9];
    ld.shared.f32 %f5, [%r9+4];
    add.f32 %f4, %f4, %f5;
    cvt.rn.f32.u32 %f6, %r1;
    div.rn.f32 %f4, %f4, %f6;
    add.f32 %f4, %f4, %f1;
    rsqrt.approx.f32 %f4, %f4; // inv_rms

    mov.u32 %r7, %r3;
L_RMS_NORM:
    setp.ge.u32 %p4, %r7, %r1;
    @%p4 bra L_RMS_DONE;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd3, %rd4;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd7, %rd2, %rd7;
    ld.global.f32 %f3, [%rd5];
    ld.global.f32 %f7, [%rd7];
    mul.f32 %f8, %f3, %f4;
    mul.f32 %f8, %f8, %f7;
    st.global.f32 [%rd6], %f8;
    add.u32 %r7, %r7, 64;
    bra L_RMS_NORM;
L_RMS_DONE:
    ret;
}

// 6. Multi-head RoPE (ROPE_TYPE_NORM adjacent pairs, Dh = 64, theta_base = 100000.0)
// Launch: grid = S * H, block = 32
.visible .entry ggml_rope_norm_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_h,
    .param .u32 p_dh,
    .param .u32 p_pos_off,
    .param .f32 p_theta_base
) {
    .reg .u32 %r<10>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [p_h];
    ld.param.u32 %r2, [p_dh];
    ld.param.u32 %r3, [p_pos_off];
    ld.param.f32 %f1, [p_theta_base];

    mov.u32 %r4, %ctaid.x;     // s * H + h
    mov.u32 %r5, %tid.x;       // pair index (0 .. Dh/2 - 1)
    div.u32 %r6, %r4, %r1;     // s_idx
    add.u32 %r6, %r6, %r3;     // pos

    mul.lo.u32 %r7, %r4, %r2;  // base element
    shl.b32 %r8, %r5, 1;       // 2 * pair
    add.u32 %r7, %r7, %r8;
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;

    // inv_freq = exp2(- (2*pair / Dh) * log2(theta_base))
    cvt.rn.f32.u32 %f2, %r8;   // 2 * pair
    cvt.rn.f32.u32 %f3, %r2;   // Dh
    div.rn.f32 %f4, %f2, %f3;
    lg2.approx.f32 %f5, %f1;
    neg.f32 %f4, %f4;
    mul.f32 %f4, %f4, %f5;
    ex2.approx.f32 %f6, %f4;

    cvt.rn.f32.u32 %f7, %r6;   // pos
    mul.f32 %f8, %f7, %f6;     // angle
    cos.approx.f32 %f9, %f8;   // cos
    sin.approx.f32 %f10, %f8;  // sin

    ld.global.f32 %f11, [%rd4];
    ld.global.f32 %f12, [%rd4+4];
    mul.f32 %f13, %f11, %f9;
    neg.f32 %f2, %f12;
    fma.rn.f32 %f13, %f2, %f10, %f13;
    st.global.f32 [%rd5], %f13;

    mul.f32 %f13, %f11, %f10;
    fma.rn.f32 %f13, %f12, %f9, %f13;
    st.global.f32 [%rd5+4], %f13;
    ret;
}

// 7. Causal Masked Warp-32 Softmax over rows of length S <= 64 (block = 64 = 2 sub-warps)
// Grid: H * S, Block: 64
.visible .entry ggml_softmax_causal_warp32_f32(
    .param .u64 p_buf,
    .param .u32 p_s,
    .param .f32 p_scale
) {
    .shared .align 4 .f32 s_warp[2];
    .reg .pred %p<5>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<4>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_buf];
    ld.param.u32 %r1, [p_s];
    ld.param.f32 %f1, [p_scale];

    mov.u32 %r2, %ctaid.x;     // h * S + q_row
    mov.u32 %r3, %tid.x;       // k_col (0..63)
    shr.u32 %r4, %r3, 5;       // warp_id
    mov.u32 %r5, %laneid;      // lane (0..31)
    rem.u32 %r6, %r2, %r1;     // q_row = ct_idx % S

    mul.lo.u32 %r7, %r2, %r1;
    add.u32 %r7, %r7, %r3;
    mul.wide.u32 %rd2, %r7, 4;
    add.u64 %rd3, %rd1, %rd2;

    // Causal mask: active iff col < S && col <= q_row
    setp.lt.u32 %p1, %r3, %r1;
    setp.le.u32 %p2, %r3, %r6;
    and.pred %p3, %p1, %p2;

    mov.f32 %f2, 0fFF7FFFFF;   // -FLT_MAX
    @%p3 ld.global.f32 %f2, [%rd3];
    @%p3 mul.f32 %f2, %f2, %f1;

    // Warp-32 butterfly max
    mov.f32 %f3, %f2;
    shfl.sync.bfly.b32 %f9, %f3, 16, 31, 0xffffffff;
    max.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 8, 31, 0xffffffff;
    max.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 4, 31, 0xffffffff;
    max.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 2, 31, 0xffffffff;
    max.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 1, 31, 0xffffffff;
    max.f32 %f3, %f3, %f9;

    mov.u32 %r8, s_warp;
    shl.b32 %r9, %r4, 2;
    add.u32 %r9, %r8, %r9;
    setp.eq.u32 %p4, %r5, 0;
    @%p4 st.shared.f32 [%r9], %f3;
    bar.sync 0;

    ld.shared.f32 %f4, [%r8];
    ld.shared.f32 %f5, [%r8+4];
    max.f32 %f4, %f4, %f5;     // row_max

    // exp(x - row_max) = exp2((x - row_max) * log2(e))
    sub.f32 %f6, %f2, %f4;
    mov.f32 %f7, 0f3FB8AA3B;   // log2(e)
    mul.f32 %f6, %f6, %f7;
    ex2.approx.f32 %f6, %f6;
    selp.f32 %f6, %f6, 0.0, %p3;

    // Warp-32 butterfly sum
    mov.f32 %f8, %f6;
    shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff;
    add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff;
    add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff;
    add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff;
    add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff;
    add.f32 %f8, %f8, %f9;

    bar.sync 0;
    @%p4 st.shared.f32 [%r9], %f8;
    bar.sync 0;

    ld.shared.f32 %f10, [%r8];
    ld.shared.f32 %f11, [%r8+4];
    add.f32 %f10, %f10, %f11;  // row_sum
    rcp.approx.f32 %f10, %f10;
    mul.f32 %f6, %f6, %f10;
    @%p1 st.global.f32 [%rd3], %f6;
    ret;
}

// 8. SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
.visible .entry ggml_swiglu_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .u32 %r<6>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_up];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_SWI_EXIT;

    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];

    neg.f32 %f3, %f1;
    mov.f32 %f4, 0f3FB8AA3B;
    mul.f32 %f3, %f3, %f4;
    ex2.approx.f32 %f5, %f3;
    mov.f32 %f6, 1.0;
    add.f32 %f5, %f5, %f6;
    rcp.approx.f32 %f5, %f5;
    mul.f32 %f7, %f1, %f5;
    mul.f32 %f7, %f7, %f2;
    st.global.f32 [%rd7], %f7;
L_SWI_EXIT:
    ret;
}

// 9. Vector residual add: dst[i] += src[i]
.visible .entry ggml_add_inplace_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .u32 %r<6>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_src];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_ADD_EXIT;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd4], %f3;
L_ADD_EXIT:
    ret;
}

// 10. Reshape [S, H*Dh] -> [H, S, Dh] for batched GQA GEMM
.visible .entry ggml_split_heads_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_s,
    .param .u32 p_h,
    .param .u32 p_dh
) {
    .reg .pred %p1;
    .reg .u32 %r<14>;
    .reg .u64 %rd<6>;
    .reg .f32 %f1;

    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r1, [p_s];
    ld.param.u32 %r2, [p_h];
    ld.param.u32 %r3, [p_dh];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6; // idx in [0, S*H*Dh)
    mul.lo.u32 %r8, %r1, %r2;
    mul.lo.u32 %r8, %r8, %r3;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra L_SH_EXIT;

    // d = idx % Dh, tmp = idx / Dh, h = tmp % H, s = tmp / H
    rem.u32 %r9, %r7, %r3;     // d
    div.u32 %r10, %r7, %r3;
    rem.u32 %r11, %r10, %r2;   // h
    div.u32 %r12, %r10, %r2;   // s

    // dst_idx = ((h * S) + s) * Dh + d
    mul.lo.u32 %r13, %r11, %r1;
    add.u32 %r13, %r13, %r12;
    mul.lo.u32 %r13, %r13, %r3;
    add.u32 %r13, %r13, %r9;

    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd1, %rd3;
    mul.wide.u32 %rd3, %r13, 4;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    st.global.f32 [%rd5], %f1;
L_SH_EXIT:
    ret;
}

// 11. Reshape [H, S, Dh] -> [S, H*Dh]
.visible .entry ggml_merge_heads_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_s,
    .param .u32 p_h,
    .param .u32 p_dh
) {
    .reg .pred %p1;
    .reg .u32 %r<14>;
    .reg .u64 %rd<6>;
    .reg .f32 %f1;

    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r1, [p_s];
    ld.param.u32 %r2, [p_h];
    ld.param.u32 %r3, [p_dh];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6; // idx in [0, S*H*Dh)
    mul.lo.u32 %r8, %r1, %r2;
    mul.lo.u32 %r8, %r8, %r3;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra L_MH_EXIT;

    rem.u32 %r9, %r7, %r3;     // d
    div.u32 %r10, %r7, %r3;
    rem.u32 %r11, %r10, %r2;   // h
    div.u32 %r12, %r10, %r2;   // s

    mul.lo.u32 %r13, %r11, %r1;
    add.u32 %r13, %r13, %r12;
    mul.lo.u32 %r13, %r13, %r3;
    add.u32 %r13, %r13, %r9;

    mul.wide.u32 %rd3, %r13, 4;
    add.u64 %rd4, %rd1, %rd3;
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    st.global.f32 [%rd5], %f1;
L_MH_EXIT:
    ret;
}
"""

STANDALONE_OPS_C = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda.h"
#include "cuda_runtime.h"
#include "cublas_v2.h"
#include "cublasLt.h"

#define CHECK_CU(e) do { CUresult _r = (e); if (_r != CUDA_SUCCESS) { fprintf(stderr, "CU FAIL %d at %s:%d\n", (int)_r, __FILE__, __LINE__); return 1; } } while (0)
#define CHECK_RT(e) do { cudaError_t _r = (e); if (_r != cudaSuccess) { fprintf(stderr, "RT FAIL %d (%s) at %s:%d\n", (int)_r, cudaGetErrorName(_r), __FILE__, __LINE__); return 1; } } while (0)
#define CHECK_BL(e) do { cublasStatus_t _r = (e); if (_r != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "BL FAIL %d at %s:%d\n", (int)_r, __FILE__, __LINE__); return 1; } } while (0)

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float v = ldexpf((float)mant / 1024.0f, -14);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    int exp = (int)((x >> 23) & 0xFFu) - 112;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t round_bit = (mant >> 12) & 1u;
    uint16_t res = (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)(mant >> 13));
    if (round_bit) res += 1;
    return res;
}

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[16];
} blk_q4_0;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t m;
    uint8_t qs[16];
} blk_q4_1;

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t qs[32];
} blk_q8_0;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
} blk_q8_1;

static void quantize_row_q8_1(const float *x, blk_q8_1 *y, int k) {
    int nb = k / 32;
    for (int i = 0; i < nb; ++i) {
        const float *xb = x + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float av = fabsf(xb[j]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int sum_q = 0;
        for (int j = 0; j < 32; ++j) {
            int q = (int)lrintf(xb[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            y[i].qs[j] = (int8_t)q;
            sum_q += q;
        }
        y[i].d = f32_to_f16(d);
        y[i].s = f32_to_f16(d * (float)sum_q);
    }
}

static void cpu_q4_0_x_q8_1(const blk_q4_0 *w, const blk_q8_1 *x, float *out, int m, int nb) {
    for (int r = 0; r < m; ++r) {
        double acc = 0.0;
        const blk_q4_0 *wr = w + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; ++b) {
            double d4 = (double)f16_to_f32(wr[b].d);
            double d8 = (double)f16_to_f32(x[b].d);
            double s8 = (double)f16_to_f32(x[b].s);
            int32_t sumi = 0;
            for (int j = 0; j < 16; ++j) {
                int q0 = (wr[b].qs[j] & 0x0F);
                int q1 = (wr[b].qs[j] >> 4);
                sumi += q0 * (int32_t)x[b].qs[j];
                sumi += q1 * (int32_t)x[b].qs[j + 16];
            }
            acc += d4 * ((double)sumi * d8 - 8.0 * s8);
        }
        out[r] = (float)acc;
    }
}

static void cpu_q4_1_x_q8_1(const blk_q4_1 *w, const blk_q8_1 *x, float *out, int m, int nb) {
    for (int r = 0; r < m; ++r) {
        double acc = 0.0;
        const blk_q4_1 *wr = w + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; ++b) {
            double d4 = (double)f16_to_f32(wr[b].d);
            double m4 = (double)f16_to_f32(wr[b].m);
            double d8 = (double)f16_to_f32(x[b].d);
            double s8 = (double)f16_to_f32(x[b].s);
            int32_t sumi = 0;
            for (int j = 0; j < 16; ++j) {
                int q0 = (wr[b].qs[j] & 0x0F);
                int q1 = (wr[b].qs[j] >> 4);
                sumi += q0 * (int32_t)x[b].qs[j];
                sumi += q1 * (int32_t)x[b].qs[j + 16];
            }
            acc += (double)sumi * d4 * d8 + m4 * s8;
        }
        out[r] = (float)acc;
    }
}

static void cpu_q8_0_x_q8_1(const blk_q8_0 *w, const blk_q8_1 *x, float *out, int m, int nb) {
    for (int r = 0; r < m; ++r) {
        double acc = 0.0;
        const blk_q8_0 *wr = w + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; ++b) {
            double dw = (double)f16_to_f32(wr[b].d);
            double dx = (double)f16_to_f32(x[b].d);
            int32_t sumi = 0;
            for (int j = 0; j < 32; ++j) {
                sumi += (int32_t)wr[b].qs[j] * (int32_t)x[b].qs[j];
            }
            acc += (double)sumi * dw * dx;
        }
        out[r] = (float)acc;
    }
}

static void compare_arrays(
    const char *label,
    const float *got,
    const float *ref,
    int n,
    double tol,
    int *any_fail
) {
    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        double g = (double)got[i], r = (double)ref[i];
        double ae = fabs(g - r);
        double re = ae / (fabs(r) + 1e-6);
        if (isnan(g) || isinf(g) || ae > tol) {
            bad++;
        }
        if (ae > max_abs) max_abs = ae;
        if (re > max_rel) max_rel = re;
    }
    const char *tag = (bad == 0) ? "PASS" : "FAIL";
    if (bad > 0) *any_fail = 1;
    printf("OP_DIFF %-30s | n=%6d | max_abs=%.3e | max_rel=%.3e | bad(>%.0e)=%d | %s\n",
           label, n, max_abs, max_rel, tol, bad, tag);
}

static cublasStatus_t lt_row_gemm(
    cublasLtHandle_t lt,
    const float *dA, int m, int k,
    const float *dB, int n,
    float *dD,
    int batch, long long strideA, long long strideB, long long strideD,
    cudaStream_t st
) {
    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatrixLayout_t la = NULL, lb = NULL, ld_l = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    cublasStatus_t st_rc = CUBLAS_STATUS_SUCCESS;

    if ((st_rc = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)) != CUBLAS_STATUS_SUCCESS) return st_rc;
    if ((st_rc = cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, (uint64_t)m, (uint64_t)k, k)) != CUBLAS_STATUS_SUCCESS) return st_rc;
    if ((st_rc = cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, (uint64_t)k, (uint64_t)n, n)) != CUBLAS_STATUS_SUCCESS) return st_rc;
    if ((st_rc = cublasLtMatrixLayoutCreate(&ld_l, CUDA_R_32F, (uint64_t)m, (uint64_t)n, n)) != CUBLAS_STATUS_SUCCESS) return st_rc;

    cublasLtOrder_t ord = CUBLASLT_ORDER_ROW;
    cublasLtMatrixLayout_t lays[3] = { la, lb, ld_l };
    long long offs[3] = { strideA, strideB, strideD };
    for (int i = 0; i < 3; ++i) {
        cublasLtMatrixLayoutSetAttribute(lays[i], CUBLASLT_MATRIX_LAYOUT_ORDER, &ord, sizeof(ord));
        if (batch > 1) {
            cublasLtMatrixLayoutSetAttribute(lays[i], CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            int64_t off64 = offs[i];
            cublasLtMatrixLayoutSetAttribute(lays[i], CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &off64, sizeof(off64));
        }
    }
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulHeuristicResult_t heur;
    int cnt = 0;
    if ((st_rc = cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, ld_l, ld_l, pref, 1, &heur, &cnt)) != CUBLAS_STATUS_SUCCESS || cnt == 0) {
        return (st_rc != CUBLAS_STATUS_SUCCESS) ? st_rc : CUBLAS_STATUS_NOT_SUPPORTED;
    }
    float alpha = 1.0f, beta = 0.0f;
    st_rc = cublasLtMatmul(lt, desc, &alpha, dA, la, dB, lb, &beta, dD, ld_l, dD, ld_l, &heur.algo, NULL, 0, st);

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(ld_l);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatmulDescDestroy(desc);
    return st_rc;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <ops.fatbin> <smollm2_blk0.bin>\n", argv[0]);
        return 2;
    }

    int dev_count = 0;
    CHECK_RT(cudaGetDeviceCount(&dev_count));
    cudaDeviceProp prop;
    CHECK_RT(cudaGetDeviceProperties(&prop, 0));
    printf("DEVICE %s | SM %d.%d | CU=%d | VRAM=%.2f GiB\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    size_t free_start = 0, total_vram = 0;
    CHECK_RT(cudaMemGetInfo(&free_start, &total_vram));

    CUcontext ctx = NULL;
    CHECK_CU(cuCtxGetCurrent(&ctx));
    if (!ctx) {
        CHECK_RT(cudaFree(NULL));
        CHECK_CU(cuCtxGetCurrent(&ctx));
    }

    // Load fatbin via cuModuleLoad
    CUmodule mod = NULL;
    CHECK_CU(cuModuleLoad(&mod, argv[1]));
    CUfunction fn_q8_deq = NULL, fn_q40 = NULL, fn_q41 = NULL, fn_q80 = NULL;
    CUfunction fn_rms = NULL, fn_rope = NULL, fn_soft = NULL, fn_swiglu = NULL, fn_add = NULL;
    CUfunction fn_split = NULL, fn_merge = NULL;
    CHECK_CU(cuModuleGetFunction(&fn_q8_deq, mod, "ggml_q8_0_dequant_f32"));
    CHECK_CU(cuModuleGetFunction(&fn_q40, mod, "ggml_q4_0_x_q8_1_dp4a_mmvq"));
    CHECK_CU(cuModuleGetFunction(&fn_q41, mod, "ggml_q4_1_x_q8_1_dp4a_mmvq"));
    CHECK_CU(cuModuleGetFunction(&fn_q80, mod, "ggml_q8_0_x_q8_1_dp4a_mmvq"));
    CHECK_CU(cuModuleGetFunction(&fn_rms, mod, "ggml_rms_norm_warp32_f32"));
    CHECK_CU(cuModuleGetFunction(&fn_rope, mod, "ggml_rope_norm_f32"));
    CHECK_CU(cuModuleGetFunction(&fn_soft, mod, "ggml_softmax_causal_warp32_f32"));
    CHECK_CU(cuModuleGetFunction(&fn_swiglu, mod, "ggml_swiglu_f32"));
    CHECK_CU(cuModuleGetFunction(&fn_add, mod, "ggml_add_inplace_f32"));
    CHECK_CU(cuModuleGetFunction(&fn_split, mod, "ggml_split_heads_f32"));
    CHECK_CU(cuModuleGetFunction(&fn_merge, mod, "ggml_merge_heads_f32"));

    cublasHandle_t blas = NULL;
    cublasLtHandle_t lt = NULL;
    CHECK_BL(cublasCreate_v2(&blas));
    CHECK_BL(cublasLtCreate(&lt));

    cudaStream_t stream = NULL;
    CHECK_RT(cudaStreamCreate(&stream));
    CHECK_BL(cublasSetStream_v2(blas, stream));

    int any_fail = 0;

    // ------------------------------------------------------------------------
    // PART A: Real SmolLM2-135M-Instruct-Q4_0.gguf Layer-0 Weight Validation
    // ------------------------------------------------------------------------
    FILE *fb = fopen(argv[2], "rb");
    if (!fb) { fprintf(stderr, "Failed to open %s\n", argv[2]); return 1; }
    const int D = 576, H = 9, Hkv = 3, Dh = 64, F = 1536;
    const int nb_D = D / 32;   // 18
    const int nb_F = F / 32;   // 48

    blk_q8_0 *h_emb_q80 = (blk_q8_0 *)malloc((size_t)nb_D * sizeof(blk_q8_0));
    float *h_attn_norm = (float *)malloc((size_t)D * 4);
    blk_q4_0 *h_wq = (blk_q4_0 *)malloc((size_t)D * nb_D * sizeof(blk_q4_0));
    blk_q4_0 *h_wk = (blk_q4_0 *)malloc((size_t)(Hkv * Dh) * nb_D * sizeof(blk_q4_0));
    blk_q4_0 *h_wv = (blk_q4_0 *)malloc((size_t)(Hkv * Dh) * nb_D * sizeof(blk_q4_0));
    blk_q4_0 *h_wo = (blk_q4_0 *)malloc((size_t)D * nb_D * sizeof(blk_q4_0));
    float *h_ffn_norm = (float *)malloc((size_t)D * 4);
    blk_q4_0 *h_wgate = (blk_q4_0 *)malloc((size_t)F * nb_D * sizeof(blk_q4_0));
    blk_q4_0 *h_wup = (blk_q4_0 *)malloc((size_t)F * nb_D * sizeof(blk_q4_0));
    blk_q4_1 *h_wdown = (blk_q4_1 *)malloc((size_t)D * nb_F * sizeof(blk_q4_1));

    if (fread(h_emb_q80, sizeof(blk_q8_0), nb_D, fb) != (size_t)nb_D ||
        fread(h_attn_norm, 4, D, fb) != (size_t)D ||
        fread(h_wq, sizeof(blk_q4_0), (size_t)D * nb_D, fb) != (size_t)D * nb_D ||
        fread(h_wk, sizeof(blk_q4_0), (size_t)(Hkv * Dh) * nb_D, fb) != (size_t)(Hkv * Dh) * nb_D ||
        fread(h_wv, sizeof(blk_q4_0), (size_t)(Hkv * Dh) * nb_D, fb) != (size_t)(Hkv * Dh) * nb_D ||
        fread(h_wo, sizeof(blk_q4_0), (size_t)D * nb_D, fb) != (size_t)D * nb_D ||
        fread(h_ffn_norm, 4, D, fb) != (size_t)D ||
        fread(h_wgate, sizeof(blk_q4_0), (size_t)F * nb_D, fb) != (size_t)F * nb_D ||
        fread(h_wup, sizeof(blk_q4_0), (size_t)F * nb_D, fb) != (size_t)F * nb_D ||
        fread(h_wdown, sizeof(blk_q4_1), (size_t)D * nb_F, fb) != (size_t)D * nb_F) {
        fprintf(stderr, "Truncated %s\n", argv[2]);
        return 1;
    }
    fclose(fb);

    // Upload weights to pure DEVICE_LOCAL VRAM
    void *d_emb_q80 = NULL, *d_attn_norm = NULL, *d_wq = NULL, *d_wk = NULL, *d_wv = NULL, *d_wo = NULL;
    void *d_ffn_norm = NULL, *d_wgate = NULL, *d_wup = NULL, *d_wdown = NULL;
    CHECK_RT(cudaMalloc(&d_emb_q80, (size_t)nb_D * sizeof(blk_q8_0)));
    CHECK_RT(cudaMalloc(&d_attn_norm, (size_t)D * 4));
    CHECK_RT(cudaMalloc(&d_wq, (size_t)D * nb_D * sizeof(blk_q4_0)));
    CHECK_RT(cudaMalloc(&d_wk, (size_t)(Hkv * Dh) * nb_D * sizeof(blk_q4_0)));
    CHECK_RT(cudaMalloc(&d_wv, (size_t)(Hkv * Dh) * nb_D * sizeof(blk_q4_0)));
    CHECK_RT(cudaMalloc(&d_wo, (size_t)D * nb_D * sizeof(blk_q4_0)));
    CHECK_RT(cudaMalloc(&d_ffn_norm, (size_t)D * 4));
    CHECK_RT(cudaMalloc(&d_wgate, (size_t)F * nb_D * sizeof(blk_q4_0)));
    CHECK_RT(cudaMalloc(&d_wup, (size_t)F * nb_D * sizeof(blk_q4_0)));
    CHECK_RT(cudaMalloc(&d_wdown, (size_t)D * nb_F * sizeof(blk_q4_1)));

    CHECK_RT(cudaMemcpy(d_emb_q80, h_emb_q80, (size_t)nb_D * sizeof(blk_q8_0), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_attn_norm, h_attn_norm, (size_t)D * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_wq, h_wq, (size_t)D * nb_D * sizeof(blk_q4_0), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_wk, h_wk, (size_t)(Hkv * Dh) * nb_D * sizeof(blk_q4_0), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_wv, h_wv, (size_t)(Hkv * Dh) * nb_D * sizeof(blk_q4_0), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_wo, h_wo, (size_t)D * nb_D * sizeof(blk_q4_0), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_ffn_norm, h_ffn_norm, (size_t)D * 4, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_wgate, h_wgate, (size_t)F * nb_D * sizeof(blk_q4_0), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_wup, h_wup, (size_t)F * nb_D * sizeof(blk_q4_0), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(d_wdown, h_wdown, (size_t)D * nb_F * sizeof(blk_q4_1), cudaMemcpyHostToDevice));

    void *d_x = NULL, *d_xn = NULL, *d_xq8 = NULL, *d_q = NULL, *d_k = NULL, *d_v = NULL;
    void *d_o = NULL, *d_gate = NULL, *d_up = NULL, *d_swiglu = NULL, *d_fq8 = NULL, *d_down = NULL;
    CHECK_RT(cudaMalloc(&d_x, (size_t)D * 4));
    CHECK_RT(cudaMalloc(&d_xn, (size_t)D * 4));
    CHECK_RT(cudaMalloc(&d_xq8, (size_t)nb_D * sizeof(blk_q8_1)));
    CHECK_RT(cudaMalloc(&d_q, (size_t)D * 4));
    CHECK_RT(cudaMalloc(&d_k, (size_t)(Hkv * Dh) * 4));
    CHECK_RT(cudaMalloc(&d_v, (size_t)(Hkv * Dh) * 4));
    CHECK_RT(cudaMalloc(&d_o, (size_t)D * 4));
    CHECK_RT(cudaMalloc(&d_gate, (size_t)F * 4));
    CHECK_RT(cudaMalloc(&d_up, (size_t)F * 4));
    CHECK_RT(cudaMalloc(&d_swiglu, (size_t)F * 4));
    CHECK_RT(cudaMalloc(&d_fq8, (size_t)nb_F * sizeof(blk_q8_1)));
    CHECK_RT(cudaMalloc(&d_down, (size_t)D * 4));

    float *h_x = (float *)malloc((size_t)D * 4);
    float *h_xn = (float *)malloc((size_t)D * 4);
    float *h_q = (float *)malloc((size_t)D * 4);
    float *h_k = (float *)malloc((size_t)(Hkv * Dh) * 4);
    float *h_v = (float *)malloc((size_t)(Hkv * Dh) * 4);
    float *h_o = (float *)malloc((size_t)D * 4);
    float *h_gate = (float *)malloc((size_t)F * 4);
    float *h_up = (float *)malloc((size_t)F * 4);
    float *h_swiglu = (float *)malloc((size_t)F * 4);
    float *h_down = (float *)malloc((size_t)D * 4);
    blk_q8_1 *h_xq8 = (blk_q8_1 *)malloc((size_t)nb_D * sizeof(blk_q8_1));
    blk_q8_1 *h_fq8 = (blk_q8_1 *)malloc((size_t)nb_F * sizeof(blk_q8_1));

    // Step 1: Dequantize real Q8_0 token embedding on GPU
    {
        void *args[] = { &d_emb_q80, &d_x };
        CHECK_CU(cuLaunchKernel(fn_q8_deq, (unsigned)nb_D, 1, 1, 32, 1, 1, 0, stream, args, NULL));
        CHECK_RT(cudaMemcpyAsync(h_x, d_x, (size_t)D * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaStreamSynchronize(stream));
        float *ref_x = (float *)malloc((size_t)D * 4);
        for (int b = 0; b < nb_D; ++b) {
            float d = f16_to_f32(h_emb_q80[b].d);
            for (int j = 0; j < 32; ++j) ref_x[b * 32 + j] = (float)h_emb_q80[b].qs[j] * d;
        }
        compare_arrays("SmolLM2_Q8_0_emb_dequant", h_x, ref_x, D, 1e-5, &any_fail);
        free(ref_x);
    }

    // Step 2: Warp-32 RMSNorm (attn_norm)
    float eps = 1e-5f;
    {
        uint32_t ud = (uint32_t)D;
        void *args[] = { &d_x, &d_attn_norm, &d_xn, &ud, &eps };
        CHECK_CU(cuLaunchKernel(fn_rms, 1, 1, 1, 64, 1, 1, 0, stream, args, NULL));
        CHECK_RT(cudaMemcpyAsync(h_xn, d_xn, (size_t)D * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaStreamSynchronize(stream));
        float *ref_xn = (float *)malloc((size_t)D * 4);
        double ssq = 0.0;
        for (int j = 0; j < D; ++j) ssq += (double)h_x[j] * (double)h_x[j];
        double inv = 1.0 / sqrt(ssq / D + (double)eps);
        for (int j = 0; j < D; ++j) ref_xn[j] = (float)((double)h_x[j] * inv * (double)h_attn_norm[j]);
        compare_arrays("SmolLM2_RMSNorm_Warp32", h_xn, ref_xn, D, 1e-4, &any_fail);
        free(ref_xn);
    }

    // Quantize normalized activation to Q8_1 (matching ggml mmvq input prep)
    quantize_row_q8_1(h_xn, h_xq8, D);
    CHECK_RT(cudaMemcpy(d_xq8, h_xq8, (size_t)nb_D * sizeof(blk_q8_1), cudaMemcpyHostToDevice));

    // Step 3: Q4_0 x Q8_1 DP4A Q, K, V projections with real SmolLM2-135M weights
    {
        uint32_t m_q = (uint32_t)D, m_kv = (uint32_t)(Hkv * Dh), unb = (uint32_t)nb_D;
        void *aq[] = { &d_wq, &d_xq8, &d_q, &m_q, &unb };
        void *ak[] = { &d_wk, &d_xq8, &d_k, &m_kv, &unb };
        void *av[] = { &d_wv, &d_xq8, &d_v, &m_kv, &unb };
        CHECK_CU(cuLaunchKernel(fn_q40, (m_q + 1) / 2, 1, 1, 64, 1, 1, 0, stream, aq, NULL));
        CHECK_CU(cuLaunchKernel(fn_q40, (m_kv + 1) / 2, 1, 1, 64, 1, 1, 0, stream, ak, NULL));
        CHECK_CU(cuLaunchKernel(fn_q40, (m_kv + 1) / 2, 1, 1, 64, 1, 1, 0, stream, av, NULL));
        CHECK_RT(cudaMemcpyAsync(h_q, d_q, (size_t)D * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaMemcpyAsync(h_k, d_k, (size_t)(Hkv * Dh) * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaMemcpyAsync(h_v, d_v, (size_t)(Hkv * Dh) * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaStreamSynchronize(stream));

        float *ref_q = (float *)malloc((size_t)D * 4);
        float *ref_k = (float *)malloc((size_t)(Hkv * Dh) * 4);
        float *ref_v = (float *)malloc((size_t)(Hkv * Dh) * 4);
        cpu_q4_0_x_q8_1(h_wq, h_xq8, ref_q, D, nb_D);
        cpu_q4_0_x_q8_1(h_wk, h_xq8, ref_k, Hkv * Dh, nb_D);
        cpu_q4_0_x_q8_1(h_wv, h_xq8, ref_v, Hkv * Dh, nb_D);
        compare_arrays("SmolLM2_Q4_0_DP4A_attn_q", h_q, ref_q, D, 1e-4, &any_fail);
        compare_arrays("SmolLM2_Q4_0_DP4A_attn_k", h_k, ref_k, Hkv * Dh, 1e-4, &any_fail);
        compare_arrays("SmolLM2_Q4_0_DP4A_attn_v", h_v, ref_v, Hkv * Dh, 1e-4, &any_fail);
        free(ref_q); free(ref_k); free(ref_v);
    }

    // Step 4: RoPE on Q (pos=7, theta_base=100000.0) + GQA Attention S=1 (attn_out = V_gqa)
    // + Q4_0 attn_output + residual + Warp-32 RMSNorm2
    {
        uint32_t uh = (uint32_t)H, udh = (uint32_t)Dh, pos_off = 7;
        float tb = 100000.0f;
        void *ar[] = { &d_q, &d_o, &uh, &udh, &pos_off, &tb };
        CHECK_CU(cuLaunchKernel(fn_rope, uh, 1, 1, 32, 1, 1, 0, stream, ar, NULL));
        CHECK_RT(cudaMemcpyAsync(h_o, d_o, (size_t)D * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaStreamSynchronize(stream));
        float *ref_r = (float *)malloc((size_t)D * 4);
        for (int h = 0; h < H; ++h) {
            for (int p = 0; p < Dh / 2; ++p) {
                double inv_f = pow(100000.0, -(double)(2 * p) / (double)Dh);
                double ang = 7.0 * inv_f;
                double c = cos(ang), s = sin(ang);
                double x0 = h_q[h * Dh + 2 * p], x1 = h_q[h * Dh + 2 * p + 1];
                ref_r[h * Dh + 2 * p] = (float)(x0 * c - x1 * s);
                ref_r[h * Dh + 2 * p + 1] = (float)(x0 * s + x1 * c);
            }
        }
        compare_arrays("SmolLM2_RoPE_Q_theta100k", h_o, ref_r, D, 2e-4, &any_fail);
        free(ref_r);

        // S=1 causal attention yields exact V expanded across GQA groups (H=9, Hkv=3 -> group=3)
        float *h_ctx = (float *)malloc((size_t)D * 4);
        for (int h = 0; h < H; ++h) {
            int kvh = h / (H / Hkv);
            memcpy(h_ctx + h * Dh, h_v + kvh * Dh, (size_t)Dh * 4);
        }
        quantize_row_q8_1(h_ctx, h_xq8, D);
        CHECK_RT(cudaMemcpy(d_xq8, h_xq8, (size_t)nb_D * sizeof(blk_q8_1), cudaMemcpyHostToDevice));
        uint32_t m_o = (uint32_t)D, unb = (uint32_t)nb_D, ud = (uint32_t)D;
        void *ao[] = { &d_wo, &d_xq8, &d_o, &m_o, &unb };
        CHECK_CU(cuLaunchKernel(fn_q40, (m_o + 1) / 2, 1, 1, 64, 1, 1, 0, stream, ao, NULL));
        void *aadd[] = { &d_o, &d_x, &ud };
        CHECK_CU(cuLaunchKernel(fn_add, (ud + 63) / 64, 1, 1, 64, 1, 1, 0, stream, aadd, NULL));
        void *an2[] = { &d_o, &d_ffn_norm, &d_xn, &ud, &eps };
        CHECK_CU(cuLaunchKernel(fn_rms, 1, 1, 1, 64, 1, 1, 0, stream, an2, NULL));
        CHECK_RT(cudaMemcpyAsync(h_o, d_o, (size_t)D * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaMemcpyAsync(h_xn, d_xn, (size_t)D * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaStreamSynchronize(stream));

        float *ref_o = (float *)malloc((size_t)D * 4);
        float *ref_xn2 = (float *)malloc((size_t)D * 4);
        cpu_q4_0_x_q8_1(h_wo, h_xq8, ref_o, D, nb_D);
        for (int j = 0; j < D; ++j) ref_o[j] += h_x[j];
        compare_arrays("SmolLM2_Q4_0_attn_out_res", h_o, ref_o, D, 1e-4, &any_fail);
        double ssq2 = 0.0;
        for (int j = 0; j < D; ++j) ssq2 += (double)ref_o[j] * (double)ref_o[j];
        double inv2 = 1.0 / sqrt(ssq2 / D + (double)eps);
        for (int j = 0; j < D; ++j) ref_xn2[j] = (float)((double)ref_o[j] * inv2 * (double)h_ffn_norm[j]);
        compare_arrays("SmolLM2_RMSNorm2_Warp32", h_xn, ref_xn2, D, 1e-4, &any_fail);
        free(h_ctx); free(ref_o); free(ref_xn2);

        // Prepare x1 + ffn_norm activation for Step 5
        quantize_row_q8_1(h_xn, h_xq8, D);
        CHECK_RT(cudaMemcpy(d_xq8, h_xq8, (size_t)nb_D * sizeof(blk_q8_1), cudaMemcpyHostToDevice));
    }

    // Step 5: Q4_0 Gate & Up -> SwiGLU -> Q4_1 FFN Down + Residual (complete SmolLM2 Layer-0 S=1)
    {
        uint32_t mf = (uint32_t)F, md = (uint32_t)D, unb_d = (uint32_t)nb_D, unb_f = (uint32_t)nb_F;
        cudaEvent_t ev_q0 = NULL, ev_q1 = NULL;
        CHECK_RT(cudaEventCreate(&ev_q0));
        CHECK_RT(cudaEventCreate(&ev_q1));
        CHECK_RT(cudaEventRecord(ev_q0, stream));
        void *ag[] = { &d_wgate, &d_xq8, &d_gate, &mf, &unb_d };
        void *au[] = { &d_wup, &d_xq8, &d_up, &mf, &unb_d };
        CHECK_CU(cuLaunchKernel(fn_q40, (mf + 1) / 2, 1, 1, 64, 1, 1, 0, stream, ag, NULL));
        CHECK_RT(cudaEventRecord(ev_q1, stream));
        CHECK_CU(cuLaunchKernel(fn_q40, (mf + 1) / 2, 1, 1, 64, 1, 1, 0, stream, au, NULL));
        void *asw[] = { &d_gate, &d_up, &d_swiglu, &mf };
        CHECK_CU(cuLaunchKernel(fn_swiglu, (mf + 63) / 64, 1, 1, 64, 1, 1, 0, stream, asw, NULL));
        CHECK_RT(cudaMemcpyAsync(h_gate, d_gate, (size_t)F * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaMemcpyAsync(h_up, d_up, (size_t)F * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaMemcpyAsync(h_swiglu, d_swiglu, (size_t)F * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaStreamSynchronize(stream));
        float q40_ms = 0.0f;
        CHECK_RT(cudaEventElapsedTime(&q40_ms, ev_q0, ev_q1));
        CHECK_RT(cudaEventDestroy(ev_q0));
        CHECK_RT(cudaEventDestroy(ev_q1));
        printf("DP4A_MMVQ_METRICS Q4_0_x_Q8_1 (M=%d, K=%d) | latency=%.3f ms | eff_ops=%.2f GOp/s\n",
               F, D, q40_ms, (2.0 * (double)F * (double)D) / ((double)q40_ms * 1e6));

        float *ref_sw = (float *)malloc((size_t)F * 4);
        for (int i = 0; i < F; ++i) {
            double g = (double)h_gate[i];
            ref_sw[i] = (float)((g / (1.0 + exp(-g))) * (double)h_up[i]);
        }
        compare_arrays("SmolLM2_SwiGLU_F1536", h_swiglu, ref_sw, F, 1e-4, &any_fail);
        free(ref_sw);

        quantize_row_q8_1(h_swiglu, h_fq8, F);
        CHECK_RT(cudaMemcpy(d_fq8, h_fq8, (size_t)nb_F * sizeof(blk_q8_1), cudaMemcpyHostToDevice));
        void *ad[] = { &d_wdown, &d_fq8, &d_down, &md, &unb_f };
        CHECK_CU(cuLaunchKernel(fn_q41, (md + 1) / 2, 1, 1, 64, 1, 1, 0, stream, ad, NULL));
        void *ares[] = { &d_down, &d_o, &md };
        CHECK_CU(cuLaunchKernel(fn_add, (md + 63) / 64, 1, 1, 64, 1, 1, 0, stream, ares, NULL));
        CHECK_RT(cudaMemcpyAsync(h_down, d_down, (size_t)D * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaStreamSynchronize(stream));

        float *ref_down = (float *)malloc((size_t)D * 4);
        cpu_q4_1_x_q8_1(h_wdown, h_fq8, ref_down, D, nb_F);
        for (int j = 0; j < D; ++j) ref_down[j] += h_o[j];
        compare_arrays("SmolLM2_Layer0_S1_Q4_1_out", h_down, ref_down, D, 1e-4, &any_fail);
        free(ref_down);
    }

    // ------------------------------------------------------------------------
    // PART B: Q8_0 x Q8_1 DP4A MMVQ (odd rows M=135, partial Wave64 CTA)
    // ------------------------------------------------------------------------
    {
        const int M8 = 135, K8 = 576, nb8 = K8 / 32;
        blk_q8_0 *hw8 = (blk_q8_0 *)malloc((size_t)M8 * nb8 * sizeof(blk_q8_0));
        blk_q8_1 *hx8 = (blk_q8_1 *)malloc((size_t)nb8 * sizeof(blk_q8_1));
        float *ho8 = (float *)malloc((size_t)M8 * 4);
        float *ro8 = (float *)malloc((size_t)M8 * 4);
        uint32_t rng = 0x13572468u;
        for (int b = 0; b < nb8; ++b) {
            rng = rng * 1664525u + 1013904223u;
            hx8[b].d = f32_to_f16(0.02f + 0.001f * (float)(rng & 31u));
            int sq = 0;
            for (int j = 0; j < 32; ++j) {
                rng = rng * 1664525u + 1013904223u;
                int8_t q = (int8_t)(((int)((rng >> 24) & 63u)) - 32);
                hx8[b].qs[j] = q;
                sq += q;
            }
            hx8[b].s = f32_to_f16(f16_to_f32(hx8[b].d) * (float)sq);
        }
        for (int r = 0; r < M8; ++r) {
            for (int b = 0; b < nb8; ++b) {
                rng = rng * 1664525u + 1013904223u;
                hw8[r * nb8 + b].d = f32_to_f16(0.015f + 0.001f * (float)(rng & 15u));
                for (int j = 0; j < 32; ++j) {
                    rng = rng * 1664525u + 1013904223u;
                    hw8[r * nb8 + b].qs[j] = (int8_t)(((int)((rng >> 24) & 63u)) - 32);
                }
            }
        }
        cpu_q8_0_x_q8_1(hw8, hx8, ro8, M8, nb8);
        void *dw8 = NULL, *dx8 = NULL, *do8 = NULL;
        CHECK_RT(cudaMalloc(&dw8, (size_t)M8 * nb8 * sizeof(blk_q8_0)));
        CHECK_RT(cudaMalloc(&dx8, (size_t)nb8 * sizeof(blk_q8_1)));
        CHECK_RT(cudaMalloc(&do8, (size_t)M8 * 4));
        CHECK_RT(cudaMemcpy(dw8, hw8, (size_t)M8 * nb8 * sizeof(blk_q8_0), cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(dx8, hx8, (size_t)nb8 * sizeof(blk_q8_1), cudaMemcpyHostToDevice));
        uint32_t um = (uint32_t)M8, unb = (uint32_t)nb8;
        void *aq8[] = { &dw8, &dx8, &do8, &um, &unb };
        CHECK_CU(cuLaunchKernel(fn_q80, (um + 1) / 2, 1, 1, 64, 1, 1, 0, stream, aq8, NULL));
        CHECK_RT(cudaMemcpyAsync(ho8, do8, (size_t)M8 * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_RT(cudaStreamSynchronize(stream));
        compare_arrays("Q8_0_x_Q8_1_DP4A_odd_M135", ho8, ro8, M8, 1e-4, &any_fail);
        CHECK_RT(cudaFree(dw8)); CHECK_RT(cudaFree(dx8)); CHECK_RT(cudaFree(do8));
        free(hw8); free(hx8); free(ho8); free(ro8);
    }

    // ------------------------------------------------------------------------
    // PART C: Full SmolLM2-135M-Dim Prefill Transformer Layer (S=64, D=576, H=9, F=1536)
    // using cublasLtMatmul (64x64 regblock), cublasGemmStridedBatchedEx, Warp-32 RMSNorm/Softmax, RoPE
    // ------------------------------------------------------------------------
    {
        const int S = 64;
        float *hp_x = (float *)malloc((size_t)S * D * 4);
        float *hp_wn1 = (float *)malloc((size_t)D * 4);
        float *hp_wq = (float *)malloc((size_t)D * D * 4);
        float *hp_wk = (float *)malloc((size_t)D * D * 4);
        float *hp_wv = (float *)malloc((size_t)D * D * 4);
        float *hp_wo = (float *)malloc((size_t)D * D * 4);
        float *hp_wn2 = (float *)malloc((size_t)D * 4);
        float *hp_wg = (float *)malloc((size_t)D * F * 4);
        float *hp_wu = (float *)malloc((size_t)D * F * 4);
        float *hp_wd = (float *)malloc((size_t)F * D * 4);
        float *hp_out = (float *)malloc((size_t)S * D * 4);
        float *hp_ref = (float *)malloc((size_t)S * D * 4);

        uint32_t rng = 0xCAFEBABEu;
        #define FILL_R(ptr, cnt, scale) do { \
            for (int _i = 0; _i < (cnt); ++_i) { \
                rng = rng * 1664525u + 1013904223u; \
                (ptr)[_i] = ((float)((int)((rng >> 16) & 0xFFu) - 128)) / (scale); \
            } \
        } while (0)
        FILL_R(hp_x, S * D, 128.0f);
        for (int i = 0; i < D; ++i) { hp_wn1[i] = 0.9f + 0.2f * ((float)i / D); hp_wn2[i] = 1.05f - 0.1f * ((float)i / D); }
        FILL_R(hp_wq, D * D, 1024.0f);
        FILL_R(hp_wk, D * D, 1024.0f);
        FILL_R(hp_wv, D * D, 1024.0f);
        FILL_R(hp_wo, D * D, 1024.0f);
        FILL_R(hp_wg, D * F, 1024.0f);
        FILL_R(hp_wu, D * F, 1024.0f);
        FILL_R(hp_wd, F * D, 1024.0f);
        #undef FILL_R

        // CPU f64 oracle for S=64, D=576, H=9, Dh=64, F=1536
        {
            double *n1 = (double *)malloc((size_t)S * D * 8);
            double *q = (double *)malloc((size_t)S * D * 8);
            double *k = (double *)malloc((size_t)S * D * 8);
            double *v = (double *)malloc((size_t)S * D * 8);
            double *ctx_m = (double *)malloc((size_t)S * D * 8);
            double *x1 = (double *)malloc((size_t)S * D * 8);
            double *n2 = (double *)malloc((size_t)S * D * 8);
            double *gate = (double *)malloc((size_t)S * F * 8);
            double *up = (double *)malloc((size_t)S * F * 8);
            double *scores = (double *)malloc((size_t)S * S * 8);

            for (int s = 0; s < S; ++s) {
                double ss = 0.0;
                for (int d = 0; d < D; ++d) ss += (double)hp_x[s * D + d] * (double)hp_x[s * D + d];
                double inv = 1.0 / sqrt(ss / D + 1e-5);
                for (int d = 0; d < D; ++d) n1[s * D + d] = (double)hp_x[s * D + d] * inv * (double)hp_wn1[d];
            }
            for (int s = 0; s < S; ++s) {
                for (int d = 0; d < D; ++d) {
                    double aq = 0.0, ak = 0.0, av = 0.0;
                    for (int p = 0; p < D; ++p) {
                        double xp = n1[s * D + p];
                        aq += xp * (double)hp_wq[p * D + d];
                        ak += xp * (double)hp_wk[p * D + d];
                        av += xp * (double)hp_wv[p * D + d];
                    }
                    q[s * D + d] = aq; k[s * D + d] = ak; v[s * D + d] = av;
                }
            }
            for (int s = 0; s < S; ++s) {
                for (int h = 0; h < H; ++h) {
                    for (int p = 0; p < Dh / 2; ++p) {
                        double ang = (double)s * pow(100000.0, -(double)(2 * p) / Dh);
                        double c = cos(ang), sn = sin(ang);
                        int i0 = s * D + h * Dh + 2 * p;
                        double q0 = q[i0], q1 = q[i0 + 1];
                        q[i0] = q0 * c - q1 * sn; q[i0 + 1] = q0 * sn + q1 * c;
                        double k0 = k[i0], k1 = k[i0 + 1];
                        k[i0] = k0 * c - k1 * sn; k[i0 + 1] = k0 * sn + k1 * c;
                    }
                }
            }
            double attn_scale = 1.0 / sqrt((double)Dh);
            for (int h = 0; h < H; ++h) {
                for (int r = 0; r < S; ++r) {
                    double mx = -1e300;
                    for (int c = 0; c <= r; ++c) {
                        double dot = 0.0;
                        for (int d = 0; d < Dh; ++d) dot += q[r * D + h * Dh + d] * k[c * D + h * Dh + d];
                        double sc = dot * attn_scale;
                        scores[r * S + c] = sc;
                        if (sc > mx) mx = sc;
                    }
                    double sm = 0.0;
                    for (int c = 0; c <= r; ++c) {
                        double e = exp(scores[r * S + c] - mx);
                        scores[r * S + c] = e;
                        sm += e;
                    }
                    for (int c = 0; c < S; ++c) scores[r * S + c] = (c <= r) ? (scores[r * S + c] / sm) : 0.0;
                    for (int d = 0; d < Dh; ++d) {
                        double acc = 0.0;
                        for (int c = 0; c < S; ++c) acc += scores[r * S + c] * v[c * D + h * Dh + d];
                        ctx_m[r * D + h * Dh + d] = acc;
                    }
                }
            }
            for (int s = 0; s < S; ++s) {
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int p = 0; p < D; ++p) acc += ctx_m[s * D + p] * (double)hp_wo[p * D + d];
                    x1[s * D + d] = (double)hp_x[s * D + d] + acc;
                }
                double ss = 0.0;
                for (int d = 0; d < D; ++d) ss += x1[s * D + d] * x1[s * D + d];
                double inv = 1.0 / sqrt(ss / D + 1e-5);
                for (int d = 0; d < D; ++d) n2[s * D + d] = x1[s * D + d] * inv * (double)hp_wn2[d];
                for (int f = 0; f < F; ++f) {
                    double ag = 0.0, au = 0.0;
                    for (int p = 0; p < D; ++p) {
                        ag += n2[s * D + p] * (double)hp_wg[p * F + f];
                        au += n2[s * D + p] * (double)hp_wu[p * F + f];
                    }
                    gate[s * F + f] = (ag / (1.0 + exp(-ag))) * au;
                }
                for (int d = 0; d < D; ++d) {
                    double ad = 0.0;
                    for (int f = 0; f < F; ++f) ad += gate[s * F + f] * (double)hp_wd[f * D + d];
                    hp_ref[s * D + d] = (float)(x1[s * D + d] + ad);
                }
            }
            free(n1); free(q); free(k); free(v); free(ctx_m); free(x1); free(n2); free(gate); free(up); free(scores);
        }

        void *dp_x, *dp_x1, *dp_xn, *dp_wn1, *dp_wn2, *dp_wq, *dp_wk, *dp_wv, *dp_wo, *dp_wg, *dp_wu, *dp_wd;
        void *dp_q, *dp_k, *dp_v, *dp_qh, *dp_kh, *dp_vh, *dp_sc, *dp_cth, *dp_ct, *dp_g, *dp_u, *dp_sw, *dp_o;
        CHECK_RT(cudaMalloc(&dp_x, (size_t)S * D * 4));
        CHECK_RT(cudaMalloc(&dp_x1, (size_t)S * D * 4));
        CHECK_RT(cudaMalloc(&dp_xn, (size_t)S * D * 4));
        CHECK_RT(cudaMalloc(&dp_wn1, (size_t)D * 4));
        CHECK_RT(cudaMalloc(&dp_wn2, (size_t)D * 4));
        CHECK_RT(cudaMalloc(&dp_wq, (size_t)D * D * 4));
        CHECK_RT(cudaMalloc(&dp_wk, (size_t)D * D * 4));
        CHECK_RT(cudaMalloc(&dp_wv, (size_t)D * D * 4));
        CHECK_RT(cudaMalloc(&dp_wo, (size_t)D * D * 4));
        CHECK_RT(cudaMalloc(&dp_wg, (size_t)D * F * 4));
        CHECK_RT(cudaMalloc(&dp_wu, (size_t)D * F * 4));
        CHECK_RT(cudaMalloc(&dp_wd, (size_t)F * D * 4));
        CHECK_RT(cudaMalloc(&dp_q, (size_t)S * D * 4));
        CHECK_RT(cudaMalloc(&dp_k, (size_t)S * D * 4));
        CHECK_RT(cudaMalloc(&dp_v, (size_t)S * D * 4));
        CHECK_RT(cudaMalloc(&dp_qh, (size_t)H * S * Dh * 4));
        CHECK_RT(cudaMalloc(&dp_kh, (size_t)H * S * Dh * 4));
        CHECK_RT(cudaMalloc(&dp_vh, (size_t)H * S * Dh * 4));
        CHECK_RT(cudaMalloc(&dp_sc, (size_t)H * S * S * 4));
        CHECK_RT(cudaMalloc(&dp_cth, (size_t)H * S * Dh * 4));
        CHECK_RT(cudaMalloc(&dp_ct, (size_t)S * D * 4));
        CHECK_RT(cudaMalloc(&dp_g, (size_t)S * F * 4));
        CHECK_RT(cudaMalloc(&dp_u, (size_t)S * F * 4));
        CHECK_RT(cudaMalloc(&dp_sw, (size_t)S * F * 4));
        CHECK_RT(cudaMalloc(&dp_o, (size_t)S * D * 4));

        CHECK_RT(cudaMemcpy(dp_x, hp_x, (size_t)S * D * 4, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(dp_wn1, hp_wn1, (size_t)D * 4, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(dp_wn2, hp_wn2, (size_t)D * 4, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(dp_wq, hp_wq, (size_t)D * D * 4, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(dp_wk, hp_wk, (size_t)D * D * 4, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(dp_wv, hp_wv, (size_t)D * D * 4, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(dp_wo, hp_wo, (size_t)D * D * 4, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(dp_wg, hp_wg, (size_t)D * F * 4, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(dp_wu, hp_wu, (size_t)D * F * 4, cudaMemcpyHostToDevice));
        CHECK_RT(cudaMemcpy(dp_wd, hp_wd, (size_t)F * D * 4, cudaMemcpyHostToDevice));

        cudaEvent_t ev0 = NULL, ev1 = NULL;
        CHECK_RT(cudaEventCreate(&ev0));
        CHECK_RT(cudaEventCreate(&ev1));
        CHECK_RT(cudaEventRecord(ev0, stream));

        uint32_t ud = (uint32_t)D, us = (uint32_t)S, uh = (uint32_t)H, udh = (uint32_t)Dh;
        uint32_t u_shd = (uint32_t)(S * H * Dh), u_sf = (uint32_t)(S * F), u_sd = (uint32_t)(S * D);
        uint32_t pos0 = 0;
        float tb = 100000.0f, attn_sc = 1.0f / sqrtf((float)Dh);

        // 1. RMSNorm1
        { void *a[] = { &dp_x, &dp_wn1, &dp_xn, &ud, &eps }; CHECK_CU(cuLaunchKernel(fn_rms, us, 1, 1, 64, 1, 1, 0, stream, a, NULL)); }
        // 2. Q, K, V via cublasLtMatmul (ROW order, 64x64 regblock SGEMM)
        CHECK_BL(lt_row_gemm(lt, (const float *)dp_xn, S, D, (const float *)dp_wq, D, (float *)dp_q, 1, 0, 0, 0, stream));
        CHECK_BL(lt_row_gemm(lt, (const float *)dp_xn, S, D, (const float *)dp_wk, D, (float *)dp_k, 1, 0, 0, 0, stream));
        CHECK_BL(lt_row_gemm(lt, (const float *)dp_xn, S, D, (const float *)dp_wv, D, (float *)dp_v, 1, 0, 0, 0, stream));
        // 3. RoPE Q & K
        { void *a[] = { &dp_q, &dp_q, &uh, &udh, &pos0, &tb }; CHECK_CU(cuLaunchKernel(fn_rope, us * uh, 1, 1, 32, 1, 1, 0, stream, a, NULL)); }
        { void *a[] = { &dp_k, &dp_k, &uh, &udh, &pos0, &tb }; CHECK_CU(cuLaunchKernel(fn_rope, us * uh, 1, 1, 32, 1, 1, 0, stream, a, NULL)); }
        // 4. Split heads [S, H, Dh] -> [H, S, Dh]
        { void *a[] = { &dp_q, &dp_qh, &us, &uh, &udh }; CHECK_CU(cuLaunchKernel(fn_split, (u_shd + 63) / 64, 1, 1, 64, 1, 1, 0, stream, a, NULL)); }
        { void *a[] = { &dp_k, &dp_kh, &us, &uh, &udh }; CHECK_CU(cuLaunchKernel(fn_split, (u_shd + 63) / 64, 1, 1, 64, 1, 1, 0, stream, a, NULL)); }
        { void *a[] = { &dp_v, &dp_vh, &us, &uh, &udh }; CHECK_CU(cuLaunchKernel(fn_split, (u_shd + 63) / 64, 1, 1, 64, 1, 1, 0, stream, a, NULL)); }
        // 5. Batched Q*K^T via cublasGemmStridedBatchedEx (column-major view: C^T[S,S] = K_h^T[S,Dh] * Q_h[Dh,S])
        {
            float alpha1 = 1.0f, beta0 = 0.0f;
            CHECK_BL(cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N,
                S, S, Dh, &alpha1,
                dp_kh, CUDA_R_32F, Dh, (long long)S * Dh,
                dp_qh, CUDA_R_32F, Dh, (long long)S * Dh,
                &beta0,
                dp_sc, CUDA_R_32F, S, (long long)S * S,
                H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        // 6. Causal Warp-32 Softmax
        { void *a[] = { &dp_sc, &us, &attn_sc }; CHECK_CU(cuLaunchKernel(fn_soft, uh * us, 1, 1, 64, 1, 1, 0, stream, a, NULL)); }
        // 7. Batched Attn * V via cublasGemmStridedBatchedEx (C^T[Dh,S] = V_h[Dh,S] * Attn_h[S,S])
        {
            float alpha1 = 1.0f, beta0 = 0.0f;
            CHECK_BL(cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_N, CUBLAS_OP_N,
                Dh, S, S, &alpha1,
                dp_vh, CUDA_R_32F, Dh, (long long)S * Dh,
                dp_sc, CUDA_R_32F, S, (long long)S * S,
                &beta0,
                dp_cth, CUDA_R_32F, Dh, (long long)S * Dh,
                H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        // 8. Merge heads + Out proj + Residual + RMSNorm2
        { void *a[] = { &dp_cth, &dp_ct, &us, &uh, &udh }; CHECK_CU(cuLaunchKernel(fn_merge, (u_shd + 63) / 64, 1, 1, 64, 1, 1, 0, stream, a, NULL)); }
        CHECK_BL(lt_row_gemm(lt, (const float *)dp_ct, S, D, (const float *)dp_wo, D, (float *)dp_x1, 1, 0, 0, 0, stream));
        { void *a[] = { &dp_x1, &dp_x, &u_sd }; CHECK_CU(cuLaunchKernel(fn_add, (u_sd + 63) / 64, 1, 1, 64, 1, 1, 0, stream, a, NULL)); }
        { void *a[] = { &dp_x1, &dp_wn2, &dp_xn, &ud, &eps }; CHECK_CU(cuLaunchKernel(fn_rms, us, 1, 1, 64, 1, 1, 0, stream, a, NULL)); }
        // 9. SwiGLU FFN via cublasLtMatmul
        CHECK_BL(lt_row_gemm(lt, (const float *)dp_xn, S, D, (const float *)dp_wg, F, (float *)dp_g, 1, 0, 0, 0, stream));
        CHECK_BL(lt_row_gemm(lt, (const float *)dp_xn, S, D, (const float *)dp_wu, F, (float *)dp_u, 1, 0, 0, 0, stream));
        { void *a[] = { &dp_g, &dp_u, &dp_sw, &u_sf }; CHECK_CU(cuLaunchKernel(fn_swiglu, (u_sf + 63) / 64, 1, 1, 64, 1, 1, 0, stream, a, NULL)); }
        CHECK_BL(lt_row_gemm(lt, (const float *)dp_sw, S, F, (const float *)dp_wd, D, (float *)dp_o, 1, 0, 0, 0, stream));
        { void *a[] = { &dp_o, &dp_x1, &u_sd }; CHECK_CU(cuLaunchKernel(fn_add, (u_sd + 63) / 64, 1, 1, 64, 1, 1, 0, stream, a, NULL)); }

        CHECK_RT(cudaEventRecord(ev1, stream));
        CHECK_RT(cudaEventSynchronize(ev1));
        float elapsed_ms = 0.0f;
        CHECK_RT(cudaEventElapsedTime(&elapsed_ms, ev0, ev1));

        size_t free_peak = 0;
        CHECK_RT(cudaMemGetInfo(&free_peak, &total_vram));
        CHECK_RT(cudaMemcpy(hp_out, dp_o, (size_t)S * D * 4, cudaMemcpyDeviceToHost));
        compare_arrays("SmolLM2_Prefill_Layer_S64", hp_out, hp_ref, S * D, 5e-4, &any_fail);
        printf("PREFILL_METRICS S=%d D=%d H=%d F=%d | latency=%.3f ms | vram_alloc=%.2f MiB\n",
               S, D, H, F, elapsed_ms, (double)(free_start - free_peak) / (1024.0 * 1024.0));

        CHECK_RT(cudaEventDestroy(ev0));
        CHECK_RT(cudaEventDestroy(ev1));
        CHECK_RT(cudaFree(dp_x)); CHECK_RT(cudaFree(dp_x1)); CHECK_RT(cudaFree(dp_xn));
        CHECK_RT(cudaFree(dp_wn1)); CHECK_RT(cudaFree(dp_wn2));
        CHECK_RT(cudaFree(dp_wq)); CHECK_RT(cudaFree(dp_wk)); CHECK_RT(cudaFree(dp_wv)); CHECK_RT(cudaFree(dp_wo));
        CHECK_RT(cudaFree(dp_wg)); CHECK_RT(cudaFree(dp_wu)); CHECK_RT(cudaFree(dp_wd));
        CHECK_RT(cudaFree(dp_q)); CHECK_RT(cudaFree(dp_k)); CHECK_RT(cudaFree(dp_v));
        CHECK_RT(cudaFree(dp_qh)); CHECK_RT(cudaFree(dp_kh)); CHECK_RT(cudaFree(dp_vh));
        CHECK_RT(cudaFree(dp_sc)); CHECK_RT(cudaFree(dp_cth)); CHECK_RT(cudaFree(dp_ct));
        CHECK_RT(cudaFree(dp_g)); CHECK_RT(cudaFree(dp_u)); CHECK_RT(cudaFree(dp_sw)); CHECK_RT(cudaFree(dp_o));
        free(hp_x); free(hp_wn1); free(hp_wq); free(hp_wk); free(hp_wv); free(hp_wo);
        free(hp_wn2); free(hp_wg); free(hp_wu); free(hp_wd); free(hp_out); free(hp_ref);
    }

    CHECK_RT(cudaFree(d_emb_q80)); CHECK_RT(cudaFree(d_attn_norm));
    CHECK_RT(cudaFree(d_wq)); CHECK_RT(cudaFree(d_wk)); CHECK_RT(cudaFree(d_wv)); CHECK_RT(cudaFree(d_wo));
    CHECK_RT(cudaFree(d_ffn_norm)); CHECK_RT(cudaFree(d_wgate)); CHECK_RT(cudaFree(d_wup)); CHECK_RT(cudaFree(d_wdown));
    CHECK_RT(cudaFree(d_x)); CHECK_RT(cudaFree(d_xn)); CHECK_RT(cudaFree(d_xq8));
    CHECK_RT(cudaFree(d_q)); CHECK_RT(cudaFree(d_k)); CHECK_RT(cudaFree(d_v)); CHECK_RT(cudaFree(d_o));
    CHECK_RT(cudaFree(d_gate)); CHECK_RT(cudaFree(d_up)); CHECK_RT(cudaFree(d_swiglu)); CHECK_RT(cudaFree(d_fq8)); CHECK_RT(cudaFree(d_down));
    free(h_emb_q80); free(h_attn_norm); free(h_wq); free(h_wk); free(h_wv); free(h_wo);
    free(h_ffn_norm); free(h_wgate); free(h_wup); free(h_wdown);
    free(h_x); free(h_xn); free(h_q); free(h_k); free(h_v); free(h_o);
    free(h_gate); free(h_up); free(h_swiglu); free(h_down); free(h_xq8); free(h_fq8);

    CHECK_RT(cudaStreamDestroy(stream));
    CHECK_BL(cublasLtDestroy(lt));
    CHECK_BL(cublasDestroy_v2(blas));
    CHECK_CU(cuModuleUnload(mod));

    size_t free_end = 0;
    CHECK_RT(cudaMemGetInfo(&free_end, &total_vram));
    printf("VRAM_CLEANUP free_start=%.2f MiB free_end=%.2f MiB\n",
           (double)free_start / (1024.0 * 1024.0), (double)free_end / (1024.0 * 1024.0));

    return any_fail ? 1 : 0;
}
"""


def run_standalone_ggml_operator_validation(gguf_path: Path) -> dict[str, Any]:
    """Builds and runs standalone ggml-cuda-style operator differential validation on RX 590."""
    ops_dir = WORK_BASE / "standalone_ops"
    ops_dir.mkdir(parents=True, exist_ok=True)
    fatbin_path = ops_dir / "smollm2_ops.fatbin"
    blob_path = ops_dir / "smollm2_blk0.bin"
    c_path = ops_dir / "standalone_ops.c"
    bin_path = ops_dir / "standalone_ops"

    tensor_info = extract_smollm2_layer0_blob(gguf_path, blob_path)
    fatbin_path.write_bytes(pack_lz4_fatbin(STANDALONE_OPS_PTX))
    c_path.write_text(STANDALONE_OPS_C)

    run_cmd(
        [
            "gcc",
            "-O2",
            "-Wall",
            "-Wextra",
            f"-I{INCLUDE_DIR}",
            str(c_path),
            f"-L{DIST_LIB}",
            f"-Wl,-rpath,{DIST_LIB}",
            "-lcuda",
            "-lcudart",
            "-lcublas",
            "-lcublasLt",
            "-lm",
            "-o",
            str(bin_path),
        ]
    )

    res = run_cmd([str(bin_path), str(fatbin_path), str(blob_path)], check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"standalone_ops failed rc={res.returncode}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    return {
        "status": "VULKAN_HARDWARE_PASS",
        "scope_note": (
            "Standalone ggml-cuda-style operator differential validation on RX 590 GME "
            "(NOT unmodified upstream llama-cli Milestone E)."
        ),
        "smollm2_extracted_tensors": tensor_info,
        "fatbin_bytes": fatbin_path.stat().st_size,
        "stdout": res.stdout.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AMDRIVE Phase III Milestone E (llama.cpp) Probe, Baseline & Operator Harness"
    )
    parser.add_argument("--skip-cpu-build", action="store_true")
    parser.add_argument("--skip-fatbin-probe", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    toolchain = probe_host_toolchain()
    if not toolchain["dist_lib_exists"]:
        raise SystemExit(
            f"Missing staged CUDA libraries in {DIST_LIB}; run ./tools/build_cuda_abi_libs.sh first."
        )

    llama_dir = ensure_llama_cpp()
    gguf_path = ensure_smollm2_gguf()
    audit = audit_dist_lib_and_ggml_cuda(
        llama_dir, probe_fatbins=not args.skip_fatbin_probe
    )
    cpu_res = build_and_run_cpu_baseline(
        llama_dir, gguf_path, skip_build=args.skip_cpu_build
    )
    cuda_res = try_build_and_run_unmodified_cuda(llama_dir, gguf_path, toolchain)
    vulkan_res = try_build_and_run_unmodified_vulkan(llama_dir, gguf_path, toolchain)
    standalone_res = run_standalone_ggml_operator_validation(gguf_path)

    report = {
        "milestone_e_status": cuda_res["status"],
        "toolchain": toolchain,
        "audit": audit,
        "cpu_baseline": cpu_res,
        "unmodified_llama_cuda": cuda_res,
        "unmodified_llama_vulkan": vulkan_res,
        "standalone_operator_validation": standalone_res,
    }

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2))

    print("=== HOST TOOLCHAIN SUMMARY ===")
    print(f"nvcc:   {toolchain['commands']['nvcc']}")
    print(f"clang+: {toolchain['commands']['clang++']} | extra_clangs={toolchain['extra_clangs']}")
    print(f"glslc:  {toolchain['commands']['glslc']} | vulkan_core.h={toolchain['vulkan_core_h']} | spirv_headers={toolchain['spirv_headers']}")
    print(f"g++:    {toolchain['commands']['g++']}")
    print(f"cmake:  {toolchain['commands']['cmake']}")

    print("\n=== DIST/LIB SYMBOL & FATBIN AUDIT ===")
    print(f"Exports: {audit['export_counts']} | cublasLt VERDEF: {audit['cublasLt_verdef_present']}")
    for lib, cov in audit["upstream_source_coverage"].items():
        print(f"  src {lib:20s}: {cov['covered']}/{cov['required']} | missing={cov['missing']}")
    if audit["prebuilt_ggml_cuda_probe"].get("present"):
        p = audit["prebuilt_ggml_cuda_probe"]
        for lib, cov in p["elf_symbol_coverage"].items():
            print(f"  elf {lib:20s}: {cov['covered']}/{cov['required']} | missing={cov['missing']}")
        print(f"  dlopen(RTLD_NOW): ok={p['dlopen_rtld_now_ok']} | err={p['dlopen_rtld_now_error']}")
        if "fatbin_cuModuleLoadData" in p:
            print(f"  150 sm_61 fatbin cuModuleLoadData: {p['fatbin_cuModuleLoadData']}")

    print("\n=== UNMODIFIED LLAMA.CPP CPU BASELINE (SmolLM2-135M Q4_0) ===")
    print(f"Version: {cpu_res['version']}")
    print(f"Output : {cpu_res['completion_stdout']}")
    print(f"Bench  : {cpu_res['llama_bench']}")

    print(f"\n=== UNMODIFIED MILESTONE E STATUS: CUDA={cuda_res['status']} | VULKAN={vulkan_res['status']} ===")
    if cuda_res["status"] == "BLOCKED":
        print(f"CUDA Blocker   : {cuda_res['reason']}")
        print(f"CUDA Pkgs      : {cuda_res['missing_packages']}")
        print(f"CUDA CMake     : {' '.join(CUDA_CMAKE_FLAGS)}")
    if vulkan_res["status"] == "BLOCKED":
        print(f"Vulkan Blocker : {vulkan_res['reason']}")
        print(f"Vulkan Pkgs    : {vulkan_res['missing_packages']}")
        print(f"Vulkan CMake   : {' '.join(VULKAN_CMAKE_FLAGS)}")

    print("\n=== STANDALONE ggml-cuda-STYLE OPERATOR VALIDATION (RX 590 GME) ===")
    print(standalone_res["stdout"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
