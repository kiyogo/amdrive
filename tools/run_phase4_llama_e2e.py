#!/usr/bin/env python3
"""
AMDRIVE Phase IV §§15-18: Real Unmodified `llama.cpp` Multi-Backend E2E Harness.

Runs unmodified upstream `llama.cpp` (`llama-server` 2.83.0, commit `33aeb17`)
across three identical backends on AMD Radeon RX 590 GME (`gfx803`, 8 GiB VRAM):
  1. CPU baseline (`llama.cpp-linux-x86_64-avx2-2.83.0`, `-ngl 0`)
  2. Mesa RADV Vulkan baseline (`llama.cpp-linux-x86_64-vulkan-avx2-2.83.0`, `-ngl 99`)
  3. CUDA-on-amdrive (`llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.83.0`,
     `LD_LIBRARY_PATH=<repo>/dist/lib:<cuda_dir>`, `-ngl 99`)

Honesty & Reporting Policy:
- Never modifies `llama.cpp` binaries or source algorithms.
- Never silently falls back to CPU when CUDA offloading is requested.
- Reports exact layer offload counts, VRAM buffers, timings, token/logprob diffs,
  150-module `cuModuleLoadData` pass/fail counts, and VRAM leak checks.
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
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_LIB = Path(os.environ.get("AMDRIVE_DIST_LIB", str(ROOT_DIR / "dist" / "lib")))
WORK_BASE = Path("/tmp/amdrive-llama-p4")
MODELS_DIR = WORK_BASE / "models"

LMSTUDIO_BASE = Path("/home/ngson/.lmstudio/extensions/backends")
CPU_DIR = LMSTUDIO_BASE / "llama.cpp-linux-x86_64-avx2-2.83.0"
VULKAN_DIR = LMSTUDIO_BASE / "llama.cpp-linux-x86_64-vulkan-avx2-2.83.0"
CUDA_DIR = LMSTUDIO_BASE / "llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.83.0"

HF_BASE = "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/"
MODELS = {
    "Q4_0": {
        "filename": "SmolLM2-135M-Instruct-Q4_0.gguf",
        "sha256": "bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03",
    },
    "Q4_K_M": {
        "filename": "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        "sha256": "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
    },
    "Q8_0": {
        "filename": "SmolLM2-135M-Instruct-Q8_0.gguf",
        "sha256": "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83",
    },
    "f16": {
        "filename": "SmolLM2-135M-Instruct-f16.gguf",
        "sha256": "f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57",
    },
}

DETERMINISTIC_PROMPT = (
    "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
)
EXTRA_REASONING_PROMPT = (
    "<|im_start|>user\nWrite a Python function add(a, b) that returns their sum, and explain in one short sentence.<|im_end|>\n<|im_start|>assistant\n"
)


def first_line(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s:
            return s
    return ""


def run_cmd(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=env, text=True, capture_output=True, check=check)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def ensure_models(quants: list[str]) -> dict[str, Path]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for q in quants:
        spec = MODELS[q]
        dest = MODELS_DIR / spec["filename"]
        if not dest.exists():
            url = HF_BASE + spec["filename"]
            print(f"[download] {spec['filename']} -> {dest}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "amdrive-p4/1.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
        digest = sha256_file(dest)
        if digest != spec["sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for {dest}: got {digest}, expected {spec['sha256']}"
            )
        paths[q] = dest
    return paths


def probe_toolchain_and_libs() -> dict[str, Any]:
    tools = {}
    for name in ("nvcc", "g++-13", "g++", "gcc", "cmake", "ninja", "glslc", "vulkaninfo"):
        p = shutil.which(name)
        ver = None
        if p:
            r = run_cmd([p, "--version"])
            ver = first_line(r.stdout or r.stderr)
        tools[name] = {"present": bool(p), "path": p, "version": ver}

    headers = {
        "vulkan_core_h": Path("/usr/include/vulkan/vulkan_core.h").exists(),
        "spirv_h": Path("/usr/include/spirv/unified1/spirv.h").exists(),
    }

    libs = ["libcuda.so.1", "libcudart.so.11.0", "libcublas.so.11", "libcublasLt.so.11", "libcudnn.so.9"]
    dist_status = {l: (DIST_LIB / l).exists() for l in libs}

    cuda_so = CUDA_DIR / "libggml-cuda.so"
    dlopen_ok = False
    dlopen_err = ""
    if cuda_so.exists() and all(dist_status.values()):
        preload = [str(DIST_LIB / l) for l in libs[:4]] + [str(CUDA_DIR / "libggml-base.so")]
        code = (
            "import ctypes, os\n"
            f"for p in {preload!r}:\n"
            "    ctypes.CDLL(p, mode=os.RTLD_NOW | os.RTLD_GLOBAL)\n"
            f"ctypes.CDLL({str(cuda_so)!r}, mode=os.RTLD_NOW | os.RTLD_GLOBAL)\n"
            "print('DLOPEN_OK')\n"
        )
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{DIST_LIB}:{CUDA_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        res = run_cmd([sys.executable, "-c", code], env=env)
        dlopen_ok = "DLOPEN_OK" in res.stdout
        if not dlopen_ok:
            dlopen_err = first_line(res.stderr.splitlines()[-1] if res.stderr else res.stdout)

    return {
        "tools": tools,
        "headers": headers,
        "dist_lib": str(DIST_LIB),
        "dist_lib_exists": dist_status,
        "prebuilt_283_exists": {
            "cpu": (CPU_DIR / "llama-server").exists(),
            "vulkan": (VULKAN_DIR / "llama-server").exists(),
            "cuda": (CUDA_DIR / "llama-server").exists() and cuda_so.exists(),
        },
        "libggml_cuda_dlopen_now": dlopen_ok,
        "libggml_cuda_dlopen_error": dlopen_err,
    }


def probe_150_modules() -> dict[str, Any]:
    cuda_so = CUDA_DIR / "libggml-cuda.so"
    sw = run_cmd(["readelf", "-SW", str(cuda_so)], check=True).stdout
    off = sz = 0
    for line in sw.splitlines():
        if ".nv_fatbin" in line:
            parts = line.split()
            idx = parts.index(".nv_fatbin")
            off = int(parts[idx + 3], 16)
            sz = int(parts[idx + 4], 16)
            break

    libcuda = ctypes.CDLL(str(DIST_LIB / "libcuda.so.1"), mode=os.RTLD_GLOBAL)
    libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    libcuda.cuModuleLoadData.restype = ctypes.c_int
    libcuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
    libcuda.cuModuleUnload.restype = ctypes.c_int
    libcuda.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    libcuda.cuCtxCreate_v2.restype = ctypes.c_int
    libcuda.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
    libcuda.cuCtxDestroy_v2.restype = ctypes.c_int

    assert libcuda.cuInit(0) == 0
    dev = ctypes.c_int(0)
    assert libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
    ctx = ctypes.c_void_p()
    assert libcuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0

    with open(cuda_so, "rb") as f:
        f.seek(off)
        data = f.read(sz)

    pos = total = passed = 0
    errs: collections.Counter[int] = collections.Counter()
    failed_mods: list[dict[str, Any]] = []
    t0 = time.monotonic()
    while pos + 16 <= len(data):
        magic, _, hdr_size, fat_size = struct.unpack_from("<IHHQ", data, pos)
        if magic != 0xBA55ED50:
            pos += 8
            continue
        end = pos + hdr_size + fat_size
        blob = data[pos:end]
        buf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
        mod = ctypes.c_void_p()
        rc = libcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        if rc == 0:
            passed += 1
            libcuda.cuModuleUnload(mod)
        else:
            errs[rc] += 1
            if len(failed_mods) < 20:
                failed_mods.append({"module_index": total, "cu_result": rc})
        total += 1
        pos = (end + 7) & ~7

    elapsed_s = time.monotonic() - t0
    libcuda.cuCtxDestroy_v2(ctx)
    return {
        "total_containers": total,
        "passed": passed,
        "failed": total - passed,
        "error_counts": {str(k): v for k, v in errs.items()},
        "failed_sample": failed_mods,
        "elapsed_s": round(elapsed_s, 2),
    }


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def query_vram_free_mb() -> tuple[float, float] | None:
    try:
        libcuda = ctypes.CDLL(str(DIST_LIB / "libcuda.so.1"))
        libcuda.cuMemGetInfo_v2.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        libcuda.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        libcuda.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        if libcuda.cuInit(0) != 0:
            return None
        dev = ctypes.c_int(0)
        if libcuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        ctx = ctypes.c_void_p()
        if libcuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) != 0:
            return None
        free_b, total_b = ctypes.c_size_t(), ctypes.c_size_t()
        rc = libcuda.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b))
        libcuda.cuCtxDestroy_v2(ctx)
        if rc != 0:
            return None
        return round(free_b.value / 1048576.0, 2), round(total_b.value / 1048576.0, 2)
    except Exception:
        return None


def parse_server_log(log_text: str) -> dict[str, Any]:
    offload = None
    m = re.search(r"offloaded\s+(\d+/\d+)\s+layers\s+to\s+GPU", log_text)
    if m:
        offload = m.group(1)

    devices: list[str] = []
    for line in log_text.splitlines():
        if "using device " in line or "CUDA0" in line or "Vulkan0" in line:
            if any(k in line for k in ("using device", "buffer size", "offloaded", "VMM", "compute capability")):
                devices.append(line.strip())

    bufs: dict[str, float] = {}
    for m in re.finditer(
        r"(Vulkan0|CUDA0|Vulkan_Host|CUDA_Host|CPU_Mapped)\s+(model|KV|compute|output)\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB",
        log_text,
    ):
        bufs[f"{m.group(1)}_{m.group(2)}_MiB"] = float(m.group(3))

    graphs_reused = None
    m_gr = re.findall(r"graphs reused\s*=\s*(\d+)", log_text)
    if m_gr:
        graphs_reused = int(m_gr[-1])

    graph_reallocs = None
    m_grr = re.findall(r"graph reallocs\s*=\s*(\d+)", log_text)
    if m_grr:
        graph_reallocs = int(m_grr[-1])

    cuda_errors = [
        line.strip()
        for line in log_text.splitlines()
        if "CUDA error" in line or "CUBLAS_STATUS_" in line
    ]

    return {
        "layers_offloaded": offload,
        "buffers_mib": bufs,
        "graphs_reused": graphs_reused,
        "graph_reallocs": graph_reallocs,
        "cuda_errors": cuda_errors[:10],
        "device_lines": devices[:15],
    }


def run_backend_server(
    backend: str,
    quant: str,
    model_path: Path,
    *,
    n_predict: int,
    ctx_size: int,
    timeout_s: int,
    prompt: str = DETERMINISTIC_PROMPT,
    disable_cuda_graphs: bool = False,
    log_tag: str | None = None,
) -> dict[str, Any]:
    if backend == "cpu":
        bdir = CPU_DIR
        extra = ["-ngl", "0", "-fa", "off", "--no-warmup"]
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{bdir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    elif backend == "vulkan":
        bdir = VULKAN_DIR
        extra = ["-ngl", "99", "-fa", "off", "--no-warmup"]
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{bdir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    elif backend == "cuda":
        bdir = CUDA_DIR
        extra = ["-ngl", "99", "-fa", "off", "--no-warmup"]
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{DIST_LIB}:{bdir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        if disable_cuda_graphs:
            env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        else:
            env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
    else:
        raise ValueError(f"Unknown backend {backend}")

    server_bin = bdir / "llama-server"
    port = free_port()
    tag = log_tag or f"{backend}_{quant}"
    log_path = WORK_BASE / f"server_{tag}.log"
    WORK_BASE.mkdir(parents=True, exist_ok=True)

    # First verify --list-devices for GPU backends so we detect init failure cleanly
    if backend in ("vulkan", "cuda"):
        ld_res = run_cmd([str(server_bin), "--list-devices"], env=env)
        if ld_res.returncode != 0:
            return {
                "status": "FAILED",
                "stage": "list_devices",
                "returncode": ld_res.returncode,
                "stdout": ld_res.stdout[-1000:],
                "stderr": ld_res.stderr[-1500:],
            }

    cmd = [
        str(server_bin),
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "-v",
        *extra,
    ]
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)

    try:
        t0 = time.monotonic()
        ready = False
        while time.monotonic() - t0 < timeout_s:
            rc = proc.poll()
            if rc is not None:
                log_txt = log_path.read_text(errors="ignore")
                return {
                    "status": "FAILED",
                    "stage": "server_startup",
                    "returncode": rc,
                    "log_tail": "\n".join(log_txt.splitlines()[-40:]),
                }
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)

        if not ready:
            log_txt = log_path.read_text(errors="ignore")
            return {
                "status": "FAILED",
                "stage": "health_timeout",
                "log_tail": "\n".join(log_txt.splitlines()[-40:]),
            }

        load_ms = round((time.monotonic() - t0) * 1000.0, 2)

        payload = json.dumps(
            {
                "prompt": prompt,
                "n_predict": n_predict,
                "temperature": 0.0,
                "seed": 42,
                "n_probs": 5,
                "cache_prompt": False,
            }
        ).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        t_req = time.monotonic()
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            resp = json.loads(r.read())
        wall_ms = round((time.monotonic() - t_req) * 1000.0, 2)

        # Measure warm TTFT (1-token decode) on the already-loaded model.
        ttft_payload = json.dumps(
            {
                "prompt": prompt,
                "n_predict": 1,
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": False,
            }
        ).encode()
        ttft_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=ttft_payload,
            headers={"Content-Type": "application/json"},
        )
        t_ttft = time.monotonic()
        with urllib.request.urlopen(ttft_req, timeout=timeout_s) as r:
            _ = json.loads(r.read())
        ttft_ms = round((time.monotonic() - t_ttft) * 1000.0, 2)
    except Exception as exc:
        log_txt = log_path.read_text(errors="ignore")
        return {
            "status": "FAILED",
            "stage": "completion_request",
            "error": str(exc),
            "log_tail": "\n".join(log_txt.splitlines()[-40:]),
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    log_txt = log_path.read_text(errors="ignore")
    parsed_log = parse_server_log(log_txt)
    if backend in ("vulkan", "cuda") and not parsed_log["layers_offloaded"]:
        return {
            "status": "FAILED",
            "stage": "offload_verification",
            "error": f"Expected GPU layer offload for {backend}, got none (silent CPU fallback forbidden)",
            "log_tail": "\n".join(log_txt.splitlines()[-40:]),
        }

    timings = resp.get("timings", {})
    probs = resp.get("completion_probabilities", [])
    tok0 = probs[0] if probs else {}
    dev_prefix = "Vulkan0_" if backend == "vulkan" else ("CUDA0_" if backend == "cuda" else None)
    peak_dev_vram = (
        round(
            sum(v for k, v in parsed_log["buffers_mib"].items() if dev_prefix and k.startswith(dev_prefix)),
            2,
        )
        if dev_prefix
        else 0.0
    )
    return {
        "status": "PASS",
        "load_ms": load_ms,
        "wall_ms": wall_ms,
        "ttft_ms": ttft_ms,
        "peak_device_vram_mib": peak_dev_vram,
        "content": resp.get("content", ""),
        "tokens_predicted": resp.get("tokens_predicted"),
        "stop_type": resp.get("stop_type"),
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": round(float(timings.get("prompt_ms", 0.0)), 2),
        "prompt_per_second": round(float(timings.get("prompt_per_second", 0.0)), 2),
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": round(float(timings.get("predicted_ms", 0.0)), 2),
        "predicted_per_second": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "tok0_id": tok0.get("id"),
        "tok0_token": tok0.get("token"),
        "tok0_logprob": tok0.get("logprob"),
        "tok0_top5": tok0.get("top_logprobs", []),
        "token_ids": [p.get("id") for p in probs],
        "token_logprobs": [p.get("logprob") for p in probs],
        **parsed_log,
    }


def compare_runs(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    if ref.get("status") != "PASS" or cand.get("status") != "PASS":
        return {"comparable": False}
    ref_ids = ref.get("token_ids", [])
    cand_ids = cand.get("token_ids", [])
    exact_tokens = ref_ids == cand_ids and len(ref_ids) > 0
    prefix_match = 0
    for a, b in zip(ref_ids, cand_ids):
        if a == b:
            prefix_match += 1
        else:
            break
    ref_lps = ref.get("token_logprobs", [])
    cand_lps = cand.get("token_logprobs", [])
    prefix_lp_diffs = [
        abs(float(a) - float(b))
        for a, b in zip(ref_lps[:prefix_match], cand_lps[:prefix_match])
        if a is not None and b is not None
    ]
    ref_top5 = {x["id"]: float(x["logprob"]) for x in ref.get("tok0_top5", []) if "id" in x}
    cand_top5 = {x["id"]: float(x["logprob"]) for x in cand.get("tok0_top5", []) if "id" in x}
    common_top5 = sorted(set(ref_top5) & set(cand_top5))
    top5_diffs = [abs(ref_top5[k] - cand_top5[k]) for k in common_top5]
    return {
        "comparable": True,
        "exact_text_match": ref.get("content") == cand.get("content"),
        "exact_token_ids_match": exact_tokens,
        "token_prefix_match": f"{prefix_match}/{len(ref_ids)}",
        "tok0_logprob_abs_diff": round(
            abs(float(ref.get("tok0_logprob", 0.0)) - float(cand.get("tok0_logprob", 0.0))), 6
        ),
        "tok0_top5_overlap": f"{len(common_top5)}/{len(ref_top5)}",
        "tok0_top5_max_logprob_abs_diff": round(max(top5_diffs), 6) if top5_diffs else None,
        "prefix_max_logprob_abs_diff": round(max(prefix_lp_diffs), 6) if prefix_lp_diffs else None,
    }


def verify_report(report: dict[str, Any], backends: list[str], quants: list[str]) -> list[str]:
    failures: list[str] = []
    mod_gate = report.get("module_load_150_gate")
    if mod_gate is not None:
        if mod_gate.get("failed", 1) != 0 or mod_gate.get("passed", 0) != mod_gate.get("total_containers", -1):
            failures.append(f"150-module gate failed: {mod_gate}")

    results = report.get("results", {})
    comparisons = report.get("comparisons", {})
    for q in quants:
        for b in backends:
            res = results.get(q, {}).get(b, {})
            if res.get("status") != "PASS":
                failures.append(f"{b}/{q} status={res.get('status')}")
                continue
            if res.get("cuda_errors"):
                failures.append(f"{b}/{q} had cuda_errors={res['cuda_errors']}")
            if b == "cuda":
                if res.get("layers_offloaded") != "31/31":
                    failures.append(f"cuda/{q} offload={res.get('layers_offloaded')} != 31/31")
                if not res.get("content", "").strip():
                    failures.append(f"cuda/{q} generated empty text")
        if "cuda" in backends:
            for ref_b in ("cpu", "vulkan"):
                if ref_b in backends:
                    cmp_key = f"cuda_vs_{ref_b}"
                    c = comparisons.get(q, {}).get(cmp_key, {})
                    if not c.get("comparable"):
                        failures.append(f"{q} {cmp_key} not comparable")
                    elif c.get("tok0_logprob_abs_diff", 99.0) > 0.05:
                        failures.append(f"{q} {cmp_key} tok0_logprob_abs_diff={c.get('tok0_logprob_abs_diff')} > 0.05")
                    elif int(str(c.get("token_prefix_match", "0/1")).split("/")[0]) < 1:
                        failures.append(f"{q} {cmp_key} tok0 mismatch: prefix={c.get('token_prefix_match')}")

    vb = report.get("vram_before_mib")
    va = report.get("vram_after_mib")
    if vb and va:
        leak = round(abs(float(vb[0]) - float(va[0])), 2)
        if leak > 32.0:
            failures.append(f"VRAM delta after runs = {leak} MiB > 32 MiB")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description="AMDRIVE Phase IV Real llama.cpp E2E Harness")
    ap.add_argument(
        "--mode",
        choices=("full", "smoke", "verify"),
        default="full",
        help="Execution preset: full (3 backends x 4 quants + graphs toggle + multi-prompt), smoke (cuda Q4_0/f16), verify (full + strict assertions)",
    )
    ap.add_argument(
        "--backends",
        default=None,
        help="Comma-separated backends to run (cpu,vulkan,cuda)",
    )
    ap.add_argument(
        "--quants",
        default=None,
        help="Comma-separated SmolLM2-135M-Instruct quantizations",
    )
    ap.add_argument("--n-predict", type=int, default=32)
    ap.add_argument("--ctx-size", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--skip-150-gate", action="store_true")
    ap.add_argument("--no-extra-checks", action="store_true", help="Skip Q4_0 graphs-toggle and extra reasoning prompt")
    ap.add_argument("--verify", action="store_true", help="Enforce strict parity & VRAM leak assertions")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "smoke":
        backends = [b.strip() for b in (args.backends or "cuda").split(",") if b.strip()]
        quants = [q.strip() for q in (args.quants or "Q4_0,f16").split(",") if q.strip()]
        skip_150 = True
        run_extra = False
        do_verify = args.verify
    else:
        backends = [b.strip() for b in (args.backends or "cpu,vulkan,cuda").split(",") if b.strip()]
        quants = [q.strip() for q in (args.quants or "Q4_0,Q4_K_M,Q8_0,f16").split(",") if q.strip()]
        skip_150 = args.skip_150_gate
        run_extra = not args.no_extra_checks
        do_verify = args.verify or (args.mode == "verify")

    print("=== [1/4] Probing host toolchain & dist/lib ===", flush=True)
    toolchain = probe_toolchain_and_libs()
    print(json.dumps(toolchain, indent=2), flush=True)

    mod_gate: dict[str, Any] | None = None
    if not skip_150:
        print("=== [2/4] Running 150-module cuModuleLoadData gate ===", flush=True)
        mod_gate = probe_150_modules()
        print(json.dumps(mod_gate, indent=2), flush=True)

    print("=== [3/4] Ensuring SmolLM2-135M GGUF weights ===", flush=True)
    model_paths = ensure_models(quants)

    vram_before = query_vram_free_mb()
    print(f"VRAM before runs (free, total MiB): {vram_before}", flush=True)

    print("=== [4/4] Running multi-backend llama-server inference ===", flush=True)
    results: dict[str, dict[str, Any]] = {}
    comparisons: dict[str, dict[str, Any]] = {}
    for q in quants:
        results[q] = {}
        for b in backends:
            print(f"-> running backend={b} quant={q}...", flush=True)
            res = run_backend_server(
                b, q, model_paths[q],
                n_predict=args.n_predict,
                ctx_size=args.ctx_size,
                timeout_s=args.timeout,
            )
            results[q][b] = res
            print(
                f"   {b}/{q}: status={res['status']} offload={res.get('layers_offloaded')} "
                f"pp={res.get('prompt_per_second')} tg={res.get('predicted_per_second')} "
                f"graphs={res.get('graphs_reused')}",
                flush=True,
            )
        comparisons[q] = {}
        if "cpu" in results[q] and "vulkan" in results[q]:
            comparisons[q]["vulkan_vs_cpu"] = compare_runs(results[q]["cpu"], results[q]["vulkan"])
        if "cpu" in results[q] and "cuda" in results[q]:
            comparisons[q]["cuda_vs_cpu"] = compare_runs(results[q]["cpu"], results[q]["cuda"])
        if "vulkan" in results[q] and "cuda" in results[q]:
            comparisons[q]["cuda_vs_vulkan"] = compare_runs(results[q]["vulkan"], results[q]["cuda"])

    graphs_toggle: dict[str, Any] = {}
    if run_extra and "cuda" in backends and "Q4_0" in model_paths:
        print("-> running Q4_0 CUDA Graphs OFF (GGML_CUDA_DISABLE_GRAPHS=1) check...", flush=True)
        q4_nograph = run_backend_server(
            "cuda", "Q4_0", model_paths["Q4_0"],
            n_predict=args.n_predict,
            ctx_size=args.ctx_size,
            timeout_s=args.timeout,
            disable_cuda_graphs=True,
            log_tag="cuda_Q4_0_nograph",
        )
        graphs_toggle = {
            "cuda_graphs_on": results.get("Q4_0", {}).get("cuda"),
            "cuda_graphs_off": q4_nograph,
            "graphs_on_vs_off": compare_runs(results.get("Q4_0", {}).get("cuda", {}), q4_nograph),
        }

    extra_prompt_results: dict[str, Any] = {}
    if run_extra and "Q4_0" in model_paths:
        print("-> running multi-prompt coding/reasoning coherence check (Q4_0, n_predict=48)...", flush=True)
        ep_runs: dict[str, Any] = {}
        for b in backends:
            ep_runs[b] = run_backend_server(
                b, "Q4_0", model_paths["Q4_0"],
                n_predict=48,
                ctx_size=args.ctx_size,
                timeout_s=args.timeout,
                prompt=EXTRA_REASONING_PROMPT,
                log_tag=f"{b}_Q4_0_extra",
            )
        extra_prompt_results = {
            "prompt": EXTRA_REASONING_PROMPT,
            "n_predict": 48,
            "runs": ep_runs,
            "cuda_vs_cpu": compare_runs(ep_runs["cpu"], ep_runs["cuda"]) if "cpu" in ep_runs and "cuda" in ep_runs else None,
            "cuda_vs_vulkan": compare_runs(ep_runs["vulkan"], ep_runs["cuda"]) if "vulkan" in ep_runs and "cuda" in ep_runs else None,
        }

    vram_after = query_vram_free_mb()
    print(f"VRAM after runs (free, total MiB): {vram_after}", flush=True)

    report = {
        "toolchain": toolchain,
        "module_load_150_gate": mod_gate,
        "vram_before_mib": vram_before,
        "vram_after_mib": vram_after,
        "results": results,
        "comparisons": comparisons,
        "graphs_toggle": graphs_toggle or None,
        "extra_prompt_results": extra_prompt_results or None,
    }
    verify_failures: list[str] = []
    if do_verify:
        verify_failures = verify_report(report, backends, quants)
        report["verify_failures"] = verify_failures
        report["verify_passed"] = len(verify_failures) == 0

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2))

    # Exit non-zero if any requested backend failed
    any_fail = any(
        res.get("status") != "PASS"
        for q_map in results.values()
        for res in q_map.values()
    )
    if verify_failures:
        print("VERIFY_FAILURES:", json.dumps(verify_failures, indent=2), flush=True)
        return 1
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
