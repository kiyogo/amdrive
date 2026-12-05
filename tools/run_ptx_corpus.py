#!/usr/bin/env python3
"""Reproducible PTX Corpus Harness (Phase IV §§3 & 10) for amdrive.

Scans:
1. Repository MIT PTX fixtures in `tests/cuda-api/*.ptx` (always present).
2. Read-only host `libggml-cuda.so` `.nv_fatbin` containers (150 sm_61 PTX 7.8 modules,
   never copied into the repository; gracefully skipped if absent on CI).

Optionally runs Gate D (`libLLVM 21` -> `amdgcn-amd-amdhsa` `gfx803` ELF64 codegen)
and emits JSON reports for `reports/ptx-corpus-phase4.md`.
"""

import argparse
import glob
import json
import os
import subprocess
import sys

DEFAULT_LIBGGML = (
    "/home/ngson/.lmstudio/extensions/backends/"
    "llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.83.0/libggml-cuda.so"
)

SMOLLM2_OP_TAGS = [
    "get_rows",
    "rms_norm",
    "rope",
    "quantize_q8_1",
    "mul_mat_vec_q",
    "mul_mat_q",
    "mul_mat_vec_f",
    "soft_max",
    "cpy",
    "set_rows",
    "silu",
    "swiglu",
    "glu",
    "bin_bcast",
    "flash_attn",
]


def run_cmd(cmd, env):
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.stdout


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="AMDRIVE Phase IV PTX Corpus Runner")
    parser.add_argument(
        "--libggml",
        default=DEFAULT_LIBGGML,
        help="Read-only path to libggml-cuda.so (skipped if missing)",
    )
    parser.add_argument(
        "--check-llvm",
        action="store_true",
        help="Also run Gate D libLLVM-21 gfx803 ELF64 codegen verification",
    )
    parser.add_argument(
        "--llvm-limit",
        type=int,
        default=0,
        help="Optional limit on number of modules compiled via LLVM ELF64 (0 = all)",
    )
    parser.add_argument("--json-out", default="", help="Optional output path for JSON audit")
    args = parser.parse_args()

    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", os.path.join(repo_root, "target"))

    # Build corpus_audit once in release mode
    subprocess.run(
        ["cargo", "build", "--release", "-p", "amdrive-ptx", "--example", "corpus_audit"],
        cwd=repo_root,
        env=env,
        check=True,
    )
    audit_bin = os.path.join(env["CARGO_TARGET_DIR"], "release", "examples", "corpus_audit")

    fixtures = sorted(glob.glob(os.path.join(repo_root, "tests", "cuda-api", "*.ptx")))
    if not fixtures:
        raise RuntimeError("No repository MIT PTX fixtures found in tests/cuda-api/*.ptx")

    fx_stdout = run_cmd([audit_bin, "--json", *fixtures], env)
    fixture_rows = [json.loads(line) for line in fx_stdout.splitlines() if line.strip()]
    fx_parse = sum(1 for r in fixture_rows if r["parse_pass"])
    fx_llvm = sum(1 for r in fixture_rows if r["llvm_pass"])
    fx_spirv = sum(1 for r in fixture_rows if r["spirv_pass"])
    print(
        f"[MIT Fixtures] {len(fixture_rows)} files: "
        f"GateA={fx_parse}/{len(fixture_rows)}, "
        f"GateB={fx_llvm}/{len(fixture_rows)}, "
        f"GateC={fx_spirv}/{len(fixture_rows)}"
    )

    corpus_rows = []
    if os.path.isfile(args.libggml):
        ggml_stdout = run_cmd([audit_bin, "--json", args.libggml], env)
        corpus_rows = [json.loads(line) for line in ggml_stdout.splitlines() if line.strip()]
        total = len(corpus_rows)
        kb = sum(1 for r in corpus_rows if r["kernels"] > 0)
        ga = sum(1 for r in corpus_rows if r["parse_pass"])
        gb = sum(1 for r in corpus_rows if r["llvm_pass"])
        gc = sum(1 for r in corpus_rows if r["spirv_pass"])
        k_pass = sum(r["spirv_kernels_pass"] for r in corpus_rows)
        k_tot = sum(r["kernels"] for r in corpus_rows)
        smol_mods = [
            r
            for r in corpus_rows
            if any(tag in r.get("first_kernel", "") for tag in SMOLLM2_OP_TAGS)
        ]
        smol_gc = sum(1 for r in smol_mods if r["spirv_pass"])
        print(
            f"[libggml-cuda.so (read-only)] {total} fatbin modules ({kb} kernel-bearing, {k_tot} kernels): "
            f"GateA={ga}/{total}, GateB={gb}/{kb} (empty={total-kb}), "
            f"GateC={gc}/{kb} ({k_pass}/{k_tot} kernels), "
            f"SmolLM2-matched={smol_gc}/{len(smol_mods)}"
        )

        if args.check_llvm:
            subprocess.run(
                [
                    "cargo",
                    "build",
                    "--release",
                    "-p",
                    "amdrive-llvm",
                    "--example",
                    "llvm_corpus_audit",
                ],
                cwd=repo_root,
                env=env,
                check=True,
            )
            llvm_bin = os.path.join(
                env["CARGO_TARGET_DIR"], "release", "examples", "llvm_corpus_audit"
            )
            lcmd = [llvm_bin, "--json"]
            if args.llvm_limit > 0:
                lcmd.extend(["--limit", str(args.llvm_limit)])
            lcmd.append(args.libggml)
            l_stdout = run_cmd(lcmd, env)
            l_map = {
                r["id"]: r for r in (json.loads(ln) for ln in l_stdout.splitlines() if ln.strip())
            }
            for r in corpus_rows:
                if r["id"] in l_map:
                    r["llvm_elf_pass"] = l_map[r["id"]]["llvm_elf_pass"]
                    if "elf_bytes" in l_map[r["id"]]:
                        r["elf_bytes"] = l_map[r["id"]]["elf_bytes"]
                    if "err" in l_map[r["id"]]:
                        r["llvm_elf_err"] = l_map[r["id"]]["err"]
            elf_ok = sum(1 for r in l_map.values() if r["llvm_elf_pass"])
            print(f"[Gate D libLLVM-21 gfx803 ELF64] passed {elf_ok}/{len(l_map)} checked modules")
    else:
        print(f"[INFO] {args.libggml} not present on host; skipping external corpus scan cleanly.")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"fixtures": fixture_rows, "libggml_cuda": corpus_rows}, f, indent=2)
        print(f"Wrote JSON report -> {args.json_out}")

    if fx_parse != len(fixture_rows) or fx_llvm != len(fixture_rows) or fx_spirv != len(fixture_rows):
        return 1
    if corpus_rows:
        kb = sum(1 for r in corpus_rows if r["kernels"] > 0)
        if ga != len(corpus_rows) or gb < kb or gc < kb:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
