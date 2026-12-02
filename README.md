# amdrive

**Native Rust AMD GPU Driver & CUDA Compatibility Platform** targeting **AMD Radeon RX 590 / Polaris (`gfx803`, GCN 4.0)** on Linux `x86_64`.

> **Honest Status Notice:** `amdrive` is an active greenfield systems engineering project developed with an evidence-first, differential-testing methodology inspired by [QuixiAI/nvdriver](https://github.com/QuixiAI/nvdriver). See [STATUS.md](STATUS.md) and [HANDOFF.md](HANDOFF.md) for verified capabilities, open blockers, and current test results.

## Goals

- Evidence-backed `#![no_std]` Rust driver core and AMD Polaris (`gfx803`) Hardware Abstraction Layer.
- Strict type-safe GPU memory & virtual address space management (`HostAddr`, `GpuVa`, `PhysAddr`, `BufferHandle`).
- Native PTX -> LLVM IR -> `amdgcn-amd-amdhsa` (`gfx803`) compiler targeting AMD GCN 4.0 hardware directly (without requiring external ZLUDA or dropped-gfx803 ROCm installations).
- Rust CUDA Driver API (`libcuda.so.1`) and CUDA Runtime API (`libcudart.so`) compatibility layers with honest ABI support matrices.
- Immutable golden reference capture on real RX 590 hardware with strict byte-for-bit (SHA-256 + byte offset diff) and numerical (ULP / abs / rel / NaN / Inf) differential validation.

## Key Documents

- [AGENTS.md](AGENTS.md) — Mandatory agent workflow, Git rules, OSS research rules, testing gates, and safety policy.
- [ROADMAP.md](ROADMAP.md) — Phased implementation roadmap and exit criteria.
- [STATUS.md](STATUS.md) — Honest subsystem verification matrix.
- [HANDOFF.md](HANDOFF.md) — Current engineering checkpoint for resuming work.
- [SECURITY.md](SECURITY.md) — Hardware & host safety boundaries.
- [reference/manifest.toml](reference/manifest.toml) — Pinned upstream reference repositories, commit SHAs, and license audit.
- [reports/hardware.md](reports/hardware.md) — Verified RX 590 GME (`1002:6fdf` rev `0xe7`, 36 CUs, `gfx803`) hardware survey.
- [reverse-engineering/hardware-specifications/polaris10-gfx803.md](reverse-engineering/hardware-specifications/polaris10-gfx803.md) — Polaris10 / `gfx803` technical specification.
