# Contributing to amdrive

All contributors (human and AI agents) must follow the engineering standards in [AGENTS.md](AGENTS.md) and safety boundaries in [SECURITY.md](SECURITY.md).

## Mandatory Pre-Commit Checks

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## Evidence & Attribution Rules

1. Cite upstream repository URLs, file paths, and exact commit SHAs in `reference/manifest.toml` and specification documents before implementing hardware or ABI constants.
2. Never commit proprietary firmware blobs, closed binaries, secrets, or fabricated test outputs.
3. Keep `amdrive-core`, `amdrive-polaris`, and `amdrive-memory` `#![no_std]` and `#![forbid(unsafe_code)]`.
4. Every `unsafe` block in FFI crates (`amdrive-llvm`, `amdrive-cuda`) must include a `// SAFETY:` justification.
5. Never conflate offline tests or numerical tolerance passes with `STRICT PASS` or `HARDWARE_PASS`.
