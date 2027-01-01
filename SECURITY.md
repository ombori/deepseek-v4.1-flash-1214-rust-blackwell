# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in this repository (such as memory unsafety in FFI/CUDA bindings, cross-tenant `cache_salt` isolation issues, parser/HTTP request handling issues, or `KvPark` path/file-handling bugs), please report it privately via GitHub Security Advisories on [`ombori/deepseek-v4.1-flash-1214-rust-blackwell`](https://github.com/ombori/deepseek-v4.1-flash-1214-rust-blackwell/security/advisories/new) rather than opening a public issue.

Please include:
- A description of the vulnerability and its potential impact.
- Steps to reproduce or a minimal proof of concept.
- Hardware, driver, CUDA, and Rust toolchain versions if relevant.

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.

## Pull Request & Supply-Chain Security Policy

To guard against supply-chain attacks, review fatigue, and unverified GPU regressions, all external contributions are reviewed under a zero-trust model regardless of prior contribution history:

- **Manual line-by-line review**: Every PR requires explicit maintainer review before merge. Repository write/triage access and auto-merge are never granted based on PR volume.
- **High-scrutiny surfaces**: Any change touching `Cargo.toml`, `Cargo.lock`, `build.rs`, `.github/`, `crates/ds-cuda/csrc/`, `unsafe` blocks, FFI boundaries, network/HTTP/filesystem/environment I/O, `cache_salt`/tenant boundaries, or binary/encoded test fixtures receives heightened security review.
- **No hidden or obfuscated code**: Pull requests must not contain bidirectional Unicode control characters (Trojan Source), opaque binary fixtures, or unexplained build/CI modifications.
- **Hardware verification gate**: All merged changes must compile cleanly with CUDA (`sm_120a`) and pass the full workspace test suite on Blackwell hardware. CPU-only or AI/agent-assisted PRs must disclose their testing scope honestly and may not claim unmeasured GPU performance.
