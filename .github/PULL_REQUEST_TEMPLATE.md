## Summary

<!-- What does this PR change and why? Keep each PR focused on one change. -->

## Testing Scope

- [ ] Built and tested on Blackwell (`sm_120a`) CUDA hardware (`cargo build --release --bin ds` + workspace tests)
- [ ] CPU-only unit tests (no CUDA build or GPU run — maintainers will verify on silicon before merge)
- [ ] Live benchmark / hot-path verification (include hardware, CUDA/driver versions, `temperature`/`top_p`, and before/after numbers)

## Security & High-Scrutiny Checklist

Check all surfaces touched by this PR (see [SECURITY.md](../SECURITY.md)):

- [ ] No high-scrutiny surfaces touched (pure host Rust logic / unit tests)
- [ ] Build, dependency, or CI files (`Cargo.toml`, `Cargo.lock`, `build.rs`, `.github/`)
- [ ] CUDA kernels, FFI, or `unsafe` blocks (`crates/ds-cuda/`, `unsafe`)
- [ ] Network, HTTP, filesystem, or environment I/O (`ds-server`, `KvPark`, env vars)
- [ ] Tenant / prefix-cache isolation (`cache_salt`, `prefix_cache.rs`, `prefix_policy.rs`)
- [ ] Binary or encoded test fixtures

## Authoring Disclosure

- [ ] Human-authored
- [ ] AI / coding-agent assisted (reviewed line-by-line by the PR author)
