# DeepSeek-V4.1-Flash-1214 on Multi-GPU Blackwell Max-Q (SM120) — Native Rust + CUDA Engine

A native Rust + Blackwell SM120 (`sm_120a`) inference engine built for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (552B total MoE / 384 routed experts per layer, `topk=6`, 40 layers with 21-layer YOCO KV sharing, 4× CSA2 temporal compression, 189 GiB host Engram tables, native MXFP4 + MXFP8 + BF16, full **1,048,576-token** context window) on multi-GPU PCIe Gen 5 workstation hardware — benchmarked live on **2×, 3×, and 4× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GiB GDDR7, 300 W inner / 325 W outer = 1,250 W total, stock 14,001 MHz GDDR7 — no VRAM overclock)** and architected to scale natively across **arbitrary non-power-of-2 GPU counts `N = 1..=16`** (including 2, 3, 4, 7, 8, or 9 GPUs) as well as consumer **RTX 5090 (32 GiB, same `sm_120a` ISA — designed for, not yet tested on hardware)**.

This repository (`ombori/deepseek-v4.1-flash-1214-rust-blackwell`) supersedes our earlier patched SGLang recipe ([`ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000`](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000)) on the exact same 4× RTX PRO 6000 Blackwell workstation, replacing Python/PyTorch/FlashInfer/NCCL with a single zero-dependency Rust binary, custom SM120 block-scaled Tensor Core kernels (`mxf8f6f4.m16n8k32` + `ldmatrix.b8x16.b4x16_p64`), zero-VRAM-overhead routed-expert **`TP=2 × EP=2` (`SAGE_EXPERT_TP=2` default on ≥4 GPUs, `inter=1152`)**, **Mirrored-KV Narrow `TP=4`** low-concurrency decode, **`CP4` sequence-parallel cold prefill (`41.0K tok/s`)**, automatic **`100.0%` DDR5-resident Engram warming**, adaptive **`DSpark-7`** (opt-in `K=9/11`) speculative decoding + **`SA-16`**, lossless **`prediction` Copy Drafts (`k=15/31`, `1,340–1,362 DEC`)**, **`CacheSlide`** in-place FP4 RoPE shift, three-tier **`O_DIRECT` `KvPark`** (GDDR7 + DDR5 + Gen-5 NVMe) KV persistence, and a native **Anthropic `/v1/messages` + OpenAI `/v1/responses` + `/v1/chat/completions`** coding-agent server with automatic `KvPark` anti-busting.

Derived from and inspired by Tobias Lütke's [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (Apache-2.0) — see [`NOTICE`](./NOTICE) and [Inspirations, References & Attributions](#inspirations-references--attributions). Runs natively on **[PhyStack](https://build.phystack.com)** for edge inference.

![DeepSeek-V4.1-Flash-1214 v0.4.0 Benchmark Overview on 4x RTX PRO 6000 Blackwell Max-Q](./assets/benchmark_overview.png)

---

## Why This Engine Exists: High-Concurrency, Massive-Context Agent Swarms

Most DeepSeek-V4.1-Flash serving stacks and public leaderboards optimize for **cold `C=1..64` single-turn bursts** (0% prefix reuse, short prompts, low concurrency ceilings). That is the opposite of how real autonomous coding and research agent fleets operate:

- **Real agent swarms run `C=128` to `C=1,024+` concurrent sessions**, each carrying **`32K–128K+` tokens** of repository files and tool history across dozens of turns.
- **Agents constantly pause for compilers, tests, and tool calls**, overflowing VRAM-only KV pools (`128 × 128K = 16.6M` live KV tokens) and triggering minutes-long cold re-prefills unless inactive KV can park cleanly without polluting host RAM.
- **Agents break naive prefix caches on every turn** — by editing files in the middle of a 60k-token prompt, rotating per-turn API billing headers, or returning re-ordered JSON tool arguments.

This repository exists to make **one air-cooled 4× PCIe Blackwell workstation (`1,250 W` Max-Q GPU cap, no NVLink)** serve that exact multi-agent workload cleanly, with **zero Python/PyTorch/NCCL**, **direct Hugging Face safetensors loading (`20–65 s` cold boot, no 60-minute AOT export lock-in)**, **bit-exact greedy & lossless stochastic sampling**, and **2×–16× GPU scaling**:

| Swarm / High-Context Capability | Measured Result (`4× RTX PRO 6000 Max-Q`, 300/325 W stock) | Why It Matters for Real Agent Fleets |
| --- | --- | --- |
| **Massive-context swarm (`128 × 128K` = `16.6M` live KV)** | **`4.06 s` warm TTFT** (vs `750.0 s` cold = **`185×`**), **`2,896 E2E` / `3,015 DEC tok/s`**, `370.4k` total tok/s, `0` errors (`temp=1.0`) | 128 concurrent `128K`-context agents exceed GPU VRAM KV by `2.3×`, yet resume in 4 s via 3-tier `O_DIRECT` `KvPark` |
| **Zero-VRAM-when-paused `O_DIRECT` `KvPark` L3 (GDDR7 → DDR5 → Gen-5 NVMe)** | **Full `1M` context (`1,025,840` tok)** restored in **`1.67 s` RAM / `1.86 s` NVMe** (`615.8k tok/s` eff PF, `1/1` exact needle); `0 B` GPU VRAM while parked | Native FP4 KV (`~1.1 GiB` per 1M tokens) + `O_DIRECT` 4 MiB DMA slabs avoid Linux page-cache storms that would evict the `189 GiB` Engram `mmap` |
| **Mid-prompt repo edits (`CacheSlide` in-place FP4 RoPE shift)** | **`11.61×–18.10×` faster TTFT** (`8.37 s → 0.46 s` at `56.8k`; `9.17 s → 0.79 s` at `65.4k`), **`96.5%–99.5%` hit**, `100%` exact recall (`C=1..128`) | Editing a file mid-prompt shifts suffix RoPE positions in place inside the FP4 KV cache instead of re-prefilling the rest of the repo |
| **Coding-agent prefix anti-busting (`/v1/messages` + OpenAI)** | **`99.9%` `cache_read_input_tokens`** (`1,007/1,008`) across rotating billing headers + exact DSML tool-arg order replay (`ToolCallRecallCache`) | Prevents Claude Code / agent harnesses from silently invalidating multi-turn prefix caches |
| **True swarm concurrency (`C=1024 → C=8192`)** | **`20,116 tok/s` at `C=1024`** on official `bench.vok.sh` `v0.4.0` ([run](https://bench.vok.sh/runs/run-01a2d09ce709e8428abf), `1,024/1,024` lanes, **`1.24 s` TTFT**, 3/3 gates PASS; `20,400` local peak); **`20,492 E2E / 32.7k DEC`** at `C=2048` and **`18,614 E2E / 33.4k DEC`** at `C=4096` (`temp=0.0`) | `16×–128×` higher concurrency ceiling than `C=64`-capped engines (`0` errors, **`10.94M` pure-GDDR7 KV tokens**, `2,992 B/tok` Outlier-16 FP4 AG + `4.5 b/e` Ring FP4 RS) |
| **Lossless `prediction` Copy Drafts (`k=15/31`)** | **`1,340.4–1,362.4 DEC tok/s`** single-stream (`29.7 tok/step`, `20.3 ms` TTFT, **`bit_exact=True`**, `0 B` extra VRAM) | Whole-file agent code rewrites run at `>1,300 tok/s` with bit-exact output |

*(Where this engine is still behind today: cold single-stream `C=1..32` bursts still trail AOT-compiled FLARE [`458–524` vs `695–846` `bmx c1` / `739` Tetris] — while **`v0.5.0` 100% native** leads live verified `benchmaxxing.io` `c64` at **`5,076 tok/s`** and scales through **`c1024: 10,827 tok/s`** on [`benchmaxxing.io/run/aQp8vuB8WWHA`](https://benchmaxxing.io/run/aQp8vuB8WWHA) [ahead of FLARE `4,611–4,921`], **`v0.4.0` opt-in FP4 turbo** hits **`5,483 tok/s`** on [`benchmaxxing.io/run/ALhQkZA7EBGA`](https://benchmaxxing.io/run/ALhQkZA7EBGA), and `bench.vok.sh` `C=1024` hits **`15,909 tok/s` 100% native** on [`run-01a2d74a8dc13de2223a`](https://bench.vok.sh/runs/run-01a2d74a8dc13de2223a) / **`20,116 tok/s` opt-in FP4** on [`run-01a2d09ce709e8428abf`](https://bench.vok.sh/runs/run-01a2d09ce709e8428abf); see the Honest Trade-Offs callout below.)*

> **What's New in `v0.5.0` (Jan 2, 2027 — 100% Native Checkpoint Precision Default + Wave 70 SM120 Optimizations):**
> - **100% Native Checkpoint Precision Out of the Box (`0` env vars):** Restored exact DeepSeek-V4.1-Flash-1214 native checkpoint precision as the default — native MXFP4 routed experts × MXFP8 activations (`W4A8`), native MXFP8 dense projections (`wq_a_kv`, `wq_b`, `wo_a`, `wo_b`, `shared_w13`, `shared_w2`), native BF16 target `lm_head`, and exact-mantissa Q8 (or opt-in raw BF16) PCIe collectives — while keeping every lossless structural win default ON and preserving the `v0.4.0` runtime FP4 turbo stack as a clean opt-in mode.
> - **Official Verified `benchmaxxing.io` `v0.5.0` 100%-Native Run ([`benchmaxxing.io/run/aQp8vuB8WWHA`](https://benchmaxxing.io/run/aQp8vuB8WWHA), all 11 scenes, `0` env vars, stock `300/325 W` Max-Q):**
>   - **`c1..c64`:** **`c1: 458`** (`+19.0%` vs `v0.3.0` native `385`), **`c8: 1,435`** (`+9.0%`), **`c16: 2,062`** (`+11.4%`), **`c32: 2,982`** (`+5.3%`), **`c64: 5,076`** (`+5.3%`, **beats FLARE `4,921` while 100% native**)
>   - **High-concurrency scenes (`--scenes all`):** **`c128: 6,694`**, **`c256: 8,244`**, **`c512: 10,191`**, **`c1024: 10,827 tok/s`**
>   - **Cold context scenes:** **`ctx32k: 663`** (`+6.4%`), **`ctx128k: 191`** (`+13.0%`, beats `v0.4.0` FP4-turbo `190` while 100% native)
> - **Official `bench.vok.sh` `v0.5.0` 100%-Native Swarm Submission (`3/3` correctness gates PASS, `temp=0.0`, `--no-thinking`, `0` env vars):**
>   - **`code-64x` (`64/64`):** **`4,729 tok/s`** (`73.9` solo, `205 ms` TTFT, `+8.0%` vs `v0.3.0` native — [`run`](https://bench.vok.sh/runs/run-01a2d74a8dbba97e15a7))
>   - **`code-256x` (`256/256`):** **`9,932 tok/s`** (`38.8` solo, `515 ms` TTFT, **`+30.9%`** vs `v0.3.0` native — [`run`](https://bench.vok.sh/runs/run-01a2d74a8dbefd8bfe2a))
>   - **`code-1024x` (`1,024/1,024`):** **`15,909 tok/s`** (`15.5` solo, `1,580 ms` TTFT, **`+16.5%`** & `-1.22 s` TTFT vs `v0.3.0` native — [`run`](https://bench.vok.sh/runs/run-01a2d74a8dc13de2223a))
>   - Reproducible cooled, P0-warmed runner codified in [`scripts/bench_official.sh`](./scripts/bench_official.sh).
> - **New 100%-Native-Precision Sweep Records (`in~64, out=128, temp=0.0`, stock `300/325 W` Max-Q, `0` env vars, `297/297` unit tests PASS):**
>   - **`C=1`:** **`245.8 E2E / 259.1 DEC`** (`26.8 ms` TTFT; **`282.7 DEC`** on cool `out=64`; **`291.3 DEC` / `+21.2%`** with opt-in `SAGE_EXPERT_TP=4`)
>   - **`C=16 / C=256`:** **`984 E2E / 1,072 DEC`** (`+7.3%`) · **`6,584 E2E / 7,586 DEC`** (`658 ms` TTFT, `+7.5%` E2E)
>   - **`C=1024 / C=2048`:** **`11,091 E2E / 13,989 DEC`** (`2.45 s` TTFT, `-17.2%` TTFT) · **`15,901 E2E / 22,596 DEC`** (`4.88 s` TTFT, **`+9.6%` E2E / `-23.4%` TTFT**)
>   - **`C=4096` (`524,288` output tokens):** **`15,860 E2E / 24,460 DEC`** (`33.06 s` wall, **`+9.7%` DEC** over `v0.3.0` native, `0` errors)
>   - **`128K` context:** **`335.6 / 1,201.2 DEC`** warm (`C=1 / C=16`, `167 / 567 ms` TTFT); cold `128K C=1` reaches **`282.1 DEC` (`+12.6%`)** with opt-in GB202 Persisting L2 (`SAGE_L2_PERSIST_MIB=64 SAGE_MOE_L2_EF_MAX_M=256`).
> - **Wave 70 SM120 Native Kernels & Reliability:** Zero-spill `Swap-AB W13 BM=32` (`NWARPS=1, KWARPS=4`, `14 KiB` SMEM, `-7.1%` `moe_w13_w2` at `m <= 8`), pre-PDL `p2p_ar_hc_post_norm` hoisting + full PDL (`griddepcontrol`) gap closure (`-10.4%` `ar_moe`), 128-thread `prog_lm_head` (`253` CTAs), `M_TILE=64` `lm_head`, `b=1` 360-CTA `shared_w13_tp`, and the **CUDA 13.5 Concurrent Engram / `cuGraphLaunch` Deadlock Fix (`Wave 70D`)** that eliminated a 4-GPU pushbuffer deadlock at `C=2048/4096` while cutting high-C TTFT by `17%–23%`.
> - **Security & Prefix-Cache Hardening:** Fixed stale L1 prefix-selection invalidation across eviction during L2/L3 promotion, merged community prefix-slot fix (#10, `@filipecosta90`), and codified a zero-trust PR security policy ([`SECURITY.md`](./SECURITY.md), [`CONTRIBUTING.md`](./CONTRIBUTING.md), `CODEOWNERS`, fork-safe Trojan Source CI check).
>
> **Opt-In Runtime FP4 Turbo Stack (`v0.4.0` Waves 61–69B):**
> For maximum throughput / KV capacity when willing to enable lossy runtime FP4 down-quantization (`SAGE_MOE_OUTLIER16_W4A4=1 SAGE_DENSE_WHT16_NVFP4=full SAGE_DENSE_WHT16_DROP_FP8=1 SAGE_RING_RS_FMT=fp4 SAGE_TARGET_LM_HEAD_MXFP8=1`), the `v0.4.0` FP4 turbo stack recorded the following live verified runs on stock `300/325 W` Max-Q (`10.94M` pure-GDDR7 KV tokens, `13/16` vs `12/16` deterministic smoke test, `3/3` `vok` gates PASS):
> - **Official `bench.vok.sh` `C=1024` Swarm Record (`20,116 tok/s`, `+47.3%` vs `v0.3.0` `13,659`):** `temp=0.0`, `--no-thinking`, **3/3 correctness gates PASS**: **`C=64`: `5,059 tok/s`** (`173 ms` TTFT — [run](https://bench.vok.sh/runs/run-01a2d09ce7034a4ca578)), **`C=256`: `11,033 tok/s`** (`414 ms` TTFT — [run](https://bench.vok.sh/runs/run-01a2d09ce706618f0708)), **`C=1024`: `20,116 tok/s`** (`19.6 tok/s` solo, `1,024/1,024` lanes, **`1,243 ms` TTFT** — [`run`](https://bench.vok.sh/runs/run-01a2d09ce709e8428abf)).
> - **Official Verified `benchmaxxing.io` `C=64` #1 Lead (`5,483 tok/s`) ([`benchmaxxing.io/run/ALhQkZA7EBGA`](https://benchmaxxing.io/run/ALhQkZA7EBGA)):** **`c1: 474`**, **`c8: 1,562`**, **`c16: 2,078`**, **`c32: 3,448`**, **`c64: 5,483`** (`+11.4%` over fastest FLARE `4,921`), **`ctx32k: 715`**, **`ctx128k: 190`**.
> - **High-Concurrency Sweep (`in~64, out=128, temp=0.0`, opt-in FP4 turbo):** `C=1024`: **`15,057–15,899 E2E / 20,316–21,542 DEC`**, `C=2048`: **`20,492 E2E / 32,348–32,659 DEC`**, `C=4096`: **`18,250–18,614 E2E / 31,798–33,431 DEC`** (`524,288` tokens in `28.2–28.7 s`).
> - **Opt-In Runtime FP4 Components:** Outlier-16 W4A4 MoE (`SAGE_MOE_OUTLIER16_W4A4=1`, `2,992 B/tok` AG), full WHT-16 NVFP4 dense + fused MLA-epilogue + 1-call batched `wo_a` + SM120 `smallm` (`SAGE_DENSE_WHT16_NVFP4=full`, `SAGE_DENSE_WHT16_DROP_FP8=1` reclaiming `+6.22 GiB/GPU`), Ring FP4 Reduce-Scatter (`SAGE_RING_RS_FMT=fp4`, `-47.1%` PCIe RS traffic), and MXFP8 target `lm_head` (`SAGE_TARGET_LM_HEAD_MXFP8=1`).
>
> **What's New in `v0.3.0` (Dec 31, 2026):**
> - **Official `benchmaxxing.io` `C=64` Lead & `+31%` `ctx32k` ([`benchmaxxing.io/run/vKuXHYbQeut6`](https://benchmaxxing.io/run/vKuXHYbQeut6)):** Live verified `v0.3.0` run on stock `300/325 W` Max-Q (`0%` OC, `temp=0`, `DSpark-7`) hits **`4,820 tok/s` at `c64`** (beating stock FLARE `4,611` and FLARE `0.8.0` `4,745` live; **`5,076–5,153`** steady-state), **`623 tok/s` at `ctx32k`** (`+31%` over `v0.2.0`'s `475.9`; **`684–695`** steady-state), and **`169` (`191–207` steady-state) at `ctx128k`**.
> - **Official `bench.vok.sh` `C=1024` Swarm Record (`13,659 tok/s`):** Submitted live on `v0.3.0` (`temp=0`, `--no-thinking`, **3/3 correctness gates PASS**): **`C=64`: `4,378 tok/s`** ([run](https://bench.vok.sh/runs/run-01a2cd811fe265f8e9dd)), **`C=256`: `7,585 tok/s`** ([run](https://bench.vok.sh/runs/run-01a2cd811fe72db6fa09)), **`C=1024`: `13,659 tok/s`** (`1,024/1,024` lanes, `2.80 s` TTFT — [`run`](https://bench.vok.sh/runs/run-01a2cd811fec2b75fd85)).
> - **1-Hop Direct Block-Q8 Fused `AR + HC-Post + RMSNorm + MXFP8` (`SAGE_FUSED_AR_NORM=1`) & Q8 RHD:** Fuses PCIe P2P all-reduce directly with residual hyper-connection post-mix, RMSNorm, and MXFP8 quantization (`n_tokens = 2..16`), paired with zero-stall CUDA graph bucketing and unbiased varlen adaptive `DSpark-7`.
> - **Backbone-Only Swap-AB `M=256` (`DS_SM120_SWAP_AB_MAX_M=256`):** Expands SM120 Swap-AB to `M=256` exclusively on the 384-expert backbone (`n_loaded_experts >= 192 && topk >= 6`) while keeping DSpark on `m64` (`<= 128`), cutting `c32` latency by `-1.1..3.3 ms` and lifting `vok C=1024` by `+1,160 tok/s`.
> - **Zero-Candidate Full-Span Indexer Bypass (`eff_comp_len <= 16,384`) + PDL Shared-KV Window MLA + `CP4` Tail-Chunk Fix:** Skips redundant `L20` candidate selection whenever 100% of compressed blocks fit in `2,048` slots (`-1.5 ms` on `c64`), eliminates single-GPU tail fallback on `CP4` cold prefills (`-3.0 s` TTFT on `ctx32k`), and adds early `Narrow-TP4` cliff probing at `>= 16K` context.
> - **Earlier `v0.2.0` Foundations Included:** Zero-VRAM-overhead routed-expert **`TP=2 × EP=2`** (`SAGE_EXPERT_TP=2`, `inter=1152`), **Mirrored-KV Narrow `TP=4`**, **`CP4` sequence-parallel prefill (`41.0K tok/s`)**, automatic **`100.0%` DDR5-resident Engram warming (`20.3 s` async)**, and lossless **`prediction` Copy Drafts (`1,340–1,362 DEC`)**.

---

## Measured Performance on 4× RTX PRO 6000 Blackwell Max-Q (300/325 W, Stock Clocks)

Measured live on **4× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition 96 GiB GDDR7** (188 SMs/GPU, 1,792 GB/s GDDR7/GPU = 7.17 TB/s aggregate, **thermal-balanced Max-Q power cap: 300 W inner / 325 W outer = 1,250 W total — roughly half the 2,400 W TDP of 4× 600 W full Workstation cards; stock 3,090 MHz max graphics / 14,001 MHz GDDR7 clocks, no VRAM overclock**), Threadripper PRO 9965WX (24c/48t, Zen 5 AVX-512), 251 GiB DDR5, ASUS Pro WS WRX90E-SAGE SE, PCIe 5.0 x16 per card (**no NVLink**), 8 TB Samsung 9100 PRO Gen-5 NVMe, NVIDIA Driver `620.70.10`, CUDA `13.5.1`. Native MXFP4/MXFP8/BF16 precision, full **1,048,576-token** context window, exact math (`35 * 46 = 1610`), exact lossless `temperature > 0` sampling, **`297/297`** Rust workspace unit tests + **`31/31`** SM120 GPU bit-exactness/parity tests passing, zero quality compromises.

| Workload *(all 4× Max-Q, 300/325 W stock clocks)* | Conditions (`temp / top_p`, `DSpark`, `in / out`) | E2E / Agg Throughput | Pure GPU / Decode Rate | TTFT / Wall | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **Single-stream `C=1` (Tetris code)** | `temp=1.0, top_p=1.0` · `DSpark-7 ON` · `in~103 / out=4,096` | **414.3 E2E tok/s med** | **416.3 med / 424.4 peak DEC** *(433.0 pk `TP=4`)* | **40.3 ms TTFT** | Default `TP=2×EP=2` + Narrow `TP=4` + 100% DDR5 Engram (`html_ok=True` 3/3) |
| **Single-stream `C=1` (Tetris code)** | `temp=0.0, top_p=1.0` · `DSpark-7 ON` · `in~103 / out=4,096` | **463.9–512.9 E2E tok/s** | **466.1–515.6 med / 524.2 peak DEC** | **41.1 ms TTFT** | `466.1` med cold-boot default; up to **`515.6` med / `524.2` pk** steady-state (`html_ok=True`) |
| **Single-stream `C=1` (`prediction` Copy Drafts)** | `temp=0.0, top_p=1.0` · `Copy k=15/31 (DSpark bypassed)` · `in~4.3k / out=3,072` | **1,328.6–1,335.9 E2E tok/s** | **1,340.4–1,362.4 DEC tok/s** | **20.3 ms TTFT** | 3,072-tok Rust file rewrite (`29.7 tok/step`, `0.00 ms` draft, **`bit_exact=True`**; `1,291.7` baseline via `SA-16`) |
| **`benchmaxxing c1` (`v0.5.0` 100% native)** | `temp=0.0, top_p=1.0` · `DSpark-7 ON` · `1 agent` | **458** *(100% native)* | **`v0.4.0` FP4: 474 · `v0.3.0` native: 385** | **2.4 s wall** | Official verified [`benchmaxxing.io/run/aQp8vuB8WWHA`](https://benchmaxxing.io/run/aQp8vuB8WWHA) (`0` env vars, `+19.0%` vs `v0.3.0` native) |
| **`benchmaxxing c8 / c16 / c32 / c64` (`v0.5.0` 100% native)** | `temp=0.0, top_p=1.0` · `DSpark-7 ON` · `8..64 agents` | **1,435 / 2,062 / 2,982 / 5,076** *(100% native)* | **`v0.4.0` FP4: 1,562 / 2,078 / 3,448 / 5,483** | **6.1–13.9 s wall** | **`c64: 5,076`** beats FLARE `4,921` **100% native** on [`aQp8vuB8WWHA`](https://benchmaxxing.io/run/aQp8vuB8WWHA) (opt-in FP4: `5,483` on [`ALhQkZA7EBGA`](https://benchmaxxing.io/run/ALhQkZA7EBGA)) |
| **`benchmaxxing c128 / c256 / c512 / c1024` (`v0.5.0` 100% native)** | `temp=0.0, top_p=1.0` · `DSpark-7 ON` · `128..1,024 agents` | **6,694 / 8,244 / 10,191 / 10,827** *(100% native)* | — | **9.0–11.3 s wall** | Official verified `--scenes all` on [`aQp8vuB8WWHA`](https://benchmaxxing.io/run/aQp8vuB8WWHA) (`0` errors across all 11 scenes) |
| **`benchmaxxing ctx32k` / `ctx128k` (cold, `v0.5.0` 100% native)** | `temp=0.0, top_p=1.0` · `DSpark-7 ON` · `16×32K` / `1×125K` | **663 / 191** *(100% native)* | **`v0.4.0` FP4: 715 / 190 · `v0.3.0`: 623 / 169** | **21.7 s / 7.9 s** | Official verified [`aQp8vuB8WWHA`](https://benchmaxxing.io/run/aQp8vuB8WWHA) (`+6.4%` / `+13.0%` vs `v0.3.0` native) |
| **Official `bench.vok.sh` Swarm (`C=64 / 256 / 1024`, `v0.5.0` 100% native)** | `temp=0.0, --no-thinking` · `DSpark-7 ON` · `polyglot / out=420` | **4,729 / 9,932 / 15,909 E2E** *(100% native)* | **73.9 / 38.8 / 15.5 solo** | **0.21s / 0.52s / 1.58s TTFT** | **3/3 gates PASS**, `1,024/1,024` lanes ([`C=64`](https://bench.vok.sh/runs/run-01a2d74a8dbba97e15a7) / [`C=256`](https://bench.vok.sh/runs/run-01a2d74a8dbefd8bfe2a) / [`C=1024`](https://bench.vok.sh/runs/run-01a2d74a8dc13de2223a)) |
| **Official `bench.vok.sh` Swarm (`C=64 / 256 / 1024`, `v0.4.0` FP4 turbo)** | `temp=0.0, --no-thinking` · `DSpark-7 ON` · `polyglot / out=420` | **5,059 / 11,033 / 20,116 E2E** *(opt-in FP4)* | **79.1 / 43.1 / 19.6 solo** | **0.17s / 0.41s / 1.24s TTFT** | **3/3 gates PASS**, `1,024/1,024` lanes ([`C=64`](https://bench.vok.sh/runs/run-01a2d09ce7034a4ca578) / [`C=256`](https://bench.vok.sh/runs/run-01a2d09ce706618f0708) / [`C=1024`](https://bench.vok.sh/runs/run-01a2d09ce709e8428abf)) |
| **`C=128` / `C=256` concurrent (MiaAI `distinct`)** | `temp=0.0, top_p=1.0` · `DSpark-5/7 ON` · `in~64 / out=128–512` | **5,209.7 / 7,485.8 E2E tok/s** | **5,209.7 / 7,485.8 DEC~** | **205 ms TTFT** | Sharded Tensor-Core Markov head (`40 B` P2P vs `2.59 MB` gather) |
| **`C=1024` / `C=2048` (`bench_concurrency.py`, `v0.5.0` 100% native)** | `temp=0.0, top_p=1.0` · `DSpark auto` · `in~64 / out=128` | **11,091 / 15,901 E2E** | **13,989 / 22,596 DEC~** | **11.82 s / 16.49 s wall** | **Default (`0` env vars, 100% native MXFP4/MXFP8/BF16)**; `2.45 s / 4.88 s` TTFT (`-17%..-23%` vs prior) |
| **`C=4096` greedy (`bench_concurrency.py`, `v0.5.0` 100% native)** | `temp=0.0, top_p=1.0` · `DSpark auto` · `in~64 / out=128` | **15,860 E2E tok/s** | **24,460 DEC~** | **33.06 s wall** | **Default (`0` env vars, 100% native)**; `524,288` output tokens, `0` errors (`+9.7%` DEC vs `v0.3.0` native) |
| **`C=1024` / `C=2048` (`bench_concurrency.py`, opt-in FP4 turbo)** | `temp=0.0, top_p=1.0` · `DSpark auto` · `in~64 / out=128` | **15,057–15,899 / 20,064–20,492 E2E** | **20,316–21,542 / 32,348–32,659 DEC~** | **8.24–8.71 s / 12.79–13.07 s wall** | Opt-in FP4 turbo (`300/325 W` stock; see env vars below) |
| **`C=4096` greedy (`bench_concurrency.py`, opt-in FP4 turbo)** | `temp=0.0, top_p=1.0` · `DSpark auto` · `in~64 / out=128` | **18,250–18,614 E2E tok/s** | **31,798–33,431 DEC~** | **28.17–28.73 s wall** | `524,288` output tokens end-to-end (opt-in FP4 turbo, `0` errors) |
| **`C=4096` diverse / nucleus (`bench_concurrency.py`)** | `temp=0.6, top_p=1.0 / 0.95` · `DSpark OFF (plain)` · `in~64 / out=128` | **14,800 / 12,964 E2E dec** | **25,276 GPU DEC tok/s** | **35.43 s / 40.44 s wall** | True all-384-expert steady state; **`162.05 ms` pure GPU step**; two-level `top_p` strip |
| **`TRUE C=8192` (1M out tok)** | `temp=0.6, top_p=1.0` · `DSpark OFF (auto)` · `in~64 / out=128` | **15,850 E2E dec / 23,467 tot** | **25,473 GPU DEC tok/s** | **66.16 s wall** | **`1,048,576` output tokens** (`321.59 ms` pure GPU step, `SAGE_CE_AG=1`, `4.78M` tok/GPU KV) |
| **Cold `C=1` prefill (`32.7K` `kvpark30k-seed`)** | `temp=0.0, top_p=1.0` · `CP4 + YOCO Dead-L20 Skip` · `in=32,688` | **38,200–41,000 PF tok/s** | — | **0.80–0.85 s TTFT** | **`7.9×`** over prior DP4 `C=1` prefill (`~5.2K`, `6.3 s`), **`1/1` exact needle** |
| **Cold multi-stream prefill (`16×71.4k` = 1.14M tok)** | `temp=0.0, top_p=1.0` · `DSpark ON` · `in=71.4k / out=64` | **34,610–35,998 PF tok/s** | — | **31.72–34.44 s** | **`16/16` exact needle recall**; 2-Wave 1×-weight-read YOCO + L20 dead-tail skip |
| **Warm `KvPark` 30k repo (`C=16` / `C=128`)** | `temp=0.0, top_p=1.0` · `DSpark-7 ON` · `in~32.7k / out=256–512` | **1,039.3 / 3,600.1 E2E** | **1,087.1 / 3,915.5 DEC** (`43.1/u`) | **0.35 s / 2.43 s TTFT** | **`99.9%` cache hit**, `4.19M` live KV tokens at `C=128`, **`128/128` exact needle recall** |
| **Warm long-context (`128×71k` = 9.13M KV)** | `temp=0.0, top_p=1.0` · `DSpark ON` · `in=71.4k / out=64` | **2,094.6 E2E tok/s** | **2,657–2,778 DEC~** | **5.87 s wall** | **`128/128` exact needle recall** (`100.0%` hit via `O_DIRECT` `KvPark`) |
| **`CacheSlide` edit (`56.8k–65.4k` repo)** | `temp=0.0, top_p=1.0` · `DSpark ON` · `C=1, in=56.8k–65.4k / out=64` | **`11.61×–18.10×` TTFT** | **`96.5%–99.5%` hit** | **0.46–0.79 s TTFT** | Mid-file edit (`8.37s -> 0.46s` at 56.8k; `9.17s -> 0.79s` at 65.4k), `100%` exact recall |
| **Full `1M` context (`1,025,840` tok)** | `temp=0.0, top_p=1.0` · `DSpark ON` · `C=1, in=1.03M / out=64` | **`1/1` exact needle** | **`615.8k tok/s` eff PF** | **1.67 s warm / 1.86 s NVMe** | Restored from `O_DIRECT` `KvPark` L3 Gen-5 NVMe |
| **Cold boot / Engram warm / build** | Release binary (`sm_120a`, `300/325 W` host) | **~65 s boot + 20 s async Engram** | **`100.0%` DDR5 Engram** | **~22–31 s build** | Single Rust binary; automatic per-GiB `POSIX_FADV_RANDOM` DDR5 Engram warming (`189.13 GiB` @ `10.0 GB/s`) |

---

## Public Leaderboard-Style Comparable Benchmarks (2026-12-30)

All raw JSON outputs, exact commands, `nvidia-smi` clock/power/VRAM telemetry, and DSpark acceptance deltas live in [`bench/comparable/2026-12-30/`](./bench/comparable/2026-12-30/) ([`REPORT.md`](./bench/comparable/2026-12-30/REPORT.md)). Runs are **measure-only** on **4× RTX PRO 6000 Blackwell Max-Q (300/325 W = 1,250 W total, stock 14,001 MHz GDDR7, 1M ctx, 7.16M GPU KV pool, DSpark-5 ON)**. Greedy (`temp=0.0`) and stochastic (`temp=1.0`) suites are kept strictly separate.

### A. Official `vok` Client (`temp=0.0` Greedy, `--no-thinking`)
- **`v0.5.0` Official `bench.vok.sh` Swarm Submission (Jan 2, 2027, 100% native checkpoint precision, `0` env vars, stock 300/325 W Max-Q, 0% OC, `DSpark-7`):**
  - **Mandatory correctness gates:** **3/3 PASS** (`arithmetic: 1353`, `json-schema: count=552`, `niah: VOK-VECTOR-1829`).
  - **`code-64x` (`64/64` lanes):** **`4,729 tok/s`** (`73.9 tok/s` solo, **`205 ms` TTFT**) — [`bench.vok.sh/runs/run-01a2d74a8dbba97e15a7`](https://bench.vok.sh/runs/run-01a2d74a8dbba97e15a7)
  - **`code-256x` (`256/256` lanes):** **`9,932 tok/s`** (`38.8 tok/s` solo, **`515 ms` TTFT**) — [`bench.vok.sh/runs/run-01a2d74a8dbefd8bfe2a`](https://bench.vok.sh/runs/run-01a2d74a8dbefd8bfe2a)
  - **`code-1024x` (`1,024/1,024` lanes):** **`15,909 tok/s`** (`15.5 tok/s` solo, **`1,580 ms` TTFT**) — [`bench.vok.sh/runs/run-01a2d74a8dc13de2223a`](https://bench.vok.sh/runs/run-01a2d74a8dc13de2223a)
- **`v0.4.0` Official `bench.vok.sh` Swarm Submission (Jan 1, 2027, stock 300/325 W Max-Q, 0% OC, `DSpark-7`, opt-in FP4 turbo stack):**
  - **Mandatory correctness gates:** **3/3 PASS** (`arithmetic: 787`, `json-schema: count=345`, `niah: VOK-COBALT-5837`).
  - **`parallel-64x` (`64/64` lanes):** **`5,059 tok/s`** (`79.1 tok/s` solo, **`173 ms` TTFT**) — [`bench.vok.sh/runs/run-01a2d09ce7034a4ca578`](https://bench.vok.sh/runs/run-01a2d09ce7034a4ca578)
  - **`parallel-256x` (`256/256` lanes):** **`11,033 tok/s`** (`43.1 tok/s` solo, **`414 ms` TTFT**) — [`bench.vok.sh/runs/run-01a2d09ce706618f0708`](https://bench.vok.sh/runs/run-01a2d09ce706618f0708)
  - **`parallel-1024x` (`1,024/1,024` lanes):** **`20,116 tok/s`** (`19.6 tok/s` solo, **`1,243 ms` TTFT**) — [`bench.vok.sh/runs/run-01a2d09ce709e8428abf`](https://bench.vok.sh/runs/run-01a2d09ce709e8428abf)
- **Earlier `v0.3.0` Official `bench.vok.sh` Swarm Submission (Dec 31, 2026):** `parallel-64x`: `4,378 tok/s` ([run](https://bench.vok.sh/runs/run-01a2cd811fe265f8e9dd)), `parallel-256x`: `7,585 tok/s` ([run](https://bench.vok.sh/runs/run-01a2cd811fe72db6fa09)), `parallel-1024x`: `13,659 tok/s` (`2,804 ms` TTFT — [run](https://bench.vok.sh/runs/run-01a2cd811fec2b75fd85)).
- **Earlier `v0.1.0` Archive (`vok 0.6.6`, 2026-12-30, measure-only):** Solo (`C=1`, 384 out): `solo-conv` `75.7`, `solo-prose` `75.4`, `solo-code` `146.5`, `solo-json` `188.3`; Prefill: `prefill-2k` `5,598 tok/s` (`15 ms` warm), `prefill-16k` `6,797 tok/s` (`28 ms` warm); Parallel `C=8..1024`: `641` → `8,942.5 tok/s` (`8.84 tok/s/W`).

### B. `VokBench`-Style Code (`temp=1.0, top_p=0.95`, `ignore_eos=True`, `0%` hit) & `ModelPerf`-Style Chat (`temp=1.0, top_p=1.0`, `0%` hit)
| Workload & Concurrency | In / Out (tok) | E2E tok/s | Decode tok/s | Per-User p50 | Total (In+Out) | TTFT p50 | DSpark (`tok/step`) | Err / TO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `VokBench`-style `C=1` / `C=8` | 12,476 / 1,280 | 94.9 / 450.2 | 111.8 / 565.9 | 111.8 / 75.5 | 1,020 / 4,838 | 2.04s / 4.65s | ON (3.57 / 3.63) | 0 / 0 |
| `VokBench`-style `C=128` / `C=256` | 12,476 / 1,280 | 1,017 / 1,241 | 1,991 / 2,890 | 15.6 / 11.3 | 10,927 / 13,341 | 78.8s / 150.5s | OFF (plain 1/step) | 0 / 0 |
| `VokBench`-style `C=512` / **`C=1024`** | 12,476 / **8,258** in, 1,280 out | 1,572 / **2,463** | 4,736 / **7,075.3** | 9.2 / 6.9 | 16,893 / **18,356** | 278.5s / 346.8s | OFF (plain 1/step) | 0 / 0 |
| `ModelPerf`-style `C=1` / `C=16` | 1,285 / 1,024 | 95.5 / 793.5 | 98.4 / 823.5 | 98.4 / 55.5 | 215 / 1,789 | 315ms / 1.24s | ON (2.87 / 2.59) | 0 / 0 |
| `ModelPerf`-style `C=256` / `C=512` | 1,285 / 1,024 | 2,008 / 3,255 | 2,471 / 4,600 | 10.0 / 9.0 | 4,529 / 7,339 | 24.4s / 47.1s | ON (2.53) / OFF | 0 / 0 |
| `ModelPerf`-style `C=1024` / **`C=4096`** | 1,311 / 1,329 in, 1,024 out | 3,780 / **5,647** | 6,320 / **9,893.4** | 6.2 / 2.4 | 8,617 / **12,975** | 111.5s / 318.7s | OFF (plain 1/step) | **0 / 0** |

*(At `VokBench` `C=4096 × 8,258` cold uncached input = `33.8M` tokens, which exceeds the `7.16M` GPU KV pool by `4.7×` and timed out at the 600s client SLA; `4,096/4,096` timed out. Against VokBench's published 4× NVIDIA B200 vLLM entry [`4,858.7 tok/s` decode at `C=256`, `16K` ctx, pre-1214 `0909` checkpoint], **4× B200 is ahead at every concurrency up to `C=256`**; our 4× Max-Q engine passes 4× B200's peak aggregate decode only at `C=1024` [`7,075.3 DEC` / `2,463 E2E`].)*

### C. `rtx6kpro` Wiki & R38 Style (`temp=1.0, top_p=0.95`, 5×30s Windows + R38 Sieve 5× + 32K Cold Prefill)
Updated on **`v0.2.0` (`d109503`, `2026-12-31`)** — raw JSON in [`bench/comparable/2026-12-31/rtx6kpro_v0.2.0_t1.0.json`](./bench/comparable/2026-12-31/rtx6kpro_v0.2.0_t1.0.json) (`4× Max-Q 300/325 W stock clocks, 0% OC, 1M ctx, 100% DDR5 Engram, TP=2×EP=2 default, adaptive DSpark K=7`):

| Metric (`sage-infer`, 4× Max-Q 300/325 W stock, 1M ctx) | `v0.1.0` (`K=5`) | **`v0.2.0` (`K=7`, `d109503`)** | Reference Context (Different Hardware / Config — See [`REPORT.md`](./bench/comparable/2026-12-30/REPORT.md)) |
| --- | ---: | ---: | --- |
| `C=1` median (5×30s windows, 0 added ctx) | `168.59 DEC` | **`253.39 DEC`** (`253.0 E2E`, pk `264.5`, `38–39 ms` TTFT) | vLLM KK (`325 W +6000 OC`, 131K, K=7): `249.1`; vLLM R38 (`600 W`, 131K, K=7): `259.27` |
| `C=8` median (5×30s windows, 0 added ctx) | `535.46 DEC` | **`710.59 DEC`** (`707.56 E2E`, pk `783.9`, `123–130 ms` TTFT) | vLLM KK: `805.5`; vLLM R38: `810.61` |
| R38 Sieve 5× median (`reasoning_effort=75`) | `196.97 tok/s` | **`236.17 tok/s`** (`222.0–248.4`, `0` err) | vLLM R38 (`600 W`, K=7): `375.58` |
| `32K` cold prefill `C=1` median (`41,754` tok) | `5,186.4 tok/s` | **`23,850.8 tok/s`** (`4.60×` vs `v0.1.0`) | vLLM KK / R38 (TP4 attn): `17,982` / `21,035`; FLARE (`600 W`): `32.7k–88.2k` |

### D. Long Context (`32K` & `128K` in / `1,024` out, `temp=1.0, top_p=1.0`, Cold vs. Warm `KvPark` Separate)
| Context & Concurrency | Cold (`0%` hit): E2E / DEC / TTFT p50 | Warm `KvPark` (`99.9–100%` hit): E2E / DEC / TTFT p50 | Warm vs Cold TTFT | Total Warm (In+Out) | Err / TO |
| --- | ---: | ---: | ---: | ---: | ---: |
| `32K` `C=1` / `C=16` | `88.8 / 150.8 / 4.74s` · `508.5 / 1,134 / 17.8s` | `136.2 / 137.9 / 92.5ms` · **`959.8 / 973 / 234ms`** | **51× / 76×** | `4.4k` / `30.7k` tok/s | 0 / 0 |
| `32K` **`C=128`** | `581.8 / 3,028 / 182.0s` (`4.36M` cold in) | **`3,000.9 / 3,031 / 1.74s`** (`DSpark 3.47`) | **104×** | **`95,984 tok/s`** | 0 / 0 |
| `128K` `C=1` / `C=16` | `30.0 / 113.7 / 25.1s` · `154.8 / 873 / 87.1s` | `108.3 / 109.9 / 139ms` · **`924.2 / 956 / 586ms`** | **181× / 149×** | `13.9k` / `118.2k` tok/s | 0 / 0 |
| `128K` **`C=128`** | `163.4 / 2,522 / 750.0s` (**`17.5M` cold in!**) | **`2,896.3 / 3,015 / 4.06s`** (`16.6M` live KV) | **185×** | **`370,427 tok/s`** | **0 / 0** |

> **Honest trade-offs & `v0.3.0` progress (note: the 2026-12-30 comparable JSON archive above was recorded on `v0.1.0` prior to `v0.2.0`/`v0.3.0`):**
> 1. **Single-stream `C=1` cold prefill & `ctx32k` — SOLVED (`5.2k -> 38.2k–41.0k tok/s`; `ctx32k: 623` official / `684–695` steady-state):** `CP4` sequence-parallel prefill + YOCO Dead-L20 Skip + `v0.3.0` `CP4` tail-chunk fix & early `Narrow-TP4` `cb=2` probing lifted `32.7K` `C=1` cold prefill **`7.9×`** (`0.80–0.85 s` TTFT) and `benchmaxxing ctx32k` to **`623`** live (`684–695` steady-state).
> 2. **High concurrency (`C=64` to `C=8192`) — LEADING (`4,820` `bmx c64`, `13,659` `vok C=1024`, `25.5k` GPU DEC `C=8192`):** `v0.3.0` beats stock FLARE (`4,611`) and FLARE `0.8.0` (`4,745`) live at `bmx c64` ([`vKuXHYbQeut6`](https://benchmaxxing.io/run/vKuXHYbQeut6)) and leads `bench.vok.sh` `C=1024` at **`13,659 tok/s`** while scaling cleanly to `C=4096..8192` and `128×128K` warm `KvPark`.
> 3. **Low concurrency `C=1..32` — `2.15×` faster since `v0.1.0`, still trailing AOT FLARE:** `v0.3.0` reaches `432–524` (`C=1`), `1,317–1,479` (`c8`), `1,851–2,056` (`c16`), and `2,832–3,164` (`c32`), while PureTensor's AOT-compiled FLARE still leads cold `c1..c32` on the same 4× Max-Q cards due to ~4–8 ms of fixed non-MoE decode overhead (`mla`, dense small-M GEMMs, PCIe AR, `draft_ms`) — our active optimization target for `v0.3.1`.

---

## Peer Benchmark Suites (Same-Workload Reference)

[`scripts/bench_peer_suites.py`](./scripts/bench_peer_suites.py) reproduces the benchmark workloads from comparable DeepSeek-V4.1-Flash repos (pure Python stdlib, zero third-party deps) so numbers can be inspected side by side with clear hardware and checkpoint context:

### 1. Same 4× RTX PRO 6000 Max-Q Hardware Class (`samuelcardillo` vLLM Recipe)
Reference numbers in the vLLM column are taken directly from [`samuelcardillo/deepseek-v41-flash-1017-4x-rtx-pro-6000`](https://github.com/samuelcardillo/deepseek-v41-flash-1017-4x-rtx-pro-6000)'s README (not re-run on our box) using the same `512` forced-output (`ignore_eos=True`, `temp=0`, `thinking=off`) workload. Note that Cardillo's recipe runs the earlier **`1017`** checkpoint on 4× RTX PRO 6000 Max-Q, while this engine runs the **`1214`** checkpoint on 4× RTX PRO 6000 Max-Q + 251 GiB RAM:

| Scenario | vLLM README (`1017`, cold) | This Engine (`1214`, cold) | This Engine (`1214`, `KvPark` warm repo) | Notes |
| --- | ---: | ---: | ---: | --- |
| `seq16-short` `C=1` | `112.3` dec / `105.7` agg | **`135.3` dec / `126.7` agg** | — | Cold-to-cold (`1.20×` agg) |
| `seq16-short` `C=16` | `44.4` dec / `544.5` agg | **`77.4` dec / `900.6` agg** (`1.77s` TTFT) | — | Cold-to-cold (`1.65×` agg) |
| `seq16-code30k` `C=16` (`528k` in) | `64.8` dec / `60.2` agg (`131.7s` max TTFT) | **`75.4` dec / `375.2` agg** (`15.85s` max TTFT, `16/16` needle) | **`93.2` dec / `1,313.1` agg** (`0.31s` TTFT, `99.9%` hit) | Cold-to-cold `6.23×` agg (`8.31×` max TTFT); warm column uses `KvPark` prefix reuse (not used in vLLM's cold run) |
| `kvpark30k` `C=128` (`4.19M` live KV) | — | — | **`4,743.4` DEC / `4,065.7` E2E** (`1.17s` TTFT, `128/128` needle) | Warm `KvPark` multi-agent concurrency scale test (`C=128`) |

### 2. Same `DeepSeek-V4.1-Flash-1214` Checkpoint (`MiaAI-Lab` & `basetenlabs` Workloads)
Peer numbers below are taken from each project's published README on its own hardware tier (different GPU classes — shown side by side for reference, not as hardware-normalized multipliers):

| Peer Suite | Peer Published Result & Hardware | This Engine (4× RTX PRO 6000 Max-Q, PCIe 5.0) | Notes |
| --- | --- | --- | --- |
| [`MiaAI-Lab`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) `c1-chat` / `c1-code` | 4× DGX Spark: `84–92.9` / `147` tok/s | **`118.7` / `175.4–213.8` tok/s** (`238.3` peak) | Identical `1214` checkpoint, different hardware tier |
| [`MiaAI-Lab`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) `distinct 16` | 4× DGX Spark: `352.0` tok/s (lossless) | **`1,394.9 tok/s`** (`0.20s` TTFT) | Identical `1214` checkpoint, 4× PRO 6000 vs 4× DGX Spark |
| [`MiaAI-Lab`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) `distinct 128` / `256` | — | **`5,209.7` / `7,485.8 tok/s`** | Scales cleanly to `C=4096..8192` (`25.5k` GPU DEC) |
| [`basetenlabs/deepseek-ultrafast`](https://github.com/basetenlabs/deepseek-ultrafast) Tetris `4096` tok (`temp=1.0` / `0.0`) | 8× B300 NVLink (datacenter): `~2,060` tok/s | **`416.3` med (`424.4–433.0` peak) / `466.1–515.6` med (`524.2` peak)** (`40–41 ms` TTFT, `html_ok=True` 6/6) | Air-cooled 4× PCIe workstation (no NVLink, 300/325 W stock) |
| **Lossless Copy Drafts** (`prediction`, 3,072-tok Rust rewrite) | Same machine, no `prediction` (`SA-16` ON): `1,291.7` tok/s (`462–486` pre-SA16) | **`1,340.4–1,362.4 tok/s`** (`20.3 ms` TTFT, `29.7 tok/step`) | **`bit_exact=True`**, `0 B` extra VRAM |

---

## First-Class Coding-Agent Server (Claude Code, Anthropic API & `KvPark` Anti-Busting)

Modern coding agents (Claude Code, Cursor, Aider, OpenCode) break naive prefix caches on every turn. This server ships native coding-agent protocol support out of the box:

- **Native Anthropic Messages API**: `POST /v1/messages` (streaming SSE with `message_start` -> `content_block_start/delta/stop` -> `message_delta` -> `message_stop`, deterministic thinking signatures, `tool_use` `input_json_delta`, exact `stop_sequence` reporting, no `[DONE]`) and `POST /v1/messages/count_tokens`, alongside OpenAI `/v1/responses` and `/v1/chat/completions`.
- **Full Thinking & Effort Controls**: Accepts `thinking: true | false | {"type": "enabled"|"disabled"|"adaptive", "budget_tokens": N}`, `reasoning_effort` (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`ultra`=`95`/`max`=`100` or integer `1..=100`), and `prediction` (`{"type": "content", "content": ...}`) for lossless `k=15/31` Copy Drafts.
- **Automatic `KvPark` Anti-Busting (`99.9%` Multi-Turn Cache Hit Rate)**:
  1. **Billing-Header Stripping**: Automatically strips per-turn rotating `x-anthropic-billing-header:...` lines/blocks from system prompts before tokenization (never mutating user/assistant/tool content) — verified live at **`99.9%` `cache_read_input_tokens` (`1,007/1,008`)** across mutated headers.
  2. **Exact DSML Parameter-Order Recall (`ToolCallRecallCache`)**: A bounded 16-sharded O(1) LRU (`16,384` entries / `64 MiB`) captures the exact parameter order of every emitted DSML tool call so when a client sends back alphabetized JSON tool arguments on the next turn, the prompt encoder replays the exact original token sequence — preserving 100% `KvPark` prefix token identity.
  3. **Concurrent `CacheSlide` (`SAGE_CACHESLIDE=1`)**: Verified rock-solid under heavy concurrent load (`C=1..128`, `16/16` and `128/128` exact needle recall).

> **Honest benchmarking & prior-repo note:** Single-stream speculative decode acceptance depends strongly on prompt predictability (`~1.8–2.5 tok/step` on open prose, `~3.5–5.1 tok/step` on structured code/tool-calls). At `C=4096` and `C=8192`, `temp=0.6` diverse sampling exercises all 384 experts uniformly (`162.05 ms` / `321.59 ms` pure GPU decode step = `25,276–25,473 DEC tok/s` GPU step rate). Note that synchronous Python stdlib HTTP clients add client-side connection setup latency at `C=4096` (`~15s` TTFT vs `~4s` with async clients), while decode throughput matches (`~15.1k DEC~ tok/s`).
>
> **Why there is no side-by-side SGLang speedup column:** Our earlier repository ([`ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000`](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000)) ran the July **DeepSeek-V4-Flash-0731** checkpoint on SGLang, whereas this engine targets the December **DeepSeek-V4.1-Flash-1214** checkpoint (which introduced architectural changes including DSpark-5, CSA2, and YOCO). Because we did not benchmark V4.1-Flash-1214 on SGLang, we intentionally do **not** present a direct SGLang speedup comparison table. For workstation context only, that prior V4-0731 SGLang setup on this exact box peaked at ~3,560 tok/s (`C=128`, capped at 256 concurrent requests, ~723 tok/s at 8k warm context, 10–15 min cold start).

---

## Lowering the Hardware Barrier: Scaling from 2 GPUs to 16 GPUs

Because the engine supports **arbitrary-N (`1..=16`) DP-Attention + EP-MoE** and **Copy-Engine Cold-UVA Staging + Multi-Rank LFU Expert Swapping** (pinning the hottest bias-ranked experts in GDDR7, pre-staging cold experts over PCIe 5.0 via the Hardware Copy Engine instead of blocking SM loads, and dynamically swapping hot experts into GDDR7), you do **not** need 4× 96 GiB GPUs to run a 552B MoE model at interactive speeds.

All three RTX PRO 6000 configurations below were **booted and benchmarked live** on the exact same workstation using `CUDA_VISIBLE_DEVICES` (`temp=0.0, top_p=1.0, in~64 / out=128, DSpark-5 ON, E2E tok/s`, 300/325 W stock clocks, exact math `'1610'`, full 40 layers, zero code changes):

| Configuration | Aggregate VRAM | GDDR7 Experts (of 15,360) | Host UVA Spill | Measured `C=1` | Measured `C=16` | Speedup vs Naive Zero-Copy UVA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **4× RTX PRO 6000 Max-Q (96 GiB, 300/325 W stock)** | 384 GiB | **15,360 (100%)** | **0** | **414–524 tok/s** *(code)* | **1,902–1,987 tok/s** *(greedy)* | Zero UVA traffic; scales to `C=8192` (`25.5k` GPU DEC) |
| **3× RTX PRO 6000 Max-Q (96 GiB, 300/325 W stock)** | 288 GiB | **12,246 (79.7%)** | 3,114 (20.3%) | **87.9 tok/s** *(was 8.4)* | **569.1 tok/s** *(was 35.3)* | **`10.5×` (`C=1`) / `16.1×` (`C=16`)** via CE cold-UVA staging + LFU swap |
| **2× RTX PRO 6000 Max-Q (96 GiB, 300/325 W stock)** | 192 GiB | **8,142 (53.0%)** | 7,218 (47.0%) | **74.7 tok/s** *(was 4.7)* | **327.2 tok/s** *(was 20.8)* | **`15.9×` (`C=1`) / `15.7×` (`C=16`)** via CE cold-UVA staging + LFU swap |
| **1× RTX 5090 / 1× RTX PRO 6000 Max-Q** *(same `sm_120a`)* | 32–96 GiB | ~15%–25% | ~75%–85% | *Designed for, not yet tested* | *Designed for, not yet tested* | Auto-enables single-GPU CE staging + Lookahead + Zen 5 AVX-512 `q*` co-execution |
| **4×–8× RTX 5090 (32 GiB)** *(same `sm_120a`)* | 128–256 GiB | ~25%–65% | ~35%–75% | *Designed for, not yet tested* | *Designed for, not yet tested* | Auto-disables DSpark (`<40 GiB/GPU`) to free `+7 GiB/GPU` for hot experts |
| **7×–9× RTX PRO 6000 (96 GiB)** | 672–864 GiB | **15,360 (100%)** | **0** | *Designed for, not yet tested* | *Designed for, not yet tested* | Arbitrary non-power-of-2 DP/EP ring; `1.75×–2.25×` 4-GPU KV capacity |

> **Why Copy-Engine Cold-UVA staging yielded `10.5×–16.1×` on 2–3 GPUs:** Naive SM-side zero-copy reads of spilled MXFP4 experts over PCIe 5.0 stall Tensor Core warps on 2 µs PCIe round trips and trigger tiny 32B/128B non-coalesced transactions. Bulk-staging needed cold experts per layer into a recycled GDDR7 scratch slab via the Hardware Copy Engine (at full ~50+ GB/s PCIe 5.0 DMA throughput) and swapping frequently activated experts into GDDR7 via multi-rank LFU turned 2× and 3× 96 GiB rigs from 4.7–8.4 tok/s curiosities into genuinely fast **74.7–87.9 tok/s (`C=1`) / 327–569 tok/s (`C=16`)** workstations.

---

## How This Compares to Datacenter GPUs (and What Should Transfer Back)

How does a single air-cooled **4× RTX PRO 6000 Blackwell Max-Q** workstation (`~$35k–$45k`, 1,250 W thermal-balanced Max-Q GPU cap: 300 W inner / 325 W outer, stock clocks, PCIe 5.0, no NVLink) stack up against datacenter systems running DeepSeek-V4.1-Flash-1214, and which of our findings should transfer well to H200 / B200 / GB300 clusters?

| System | Total VRAM | Aggregate Memory BW | Interconnect | Architectural Envelope & Position |
| --- | ---: | ---: | --- | --- |
| **4× RTX PRO 6000 Max-Q (This Repo)** | **384 GiB GDDR7** | **7.17 TB/s** | **PCIe 5.0 x16 (no NVLink)** | **466–524 tok/s `C=1`**, **`23.1k–25.5k` GPU DEC tok/s (`C=4096..8192`)**, **`41.0k tok/s` `C=1` cold prefill**, **`1M` ctx** — **`~3.55k GPU DEC tok/s per TB/s` of memory BW** |
| **NVIDIA DGX Station GB300 (1× GPU)** | ~784 GiB unified | ~8.0 TB/s HBM3e | Single GPU (0 P2P) | Comparable raw memory BW to 4× RTX PRO 6000 (`8.0` vs `7.17 TB/s`) with zero P2P overhead and huge unified KV pool (`tobi/dgx-station-autoresearch` target) |
| **8× H200 SXM** | 1,128 GiB HBM3e | 38.4 TB/s | NVLink 4 (900 GB/s) | `5.35×` raw memory BW; typically 2×–4× higher absolute massive-batch ceiling when kernels are tuned, though Python/framework overhead often leaves substantial HBM efficiency on the table |
| **8× B200 / GB300 NVL** | 1,440–2,304 GiB HBM3e | 64+ TB/s | NVLink 5 (1.8 TB/s) | `9×+` raw memory BW + FP4 Tensor Cores; absolute datacenter throughput leader at `C=8192+` and multi-million concurrent KV pools |

### What Should Transfer Back to Datacenter GPUs (H200 / B200 / GB300)
Because PCIe 5.0 without NVLink and 300 W Max-Q power caps force zero waste, most of these systems techniques should transfer well to datacenter fleets (not yet benchmarked on H200/B200/GB300):
1. **The 1× MoE Weight-Read Law (`4-Slice W2 || RS` vs. 2-Microbatch DBO):** Even on NVLink, splitting massive-batch decode into 2 microbatches doubles HBM expert weight reads (`2×` traffic). Keeping 1.0× MoE reads and hiding All-to-All/RS behind column-sliced `W2` (while keeping `act_fp8` resident in L2) should win on any bandwidth-limited MoE GPU.
2. **Swap-AB Block-Scaled MXFP4 MoE (`count = 1..8`):** Swapping MMA operands so weights take `M=16` and tokens take `N=8` eliminates 87%–93% zero-padding waste on low-concurrency / speculative verify batches on Blackwell (`sm_100a` / `sm_120a`) GPUs.
3. **`Cov-EPLB` Zero-VRAM Co-Activation Placement:** Weight-space router cosine graph coloring balances EP load at load time with **0 B extra VRAM** and **0 µs runtime overhead** — a strong alternative to static expert replication whenever HBM bandwidth or KV capacity is tight.
4. **2-Wave 1×-Weight-Read YOCO + Layer-20 Dead-Tail Skip:** Running two causal sliding-window waves (`<= 128` + `<= 128`) before one shared MoE pass cuts YOCO prefill MoE weight traffic by `2×–4×` (`+45%` real cold prefill speed) and skipping Layer 20's unused post-KV-scatter tail saves free FLOPs on YOCO models.
5. **`CacheSlide` In-Place FP4 RoPE Shift + `O_DIRECT` `KvPark` L3:** Coding agents routinely edit the middle of 50k–200k-token prompts. Exploiting DeepSeek-V4.1's exact NoPE/RoPE quantization group boundary (`448 % 16 == 0`) yields `11.6×–18.1×` TTFT speedups, and bypassing Linux `mm/fadvise.c`'s dirty-page no-op with reusable `O_DIRECT` DMA slabs prevents host-RAM page-cache storms on multi-tenant serving nodes.
6. **Two-Level `top_p < 1.0` `lm_head` Stripping + Native Raw-MXFP8 Engram:** Eliminating the 20× `head_weight` reload cliff during nucleus sampling at `C=4096+` and skipping host BF16 dequantization for Engram tables should apply directly to large-vocabulary datacenter MoE deployments.
7. **Zero-VRAM-Overhead Routed-Expert `TP=2 × EP=2` (`inter_dim=1152`) + Automatic Per-GiB `POSIX_FADV_RANDOM` Engram Warming:** Slicing routed experts across GPU pairs cuts MoE EP straggler skew in half with `0 B` extra VRAM and `0` extra interconnect bytes while keeping exact 128-wide MMA alignment, and per-GiB `POSIX_FADV_RANDOM` warming prevents Linux 7.0 MGLRU from silently evicting multi-hundred-gigabyte host embedding tables.

---

## Key Blackwell SM120 + PCIe Gen 5 Engineering Findings

Measured directly on Blackwell SM120 silicon:

1. **256-Thread 1-Barrier SM120 `W13`/`W2` v6 + Hardware `ldmatrix.b8x16.b4x16_p64` (`25.5k GPU DEC tok/s`):**
   - Shrinking `moe_prefill_w13_swiglu_sm120_m128` and `moe_prefill_w2_sm120_m128` from 512 threads (`32×32`/warp, pinned at 128 regs/t) to **256 threads (8 warps, `64×32`/warp)** fused `W1+W3` with `8×` A-reuse, `4×` B-reuse, 1 barrier per K-tile (`40` vs `80`), 4-op `PRMT` FP4 unpack, and cut `W2` to `~30.7K` regs/CTA — unlocking full SM + register co-residency with `Q8-RS` without sacrificing any SMs.
   - Pairing `W13` v6 with SM120 native hardware **`ldmatrix.sync.aligned.m8n16.x4.shared::cta.b8x16.b4x16_p64`** + 1-op `r <<= 2` (`FP4_SHIFT_BITS = 2`, since hardware unpacks nibbles into bits `[3:0]` rather than `[5:2]`) on `W2` (`SAGE_LDMATRIX_FP4=2`, default) pushed pure GPU decode down to **`162.05 ms` at `b=4096` (`25,276 DEC tok/s`)** and **`321.59 ms` at `b=8192` (`25,473 DEC tok/s`)** under 300 W Max-Q TDP.
2. **The 1× MoE Weight-Read Law (Green-Context Prefill DBO vs. 4-Slice Decode):**
   - Naive 2-microbatch DBO on massive-batch decode forces every GPU to read all 96 local MXFP4 experts **twice per layer** (`+38.6 ms` extra GDDR7 traffic at `C=4096`).
   - **Solution:** Use SM120 **CUDA Green Contexts (`172 Compute + 16 Comm SMs`)** + 2-microbatch DBO for **Prefill & YOCO** (`-11%` to `-14%` TTFT), while keeping **full-batch 1.0× MoE reads inside CUDA Graphs** on all 188 SMs for decode — overlapping PCIe via **4-slice column-split `W2 || Q8 Ring RS`** (`act_fp8` stays 100% in 96 MiB L2) on a `Highest`-priority `swap_stream`, contiguous 8.5 KiB BF16-scale double-buffered `s_pkt[2]` packets, and optional UVA Hardware Copy-Engine Ring AG (`SAGE_CE_AG=1`, using UVA `cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice)` so it captures cleanly inside CUDA Graphs).
3. **Swap-AB Block-Scaled SM120 MoE (`1,341 GB/s`) + 2-Hop Pairwise Recursive-Doubling PCIe 5.0 AR + `TP=4` `C=1`:**
   - Swapping operands on `mma.sync.aligned.kind::mxf8f6f4.block_scale.m16n8k32` (`BM=64, KWARPS=2, 23.5 KiB SMEM`, 0 spills) runs cold-GDDR7 9-expert/layer at **`126.20 µs` (`1,341 GB/s`, 74% raw GDDR7 peak) for `count=1`** and **`127.54 µs` (`1,327 GB/s`) for `count=8`** — 8 tokens/expert for the exact price of 1.
   - On Threadripper PRO WRX90 PCIe 5.0, 1-shot all-to-all BF16 AllReduce hits root-port credit contention above `32 KiB`, collapsing from 41 GB/s to ~2 GB/s (`+7.4 ms/step` across 80 ARs at `B=6`). Switching power-of-2 small ARs (`<= 256 KiB`) to **2-hop strictly 1-to-1 Pairwise Recursive-Doubling** + Ring above `32 KiB` for non-pow2 + 1-hop 1-CTA `B=1` AR + PDL + pure-CPU multi-GPU Split-K `lm_head` pushed `C=1` to **`290.2 tok/s`**.
4. **Native Raw-MXFP8 Zero-Dequant Engram & Two-Level `top_p < 1.0` `lm_head`:**
   - Skipping CPU-side BF16 dequantization of 189 GiB Engram tables (`hash_and_gather_raw_mxfp8` + GPU scale swizzle + direct MXFP8 cuBLASLt GEMM, ON by default for `b_global >= 32`) halved Engram host->GPU PCIe traffic and bypassed 24-core L3 CAS contention at `n_tokens >= 256`.
   - Decoupling `lm_head` GEMM strips (`<= 2048` rows) from `top_p < 1.0` row gathers (`<= 64` rows) cut BF16 `head_weight` reloads by `32×`, fixing a 20× throughput cliff at `C=4096 top_p=0.95` (`40.44s` wall).
5. **Certified-Exact Progressive MXFP8 `lm_head` + Top-256 Fused DSpark Markov + Lossless `k=15/31` Copy Drafts:**
   - Sharded certified-exact MXFP8 `lm_head` (`SAGE_CERT_LM_HEAD=1`, `+164 MiB/GPU`) runs SM120 MXFP8 small-M GEMM (`1,416 GB/s`), exchanges 4 B/row global Cauchy-Schwarz floor bounds over BAR1 P2P, skips BF16 reads completely on 0-survivor shards, and refines surviving candidates in exact BF16 (`100%` bit-exact greedy & Gumbel-Max).
   - Extracting exact Top-256 local logits once per draft block (`ds_p2p_dspark_markov_extract_topk_f32`) and running 1-CTA fused Markov + BAR1 P2P reduce (`ds_p2p_dspark_markov_step_topk_argmax_f32`, sharding `markov_head` on workers while keeping Rank 0 in GDDR7) cut DSpark-5 `draft_ms` to **`1.09 ms`** and pushed `baseten` Tetris (`4096` tok) to **`252.4 med / 268.7 peak` (`temp=1.0`)** and **`244.8–260.3 med` (`temp=0.0`)**.
   - Extending the greedy single-stream verify ladder to **`k=15/31` (`B=16/32`)** via `prediction` + a zero-VRAM CPU `PredictionIndex` cursor (`WINDOW_RING_CAP=256` preserves 100% DSpark KV sync) hit **`1,075.5–1,221.8 tok/s`** single-stream (`28.97 tok/step`, `bit_exact=True`).
6. **Long-Context Indexer/MLA + `CacheSlide` + `O_DIRECT` `KvPark` L3:**
   - Slot-coalesced `Q_TILE` FP4 Lightning Indexer + single-stage `KV_STAGES=1` FP4 Sparse MLA + concurrent-safe `CacheSlide` in-place FP4 RoPE shift (`11.61×–18.10×` TTFT on mid-file codebase edits) + reusable 4 MiB **`O_DIRECT` `KvPark` L3** DMA slabs (eliminating Linux `mm/fadvise.c` dirty-page no-ops that previously leaked 200+ GiB of page cache and evicted Engram `mmap`).
7. **Zero-VRAM-Overhead `TP=2 × EP=2` Routed MoE (`SAGE_EXPERT_TP=2` default on ≥4 GPUs) + `CP4` Cold Prefill + Automatic `100.0%` DDR5 Engram (`v0.2.0`):**
   - Splitting each routed expert's `inter_dim = 2304` into **`TP=2 × EP=2` (`local_inter = 1152 = 9 × 128`, `0` half-tile padding waste, `cp_async_ca_4` fast path)** uses the exact same `72.2 GiB/GPU` VRAM and `0` extra PCIe bytes as `EP=4`, while cutting EP straggler skew in half — pushing `C=1` Tetris to **`466–524 tok/s`**, `kvpark30k C=128` to **`3,915.5 DEC`**, and `C=4096` to **`22,315–23,051 DEC`**.
   - **Mirrored-KV Narrow `TP=4`** + **`CP4` sequence-parallel prefill** (`max_m=8192` + YOCO Dead-L20 Skip) engages all 4 GPUs on `C=1` decode and cold prefill (`5.2K -> 41.0K tok/s`, `0.80 s` TTFT on `32.7K`).
   - **Automatic DDR5-Resident Engram Warmer (`SAGE_PIN_ENGRAM_RAM=async`):** Unconditionally evicts dead non-Engram shards (`286 GiB`) once 100% GDDR7-resident, then warms `model-00047/00048` (`189.13 GiB`) using a fresh `POSIX_FADV_RANDOM` file descriptor per `1 GiB` chunk (preventing Linux 7.0 MGLRU single-fd streaming drop-behind) — reaching **`residency_pct=100.0` in `20.3 s`** automatically on every boot (`+100–200 tok/s` at `C=1`, `+700 tok/s` at `C=64`).

### Honest Negative Results (Tested on Silicon & Kept Off by Default)
- **Extended `DSpark K=9/11` Default (`SAGE_DSPARK_MAX_K=11`, opt-in vs default `7`):** On SM120, Swap-AB `mxf8f6f4.m16n8k32` executes `N = 8` tokens per weight read, making **`K = 7` (`B = 8`) the exact 1-pass hardware cliff**. Escalating to `K = 9/11` (`B = 10/12`) spills hot experts into 2 Swap-AB passes (`+2 ms/step` verify), lowering `baseten` Tetris median (`515.6 -> 468.8`). Default stays `7`; `K = 9/11` + pre-captured `B=10/12` graphs remain opt-in via `SAGE_DSPARK_MAX_K=11`.
- **Two-Stage `MLA-64 Cascade` (`SAGE_MLA_CASCADE=1`) & Fewer `W2 \|\| Q8-RS` Slices (`SAGE_RS_SLICES=1|2`):** Live silicon A/B showed `SAGE_MLA_CASCADE=1` regressed `C=1` (`433 -> 307`) and `kvpark30k C=128` (`3,915 -> 2,794`), and cutting `Q8-RS` slices from `4` to `2`/`1` regressed `C=4096` (`23,051 -> 22,157 / 17,716 DEC`) by exposing un-overlapped PCIe tail. Both kept opt-in / `4`-slice default.
- **Un-gated Chained `DSpark + SA-16` / `ECHO` (`SAGE_CHAINED_SA=1`, `SAGE_ECHO_WATERFILL=1`):** Jumped `C=1` into wider uncaptured/low-acceptance verify buckets on prose (`bmx c1: 391 -> 162`, `c64: 4,336 -> 2,984`). Kept opt-in (`default = 0`) with full CUDA kernel + GPU bit-exact test coverage.
- **4-Bit MXFP4 DSpark Draft `lm_head` (`SAGE_DSPARK_MXFP4_HEAD=1`):** Although our SM120 MXFP4 small-M GEMM ran `~0.13 ms` faster than BF16, 4-bit quantization noise across a 129,280-way vocabulary cut DSpark-5 acceptance nearly in half (`4.51 -> 2.30 tok/step`). Kept opt-in (`default = 0`), reclaiming `+84 MiB/GPU` while BF16 + Top-256 fused Markov achieves `1.09 ms` draft time with full `4.5+ tok/step` acceptance.
- **Multi-GPU Lookahead + CPU–GPU `q*` Split (`SAGE_COLD_LOOKAHEAD` / `SAGE_COLD_CPU_SPLIT` on `ep_size > 1`):** Live A/B on 3× RTX PRO 6000 (`20.3%` cold experts) showed `32.1 / 292.1` ON vs `34.9 / 303.0 tok/s` OFF because `3 × 56 GB/s` parallel PCIe 5.0 Copy Engines already saturate shared DDR5 without per-layer lookahead sync overhead. Auto-enabled by default for **single-GPU (`ep_size == 1`)** where 100% of host DDR5 serves 1 GPU and `75%–90%` of experts spill; opt-in on `ep_size > 1`.
- **Static D'Hondt Hot-Expert Replication (`SAGE_EPLB_REPLICA_EXPERTS=32`):** Lost `-0.7%` (`38.88s` vs `38.61s`) at `C=4096` vs zero-VRAM `Cov-EPLB` because reading `+8.3%` extra replicated weights from GDDR7 (`+716 MiB/step`) canceled out skew reduction while costing `5.6 GiB/GPU` of KV budget. Kept opt-in (`default = 0`).
- **Decode CUDA Green Contexts (`SAGE_GC_DECODE=1`):** Lost `-4.4%` (`37.80s` vs `36.20s`) because carving 16 of 188 Compute SMs (`-8.5%`) hurt `W13`/`Attn` more than `Q8-RS` gained; our 256-thread `W2` v6 kernel unlocked SM + register co-residency without surrendering any SMs. Kept opt-in (`default = 0`).
- **2-Half Attention/AG Overlap (`SAGE_ATTN_AG_OVERLAP=1`):** Helped `temp=0.0` `C=4096`, but regressed diverse `temp=0.6` (`36.43s` vs `35.43s` at `C=4096`; `72.14s` vs `66.16s` at `C=8192`) by doubling dense attention weight reads (`+5 GB/step`). Kept opt-in (`default = 0`).
- **`W13_p64` (`SAGE_LDMATRIX_FP4=1`) vs `W2_p64` + 1-barrier `W13` PRMT (`mode=2`):** `W13_p64` required 3-slot SMEM + 2 barriers/K-tile + 8B `cp.async.ca` (`162.67 ms` vs `162.05 ms`). Default is `mode=2`.
- **GB202 `64 MiB` Persisting L2 (`SAGE_L2_PERSIST_MIB=64` + `SAGE_MOE_L2_EF_MAX_M=256`):** Pinning `paged_kv[3].compress_kv_pool` (read across all 20 YOCO decoder layers) boosted cold `128K C=1` decode by **`+12.6%`** (`250.6 → 282.1 DEC`) and warm `32K C=1` by **`+5.9%`**, but the global `64 MiB` carveout left only `32 MiB` of shared L2 for dense GEMMs, prefill, and `C=2048` (`-10%` to `-22%` outside single-stream long context). Kept cleanly opt-in (`default = 0`).
- **Software 188-CTA `%smid` SMEM Pigeonhole & Multi-Chunk Green Context Merge (`SAGE_SMID_INNER_SPINE` / `SAGE_GC_OUTER_COMM`):** Live GB202 silicon probing confirmed a `~20.7%` inner-spine vs outer-corner L2 latency gradient (`160k → 193k` cycles across 188 SMs), and `cuDevSmResourceSplitByCount` partitioned outer-corner `comm_sms` cleanly. However, software early-exit SMEM pigeonhole is racy against GigaThread's ~100 ns dispatch stagger / `aux_stream` overlap, and CUDA 13.5's 11-chunk `cuDevResourceGenerateDesc` merge degraded DBO prefill scheduling (`-18%` on `code30k`). Both kept opt-in (`default = 0`) while retaining the boot-time L2 calibration probe.
- **Uncompressed BF16 `wo_b_tp` Epilogue BAR1 Push (`SAGE_WOB_P2P_FUSED`), SWA `split_k=4` (`SAGE_MLA_CAUSAL_SPLITK`), & 128-CTA 3-Expert/CTA Router (`SAGE_GATE_COOP_3X`):** Phase-profiling at `b=8` caught `+0.36 ms` (BF16 BAR1 moves 2× bytes vs block-Q8 `P2P_MODE=4`), `+0.26 ms` (20 extra merge launches on 128-tok SWA windows), and `+0.10 ms` (136 registers at `M=8` dropped router occupancy from 3 → 1 CTA/SM). Kept opt-in (`default = 0` / `1`) so only verified wins run by default.

---

## KV Cache Architecture vs. 2026 KV Compression Research

DeepSeek-V4.1-Flash's native KV geometry (**MLA low-rank latent + 4× CSA2 temporal compression + 21-layer YOCO KV sharing + native FP4-E2M1 main KV at `288 B/comp tok` + FP4 Indexer at `68 B/comp tok`**) already shrinks total KV to **`~1–1.4 KiB/raw token`** (~100× smaller than standard BF16 GQA; an entire **1M-token context fits in ~1.1 GiB**):

- **vs. TurboQuant / PolarQuant + QJL (~3-bit KV):** Essential for BF16 GQA models, but on DeepSeek-V4.1 our main KV is already native 4-bit FP4 executed directly on SM120 `m16n8k32.e4m3.e2m1` Tensor Cores. Dropping 4-bit FP4 → 3-bit PolarQuant saves only ~25% on an already-tiny cache while adding rotation overhead and risking 1M needle recall.
- **vs. KVTC (Transform/Entropy Coding):** Entropy decoding cannot keep pace with 1.79 TB/s GDDR7 or 14 GB/s Gen-5 NVMe; a 71k session is already only `~62 MiB` raw (>100,000 sessions fit on an 8 TB Gen-5 NVMe uncompressed).
- **vs. `HKV-CUDA-L4` / HorizonKV & `CacheSlide`:** Active sessions stay in GDDR7 (`128×` faster than NVMe, zero SSD TBW wear), idle sessions park with `0 B` GPU VRAM via **`O_DIRECT` `KvPark` L3** (adopting `HKV-CUDA-L4`'s zero-page-cache NVMe discipline), and mid-prompt coding-agent edits reuse `96.5%–99.5%` of cached KV via **`CacheSlide`** (`11.6×–18.1×` TTFT speedup, enabled by default).

---

## Hardware & Software Requirements

Tested reference configuration:
- **GPUs**: 4× NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GiB GDDR7, SM120 / GB202) — tested live on **2×, 3×, and 4×**, architected for **`N = 1..=16`** SM120 GPUs (including **RTX 5090 32 GiB**, designed for / not yet tested on hardware).
- **Interconnect**: PCIe Gen 5 x16 per GPU with **Resizable BAR (128 GiB)** enabled and **PCIe ACS disabled** so direct GPU-to-GPU P2P works cleanly (`nvidia-smi topo -m` shows `NODE`/`PIX`).
- **Host RAM**: ≥ 256 GiB DDR5 recommended (189 GiB Engram tables mmap'd in host RAM + `KvPark` L2 mirror + optional cold UVA experts on `< 4` GPUs).
- **Storage**: Fast Gen-4/Gen-5 NVMe for checkpoint load and `O_DIRECT` `KvPark` L3 tier.
- **OS / Driver / CUDA**: Ubuntu 24.04 / 26.04, Linux kernel 6.14–7.0+, **NVIDIA Open Server Driver `595+` / `620.70.10`**, **CUDA Toolkit `13.2+` / `13.5.1`**, Rust stable (`edition = 2024`), optional `mold` linker for `~22 s` incremental release builds.

---

## Quickstart

### 1. Download the checkpoint

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --local-dir ./models/deepseek-4.1-flash-1214
```

### 2. Build (native SM120 CUDA + Rust release binary)

```bash
export CUDA_HOME=/usr/local/cuda-13.5
cargo build --release --bin ds
```

Per-`.cu` incremental mtime caching + `nvcc --threads 0` + `codegen-units = 16` (+ optional `mold` linker) keeps incremental release rebuilds around **`~22–24 s`**. No Python environment, Docker image, or runtime JIT warmup is required.

### 3. Serve (OpenAI-compatible API on `:8020`)

```bash
./target/release/ds serve \
    --host 0.0.0.0 \
    --port 8020 \
    --max-num-seqs 4096
```

- Pass `--max-num-seqs 8192` for **`TRUE C=8192`** massive-batch serving (auto-disables DSpark-5 on `< 110 GiB/GPU` rigs to unlock a `4.78M` tok/GPU KV pool; override with `SAGE_ENABLE_DSPARK=1`).
- Restrict GPU count with `CUDA_VISIBLE_DEVICES=0,1,2` or `CUDA_VISIBLE_DEVICES=0,1` — `max_num_seqs` and GDDR7/CE-staged-UVA expert residency auto-size to your available VRAM.
- Wait for `GET /health` to return `200 OK`:

```bash
curl -s http://127.0.0.1:8020/health | jq .
```

### 4. Production OS, `sysctl`, & Thermal Setup (Optional)

Generic templates for tightly packed multi-GPU blower workstations live in [`deploy/`](./deploy/):
- [`deploy/sysctl/99-blackwell-infer.conf`](./deploy/sysctl/99-blackwell-infer.conf): Sets `vm.min_free_kbytes = 524288` and `vm.vfs_cache_pressure = 50` so `io_uring` ring allocation never hits `ENOMEM` under 200+ GiB mmap page-cache pressure.
- [`deploy/systemd/gpu-power-cap.service`](./deploy/systemd/gpu-power-cap.service): Persistence mode + thermal-balanced power caps (e.g., 300 W inner slots / 325 W outer slots).
- [`deploy/systemd/deepseek-blackwell.service`](./deploy/systemd/deepseek-blackwell.service): Production `systemd` unit with `LimitNOFILE=1048576` and `LimitMEMLOCK=infinity`.
- **Note on NVIDIA R620 drivers**: `nvidia-smi --query-gpu=temperature.gpu` outputs floating-point temperatures (e.g., `63.18`) on R620+; custom fan/thermal scripts should round floats (`int($1+0.5)`) instead of matching `^[0-9]+$`.

---

## Reproducible Benchmarks & Verification

All verification scripts use the Python standard library only (`ulimit -n 65536` recommended for `C >= 1024`):

```bash
# 1. Full workspace unit tests (297/297 Rust unit tests across all 8 crates + SM120 GPU bit-exactness tests; stop server first so GPU tests have free VRAM)
cargo test --release -p ds-weights --lib && cargo test --release -p ds-config --lib && \
cargo test --release -p ds-arena --lib && cargo test --release -p ds-engram --lib && \
cargo test --release -p ds-frontend --lib && cargo test --release -p ds-server --lib && \
cargo test --release -p ds-cli --bin ds && cargo test --release -p ds-engine --lib && \
cargo test --release -p ds-cuda --lib -- --test-threads=1

# 2. Unified peer benchmark suite (samuel, kvpark30k, miaai, baseten, copy_draft, anthropic, loopy_parity)
python3 scripts/bench_peer_suites.py --url http://127.0.0.1:8020

# 3. Exact quality (math, Unicode, tool-calling) + C=1..4096 concurrency sweep
ulimit -n 65536
python3 scripts/bench_concurrency.py --url http://127.0.0.1:8020

# 4. KvPark long-context suite (cold 16x71k, warm 128x71k 9.13M KV tok, 256k, full 1M needle)
python3 scripts/bench_kvpark.py --base-id 100

# 5. Multi-depth needle retrieval verifier (up to 1M tokens)
python3 scripts/verify_long_context.py --base-url http://127.0.0.1:8020 --target-tokens 505000
```

### Runtime Environment Knobs

| Env Var | Default | Effect |
| --- | --- | --- |
| `SAGE_EXPERT_TP` | `auto` (`2` on ≥4 even GPUs) | Zero-VRAM-overhead routed-expert TP factor: `2` = `TP=2 × EP=2` (`inter=1152`, default on 4/8 GPUs), `4` = `TP=4` (`inter=576`, peak `T=1.0` `C=1`), `0`/`1` = pure `EP=N` (`inter=2304`, edges `bmx c16..c64` / `ctx32k`) |
| `SAGE_PIN_ENGRAM_RAM` | `async` | Boot-time DDR5 Engram warming (`189.13 GiB` via per-GiB `POSIX_FADV_RANDOM`, `100.0%` in ~20s): `async`, `sync`, or `0`/`off` |
| `SAGE_DSPARK_MAX_K` | `7` | Adaptive `DSpark` max draft width (`7` fits 1-pass `N=8` SM120 Swap-AB; set `11` for opt-in `K=9/11`, `5` for legacy, `0` to disable) |
| `SAGE_MLA_CASCADE` | `0` | Opt-in `1` for two-stage `MLA-64` shared-prefix cascade (`0` recommended on 4× Max-Q) |
| `SAGE_CHAINED_SA` / `SAGE_ECHO_WATERFILL` | `0` | Opt-in `1` for chained `DSpark + SA-16` sharded reject-verify / `ECHO` waterfill (`0` recommended) |
| `SAGE_RS_SLICES` | `4` | Column-split `W2 \|\| Q8-RS` overlap slices (`4` fastest; `1` or `2` for A/B testing) |
| `SAGE_CERT_LM_HEAD` | `1` | Sharded certified-exact progressive MXFP8 `lm_head` (`M <= 16`, `+164 MiB/GPU`, `0` to disable) |
| `SAGE_DSPARK_TOPK_MARKOV` | `1` | Top-256 radix pre-filter + 1-CTA fused DSpark Markov (`1.09 ms` draft, `0` for full-shard scan) |
| `SAGE_COPY_DRAFT_MAX_K` | `31` | Max lossless Copy-Draft width (`[1,2,3,5,15,31]`) for `prediction` & prompt-ring copies (`5` or `0` to disable wide verify) |
| `SAGE_DSPARK_MXFP4_HEAD` | `0` | Opt-in `1` for 4-bit MXFP4 greedy DSpark draft `lm_head` (`0` recommended; preserves full `4.5+ tok/step` acceptance) |
| `SAGE_COLD_LOOKAHEAD` | auto | Layer `l+1` cold-expert router lookahead prefetch (auto ON for `ep_size == 1`, opt-in for `ep_size > 1`) |
| `SAGE_COLD_CPU_SPLIT` | auto | Zen 5 AVX-512 CPU–GPU `q*` cold-expert co-execution (auto ON for `ep_size == 1`, opt-in for `ep_size > 1`) |
| `SAGE_KVPARK_DIR` | `/var/lib/kvpark-sage` | Persistent L3 NVMe directory for `KvPark` prefix cache |
| `SAGE_KVPARK_ODIRECT` | `1` | Linux `O_DIRECT` zero-page-cache NVMe DMA (`0` forces buffered + `sync_file_range`) |
| `SAGE_CACHESLIDE` | `1` | In-place FP4/MXFP8 RoPE shift for shifted-suffix KV reuse on mid-prompt edits (`0` to disable) |
| `SAGE_YOCO_2WAVE` | `1` | 2-Wave 1×-weight-read YOCO parallel cold prefill (`0` for 1-wave) |
| `SAGE_ENGRAM_RAW_MXFP8` | `1` | Native zero-dequant Raw-MXFP8 Engram path for `b_global >= 32` (`0` for BF16 dequant) |
| `SAGE_LDMATRIX_FP4` | `2` | SM120 `ldmatrix.b8x16.b4x16_p64` mode: `2` = `W2_p64` + 1-barrier `W13` PRMT (fastest), `1` = both `p64`, `0` = PRMT |
| `SAGE_COV_EPLB` | `1` | Static weight-space co-activation graph-coloring expert placement (`0` for modulo) |
| `SAGE_DBO` | `1` | SM120 CUDA Green Context 2-microbatch Dual-Batch Overlap for large prefill & YOCO |
| `SAGE_CE_AG` | `0` | Opt-in `1` for UVA Hardware Copy-Engine Ring All-Gather (0 SMs; helps `C=8192`) |
| `SAGE_ATTN_AG_OVERLAP` | `0` | Opt-in `1` for 62.5%/37.5% 2-half Attention/AG overlap (faster on `temp=0` `C=4096`; `0` faster on diverse `temp>0`) |
| `SAGE_EPLB_REPLICA_EXPERTS` | `0` | Opt-in static D'Hondt hot-expert replication count per layer (`0` recommended; avoids extra GDDR7 reads) |
| `SAGE_GC_DECODE` | `0` | Opt-in `1` for CUDA Green Context decode split (`0` recommended; 256t `W2` v6 co-resides on all 188 SMs) |
| `SAGE_FUSED_AR_NORM` | `1` | 1-Hop Direct Block-Q8 Fused `AR + HC-Post + RMSNorm + MXFP8` for `n_tokens = 2..16` (`0` to disable) |
| `DS_SM120_SWAP_AB_MAX_M` | `256` *(backbone)* / `128` *(DSpark)* | Upper batch bound for Swap-AB block-scaled MoE (`m=129..256` guarded to backbone `>=192` experts & `topk>=6`; `0` to disable) |
| `SAGE_DISABLE_DSPARK` | auto | Force-disable DSpark-5 MTP (`1`); auto-disabled when `< 40 GiB/GPU` or `local_max_batch > 1024` on `< 110 GiB/GPU` (override with `SAGE_ENABLE_DSPARK=1`) |
| `SAGE_P2P_RS_BF16` | `0` | Set `1` to force raw BF16 Ring Reduce-Scatter instead of contiguous BF16-scale Q8 |
| `SAGE_MOE_OUTLIER16_W4A4` | `0` | Opt-in `1` for lossy Outlier-16 W4A4 MoE activations (`0` keeps native MXFP4 weights × MXFP8 activations) |
| `SAGE_DENSE_WHT16_NVFP4` | `off` | Opt-in `shared`/`wo`/`all`/`full` for runtime WHT-16 NVFP4 dense re-quantization (`off` keeps native checkpoint MXFP8 dense weights) |
| `SAGE_DENSE_WHT16_DROP_FP8` | `0` | Opt-in `1` (with `SAGE_DENSE_WHT16_NVFP4`) to drop duplicate MXFP8 dense buffers after NVFP4 conversion (`+6.22 GiB/GPU` KV under `full`) |
| `SAGE_RING_RS_FMT` | `q8` | PCIe Ring Reduce-Scatter format: `q8` (default, 7-bit mantissa matching BF16), or opt-in lossy `int6` / `fp4` |
| `SAGE_TARGET_LM_HEAD_MXFP8` | `0` | Opt-in `1` for MXFP8 target backbone `lm_head` (`0` keeps native checkpoint BF16 `lm_head`) |
| `SAGE_MOE_SWAP_AB_BM32` | `1` | Zero-spill `BM=32` (`NWARPS=1, KWARPS=4`, `14 KiB` SMEM) Swap-AB W13 kernel for `m <= 8` (`0` for `BM=64`) |
| `SAGE_L2_PERSIST_MIB` | `0` | Opt-in GB202 Persisting L2 cache budget in MiB (e.g. `64` pins `paged_kv[3]` for **`+12.6%`** on cold `128K C=1`, at the cost of shared L2 for high-C) |
| `SAGE_L2_PERSIST_TARGET` | `kv3` | Target contiguous buffer for `SAGE_L2_PERSIST_MIB` (`kv3`, `kv3_idx`, `arena`, `dspark_win`) |
| `SAGE_MOE_L2_EF_MAX_M` | `0` | Opt-in max `m` for PTX `L2::evict_first` on single-pass routed MoE weights (pair `=256` with `SAGE_L2_PERSIST_MIB=64`) |
| `SAGE_PHASE_PROFILE` | `0` | Set `1` to log per-phase 40-layer GPU event timings on Rank 0 (0 overhead when unset) |

---

## Inspirations, References & Attributions

This engine builds directly on the open research and engineering community:

- **Tobias Lütke — [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch)** (Apache-2.0): Upstream foundation and inspiration for building a zero-Python, single-binary Rust + native CUDA Blackwell engine for DeepSeek-V4.1-Flash.
- **DeepSeek-AI — [`DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [`DeepSeek-V3` (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437), [`DeepEP`](https://github.com/deepseek-ai/DeepEP), [`FlashMLA`](https://github.com/deepseek-ai/FlashMLA), `DeepInfer` (`di_dflash.py`)**: Model architecture (MLA, CSA2, DSpark-5, Engram, native MXFP4/MXFP8), 1-GEMM `DSpark` main-KV seeding, and multi-GPU Expert-Parallelism design principles.
- **Baseten — [`basetenlabs/deepseek-ultrafast`](https://github.com/basetenlabs/deepseek-ultrafast)**: Datacenter B200/B300/GB300 Rust + CUDA DeepSeek-V4.1-Flash engine and canonical 4,096-token Tetris benchmark suite.
- **Samuel Cardillo — [`samuelcardillo/deepseek-v41-flash-1017-4x-rtx-pro-6000`](https://github.com/samuelcardillo/deepseek-v41-flash-1017-4x-rtx-pro-6000)**: Same hardware class (4× RTX PRO 6000 Max-Q) vLLM reference and `seq16-short`/`seq16-code30k` concurrency benchmark suite.
- **MiaAI Lab — [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)**: Same-checkpoint `1214` multi-Spark reference and `c1-chat`/`c1-code`/`distinct 16..256` benchmark suite.
- **SSHdotCodes — [`SSHdotCodes/deepseek-v4.1-flash-pro6000`](https://github.com/SSHdotCodes/deepseek-v4.1-flash-pro6000)** & **FlashML — [`FlashML-org/FreeToken`](https://github.com/FlashML-org/FreeToken)**: Single-card RTX PRO 6000 / consumer-GPU tiered MoE offloading, Layer `l+1` router lookahead, and CPU–GPU `q*` co-execution ideas.
- **itsthecsguy — [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)**: Rust + CUDA/Metal self-hosted engine design, Anthropic Messages API compatibility, and greedy batch-parity verification methodology.
- **Microsoft Research — [You Only Cache Once (YOCO, arXiv:2405.05254)](https://arxiv.org/abs/2405.05254)**: Decoder-decoder cross-layer KV sharing exploited by our 2-Wave cold prefill and Layer-20 dead-tail skip.
- **SJTU Storage Lab — [`SJTU-Storage-Lab/CacheSlide`](https://github.com/SJTU-Storage-Lab/CacheSlide)**: Position-shifted KV cache reuse for mid-prompt edits, adapted here to DeepSeek-V4.1's native FP4/MXFP8 RoPE group layout.
- **Ash Hart — [`ashhart/HKV` (HorizonKV)](https://github.com/ashhart/HKV)** & **Symbolia-Assurance — [`Symbolia-Assurance/hybrid-cls-v2` (`HKV-CUDA-L4`)](https://github.com/Symbolia-Assurance/hybrid-cls-v2)**: Zero-page-cache `O_DIRECT` NVMe KV tiering and coding-agent incremental KV lifecycle insights that directly informed our `O_DIRECT` `KvPark` L3 engine.
- **Dao-AILab — [`Dao-AILab/quack`](https://github.com/Dao-AILab/quack)**: Reference for SM120 `ldmatrix.sync.aligned.m8n16.x4.shared::cta.b8x16.b4x16_p64` bit packing (`FP4_SHIFT_BITS = 2`).
- **Andrej Karpathy — [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch)**: Autonomous hypothesis-driven measurement and optimization workflow.
- **Local Inference Lab — [`local-inference-lab/rtx6kpro`](https://github.com/local-inference-lab/rtx6kpro) & [`B12X`](https://github.com/local-inference-lab/b12x)**: Rigorous RTX PRO 6000 Blackwell Max-Q & Workstation serving methodology (`karmic-kraken-serving`, R38 Sieve) and compatible padded-graph cost-priced adaptive DSpark K=7 verification design (`vLLM #748`).
- **Ember Inference Engine — [`ember-inference-engine/ember`](https://github.com/ember-inference-engine/ember)** (Apache-2.0): Cross-request fleet suffix-automaton (`FleetCorpusSa`) speculative drafting concepts that inspired our subordinate `FleetCorpusSa` continuation drafter in [`suffix_draft.rs`](./crates/ds-engine/src/suffix_draft.rs).
- **Magnitude — [`magnitudedev/magnitude`](https://github.com/magnitudedev/magnitude)**: Rust inference engine whose `draft_control.rs`, `suffix.rs`, and `cache_salt` designs inspired our adaptive `DSpark` controller ([`dspark_control.rs`](./crates/ds-engine/src/dspark_control.rs)) and causal suffix-automaton `SA-16` drafter ([`suffix_draft.rs`](./crates/ds-engine/src/suffix_draft.rs)).
- **Cov-EPLB ([arXiv:2612.28972](https://arxiv.org/abs/2612.28972), Ziqi Yin et al.) & Per-Step EP Load Balancing ([arXiv:2611.11402](https://arxiv.org/abs/2611.11402), Jingyuan Li, Maolin Wang & Hayden So)**: Co-activation / covariance-aware expert placement and per-step EP load-balancing research that inspired [`cov_eplb.rs`](./crates/ds-engine/src/model/cov_eplb.rs).
- **nyanloss (`@nyanloss`)**: Blackwell per-SM spatial L2 cache latency die-distance characterization that inspired our boot-time `calibrate_sm_l2_order` / `SAGE_SM_L2_ORDER` spatial CTA ordering.
- **NVIDIA FLARE**, **0xSero — [`0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000`](https://github.com/0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000)**, **HyperFlare — [`hyperflare_86kd`](https://github.com/a775828b-dot/hyperflare_86kd)**, **VokBench (`vok`)**, and **ModelPerf.ai**: Comparable DeepSeek-V4.1-Flash serving methodologies, multi-GPU MTP-7/TP4 insights, and standardized OpenAI endpoint benchmark suites.
- **Ombori (prior workstation setup) — [`ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000`](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000)**: Earlier SGLang workstation recipe on this same 4× RTX PRO 6000 hardware, now superseded by this repository.

---

## License

Licensed under the [Apache License, Version 2.0](./LICENSE). See [`NOTICE`](./NOTICE) for upstream copyright and attribution notices.
