//! Online calibrated, cost-aware adaptive `DSpark`-5 speculative decoding controller.
//!
//! Inspired by Magnitude's `draft_control.rs` and specialized for GB300 SM103 `DSpark`-5:
//! - **Monotonic confidence calibration (`ConfidenceCalibrator`)**: maps raw
//!   `mtp.2.confidence_head` probabilities through 8 equal bins per depth `0..5` using
//!   pool-adjacent-violators smoothing so noisy low-confidence bins never outrank higher ones.
//! - **Robust step-cost tracking (`CostWindow` + `DriftDetector`)**: 3-sample inline median
//!   protected by a Huber-clamped two-sided Page-Hinkley / Welford drift detector so a single
//!   OS/UVA stall never poisons the cost table while real regime shifts (warmup or context
//!   growth) re-adapt quickly.
//! - **Throughput-maximizing width selection (`DsparkController`)**: picks the legal draft
//!   width `k` maximizing `E[committed_tokens(k)] / cost_us(k)` with a 1% exploration budget
//!   (`LOOK_SHARE`) so the controller never gets stuck at plain decode (`k = 0`) when the model
//!   transitions from high-entropy `<think>` reasoning into high-acceptance code output.

use crate::nums::{size_f64, wide_f64};

/// Maximum `DSpark` speculative draft depth (`0..11`, Wave 42 opt-in `K=11 -> K=0` for `C=1`).
pub const DSPARK_MAX_K: usize = 11;

/// Default `SAGE_DSPARK_MAX_K` ceiling (`7`, so `B = K + 1 = 8` stays inside a single SM120
/// Swap-AB `N = 8` MoE tile without doubling expert weight reads; set `SAGE_DSPARK_MAX_K=11`
/// to opt into `K = 9/11`).
pub const DSPARK_DEFAULT_MAX_K: usize = 7;

/// Maximum batched DP-Attention (`C >= 2`) `DSpark` speculative draft depth (`0..7`), keeping
/// multi-stream `dp_prob_draft_h_final` (`1024 * 7`), `dp_prob_draft_local_logits` (`64 * 7`),
/// and `DsparkBatchScratch` (`64 * 7`) lean.
pub const DSPARK_MAX_DP_BATCH_K: usize = 7;

/// Maximum chained `DSpark + SA-16` verify draft tokens (`DSpark-5 + SA-10 = 15`, `vlen <= 16`).
pub const MAX_CHAINED_VERIFY_K: usize = 15;

/// Base Copy-Draft ladder width (`5 -> 15 -> 31`) preserved independently of `DSPARK_MAX_K = 11`.
pub const COPY_LADDER_BASE_K: usize = 5;

/// Maximum lossless Copy-Draft width (`k = 31`, verify batch `B = 32`).
pub const COPY_DRAFT_MAX_K: usize = 31;

/// Legal graphed `DSpark` widths for single-stream greedy decode (`0` = plain B=1 decode).
pub const GREEDY_WIDTHS: [usize; 8] = [0, 1, 2, 3, 5, 7, 9, 11];

/// Progressive lossless Copy-Draft / PLD width ladder for single-stream greedy decode
/// (corresponding to graphed verify batch sizes `B in {2, 3, 4, 6, 8, 16, 32}`).
pub const COPY_PLD_WIDTHS: [usize; 7] = [1, 2, 3, 5, 7, 15, 31];

/// Legal graphed `DSpark` widths for single-stream stochastic decode (`0` = plain B=1,
/// `1..=11` = fused `verify_prob_graphs[&(k + 1)]` / zero-gather sharded verify).
pub const STOCHASTIC_WIDTHS: [usize; 8] = [0, 1, 2, 3, 5, 7, 9, 11];

/// Symmetric DP-Attention CUDA Graph per-rank local batch buckets (`1..=8` exact, coarse ladder
/// `16..=2048`), shared with `dp_attn.rs` for padded-graph cost pricing (`local-inference-lab/vllm`
/// #748 & `B12X` inspired).
pub const DP_GRAPH_BUCKETS: [usize; 27] = [
    1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768, 896, 1024,
    1280, 1536, 1792, 2048,
];

/// Rounds a per-rank local batch size `raw_local_b` up to the matching symmetric DP CUDA Graph
/// bucket in [`DP_GRAPH_BUCKETS`], clamped to `cap`.
#[inline]
#[must_use]
pub fn dp_pad_local_b_shared(raw_local_b: usize, cap: usize) -> usize {
    let b = raw_local_b.min(cap);
    if b <= 8 {
        return b;
    }
    for &bucket in &DP_GRAPH_BUCKETS[8..] {
        if b <= bucket {
            return bucket.min(cap);
        }
    }
    cap
}

/// Maps a padded per-rank local batch size to its index in [`DP_GRAPH_BUCKETS`] (`0..27`).
#[inline]
#[must_use]
pub fn dp_bucket_idx(padded_local_b: usize) -> usize {
    for (idx, &bucket) in DP_GRAPH_BUCKETS.iter().enumerate() {
        if padded_local_b <= bucket {
            return idx;
        }
    }
    DP_GRAPH_BUCKETS.len() - 1
}

/// Maps average sequence context length to one of 3 DP cost buckets:
/// `0` (`< 4k`), `1` (`4k..16k`), `2` (`>= 16k`, covering `ctx32k` at `~26k` and `ctx128k`).
#[inline]
#[must_use]
pub const fn dp_ctx_bucket(avg_pos: usize) -> usize {
    if avg_pos < 4_096 {
        0
    } else if avg_pos < 16_384 {
        1
    } else {
        2
    }
}

/// Reads the `SAGE_DSPARK_TRUNC_BLOCK` environment override once, returning the `nb` threshold
/// above which DP-Attention `DSpark` uses truncated draft blocks (`block = 1` for `K = 1`,
/// `block = 3` for `K in 2..=3`):
/// - default / `1` / `true` / `1024`: enabled for `nb > 1024`,
/// - `all` / `512`: enabled for `nb > 512`,
/// - `0` / `false` / `off`: disabled (`usize::MAX`, always uses full `block = 5`).
#[must_use]
pub fn dspark_trunc_block_threshold_env() -> usize {
    static THRESH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THRESH.get_or_init(|| {
        match std::env::var("SAGE_DSPARK_TRUNC_BLOCK")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0" | "false" | "off") => usize::MAX,
            Some("all" | "512") => 512,
            _ => 1024,
        }
    })
}

/// Maps `(nb, draft_k)` onto the DP-Attention `DSpark` draft block size (`1`, `3`, `5`, `7`, `9`,
/// or `11`) for a given truncation threshold (`nb > trunc_threshold` selects `block = 1` for
/// `K = 1` and `block = 3` for `K in 2..=3`).
#[inline]
#[must_use]
pub const fn dspark_dp_block_for_k_with_threshold(
    nb: usize,
    draft_k: usize,
    trunc_threshold: usize,
) -> usize {
    if draft_k > 9 {
        11
    } else if draft_k > 7 {
        9
    } else if draft_k > 5 {
        7
    } else if nb > trunc_threshold {
        if draft_k <= 1 {
            1
        } else if draft_k <= 3 {
            3
        } else {
            5
        }
    } else {
        5
    }
}

/// Maps `(nb, draft_k)` onto the active DP-Attention `DSpark` draft block size, honoring
/// `SAGE_DSPARK_TRUNC_BLOCK`.
#[inline]
#[must_use]
pub fn dspark_dp_block_for_k(nb: usize, draft_k: usize) -> usize {
    dspark_dp_block_for_k_with_threshold(nb, draft_k, dspark_trunc_block_threshold_env())
}

/// Reads the `SAGE_DSPARK_MAX_K` environment override once (default [`DSPARK_DEFAULT_MAX_K`] = `7`,
/// max [`DSPARK_MAX_K`] = `11`).
///
/// Setting `SAGE_DSPARK_MAX_K=11` opts into extended `K = 9/11` `C = 1` speculation;
/// `SAGE_DSPARK_MAX_K=5` restores the legacy `K=5` ceiling; `0` disables `DSpark`.
#[must_use]
pub fn dspark_max_k_env() -> usize {
    static MAX_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_K.get_or_init(|| {
        std::env::var("SAGE_DSPARK_MAX_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(DSPARK_DEFAULT_MAX_K, |v| v.min(DSPARK_MAX_K))
    })
}

/// Reads the optional `SAGE_DSPARK_FIXED_K` environment override once for A/B debugging.
///
/// When set to an integer `0..=DSPARK_MAX_K`, forces that exact `K` (clamped by hard capacity).
#[must_use]
pub fn dspark_fixed_k_env() -> Option<usize> {
    static FIXED_K: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *FIXED_K.get_or_init(|| {
        std::env::var("SAGE_DSPARK_FIXED_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.min(DSPARK_MAX_K))
    })
}

/// Wave 69A: Reads the per-GPU single-wave strip-attention ceiling for the DP cost model
/// (`SAGE_SINGLE_WAVE_MAX_B` / `SAGE_ATTN_STRIP_CAP`, default `2048`).
#[must_use]
pub fn dp_single_wave_max_b_env() -> usize {
    static MAX_B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_B.get_or_init(|| {
        let strip_cap = std::env::var("SAGE_ATTN_STRIP_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(2048);
        match std::env::var("SAGE_SINGLE_WAVE_MAX_B")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
        {
            Some(v) => strip_cap.min(v),
            None => strip_cap,
        }
    })
}

/// Reads the `SAGE_COPY_DRAFT_MAX_K` environment override once (default [`COPY_DRAFT_MAX_K`] = `31`).
///
/// Setting `SAGE_COPY_DRAFT_MAX_K=5` or `SAGE_COPY_DRAFT_MAX_K=0` cleanly disables wide
/// `k = 15 / 31` verification while preserving standard `k <= 5` PLD.
#[must_use]
pub fn copy_draft_max_k_env() -> usize {
    static MAX_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_K.get_or_init(|| {
        std::env::var("SAGE_COPY_DRAFT_MAX_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(COPY_DRAFT_MAX_K, |v| v.min(COPY_DRAFT_MAX_K))
    })
}

/// Reads the `SAGE_CUMQ_PRUNE` environment toggle once (Wave 63B bucket-aware exact `cum_q`
/// speculative pruning; opt-in default `false` for clean A/B benchmarking, `1`/`true` enables).
#[must_use]
pub fn cumq_prune_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_CUMQ_PRUNE").is_ok_and(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true")
        })
    })
}

/// Reads the `SAGE_CUMQ_MIN_GAIN` environment override once (default `1.01`, requiring at least
/// `+1%` expected TPS improvement to step down a [`DP_GRAPH_BUCKETS`] tier, clamped to `[1.0, 2.0]`).
#[must_use]
pub fn cumq_min_gain_env() -> f32 {
    static MIN_GAIN: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *MIN_GAIN.get_or_init(|| {
        std::env::var("SAGE_CUMQ_MIN_GAIN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map_or(1.01, |v| v.clamp(1.0, 2.0))
    })
}

/// Reads the `SAGE_CUMQ_MAX_DROP_PROB` environment override once (default `0.65`, hard-capping
/// the cumulative draft probability `cum_q[s][j]` of any trimmed draft token to `[0.0, 1.0]`).
#[must_use]
pub fn cumq_max_drop_prob_env() -> f32 {
    static MAX_DROP: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *MAX_DROP.get_or_init(|| {
        std::env::var("SAGE_CUMQ_MAX_DROP_PROB")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map_or(0.65, |v| v.clamp(0.0, 1.0))
    })
}

/// Reads the `SAGE_CUMQ_PROBE_STEP` environment override once (default `2`; `0` disables the
/// one-shot lower-bucket timing probe when the 1-tier-down bucket has not been measured yet).
#[must_use]
pub fn cumq_probe_step_env() -> u64 {
    static PROBE_STEP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PROBE_STEP.get_or_init(|| {
        std::env::var("SAGE_CUMQ_PROBE_STEP")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(2)
    })
}

/// Equal confidence bins across `[0.0, 1.0]`.
const CONF_BINS: usize = 8;

/// Fast EMA weight for current-stretch per-depth conditional acceptance (tracks `<think>` -> code).
const FAST_ALPHA: f64 = 0.25;

/// Slow EMA weight for load-wide usual acceptance prior.
const USUAL_ALPHA: f64 = 1.0 / 32.0;

/// Calibration bin EMA weight (~256 samples full turnover across 8 bins).
const CALIB_ALPHA: f64 = 1.0 / 64.0;

/// Inline sample window for median step latency (immune to single-sample spikes).
const COST_SAMPLES: usize = 3;

/// Share of decode time dedicated to periodic wider-width / plain-reference looks (1%).
const LOOK_SHARE: f64 = 0.01;

/// Higher exploration share while in Plain (`k = 0`) fallback (4%) so single-stream decode
/// probes `k = 5` every ~15 steps instead of ~63 after a transient low-acceptance `<think>` stretch.
const LOOK_SHARE_PLAIN: f64 = 0.04;

/// Sampling regime for single-stream `DSpark` width selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "single-stream DSpark has exactly two execution graphs: greedy and stochastic"
)]
pub enum DsparkSamplingMode {
    /// Greedy decode (`temperature <= 1e-4`), supporting graphed `k in {0, 1, 2, 3, 5}`.
    Greedy,
    /// Probabilistic decode (`temperature > 1e-4`), supporting plain `k = 0` or fused `k = 5`.
    Stochastic,
}

/// Whether `DSpark`-5 GPU drafting is loaded and KV-synced for the current stream(s).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "DSpark GPU draft availability is a binary hardware/KV-sync state"
)]
pub enum DsparkAvailability {
    /// `DSpark`-5 is loaded and its sliding-window KV is synced.
    Ready,
    /// `DSpark`-5 is absent or its sliding-window KV is not synced.
    Unavailable,
}

/// Summary of an available CPU suffix / prompt-lookup match for controller competition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PldMatchHint {
    /// Matched suffix n-gram length (`3` or `4`).
    pub ngram_len: usize,
    /// Number of continuation draft tokens available (`1..=DSPARK_MAX_K`).
    pub draft_len: usize,
}

/// Summary of an available wide CPU Copy-Draft match (`k <= 31`) for single-stream greedy
/// progressive ladder escalation (`5 -> 15 -> 31`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyDraftHint {
    /// Matched suffix n-gram length (`3` or `4`).
    pub ngram_len: usize,
    /// Number of continuation draft tokens available (`1..=COPY_DRAFT_MAX_K`).
    pub draft_len: usize,
    /// `true` when sourced from an explicit request `prediction` payload; `false` for prompt ring.
    pub from_prediction: bool,
    /// `true` when `PredictionIndex`'s monotonic `pred_cursor` matched directly in `O(1)`.
    pub cursor_locked: bool,
}

/// Single-stream decode strategy chosen by [`DsparkController::choose_b1_strategy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "single-stream decode has exactly three execution paths: plain AR, DSpark GPU draft, or CPU PLD"
)]
pub enum B1DraftChoice {
    /// Plain `B = 1` autoregressive decode (`k = 0`).
    Plain,
    /// `DSpark`-5 GPU speculative draft + verify with width `k in {1, 2, 3, 5}`.
    Dspark {
        /// Number of GPU draft tokens to verify.
        k: usize,
    },
    /// Zero-GPU-cost CPU Prompt-Lookup / Copy-Draft + verify with width `k in {1, 2, 3, 5, 15, 31}`.
    Pld {
        /// Number of CPU suffix / copy draft tokens to verify.
        k: usize,
    },
}

/// Batched `B in 2..=8` decode strategy chosen by [`DsparkController::choose_batch_strategy`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "batched B=2..=8 decode has exactly three execution paths: plain AR, DSpark GPU draft, or CPU PLD"
)]
pub enum BatchDraftChoice {
    /// Plain batched autoregressive decode (`1` token per stream).
    Plain,
    /// Batched `DSpark`-5 GPU draft + confidence-scheduled varlen verify.
    Dspark,
    /// Zero-GPU-cost CPU PLD varlen verify (`verify_lens[s] = 1 + k_s`, `draft_us = 0`).
    Pld {
        /// Per-stream verify lengths (`1..=6`), summing to `<= total_budget`.
        verify_lens: Vec<usize>,
    },
}

/// Per-n-gram-length conditional acceptance tracker for CPU PLD (`3`-gram vs `4`-gram).
#[derive(Debug, Clone, Copy)]
struct PldBucket {
    fast_mean: [f64; DSPARK_MAX_K],
    fast_weight: [f64; DSPARK_MAX_K],
}

impl PldBucket {
    const fn new(priors: [f64; DSPARK_MAX_K]) -> Self {
        Self {
            fast_mean: priors,
            fast_weight: [0.0; DSPARK_MAX_K],
        }
    }

    fn observe(&mut self, verified_k: usize, n_accepted: usize) {
        let k = verified_k.min(DSPARK_MAX_K);
        let acc = n_accepted.min(k);
        let reached = (acc + 1).min(k);
        for d in 0..reached {
            let hit = if d < acc { 1.0 } else { 0.0 };
            let alpha = if self.fast_weight[d] < 4.0 {
                self.fast_weight[d] += 1.0;
                1.0 / self.fast_weight[d]
            } else {
                FAST_ALPHA
            };
            self.fast_mean[d] += alpha * (hit - self.fast_mean[d]);
        }
    }

    fn expected_committed_tokens(&self, k: usize) -> f64 {
        let mut expected = 1.0f64;
        let mut cum = 1.0f64;
        for &p in self.fast_mean.iter().take(k.min(DSPARK_MAX_K)) {
            cum *= p.clamp(0.0, 1.0);
            expected += cum;
        }
        expected
    }
}

/// Maximum batch size tracked by `DsparkController` for batched `B = 2..=256` competition.
const MAX_TRACKED_BATCH: usize = 256;

/// Whether a reached draft token at depth `d` was accepted or rejected by the target model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DraftOutcome {
    Rejected,
    Accepted,
}

impl DraftOutcome {
    #[inline]
    const fn as_f64(self) -> f64 {
        match self {
            Self::Accepted => 1.0,
            Self::Rejected => 0.0,
        }
    }
}

/// Narrow a calibrated `[0.0, 1.0]` probability from `f64` to `f32`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "calibrated probability is clamped to [0.0, 1.0], where f64 -> f32 only rounds mantissa bits"
)]
#[expect(
    clippy::as_conversions,
    reason = "clamped [0.0, 1.0] probability narrowing has no safe From impl in std"
)]
fn prob_f32(p: f64) -> f32 {
    p.clamp(0.0, 1.0) as f32
}

/// Map a finite clamped `[0.0, 1.0]` confidence to one of `CONF_BINS` equal bins.
#[inline]
fn conf_bin_index(conf: f32) -> usize {
    if !conf.is_finite() {
        return 0;
    }
    let clamped = conf.clamp(0.0, 1.0);
    // Avoid float->int cast: compare against exact dyadic bin edges `k / 8.0`.
    let mut bin = 0usize;
    for edge in [0.125f32, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875] {
        if clamped >= edge {
            bin += 1;
        }
    }
    bin
}

/// Huber-clamped two-sided Page-Hinkley / Welford drift detector on step durations.
#[derive(Debug, Clone, Copy, Default)]
struct DriftDetector {
    count: u64,
    mean: f64,
    m2: f64,
    ph_pos: f64,
    ph_neg: f64,
}

impl DriftDetector {
    /// Feed a new duration sample (microseconds). Returns `true` if a statistically significant
    /// regime shift occurred and the caller should reset its median window to the new regime.
    fn observe(&mut self, value: f64) -> bool {
        if !value.is_finite() || value <= 0.0 {
            return false;
        }
        if self.count < 2 {
            self.push_welford(value);
            return false;
        }
        let prev_mean = self.mean;
        let variance = (self.m2 / wide_f64(self.count - 1)).max(1.0);
        let sigma = variance.sqrt().max(prev_mean * 0.05).max(1.0);
        let z_raw = (value - prev_mean) / sigma;

        // Immediate downward reset on a genuine >2.5x cold-to-warm cliff.
        if value < prev_mean * 0.4 && z_raw < -3.0 {
            self.reset_to(value);
            return true;
        }

        let z = z_raw.clamp(-3.0, 3.0);
        self.ph_pos = (self.ph_pos + z - 0.5).max(0.0);
        self.ph_neg = (self.ph_neg - z - 0.5).max(0.0);
        if self.ph_pos >= 7.0 || self.ph_neg >= 4.0 {
            self.reset_to(value);
            return true;
        }
        // Huber-clamp single-sample outliers before updating Welford statistics so one
        // OS/UVA stall cannot inflate `sigma` and blind subsequent regime-cliff detection.
        self.push_welford(prev_mean + z * sigma);
        false
    }

    fn push_welford(&mut self, value: f64) {
        self.count = self.count.saturating_add(1);
        let delta = value - self.mean;
        self.mean += delta / wide_f64(self.count);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    fn reset_to(&mut self, value: f64) {
        self.count = 1;
        self.mean = value;
        self.m2 = 0.0;
        self.ph_pos = 0.0;
        self.ph_neg = 0.0;
    }
}

/// Inline 3-sample median duration tracker (zero heap allocations).
#[derive(Debug, Clone, Copy, Default)]
struct CostWindow {
    samples: [f64; COST_SAMPLES],
    len: usize,
    cursor: usize,
    drift: DriftDetector,
}

impl CostWindow {
    fn record(&mut self, us: f64) {
        if !us.is_finite() || us <= 0.0 {
            return;
        }
        if self.drift.observe(us) {
            self.samples[0] = us;
            self.len = 1;
            self.cursor = 1 % COST_SAMPLES;
            return;
        }
        if self.len < COST_SAMPLES {
            self.samples[self.len] = us;
            self.len += 1;
            self.cursor = self.len % COST_SAMPLES;
        } else {
            self.samples[self.cursor] = us;
            self.cursor = (self.cursor + 1) % COST_SAMPLES;
        }
    }

    #[must_use]
    fn median(&self) -> Option<f64> {
        match self.len {
            0 => None,
            1 => Some(self.samples[0]),
            2 => Some(self.samples[0].min(self.samples[1])),
            _ => {
                let mut v = self.samples;
                v.sort_by(f64::total_cmp);
                Some(v[1])
            }
        }
    }
}

/// Per-depth online monotonic confidence calibrator (`8` bins over `[0.0, 1.0]`).
#[derive(Debug, Clone, Copy)]
struct DepthCalibrator {
    bin_accepted: [f64; CONF_BINS],
    bin_reached: [f64; CONF_BINS],
    fast_mean: f64,
    usual_mean: f64,
    fast_weight: f64,
    usual_weight: f64,
}

impl DepthCalibrator {
    const fn new(prior: f64) -> Self {
        Self {
            bin_accepted: [0.0; CONF_BINS],
            bin_reached: [0.0; CONF_BINS],
            fast_mean: prior,
            usual_mean: prior,
            // 0.4-sample Bayesian prior pseudo-count: exact posterior mean over the first 4
            // samples so a single step-1 miss after boot never wipes `fast_mean` to 0.0.
            fast_weight: 0.4,
            usual_weight: 0.0,
        }
    }

    #[inline]
    fn bin_of(conf: f32) -> usize {
        conf_bin_index(conf)
    }

    fn observe(&mut self, raw_conf: f32, outcome: DraftOutcome) {
        let hit = outcome.as_f64();
        let b = Self::bin_of(raw_conf);
        self.bin_accepted[b] = self.bin_accepted[b] * (1.0 - CALIB_ALPHA) + hit * CALIB_ALPHA;
        self.bin_reached[b] = self.bin_reached[b] * (1.0 - CALIB_ALPHA) + CALIB_ALPHA;

        // Warm-up Bayesian posterior mean until EMA steady-state weight is reached.
        let alpha_fast = if self.fast_weight < 4.0 {
            self.fast_weight += 1.0;
            (1.0 / self.fast_weight).max(FAST_ALPHA)
        } else {
            FAST_ALPHA
        };
        self.fast_mean += alpha_fast * (hit - self.fast_mean);

        let alpha_usual = if self.usual_weight < 32.0 {
            self.usual_weight += 1.0;
            1.0 / self.usual_weight
        } else {
            USUAL_ALPHA
        };
        self.usual_mean += alpha_usual * (hit - self.usual_mean);
    }

    /// Update `fast_mean` and `usual_mean` from a batch aggregate hit rate `hit_rate in [0.0, 1.0]`
    /// without disturbing per-bin confidence-head calibration.
    fn observe_rate_only(&mut self, hit_rate: f64) {
        let hit = hit_rate.clamp(0.0, 1.0);
        let alpha_fast = if self.fast_weight < 4.0 {
            self.fast_weight += 1.0;
            (1.0 / self.fast_weight).max(FAST_ALPHA)
        } else {
            FAST_ALPHA
        };
        self.fast_mean += alpha_fast * (hit - self.fast_mean);

        let alpha_usual = if self.usual_weight < 32.0 {
            self.usual_weight += 1.0;
            1.0 / self.usual_weight
        } else {
            USUAL_ALPHA
        };
        self.usual_mean += alpha_usual * (hit - self.usual_mean);
    }

    /// Pool-adjacent-violators monotonic probability table across all 8 bins.
    ///
    /// Prior weight `PRIOR_W` blends empirical bin hits smoothly from each bin's midpoint
    /// so step 1 preserves raw confidence with zero cold-start distortion.
    fn monotonic_bin_probs(&self) -> [f64; CONF_BINS] {
        const PRIOR_W: f64 = CALIB_ALPHA * 4.0;
        let mut block_num = [0.0f64; CONF_BINS];
        let mut block_den = [0.0f64; CONF_BINS];
        let mut block_end = [0usize; CONF_BINS];
        let mut n_blocks = 0usize;

        for b in 0..CONF_BINS {
            let midpoint = (size_f64(b) + 0.5) / size_f64(CONF_BINS);
            let num = self.bin_accepted[b] + PRIOR_W * midpoint;
            let den = self.bin_reached[b] + PRIOR_W;
            block_num[n_blocks] = num;
            block_den[n_blocks] = den;
            block_end[n_blocks] = b;
            n_blocks += 1;

            // Merge backward whenever monotonicity is violated.
            while n_blocks >= 2 {
                let prev = n_blocks - 2;
                let curr = n_blocks - 1;
                if block_num[prev] * block_den[curr] > block_num[curr] * block_den[prev] {
                    block_num[prev] += block_num[curr];
                    block_den[prev] += block_den[curr];
                    block_end[prev] = block_end[curr];
                    n_blocks -= 1;
                } else {
                    break;
                }
            }
        }

        let mut probs = [0.0f64; CONF_BINS];
        let mut start = 0usize;
        for blk in 0..n_blocks {
            let p = (block_num[blk] / block_den[blk].max(1e-9)).clamp(0.0, 1.0);
            for slot in &mut probs[start..=block_end[blk]] {
                *slot = p;
            }
            start = block_end[blk] + 1;
        }
        probs
    }

    #[must_use]
    fn calibrate(&self, raw_conf: f32) -> f32 {
        if !raw_conf.is_finite() {
            return 0.0;
        }
        let clamped = raw_conf.clamp(0.0, 1.0);
        let b = Self::bin_of(clamped);
        let empirical_w = self.bin_reached[b];
        if empirical_w < 1e-6 {
            return clamped;
        }
        let mono = self.monotonic_bin_probs()[b];
        // Blend smoothly between exact raw_conf and monotonic bin probability by observed weight.
        let blend = (empirical_w / (empirical_w + CALIB_ALPHA * 4.0)).clamp(0.0, 1.0);
        let out = (1.0 - blend) * f64::from(clamped) + blend * mono;
        prob_f32(out)
    }
}

/// Adaptive `DSpark` (`K=11 -> K=0`) width controller, padded-graph DP cost pricer, CPU PLD
/// competitor & online confidence calibrator.
#[derive(Debug, Clone)]
pub struct DsparkController {
    /// Per-depth acceptance & confidence calibration for greedy decode (`depths 0..11`, short/B=1).
    depths_greedy: [DepthCalibrator; DSPARK_MAX_K],
    /// Per-depth acceptance & confidence calibration for stochastic decode (`depths 0..11`, short/B=1).
    depths_stoch: [DepthCalibrator; DSPARK_MAX_K],
    /// Wave 52A: Separate per-depth acceptance calibrators for long-context DP batches (`cb >= 1`,
    /// `>= 4K` context) so high-acceptance short-context `c64` (`cb = 0`, `E[5] ~ 4.9`) never
    /// poisons `ctx32k` (`cb = 2`, `E[3] ~ 2.8`) into Wide-DP4 `K=5`.
    dp_long_depths_greedy: [DepthCalibrator; DSPARK_MAX_K],
    /// Wave 52A: Separate stochastic long-context DP acceptance calibrators (`cb >= 1`).
    dp_long_depths_stoch: [DepthCalibrator; DSPARK_MAX_K],
    /// Cost windows indexed by width `k in 0..=11` (`0` = plain B=1 decode, `1..=11` = `DSpark` total).
    costs_us: [CostWindow; DSPARK_MAX_K + 1],
    /// CPU PLD per-n-gram conditional acceptance buckets (`[0]` = 3-gram, `[1]` = 4-gram).
    pld_buckets: [PldBucket; 2],
    /// CPU PLD B=1 verify-only step costs (`draft_us = 0`), indexed by `k in 0..=11`.
    pld_costs_us: [CostWindow; DSPARK_MAX_K + 1],
    /// Batched `DSpark` total step costs (`draft_us + verify_us`), indexed by `nb in 0..=256`.
    batch_dspark_costs_us: [CostWindow; MAX_TRACKED_BATCH + 1],
    /// Batched CPU PLD verify-only step costs (`draft_us = 0`), indexed by `nb in 0..=256`.
    batch_pld_costs_us: [CostWindow; MAX_TRACKED_BATCH + 1],
    /// Padded-graph DP verify/decode step costs (`[ctx_bucket 0..3][dp_bucket_idx 0..27]`).
    dp_step_bucket_us: [[CostWindow; DP_GRAPH_BUCKETS.len()]; 3],
    /// Padded-graph DP draft costs (`[dp_bucket_idx(local_draft_tokens) 0..27]`).
    dp_draft_bucket_us: [CostWindow; DP_GRAPH_BUCKETS.len()],
    /// Most recently selected DP adaptive `K` (anchor for 1.03x switching hysteresis).
    last_dp_k: usize,
    /// Most recently selected single-stream `B=1` `K` per sampling regime (`[0]` = greedy,
    /// `[1]` = stochastic), anchor for Wave 44A `1.06x` downward switching hysteresis.
    last_b1_k: [Option<usize>; 2],
    /// Total DP adaptive decision steps (drives 2% periodic exploration probes).
    dp_adaptive_steps: u64,
    /// Wave 52A: Per-context-bucket DP adaptive decision steps (`[cb 0..3]`) so early Narrow-TP4
    /// cliff probing fires on the first steps of `ctx32k` (`cb = 2`) even after `c1..c64` (`cb = 0`).
    dp_cb_steps: [u64; 3],
    /// Accumulated look budget (microseconds) funded by `LOOK_SHARE` of decode time.
    look_budget_us: f64,
    /// Rounds elapsed since the last plain `k = 0` reference observation.
    rounds_since_plain: u64,
    /// Total observed decode rounds.
    total_rounds: u64,
    /// Total rounds where controller selected narrower than max width.
    adapted_narrow_rounds: u64,
    /// Total B=1 rounds served by zero-GPU-cost CPU PLD.
    pld_rounds: u64,
    /// Total batched `B=2..=8` rounds served by zero-GPU-cost CPU PLD.
    pld_batch_rounds: u64,
    /// Current progressive Copy-Draft width ceiling (`5`, `15`, or `31`) for greedy `B=1`.
    copy_ladder_k: usize,
    /// Configured upper bound on Copy-Draft width (defaults to `COPY_DRAFT_MAX_K = 31`;
    /// values `<= COPY_LADDER_BASE_K` cleanly disable wide `k = 15 / 31` escalation).
    copy_max_k: usize,
    /// Measured B=1 verify costs for wide Copy-Draft widths (`[0]` = `k=15`, `[1]` = `k=31`).
    copy_wide_costs_us: [CostWindow; 2],
    /// Total B=1 rounds served by wide Copy-Draft verify (`k > COPY_LADDER_BASE_K`).
    copy_wide_rounds: u64,
    /// Wave 69A: Explicit per-GPU single-wave strip-attention ceiling (`0` = defer to
    /// [`dp_single_wave_max_b_env`], default `2048`).
    dp_single_wave_limit: usize,
}

impl Default for DsparkController {
    fn default() -> Self {
        Self::new()
    }
}

impl DsparkController {
    const EMPTY_COST: CostWindow = CostWindow {
        samples: [0.0; COST_SAMPLES],
        len: 0,
        cursor: 0,
        drift: DriftDetector {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            ph_pos: 0.0,
            ph_neg: 0.0,
        },
    };

    /// Initial per-depth acceptance priors (`0..11`): optimistic for native `0..5`, conservative
    /// for extrapolated depths `5..7` (`0.55, 0.45`) and `7..11` (`0.42, 0.36, 0.30, 0.25`) so
    /// low-acceptance prose never wastes cycles on `K=7/9/11`, while high-acceptance coding probes
    /// and escalates to `K=9/11` when empirical `E[tok]/us` strictly beats `K=7`.
    const INITIAL_DEPTHS: [DepthCalibrator; DSPARK_MAX_K] = [
        DepthCalibrator::new(0.85),
        DepthCalibrator::new(0.80),
        DepthCalibrator::new(0.75),
        DepthCalibrator::new(0.70),
        DepthCalibrator::new(0.65),
        DepthCalibrator::new(0.55),
        DepthCalibrator::new(0.45),
        DepthCalibrator::new(0.42),
        DepthCalibrator::new(0.36),
        DepthCalibrator::new(0.30),
        DepthCalibrator::new(0.25),
    ];

    /// Create a fresh controller with optimistic `DSpark` (`0..5`) + conservative `K=7/9/11`
    /// (`5..11`) & PLD priors so cold-start begins safely at `k = 5`, lets 4-gram PLD compete
    /// immediately on repeated spans, and adapts cleanly across `K in {0, 1, 2, 3, 5, 7, 9, 11}`
    /// once empirical acceptance and step costs arrive.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            depths_greedy: Self::INITIAL_DEPTHS,
            depths_stoch: Self::INITIAL_DEPTHS,
            dp_long_depths_greedy: Self::INITIAL_DEPTHS,
            dp_long_depths_stoch: Self::INITIAL_DEPTHS,
            costs_us: [Self::EMPTY_COST; DSPARK_MAX_K + 1],
            pld_buckets: [
                // 3-gram fallback prior (conservative until proven)
                PldBucket::new([
                    0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15,
                ]),
                // 4-gram match prior (strong signal on repeated code/JSON/edit spans)
                PldBucket::new([
                    0.82, 0.78, 0.74, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35,
                ]),
            ],
            pld_costs_us: [Self::EMPTY_COST; DSPARK_MAX_K + 1],
            batch_dspark_costs_us: [Self::EMPTY_COST; MAX_TRACKED_BATCH + 1],
            batch_pld_costs_us: [Self::EMPTY_COST; MAX_TRACKED_BATCH + 1],
            dp_step_bucket_us: [[Self::EMPTY_COST; DP_GRAPH_BUCKETS.len()]; 3],
            dp_draft_bucket_us: [Self::EMPTY_COST; DP_GRAPH_BUCKETS.len()],
            last_dp_k: COPY_LADDER_BASE_K,
            last_b1_k: [None; 2],
            dp_adaptive_steps: 0,
            dp_cb_steps: [0; 3],
            look_budget_us: 0.0,
            rounds_since_plain: 0,
            total_rounds: 0,
            adapted_narrow_rounds: 0,
            pld_rounds: 0,
            pld_batch_rounds: 0,
            copy_ladder_k: COPY_LADDER_BASE_K,
            copy_max_k: COPY_DRAFT_MAX_K,
            copy_wide_costs_us: [Self::EMPTY_COST; 2],
            copy_wide_rounds: 0,
            dp_single_wave_limit: 0,
        }
    }

    /// Wave 69A: Configures the explicit per-GPU single-wave strip-attention ceiling
    /// (`0` defers to [`dp_single_wave_max_b_env`], default `2048`).
    #[inline]
    pub const fn set_dp_single_wave_limit(&mut self, limit: usize) {
        self.dp_single_wave_limit = limit;
    }

    /// Wave 69A: Returns the effective per-GPU single-wave strip-attention ceiling used to
    /// price the 1-wave -> 2-wave cliff in [`Self::estimated_dp_step_us`].
    #[inline]
    #[must_use]
    pub fn effective_dp_single_wave_limit(&self) -> usize {
        if self.dp_single_wave_limit > 0 {
            self.dp_single_wave_limit
        } else {
            dp_single_wave_max_b_env()
        }
    }

    #[inline]
    const fn depths_for(&self, is_stochastic: bool) -> &[DepthCalibrator; DSPARK_MAX_K] {
        if is_stochastic {
            &self.depths_stoch
        } else {
            &self.depths_greedy
        }
    }

    #[inline]
    const fn depths_for_mut(
        &mut self,
        is_stochastic: bool,
    ) -> &mut [DepthCalibrator; DSPARK_MAX_K] {
        if is_stochastic {
            &mut self.depths_stoch
        } else {
            &mut self.depths_greedy
        }
    }

    #[inline]
    const fn dp_depths_for(
        &self,
        cb: usize,
        is_stochastic: bool,
    ) -> &[DepthCalibrator; DSPARK_MAX_K] {
        if cb >= 1 {
            if is_stochastic {
                &self.dp_long_depths_stoch
            } else {
                &self.dp_long_depths_greedy
            }
        } else {
            self.depths_for(is_stochastic)
        }
    }

    #[inline]
    const fn dp_depths_for_mut(
        &mut self,
        cb: usize,
        is_stochastic: bool,
    ) -> &mut [DepthCalibrator; DSPARK_MAX_K] {
        if cb >= 1 {
            if is_stochastic {
                &mut self.dp_long_depths_stoch
            } else {
                &mut self.dp_long_depths_greedy
            }
        } else {
            self.depths_for_mut(is_stochastic)
        }
    }

    /// Context-bucketed expected committed tokens for DP-Attention adaptive `K` selection
    /// (`cb == 0` uses short/B=1 calibrators; `cb >= 1` uses isolated long-context calibrators).
    #[must_use]
    pub fn expected_committed_tokens_for_cb(
        &self,
        k: usize,
        ctx_bucket: usize,
        is_stochastic: bool,
    ) -> f64 {
        let mut prod = 1.0f64;
        let mut total = 1.0f64;
        for depth in self
            .dp_depths_for(ctx_bucket.min(2), is_stochastic)
            .iter()
            .take(k.min(DSPARK_MAX_K))
        {
            prod *= depth.fast_mean.clamp(0.0, 1.0);
            total += prod;
        }
        total
    }

    /// Overrides this controller's maximum Copy-Draft width (capped at `COPY_DRAFT_MAX_K = 31`).
    ///
    /// Passing `5` or `0` cleanly disables wide `k = 15 / 31` escalation and resets the ladder to `5`.
    pub fn set_copy_draft_max_k(&mut self, max_k: usize) {
        self.copy_max_k = max_k.min(COPY_DRAFT_MAX_K);
        if self.copy_max_k <= COPY_LADDER_BASE_K {
            self.copy_ladder_k = COPY_LADDER_BASE_K;
        } else if self.copy_ladder_k > self.copy_max_k {
            self.copy_ladder_k = self.copy_max_k;
        }
    }

    /// Effective maximum Copy-Draft width combining the per-controller cap and `SAGE_COPY_DRAFT_MAX_K`.
    #[inline]
    #[must_use]
    pub fn effective_copy_max_k(&self) -> usize {
        self.copy_max_k.min(copy_draft_max_k_env())
    }

    /// Current progressive Copy-Draft ladder ceiling (`5`, `15`, or `31`).
    #[inline]
    #[must_use]
    pub const fn copy_ladder_k(&self) -> usize {
        self.copy_ladder_k
    }

    /// Total B=1 rounds served by wide Copy-Draft verify (`k > 5`).
    #[inline]
    #[must_use]
    pub const fn copy_wide_rounds(&self) -> u64 {
        self.copy_wide_rounds
    }

    #[inline]
    const fn pld_bucket_idx(ngram_len: usize) -> usize {
        if ngram_len >= 4 { 1 } else { 0 }
    }

    /// Expected committed tokens (`1 + sum_{j=0..k-1} prod_{m=0..j} p_m`) for a CPU PLD match
    /// of n-gram length `ngram_len` (`3` or `4`) and verified draft width `k`.
    #[must_use]
    pub fn expected_pld_committed_tokens(&self, ngram_len: usize, k: usize) -> f64 {
        self.pld_buckets[Self::pld_bucket_idx(ngram_len)].expected_committed_tokens(k)
    }

    /// Estimated B=1 CPU PLD step duration in microseconds (`draft_us = 0`, verify-only).
    #[must_use]
    pub fn estimated_pld_cost_us(&self, k: usize) -> f64 {
        let k_clamped = k.min(DSPARK_MAX_K);
        if k_clamped == 0 {
            return self.estimated_cost_us(0);
        }
        if let Some(med) = self.pld_costs_us[k_clamped].median() {
            return med;
        }
        // Anchor relative to measured plain B=1 (verify B=2..8 is memory-BW bound, close to B=1).
        if let Some(c0) = self.costs_us[0].median() {
            let mult = match k_clamped {
                1 => 1.02,
                2 => 1.04,
                3 => 1.06,
                4 => 1.08,
                5 => 1.10,
                6 => 1.12,
                7 => 1.14,
                8 => 1.16,
                9 => 1.18,
                10 => 1.20,
                _ => 1.22,
            };
            return (c0 * mult).max(1.0);
        }
        // Or anchor relative to measured DSpark k=5 (subtracting ~1.8 ms GPU draft overhead).
        if let Some(c5) = self.costs_us[5].median() {
            let mult = match k_clamped {
                1 => 0.80,
                2 => 0.81,
                3 => 0.82,
                4 => 0.83,
                5 => 0.84,
                6 => 0.86,
                7 => 0.88,
                8 => 0.90,
                9 => 0.92,
                10 => 0.94,
                _ => 0.96,
            };
            return (c5 * mult).max(1.0);
        }
        match k_clamped {
            1 => 8_350.0,
            2 => 8_500.0,
            3 => 8_650.0,
            4 => 8_800.0,
            5 => 8_950.0,
            6 => 9_100.0,
            7 => 9_250.0,
            8 => 9_400.0,
            9 => 9_550.0,
            10 => 9_700.0,
            _ => 9_850.0,
        }
    }

    /// Estimated batched `B = 2..=8` `DSpark` step cost (`draft_us + verify_us`) in microseconds.
    #[must_use]
    pub fn estimated_batch_dspark_cost_us(&self, nb: usize) -> f64 {
        let b = nb.clamp(2, MAX_TRACKED_BATCH);
        if let Some(med) = self.batch_dspark_costs_us[b].median() {
            return med;
        }
        if let Some(pld_med) = self.batch_pld_costs_us[b].median() {
            return pld_med + 1_850.0;
        }
        // Conservative GB300 baseline: verify ~9.2 ms + 250 us/stream + ~1.85 ms batched draft.
        11_050.0 + 250.0 * size_f64(b)
    }

    /// Estimated batched `B = 2..=8` CPU PLD step cost (`draft_us = 0`, verify-only) in microseconds.
    #[must_use]
    pub fn estimated_batch_pld_cost_us(&self, nb: usize) -> f64 {
        let b = nb.clamp(2, MAX_TRACKED_BATCH);
        if let Some(med) = self.batch_pld_costs_us[b].median() {
            return med;
        }
        if let Some(dsp_med) = self.batch_dspark_costs_us[b].median() {
            return (dsp_med - 1_850.0).max(dsp_med * 0.78).max(1.0);
        }
        9_200.0 + 250.0 * size_f64(b)
    }

    /// Expected committed tokens (`1 + sum_{j=0..k-1} prod_{m=0..j} p_m`) at width `k`
    /// under the specified sampling regime's fast conditional acceptance means.
    #[must_use]
    pub fn expected_committed_tokens_for(&self, k: usize, is_stochastic: bool) -> f64 {
        let mut expected = 1.0f64;
        let mut cum = 1.0f64;
        for depth in self
            .depths_for(is_stochastic)
            .iter()
            .take(k.min(DSPARK_MAX_K))
        {
            cum *= depth.fast_mean.clamp(0.0, 1.0);
            expected += cum;
        }
        expected
    }

    /// Expected committed tokens (`1 + sum_{j=0..k-1} prod_{m=0..j} p_m`) at width `k`
    /// under the current stretch's greedy fast conditional acceptance means.
    #[must_use]
    pub fn expected_committed_tokens(&self, k: usize) -> f64 {
        self.expected_committed_tokens_for(k, false)
    }

    /// Estimated step duration (microseconds) for width `k` from measured medians, falling back
    /// to a conservative cost model (plain B=1 ≈ 8.2 ms, `DSpark` draft ≈ 1.8 ms + verify)
    /// when a width has not yet been directly measured.
    #[must_use]
    pub fn estimated_cost_us(&self, k: usize) -> f64 {
        let k_clamped = k.min(DSPARK_MAX_K);
        if let Some(med) = self.costs_us[k_clamped].median() {
            return med;
        }
        // Anchor fallback relative to measured k=5 or k=0 if available.
        // Wave 37C (`R38 Sieve` tune): reflect true OOD `k=7` 2x extra Markov draft + B=8 verify cost
        // (`~+15%` over `k=5`) so `K=7` never fires prematurely on low-acceptance `T=1.0` prose!
        if let Some(c5) = self.costs_us[5].median() {
            return match k_clamped {
                0 => (c5 * 0.78).max(1.0),
                1 => (c5 * 0.90).max(1.0),
                2 => (c5 * 0.93).max(1.0),
                3 => (c5 * 0.96).max(1.0),
                4 => (c5 * 0.98).max(1.0),
                5 => c5,
                6 => (c5 * 1.08).max(1.0),
                7 => (c5 * 1.15).max(1.0),
                8 => (c5 * 1.22).max(1.0),
                9 => (c5 * 1.28).max(1.0),
                10 => (c5 * 1.34).max(1.0),
                _ => (c5 * 1.40).max(1.0),
            };
        }
        if let Some(c0) = self.costs_us[0].median() {
            return match k_clamped {
                0 => c0,
                1 => c0 * 1.15,
                2 => c0 * 1.19,
                3 => c0 * 1.23,
                4 => c0 * 1.26,
                5 => c0 * 1.28,
                6 => c0 * 1.31,
                7 => c0 * 1.34,
                8 => c0 * 1.50,
                9 => c0 * 1.58,
                10 => c0 * 1.66,
                _ => c0 * 1.74,
            };
        }
        match k_clamped {
            0 => 8_200.0,
            1 => 9_400.0,
            2 => 9_800.0,
            3 => 10_100.0,
            4 => 10_300.0,
            5 => 10_500.0,
            6 => 10_750.0,
            7 => 11_000.0,
            8 => 12_300.0,
            9 => 12_950.0,
            10 => 13_600.0,
            _ => 14_250.0,
        }
    }

    /// Record an empirical padded-graph DP-Attention verify/decode step duration (microseconds)
    /// for `(padded_local_b, ctx_bucket)`.
    pub fn observe_dp_step_bucket(&mut self, padded_local_b: usize, ctx_bucket: usize, us: f64) {
        let cb = ctx_bucket.min(2);
        let b_idx = dp_bucket_idx(padded_local_b);
        self.dp_step_bucket_us[cb][b_idx].record(us);
    }

    /// Record an empirical DP-Attention batched `DSpark` draft duration (microseconds)
    /// for `local_draft_tokens` (`max_rank_cnt * k`).
    pub fn observe_dp_draft_bucket(&mut self, local_draft_tokens: usize, us: f64) {
        let b_idx = dp_bucket_idx(local_draft_tokens);
        self.dp_draft_bucket_us[b_idx].record(us);
    }

    /// Record unbiased per-stream `(k_drafted_s, n_accepted_s)` counts from one DP-Attention
    /// speculative batch step into the specific `ctx_bucket` calibrator (`cb == 0` vs `cb >= 1`),
    /// preventing short-context `c64` acceptance from poisoning `ctx32k`/`ctx128k` depth selection.
    pub fn observe_dp_batch_acceptance_varlen_cb(
        &mut self,
        stream_outcomes: &[(usize, usize)],
        ctx_bucket: usize,
        is_stochastic: bool,
    ) {
        if stream_outcomes.is_empty() {
            return;
        }
        let mut reached = [0usize; DSPARK_MAX_K];
        let mut accepted = [0usize; DSPARK_MAX_K];
        let mut max_k = 0usize;
        for &(k_raw, n_acc_raw) in stream_outcomes {
            let k = k_raw.min(DSPARK_MAX_K);
            if k == 0 {
                continue;
            }
            max_k = max_k.max(k);
            let acc = n_acc_raw.min(k);
            let lim = (acc + 1).min(k);
            for d in 0..lim {
                reached[d] += 1;
                if d < acc {
                    accepted[d] += 1;
                }
            }
        }
        let depths = self.dp_depths_for_mut(ctx_bucket.min(2), is_stochastic);
        for d in 0..max_k {
            if reached[d] > 0 {
                let rate = size_f64(accepted[d]) / size_f64(reached[d]);
                depths[d].observe_rate_only(rate);
            }
        }
    }

    /// Record unbiased per-stream `(k_drafted_s, n_accepted_s)` counts from one DP-Attention
    /// speculative batch step (updates short-context `cb = 0` calibrator).
    pub fn observe_dp_batch_acceptance_varlen(
        &mut self,
        stream_outcomes: &[(usize, usize)],
        is_stochastic: bool,
    ) {
        self.observe_dp_batch_acceptance_varlen_cb(stream_outcomes, 0, is_stochastic);
    }

    /// Record empirical per-stream accepted counts from one DP-Attention speculative batch step,
    /// updating both short-context and long-context calibrators for legacy non-bucketed callers.
    pub fn observe_dp_batch_acceptance(
        &mut self,
        k_drafted: usize,
        accepted_per_stream: &[usize],
        is_stochastic: bool,
    ) {
        let k = k_drafted.min(DSPARK_MAX_K);
        if k == 0 || accepted_per_stream.is_empty() {
            return;
        }
        let mut reached = [0usize; DSPARK_MAX_K];
        let mut accepted = [0usize; DSPARK_MAX_K];
        for &n_acc_raw in accepted_per_stream {
            let acc = n_acc_raw.min(k);
            let lim = (acc + 1).min(k);
            for d in 0..lim {
                reached[d] += 1;
                if d < acc {
                    accepted[d] += 1;
                }
            }
        }
        for target_cb in [0usize, 1usize] {
            let depths = self.dp_depths_for_mut(target_cb, is_stochastic);
            for d in 0..k {
                if reached[d] > 0 {
                    let rate = size_f64(accepted[d]) / size_f64(reached[d]);
                    depths[d].observe_rate_only(rate);
                }
            }
        }
    }

    /// Estimated DP-Attention padded-graph verify/decode step duration (microseconds) for
    /// `(padded_local_b, ctx_bucket)`, using measured 3-sample medians with a realistic SM120
    /// analytical fallback (flat memory-BW floor up to `local_b <= 16`, linear compute slope
    /// above `16`, plus context-length MLA/Indexer term).
    #[must_use]
    pub fn estimated_dp_step_us(
        &self,
        padded_local_b: usize,
        ctx_bucket: usize,
        ep_n: usize,
    ) -> f64 {
        let cb = ctx_bucket.min(2);
        let b_idx = dp_bucket_idx(padded_local_b);
        if let Some(med) = self.dp_step_bucket_us[cb][b_idx].median() {
            return med;
        }
        // Wave 46C: Narrow-TP4 (`b_global <= 64`: 80 PCIe ARs + 4x TP MLA) vs Wide-DP4
        // (`b_global > 64`: 160 PCIe AG+RS + 1x DP MLA) regime cliff on multi-GPU (`ep_n >= 2`).
        // Short context (`cb = 0`) has negligible MLA KV cost so `wide_cliff = 0` preserves
        // `c16/c32/c64` cold-start & coding `K = 5/7`, while long context (`cb = 1, 2`) prices
        // the real 4x MLA KV bandwidth drop (~10 ms scaled cliff on `ctx32k` at `b=64 -> b=96`).
        let is_wide_dp =
            |local_b: usize| -> bool { ep_n >= 2 && local_b.saturating_mul(ep_n) > 64 };
        let single_wave_limit = self.effective_dp_single_wave_limit();
        let analytic = |local_b: usize| -> f64 {
            let b = size_f64(local_b.max(1));
            let bw_floor = if ep_n <= 1 { 8_200.0 } else { 9_000.0 };
            let low_slope = 120.0 * b.min(16.0);
            // Wave 44A + 56A + 63B: Calibrated against live 4x RTX PRO 6000 Max-Q measurements
            // (`51.5 ms -> 57.8 ms` for `local_b 96 -> 128`, ~195 us/tok) for `b <= 128`, and
            // compute-saturated W4A4/MXFP4 TC slope (`55 + 30 = 85 us/tok`, matching `48 ms @ 256`
            // -> `110 ms @ 1024` = `81 us/tok` real slope) above `128` where expert weights are
            // fully amortized.
            let high_slope = 200.0 * (b - 16.0).clamp(0.0, 112.0) + 55.0 * (b - 128.0).max(0.0);
            let ctx_per_tok = match cb {
                0 => 30.0,
                1 => 120.0,
                _ => 350.0,
            };
            let wide_cliff = if is_wide_dp(local_b) {
                match cb {
                    0 => 0.0,
                    1 => 2_000.0,
                    _ => 4_500.0,
                }
            } else {
                0.0
            };
            // Wave 63B / 69A: Price the 1-wave -> 2-wave strip-attention cliff ONLY above the
            // active `single_wave_limit` (`attn_strip_cap`, default `2048`, or `SAGE_SINGLE_WAVE_MAX_B`),
            // so single-wave `local_b = 1536` (`C=1024 K=5`) and `2048` (`C=2048 K=3` / `C=4096 K=1`)
            // are never penalized by a phantom +16 ms 2-wave cliff.
            let two_wave_cliff = if ep_n >= 2 && local_b > single_wave_limit {
                16_000.0
            } else {
                0.0
            };
            bw_floor + low_slope + high_slope + ctx_per_tok * b + wide_cliff + two_wave_cliff
        };
        let raw_est = analytic(padded_local_b);
        // Wave 44A / Wave 46C: Anchor unmeasured buckets to the nearest measured bucket in the
        // same `ctx_bucket`, preferring the same Narrow-TP4 (`b_global <= 64`) vs Wide-DP4
        // (`b_global > 64`) regime before falling back across the regime cliff.
        let target_wide = is_wide_dp(padded_local_b);
        let mut nearest_same: Option<(usize, f64, usize)> = None;
        let mut nearest_any: Option<(usize, f64, usize)> = None;
        for (idx, &bucket) in DP_GRAPH_BUCKETS.iter().enumerate() {
            if let Some(med) = self.dp_step_bucket_us[cb][idx].median() {
                let dist = bucket.abs_diff(padded_local_b);
                if nearest_any.is_none_or(|(best_d, _, _)| dist < best_d) {
                    nearest_any = Some((dist, med, bucket));
                }
                if is_wide_dp(bucket) == target_wide
                    && nearest_same.is_none_or(|(best_d, _, _)| dist < best_d)
                {
                    nearest_same = Some((dist, med, bucket));
                }
            }
        }
        if let Some((_, ref_med, ref_bucket)) = nearest_same.or(nearest_any) {
            let scale = (ref_med / analytic(ref_bucket).max(1.0)).clamp(0.5, 2.5);
            return (raw_est * scale).max(1.0);
        }
        raw_est
    }

    /// Returns `true` when `(padded_local_b, ctx_bucket)` already has at least one empirical
    /// DP-Attention verify step duration sample.
    #[must_use]
    pub fn has_dp_step_bucket_sample(&self, padded_local_b: usize, ctx_bucket: usize) -> bool {
        let cb = ctx_bucket.min(2);
        let b_idx = dp_bucket_idx(padded_local_b);
        self.dp_step_bucket_us[cb][b_idx].median().is_some()
    }

    /// Returns the number of DP adaptive decision steps observed in `ctx_bucket` (`0..=2`).
    #[inline]
    #[must_use]
    pub const fn dp_cb_steps(&self, ctx_bucket: usize) -> u64 {
        let cb = if ctx_bucket > 2 { 2 } else { ctx_bucket };
        self.dp_cb_steps[cb]
    }

    /// Builds up to `max_tiers` lower [`DP_GRAPH_BUCKETS`] candidate targets
    /// `(bucket_b, step_time_ratio)` sorted descending below `cur_bucket` for Wave 63B `cum_q`
    /// speculative pruning, where `step_time_ratio = (target_verify_us + draft_us) / (cur_verify_us + draft_us)`.
    ///
    /// Uses live measured `dp_step_bucket_us` medians when available and calibrated analytical
    /// ratios from [`Self::estimated_dp_step_us`] otherwise.
    #[must_use]
    pub fn cumq_candidate_lower_buckets(
        &self,
        cur_bucket: usize,
        min_rank_tokens: usize,
        ctx_bucket: usize,
        ep_n: usize,
        draft_us: f64,
        max_tiers: usize,
    ) -> Vec<(usize, f32)> {
        if cur_bucket <= 1 || max_tiers == 0 {
            return Vec::new();
        }
        let cb = ctx_bucket.min(2);
        let cur_idx = dp_bucket_idx(cur_bucket);
        let cur_verify_us = self.estimated_dp_step_us(cur_bucket, cb, ep_n);
        let d_us = if draft_us.is_finite() && draft_us > 0.0 {
            draft_us
        } else {
            0.0
        };
        let cur_total_us = (cur_verify_us + d_us).max(1.0);

        let mut out = Vec::with_capacity(max_tiers);
        for step in 1..=max_tiers {
            if cur_idx < step {
                break;
            }
            let cand_b = DP_GRAPH_BUCKETS[cur_idx - step];
            if cand_b >= cur_bucket {
                continue;
            }
            if cand_b < min_rank_tokens {
                break;
            }
            let mut cand_verify_us = self.estimated_dp_step_us(cand_b, cb, ep_n);
            if !self.has_dp_step_bucket_sample(cand_b, cb) {
                // Conservative unmeasured heterogeneous `by_k` LM-head split margin (~400 us);
                // once `cand_b` is timed, the measured median already includes real `by_k` cost.
                cand_verify_us += 400.0;
            }
            let ratio_f64 = ((cand_verify_us + d_us) / cur_total_us).clamp(0.05, 1.0);
            if ratio_f64 < 0.999 {
                out.push((cand_b, prob_f32(ratio_f64)));
            }
        }
        out
    }

    /// Estimated DP-Attention batched `DSpark` draft duration (microseconds) for
    /// `local_draft_tokens = max_rank_cnt * k` and draft depth `k`.
    #[must_use]
    pub fn estimated_dp_draft_us(&self, local_draft_tokens: usize, k: usize, ep_n: usize) -> f64 {
        if k == 0 {
            return 0.0;
        }
        let b_idx = dp_bucket_idx(local_draft_tokens);
        if let Some(med) = self.dp_draft_bucket_us[b_idx].median() {
            return med;
        }
        let t = size_f64(local_draft_tokens.max(1));
        let base = if ep_n <= 1 { 1_000.0 } else { 1_050.0 };
        let seq_markov = 90.0 * size_f64(k);
        let tok_cost = 40.0 * t.min(16.0) + 22.0 * (t - 16.0).max(0.0);
        base + seq_markov + tok_cost
    }

    /// Padded-graph cost-priced adaptive `DSpark` `K` selector (`K in {0, 1, 2, 3, 5, 7, 9, 11}`
    /// for `C = 1`, capped at `DSPARK_MAX_DP_BATCH_K = 7` for `C >= 2`) for DP-Attention batches
    /// (`local-inference-lab/vllm` #748 & `B12X` inspired).
    ///
    /// Evaluates every legal candidate `k` by pricing its true padded CUDA Graph bucket
    /// `B_pad_v = dp_pad_local_b_shared(max_rank_cnt * (k + 1), local_cap)` plus batched draft
    /// overhead against `E[committed_tokens(k, is_stochastic)]`:
    /// - Returns `0` (plain decode) when high concurrency + compute-bound verify beats fixed `K`.
    /// - Caps `k <= 7` when `nb >= 2` and `k <= 5` when `nb > 512` so multi-stream buffers stay lean.
    /// - Applies 1.03x switching hysteresis and 2% periodic exploration probing (`k = 0` when
    ///   plain bucket is unmeasured, or wider legal `k` when narrowed).
    /// - Honors `SAGE_DSPARK_FIXED_K` (for A/B debugging) and `SAGE_DSPARK_MAX_K` (default `11`).
    #[expect(
        clippy::too_many_arguments,
        reason = "adaptive DP-Attention K selector needs batch, rank, capacity, context, sampling, and max-K bounds"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "two independent sampling flags (`is_stochastic`, `has_top_p`) govern exactness and calibration regime"
    )]
    #[must_use]
    pub fn choose_dp_adaptive_dspark_k(
        &mut self,
        nb: usize,
        max_rank_cnt: usize,
        ep_n: usize,
        local_cap: usize,
        scratch_max_batch: usize,
        ctx_bucket: usize,
        is_stochastic: bool,
        has_top_p: bool,
        max_k_allowed: usize,
    ) -> usize {
        self.choose_dp_adaptive_dspark_k_capped(
            nb,
            max_rank_cnt,
            ep_n,
            local_cap,
            scratch_max_batch,
            ctx_bucket,
            is_stochastic,
            has_top_p,
            max_k_allowed.min(dspark_max_k_env()),
        )
    }

    /// Core DP-Attention adaptive `DSpark` `K` selector with explicit `max_k_allowed` ceiling
    /// (used by [`Self::choose_dp_adaptive_dspark_k`] and deterministic unit tests).
    #[expect(
        clippy::too_many_arguments,
        reason = "adaptive DP-Attention K selector needs batch, rank, capacity, context, sampling, and max-K bounds"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "two independent sampling flags (`is_stochastic`, `has_top_p`) govern exactness and calibration regime"
    )]
    #[must_use]
    pub fn choose_dp_adaptive_dspark_k_capped(
        &mut self,
        nb: usize,
        max_rank_cnt: usize,
        ep_n: usize,
        local_cap: usize,
        scratch_max_batch: usize,
        ctx_bucket: usize,
        is_stochastic: bool,
        has_top_p: bool,
        max_k_allowed: usize,
    ) -> usize {
        let cb = ctx_bucket.min(2);
        let eff_max_k = max_k_allowed.min(DSPARK_MAX_K);
        if nb == 0 || max_rank_cnt == 0 || eff_max_k == 0 {
            self.last_dp_k = 0;
            return 0;
        }

        let is_legal = |k: usize| -> bool {
            if k == 0 {
                return true;
            }
            if k > eff_max_k {
                return false;
            }
            if nb >= 2 && k > DSPARK_MAX_DP_BATCH_K {
                return false;
            }
            if nb > 512 && k > COPY_LADDER_BASE_K {
                return false;
            }
            nb.saturating_mul(k + 1) <= scratch_max_batch
                && max_rank_cnt.saturating_mul(k + 1) <= local_cap
        };

        if let Some(fixed_k) = dspark_fixed_k_env() {
            let k = if is_legal(fixed_k) {
                fixed_k
            } else {
                GREEDY_WIDTHS
                    .iter()
                    .copied()
                    .filter(|&c| c <= fixed_k && is_legal(c))
                    .max()
                    .unwrap_or(0)
            };
            self.last_dp_k = k;
            return k;
        }

        const CANDIDATES: [usize; GREEDY_WIDTHS.len()] = GREEDY_WIDTHS;
        let mut best_k = 0usize;
        let mut best_tps = -1.0f64;
        let mut last_k_tps: Option<f64> = None;
        let mut max_legal_k = 0usize;

        for &k in &CANDIDATES {
            if !is_legal(k) {
                continue;
            }
            max_legal_k = max_legal_k.max(k);
            let raw_local_v = max_rank_cnt.saturating_mul(k + 1);
            let b_pad_v = dp_pad_local_b_shared(raw_local_v, local_cap);
            let verify_us = self.estimated_dp_step_us(b_pad_v, cb, ep_n)
                + if k > 0 && is_stochastic && has_top_p {
                    // Wave 36B/56A zero-gather sharded top-p 2-level histogram delta over K=0
                    // (~180 us base + ~3 us/stream across 64-stream parallel SM chunks).
                    180.0 + 3.0 * size_f64(nb)
                } else {
                    0.0
                };
            let draft_us = if k == 0 {
                0.0
            } else {
                // Wave 58C + Wave 60A: `DSpark` executes `block = dspark_dp_block_for_k(nb, k)`
                // (`1` for `K = 1` and `3` for `K = 2..=3` at `nb > trunc_threshold`, else `5` for
                // `k <= 5`, `7` for `k <= 7`, `9` for `k <= 9`, `11` for `k <= 11`) and
                // `observe_dp_draft_bucket` records at `max_rank_cnt * block`. Price `k` using its
                // true measured `block` bucket when observed (falling back to the legacy
                // `max_rank_cnt * k` bucket if pre-populated by tests, else analytic `block` cost)!
                let draft_block = dspark_dp_block_for_k(nb, k);
                let block_toks = max_rank_cnt.saturating_mul(draft_block);
                let k_toks = max_rank_cnt.saturating_mul(k);
                if let Some(med) = self.dp_draft_bucket_us[dp_bucket_idx(block_toks)].median() {
                    med
                } else if let Some(med) = self.dp_draft_bucket_us[dp_bucket_idx(k_toks)].median() {
                    med
                } else {
                    self.estimated_dp_draft_us(block_toks, k, ep_n)
                }
            };
            let exp_tok = self.expected_committed_tokens_for_cb(k, cb, is_stochastic);
            let tps = exp_tok / (verify_us + draft_us).max(1.0);
            if k == self.last_dp_k {
                last_k_tps = Some(tps);
            }
            if tps > best_tps || ((tps - best_tps).abs() <= 1e-12 && k > best_k) {
                best_tps = tps;
                best_k = k;
            }
        }

        let mut chosen_k = best_k;
        if let Some(prev_tps) = last_k_tps
            && best_k != self.last_dp_k
            && best_tps < prev_tps * 1.03
        {
            chosen_k = self.last_dp_k;
        }

        // Periodic exploration probe: every 50 steps when actively speculating, or faster recovery
        // (every 12 greedy / 25 stochastic steps) probing `max_legal_k.min(5)` when stuck at `K = 0`
        // so a prior low-acceptance workload never traps a subsequent high-acceptance batch at `K = 0`.
        // Wave 52A: Track per-context-bucket `dp_cb_steps[cb]` so `early_narrow_probe` fires on
        // step 2 of `ctx32k` (`cb = 2`) even when `c1..c64` (`cb = 0`) ran hundreds of steps earlier!
        self.dp_adaptive_steps = self.dp_adaptive_steps.saturating_add(1);
        self.dp_cb_steps[cb] = self.dp_cb_steps[cb].saturating_add(1);
        let cb_steps = self.dp_cb_steps[cb];
        let exp5_cb = self.expected_committed_tokens_for_cb(COPY_LADDER_BASE_K, cb, is_stochastic);
        let probe_period = if chosen_k == 0 {
            if nb > 1024 {
                100
            } else if is_stochastic {
                25
            } else {
                12
            }
        } else if chosen_k == COPY_LADDER_BASE_K && chosen_k < max_legal_k && exp5_cb >= 4.0 {
            12
        } else {
            50
        };
        let early_k7_probe = chosen_k == COPY_LADDER_BASE_K
            && chosen_k < max_legal_k
            && cb_steps == 4
            && exp5_cb >= 4.0;
        if early_k7_probe
            && let Some(wider_k) = CANDIDATES
                .iter()
                .copied()
                .find(|&c| c > chosen_k && is_legal(c))
        {
            return wider_k;
        }
        let early_narrow_probe = ep_n >= 2
            && cb >= 1
            && chosen_k > 0
            && (cb_steps == 2 || cb_steps == 4 || cb_steps.is_multiple_of(probe_period));
        if early_narrow_probe {
            let chosen_pad =
                dp_pad_local_b_shared(max_rank_cnt.saturating_mul(chosen_k + 1), local_cap);
            if chosen_pad.saturating_mul(ep_n) > 64
                && let Some(k_narrow) = CANDIDATES.iter().copied().rev().find(|&c| {
                    c >= 2
                        && c < chosen_k
                        && is_legal(c)
                        && dp_pad_local_b_shared(max_rank_cnt.saturating_mul(c + 1), local_cap)
                            .saturating_mul(ep_n)
                            <= 64
                })
            {
                let b_pad_n =
                    dp_pad_local_b_shared(max_rank_cnt.saturating_mul(k_narrow + 1), local_cap);
                if self.dp_step_bucket_us[cb][dp_bucket_idx(b_pad_n)]
                    .median()
                    .is_none()
                {
                    return k_narrow;
                }
            }
        }
        // Wave 63B / 69A: Whenever a high-concurrency DP batch (`max_pad > 1024`) has already
        // measured its current choice (`chosen_pad`) but has NEVER measured the lower anchor
        // bucket `k_1w` (`<= single_wave_limit` if crossing into 2-wave, else `<= 1024` so e.g.
        // C=1024 measures BOTH `K=5 (1536)` on step 1 and `K=3 (1024)` on step 2), probe `k_1w`
        // ONCE immediately so the controller chooses empirically from real silicon timings!
        if ep_n >= 2 && max_legal_k > 0 {
            let max_pad =
                dp_pad_local_b_shared(max_rank_cnt.saturating_mul(max_legal_k + 1), local_cap);
            let chosen_pad =
                dp_pad_local_b_shared(max_rank_cnt.saturating_mul(chosen_k + 1), local_cap);
            let single_wave_limit = self.effective_dp_single_wave_limit();
            let probe_cap = if single_wave_limit < max_pad {
                single_wave_limit
            } else {
                1024
            };
            let upper_measured = (chosen_k > 0
                && self.dp_step_bucket_us[cb][dp_bucket_idx(chosen_pad)]
                    .median()
                    .is_some())
                || self.dp_step_bucket_us[cb][dp_bucket_idx(max_pad)]
                    .median()
                    .is_some();
            if max_pad > probe_cap
                && upper_measured
                && let Some(k_1w) = CANDIDATES.iter().copied().rev().find(|&c| {
                    c >= 1
                        && is_legal(c)
                        && dp_pad_local_b_shared(max_rank_cnt.saturating_mul(c + 1), local_cap)
                            <= probe_cap
                })
            {
                let b_pad_1w =
                    dp_pad_local_b_shared(max_rank_cnt.saturating_mul(k_1w + 1), local_cap);
                if k_1w != chosen_k
                    && self.dp_step_bucket_us[cb][dp_bucket_idx(b_pad_1w)]
                        .median()
                        .is_none()
                {
                    return k_1w;
                }
            }
        }
        // Wave 56A / 58A: On cold start for high-concurrency batches (`C = 257..=1024`, e.g.
        // `C = 512` or `1024` stochastic), probe the largest legal `K <= 5` bucket (`K = 5` at
        // `C = 1024` under Wave 58A `local_cap = 2048, scratch_max_batch = 8192` -> `local_b = 1536`,
        // or `K = 3` under legacy `1024 / 4096`) once while it is unmeasured so the controller
        // measures real GPU step time and full-depth acceptance instead of locking to `K = 0`.
        if nb > 256 && max_legal_k > 0 {
            let probe_k = CANDIDATES
                .iter()
                .copied()
                .rev()
                .find(|&c| c <= COPY_LADDER_BASE_K && is_legal(c))
                .unwrap_or(max_legal_k);
            if chosen_k == 0 || (cb_steps == 1 && chosen_k < probe_k) {
                let b_pad_probe =
                    dp_pad_local_b_shared(max_rank_cnt.saturating_mul(probe_k + 1), local_cap);
                if self.dp_step_bucket_us[cb][dp_bucket_idx(b_pad_probe)]
                    .median()
                    .is_none()
                {
                    return probe_k;
                }
            }
        }
        if self.dp_adaptive_steps.is_multiple_of(probe_period) {
            let b_pad_0 = dp_pad_local_b_shared(max_rank_cnt, local_cap);
            let b0_unmeasured = self.dp_step_bucket_us[cb][dp_bucket_idx(b_pad_0)]
                .median()
                .is_none();
            if chosen_k > 0 && b0_unmeasured {
                return 0;
            }
            if chosen_k == 0 && max_legal_k > 0 {
                let probe_k = CANDIDATES
                    .iter()
                    .copied()
                    .rev()
                    .find(|&c| c <= COPY_LADDER_BASE_K && is_legal(c))
                    .unwrap_or(max_legal_k);
                return probe_k;
            }
            if chosen_k < max_legal_k
                && let Some(wider_k) = CANDIDATES
                    .iter()
                    .copied()
                    .find(|&c| c > chosen_k && is_legal(c))
            {
                return wider_k;
            }
        }

        self.last_dp_k = chosen_k;
        chosen_k
    }

    /// Choose the single-stream draft width `k` (`0` = plain B=1 decode, or `1/2/3/5/7/9/11` `DSpark`)
    /// maximizing committed tokens per second, subject to `max_extra` (remaining output/context
    /// budget), `SAGE_DSPARK_MAX_K` (default `7`, opt-in up to `11`), and the 1% exploration budget.
    #[must_use]
    pub fn choose_b1_width(&mut self, mode: DsparkSamplingMode, max_extra: usize) -> usize {
        self.choose_b1_width_capped(mode, max_extra, dspark_max_k_env())
    }

    /// Core single-stream draft width selector with explicit `max_k` ceiling (used by
    /// [`Self::choose_b1_width`] and deterministic unit tests).
    #[must_use]
    pub fn choose_b1_width_capped(
        &mut self,
        mode: DsparkSamplingMode,
        max_extra: usize,
        max_k: usize,
    ) -> usize {
        let eff_max = max_extra.min(max_k).min(DSPARK_MAX_K);
        if eff_max == 0 {
            return 0;
        }
        let is_stoch = mode == DsparkSamplingMode::Stochastic;
        let candidates: &[usize] = match mode {
            DsparkSamplingMode::Greedy => &GREEDY_WIDTHS,
            DsparkSamplingMode::Stochastic => &STOCHASTIC_WIDTHS,
        };
        if let Some(fixed_k) = dspark_fixed_k_env() {
            let k = candidates
                .iter()
                .copied()
                .filter(|&k| k <= fixed_k && k <= eff_max)
                .max()
                .unwrap_or(0);
            self.last_b1_k[usize::from(is_stoch)] = Some(k);
            return k;
        }
        // Wave 37C / Wave 42 progressive OOD gating:
        // - `k > 5` on stochastic streams requires strong native `E[5] >= 3.6` so low-acceptance
        //   `T=1.0` reasoning prose (`~2.5-2.9` tok/step) never wastes extra latency on `K=7`.
        // - `k > 7` (`K=9`) requires `E[7] >= 5.0` and `k > 9` (`K=11`) requires `E[9] >= 6.2`,
        //   so extended depths only engage on sustained high-acceptance stretches.
        let exp5 = self.expected_committed_tokens_for(COPY_LADDER_BASE_K, is_stoch);
        let exp7 = self.expected_committed_tokens_for(7, is_stoch);
        let exp9 = self.expected_committed_tokens_for(9, is_stoch);
        let allow_ood_k7 = !is_stoch || exp5 >= 3.6;
        let allow_ood_k9 = allow_ood_k7 && exp7 >= 5.0;
        let allow_ood_k11 = allow_ood_k9 && exp9 >= 6.2;
        let prev_k_opt = self.last_b1_k[usize::from(is_stoch)];
        let mut best_k = 0usize;
        let mut best_tps = -1.0f64;
        let mut last_k_tps: Option<f64> = None;
        for &k in candidates {
            if k > eff_max
                || (k > COPY_LADDER_BASE_K && !allow_ood_k7)
                || (k > 7 && !allow_ood_k9)
                || (k > 9 && !allow_ood_k11)
            {
                continue;
            }
            let tps = self.expected_committed_tokens_for(k, is_stoch)
                / self.estimated_cost_us(k).max(1.0);
            if prev_k_opt == Some(k) {
                last_k_tps = Some(tps);
            }
            if tps > best_tps || ((tps - best_tps).abs() <= 1e-12 && k > best_k) {
                best_tps = tps;
                best_k = k;
            }
        }

        // Wave 44A: Switching hysteresis for `C=1` (1.06x downward, 1.015x upward) so transient
        // 1-step acceptance/latency variance never thrashes `K=7 -> K=5 -> K=3 -> K=7`, while
        // genuine regime collapse or sustained high-acceptance escalation (`K=7 -> K=9 -> K=11`)
        // still transitions cleanly.
        if let Some(prev_k) = prev_k_opt
            && let Some(prev_tps) = last_k_tps
            && best_k != prev_k
        {
            let threshold = if best_k < prev_k { 1.06 } else { 1.015 };
            if best_tps < prev_tps * threshold {
                best_k = prev_k;
            }
        }

        // Exploration (1% look budget): progressively probe one rung wider when empirical
        // acceptance proves strong (`5 -> 7` at `E[5] >= 4.0`, `7 -> 9` at `E[7] >= 5.5`,
        // `9 -> 11` at `E[9] >= 6.8`), recovering to `k = 5` first when narrowed below `5`.
        let probe_cap = if best_k >= 9 && exp9 >= 6.8 {
            eff_max
        } else if best_k >= 7 && exp7 >= 5.5 {
            eff_max.min(9)
        } else if best_k >= COPY_LADDER_BASE_K && exp5 >= 4.0 {
            eff_max.min(7)
        } else {
            eff_max.min(COPY_LADDER_BASE_K)
        };
        let max_legal = candidates
            .iter()
            .copied()
            .filter(|&k| k <= probe_cap)
            .max()
            .unwrap_or(0);
        if best_k < max_legal {
            let max_probe_overhead = (self.estimated_cost_us(0).max(1_000.0) * 1.5).min(20_000.0);
            let probe_overhead = (self.estimated_cost_us(max_legal)
                - self.estimated_cost_us(best_k))
            .abs()
            .clamp(1_000.0, max_probe_overhead);
            if self.look_budget_us >= probe_overhead {
                self.look_budget_us -= probe_overhead;
                return max_legal;
            }
            self.adapted_narrow_rounds = self.adapted_narrow_rounds.saturating_add(1);
        }

        // Periodic plain-reference measurement when plain cost has never been measured yet
        // and we have accumulated enough look budget after steady-state warmup.
        if best_k > 0
            && self.costs_us[0].median().is_none()
            && self.rounds_since_plain >= 32
            && self.look_budget_us >= self.estimated_cost_us(0)
        {
            self.look_budget_us -= self.estimated_cost_us(0);
            return 0;
        }

        self.last_b1_k[usize::from(is_stoch)] = Some(best_k);
        best_k
    }

    /// Choose the single-stream decode strategy (`Plain`, `Dspark { k }`, or zero-GPU-cost `Pld { k }`)
    /// maximizing `E[committed_tokens] / step_us`.
    ///
    /// **Exactness invariant**: `Pld` is strictly greedy-only (`mode == DsparkSamplingMode::Greedy`),
    /// so stochastic streams never distort their target sampling distribution.
    #[must_use]
    pub fn choose_b1_strategy(
        &mut self,
        mode: DsparkSamplingMode,
        max_extra: usize,
        pld_match: Option<PldMatchHint>,
        dspark: DsparkAvailability,
    ) -> B1DraftChoice {
        let dspark_available = dspark == DsparkAvailability::Ready;
        if max_extra == 0 {
            return B1DraftChoice::Plain;
        }
        // Compute best non-PLD throughput baseline (DSpark + Plain when available, else Plain).
        let is_stoch = mode == DsparkSamplingMode::Stochastic;
        let eff_dspark_max = max_extra.min(dspark_max_k_env()).min(DSPARK_MAX_K);
        let mut best_non_pld_tps = 1.0 / self.estimated_cost_us(0).max(1.0);
        if dspark_available {
            let candidates: &[usize] = match mode {
                DsparkSamplingMode::Greedy => &GREEDY_WIDTHS,
                DsparkSamplingMode::Stochastic => &STOCHASTIC_WIDTHS,
            };
            for &k in candidates {
                if k > eff_dspark_max {
                    continue;
                }
                let tps = self.expected_committed_tokens_for(k, is_stoch)
                    / self.estimated_cost_us(k).max(1.0);
                if tps > best_non_pld_tps {
                    best_non_pld_tps = tps;
                }
            }
        }

        // Compete CPU PLD (greedy) or zero-bias SA-16 point-mass suffix draft (stochastic when
        // `sa16_enabled()`, verified with exact Leviathan/Chen point-mass residual masking!)
        // when a suffix match is available.
        let allow_pld = mode == DsparkSamplingMode::Greedy
            || (mode == DsparkSamplingMode::Stochastic && crate::suffix_draft::sa16_enabled());
        if allow_pld
            && let Some(hint) = pld_match
            && hint.draft_len > 0
        {
            let pld_cap = max_extra.min(hint.draft_len);
            let mut best_pld_k = 0usize;
            let mut best_pld_tps = -1.0f64;
            for &k in &GREEDY_WIDTHS {
                if k == 0 || k > pld_cap {
                    continue;
                }
                let tps = self.expected_pld_committed_tokens(hint.ngram_len, k)
                    / self.estimated_pld_cost_us(k).max(1.0);
                if tps > best_pld_tps || ((tps - best_pld_tps).abs() <= 1e-12 && k > best_pld_k) {
                    best_pld_tps = tps;
                    best_pld_k = k;
                }
            }
            if best_pld_k > 0 {
                if best_pld_tps > best_non_pld_tps {
                    return B1DraftChoice::Pld { k: best_pld_k };
                }
                // Periodic 1% look-budget re-probe so PLD recovers after a transient bad match.
                if self.look_budget_us >= 2_000.0 {
                    self.look_budget_us -= 2_000.0;
                    return B1DraftChoice::Pld { k: best_pld_k };
                }
            }
        }

        if dspark_available {
            let k = self.choose_b1_width(mode, max_extra);
            if k == 0 {
                B1DraftChoice::Plain
            } else {
                B1DraftChoice::Dspark { k }
            }
        } else {
            B1DraftChoice::Plain
        }
    }

    /// Choose the single-stream decode strategy with progressive Copy-Draft width ladder
    /// (`COPY_PLD_WIDTHS = [1, 2, 3, 5, 15, 31]`).
    ///
    /// - **Exactness invariant**: wide Copy-Draft and PLD are strictly greedy-only
    ///   (`mode == DsparkSamplingMode::Greedy`). Stochastic (`temperature > 1e-4`) streams
    ///   ignore `copy_hint` and `pld_match` completely.
    /// - **Conservative escalation**: starts at `k = 5`, escalates to `k = 15` (`B = 16` verify)
    ///   once the prior `k = 5` copy step accepted `>= 4/5` OR a cursor-locked `prediction` match
    ///   provides `>= 15` tokens, and escalates to `k = 31` (`B = 32` verify) once `k = 15`
    ///   accepted `>= 12/15`.
    /// - **Immediate fallback**: any wide step accepting `< 50%` (or any transition back to
    ///   DSpark/Plain when a match disappears) immediately steps the ladder back down to `k = 5`.
    #[must_use]
    pub fn choose_b1_strategy_with_copy(
        &mut self,
        mode: DsparkSamplingMode,
        max_extra: usize,
        pld_match: Option<PldMatchHint>,
        copy_hint: Option<CopyDraftHint>,
        dspark: DsparkAvailability,
    ) -> B1DraftChoice {
        if max_extra == 0 {
            return B1DraftChoice::Plain;
        }
        if mode != DsparkSamplingMode::Greedy {
            // Wave 37C: Wide greedy-only Copy-Draft (`k=15/31`) stays disabled on stochastic streams,
            // while zero-bias `SA-16` (`k <= DSPARK_MAX_K = 7`) competes when `sa16_enabled()` and
            // is verified via exact point-mass Leviathan/Chen rejection sampling (`draft_q_probs=1.0`,
            // `draft_local_logits=None`).
            let stoch_pld = if crate::suffix_draft::sa16_enabled() {
                pld_match.or_else(|| {
                    copy_hint.and_then(|c| {
                        (c.draft_len > 0).then_some(PldMatchHint {
                            ngram_len: c.ngram_len,
                            draft_len: c.draft_len.min(DSPARK_MAX_K),
                        })
                    })
                })
            } else {
                None
            };
            return self.choose_b1_strategy(mode, max_extra.min(DSPARK_MAX_K), stoch_pld, dspark);
        }

        let eff_max = self.effective_copy_max_k();
        if eff_max > COPY_LADDER_BASE_K
            && let Some(copy) = copy_hint
            && copy.draft_len > 0
        {
            let mut allowed_k = self.copy_ladder_k.min(eff_max);
            // Cursor-locked prediction match with >= 15 tokens immediately qualifies for k=15.
            if copy.from_prediction
                && copy.cursor_locked
                && copy.draft_len >= 15
                && allowed_k < 15
                && eff_max >= 15
            {
                allowed_k = 15;
            }
            // Prompt-ring wide copies require a clean 4-gram match.
            if !copy.from_prediction && copy.ngram_len < 4 {
                allowed_k = allowed_k.min(COPY_LADDER_BASE_K);
            }
            let cap = max_extra.min(copy.draft_len).min(allowed_k);
            let wide_k = COPY_PLD_WIDTHS
                .iter()
                .copied()
                .filter(|&w| w > DSPARK_MAX_K && w <= cap)
                .max();
            if let Some(k) = wide_k {
                return B1DraftChoice::Pld { k };
            }
        }

        let eff_pld = pld_match.or_else(|| {
            copy_hint.and_then(|c| {
                (c.draft_len > 0).then_some(PldMatchHint {
                    ngram_len: c.ngram_len,
                    draft_len: c.draft_len.min(COPY_LADDER_BASE_K),
                })
            })
        });
        self.choose_b1_strategy(mode, max_extra.min(DSPARK_MAX_K), eff_pld, dspark)
    }

    /// Choose the batched `B = 2..=8` decode strategy (`Pld`, `Dspark`, or `Plain`) maximizing
    /// aggregate `E[batch_committed_tokens] / step_us`.
    ///
    /// **Exactness invariant**: `Pld` is selected only when `all_greedy` is `true`.
    #[must_use]
    pub fn choose_batch_strategy(
        &self,
        batch_mode: DsparkSamplingMode,
        dspark: DsparkAvailability,
        max_extra: &[usize],
        pld_matches: &[Option<PldMatchHint>],
        total_budget: usize,
    ) -> BatchDraftChoice {
        let all_greedy = batch_mode == DsparkSamplingMode::Greedy;
        let dspark_available = dspark == DsparkAvailability::Ready;
        let nb = max_extra.len();
        if nb < 2 || pld_matches.len() != nb || total_budget < nb {
            return if dspark_available {
                BatchDraftChoice::Dspark
            } else {
                BatchDraftChoice::Plain
            };
        }

        let any_pld = all_greedy
            && pld_matches
                .iter()
                .enumerate()
                .any(|(i, m)| max_extra[i] > 0 && m.is_some_and(|h| h.draft_len > 0));
        if !any_pld {
            return if dspark_available {
                BatchDraftChoice::Dspark
            } else {
                BatchDraftChoice::Plain
            };
        }

        // 1. Allocate verify_lens for PLD by marginal expected accepted tokens.
        let extra_budget = total_budget.saturating_sub(nb);
        let mut pld_lens = vec![1usize; nb];
        let mut pld_cands: Vec<(f64, usize)> = Vec::with_capacity(nb * DSPARK_MAX_K);
        for (s_idx, m_opt) in pld_matches.iter().enumerate() {
            if let Some(hint) = *m_opt {
                let cap = max_extra[s_idx].min(hint.draft_len).min(DSPARK_MAX_K);
                let bucket = &self.pld_buckets[Self::pld_bucket_idx(hint.ngram_len)];
                let mut cum = 1.0f64;
                for &p in bucket.fast_mean.iter().take(cap) {
                    cum *= p.clamp(0.0, 1.0);
                    pld_cands.push((cum, s_idx));
                }
            }
        }
        pld_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut pld_expected = size_f64(nb);
        for (gain, s_idx) in pld_cands.into_iter().take(extra_budget) {
            pld_lens[s_idx] += 1;
            pld_expected += gain;
        }
        let pld_tps = pld_expected / self.estimated_batch_pld_cost_us(nb).max(1.0);

        // 2. Compare against plain AR (`nb` tokens at ~verify cost).
        let plain_cost = self.estimated_batch_pld_cost_us(nb).max(1.0);
        let plain_tps = size_f64(nb) / plain_cost;

        // 3. Compare against batched DSpark (when available).
        let dspark_tps = if dspark_available {
            let depths = self.depths_for(batch_mode == DsparkSamplingMode::Stochastic);
            let mut dsp_cands: Vec<f64> = Vec::with_capacity(nb * DSPARK_MAX_K);
            for &cap_raw in max_extra {
                let cap = cap_raw.min(DSPARK_MAX_K);
                let mut cum = 1.0f64;
                for depth in depths.iter().take(cap) {
                    cum *= depth.fast_mean.clamp(0.0, 1.0);
                    dsp_cands.push(cum);
                }
            }
            dsp_cands.sort_by(|a, b| b.total_cmp(a));
            let dsp_expected = size_f64(nb) + dsp_cands.into_iter().take(extra_budget).sum::<f64>();
            dsp_expected / self.estimated_batch_dspark_cost_us(nb).max(1.0)
        } else {
            -1.0
        };

        if pld_tps > dspark_tps && pld_tps > plain_tps {
            BatchDraftChoice::Pld {
                verify_lens: pld_lens,
            }
        } else if dspark_available && dspark_tps >= plain_tps {
            BatchDraftChoice::Dspark
        } else {
            BatchDraftChoice::Plain
        }
    }

    /// Record a completed B=1 CPU PLD or wide Copy-Draft step (`draft_us = 0`, verify-only `verify_us`).
    pub fn observe_pld_step(
        &mut self,
        ngram_len: usize,
        verified_k: usize,
        n_accepted: usize,
        verify_us: u64,
    ) {
        let k_wide = verified_k.min(COPY_DRAFT_MAX_K);
        let k_base = k_wide.min(DSPARK_MAX_K);
        let acc = n_accepted.min(k_wide);
        if verify_us > 0 {
            let us = wide_f64(verify_us);
            if k_wide <= DSPARK_MAX_K {
                self.pld_costs_us[k_wide].record(us);
            } else {
                let slot = usize::from(k_wide >= COPY_DRAFT_MAX_K);
                self.copy_wide_costs_us[slot].record(us);
            }
            self.look_budget_us = (self.look_budget_us + us * LOOK_SHARE).min(50_000.0);
        }
        self.total_rounds = self.total_rounds.saturating_add(1);
        self.rounds_since_plain = self.rounds_since_plain.saturating_add(1);
        self.pld_rounds = self.pld_rounds.saturating_add(1);
        if k_wide > DSPARK_MAX_K {
            self.copy_wide_rounds = self.copy_wide_rounds.saturating_add(1);
        }
        if k_base > 0 {
            self.pld_buckets[Self::pld_bucket_idx(ngram_len)].observe(k_base, acc.min(k_base));
        }

        // Progressive Copy-Draft width ladder update (`5 -> 15 -> 31`, immediate fallback on <50%).
        let eff_max = self.effective_copy_max_k();
        if eff_max <= COPY_LADDER_BASE_K {
            self.copy_ladder_k = COPY_LADDER_BASE_K;
        } else if k_wide >= 15 {
            if acc.saturating_mul(2) < k_wide {
                // Hit an edited hunk or divergence (<50% accepted): snap back to k=5 immediately.
                self.copy_ladder_k = COPY_LADDER_BASE_K;
            } else if k_wide < COPY_DRAFT_MAX_K && acc >= 12 {
                // Sustained high acceptance at k=15 (>= 12/15): escalate to k=31 (B=32 verify).
                self.copy_ladder_k = COPY_DRAFT_MAX_K.min(eff_max);
            } else if k_wide >= COPY_DRAFT_MAX_K {
                self.copy_ladder_k = COPY_DRAFT_MAX_K.min(eff_max);
            } else {
                self.copy_ladder_k = 15usize.min(eff_max);
            }
        } else if k_wide >= COPY_LADDER_BASE_K {
            if acc >= 4 {
                // Strong copy streak at k=5 (>= 4/5): escalate to k=15 (B=16 verify).
                self.copy_ladder_k = 15usize.min(eff_max);
            } else {
                self.copy_ladder_k = COPY_LADDER_BASE_K;
            }
        } else if k_wide > 0 && acc.saturating_mul(2) < k_wide {
            self.copy_ladder_k = COPY_LADDER_BASE_K;
        }
    }

    /// Record a completed batched `B = 2..=8` CPU PLD step (`draft_us = 0`, verify-only `verify_us`).
    ///
    /// Each entry in `outcomes` is `(ngram_len, verified_k, n_accepted)`.
    pub fn observe_pld_batch_step(
        &mut self,
        nb: usize,
        outcomes: &[(usize, usize, usize)],
        verify_us: u64,
    ) {
        if (2..=MAX_TRACKED_BATCH).contains(&nb) && verify_us > 0 {
            self.batch_pld_costs_us[nb].record(wide_f64(verify_us));
        }
        self.pld_batch_rounds = self.pld_batch_rounds.saturating_add(1);
        for &(ngram_len, verified_k, n_accepted) in outcomes {
            if verified_k > 0 {
                self.pld_buckets[Self::pld_bucket_idx(ngram_len)].observe(verified_k, n_accepted);
            }
        }
    }

    /// Record a completed batched `B = 2..=8` `DSpark` step total duration (`draft_us + verify_us`).
    pub fn observe_dspark_batch_cost(&mut self, nb: usize, total_us: u64) {
        if (2..=MAX_TRACKED_BATCH).contains(&nb) && total_us > 0 {
            self.batch_dspark_costs_us[nb].record(wide_f64(total_us));
        }
    }

    /// Total B=1 rounds served by CPU PLD.
    #[inline]
    #[must_use]
    pub const fn pld_rounds(&self) -> u64 {
        self.pld_rounds
    }

    /// Total batched `B = 2..=8` rounds served by CPU PLD.
    #[inline]
    #[must_use]
    pub const fn pld_batch_rounds(&self) -> u64 {
        self.pld_batch_rounds
    }

    /// Record a completed plain `k = 0` decode step duration (microseconds).
    pub fn observe_plain_step(&mut self, step_us: u64) {
        let us = wide_f64(step_us);
        self.costs_us[0].record(us);
        self.total_rounds = self.total_rounds.saturating_add(1);
        self.rounds_since_plain = 0;
        self.look_budget_us = (self.look_budget_us + us * LOOK_SHARE_PLAIN).min(50_000.0);
        self.copy_ladder_k = COPY_LADDER_BASE_K;
    }

    fn observe_depths_step(
        depths: &mut [DepthCalibrator; DSPARK_MAX_K],
        k: usize,
        acc: usize,
        raw_confs: [f32; DSPARK_MAX_K],
    ) {
        // Update conditional depth acceptance & confidence calibration for every *reached* depth:
        // depth `d` was reached iff all prior drafts `0..d` were accepted (`d <= acc`).
        let reached = (acc + 1).min(k);
        for (d, &raw_c) in raw_confs.iter().enumerate().take(reached) {
            let outcome = if d < acc {
                DraftOutcome::Accepted
            } else {
                DraftOutcome::Rejected
            };
            depths[d].observe(raw_c, outcome);
        }
        // Wave 26/32 fast regime recovery: when exiting a depressed/Plain stretch (`fast_mean < 0.70`)
        // and a single re-probe accepts `>= 2` draft tokens (profitable at `temp=1.0`), lift `fast_mean`
        // across the accepted prefix immediately so we don't require multiple Plain-mode probe cycles.
        if acc >= 2 && depths[0].fast_mean < 0.70 {
            for depth in depths.iter_mut().take(acc) {
                depth.fast_mean = depth.fast_mean.max(0.75);
            }
        }
    }

    /// Record a completed `DSpark` step for a specific sampling mode (`Greedy` or `Stochastic`),
    /// updating only that mode's per-depth calibrators.
    pub fn observe_dspark_step_mode(
        &mut self,
        mode: DsparkSamplingMode,
        verified_k: usize,
        n_accepted: usize,
        raw_confs: [f32; DSPARK_MAX_K],
        step_us: u64,
    ) {
        let k = verified_k.min(DSPARK_MAX_K);
        let acc = n_accepted.min(k);
        if step_us > 0 {
            let us = wide_f64(step_us);
            self.costs_us[k].record(us);
            // Wave 48A: When narrowed below base `K = 5`, fund faster recovery probes
            // (`10%` on 100% full-acceptance `acc == k`, `4%` otherwise) so a request starting
            // after a low-acceptance batch (e.g. `ctx128k` after `ctx32k`) escapes `K = 2/3`
            // within a few steps instead of staying trapped for hundreds of steps.
            let share = if k < COPY_LADDER_BASE_K {
                if acc == k { 0.10 } else { LOOK_SHARE_PLAIN }
            } else {
                LOOK_SHARE
            };
            self.look_budget_us = (self.look_budget_us + us * share).min(50_000.0);
        }
        self.total_rounds = self.total_rounds.saturating_add(1);
        self.rounds_since_plain = self.rounds_since_plain.saturating_add(1);
        self.copy_ladder_k = COPY_LADDER_BASE_K;
        Self::observe_depths_step(
            self.depths_for_mut(mode == DsparkSamplingMode::Stochastic),
            k,
            acc,
            raw_confs,
        );
    }

    /// Record a completed `DSpark` step (`verified_k` in `1..=7`, `n_accepted` in `0..=verified_k`,
    /// raw confidence scores `[f32; 7]`, total step duration). Updates both greedy and stochastic
    /// calibrators for backward compatibility with mode-agnostic callers.
    pub fn observe_dspark_step(
        &mut self,
        verified_k: usize,
        n_accepted: usize,
        raw_confs: [f32; DSPARK_MAX_K],
        step_us: u64,
    ) {
        let k = verified_k.min(DSPARK_MAX_K);
        let acc = n_accepted.min(k);
        if step_us > 0 {
            let us = wide_f64(step_us);
            self.costs_us[k].record(us);
            // Wave 48A: When narrowed below base `K = 5`, fund faster recovery probes
            // (`10%` on 100% full-acceptance `acc == k`, `4%` otherwise) so a request starting
            // after a low-acceptance batch (e.g. `ctx128k` after `ctx32k`) escapes `K = 2/3`
            // within a few steps instead of staying trapped for hundreds of steps.
            let share = if k < COPY_LADDER_BASE_K {
                if acc == k { 0.10 } else { LOOK_SHARE_PLAIN }
            } else {
                LOOK_SHARE
            };
            self.look_budget_us = (self.look_budget_us + us * share).min(50_000.0);
        }
        self.total_rounds = self.total_rounds.saturating_add(1);
        self.rounds_since_plain = self.rounds_since_plain.saturating_add(1);
        self.copy_ladder_k = COPY_LADDER_BASE_K;
        Self::observe_depths_step(&mut self.depths_greedy, k, acc, raw_confs);
        Self::observe_depths_step(&mut self.depths_stoch, k, acc, raw_confs);
    }

    /// Lifts depressed short-window acceptance estimates on the leading draft depths (`0..2`)
    /// when a fresh single-stream (`B=1`) request begins so a low-acceptance tail from a prior
    /// request cannot carry over into the new request.
    pub fn on_new_b1_request(&mut self) {
        for depth in &mut self.depths_greedy[..2] {
            depth.fast_mean = depth.fast_mean.max(0.65);
        }
        for depth in &mut self.depths_stoch[..2] {
            depth.fast_mean = depth.fast_mean.max(0.65);
        }
        self.last_b1_k = [None; 2];
        self.copy_ladder_k = COPY_LADDER_BASE_K;
    }

    /// Record one stream's outcome from a batched multi-stream `DSpark` verify step for a specific
    /// sampling regime (`is_stochastic`).
    pub fn observe_batch_stream_mode(
        &mut self,
        verified_k: usize,
        n_accepted: usize,
        raw_confs: [f32; DSPARK_MAX_K],
        is_stochastic: bool,
    ) {
        let k = verified_k.min(DSPARK_MAX_K);
        let acc = n_accepted.min(k);
        let reached = (acc + 1).min(k);
        let depths = self.depths_for_mut(is_stochastic);
        for (d, &raw_c) in raw_confs.iter().enumerate().take(reached) {
            let outcome = if d < acc {
                DraftOutcome::Accepted
            } else {
                DraftOutcome::Rejected
            };
            depths[d].observe(raw_c, outcome);
        }
    }

    /// Record one stream's outcome from a batched multi-stream `DSpark` verify step (updates
    /// confidence calibration without overwriting B=1 single-stream cost windows).
    pub fn observe_batch_stream(
        &mut self,
        verified_k: usize,
        n_accepted: usize,
        raw_confs: [f32; DSPARK_MAX_K],
    ) {
        self.observe_batch_stream_mode(verified_k, n_accepted, raw_confs, false);
        self.observe_batch_stream_mode(verified_k, n_accepted, raw_confs, true);
    }

    /// Calibrate a stream's `DSPARK_MAX_K` raw `DSpark` confidence probabilities using the learned
    /// monotonic per-depth calibration bins for the specified sampling regime.
    #[must_use]
    pub fn calibrate_confidences_for(
        &self,
        raw_confs: [f32; DSPARK_MAX_K],
        is_stochastic: bool,
    ) -> [f32; DSPARK_MAX_K] {
        let depths = self.depths_for(is_stochastic);
        let mut out = [0.0f32; DSPARK_MAX_K];
        for d in 0..DSPARK_MAX_K {
            out[d] = depths[d].calibrate(raw_confs[d]);
        }
        out
    }

    /// Calibrate a stream's `DSPARK_MAX_K` raw `DSpark` confidence probabilities using the learned
    /// monotonic per-depth calibration bins (ready to pass to confidence-scheduled verify).
    #[must_use]
    pub fn calibrate_confidences(&self, raw_confs: [f32; DSPARK_MAX_K]) -> [f32; DSPARK_MAX_K] {
        self.calibrate_confidences_for(raw_confs, false)
    }

    /// Choose the smallest graphed stochastic draft length (`1`, `2`, `3`, or `5`) for one stream
    /// inside a batched `DSpark` step given its remaining output cap `max_extra`.
    #[must_use]
    pub fn choose_batch_draft_k(&self, max_extra: usize) -> usize {
        match max_extra {
            0 | 1 => 1,
            2 => 2,
            3 => 3,
            _ => COPY_LADDER_BASE_K,
        }
    }

    /// Choose the smallest graphed draft length (`1`, `2`, `3`, `5`, `7`, `9`, or `11`) capped by `max_k`.
    #[must_use]
    pub fn choose_batch_draft_k_capped(&self, max_extra: usize, max_k: usize) -> usize {
        let cap = max_extra.min(max_k).min(DSPARK_MAX_K);
        match cap {
            0 | 1 => 1,
            2 => 2,
            3 => 3,
            4..=6 => 5,
            7..=8 => 7,
            9..=10 => 9,
            _ => 11,
        }
    }

    /// Total rounds observed by the controller.
    #[inline]
    #[must_use]
    pub const fn total_rounds(&self) -> u64 {
        self.total_rounds
    }

    /// Total rounds where single-stream `DSpark` chose a width narrower than `5`.
    #[inline]
    #[must_use]
    pub const fn adapted_narrow_rounds(&self) -> u64 {
        self.adapted_narrow_rounds
    }
}

/// Compact verify-length quantization tiers used by [`allocate_echo_waterfill_lens`] when
/// `nb > 4` so sharded verification stays in `<= 4..6` batched P2P chunks.
const ECHO_VERIFY_TIERS: [usize; 6] = [1, 3, 6, 8, 11, 16];

/// Input description of one lane for Wave 40A per-lane ECHO waterfill depth allocation.
#[derive(Debug, Clone, Copy)]
pub struct EchoLaneSpec {
    /// Data-parallel rank owning this lane (`0..ep_size`).
    pub dp_rank: usize,
    /// Hard upper bound on extra draft tokens for this lane (`<= MAX_CHAINED_VERIFY_K`).
    pub max_extra: usize,
    /// Neural `DSpark` draft count available (`0..=DSPARK_MAX_K`).
    pub dspark_k: usize,
    /// Chained `SA-16` / `FleetCorpusSa` continuation count after `dspark_k` (`0..=10`).
    pub sa_chain_k: usize,
    /// Matched suffix length for `sa_chain_k` (`0` if none).
    pub sa_ngram_len: usize,
    /// Per-stream EWMA acceptance rate in `[0.0, 1.0]`.
    pub lane_accept_ewma: f32,
    /// Calibrated per-step `DSpark` acceptance probabilities.
    pub dspark_confs: [f32; DSPARK_MAX_K],
}

#[inline]
fn echo_clamp_ewma(ewma: f32) -> f64 {
    if ewma.is_finite() {
        f64::from(ewma.clamp(0.0, 1.0))
    } else {
        0.5
    }
}

#[inline]
const fn echo_sa_step_prob(sa_ngram_len: usize) -> f64 {
    if sa_ngram_len >= 12 {
        0.94
    } else if sa_ngram_len >= 8 {
        0.90
    } else if sa_ngram_len >= 6 {
        0.85
    } else if sa_ngram_len >= 4 {
        0.78
    } else if sa_ngram_len > 0 {
        0.65
    } else {
        0.50
    }
}

#[inline]
fn echo_lane_hard_max_vlen(lane: &EchoLaneSpec) -> usize {
    let max_k = lane
        .max_extra
        .min(lane.dspark_k.saturating_add(lane.sa_chain_k))
        .min(MAX_CHAINED_VERIFY_K);
    1 + max_k
}

/// Expected committed tokens (`1 + sum_{j=0..k-1} prod_{m=0..j} p_m`) for one ECHO lane at
/// verify length `vlen` (`1..=1 + MAX_CHAINED_VERIFY_K`).
fn echo_lane_expected_tokens(lane: &EchoLaneSpec, vlen: usize) -> f64 {
    let k = vlen.saturating_sub(1).min(MAX_CHAINED_VERIFY_K);
    if k == 0 {
        return 1.0;
    }
    let ewma = echo_clamp_ewma(lane.lane_accept_ewma);
    let dspark_avail = lane.dspark_k.min(DSPARK_MAX_K);
    let has_confs = lane
        .dspark_confs
        .iter()
        .take(dspark_avail)
        .any(|&c| c.is_finite() && c > 0.0);

    let mut expected = 1.0f64;
    let mut cum = 1.0f64;
    let dspark_steps = k.min(dspark_avail);
    for d in 0..dspark_steps {
        let p = if has_confs {
            let c = lane.dspark_confs[d];
            if c.is_finite() {
                f64::from(c.clamp(0.0, 1.0))
            } else {
                0.0
            }
        } else {
            ewma
        };
        cum *= p;
        expected += cum;
    }

    let sa_steps = k.saturating_sub(dspark_steps).min(lane.sa_chain_k);
    if sa_steps > 0 {
        let p_sa = echo_sa_step_prob(lane.sa_ngram_len);
        for _ in 0..sa_steps {
            cum *= p_sa;
            expected += cum;
        }
    }
    expected
}

/// Analytical SM120/GB300 padded-graph DP rank step cost (verify + batched `DSpark` draft) in
/// microseconds, matching [`DsparkController::estimated_dp_step_us`] / `estimated_dp_draft_us`.
fn echo_rank_step_cost_us(
    padded_b: usize,
    rank_lane_count: usize,
    max_dspark_k: usize,
    eff_ep: usize,
) -> f64 {
    let b = size_f64(padded_b.max(1));
    let bw_floor = if eff_ep <= 1 { 8_200.0 } else { 9_000.0 };
    let verify_us = bw_floor + 120.0 * b.min(16.0) + 350.0 * (b - 16.0).max(0.0);
    let draft_us = if max_dspark_k == 0 {
        0.0
    } else {
        let t = size_f64(rank_lane_count.saturating_mul(max_dspark_k).max(1));
        let base = if eff_ep <= 1 { 1_200.0 } else { 1_350.0 };
        base + 150.0 * size_f64(max_dspark_k) + 90.0 * t.min(16.0) + 150.0 * (t - 16.0).max(0.0)
    };
    (verify_us + draft_us).max(1.0)
}

/// Next legal verify length strictly above `cur_vlen` and `<= max_vlen`, snapped to
/// [`ECHO_VERIFY_TIERS`] when `use_tiers` is `true` (`nb > 4`).
#[inline]
fn echo_next_vlen(cur_vlen: usize, max_vlen: usize, use_tiers: bool) -> Option<usize> {
    if cur_vlen >= max_vlen {
        return None;
    }
    if use_tiers {
        ECHO_VERIFY_TIERS
            .iter()
            .copied()
            .find(|&t| t > cur_vlen && t <= max_vlen)
    } else {
        Some(cur_vlen + 1)
    }
}

/// Greedily fills `budget_tokens` of free slack on one DP rank with highest-marginal-gain
/// chained `SA-16` continuation steps (only advancing lanes with `sa_chain_k > 0`).
fn echo_fill_rank_slack(
    lanes: &[EchoLaneSpec],
    rank_indices: &[usize],
    vlens: &mut [usize],
    rank_sum: &mut usize,
    target_limit: usize,
    use_tiers: bool,
) {
    loop {
        let slack = target_limit.saturating_sub(*rank_sum);
        if slack == 0 {
            break;
        }
        let mut best: Option<(f64, usize, usize)> = None;
        for &idx in rank_indices {
            let lane = &lanes[idx];
            if lane.sa_chain_k == 0 {
                continue;
            }
            let max_vlen = echo_lane_hard_max_vlen(lane);
            let cur = vlens[idx];
            let Some(next) = echo_next_vlen(cur, max_vlen, use_tiers) else {
                continue;
            };
            let delta = next.saturating_sub(cur);
            if delta == 0 || delta > slack {
                continue;
            }
            let gain = echo_lane_expected_tokens(lane, next) - echo_lane_expected_tokens(lane, cur);
            let gain_per_tok = gain / size_f64(delta);
            if gain_per_tok <= 1e-9 {
                continue;
            }
            let replace = match best {
                None => true,
                Some((best_g, best_idx, _)) => {
                    gain_per_tok > best_g + 1e-12
                        || ((gain_per_tok - best_g).abs() <= 1e-12 && idx < best_idx)
                }
            };
            if replace {
                best = Some((gain_per_tok, idx, next));
            }
        }

        let Some((_, win_idx, next_vlen)) = best else {
            break;
        };
        let delta = next_vlen - vlens[win_idx];
        vlens[win_idx] = next_vlen;
        *rank_sum = rank_sum.saturating_add(delta);
    }
}

/// Minimum token delta needed to advance any SA-chained lane on `rank_indices` by one step.
fn echo_min_sa_step_delta(
    lanes: &[EchoLaneSpec],
    rank_indices: &[usize],
    vlens: &[usize],
    use_tiers: bool,
) -> Option<usize> {
    let mut min_delta: Option<usize> = None;
    for &idx in rank_indices {
        let lane = &lanes[idx];
        if lane.sa_chain_k == 0 {
            continue;
        }
        let max_vlen = echo_lane_hard_max_vlen(lane);
        if let Some(next) = echo_next_vlen(vlens[idx], max_vlen, use_tiers) {
            let d = next.saturating_sub(vlens[idx]);
            if d > 0 {
                min_delta = Some(min_delta.map_or(d, |cur| cur.min(d)));
            }
        }
    }
    min_delta
}

/// Trims low-acceptance `<think>` lanes (`ewma < 0.22 && sa_chain_k == 0`) to `vlen = 1`, trims
/// medium lanes (`0.22..0.38 && sa_chain_k == 0`) to `vlen <= 3` when doing so frees slack for
/// SA-chained lanes or drops a DP graph bucket, and enforces `sum <= per_rank_cap`.
fn echo_trim_rank_lanes(
    lanes: &[EchoLaneSpec],
    rank_indices: &[usize],
    vlens: &mut [usize],
    per_rank_cap: usize,
) {
    for &idx in rank_indices {
        let lane = &lanes[idx];
        if lane.sa_chain_k == 0 && echo_clamp_ewma(lane.lane_accept_ewma) < 0.22 {
            vlens[idx] = 1;
        }
    }

    let has_sa_lane = rank_indices.iter().any(|&i| lanes[i].sa_chain_k > 0);
    let cur_sum: usize = rank_indices.iter().map(|&i| vlens[i]).sum();
    let cur_bucket = dp_pad_local_b_shared(cur_sum, per_rank_cap);
    let med_trimmed_sum: usize = rank_indices
        .iter()
        .map(|&i| {
            let lane = &lanes[i];
            let ewma = echo_clamp_ewma(lane.lane_accept_ewma);
            if lane.sa_chain_k == 0 && (0.22..0.38).contains(&ewma) {
                vlens[i].min(3)
            } else {
                vlens[i]
            }
        })
        .sum();
    let med_bucket = dp_pad_local_b_shared(med_trimmed_sum, per_rank_cap);
    if has_sa_lane || med_bucket < cur_bucket || cur_sum > per_rank_cap {
        for &idx in rank_indices {
            let lane = &lanes[idx];
            let ewma = echo_clamp_ewma(lane.lane_accept_ewma);
            if lane.sa_chain_k == 0 && (0.22..0.38).contains(&ewma) {
                vlens[idx] = vlens[idx].min(3);
            }
        }
    }

    // Strict `per_rank_cap` safety: drop lowest-marginal-gain tokens until `sum <= per_rank_cap`.
    let mut rank_sum: usize = rank_indices.iter().map(|&i| vlens[i]).sum();
    while rank_sum > per_rank_cap {
        let mut drop_cand: Option<(f64, usize, usize)> = None;
        for &idx in rank_indices {
            let cur = vlens[idx];
            if cur <= 1 {
                continue;
            }
            let lane = &lanes[idx];
            let marg =
                echo_lane_expected_tokens(lane, cur) - echo_lane_expected_tokens(lane, cur - 1);
            let replace = match drop_cand {
                None => true,
                Some((best_m, best_v, best_i)) => {
                    marg < best_m - 1e-12
                        || ((marg - best_m).abs() <= 1e-12
                            && (cur > best_v || (cur == best_v && idx > best_i)))
                }
            };
            if replace {
                drop_cand = Some((marg, cur, idx));
            }
        }
        let Some((_, _, victim)) = drop_cand else {
            break;
        };
        vlens[victim] -= 1;
        rank_sum -= 1;
    }
}

/// Evaluates stepping one DP rank up into higher [`DP_GRAPH_BUCKETS`] tiers (<= `per_rank_cap`)
/// as long as filling the next bucket with chained `SA-16` tokens strictly improves expected
/// committed tokens per microsecond.
fn echo_step_up_rank_bucket(
    lanes: &[EchoLaneSpec],
    rank_indices: &[usize],
    vlens: &mut [usize],
    per_rank_cap: usize,
    eff_ep: usize,
    use_tiers: bool,
) {
    let mut rank_sum: usize = rank_indices.iter().map(|&i| vlens[i]).sum();
    let mut cur_bucket = dp_pad_local_b_shared(rank_sum, per_rank_cap);
    let max_dspark_k = rank_indices
        .iter()
        .map(|&i| lanes[i].dspark_k.min(DSPARK_MAX_K))
        .max()
        .unwrap_or(0);

    while let Some(min_delta) = echo_min_sa_step_delta(lanes, rank_indices, vlens, use_tiers) {
        let min_needed = rank_sum.saturating_add(min_delta);
        if min_needed > per_rank_cap {
            break;
        }
        let next_bucket = dp_pad_local_b_shared(min_needed.max(cur_bucket + 1), per_rank_cap);
        if next_bucket <= cur_bucket || next_bucket > per_rank_cap {
            break;
        }

        let cur_exp: f64 = rank_indices
            .iter()
            .map(|&i| echo_lane_expected_tokens(&lanes[i], vlens[i]))
            .sum();
        let cur_cost = echo_rank_step_cost_us(cur_bucket, rank_indices.len(), max_dspark_k, eff_ep);
        let cur_tps = cur_exp / cur_cost;

        let mut trial_vlens = vlens.to_vec();
        let mut trial_sum = rank_sum;
        echo_fill_rank_slack(
            lanes,
            rank_indices,
            &mut trial_vlens,
            &mut trial_sum,
            next_bucket,
            use_tiers,
        );
        if trial_sum <= rank_sum {
            break;
        }

        let trial_bucket = dp_pad_local_b_shared(trial_sum, per_rank_cap);
        let trial_exp: f64 = rank_indices
            .iter()
            .map(|&i| echo_lane_expected_tokens(&lanes[i], trial_vlens[i]))
            .sum();
        let trial_cost =
            echo_rank_step_cost_us(trial_bucket, rank_indices.len(), max_dspark_k, eff_ep);
        let trial_tps = trial_exp / trial_cost;

        if trial_tps > cur_tps {
            for &idx in rank_indices {
                vlens[idx] = trial_vlens[idx];
            }
            rank_sum = trial_sum;
            cur_bucket = trial_bucket;
        } else {
            break;
        }
    }
}

/// Allocates per-lane verify lengths `vlen_i in 1..=(1 + max_extra_i)` using ECHO waterfill:
/// 1. Starts each lane at its base `DSpark` depth (`1 + dspark_k.min(max_extra)`), trimming
///    persistently low-acceptance lanes (`lane_accept_ewma < 0.22 && sa_chain_k == 0`) down to
///    `vlen = 1` (or `1 + 2` for `0.22..0.38`) when trimming frees budget for high-confidence
///    lanes or drops a DP graph bucket.
/// 2. Computes each DP rank's padded CUDA graph bucket
///    `B_target = dp_pad_local_b_shared(cur_rank_sum, per_rank_cap)` and greedily fills ALL free
///    padded bucket slack (`B_target - cur_rank_sum`) with highest-marginal-gain chained `SA-16`
///    continuation tokens (quantized onto compact verify-depth steps `{1, 3, 6, 8, 11, 16}` when
///    `nb > 4` so sharded verify stays in `<= 4..6` batched P2P chunks).
/// 3. Never causes a DP rank's token sum to exceed `B_target` (or `per_rank_cap`) unless
///    `allow_bucket_step_up` (or `C == 1`) is enabled and marginal expected tokens/us strictly
///    beats stepping up to the next [`DP_GRAPH_BUCKETS`] tier.
#[must_use]
pub fn allocate_echo_waterfill_lens(
    lanes: &[EchoLaneSpec],
    ep_size: usize,
    per_rank_cap: usize,
    allow_bucket_step_up: bool,
) -> Vec<usize> {
    let nb = lanes.len();
    if nb == 0 {
        return Vec::new();
    }

    let eff_ep = ep_size.max(1);
    let max_seen_rank = lanes.iter().map(|l| l.dp_rank).max().unwrap_or(0);
    let num_ranks = eff_ep.max(max_seen_rank.saturating_add(1));
    let use_tiers = nb > 4;

    let mut by_rank: Vec<Vec<usize>> = vec![Vec::new(); num_ranks];
    let mut vlens: Vec<usize> = Vec::with_capacity(nb);

    for (idx, lane) in lanes.iter().enumerate() {
        by_rank[lane.dp_rank].push(idx);
        let hard_max_vlen = echo_lane_hard_max_vlen(lane);
        let base_k = lane.dspark_k.min(DSPARK_MAX_K).min(lane.max_extra);
        vlens.push((1 + base_k).min(hard_max_vlen));
    }

    let can_step_up = allow_bucket_step_up || nb == 1;
    for rank_indices in &by_rank {
        if rank_indices.is_empty() {
            continue;
        }
        echo_trim_rank_lanes(lanes, rank_indices, &mut vlens, per_rank_cap);

        let mut rank_sum: usize = rank_indices.iter().map(|&i| vlens[i]).sum();
        let b_limit = dp_pad_local_b_shared(rank_sum, per_rank_cap).min(per_rank_cap);
        echo_fill_rank_slack(
            lanes,
            rank_indices,
            &mut vlens,
            &mut rank_sum,
            b_limit,
            use_tiers,
        );

        if can_step_up {
            echo_step_up_rank_bucket(
                lanes,
                rank_indices,
                &mut vlens,
                per_rank_cap,
                eff_ep,
                use_tiers,
            );
        }
    }

    vlens
}

/// Tuning parameters for Wave 63B bucket-aware exact `cum_q` speculative pruning
/// ([`prune_dspark_lens_by_cum_q`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CumQPruneParams {
    /// Minimum relative expected-TPS improvement (`rem_expected_toks / step_time_ratio` vs
    /// `base_expected_toks`) required to step down to a lower [`DP_GRAPH_BUCKETS`] tier
    /// (default `1.01`, i.e., `+1%`).
    pub min_gain_ratio: f32,
    /// Hard upper bound on the cumulative draft probability `cum_q[s][j]` of any pruned draft
    /// token (default `0.65`), preventing high-confidence draft tokens from ever being trimmed.
    pub max_drop_prob: f32,
    /// Minimum verify length preserved per stream (`1` allows trimming to `k_s = 0` plain verify;
    /// `2` retains at least one draft token per stream).
    pub min_vl: usize,
}

impl Default for CumQPruneParams {
    fn default() -> Self {
        Self {
            min_gain_ratio: 1.01,
            max_drop_prob: 0.65,
            min_vl: 1,
        }
    }
}

/// Evaluates one candidate lower bucket `target_b` against `rank_sums` and pre-sorted per-rank
/// `(cum_q, stream_idx, draft_depth)` candidate lists. Returns `Some(lost_expected_toks)` when
/// every over-budget rank can reach `<= target_b` without dropping any token above `max_drop_prob`
/// and at least one rank is trimmed, else `None`.
fn eval_cumq_target_bucket(
    rank_sums: &[usize],
    rank_candidates: &[Vec<(f64, usize, usize)>],
    target_b: usize,
    max_drop_prob: f64,
) -> Option<f64> {
    let mut any_trimmed = false;
    let mut lost_toks = 0.0f64;

    for (r, &r_sum) in rank_sums.iter().enumerate() {
        if r_sum <= target_b {
            continue;
        }
        let need_trim = r_sum - target_b;
        let cands = &rank_candidates[r];
        if need_trim > cands.len() || cands[need_trim - 1].0 > max_drop_prob + 1e-9 {
            return None;
        }
        for &(cq, _, _) in &cands[..need_trim] {
            lost_toks += cq;
        }
        any_trimmed = true;
    }

    any_trimmed.then_some(lost_toks)
}

/// Wave 63B: Bucket-aware exact `cum_q` speculative pruning (`100%` mathematically lossless).
///
/// For each stream `s` owned by DP rank `owners[s]` with base verify length `base_vl[s] = 1 + dk_s`
/// and exact per-step draft probabilities `q_probs[s][0..dk_s]`, computes the monotonically
/// non-increasing cumulative draft survival probabilities `cum_q[s][j] = prod_{i <= j} q_probs[s][i]`.
/// Because `cum_q[s][j]` is non-increasing in `j`, sorting each rank's trimmable tokens ascending
/// by `(cum_q, reverse depth, stream_idx)` yields the mathematically exact minimum-expected-token-loss
/// tail trim for every candidate lower bucket `(target_b, step_time_ratio)` in `O(C * K log(C * K))`.
///
/// Picks the candidate bucket maximizing `expected_committed_tokens / step_time_ratio` subject to
/// `params.min_gain_ratio`, `params.max_drop_prob`, and `params.min_vl`, or returns `base_vl`
/// unchanged if keeping `cur_bucket` wins.
#[must_use]
pub fn prune_dspark_lens_by_cum_q(
    owners: &[usize],
    base_vl: &[usize],
    q_probs: &[[f32; DSPARK_MAX_K]],
    ep_size: usize,
    cur_bucket: usize,
    target_buckets: &[(usize, f32)],
    params: CumQPruneParams,
) -> Vec<usize> {
    let nb = base_vl.len();
    if nb == 0
        || owners.len() != nb
        || q_probs.len() != nb
        || target_buckets.is_empty()
        || cur_bucket == 0
    {
        return base_vl.to_vec();
    }

    let eff_ep = ep_size.max(1);
    let max_owner = owners.iter().copied().max().unwrap_or(0);
    let num_ranks = eff_ep.max(max_owner.saturating_add(1));
    let min_vl = params.min_vl.max(1);
    let min_gain = f64::from(if params.min_gain_ratio.is_finite() {
        params.min_gain_ratio
    } else {
        1.01
    })
    .clamp(0.5, 2.0);
    let max_drop_prob = f64::from(if params.max_drop_prob.is_finite() {
        params.max_drop_prob
    } else {
        0.65
    })
    .clamp(0.0, 1.0);

    let mut rank_sums = vec![0usize; num_ranks];
    let mut rank_candidates: Vec<Vec<(f64, usize, usize)>> = vec![Vec::new(); num_ranks];
    let mut base_expected_toks = 0.0f64;

    for s in 0..nb {
        let r = owners[s];
        let vl_s = base_vl[s].max(1);
        rank_sums[r] += vl_s;
        let dk_s = vl_s.saturating_sub(1).min(DSPARK_MAX_K);
        base_expected_toks += 1.0;

        let mut cum = 1.0f64;
        for (j, &q_raw) in q_probs[s].iter().enumerate().take(dk_s) {
            let q_j = if q_raw.is_finite() {
                f64::from(q_raw).clamp(0.0, 1.0)
            } else {
                0.0
            };
            cum *= q_j;
            base_expected_toks += cum;
            // Dropping depth `j` (and all `j' > j`) leaves `1 + j` verify tokens for stream `s`.
            if j + 1 >= min_vl {
                rank_candidates[r].push((cum, s, j));
            }
        }
    }

    for cands in &mut rank_candidates {
        // Ascending by `cum_q`, tie-breaking deeper draft positions first so any prefix `0..need_trim`
        // strictly drops contiguous tails per stream.
        cands.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.1.cmp(&b.1))
        });
    }

    let base_score = base_expected_toks;
    let mut best_target: Option<(usize, f64)> = None;

    for &(target_b, ratio_f32) in target_buckets {
        if target_b == 0 || target_b >= cur_bucket {
            continue;
        }
        let ratio = f64::from(ratio_f32);
        if !ratio.is_finite() || ratio <= 0.0 || ratio >= 1.0 {
            continue;
        }
        let Some(lost_toks) =
            eval_cumq_target_bucket(&rank_sums, &rank_candidates, target_b, max_drop_prob)
        else {
            continue;
        };

        let rem_expected_toks = (base_expected_toks - lost_toks).max(0.0);
        let cand_score = rem_expected_toks / ratio;
        let beats_base = if (min_gain - 1.0).abs() <= 1e-9 {
            cand_score > base_score + 1e-12
        } else {
            cand_score >= base_score * min_gain
        };
        if beats_base && best_target.is_none_or(|(_, best_s)| cand_score > best_s + 1e-12) {
            best_target = Some((target_b, cand_score));
        }
    }

    let Some((chosen_target_b, _)) = best_target else {
        return base_vl.to_vec();
    };

    let mut out = base_vl.to_vec();
    for (r, &r_sum) in rank_sums.iter().enumerate() {
        if r_sum <= chosen_target_b {
            continue;
        }
        let need_trim = r_sum - chosen_target_b;
        for &(_, s_idx, _) in &rank_candidates[r][..need_trim] {
            out[s_idx] = out[s_idx].saturating_sub(1).max(1);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_start_calibration_preserves_raw_confidences() {
        let ctrl = DsparkController::new();
        let raw = [
            0.92, 0.81, 0.64, 0.45, 0.22, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02,
        ];
        assert_eq!(ctrl.calibrate_confidences(raw), raw);
    }

    #[test]
    fn online_calibration_corrects_overconfidence_and_preserves_monotonicity() {
        let mut ctrl = DsparkController::new();
        // Feed 200 samples where depth 0 emits raw confidence 0.90 but only accepts 25% of the time,
        // while raw confidence 0.30 accepts 60% of the time (testing monotonicity repair!).
        let mut hi_raw = [0.0f32; DSPARK_MAX_K];
        hi_raw[0] = 0.90;
        let mut lo_raw = [0.0f32; DSPARK_MAX_K];
        lo_raw[0] = 0.30;
        for i in 0..200 {
            ctrl.observe_batch_stream(1, usize::from(i % 4 == 0), hi_raw);
            ctrl.observe_batch_stream(1, usize::from(i % 5 < 3), lo_raw);
        }
        let low = ctrl.calibrate_confidences(lo_raw)[0];
        let high = ctrl.calibrate_confidences(hi_raw)[0];
        // Overconfident 0.90 must calibrate well below 0.90, AND stay >= lower bin (monotonic!).
        assert!(high < 0.70, "expected calibrated high < 0.70, got {high}");
        assert!(
            high + 1e-5 >= low,
            "monotonicity violated: bin(0.30)={low} > bin(0.90)={high}"
        );
    }

    #[test]
    fn cost_window_ignores_single_spike_and_resets_on_regime_cliff() {
        let mut w = CostWindow::default();
        for _ in 0..6 {
            w.record(10_000.0);
        }
        assert_eq!(w.median(), Some(10_000.0));

        // Single huge OS stall must NOT move the 3-sample median!
        w.record(95_000.0);
        assert_eq!(w.median(), Some(10_000.0));

        // Genuine >2.5x downward cold-to-warm cliff resets immediately.
        w.record(3_000.0);
        assert_eq!(w.median(), Some(3_000.0));
    }

    #[test]
    fn single_step1_rejection_does_not_trigger_plain_spiral() {
        let mut ctrl = DsparkController::new();
        // Even if the very first decoded token after server boot rejects depth 0 (`n_accepted == 0`),
        // Beta-prior shrinkage must keep `fast_mean` positive and continue drafting instead of
        // collapsing to `k = 0` (Plain AR) for ~50-100 steps.
        ctrl.observe_dspark_step(5, 0, [0.5; DSPARK_MAX_K], 15_000);
        assert!(
            ctrl.choose_b1_width(DsparkSamplingMode::Greedy, 5) > 0,
            "single step-1 rejection must not collapse greedy B=1 to Plain AR"
        );
        assert_eq!(
            ctrl.choose_b1_width(DsparkSamplingMode::Stochastic, 5),
            5,
            "single step-1 rejection must not collapse stochastic B=1 to Plain AR"
        );
    }

    #[test]
    fn adaptive_b1_drops_to_plain_on_zero_acceptance_and_rebounds_via_look_budget() {
        let mut ctrl = DsparkController::new();
        // Seed realistic GB300 costs: plain B=1 = 8.0 ms, DSpark k=5 = 10.5 ms.
        for _ in 0..3 {
            ctrl.observe_plain_step(8_000);
        }
        // Start with a hard high-entropy `<think>` stretch: 0 accepted drafts across 12 rounds.
        let mut low_confs = [0.1f32; DSPARK_MAX_K];
        low_confs[0] = 0.2;
        for _ in 0..12 {
            ctrl.observe_dspark_step(5, 0, low_confs, 10_500);
        }
        // Controller MUST drop to k = 0 (plain decode: 1/8ms > ~1.0/10.5ms)!
        assert_eq!(ctrl.choose_b1_width(DsparkSamplingMode::Stochastic, 5), 0);
        assert_eq!(ctrl.choose_b1_width(DsparkSamplingMode::Greedy, 5), 0);

        // Run plain rounds until the 1% look budget funds a k = 5 probe!
        let mut probed_k5 = false;
        for _ in 0..60 {
            ctrl.observe_plain_step(8_000);
            if ctrl.choose_b1_width(DsparkSamplingMode::Stochastic, 5) == 5 {
                probed_k5 = true;
                break;
            }
        }
        assert!(probed_k5, "1% look budget must eventually re-probe k=5");

        // Once code output resumes with 4-5 accepted drafts, controller locks back onto k = 5!
        for _ in 0..6 {
            ctrl.observe_dspark_step(5, 5, [0.95; DSPARK_MAX_K], 10_500);
        }
        assert_eq!(ctrl.choose_b1_width(DsparkSamplingMode::Stochastic, 5), 5);
        assert_eq!(ctrl.choose_b1_width(DsparkSamplingMode::Greedy, 5), 5);
    }

    #[test]
    fn greedy_b1_can_choose_intermediate_width_when_tail_acceptance_collapses() {
        let mut ctrl = DsparkController::new();
        let mut confs = [0.05f32; DSPARK_MAX_K];
        confs[0] = 0.95;
        for _ in 0..3 {
            ctrl.observe_plain_step(8_000);
            ctrl.observe_dspark_step(1, 1, confs, 8_600);
            ctrl.observe_dspark_step(5, 1, confs, 11_000);
        }
        for _ in 0..12 {
            ctrl.observe_dspark_step(5, 1, confs, 11_000);
        }
        // Depth 0 accepts ~95%, depth 1 accepts ~0% -> k=1 (~1.95 tok / 8.6ms) beats k=5 (~1.95 tok / 11.0ms) and k=0 (1 tok / 8.0ms)!
        ctrl.look_budget_us = 0.0;
        let chosen = ctrl.choose_b1_width(DsparkSamplingMode::Greedy, 5);
        assert_eq!(chosen, 1);
    }

    #[test]
    fn pld_wins_b1_when_high_acceptance_and_falls_back_to_dspark_on_miss_or_drop() {
        let mut ctrl = DsparkController::new();
        for _ in 0..3 {
            ctrl.observe_plain_step(8_200);
            // DSpark k=5: ~3.5 tokens in 10.5 ms (~333 tok/s)
            ctrl.observe_dspark_step(
                5,
                2,
                [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.1, 0.1],
                10_500,
            );
            // PLD k=5 (4-gram): 5 accepted -> 6 tokens in 8.8 ms (~682 tok/s, draft_us = 0!)
            ctrl.observe_pld_step(4, 5, 5, 8_800);
        }
        ctrl.look_budget_us = 0.0;
        let hint4 = PldMatchHint {
            ngram_len: 4,
            draft_len: 5,
        };
        assert_eq!(
            ctrl.choose_b1_strategy(
                DsparkSamplingMode::Greedy,
                5,
                Some(hint4),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 5 },
            "high-acceptance 4-gram PLD must beat DSpark and Plain AR on E[tokens]/step_us"
        );

        // On a stochastic stream with Wave 37C zero-bias SA-16 enabled, a high-acceptance 4-gram
        // suffix match can compete and win via point-mass Leviathan/Chen rejection verify!
        // When no suffix match is provided (`None`), it still falls back cleanly to DSpark.
        let stoch_choice = ctrl.choose_b1_strategy(
            DsparkSamplingMode::Stochastic,
            5,
            Some(hint4),
            DsparkAvailability::Ready,
        );
        if crate::suffix_draft::sa16_enabled() {
            assert_eq!(
                stoch_choice,
                B1DraftChoice::Pld { k: 5 },
                "with zero-bias SA-16 enabled, high-acceptance 4-gram match wins on stochastic streams"
            );
        } else {
            assert_eq!(
                stoch_choice,
                B1DraftChoice::Dspark { k: 2 },
                "with SA-16 disabled, stochastic streams must never use PLD"
            );
        }
        assert_eq!(
            ctrl.choose_b1_strategy(
                DsparkSamplingMode::Stochastic,
                5,
                None,
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Dspark { k: 2 },
            "stochastic stream without suffix match must pick DSpark"
        );

        // When no suffix match exists, fall back cleanly to DSpark (choosing optimal k=2 for the
        // 2-accepted DSpark stretch above).
        assert_eq!(
            ctrl.choose_b1_strategy(
                DsparkSamplingMode::Greedy,
                5,
                None,
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Dspark { k: 2 },
            "missing suffix match must fall back to optimal DSpark width"
        );

        // When PLD acceptance collapses to 0 across several rounds, fall back to DSpark!
        for _ in 0..10 {
            ctrl.observe_pld_step(4, 5, 0, 8_800);
        }
        ctrl.look_budget_us = 0.0;
        assert_eq!(
            ctrl.choose_b1_strategy(
                DsparkSamplingMode::Greedy,
                5,
                Some(hint4),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Dspark { k: 2 },
            "collapsed PLD acceptance must lose to DSpark"
        );
    }

    #[test]
    fn pld_competes_and_wins_in_batched_c4_and_c6_greedy_streams() {
        let mut ctrl = DsparkController::new();
        // Seed measured C=4 and C=6 batch costs: PLD skips ~1.85 ms GPU draft!
        for _ in 0..3 {
            ctrl.observe_dspark_batch_cost(4, 11_350);
            ctrl.observe_pld_batch_step(4, &[(4, 3, 3), (4, 3, 3), (4, 3, 3), (4, 3, 3)], 9_500);
            ctrl.observe_dspark_batch_cost(6, 12_200);
            ctrl.observe_pld_batch_step(6, &[(4, 2, 2), (4, 2, 2), (4, 2, 2)], 10_200);
        }
        let hint = Some(PldMatchHint {
            ngram_len: 4,
            draft_len: 5,
        });
        let c4 = ctrl.choose_batch_strategy(
            DsparkSamplingMode::Greedy,
            DsparkAvailability::Ready,
            &[5, 5, 5, 5],
            &[hint; 4],
            16,
        );
        match c4 {
            BatchDraftChoice::Pld { verify_lens } => {
                assert_eq!(verify_lens.len(), 4, "C=4 PLD must emit 4 verify lengths");
                assert_eq!(
                    verify_lens.iter().sum::<usize>(),
                    16,
                    "C=4 PLD should utilize full 16-token verify budget"
                );
            }
            other => panic!("expected C=4 greedy batch to choose PLD, got {other:?}"),
        }

        // C=6 (C=5..8 range) also skips GPU drafting cleanly!
        let c6 = ctrl.choose_batch_strategy(
            DsparkSamplingMode::Greedy,
            DsparkAvailability::Ready,
            &[5; 6],
            &[hint; 6],
            16,
        );
        match c6 {
            BatchDraftChoice::Pld { verify_lens } => {
                assert_eq!(verify_lens.len(), 6, "C=6 PLD must emit 6 verify lengths");
                assert_eq!(
                    verify_lens.iter().sum::<usize>(),
                    16,
                    "C=6 PLD should utilize full 16-token verify budget"
                );
            }
            other => panic!("expected C=6 greedy batch to choose PLD, got {other:?}"),
        }

        // Mixed/stochastic batch MUST choose DSpark, never PLD.
        assert_eq!(
            ctrl.choose_batch_strategy(
                DsparkSamplingMode::Stochastic,
                DsparkAvailability::Ready,
                &[5; 4],
                &[hint; 4],
                16,
            ),
            BatchDraftChoice::Dspark,
            "stochastic batch must never use PLD"
        );
    }

    #[test]
    fn poisoned_k5_cost_outlier_still_probes_within_50_plain_steps() {
        let mut ctrl = DsparkController::new();
        for _ in 0..3 {
            ctrl.observe_plain_step(8_000);
        }
        // Poison `costs_us[5]` with a 300ms cold-capture outlier so Plain (`k=0`) beats `k=5`.
        for _ in 0..3 {
            ctrl.observe_dspark_step(
                5,
                2,
                [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.1, 0.1],
                300_000,
            );
        }
        ctrl.look_budget_us = 0.0;
        assert_eq!(
            ctrl.choose_b1_width(DsparkSamplingMode::Stochastic, 5),
            0,
            "poisoned 300ms k=5 cost should initially fall back to Plain (k=0)"
        );

        let mut probed_step = None;
        for step in 1..=50 {
            ctrl.observe_plain_step(8_000);
            if ctrl.choose_b1_width(DsparkSamplingMode::Stochastic, 5) == 5 {
                probed_step = Some(step);
                break;
            }
        }
        assert!(
            probed_step.is_some(),
            "choose_b1_width must re-probe k=5 within <= 50 plain steps even after a 300ms outlier (no permanent Plain deadlock)"
        );
    }

    #[test]
    fn copy_draft_ladder_escalates_5_to_15_to_31_and_falls_back_on_edit_hunk() {
        let mut ctrl = DsparkController::new();
        for _ in 0..3 {
            ctrl.observe_plain_step(8_200);
            ctrl.observe_dspark_step(
                5,
                2,
                [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.1, 0.1],
                10_500,
            );
        }
        assert_eq!(
            ctrl.copy_ladder_k(),
            5,
            "fresh controller must start conservatively at k=5"
        );

        let ring_copy = CopyDraftHint {
            ngram_len: 4,
            draft_len: 31,
            from_prediction: false,
            cursor_locked: false,
        };
        let pld5 = PldMatchHint {
            ngram_len: 4,
            draft_len: 5,
        };

        // Step 1: starts conservatively at k=5.
        assert_eq!(
            ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Greedy,
                64,
                Some(pld5),
                Some(ring_copy),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 5 },
            "initial copy step must start conservatively at k=5"
        );

        // Strong acceptance (>= 4/5) escalates ladder to k=15.
        ctrl.observe_pld_step(4, 5, 4, 8_800);
        assert_eq!(
            ctrl.copy_ladder_k(),
            15,
            "accepting >= 4/5 must escalate copy ladder to k=15"
        );
        assert_eq!(
            ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Greedy,
                64,
                Some(pld5),
                Some(ring_copy),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 15 },
            "escalated ladder must select k=15 (B=16 verify)"
        );

        // Strong acceptance at k=15 (>= 12/15) escalates ladder to k=31.
        ctrl.observe_pld_step(4, 15, 13, 9_800);
        assert_eq!(
            ctrl.copy_ladder_k(),
            31,
            "accepting >= 12/15 must escalate copy ladder to k=31"
        );
        assert_eq!(
            ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Greedy,
                64,
                Some(pld5),
                Some(ring_copy),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 31 },
            "fully escalated ladder must select k=31 (B=32 verify)"
        );

        // Entering an edited hunk (< 50% of proposed wide draft accepted) immediately steps down to k=5!
        ctrl.observe_pld_step(4, 31, 9, 11_000);
        assert_eq!(
            ctrl.copy_ladder_k(),
            5,
            "low wide acceptance (<50%) must immediately drop ladder back to k=5"
        );
        assert_eq!(
            ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Greedy,
                64,
                Some(pld5),
                Some(ring_copy),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 5 },
            "post-hunk step must stay at conservative k=5"
        );

        // When copy match disappears completely inside the edit hunk, fall back cleanly to DSpark.
        let choice_no_copy = ctrl.choose_b1_strategy_with_copy(
            DsparkSamplingMode::Greedy,
            64,
            None,
            None,
            DsparkAvailability::Ready,
        );
        assert!(
            matches!(choice_no_copy, B1DraftChoice::Dspark { .. }),
            "disappearing copy match must fall back to DSpark, got {choice_no_copy:?}"
        );
    }

    #[test]
    fn copy_draft_cursor_locked_prediction_fast_escalates_and_respects_caps() {
        let mut ctrl = DsparkController::new();
        let locked_pred = CopyDraftHint {
            ngram_len: 4,
            draft_len: 31,
            from_prediction: true,
            cursor_locked: true,
        };

        // Cursor-locked prediction with >= 15 tokens immediately qualifies for k=15.
        assert_eq!(
            ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Greedy,
                64,
                None,
                Some(locked_pred),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 15 },
            "cursor-locked prediction match (>=15 tokens) should select k=15 immediately"
        );

        // Achieving >= 12/15 escalates to k=31.
        ctrl.observe_pld_step(4, 15, 15, 9_700);
        assert_eq!(
            ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Greedy,
                64,
                None,
                Some(locked_pred),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 31 },
            "15/15 accepted prediction must escalate to k=31"
        );

        // Near tail of file (max_extra = 20): snaps to largest graphed width <= 20 (`k = 15`).
        assert_eq!(
            ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Greedy,
                20,
                None,
                Some(locked_pred),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 15 },
            "max_extra=20 must snap to graphed width k=15 instead of ungraphed intermediate"
        );

        // Disabling wide verify via max_k = 5 or 0 cleanly caps at k <= 5.
        ctrl.set_copy_draft_max_k(5);
        assert_eq!(
            ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Greedy,
                64,
                None,
                Some(locked_pred),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 5 },
            "copy_draft_max_k=5 must cleanly disable wide k=15/31"
        );
        ctrl.set_copy_draft_max_k(0);
        assert_eq!(
            ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Greedy,
                64,
                None,
                Some(locked_pred),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 5 },
            "copy_draft_max_k=0 must cleanly disable wide k=15/31 while keeping base PLD"
        );
    }

    #[test]
    fn copy_draft_has_zero_impact_on_stochastic_and_non_copy_streams() {
        let mut ctrl = DsparkController::new();
        for _ in 0..3 {
            ctrl.observe_dspark_step(5, 4, [0.9; DSPARK_MAX_K], 10_500);
        }
        let locked_pred = CopyDraftHint {
            ngram_len: 4,
            draft_len: 31,
            from_prediction: true,
            cursor_locked: true,
        };

        // Stochastic stream (temperature > 1e-4) MUST NEVER escalate to wide greedy-only Copy-Draft
        // (`k = 15 / 31`). With zero-bias SA-16 enabled it caps to `k <= DSPARK_MAX_K` when a
        // suffix match beats DSpark, and chooses `Dspark { k: 5 }` when no suffix match exists.
        let stoch_with_copy = ctrl.choose_b1_strategy_with_copy(
            DsparkSamplingMode::Stochastic,
            64,
            Some(PldMatchHint {
                ngram_len: 4,
                draft_len: 5,
            }),
            Some(locked_pred),
            DsparkAvailability::Ready,
        );
        match stoch_with_copy {
            B1DraftChoice::Pld { k } => {
                assert!(
                    crate::suffix_draft::sa16_enabled() && k <= DSPARK_MAX_K,
                    "stochastic SA-16 must never exceed DSPARK_MAX_K={DSPARK_MAX_K}, got k={k}"
                );
            }
            B1DraftChoice::Dspark { k } => assert_eq!(k, 5),
            B1DraftChoice::Plain => panic!("unexpected Plain choice on high-acceptance stream"),
        }
        assert_eq!(
            ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Stochastic,
                64,
                None,
                None,
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Dspark { k: 5 },
            "stochastic stream without suffix match must choose DSpark"
        );

        // Non-copy greedy stream (copy_hint = None) matches standard DSpark width selection.
        let mut ctrl_ref = ctrl.clone();
        let with_copy = ctrl.choose_b1_strategy_with_copy(
            DsparkSamplingMode::Greedy,
            64,
            None,
            None,
            DsparkAvailability::Ready,
        );
        let without_copy = ctrl_ref.choose_b1_strategy(
            DsparkSamplingMode::Greedy,
            5,
            None,
            DsparkAvailability::Ready,
        );
        assert_eq!(
            with_copy, without_copy,
            "non-copy greedy stream must be unaffected by Copy-Draft support"
        );
    }

    #[test]
    fn dp_adaptive_selects_k7_on_high_acceptance_at_low_c_and_drops_to_k5_when_tail_collapses() {
        let mut ctrl = DsparkController::new();
        // Cold-start priors at depths 5..6 are conservative (0.55, 0.45): C=1 starts at K=5.
        let cold_k =
            ctrl.choose_dp_adaptive_dspark_k(1, 1, 4, 1024, 4096, 0, false, false, DSPARK_MAX_K);
        assert_eq!(
            cold_k, 5,
            "conservative cold-start priors for depths 5..6 should start at K=5"
        );

        // Feed high empirical acceptance (7/7 accepted) for greedy traffic -> K=7 must win at C=1 and C=8!
        for _ in 0..10 {
            ctrl.observe_dp_batch_acceptance(7, &[7, 7, 7, 7], false);
        }
        let k_c1 =
            ctrl.choose_dp_adaptive_dspark_k(1, 1, 4, 1024, 4096, 0, false, false, DSPARK_MAX_K);
        assert_eq!(
            k_c1, 7,
            "high acceptance at C=1 must select K=7 (exp_tok gain outweighs small extra cost)"
        );
        let k_c8 =
            ctrl.choose_dp_adaptive_dspark_k(8, 2, 4, 1024, 4096, 0, false, false, DSPARK_MAX_K);
        assert_eq!(
            k_c8, 7,
            "high acceptance at C=8 (B_pad=16 shared by k=5 and k=7) must select K=7"
        );

        // Wave 44A + Wave 60A: Calibrated `high_slope = 200.0` lets high-acceptance `c64..c512`
        // select `K = 7` while `nb > 512` remains capped at `K <= 5` so large batches stay lean.
        let k_c64 =
            ctrl.choose_dp_adaptive_dspark_k(64, 16, 4, 1024, 4096, 0, false, false, DSPARK_MAX_K);
        assert_eq!(
            k_c64, 7,
            "high-acceptance c64 coding must select K=7 with calibrated high_slope=200.0, got {k_c64}"
        );
        let k_c512 = ctrl.choose_dp_adaptive_dspark_k(
            512,
            128,
            4,
            2048,
            8192,
            0,
            false,
            false,
            DSPARK_MAX_K,
        );
        assert_eq!(
            k_c512, 7,
            "Wave 60A: high-acceptance c512 must unlock K=7 under Super-Batch, got {k_c512}"
        );
        let k_c520 = ctrl.choose_dp_adaptive_dspark_k(
            520,
            130,
            4,
            2048,
            8192,
            0,
            false,
            false,
            DSPARK_MAX_K,
        );
        assert!(
            k_c520 <= COPY_LADDER_BASE_K,
            "nb > 512 must cap K <= 5, got {k_c520}"
        );

        // Stochastic depths are tracked independently of greedy depths!
        let k_stoch_cold =
            ctrl.choose_dp_adaptive_dspark_k(1, 1, 4, 1024, 4096, 0, true, false, DSPARK_MAX_K);
        assert_eq!(
            k_stoch_cold, 5,
            "stochastic calibrators must remain isolated from greedy high-acceptance updates"
        );

        // Now collapse depths 5..6 acceptance (only 5/7 accepted repeatedly) -> must drop back to K=5!
        for _ in 0..12 {
            ctrl.observe_dp_batch_acceptance(7, &[5, 5, 5, 5], false);
        }
        let k_tail_drop =
            ctrl.choose_dp_adaptive_dspark_k(1, 1, 4, 1024, 4096, 0, false, false, DSPARK_MAX_K);
        assert_eq!(
            k_tail_drop, 5,
            "when depths 5..6 acceptance collapses, C=1 must drop cleanly back to K=5"
        );
    }

    #[test]
    fn dp_adaptive_trims_to_plain_k0_at_c256_low_acceptance() {
        let mut ctrl = DsparkController::new();
        // Simulate ~2.5 committed tok/step (~1.5 accepted drafts out of 5) across a C=256 batch
        // (EP=4 -> local_b = 64 streams/GPU).
        let mut acc_batch = Vec::with_capacity(256);
        for i in 0..256 {
            acc_batch.push(match i % 4 {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => 3,
            });
        }
        for _ in 0..8 {
            ctrl.observe_dp_batch_acceptance(5, &acc_batch, true);
        }

        // 1. Analytical SM120 fallback must immediately trim C=256 (local_b=64) to K=0 (plain decode).
        let k_analytic =
            ctrl.choose_dp_adaptive_dspark_k(256, 64, 4, 1024, 4096, 1, true, false, DSPARK_MAX_K);
        assert_eq!(
            k_analytic, 0,
            "low acceptance (~2.5 tok/step) at C=256 (local_b=64) must trim to K=0 on SM120 fallback"
        );

        // 2. With realistic measured ModelPerf C=256 timings (plain local_b=64 ~55 ms -> 4,600 tok/s,
        //    vs fixed K=5 verify local_b=384 ~210 ms + draft ~48 ms -> 2,471 tok/s), K=0 wins decisively!
        for _ in 0..3 {
            ctrl.observe_dp_step_bucket(64, 1, 55_000.0);
            ctrl.observe_dp_step_bucket(128, 1, 95_000.0);
            ctrl.observe_dp_step_bucket(192, 1, 130_000.0);
            ctrl.observe_dp_step_bucket(256, 1, 165_000.0);
            ctrl.observe_dp_step_bucket(384, 1, 210_000.0);
            ctrl.observe_dp_draft_bucket(64, 12_000.0);
            ctrl.observe_dp_draft_bucket(128, 22_000.0);
            ctrl.observe_dp_draft_bucket(192, 31_000.0);
            ctrl.observe_dp_draft_bucket(320, 48_000.0);
        }
        let k_measured =
            ctrl.choose_dp_adaptive_dspark_k(256, 64, 4, 1024, 4096, 1, true, false, DSPARK_MAX_K);
        assert_eq!(
            k_measured, 0,
            "measured C=256 bucket costs must pick K=0 (plain decode beats fixed K=5)"
        );
    }

    #[test]
    fn copy_draft_ladder_base_k_5_preserved_with_dspark_max_k_11() {
        assert_eq!(DSPARK_MAX_K, 11);
        assert_eq!(DSPARK_MAX_DP_BATCH_K, 7);
        assert_eq!(COPY_LADDER_BASE_K, 5);
        assert_eq!(dp_pad_local_b_shared(6, 1024), 6);
        assert_eq!(dp_pad_local_b_shared(8, 1024), 8);
        assert_eq!(dp_pad_local_b_shared(12, 1024), 16);
        assert_eq!(dp_pad_local_b_shared(16, 1024), 16);
        assert_eq!(dp_pad_local_b_shared(384, 1024), 384);
        assert_eq!(DP_GRAPH_BUCKETS[dp_bucket_idx(384)], 384);

        let mut ctrl = DsparkController::new();
        assert_eq!(ctrl.copy_ladder_k(), 5);
        ctrl.observe_pld_step(4, 5, 4, 8_800);
        assert_eq!(
            ctrl.copy_ladder_k(),
            15,
            "k_wide=5 with acc>=4 must escalate CopyDraft ladder 5 -> 15 even when DSPARK_MAX_K=11"
        );
        ctrl.observe_pld_step(4, 15, 12, 9_800);
        assert_eq!(
            ctrl.copy_ladder_k(),
            31,
            "k_wide=15 with acc>=12 must escalate CopyDraft ladder 15 -> 31"
        );
        ctrl.observe_pld_step(4, 31, 10, 11_000);
        assert_eq!(
            ctrl.copy_ladder_k(),
            5,
            "low acceptance (<50%) must snap CopyDraft ladder back to 5"
        );
    }

    #[test]
    fn r38_sieve_low_acceptance_stochastic_prose_never_picks_or_probes_k7() {
        let mut ctrl = DsparkController::new();
        // Simulate R38 Sieve T=1.0 reasoning prose: ~2.6 committed tokens (~1.6 accepted drafts).
        for _ in 0..12 {
            ctrl.observe_dspark_step_mode(
                DsparkSamplingMode::Stochastic,
                5,
                2,
                [0.7, 0.5, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                10_500,
            );
            ctrl.observe_dspark_step_mode(
                DsparkSamplingMode::Stochastic,
                5,
                1,
                [0.6, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                10_500,
            );
        }
        // Even with ample look budget, low-acceptance stochastic prose must NEVER select or probe K=7.
        ctrl.look_budget_us = 100_000.0;
        for _ in 0..20 {
            let k = ctrl.choose_b1_width(DsparkSamplingMode::Stochastic, DSPARK_MAX_K);
            assert!(
                k <= COPY_LADDER_BASE_K,
                "low-acceptance stochastic prose must stay <= K=5 (never waste OOD K=7), got k={k}"
            );
        }
    }

    #[test]
    fn echo_waterfill_c1_coding_chains_dspark5_plus_sa10_to_vlen16() {
        assert_eq!(DSPARK_MAX_K, 11, "neural DSPARK_MAX_K must be 11");
        assert_eq!(
            MAX_CHAINED_VERIFY_K, 15,
            "MAX_CHAINED_VERIFY_K must be 15 (vlen <= 16)"
        );

        let coding_c1 = EchoLaneSpec {
            dp_rank: 0,
            max_extra: MAX_CHAINED_VERIFY_K,
            dspark_k: 5,
            sa_chain_k: 10,
            sa_ngram_len: 8,
            lane_accept_ewma: 0.85,
            dspark_confs: [0.95, 0.92, 0.90, 0.88, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let lens = allocate_echo_waterfill_lens(&[coding_c1], 4, 1024, true);
        assert_eq!(
            lens,
            vec![16],
            "C=1 high-acceptance coding must chain DSpark-5 + SA-10 to full vlen=16"
        );

        // Even with `allow_bucket_step_up = false`, C=1 high-acceptance coding still chains freely!
        let lens_c1 = allocate_echo_waterfill_lens(&[coding_c1], 4, 1024, false);
        assert_eq!(
            lens_c1,
            vec![16],
            "C=1 coding must chain 5+10=15 draft tokens freely when acceptance is high"
        );

        // Low-acceptance C=1 with useless DSpark prefix must NOT blindly jump to vlen=16.
        let low_c1 = EchoLaneSpec {
            dp_rank: 0,
            max_extra: MAX_CHAINED_VERIFY_K,
            dspark_k: 5,
            sa_chain_k: 10,
            sa_ngram_len: 4,
            lane_accept_ewma: 0.18,
            dspark_confs: [0.30, 0.20, 0.15, 0.10, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let lens_low = allocate_echo_waterfill_lens(&[low_c1], 4, 1024, true);
        assert_eq!(
            lens_low,
            vec![6],
            "low-confidence C=1 prefix must not waste bucket 16 when marginal tokens/us loses"
        );
    }

    #[test]
    fn echo_waterfill_c16_mixed_think_and_coding_fills_free_bucket_slack_cleanly() {
        // C=16 across EP=4 (4 lanes per DP rank):
        // Each rank has:
        //   - 2 low-acceptance `<think>` lanes (`ewma = 0.15, sa_chain_k = 0`) -> trimmed to vlen = 1
        //   - 1 medium lane (`ewma = 0.30, sa_chain_k = 0`) -> trimmed to vlen = 3
        //   - 1 high-acceptance coding lane (`ewma = 0.85, dspark_k = 5, sa_chain_k = 10`)
        // Post-trim sum per rank = 1 + 1 + 3 + 6 = 11 -> DP bucket B_target = 16!
        // Free slack = 16 - 11 = 5 -> coding lane upgrades 6 -> 8 -> 11 (filling all 5 tokens
        // without ever crossing bucket B_target = 16!).
        let mut lanes = Vec::with_capacity(16);
        for rank in 0..4 {
            lanes.push(EchoLaneSpec {
                dp_rank: rank,
                max_extra: MAX_CHAINED_VERIFY_K,
                dspark_k: 5,
                sa_chain_k: 0,
                sa_ngram_len: 0,
                lane_accept_ewma: 0.15,
                dspark_confs: [0.25, 0.15, 0.10, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            });
            lanes.push(EchoLaneSpec {
                dp_rank: rank,
                max_extra: MAX_CHAINED_VERIFY_K,
                dspark_k: 5,
                sa_chain_k: 0,
                sa_ngram_len: 0,
                lane_accept_ewma: 0.18,
                dspark_confs: [0.25, 0.15, 0.10, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            });
            lanes.push(EchoLaneSpec {
                dp_rank: rank,
                max_extra: MAX_CHAINED_VERIFY_K,
                dspark_k: 5,
                sa_chain_k: 0,
                sa_ngram_len: 0,
                lane_accept_ewma: 0.30,
                dspark_confs: [0.55, 0.40, 0.25, 0.15, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            });
            lanes.push(EchoLaneSpec {
                dp_rank: rank,
                max_extra: MAX_CHAINED_VERIFY_K,
                dspark_k: 5,
                sa_chain_k: 10,
                sa_ngram_len: 10,
                lane_accept_ewma: 0.85,
                dspark_confs: [0.95, 0.93, 0.90, 0.88, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            });
        }

        let lens = allocate_echo_waterfill_lens(&lanes, 4, 1024, false);
        assert_eq!(lens.len(), 16, "must return one verify length per lane");

        for rank in 0..4 {
            let base = rank * 4;
            assert_eq!(
                lens[base], 1,
                "rank {rank}: <think> lane 0 (ewma<0.22) must trim to vlen=1"
            );
            assert_eq!(
                lens[base + 1],
                1,
                "rank {rank}: <think> lane 1 (ewma<0.22) must trim to vlen=1"
            );
            assert_eq!(
                lens[base + 2],
                3,
                "rank {rank}: medium lane (0.22..0.38) must trim to vlen=3"
            );
            assert_eq!(
                lens[base + 3],
                11,
                "rank {rank}: coding lane must absorb all 5 free slack tokens (6 -> 11)"
            );
            let rank_sum: usize = lens[base..base + 4].iter().sum();
            assert_eq!(
                rank_sum, 16,
                "rank {rank}: sum must fill bucket B_target=16 exactly without crossing"
            );
        }

        // All allocated vlens must belong to compact ECHO_VERIFY_TIERS so `by_k` stays <= 4..6 chunks.
        let mut unique: Vec<usize> = lens;
        unique.sort_unstable();
        unique.dedup();
        assert!(
            unique.len() <= 4,
            "expected <= 4 unique verify lengths for compact P2P chunks, got {unique:?}"
        );
        for &v in &unique {
            assert!(
                ECHO_VERIFY_TIERS.contains(&v),
                "vlen {v} must snap onto ECHO_VERIFY_TIERS when nb > 4"
            );
        }
    }

    #[test]
    fn echo_waterfill_c16_bucket_step_up_gating() {
        // 4 high-confidence coding lanes per rank across EP=4 (base sum=24):
        // - `allow_bucket_step_up = false` pins strictly to bucket B=24 (`[6, 6, 6, 6]`).
        // - `allow_bucket_step_up = true` steps up to B=32 (`[8, 8, 8, 8]`) because expected tokens/us wins.
        let mut high_coding = Vec::with_capacity(16);
        for rank in 0..4 {
            for _ in 0..4 {
                high_coding.push(EchoLaneSpec {
                    dp_rank: rank,
                    max_extra: MAX_CHAINED_VERIFY_K,
                    dspark_k: 5,
                    sa_chain_k: 10,
                    sa_ngram_len: 10,
                    lane_accept_ewma: 0.90,
                    dspark_confs: [0.95, 0.94, 0.93, 0.92, 0.90, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                });
            }
        }
        let pinned = allocate_echo_waterfill_lens(&high_coding, 4, 1024, false);
        assert!(
            pinned.iter().all(|&v| v == 6),
            "allow_bucket_step_up=false must pin 4x6=24 lanes strictly inside bucket B=24, got {pinned:?}"
        );
        let stepped = allocate_echo_waterfill_lens(&high_coding, 4, 1024, true);
        assert!(
            stepped.iter().all(|&v| v >= 8),
            "allow_bucket_step_up=true should step high-confidence coding lanes up when tokens/us strictly beats B=24, got {stepped:?}"
        );
    }

    #[test]
    fn echo_waterfill_strictly_respects_per_rank_cap_and_lane_bounds() {
        // 8 lanes per rank across EP=2 (16 lanes total), with tight `per_rank_cap = 20`
        // (well below naive `8 * 6 = 48`!).
        let mut lanes = Vec::with_capacity(16);
        for rank in 0..2 {
            for i in 0..8 {
                lanes.push(EchoLaneSpec {
                    dp_rank: rank,
                    max_extra: if i == 0 { 2 } else { MAX_CHAINED_VERIFY_K },
                    dspark_k: 5,
                    sa_chain_k: if i >= 6 { 10 } else { 0 },
                    sa_ngram_len: if i >= 6 { 8 } else { 0 },
                    lane_accept_ewma: if i < 2 { 0.85 } else { 0.65 },
                    dspark_confs: [0.90, 0.85, 0.80, 0.75, 0.70, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                });
            }
        }

        let per_rank_cap = 20;
        let lens = allocate_echo_waterfill_lens(&lanes, 2, per_rank_cap, true);
        assert_eq!(lens.len(), 16, "must return 16 lengths");

        let mut rank_sums = [0usize; 2];
        for (i, (&vlen, lane)) in lens.iter().zip(lanes.iter()).enumerate() {
            let max_allowed = 1 + lane
                .max_extra
                .min(lane.dspark_k + lane.sa_chain_k)
                .min(MAX_CHAINED_VERIFY_K);
            assert!(
                (1..=max_allowed).contains(&vlen),
                "lane {i}: vlen={vlen} outside 1..={max_allowed}"
            );
            rank_sums[lane.dp_rank] += vlen;
        }
        for (rank, &sum) in rank_sums.iter().enumerate() {
            assert!(
                sum <= per_rank_cap,
                "rank {rank}: sum {sum} exceeded strict per_rank_cap {per_rank_cap}"
            );
        }

        // Empty input returns empty Vec cleanly.
        assert!(
            allocate_echo_waterfill_lens(&[], 4, 1024, true).is_empty(),
            "empty lane slice must return empty Vec"
        );
    }

    #[test]
    fn wave42_dspark_escalates_to_k9_k11_on_high_acceptance_and_stays_le5_on_half_acceptance() {
        // 1. High-acceptance coding (`>= 0.92` per-depth): progressively probes and escalates
        //    to `K = 9` and `K = 11` on BOTH greedy and stochastic `B = 1` streams!
        for mode in [DsparkSamplingMode::Greedy, DsparkSamplingMode::Stochastic] {
            let mut ctrl = DsparkController::new();
            // Cold start starts at K=7 (1-pass Swap-AB N=8 tile); low-acceptance prose still drops
            // below K=7 once empirical E[5] < 3.6 (covered by `r38_sieve_low_acceptance_stochastic_prose`).
            assert_eq!(
                ctrl.choose_b1_width(mode, DSPARK_MAX_K),
                DSPARK_DEFAULT_MAX_K,
                "cold start in {mode:?} must start at K=7"
            );

            // Feed empirical `>= 0.92` acceptance across depths 0..9 (11 of 12 rounds accept 9/9,
            // 1 round accepts 8/9 -> ~92%+ per depth), while depths 9..11 stay at conservative priors.
            for i in 0..24 {
                let acc = if i % 12 == 0 { 8 } else { 9 };
                ctrl.observe_dspark_step_mode(mode, 9, acc, [0.95; DSPARK_MAX_K], 13_450);
            }
            ctrl.look_budget_us = 0.0;
            // Default cap (`DSPARK_DEFAULT_MAX_K = 7`) stays cleanly capped at K=7 (1-pass Swap-AB).
            assert_eq!(
                ctrl.choose_b1_width_capped(mode, DSPARK_MAX_K, DSPARK_DEFAULT_MAX_K),
                DSPARK_DEFAULT_MAX_K,
                "{mode:?} under default cap must stay at K=7"
            );
            let k_at_9 = ctrl.choose_b1_width_capped(mode, DSPARK_MAX_K, DSPARK_MAX_K);
            assert_eq!(
                k_at_9, 9,
                "{mode:?} with >=0.92 acceptance across depths 0..9 must select K=9, got {k_at_9}"
            );

            // Feed empirical `>= 0.92` acceptance across all 11 depths -> must escalate to K=11!
            for i in 0..24 {
                let acc = if i % 12 == 0 { 10 } else { 11 };
                ctrl.observe_dspark_step_mode(mode, 11, acc, [0.95; DSPARK_MAX_K], 14_700);
            }
            ctrl.look_budget_us = 0.0;
            let k_at_11 = ctrl.choose_b1_width_capped(mode, DSPARK_MAX_K, DSPARK_MAX_K);
            assert_eq!(
                k_at_11, 11,
                "{mode:?} with >=0.92 acceptance across depths 0..11 must escalate to K=11, got {k_at_11}"
            );
        }

        // 2. DP-Attention adaptive selector: C=1 (`nb=1`) unlocks K=11 when opted in,
        //    stays at K=7 under default cap, and batched `C >= 2` (`nb=8`) stays capped at 7!
        let mut dp_ctrl = DsparkController::new();
        for _ in 0..12 {
            dp_ctrl.observe_dp_batch_acceptance(11, &[11, 11, 11, 11], false);
        }
        let k_dp_c1_default = dp_ctrl.choose_dp_adaptive_dspark_k_capped(
            1,
            1,
            4,
            1024,
            4096,
            0,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_dp_c1_default, DSPARK_DEFAULT_MAX_K,
            "C=1 DP adaptive under default cap must stay at K=7"
        );
        let k_dp_c1 = dp_ctrl.choose_dp_adaptive_dspark_k_capped(
            1,
            1,
            4,
            1024,
            4096,
            0,
            false,
            false,
            DSPARK_MAX_K,
        );
        assert_eq!(
            k_dp_c1, 11,
            "C=1 DP adaptive with high acceptance must unlock K=11"
        );
        let k_dp_c8 = dp_ctrl.choose_dp_adaptive_dspark_k_capped(
            8,
            2,
            4,
            1024,
            4096,
            0,
            false,
            false,
            DSPARK_MAX_K,
        );
        assert_eq!(
            k_dp_c8, DSPARK_MAX_DP_BATCH_K,
            "C=8 batched DP adaptive must stay capped at DSPARK_MAX_DP_BATCH_K=7"
        );

        // 3. Moderate 0.50 acceptance (alternating 0/1/2 accepted): MUST stay <= 5 on BOTH
        //    greedy and stochastic even with abundant look budget!
        for mode in [DsparkSamplingMode::Greedy, DsparkSamplingMode::Stochastic] {
            let mut ctrl = DsparkController::new();
            for i in 0..40 {
                // Geometric(p=0.50) empirical sequence: 50% accept depth 0, 25% depth 1, 12.5% depth 2.
                let acc = match i % 8 {
                    0..=3 => 0,
                    4..=5 => 1,
                    6 => 2,
                    _ => 3,
                };
                ctrl.observe_dspark_step_mode(mode, 5, acc, [0.5; DSPARK_MAX_K], 10_500);
            }
            ctrl.look_budget_us = 100_000.0;
            for _ in 0..20 {
                let k = ctrl.choose_b1_width(mode, DSPARK_MAX_K);
                assert!(
                    k <= COPY_LADDER_BASE_K,
                    "{mode:?} with 0.50 acceptance must stay <= K=5, got k={k}"
                );
            }
        }
    }

    #[test]
    fn wave44a_b1_hysteresis_blocks_transient_k7_thrash_and_c64_picks_k7() {
        // 1. B=1 1.06x downward switching hysteresis prevents K=7 -> K=5 thrash on 2-4% transient dips,
        //    while still dropping cleanly when acceptance genuinely collapses (>6% gap).
        let mut ctrl = DsparkController::new();
        for _ in 0..8 {
            ctrl.observe_dspark_step_mode(
                DsparkSamplingMode::Greedy,
                7,
                7,
                [0.95; DSPARK_MAX_K],
                12_000,
            );
            ctrl.observe_dspark_step_mode(
                DsparkSamplingMode::Greedy,
                5,
                5,
                [0.95; DSPARK_MAX_K],
                10_800,
            );
        }
        ctrl.look_budget_us = 0.0;
        assert_eq!(
            ctrl.choose_b1_width_capped(DsparkSamplingMode::Greedy, 7, 7),
            7,
            "high-acceptance B=1 must lock onto K=7"
        );
        // One transient dip on depth 5 (5/7 accepted): K=5 edges ahead by <6% -> hysteresis keeps K=7!
        ctrl.observe_dspark_step_mode(
            DsparkSamplingMode::Greedy,
            7,
            5,
            [0.9; DSPARK_MAX_K],
            12_000,
        );
        ctrl.look_budget_us = 0.0;
        assert_eq!(
            ctrl.choose_b1_width_capped(DsparkSamplingMode::Greedy, 7, 7),
            7,
            "1.06x downward hysteresis must hold K=7 across a single-step transient dip"
        );
        // Sustained collapse on depths 5..6 (many consecutive 5/7 steps) exceeds 1.06x -> drops to K=5!
        for _ in 0..12 {
            ctrl.observe_dspark_step_mode(
                DsparkSamplingMode::Greedy,
                7,
                5,
                [0.9; DSPARK_MAX_K],
                12_000,
            );
        }
        ctrl.look_budget_us = 0.0;
        assert_eq!(
            ctrl.choose_b1_width_capped(DsparkSamplingMode::Greedy, 7, 7),
            5,
            "sustained tail collapse (>6% gap) must cleanly step down from K=7 to K=5"
        );

        // 2. Calibrated high_slope = 200.0 selects K=7 on high-acceptance c64 coding both on
        //    the analytical fallback and with live measured 4x RTX PRO 6000 bucket timings
        //    (`51.5 ms` at `local_b=96` vs `57.8 ms` at `local_b=128`).
        let mut dp_ctrl = DsparkController::new();
        for i in 0..16 {
            let acc = if i % 4 == 0 { 6 } else { 7 };
            dp_ctrl.observe_dp_batch_acceptance(7, &[acc; 8], false);
        }
        let k_c64_analytic = dp_ctrl.choose_dp_adaptive_dspark_k_capped(
            64,
            16,
            4,
            1024,
            4096,
            0,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_c64_analytic, 7,
            "calibrated high_slope=200.0 must select K=7 on high-acceptance c64 coding, got {k_c64_analytic}"
        );

        let mut dp_measured = DsparkController::new();
        for _ in 0..3 {
            dp_measured.observe_dp_step_bucket(96, 0, 51_500.0);
            dp_measured.observe_dp_step_bucket(128, 0, 57_800.0);
        }
        for i in 0..16 {
            let acc = if i % 2 == 0 { 7 } else { 6 };
            dp_measured.observe_dp_batch_acceptance(7, &[acc; 8], false);
        }
        let k_c64_measured = dp_measured.choose_dp_adaptive_dspark_k_capped(
            64,
            16,
            4,
            1024,
            4096,
            0,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_c64_measured, 7,
            "measured 51.5ms/57.8ms c64 timings must select K=7, got {k_c64_measured}"
        );
    }

    #[test]
    fn wave46c_narrow_tp4_cliff_pricing_protects_c16_c64_and_selects_k3_on_ctx32k() {
        // (a) High-acceptance c16 coding (`5.3+ tok/step` at K=7) MUST keep K=7 (or K=5 on cold start),
        //     both before and after measuring realistic Narrow-TP4 / Wide-DP4 timings!
        let mut c16_high = DsparkController::new();
        // Cold-start cb=0 starts at K=5 (never prematurely trapped at K=3 before observing depths 3..5).
        let cold_c16 = c16_high.choose_dp_adaptive_dspark_k_capped(
            16,
            4,
            4,
            1024,
            4096,
            0,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            cold_c16, 5,
            "cold-start c16 cb=0 must stay at K=5 so depths 3..5 are observed, got {cold_c16}"
        );
        // Feed ~5.4 tok/step empirical acceptance (~88-90% per depth -> 5-7 accepted drafts out of 7).
        let high_acc_16 = [7, 7, 7, 7, 7, 7, 6, 5, 4, 4, 3, 2, 2, 1, 0, 0];
        for _ in 0..16 {
            c16_high.observe_dp_batch_acceptance(7, &high_acc_16, false);
        }
        assert!(
            c16_high.expected_committed_tokens_for(7, false) >= 5.2,
            "test setup should represent >=5.2 tok/step high-acceptance c16 coding, got {:.2}",
            c16_high.expected_committed_tokens_for(7, false)
        );
        let k_c16_unmeas = c16_high.choose_dp_adaptive_dspark_k_capped(
            16,
            4,
            4,
            1024,
            4096,
            0,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert!(
            matches!(k_c16_unmeas, 5 | 7),
            "high-acceptance c16 coding (cb=0, unmeasured) must keep K=5/7, got {k_c16_unmeas}"
        );
        for _ in 0..3 {
            c16_high.observe_dp_step_bucket(16, 0, 20_000.0);
            c16_high.observe_dp_step_bucket(24, 0, 25_000.0);
            c16_high.observe_dp_step_bucket(32, 0, 27_000.0);
            c16_high.observe_dp_step_bucket(16, 2, 25_000.0);
            c16_high.observe_dp_step_bucket(24, 2, 35_000.0);
            c16_high.observe_dp_step_bucket(32, 2, 38_000.0);
        }
        let k_c16_cb0_meas = c16_high.choose_dp_adaptive_dspark_k_capped(
            16,
            4,
            4,
            1024,
            4096,
            0,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_c16_cb0_meas, 7,
            "high-acceptance c16 coding (cb=0, measured 20/25/27ms) must select K=7, got {k_c16_cb0_meas}"
        );
        let k_c16_cb2_meas = c16_high.choose_dp_adaptive_dspark_k_capped(
            16,
            4,
            4,
            1024,
            4096,
            2,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_c16_cb2_meas, 7,
            "high-acceptance c16 coding (cb=2, measured 25/35/38ms) must keep K=7, got {k_c16_cb2_meas}"
        );

        // (b) High-acceptance c64 (`4.7+ tok/step` at K=7) MUST keep K=7 with live 51.5ms/57.8ms timings!
        let mut c64_high = DsparkController::new();
        for _ in 0..3 {
            c64_high.observe_dp_step_bucket(96, 0, 51_500.0);
            c64_high.observe_dp_step_bucket(128, 0, 57_800.0);
        }
        // Geometric p ~ 0.85 -> E[7] ~ 4.85 tok/step!
        let acc_c64 = [7, 7, 7, 7, 7, 7, 6, 5, 4, 3, 2, 2, 1, 1, 0, 0];
        for _ in 0..16 {
            c64_high.observe_dp_batch_acceptance(7, &acc_c64, false);
        }
        assert!(
            c64_high.expected_committed_tokens_for(7, false) >= 4.7,
            "test setup should represent >=4.7 tok/step c64 coding, got {:.2}",
            c64_high.expected_committed_tokens_for(7, false)
        );
        let k_c64 = c64_high.choose_dp_adaptive_dspark_k_capped(
            64,
            16,
            4,
            1024,
            4096,
            0,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_c64, 7,
            "high-acceptance c64 (4.7+ tok/step, 51.5ms/57.8ms) must keep K=7, got {k_c64}"
        );

        // (c) Low-acceptance ctx32k (`16` agents, `cb=2`, `avg_tok ~ 2.9`) cleanly selects `K=3`
        //     (`b=64` Narrow-TP4 `~25ms`) over `K=5` (`b=96` Wide-DP4 `~35ms`) and `K=7` (`b=128 ~38ms`),
        //     BOTH when only Wide-DP4 `K=5` has been measured AND once Narrow-TP4 `K=3` is measured!
        let mut ctx32k = DsparkController::new();
        // ~2.9 committed tok/step (~1.9 accepted drafts out of 5).
        let low_acc_16 = [5, 5, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0];
        for _ in 0..16 {
            ctx32k.observe_dp_batch_acceptance(5, &low_acc_16, true);
        }
        let exp5 = ctx32k.expected_committed_tokens_for(5, true);
        assert!(
            (2.7..=3.2).contains(&exp5),
            "test setup should represent ~2.9 tok/step ctx32k acceptance, got {exp5:.2}"
        );
        // Only Wide-DP4 K=5 (`local_b=24 -> b_global=96`, 35ms) measured so far: cliff prior must
        // immediately evaluate K=3 (`local_b=16 -> b_global=64` Narrow-TP4) instead of staying stuck on K=5!
        for _ in 0..3 {
            ctx32k.observe_dp_step_bucket(24, 2, 35_000.0);
        }
        let k_ctx32k_prior = ctx32k.choose_dp_adaptive_dspark_k_capped(
            16,
            4,
            4,
            1024,
            4096,
            2,
            true,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_ctx32k_prior, 3,
            "ctx32k (16 agents, cb=2, ~2.9 tok/step) with only K=5=35ms measured must evaluate K=3, got {k_ctx32k_prior}"
        );
        // Once Narrow-TP4 K=3 (25ms) and Wide-DP4 K=5/K=7 (35ms/38ms) are all measured, K=3 wins decisively!
        for _ in 0..3 {
            ctx32k.observe_dp_step_bucket(16, 2, 25_000.0);
            ctx32k.observe_dp_step_bucket(32, 2, 38_000.0);
        }
        let k_ctx32k_measured = ctx32k.choose_dp_adaptive_dspark_k_capped(
            16,
            4,
            4,
            1024,
            4096,
            2,
            true,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_ctx32k_measured, 3,
            "ctx32k (16 agents, cb=2, ~2.9 tok/step, 25ms vs 35ms/38ms) must pick K=3 Narrow-TP4, got {k_ctx32k_measured}"
        );
        // Verify c8 (`nb=8, max_rank_cnt=2`) stays completely unaffected and picks K=7 on high acceptance!
        let mut c8_ctrl = DsparkController::new();
        for _ in 0..12 {
            c8_ctrl.observe_dp_batch_acceptance(7, &high_acc_16, false);
        }
        let k_c8 = c8_ctrl.choose_dp_adaptive_dspark_k_capped(
            8,
            2,
            4,
            1024,
            4096,
            0,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_c8, 7,
            "c8 (b_global=64 Narrow-TP4 at K=7) must stay at K=7, got {k_c8}"
        );
    }

    #[test]
    fn c64_cb0_does_not_poison_ctx32k_cb2_carryover() {
        let mut ctrl = DsparkController::new();
        // Simulate 100 steps of high-acceptance short-context `c64` (`cb = 0`, greedy, E[7] ~ 5.5).
        let c64_outcomes: Vec<(usize, usize)> = vec![(7, 7); 12]
            .into_iter()
            .chain(vec![(7, 5); 4])
            .collect();
        for _ in 0..100 {
            let _ = ctrl.choose_dp_adaptive_dspark_k_capped(
                64,
                16,
                4,
                1024,
                4096,
                0,
                false,
                false,
                DSPARK_DEFAULT_MAX_K,
            );
            ctrl.observe_dp_batch_acceptance_varlen_cb(&c64_outcomes, 0, false);
        }
        assert!(
            ctrl.expected_committed_tokens_for_cb(7, 0, false) >= 5.5,
            "c64 cb=0 acceptance should be high"
        );
        // Now immediately transition to `ctx32k` (`cb = 2`, 16 agents, greedy):
        // 1) cb=2 calibrator must remain unpoisoned by c64 (`E[5]` at initial prior, not 5.5+).
        assert!(
            ctrl.expected_committed_tokens_for_cb(5, 2, false) < 4.5,
            "ctx32k cb=2 must NOT inherit c64 cb=0 acceptance, got {:.2}",
            ctrl.expected_committed_tokens_for_cb(5, 2, false)
        );
        // 2) After measuring Wide-DP4 `K=5` (`local_b=24 -> 38ms`), step 2 on `cb=2` MUST trigger
        //    `early_narrow_probe` to measure Narrow-TP4 `K=3` (`local_b=16`) even though global
        //    `dp_adaptive_steps` is already > 100!
        for _ in 0..3 {
            ctrl.observe_dp_step_bucket(24, 2, 38_000.0);
        }
        let k_step1 = ctrl.choose_dp_adaptive_dspark_k_capped(
            16,
            4,
            4,
            1024,
            4096,
            2,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        let k_step2 = ctrl.choose_dp_adaptive_dspark_k_capped(
            16,
            4,
            4,
            1024,
            4096,
            2,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert!(
            k_step1 == 3 || k_step2 == 3,
            "ctx32k cb=2 must probe Narrow-TP4 K=3 within first 2 steps after c64, got step1={k_step1} step2={k_step2}"
        );
    }

    #[test]
    fn wave56a_high_c_stochastic_512_and_1024_cold_start_does_not_lock_to_k0() {
        // 1. Cold-start C=512 stochastic with top_p=0.95 (cb=0): probes K=5 so full-depth acceptance
        //    and `local_b=768` timing are measured before adapting!
        let mut ctrl_512 = DsparkController::new();
        let k_512_cb0 = ctrl_512.choose_dp_adaptive_dspark_k_capped(
            512,
            128,
            4,
            1024,
            4096,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_512_cb0, 5,
            "cold-start C=512 stochastic top_p (cb=0) must measure K=5, got {k_512_cb0}"
        );

        // 2. Cold-start C=1024 stochastic with top_p=0.95 (cb=0): probes K=3 so full-depth acceptance
        //    and `local_b=1024` timing are measured before adapting!
        let mut ctrl_1024 = DsparkController::new();
        let k_1024_cb0 = ctrl_1024.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            1024,
            4096,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_1024_cb0, 3,
            "cold-start C=1024 stochastic top_p (cb=0) must measure K=3, got {k_1024_cb0}"
        );

        // 3. Even at cb=1 (4k..16k context) on cold start, C=1024 probes K=3 and C=512 probes K=5
        //    rather than blindly locking to K=0 before measuring the bucket!
        let mut ctrl_1024_cb1 = DsparkController::new();
        let k_1024_cb1 = ctrl_1024_cb1.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            1024,
            4096,
            1,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_1024_cb1, 3,
            "cold-start C=1024 stochastic top_p (cb=1) must probe K=3 before ever choosing K=0"
        );
        let mut ctrl_512_cb1 = DsparkController::new();
        let k_512_cb1 = ctrl_512_cb1.choose_dp_adaptive_dspark_k_capped(
            512,
            128,
            4,
            1024,
            4096,
            1,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_512_cb1, 5,
            "cold-start C=512 stochastic top_p (cb=1) must probe K=5 before ever choosing K=0, got {k_512_cb1}"
        );

        // 4. Once real high-acceptance C=1024 timings are measured (e.g. K=0=60ms vs K=3=130ms,
        //    draft=18ms, E[3]=3.04 -> 3.04/148ms > 1.0/60ms), K=3 stays locked!
        for _ in 0..3 {
            ctrl_1024.observe_dp_step_bucket(256, 0, 60_000.0);
            ctrl_1024.observe_dp_step_bucket(512, 0, 90_000.0);
            ctrl_1024.observe_dp_step_bucket(768, 0, 112_000.0);
            ctrl_1024.observe_dp_step_bucket(1024, 0, 130_000.0);
            ctrl_1024.observe_dp_draft_bucket(256, 7_000.0);
            ctrl_1024.observe_dp_draft_bucket(512, 12_500.0);
            ctrl_1024.observe_dp_draft_bucket(768, 18_000.0);
        }
        for _ in 0..8 {
            ctrl_1024.observe_dp_batch_acceptance(3, &[3, 3, 3, 3, 2, 2], true);
        }
        let k_1024_meas = ctrl_1024.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            1024,
            4096,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_1024_meas, 3,
            "measured C=1024 with strong acceptance must select K=3, got {k_1024_meas}"
        );
    }

    #[test]
    fn wave58a_c1024_superbatch_probes_and_locks_k5() {
        // Under Wave 58A Super-Batch (`local_cap = 2048`, `scratch_max_batch = 8192`), C=1024
        // (`max_rank_cnt = 256`) fits K=5 (`local_b = 1536 <= 2048`, `b_global = 6144 <= 8192`)
        // and MUST probe K=5 on cold start at both cb=0 and cb=1!
        let mut ctrl_cb0 = DsparkController::new();
        let k_cold_cb0 = ctrl_cb0.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_cold_cb0, 5,
            "Wave 58A cold-start C=1024 (local_cap=2048, global=8192, cb=0) must probe K=5, got {k_cold_cb0}"
        );

        let mut ctrl_cb1 = DsparkController::new();
        let k_cold_cb1 = ctrl_cb1.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            2048,
            8192,
            1,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_cold_cb1, 5,
            "Wave 58A cold-start C=1024 (local_cap=2048, global=8192, cb=1) must probe K=5, got {k_cold_cb1}"
        );

        // With single-pass graphed draft (~6 ms) and weight-stationary Super-Batch MoE verify
        // (~165 ms at local_b=1536 vs ~130 ms at local_b=1024) + strong acceptance, K=5 wins!
        for _ in 0..3 {
            ctrl_cb0.observe_dp_step_bucket(256, 0, 60_000.0);
            ctrl_cb0.observe_dp_step_bucket(512, 0, 88_000.0);
            ctrl_cb0.observe_dp_step_bucket(768, 0, 110_000.0);
            ctrl_cb0.observe_dp_step_bucket(1024, 0, 130_000.0);
            ctrl_cb0.observe_dp_step_bucket(1536, 0, 165_000.0);
            ctrl_cb0.observe_dp_draft_bucket(1280, 6_000.0);
            ctrl_cb0.observe_dp_draft_bucket(768, 5_500.0);
        }
        for _ in 0..8 {
            ctrl_cb0.observe_dp_batch_acceptance(5, &[5, 5, 5, 4, 4, 5], true);
        }
        let k_meas = ctrl_cb0.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_meas, 5,
            "Wave 58A measured C=1024 with strong acceptance and 6ms single-pass draft must select K=5, got {k_meas}"
        );
    }

    #[test]
    fn wave60a_k7_up_to_512_and_c2048_c4096_cold_probe_and_trunc_block() {
        // 1. Truncated block schedule across default (>1024), opt-in `=all` (>512), and opt-out `=0`.
        assert_eq!(dspark_dp_block_for_k_with_threshold(1024, 3, 1024), 5);
        assert_eq!(dspark_dp_block_for_k_with_threshold(1024, 1, 1024), 5);
        assert_eq!(dspark_dp_block_for_k_with_threshold(2048, 3, 1024), 3);
        assert_eq!(dspark_dp_block_for_k_with_threshold(2048, 2, 1024), 3);
        assert_eq!(dspark_dp_block_for_k_with_threshold(4096, 1, 1024), 1);
        assert_eq!(dspark_dp_block_for_k_with_threshold(512, 7, 1024), 7);
        assert_eq!(dspark_dp_block_for_k_with_threshold(768, 3, 512), 3);
        assert_eq!(dspark_dp_block_for_k_with_threshold(768, 1, 512), 1);
        assert_eq!(dspark_dp_block_for_k_with_threshold(512, 3, 512), 5);
        assert_eq!(dspark_dp_block_for_k_with_threshold(2048, 3, usize::MAX), 5);
        assert_eq!(dspark_dp_block_for_k_with_threshold(4096, 1, usize::MAX), 5);

        // 2. High-acceptance C=128/256/512 unlock K=7, while C=576 stays capped at K<=5.
        let mut ctrl_k7 = DsparkController::new();
        for _ in 0..12 {
            ctrl_k7.observe_dp_batch_acceptance(7, &[7, 7, 7, 7, 7, 7, 6, 7], false);
        }
        for (nb, mr) in [(128, 32), (256, 64), (512, 128)] {
            let k = ctrl_k7.choose_dp_adaptive_dspark_k_capped(
                nb,
                mr,
                4,
                2048,
                8192,
                0,
                false,
                false,
                DSPARK_DEFAULT_MAX_K,
            );
            assert_eq!(
                k, 7,
                "Wave 60A high-acceptance C={nb} (mr={mr}) must unlock K=7, got {k}"
            );
        }
        let k_576 = ctrl_k7.choose_dp_adaptive_dspark_k_capped(
            576,
            144,
            4,
            2048,
            8192,
            0,
            false,
            false,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_576, 5,
            "C=576 (>512) must remain capped at K=5, got {k_576}"
        );

        // 3. Cold-start C=2048 (`mr=512`, `local_cap=2048`, `global=8192`) MUST probe K=3 at both cb=0 and cb=1!
        for cb in [0, 1] {
            let mut ctrl_2048 = DsparkController::new();
            let k_2048 = ctrl_2048.choose_dp_adaptive_dspark_k_capped(
                2048,
                512,
                4,
                2048,
                8192,
                cb,
                true,
                true,
                DSPARK_DEFAULT_MAX_K,
            );
            assert_eq!(
                k_2048, 3,
                "Wave 60A cold-start C=2048 (cb={cb}) must probe K=3, got {k_2048}"
            );
        }

        // 4. Cold-start C=4096 (`mr=1024`, `local_cap=2048`, `global=8192`) MUST probe K=1 at both cb=0 and cb=1!
        for cb in [0, 1] {
            let mut ctrl_4096 = DsparkController::new();
            let k_4096 = ctrl_4096.choose_dp_adaptive_dspark_k_capped(
                4096,
                1024,
                4,
                2048,
                8192,
                cb,
                true,
                true,
                DSPARK_DEFAULT_MAX_K,
            );
            assert_eq!(
                k_4096, 1,
                "Wave 60A cold-start C=4096 (cb={cb}) must probe K=1, got {k_4096}"
            );
        }

        // 5. Measured C=2048 with truncated `block=3` draft (`1,536` local draft toks ~14ms) and
        //    Super-Batch verify (`local_b=2048` ~185ms vs `local_b=512` ~78ms) locks K=3!
        let mut ctrl_2048_meas = DsparkController::new();
        for _ in 0..3 {
            ctrl_2048_meas.observe_dp_step_bucket(512, 0, 78_000.0);
            ctrl_2048_meas.observe_dp_step_bucket(1024, 0, 118_000.0);
            ctrl_2048_meas.observe_dp_step_bucket(1536, 0, 152_000.0);
            ctrl_2048_meas.observe_dp_step_bucket(2048, 0, 185_000.0);
            ctrl_2048_meas.observe_dp_draft_bucket(1536, 14_000.0);
            ctrl_2048_meas.observe_dp_draft_bucket(512, 5_000.0);
        }
        for _ in 0..8 {
            ctrl_2048_meas.observe_dp_batch_acceptance(3, &[3, 3, 3, 3, 2, 3], true);
        }
        let k_2048_meas = ctrl_2048_meas.choose_dp_adaptive_dspark_k_capped(
            2048,
            512,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_2048_meas, 3,
            "Wave 60A measured C=2048 with truncated block=3 draft must lock K=3, got {k_2048_meas}"
        );

        // 6. Measured C=4096 with single-pass truncated `block=1` draft (`1,024` local draft toks ~6ms)
        //    and Super-Batch verify (`local_b=2048` ~185ms vs `local_b=1024` ~118ms) locks K=1!
        let mut ctrl_4096_meas = DsparkController::new();
        for _ in 0..3 {
            ctrl_4096_meas.observe_dp_step_bucket(1024, 0, 118_000.0);
            ctrl_4096_meas.observe_dp_step_bucket(2048, 0, 185_000.0);
            ctrl_4096_meas.observe_dp_draft_bucket(1024, 6_000.0);
        }
        for _ in 0..8 {
            ctrl_4096_meas.observe_dp_batch_acceptance(1, &[1, 1, 1, 1, 1, 0], true);
        }
        let k_4096_meas = ctrl_4096_meas.choose_dp_adaptive_dspark_k_capped(
            4096,
            1024,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k_4096_meas, 1,
            "Wave 60A measured C=4096 with single-pass block=1 draft must lock K=1, got {k_4096_meas}"
        );
    }

    #[test]
    fn wave63b_cumq_prune_c1024_bimodal_steps_down_and_skips_high_conf() {
        let ep_size = 4usize;
        let per_rank = 256usize;
        let nb = ep_size * per_rank;
        let owners: Vec<usize> = (0..nb).map(|i| i / per_rank).collect();
        let base_vl = vec![6usize; nb]; // K=5 -> local_b = 1536
        let targets = [(1280usize, 0.85f32), (1024usize, 0.69f32)];
        let params = CumQPruneParams::default();

        // 1. Bimodal coding: 176 high-conf streams/rank (q=0.95) + 80 low-conf streams/rank.
        let mut q_bimodal = vec![[0.95f32; DSPARK_MAX_K]; nb];
        for r in 0..ep_size {
            for i in 176..per_rank {
                let s = r * per_rank + i;
                q_bimodal[s] = [0.40, 0.35, 0.30, 0.25, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            }
        }
        let pruned = prune_dspark_lens_by_cum_q(
            &owners, &base_vl, &q_bimodal, ep_size, 1536, &targets, params,
        );
        for r in 0..ep_size {
            let r_sum: usize = (0..per_rank).map(|i| pruned[r * per_rank + i]).sum();
            assert_eq!(
                r_sum, 1280,
                "C=1024 bimodal coding rank {r} should step down 1536 -> 1280, got {r_sum}"
            );
            for i in 0..176 {
                assert_eq!(
                    pruned[r * per_rank + i],
                    6,
                    "high-confidence stream {i} on rank {r} must stay untouched at vl=6"
                );
            }
            let low_trimmed = (176..per_rank)
                .filter(|&i| pruned[r * per_rank + i] < 6)
                .count();
            assert!(
                low_trimmed > 0,
                "low-confidence streams on rank {r} must absorb the 256-token trim"
            );
        }

        // 2. Uniform high-confidence coding (all q = 0.95 -> cum_q[4] = 0.774 > max_drop_prob 0.65):
        //    pruning MUST be skipped completely.
        let q_high = vec![[0.95f32; DSPARK_MAX_K]; nb];
        let unpruned =
            prune_dspark_lens_by_cum_q(&owners, &base_vl, &q_high, ep_size, 1536, &targets, params);
        assert_eq!(
            unpruned, base_vl,
            "all-high-confidence C=1024 batch must skip pruning and keep 1536"
        );
    }

    #[test]
    fn wave63b_cumq_prune_c256_and_c64_k7_step_down() {
        let params = CumQPruneParams::default();

        // C=256, K=7 -> local_b = 64 * 8 = 512 -> steps down to 384.
        let ep_size = 4usize;
        let per_rank_256 = 64usize;
        let nb_256 = ep_size * per_rank_256;
        let owners_256: Vec<usize> = (0..nb_256).map(|i| i % ep_size).collect();
        let base_256 = vec![8usize; nb_256];
        let mut q_256 = vec![[0.93f32; DSPARK_MAX_K]; nb_256];
        for (s, qp) in q_256.iter_mut().enumerate() {
            if (s / ep_size) >= 36 {
                *qp = [0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.0, 0.0, 0.0, 0.0];
            }
        }
        let pruned_256 = prune_dspark_lens_by_cum_q(
            &owners_256,
            &base_256,
            &q_256,
            ep_size,
            512,
            &[(384, 0.82), (256, 0.66)],
            params,
        );
        for r in 0..ep_size {
            let r_sum: usize = (0..nb_256)
                .filter(|&s| owners_256[s] == r)
                .map(|s| pruned_256[s])
                .sum();
            assert_eq!(
                r_sum, 384,
                "C=256 K=7 rank {r} should step down 512 -> 384, got {r_sum}"
            );
        }

        // C=64, K=7 -> local_b = 16 * 8 = 128 -> steps down 1 tier to 96 (11 high-conf streams
        // protected at vl=8, 5 branching streams absorb the 32-token trim).
        let per_rank_64 = 16usize;
        let nb_64 = ep_size * per_rank_64;
        let owners_64: Vec<usize> = (0..nb_64).map(|i| i / per_rank_64).collect();
        let base_64 = vec![8usize; nb_64];
        let mut q_64 = vec![[0.96f32; DSPARK_MAX_K]; nb_64];
        for r in 0..ep_size {
            for i in 11..per_rank_64 {
                q_64[r * per_rank_64 + i] =
                    [0.42, 0.38, 0.32, 0.28, 0.22, 0.18, 0.15, 0.0, 0.0, 0.0, 0.0];
            }
        }
        let pruned_64 = prune_dspark_lens_by_cum_q(
            &owners_64,
            &base_64,
            &q_64,
            ep_size,
            128,
            &[(96, 0.81), (64, 0.65)],
            params,
        );
        for r in 0..ep_size {
            let r_sum: usize = (0..per_rank_64)
                .map(|i| pruned_64[r * per_rank_64 + i])
                .sum();
            assert_eq!(
                r_sum, 96,
                "C=64 K=7 rank {r} should step down 128 -> 96, got {r_sum}"
            );
        }

        // 2-tier step-down: when a large low-confidence tail makes 2 tiers down (`64`, ratio 0.60)
        // strictly beat 1 tier down (`96`, ratio 0.81), the optimizer selects `64`.
        let mut q_64_low = vec![[0.96f32; DSPARK_MAX_K]; nb_64];
        for r in 0..ep_size {
            for i in 6..per_rank_64 {
                q_64_low[r * per_rank_64 + i] =
                    [0.25, 0.20, 0.18, 0.15, 0.12, 0.10, 0.08, 0.0, 0.0, 0.0, 0.0];
            }
        }
        let pruned_64_2tier = prune_dspark_lens_by_cum_q(
            &owners_64,
            &base_64,
            &q_64_low,
            ep_size,
            128,
            &[(96, 0.81), (64, 0.60)],
            params,
        );
        for r in 0..ep_size {
            let r_sum: usize = (0..per_rank_64)
                .map(|i| pruned_64_2tier[r * per_rank_64 + i])
                .sum();
            assert_eq!(
                r_sum, 64,
                "C=64 K=7 with 10/16 low-conf streams should step down 2 tiers 128 -> 64, got {r_sum}"
            );
        }
    }

    #[test]
    fn wave63b_cumq_prune_monotonicity_guards_and_candidate_ratios() {
        // 1. Strict monotonicity, asymmetric ranks, and min_vl=2 / max_drop_prob guards.
        // Rank 0: 4 streams, base_vl = [6, 6, 6, 1] -> sum = 19, cur_bucket = 24, target = 16 (need 3).
        // Rank 1: 2 streams, base_vl = [6, 6] -> sum = 12 (already <= 16, must stay untouched!).
        let owners = [0, 0, 0, 0, 1, 1];
        let base_vl = [6, 6, 6, 1, 6, 6];
        let q_probs = [
            [0.95, 0.95, 0.95, 0.95, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // s0: highest conf
            [0.50, 0.50, 0.50, 0.50, 0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // s1: medium conf
            [0.30, 0.30, 0.30, 0.30, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // s2: lowest conf
            [0.10, 0.10, 0.10, 0.10, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // s3: vl=1 (no drafts)
            [0.10, 0.10, 0.10, 0.10, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // s4 (rank 1)
            [0.10, 0.10, 0.10, 0.10, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // s5 (rank 1)
        ];
        let pruned_min2 = prune_dspark_lens_by_cum_q(
            &owners,
            &base_vl,
            &q_probs,
            2,
            24,
            &[(16, 0.80)],
            CumQPruneParams {
                min_gain_ratio: 1.01,
                max_drop_prob: 0.65,
                min_vl: 2,
            },
        );
        // Rank 0 smallest cum_q tokens (with min_vl=2, so j>=1):
        // s2: j=4 (0.00243), j=3 (0.0081), j=2 (0.027), j=1 (0.09);
        // s1: j=4 (0.03125), j=3 (0.0625)...
        // Top 3 smallest are s2[4], s2[3], s2[2] -> s2 drops from 6 to 3!
        assert_eq!(
            pruned_min2,
            vec![6, 6, 3, 1, 6, 6],
            "must trim strictly lowest cum_q tokens on rank 0, keep vl=1 untouched, and leave under-budget rank 1 untouched"
        );
        assert!(
            pruned_min2[0] >= pruned_min2[1] && pruned_min2[1] >= pruned_min2[2],
            "pruned lengths must be monotonic in stream confidence"
        );

        // Tight max_drop_prob = 0.01 blocks the 3rd trim (s2[2] has cum_q = 0.027 > 0.01).
        let blocked = prune_dspark_lens_by_cum_q(
            &owners,
            &base_vl,
            &q_probs,
            2,
            24,
            &[(16, 0.80)],
            CumQPruneParams {
                min_gain_ratio: 1.01,
                max_drop_prob: 0.01,
                min_vl: 2,
            },
        );
        assert_eq!(
            blocked, base_vl,
            "max_drop_prob guard must block trimming when the need_trim-th token exceeds threshold"
        );

        // min_vl = 2 feasibility guard: requesting target_b = 4 on rank 0 (min possible = 2+2+2+1 = 7)
        // must fail cleanly and return base_vl.
        let infeasible = prune_dspark_lens_by_cum_q(
            &owners,
            &base_vl,
            &q_probs,
            2,
            24,
            &[(4, 0.40)],
            CumQPruneParams {
                min_gain_ratio: 1.01,
                max_drop_prob: 1.0,
                min_vl: 2,
            },
        );
        assert_eq!(
            infeasible, base_vl,
            "infeasible target below min_vl sum must leave base_vl unchanged"
        );

        // 2. Controller candidate lower-bucket pricing (analytic fallback + live measured medians).
        let mut ctrl = DsparkController::new();
        let analytic_cands = ctrl.cumq_candidate_lower_buckets(1536, 256, 0, 4, 6_000.0, 2);
        assert_eq!(
            analytic_cands.len(),
            2,
            "1536 with min_rank_tokens=256 should propose 1280 and 1024"
        );
        assert_eq!(analytic_cands[0].0, 1280, "1 tier below 1536 must be 1280");
        assert_eq!(analytic_cands[1].0, 1024, "2 tiers below 1536 must be 1024");
        assert!(
            analytic_cands[1].1 < analytic_cands[0].1 && analytic_cands[0].1 < 1.0,
            "lower bucket step time ratios must be strictly decreasing and < 1.0"
        );

        for _ in 0..3 {
            ctrl.observe_dp_step_bucket(1536, 0, 154_000.0);
            ctrl.observe_dp_step_bucket(1280, 0, 124_000.0);
            ctrl.observe_dp_step_bucket(1024, 0, 94_000.0);
        }
        let meas_cands = ctrl.cumq_candidate_lower_buckets(1536, 256, 0, 4, 6_000.0, 2);
        // (124_000 + 6_000) / (154_000 + 6_000) = 130 / 160 = 0.8125
        // (94_000 + 6_000) / (154_000 + 6_000) = 100 / 160 = 0.625
        assert!(
            (meas_cands[0].1 - 0.8125).abs() < 1e-4,
            "measured 1280 ratio should be 0.8125, got {}",
            meas_cands[0].1
        );
        assert!(
            (meas_cands[1].1 - 0.625).abs() < 1e-4,
            "measured 1024 ratio should be 0.625, got {}",
            meas_cands[1].1
        );
    }

    #[test]
    fn wave63b_single_wave_cliff_probe_selects_k3_at_c1024() {
        let mut ctrl = DsparkController::new();
        // Step 1: cold start probes K=5 (local_b=1536, 2-wave).
        let k1 = ctrl.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k1, 5,
            "step 1 cold start at C=1024 must probe K=5, got {k1}"
        );
        // Observe real 4x RTX PRO 6000 Max-Q silicon measurements for K=5 (1536 -> 165 ms)
        // and realistic coding acceptance (avg_tok ~3.8 at K=5, ~3.0 at K=3).
        ctrl.observe_dp_step_bucket(1536, 0, 165_000.0);
        ctrl.observe_dp_draft_bucket(1280, 16_000.0);
        for _ in 0..4 {
            ctrl.observe_dp_batch_acceptance(5, &[0, 2, 3, 4, 5, 5], true);
        }
        // Step 2: `early_single_wave_probe` probes K=3 (local_b=1024, 1-wave) because 1024 is unmeasured!
        let k2 = ctrl.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k2, 3,
            "step 2 must probe single-wave boundary K=3 (local_b=1024), got {k2}"
        );
        // Observe real silicon 1-wave times (768 -> 95 ms, 1024 -> 110 ms) vs 2-wave (1536 -> 165 ms).
        for _ in 0..3 {
            ctrl.observe_dp_step_bucket(768, 0, 95_000.0);
            ctrl.observe_dp_step_bucket(1024, 0, 110_000.0);
            ctrl.observe_dp_step_bucket(1536, 0, 165_000.0);
        }
        // Step 3+: controller must automatically lock single-wave K=3 over 2-wave K=5!
        let k3 = ctrl.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k3, 3,
            "with real 110ms (1-wave) vs 165ms (2-wave) cliff, C=1024 must auto-select K=3, got {k3}"
        );
    }

    #[test]
    fn wave69a_single_wave_c1024_selects_k5_and_analytic_respects_strip_limit() {
        // 1. Analytic cost model must NOT add a phantom +16 ms 2-wave cliff for `1536` / `2048`
        //    when `dp_single_wave_limit == 2048`, and MUST add it strictly above the active limit!
        let mut ctrl_2048 = DsparkController::new();
        ctrl_2048.set_dp_single_wave_limit(2048);
        let d_1024_to_1536_sw =
            ctrl_2048.estimated_dp_step_us(1536, 0, 4) - ctrl_2048.estimated_dp_step_us(1024, 0, 4);
        let d_1536_to_2048_sw =
            ctrl_2048.estimated_dp_step_us(2048, 0, 4) - ctrl_2048.estimated_dp_step_us(1536, 0, 4);
        assert!(
            (d_1024_to_1536_sw - 512.0 * 85.0).abs() < 1e-6,
            "single-wave 2048 must have zero cliff at 1024->1536, got delta {d_1024_to_1536_sw}"
        );
        assert!(
            (d_1536_to_2048_sw - 512.0 * 85.0).abs() < 1e-6,
            "single-wave 2048 must have zero cliff at 1536->2048, got delta {d_1536_to_2048_sw}"
        );

        let mut ctrl_1536 = DsparkController::new();
        ctrl_1536.set_dp_single_wave_limit(1536);
        let d_1024_to_1536_1536 =
            ctrl_1536.estimated_dp_step_us(1536, 0, 4) - ctrl_1536.estimated_dp_step_us(1024, 0, 4);
        let d_1536_to_2048_1536 =
            ctrl_1536.estimated_dp_step_us(2048, 0, 4) - ctrl_1536.estimated_dp_step_us(1536, 0, 4);
        assert!(
            (d_1024_to_1536_1536 - 512.0 * 85.0).abs() < 1e-6,
            "single-wave 1536 must have zero cliff at 1024->1536, got {d_1024_to_1536_1536}"
        );
        assert!(
            (d_1536_to_2048_1536 - (512.0 * 85.0 + 16_000.0)).abs() < 1e-6,
            "single-wave 1536 must add +16 ms cliff at 1536->2048, got {d_1536_to_2048_1536}"
        );

        let mut ctrl_1024 = DsparkController::new();
        ctrl_1024.set_dp_single_wave_limit(1024);
        let d_1024_to_1536_legacy =
            ctrl_1024.estimated_dp_step_us(1536, 0, 4) - ctrl_1024.estimated_dp_step_us(1024, 0, 4);
        assert!(
            (d_1024_to_1536_legacy - (512.0 * 85.0 + 16_000.0)).abs() < 1e-6,
            "legacy 1024 limit must retain +16 ms cliff at 1024->1536, got {d_1024_to_1536_legacy}"
        );

        // 2. C=1024 single-wave empirical self-tuning: step 1 probes K=5 (1536), step 2 probes
        //    K=3 (1024) once so BOTH buckets get live timings, then step 3 locks K=5 when
        //    single-wave 1536 (~120 ms) + E[5] (~3.84) beats K=3 (~100 ms) + E[3] (~2.74)!
        let k1 = ctrl_2048.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k1, 5,
            "step 1 cold start at C=1024 must probe K=5, got {k1}"
        );
        ctrl_2048.observe_dp_step_bucket(1536, 0, 120_000.0);
        ctrl_2048.observe_dp_draft_bucket(1280, 6_000.0);
        for _ in 0..6 {
            ctrl_2048.observe_dp_batch_acceptance(5, &[0, 2, 3, 4, 5, 5], true);
        }
        let k2 = ctrl_2048.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k2, 3,
            "step 2 must probe K=3 (1024) once for live A/B measurement, got {k2}"
        );
        for _ in 0..3 {
            ctrl_2048.observe_dp_step_bucket(1024, 0, 100_000.0);
            ctrl_2048.observe_dp_step_bucket(1536, 0, 120_000.0);
        }
        let k3 = ctrl_2048.choose_dp_adaptive_dspark_k_capped(
            1024,
            256,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k3, 5,
            "with single-wave 120 ms (1536) vs 100 ms (1024), C=1024 must lock K=5, got {k3}"
        );

        // 3. When `single_wave_limit == 1536` at C=2048 (max_pad = 2048), step 2 probes the
        //    exact 1-wave boundary K=2 (local_b = 1536) after step 1 measures K=3 (2048).
        let k2048_1 = ctrl_1536.choose_dp_adaptive_dspark_k_capped(
            2048,
            512,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(k2048_1, 3, "step 1 cold start at C=2048 must probe K=3");
        ctrl_1536.observe_dp_step_bucket(2048, 0, 190_000.0);
        ctrl_1536.observe_dp_draft_bucket(1536, 12_000.0);
        for _ in 0..4 {
            ctrl_1536.observe_dp_batch_acceptance(3, &[0, 1, 2, 3], true);
        }
        let k2048_2 = ctrl_1536.choose_dp_adaptive_dspark_k_capped(
            2048,
            512,
            4,
            2048,
            8192,
            0,
            true,
            true,
            DSPARK_DEFAULT_MAX_K,
        );
        assert_eq!(
            k2048_2, 2,
            "with single_wave_limit=1536 at C=2048, step 2 must probe K=2 (1536), got {k2048_2}"
        );
    }
}
