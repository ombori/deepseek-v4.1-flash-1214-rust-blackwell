//! Continuous-batching async inference scheduler with prefix-cached KV management
//! and arena-backed zero-churn decode steps.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use ds_arena::BumpArena;
use ds_config::ds41;
use ds_engram::EngramHasher;
use ds_frontend::DeepSeekTokenizer;
use ds_weights::SafetensorsStore;
use tracing::{error, info};

/// Runtime-agnostic stats fanout built on `flume` (zero Tokio dependency).
#[derive(Clone, Default)]
struct StatsBus {
    subs: Arc<Mutex<Vec<flume::Sender<RequestStats>>>>,
}

impl StatsBus {
    fn subscribe(&self) -> flume::Receiver<RequestStats> {
        let (tx, rx) = flume::bounded(8192);
        self.subs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(tx);
        rx
    }

    fn send(&self, stats: &RequestStats) {
        let mut subs = self.subs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        subs.retain(|tx| match tx.try_send(stats.clone()) {
            Ok(()) | Err(flume::TrySendError::Full(_)) => true,
            Err(flume::TrySendError::Disconnected(_)) => false,
        });
    }
}

use crate::dspark_control::DsparkAvailability;
use crate::image_prefix::{ImageInterner, ImageSpan};
use crate::kv_cache::{KV_BLOCK_TOKENS, PagedKvAllocator, block_keys};
use crate::lane::{self, Lane, SeqPhase, seq_phase};
use crate::metrics::{EngineMetrics, RequestCompletion};
use crate::nums::{count_i32, idx_usize, size_f64, total_u64, wide_f64};
use crate::prefix_policy::PrefixView;
use crate::model::{
    CacheSlidePendingJump, DsparkBatchItem, DsparkSlotWindowState,
    GB300_ACTUAL_MAX_CONTEXT_TOKENS, Gb300ModelRunner, cacheslide, init_rng_state,
    prefill_chunk_dspark_seeded_tail,
};
use crate::suffix_draft::{
    DEFAULT_FLEET_CORPUS_MAX_TOKENS, FLEET_CORPUS_SEPARATOR, FLEET_MAX_SINGLE_INGEST_TOKENS,
    FLEET_MIN_INGEST_TOKENS, FleetCorpusSa, SuffixDrafter, fleet_corpus_enabled,
};

/// Maximum number of active tenant (`cache_salt`) scopes retained in [`FleetCorpusPool`]
/// (`<= 16` scopes -> `<= 320 MiB` host RAM, `0 B` GPU VRAM).
const FLEET_CORPUS_MAX_TENANTS: usize = 16;

/// Bounded LRU pool of tenant-scoped [`FleetCorpusSa`] corpora keyed by `req.cache_salt`.
///
/// Entries are kept in MRU-first order (`entries[0]` is most recently ingested); eviction
/// drops the least recently used tenant from the back once `entries.len() == max_tenants`.
#[derive(Debug)]
struct FleetCorpusPool {
    max_tenants: usize,
    max_window_tokens: usize,
    entries: Vec<(Option<String>, FleetCorpusSa)>,
}

impl FleetCorpusPool {
    fn new() -> Self {
        Self::with_limits(FLEET_CORPUS_MAX_TENANTS, DEFAULT_FLEET_CORPUS_MAX_TOKENS)
    }

    fn with_limits(max_tenants: usize, max_window_tokens: usize) -> Self {
        let cap = max_tenants.max(1);
        Self {
            max_tenants: cap,
            max_window_tokens,
            entries: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn get(&self, cache_salt: Option<&str>) -> Option<&FleetCorpusSa> {
        self.entries
            .iter()
            .find(|(salt, _)| salt.as_deref() == cache_salt)
            .map(|(_, corpus)| corpus)
    }

    fn ingest(&mut self, cache_salt: Option<&str>, tokens: &[u32]) -> bool {
        if tokens.len() < FLEET_MIN_INGEST_TOKENS {
            return false;
        }
        if let Some(idx) = self
            .entries
            .iter()
            .position(|(salt, _)| salt.as_deref() == cache_salt)
        {
            self.entries[..=idx].rotate_right(1);
            return self.entries[0].1.ingest_segment(tokens);
        }
        let mut corpus = FleetCorpusSa::new(self.max_window_tokens);
        if !corpus.ingest_segment(tokens) {
            return false;
        }
        while self.entries.len() >= self.max_tenants {
            self.entries.pop();
        }
        self.entries
            .insert(0, (cache_salt.map(str::to_owned), corpus));
        true
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn contains(&self, cache_salt: Option<&str>) -> bool {
        self.get(cache_salt).is_some()
    }
}

/// Whether greedy draft verification halts on `ds41::EOS_TOKEN_ID`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EosPolicy {
    StopOnEos,
    IgnoreEos,
}

/// Exact greedy speculative verification over target argmax predictions `target_preds` (`len == 1 + k`)
/// and proposed `draft` tokens (`len == k`).
///
/// Always commits `target_preds[0]`, then accepts each `draft[i]` iff `target_preds[i] == draft[i]`
/// (continuing to `target_preds[i + 1]`), stopping immediately on EOS (unless `EosPolicy::IgnoreEos`),
/// `max_emit`, or the first mismatch. Because every committed token is an exact target argmax
/// conditioned on the exact committed prefix, output is 100% bit-identical to plain greedy decode.
#[must_use]
pub(crate) fn verify_greedy_draft_tokens(
    target_preds: &[u32],
    draft: &[u32],
    max_emit: usize,
    eos_policy: EosPolicy,
) -> (Vec<u32>, usize) {
    let k = draft.len();
    let vlen = target_preds.len().min(k + 1);
    let mut emitted = Vec::with_capacity(vlen);
    let mut n_accepted = 0usize;
    for (idx, &pred) in target_preds.iter().take(vlen).enumerate() {
        emitted.push(pred);
        let is_eos = eos_policy == EosPolicy::StopOnEos && pred == ds41::EOS_TOKEN_ID;
        if is_eos || emitted.len() >= max_emit {
            break;
        }
        if idx < k && pred == draft[idx] {
            n_accepted += 1;
        } else {
            break;
        }
    }
    (emitted, n_accepted)
}

static NEXT_UNSEEDED_RNG: AtomicU64 = AtomicU64::new(0xD1B5_4A32_D192_ED03u64);

#[inline]
fn seed_sequence_rng(seed: Option<u64>) -> u64 {
    let mut fallback = if seed.is_none() {
        NEXT_UNSEEDED_RNG.fetch_add(0x9E37_79B9_7F4A_7C15, AtomicOrdering::Relaxed)
    } else {
        0
    };
    init_rng_state(seed, &mut fallback)
}

/// Which engine a handle serves, and therefore how much GPU the request path touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new engine mode must be wired into admission, KV and startup here, not wildcarded"
)]
pub enum EngineMode {
    /// Full 40-layer DeepSeek-V4.1-Flash-1214 on GB300 `HBM3e` + Grace C2C UVA.
    Gb300Full,
    /// Real Layer-0 DeepSeek-V4.1 SM103 GPU execution (<1.2 GiB HBM, safe alongside vllm-current).
    Gb300Probe,
    /// Deterministic coding-agent mock stream (zero GPU memory; tests Responses API + concurrency).
    Mock,
}

/// One admission request: already-tokenized prompt plus its sampling and tool settings.
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    /// Caller-supplied id, echoed in stats so a client can correlate a stream with its reciept.
    pub request_id: String,
    /// Formatted prompt tokens, including the native `DeepSeek` chat/tool prefix.
    pub prompt_tokens: Vec<u32>,
    /// Output budget; shares the native context window with `prompt_tokens`.
    pub max_output_tokens: usize,
    /// Sampling temperature; `0.0` selects greody decode.
    pub temperature: f32,
    /// Nucleus cut for non-greody sampling.
    pub top_p: f32,
    /// Explicit RNG seed, or `None` to draw one from the process counter.
    pub seed: Option<u64>,
    /// Whether EOS is ignored so a scripted completion runs to its budget.
    pub ignore_eos: bool,
    /// Whether the prompt carries tool definitions (drives DSML tool-call parsing).
    pub has_tools: bool,
    /// Whether the caller expects `think` reasoning before the answer.
    pub thinking_enabled: bool,
    /// Pre-encoded images whose aligner spans are spliced into the prompt.
    pub images: Vec<ds_frontend::PreparedImage>,
    /// Optional JSON / JSON-Schema structured-output constraint (`response_format` / `text.format` / `guided_json`).
    pub structured_output: Option<ds_frontend::StructuredOutputSpec>,
    /// Optional prefix-cache partition salt (`None` shares only with `None`).
    pub cache_salt: Option<String>,
    /// Optional sorted token IDs strictly suppressed via `logit_bias: -100`.
    pub suppressed_tokens: Vec<u32>,
    /// Optional tokenized predicted output (`prediction` API field, `<= 32,768` tokens)
    /// used to seed `SuffixDrafter`'s zero-GPU-cost `PredictionIndex` on greedy streams.
    pub prediction_tokens: Option<Vec<u32>>,
}

/// Native checkpoint context window (`config.json` `max_position_embeddings`).
/// Reported for diagnostics only; the enforced bound is
/// `GB300_ACTUAL_MAX_CONTEXT_TOKENS`, which now equals it. The retired Stage 1 8K
/// admission bound no longer exists anywhere in this crate.
const NATIVE_CHECKPOINT_CONTEXT_TOKENS: usize = 1_048_576;

/// Returns the enforced per-request context bound (`prompt_tokens + max_output_tokens`)
/// for `mode`, or `None` for `EngineMode::Mock` which allocates no GPU KV buffers.
#[inline]
pub fn actual_max_context_tokens(mode: EngineMode) -> Option<usize> {
    match mode {
        EngineMode::Gb300Full | EngineMode::Gb300Probe => Some(GB300_ACTUAL_MAX_CONTEXT_TOKENS),
        EngineMode::Mock => None,
    }
}

/// Output budget a request can still decode inside its KV window after its prompt.
///
/// This is the *only* output-length limit the real engines impose: the native checkpoint
/// context (`1_048_576` tokens) shared between prompt and generation. There is no smaller
/// default cap, model output ceiling, or per-endpoint budget anywhere in the workspace —
/// an omitted `max_output_tokens` means "all remaining context". `Mock` allocates no KV
/// buffers and its scripted completion is already bounded by the script, so it reports
/// `usize::MAX` (bounded completion, unbounded budget).
#[inline]
pub fn available_output_tokens(mode: EngineMode, prompt_tokens: usize) -> usize {
    match actual_max_context_tokens(mode) {
        Some(max_ctx) => max_ctx.saturating_sub(prompt_tokens),
        None => usize::MAX,
    }
}

/// Overflow-safe admission check for `prompt_tokens + max_output_tokens` against the
/// GB300 real-engine context capacity (`1_048_576` tokens, full native checkpoint context).
/// Preserves `Mock` mode where no GPU KV buffers are allocated.
///
/// # Errors
///
/// Returns the admission message when the pair overflows `usize` or exceeds the real-engine
/// context bound; `Mock` mode always admits.
pub fn validate_admission_bounds(
    mode: EngineMode,
    prompt_tokens: usize,
    max_output_tokens: usize,
) -> std::result::Result<(), String> {
    let Some(max_ctx) = actual_max_context_tokens(mode) else {
        return Ok(());
    };
    match prompt_tokens.checked_add(max_output_tokens) {
        None => Err(format!(
            "context length overflow: prompt_tokens ({prompt_tokens}) + max_output_tokens ({max_output_tokens}) overflows usize; real-engine limit is {max_ctx} tokens (native checkpoint context is {NATIVE_CHECKPOINT_CONTEXT_TOKENS})"
        )),
        Some(total) if total > max_ctx => Err(format!(
            "context length exceeded: prompt_tokens ({prompt_tokens}) + max_output_tokens ({max_output_tokens}) = {total} exceeds real-engine limit of {max_ctx} tokens (native checkpoint context is {NATIVE_CHECKPOINT_CONTEXT_TOKENS})"
        )),
        Some(_) => Ok(()),
    }
}

#[inline]
pub(crate) fn effective_cached_tokens(mode: EngineMode, matched_cached_tokens: usize) -> usize {
    match cached_token_reporting(mode) {
        CachedTokenReporting::Withold => 0,
        CachedTokenReporting::Report => matched_cached_tokens,
    }
}

/// Whether a cache hit that the allocator matched may be *reported* to the client.
///
/// This is an explicit policy, not an invariant. Two facts conflict today and the
/// code cannot decide them by itself:
///
/// - `Gb300Full` does not pass `kv_blocks` into `Gb300ModelRunner`, and the runner
///   starts each sequence at `pos = 0` / `prefill_idx = 0`, so prefill is recomputed
///   from the first token even when `match_prefix` matched blocks. Reporting the
///   matched count would then claim GPU prefix reuse that this path does not do.
/// - Measured against a live `Gb300Full` server (2026-11-29), an identical repeat of a
///   5,726-token prompt returned `cached_tokens = 5,725` with TTFT `5,844 ms -> 151 ms`
///   (`evals/cache_eval.py`, `exact_repeat_hit`), so *some* reuse demonstrably happens
///   in the served build. That eval is the gate that decides this: it fails
///   `exact_repeat_hit` if a hit is repported without a matching TTFT drop.
///
/// Until that contradiction is resolved, keep the conservative `Withold` for
/// `Gb300Full` (previous behavior unchanged) rather than inventing a policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new reporting policy must be decided here, not defaulted through a wildcard match"
)]
pub enum CachedTokenReporting {
    /// Report the matched cached token count in API `usage`.
    Report,
    /// Report zero; never claim GPU prefix reuse that the runner did not perform.
    Withold,
}

/// Answers whether `mode` may report matched prefix-cache tokens to the client.
#[inline]
pub fn cached_token_reporting(mode: EngineMode) -> CachedTokenReporting {
    match mode {
        EngineMode::Gb300Full => CachedTokenReporting::Withold,
        EngineMode::Gb300Probe | EngineMode::Mock => CachedTokenReporting::Report,
    }
}

/// One event of a request's stream: prompt stats, a token, completion, or an error.
#[derive(Debug, Clone)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new stream event must be rendered by the SSE layer here, not wildcarded"
)]
pub enum StreamEvent {
    /// Emitted before the first token when prompt cache hit stats are known early, so stop-sequence
    /// truncation still reports exact `prompt_tokens` and `cached_tokens` in API `usage`.
    PromptStats {
        /// Prompt tokens the request admitted.
        prompt_tokens: usize,
        /// Prompt tokens served from the prefix cache.
        cached_tokens: usize,
    },
    /// One generated token, optionally with the detokenized text already resolved.
    Token {
        /// Native `DeepSeek` token id.
        token_id: u32,
        /// Text the detokenizer produced, when the token completed a UTF-8 piece.
        text_override: Option<String>,
    },
    /// Terminal event carrying the request's final usage counters.
    Finished {
        /// Why decode stopped (`stop`, `length`, `canceled`, ...).
        finish_reason: &'static str,
        /// Prompt tokens the request admitted.
        prompt_tokens: usize,
        /// Prompt tokens served it a prefix cache.
        cached_tokens: usize,
        /// Tokens the verifier emitted.
        output_tokens: usize,
    },
    /// Terminal failure event; the scheduler drops the sequence after sending it.
    Error(String),
}

/// Per-request completion and DSpark-5 speculative decoding telemetry emitted by the engine.
#[derive(Debug, Clone)]
pub struct RequestStats {
    /// Caller-supplied id, so a client can correlate a stream with its reciept.
    pub request_id: String,
    /// Prompt tokens the request admitted.
    pub prompt_tokens: usize,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
    /// Tokens the verifier emitted.
    pub output_tokens: usize,
    /// Why decode stopped (`stop`, `length`, `canceled`, ...).
    pub finish_reason: &'static str,
    /// Wall-clock time from admission to the terminal event.
    pub elapsed_ms: f64,
    /// DSpark-5 verification steps the request ran.
    pub dspark_steps: usize,
    /// Draft tokens the verifier accepted across those steps.
    pub dspark_accepted: usize,
    /// Accepted tokens per verification step.
    pub avg_tok_per_step: f64,
    /// Microseconds spent drafting (summed over the request's steps).
    pub draft_ms: f64,
    /// Microseconds spent verifying drafts.
    pub verify_ms: f64,
    /// Microseconds spent in the seed/RNG path.
    pub seed_ms: f64,
}

struct PendingJob {
    images: Vec<ImageSpan>,
    req: GenerationRequest,
    tx: flume::Sender<StreamEvent>,
    queued_at: Instant,
    pending_constraint: Option<crate::structured::PendingConstraint>,
}

/// Token delivery deferred by one step so CPU channel send + metrics overlap behind the next GPU forward!
struct DeferredTokenSend {
    tx: flume::Sender<StreamEvent>,
    token_id: u32,
    itl_s: Option<f64>,
}

fn flush_deferred_sends(pending: &mut Vec<DeferredTokenSend>, metrics: &EngineMetrics) {
    for d in pending.drain(..) {
        if let Some(itl) = d.itl_s {
            metrics.itl_seconds.observe(itl);
        }
        let _ = d.tx.send(StreamEvent::Token {
            token_id: d.token_id,
            text_override: None,
        });
    }
}

/// Whether a decoding sequence currently has an active/pending structured-output constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecodeConstraintMode {
    /// No structured-output constraint; eligible for `DSpark` / PLD speculative decode.
    Unconstrained,
    /// Structured-output FSM attached; must run exact `llguidance`-masked decode.
    Constrained,
}

/// Greedy / prompt-lookup drafting state for a decoding sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PldDecodeState {
    /// Non-greedy full-vocab sampling (`temperature > 1e-4 && top_p >= 0.9999`); eligible for
    /// Wave 34.5 zero-gather sharded stochastic batched DSpark-5 up to `prob_dspark_max_streams`.
    NonGreedy,
    /// Non-greedy nucleus sampling (`temperature > 1e-4 && top_p < 0.9999`); restricted to
    /// legacy full-vocab batched DSpark-5 (`<= DSPARK_MAX_PROB_BATCH_STREAMS = 8`).
    NonGreedyTopP,
    /// Greedy sampling without a suffix-automaton match on this step.
    GreedyNoMatch,
    /// Greedy sampling with a live suffix-automaton match on this step.
    GreedyMatch,
}

/// Logical KV-block allocation chunk during `Gb300Full` decode (16 blocks = 256 tokens,
/// matching `KV_PAGE_SIZE = 256`), avoiding a logical block boundary every 16 decode steps.
const KV_DECODE_CHUNK_BLOCKS: usize = 16;

/// Ensure `seq.kv_blocks` covers `logical_tokens`, drawing up to `KV_DECODE_CHUNK_BLOCKS`
/// pre-reserved headroom blocks from `seq.reserved_decode_blocks` so `Gb300Full` decode
/// amortizes logical block allocation to once every 256 tokens without changing
/// `kv.free_blocks() - *reserved_decode_blocks`.
///
/// Returns `false` iff the mandatory `needed_blocks` could not be satisfied (true KV OOM).
fn ensure_decode_kv_blocks_chunked(
    seq: &mut ActiveSeq,
    logical_tokens: usize,
    kv: &mut PagedKvAllocator,
    reserved_decode_blocks: &mut usize,
) -> bool {
    let needed_blocks = logical_tokens.div_ceil(KV_BLOCK_TOKENS);
    if seq.kv_blocks.len() >= needed_blocks {
        return true;
    }
    let headroom = KV_DECODE_CHUNK_BLOCKS.min(seq.reserved_decode_blocks);
    let target_blocks = needed_blocks.max(seq.kv_blocks.len().saturating_add(headroom));
    while seq.kv_blocks.len() < target_blocks {
        let had_reserved = seq.reserved_decode_blocks > 0;
        if let Some(bid) = kv.alloc_block(None) {
            if had_reserved {
                seq.reserved_decode_blocks -= 1;
                *reserved_decode_blocks = reserved_decode_blocks.saturating_sub(1);
            }
            seq.kv_blocks.push(bid);
        } else {
            return seq.kv_blocks.len() >= needed_blocks;
        }
    }
    true
}

/// Whether one plain-decode sequence can defer its `StreamEvent::Token` channel send into
/// the next GPU step's overlap window without blocking peer retirements or queue checks.
#[inline]
fn can_defer_plain_decode_seq(seq: &ActiveSeq, tok: u32) -> bool {
    let is_eos = !seq.req.ignore_eos && tok == ds41::EOS_TOKEN_ID;
    let next_gen = seq.generated + 1;
    !seq.has_logit_constraint()
        && !is_eos
        && next_gen < seq.req.max_output_tokens
        && (seq.cached_tokens == 0 || seq.prompt_stats_sent)
        && !seq.tx.is_disconnected()
}

/// Maximum batched `DSpark` stream count enabled by the scheduler (`SAGE_DSPARK_MAX_STREAMS`,
/// default `1024` so `C = 2,048..4,096` stays on the zero-overhead SSE-overlapped plain decode
/// path at `24k+ DEC` on prose; set `=2048` or `=4096` to opt into `K=3 / K=1` superbatch
/// speculation on high-acceptance coding swarms, clamped to `DSPARK_MAX_BATCH_STREAMS = 4096`).
#[inline]
fn dspark_max_streams_env() -> usize {
    static MAX_S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_S.get_or_init(|| {
        std::env::var("SAGE_DSPARK_MAX_STREAMS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(1024, |v| v.clamp(1, crate::model::DSPARK_MAX_BATCH_STREAMS))
    })
}

/// Choose the DP-Attention batched `DSpark` draft depth `k` (`7` up to `C=512`, `5` up to
/// `C=1024`, `3` up to `C=2048`, and `1` up to `C=4096` under Wave 58A/60A `dp_max_global_b = 8192 /
/// local_step_cap = 2048`, stepping down cleanly on tight legacy `4096 / 1024` scratch budgets so
/// `C * (k + 1) <= scratch_max_batch` and per-rank tokens `<= local_step_cap`).
#[inline]
fn choose_dp_batched_dspark_k(
    nb: usize,
    max_rank_cnt: usize,
    ep_n: usize,
    local_step_cap: usize,
    scratch_max_batch: usize,
    max_batch_streams: usize,
) -> Option<usize> {
    if nb < 2 || nb > max_batch_streams {
        return None;
    }
    let rank_stream_cap = max_batch_streams.div_ceil(ep_n.max(1));
    if max_rank_cnt > rank_stream_cap {
        return None;
    }
    if nb <= 512
        && crate::dspark_control::dspark_max_k_env() >= 7
        && nb.saturating_mul(8) <= scratch_max_batch
        && max_rank_cnt <= local_step_cap / 8
    {
        Some(7)
    } else if nb.saturating_mul(6) <= scratch_max_batch && max_rank_cnt <= local_step_cap / 6 {
        Some(5)
    } else if nb.saturating_mul(4) <= scratch_max_batch && max_rank_cnt <= local_step_cap / 4 {
        Some(3)
    } else if nb.saturating_mul(2) <= scratch_max_batch && max_rank_cnt <= local_step_cap / 2 {
        Some(1)
    } else {
        None
    }
}

/// Global token cap for DP-Attention chunked / 2-Wave YOCO prefill steps
/// (`SAGE_DP_PREFILL_MAX_B`, default `8192`, clamped at runtime to `model.dp_max_global_b()`).
#[inline]
fn dp_prefill_max_b() -> usize {
    static MAX_B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_B.get_or_init(|| {
        std::env::var("SAGE_DP_PREFILL_MAX_B")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(8_192)
    })
}

/// Computes `(dp_global_cap, local_cap)` for DP-Attention chunked / 2-Wave YOCO prefill,
/// scaling up to `dp_max_global_b.min(env_max_b)` while strictly respecting per-GPU local
/// scratch capacity `max_local_prefill_chunk`.
#[inline]
#[must_use]
fn effective_dp_prefill_caps(
    dp_max_global_b: usize,
    max_local_prefill_chunk: usize,
    ep_n: usize,
    env_max_b: usize,
) -> (usize, usize) {
    let ranks = ep_n.max(1);
    let dp_global_cap = dp_max_global_b.min(env_max_b);
    let local_cap = max_local_prefill_chunk.min(dp_global_cap / ranks);
    (dp_global_cap, local_cap)
}

/// Whether Wave 35B Sarathi-Serve Chunked Prefill + Decode MoE Piggybacking is enabled
/// (`SAGE_SARATHI_PIGGYBACK`, default ON `1`).
#[inline]
fn sarathi_piggyback_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_SARATHI_PIGGYBACK")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Advances a sequence's SplitMix64 RNG state and returns a fresh per-row seed for
/// `forward_dp_step_skip_lm_head_and_sample_rows`.
#[inline]
fn next_step_rng_seed(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Returns `true` when a YOCO encoder-prefilled sequence has freshly written enough 40-layer
/// decoder SWA tokens (`>= SLIDING_WINDOW = 128`) past `yoco_dec_min_win_pos`, or has completed
/// its prompt, so per-slot GPU `d_slot_dec_min_win_pos` can safely be reset to `0`.
#[inline]
#[must_use]
const fn should_clear_yoco_dec_min_win_pos(
    yoco_dec_min_win_pos: usize,
    new_pos: usize,
    prompt_len: usize,
) -> bool {
    yoco_dec_min_win_pos > 0
        && (new_pos >= prompt_len
            || new_pos >= yoco_dec_min_win_pos.saturating_add(ds41::SLIDING_WINDOW))
}

/// Lazily synchronizes GPU `d_slot_dec_min_win_pos[slot]` via a host shadow table so unchanged
/// slots (99.9% of steps at `0`) incur zero worker-rank IPC round-trips.
#[inline]
fn sync_slot_dec_min_win_pos(
    r: &mut Gb300ModelRunner,
    slot_gpu_dec_min_win_pos: &mut [usize],
    slot: usize,
    desired: usize,
) -> Result<()> {
    if slot_gpu_dec_min_win_pos.get(slot).copied().unwrap_or(0) != desired {
        r.set_slot_dec_min_win_pos(slot, desired)?;
        if let Some(cell) = slot_gpu_dec_min_win_pos.get_mut(slot) {
            *cell = desired;
        }
    }
    Ok(())
}

/// Maximum remaining prompt length eligible for DP packed prefill / HeteroMain stall slicing.
///
/// When `dp_attn_enabled && has_decode && sarathi_enabled`, admits ANY `rlen > 0` cold prompt
/// (4K–32K+) so [`plan_sarathi_piggyback_batch`] slices it into `<= 64`-token/seq piggybacked
/// strips instead of stalling active decode streams behind a monolithic 300 ms prefill.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure scheduler flag combination matching existing DP prefill eligibility helpers"
)]
#[inline]
#[must_use]
const fn dp_pack_max_rem(dp_attn_enabled: bool, has_decode: bool, sarathi_enabled: bool) -> usize {
    if dp_attn_enabled && has_decode && sarathi_enabled {
        usize::MAX
    } else if dp_attn_enabled {
        512
    } else {
        64
    }
}

/// Track 40C / Wave 47A `ctx32k` fix: when 100%-GDDR7 `CP4` (`max_prefill_chunk >= 4096`, `40–50K tok/s`,
/// active down to `k >= 512` in `tp_prefill.rs`) is available alongside decode streams, cap
/// `HeteroMain` (`Sarathi` piggyback) admission at `rlen <= 512` so `>= 512`-token prompts and
/// `ctx32k` tails (`rem ~ 1,600` after `3 x 8,192`) blast through `CP4` in `~65 ms` instead of
/// getting nibbled in `64`-tok `Wide-DP4` strips (`~1,000 ms`).
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure scheduler flag combination extending dp_pack_max_rem with CP4 availability"
)]
#[inline]
#[must_use]
const fn dp_pack_max_rem_for_cp4(
    dp_attn_enabled: bool,
    has_decode: bool,
    sarathi_enabled: bool,
    cp4_fast_avail: bool,
) -> usize {
    let base = dp_pack_max_rem(dp_attn_enabled, has_decode, sarathi_enabled);
    if cp4_fast_avail && dp_attn_enabled && has_decode && sarathi_enabled {
        if base > 512 { 512 } else { base }
    } else {
        base
    }
}

/// Track 40C / Wave 44A `ctx32k` mid-CP4-prompt completion guard: returns `true` when `CP4` is
/// active and `prefill_candidate` has already prefilled `>= 4,096` *uncached* tokens of its
/// prompt (`prefill_idx.saturating_sub(cached_tokens) >= 4_096`, `prompt_len > prefill_idx`), so
/// `lane::step` finishes its remaining `CP4` chunks (`< 0.55 s`) without interleaved
/// `Lane::Decode` wiping `tp_replica_state` / paying 2x decode debt mid-prompt.
///
/// Using `prefill_idx.saturating_sub(cached_tokens) >= 4_096` (instead of `cached_tokens == 0`)
/// fixes `ctx32k` prompts that share a short system/chat-template prefix (`cached_tokens > 0`),
/// while still returning `false` right after a warm prefix restore (`prefill_idx == cached_tokens`)
/// and between prompts so decode interleaves continuously.
#[inline]
#[must_use]
const fn should_complete_mid_cp4_prompt(
    cp4_fast_avail: bool,
    prefill_idx: usize,
    prompt_len: usize,
    cached_tokens: usize,
) -> bool {
    cp4_fast_avail
        && prompt_len > prefill_idx
        && prefill_idx.saturating_sub(cached_tokens) >= 4_096
}

/// Wave 44A / Wave 45D: Returns `true` when a pure-prefill DP packed batch (`2..=64` unconstrained
/// sequences, or a cold single sequence starting at `prefill_idx == 0`, each with `<= 64` remaining
/// tokens) should finish and emit first tokens directly via
/// `forward_dp_step_skip_lm_head_and_sample_rows` instead of stopping 1 token short and running a
/// redundant 1-token final pass (`c1` 63-tok TTFT and `c8/c16/c32/c64` TTFT).
///
/// For `n_pack == 1`, requires `single_seq_starts_at_zero == true` (`prefill_idx == 0`) so
/// `forward_dp_step_skip_lm_head_and_sample_rows` starts from exact `[pad_cid; 3]` Engram history
/// (never reading a potentially stale `dp_slot_engram_hist` after a warm single-seq prefix restore).
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure scheduler eligibility predicate matching sibling DP prefill helpers"
)]
#[inline]
#[must_use]
fn can_finish_packed_prefill_tail_for_batch(
    sarathi_enabled: bool,
    has_decode: bool,
    n_pack: usize,
    all_fit_64_unconstrained: bool,
    single_seq_starts_at_zero: bool,
) -> bool {
    let count_ok = if n_pack == 1 {
        single_seq_starts_at_zero
    } else {
        (2..=64).contains(&n_pack)
    };
    sarathi_enabled && !has_decode && count_ok && all_fit_64_unconstrained
}

#[cfg(test)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "test compatibility wrapper over can_finish_packed_prefill_tail_for_batch"
)]
#[inline]
#[must_use]
fn can_finish_packed_prefill_tail(
    sarathi_enabled: bool,
    has_decode: bool,
    n_pack: usize,
    all_fit_64_unconstrained: bool,
) -> bool {
    can_finish_packed_prefill_tail_for_batch(
        sarathi_enabled,
        has_decode,
        n_pack,
        all_fit_64_unconstrained,
        false,
    )
}

/// Wave 45D: Eligibility predicate for DP-Parallel 21-Layer YOCO cold prefill (`encoder_only`).
///
/// A restored prefix (`cached_tokens > 0`) is 100% bit-exact for immediate 21-layer YOCO when
/// `enc_swa_clean_after_restore == true` (proven by `dspark_seeded_len > 0` in `prefix_cache.rs`,
/// which guarantees `best_enc_replay == false` => `slot_enc_min_win_pos == 0` and exact restored
/// `window_kv[0..21]`, `paged_kv[0..4]`, and `comp_{kv,sc}_state`). When `enc_swa_clean_after_restore`
/// is `false` (e.g. `best_enc_replay == true` or MTP-less restore), keeps the conservative
/// `prefill_idx >= cached_tokens + SLIDING_WINDOW` guard until 128 encoder tokens have replayed.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure YOCO eligibility predicate mirroring ActiveSeq prefill invariants"
)]
#[inline]
#[must_use]
const fn is_yoco_cold_prefill_candidate(
    prompt_len: usize,
    prefill_idx: usize,
    cached_tokens: usize,
    enc_swa_clean_after_restore: bool,
    has_cache_slide: bool,
    has_images: bool,
) -> bool {
    let rlen = prompt_len.saturating_sub(prefill_idx);
    rlen > 512
        && !has_cache_slide
        && !has_images
        && (cached_tokens == 0
            || enc_swa_clean_after_restore
            || prefill_idx >= cached_tokens.saturating_add(ds41::SLIDING_WINDOW))
}

/// Wave 45D: Minimum aggregate tokens per step required before choosing DP-Parallel 21-Layer YOCO
/// over serial `CP4`.
///
/// With 2-Wave YOCO (`use_2wave_layout == true`, `128` tok/seq across all `ep_n` GPUs, CUDA-Graph
/// captured, 21 encoder layers only), `16 x 128 = 2,048` (`ctx32k`) and `8..16` concurrent long
/// prompts (`1,024..2,048` tok/step) run 1.8-2.2x faster than serial `CP4` with zero head-of-line
/// decode stalls, while `1..4` prompts (`<= 512 < 1,024`) stay on `CP4`. Non-2-wave YOCO stays at
/// `4,096` when `cp4_fast_avail` so unbalanced 1-wave steps never beat `CP4`.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure YOCO threshold selector combining CP4 availability and 2-wave layout flag"
)]
#[inline]
#[must_use]
fn dp_yoco_min_tokens(cp4_fast_avail: bool, use_2wave_layout: bool) -> usize {
    static ENV_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(v) = *ENV_OVERRIDE.get_or_init(|| {
        std::env::var("SAGE_YOCO_MIN_TOKS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
    }) {
        return v;
    }
    if !cp4_fast_avail {
        64
    } else {
        let _ = use_2wave_layout;
        4_096
    }
}

/// Wave 45D: When a multi-rank cohort of long prompts (`>= 2 * ep_n` across all ranks) is waiting
/// to enter 2-Wave YOCO, and a prompt is temporarily excluded ONLY because
/// `!enc_swa_clean_after_restore && cur < cached_tokens + 128`, caps its serial prefill chunk at
/// `even(cached_tokens + 128)` so it replays ONLY the 128 encoder SWA tokens needed to clear
/// `slot_enc_min_win_pos` instead of serially prefilling the entire 26K-32K prompt.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure YOCO encoder SWA replay bound combining restore-clean and cohort flags"
)]
#[inline]
#[must_use]
const fn yoco_enc_replay_stop_at(
    cur: usize,
    prompt_len: usize,
    cached_tokens: usize,
    enc_swa_clean_after_restore: bool,
    has_yoco_peer_cohort: bool,
) -> Option<usize> {
    if !has_yoco_peer_cohort || cached_tokens == 0 || enc_swa_clean_after_restore {
        return None;
    }
    let rlen = prompt_len.saturating_sub(cur);
    if rlen <= 512 {
        return None;
    }
    let target = cached_tokens.saturating_add(ds41::SLIDING_WINDOW);
    if cur >= target {
        return None;
    }
    let even_target = (target.saturating_add(1)) & !1;
    let max_stop = prompt_len.saturating_sub(1);
    if even_target <= cur || even_target >= max_stop {
        None
    } else {
        Some(even_target)
    }
}

/// Minimum aggregate remaining prefill tokens required to activate Sarathi-Serve decode
/// piggybacking (`64` when active decode streams are present, `512` for pure-prefill bursts).
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure scheduler flag selector matching existing DP prefill helpers"
)]
#[inline]
#[must_use]
const fn sarathi_min_pack_rem_tokens(has_decode: bool) -> usize {
    if has_decode { 64 } else { 512 }
}

/// Eligibility predicate for DP packed prefill / parallel 4-GPU YOCO 256-tok tail packing.
/// Wave 35A + 35C per-slot GPU `d_slot_dec_min_win_pos` masking makes `yoco_dec_min_win_pos > 0`
/// sequences 100% lossless inside packed DP prefill batches.
#[inline]
#[must_use]
const fn is_dp_pack_prefill_eligible(
    prompt_len: usize,
    prefill_idx: usize,
    max_pack_rem: usize,
    has_cache_slide: bool,
    has_images: bool,
) -> bool {
    let rlen = prompt_len.saturating_sub(prefill_idx);
    rlen > 0 && rlen <= max_pack_rem && !has_cache_slide && !has_images
}

/// Returns `true` iff an active decoding sequence is eligible to ride inside a 40-layer
/// Sarathi-Serve DP chunked prefill step (unconstrained, no prediction copy-draft, live client).
#[inline]
fn is_sarathi_decode_piggyback_eligible(seq: &ActiveSeq) -> bool {
    seq_phase(seq.prefill_idx, seq.req.prompt_tokens.len()) == SeqPhase::Decoding
        && !seq.has_logit_constraint()
        && seq.req.prediction_tokens.is_none()
        && seq.pos > 0
        && seq.pos + 1 < GB300_ACTUAL_MAX_CONTEXT_TOKENS
        && seq.generated < seq.req.max_output_tokens
        && !seq.tx.is_disconnected()
}

/// Normalizes unmapped prefix-group IDs (`0` or `u64::MAX`) to `u64::MAX` so mapped prefix-sharing
/// groups always pack first starting at `Q_TILE = 8` CTA boundary 0 instead of being shifted by
/// unmapped sequences.
#[inline]
#[must_use]
const fn normalize_prefix_group_id(gid: u64) -> u64 {
    if gid == 0 { u64::MAX } else { gid }
}

/// Returns a permutation `order` of `0..len` sorted by `(normalized_prefix_group_id, seq_slot, orig_idx)`
/// so sequences on each DP rank sharing the same physical KV page 0 sit consecutively inside
/// `Q_TILE = 8` CTAs for Wave 35A Cascade Indexer & Cascade MLA sharing.
#[must_use]
fn prefix_group_sort_order<F>(len: usize, mut key_fn: F) -> Vec<usize>
where
    F: FnMut(usize) -> (u64, usize),
{
    let mut keys: Vec<(u64, usize, usize)> = Vec::with_capacity(len);
    let mut sorted = true;
    let mut prev: Option<(u64, usize)> = None;
    for i in 0..len {
        let (gid, slot) = key_fn(i);
        let norm_gid = normalize_prefix_group_id(gid);
        if let Some(p) = prev
            && (norm_gid, slot) < p
        {
            sorted = false;
        }
        prev = Some((norm_gid, slot));
        keys.push((norm_gid, slot, i));
    }
    if !sorted {
        keys.sort_unstable_by_key(|&(gid, slot, orig)| (gid, slot, orig));
    }
    keys.into_iter().map(|(_, _, orig)| orig).collect()
}

/// Returns indices `0..active_indices.len()` ordered by strictly descending `active_indices[i]`,
/// ensuring `active.swap_remove(active_indices[i])` retirements never invalidate unprocessed rows.
#[must_use]
fn descending_active_retire_order(active_indices: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..active_indices.len()).collect();
    order.sort_unstable_by(|&a, &b| active_indices[b].cmp(&active_indices[a]));
    order
}

/// Lightweight descriptor of one candidate prefill sequence for Sarathi-Serve / DP packed prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SarathiPrefillCand {
    active_idx: usize,
    seq_slot: usize,
    prefill_idx: usize,
    prompt_len: usize,
    has_logit_constraint: bool,
    prefix_group_id: u64,
}

/// Lightweight descriptor of one eligible decode sequence for Sarathi-Serve MoE piggybacking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SarathiDecodeCand {
    active_idx: usize,
    seq_slot: usize,
    dspark_synced: bool,
    prefix_group_id: u64,
}

/// One planned prefill chunk inside a DP packed / Sarathi-Serve mixed batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SarathiPrefillChunk {
    active_idx: usize,
    take: usize,
    finishes_prefill: bool,
}

/// Planned mixed DP chunked-prefill + Sarathi-Serve piggybacked decode batch.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SarathiBatchPlan {
    prefill_chunks: Vec<SarathiPrefillChunk>,
    piggyback_decode_indices: Vec<usize>,
    prefill_tokens: usize,
    total_tokens: usize,
    /// Per-batch row indices (`0..total_tokens`) that require sharded `lm_head` + sampling:
    /// finishing prefill rows first, followed by appended piggybacked decode rows.
    emit_rows: Vec<usize>,
    /// Matching `(active_idx, is_decode)` for each entry in `emit_rows`.
    emit_targets: Vec<(usize, bool)>,
    /// Maximum local token count across all DP ranks (`<= local_scratch_cap`).
    max_local_tokens: usize,
}

/// Plans one full 40-layer DP packed prefill step with optional Sarathi-Serve decode piggybacking,
/// enforcing `total_tokens <= dp_max_global_b`, per-rank `local_tokens <= local_scratch_cap`,
/// prefix-group adjacency ordering, and DSpark DBO sync preservation (`< 2048` global / `<= 1024`
/// local whenever a DSpark-synced decode stream rides along).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "pure batch planner taking exact candidate snapshots and DP rank/scratch limits in one linear pass"
)]
fn plan_sarathi_piggyback_batch(
    prefill_cands: &[SarathiPrefillCand],
    decode_cands: &[SarathiDecodeCand],
    ep_n: usize,
    dp_max_global_b: usize,
    prefill_global_cap: usize,
    local_scratch_cap: usize,
    has_dspark: bool,
    allow_sarathi_emit: bool,
) -> SarathiBatchPlan {
    let ranks = ep_n.clamp(1, 16);
    let mut decode_per_rank = [0usize; 16];
    if allow_sarathi_emit {
        for d in decode_cands {
            decode_per_rank[d.seq_slot % ranks] += 1;
        }
    }

    let mut ordered_prefill: Vec<SarathiPrefillCand> = prefill_cands.to_vec();
    ordered_prefill.sort_unstable_by_key(|c| {
        (
            normalize_prefix_group_id(c.prefix_group_id),
            c.seq_slot,
            c.active_idx,
        )
    });

    let mut prefill_per_rank = [0usize; 16];
    for c in &ordered_prefill {
        let avail = if c.has_logit_constraint || !allow_sarathi_emit {
            c.prompt_len.saturating_sub(c.prefill_idx + 1)
        } else {
            c.prompt_len.saturating_sub(c.prefill_idx)
        };
        if avail > 0 {
            prefill_per_rank[c.seq_slot % ranks] += 1;
        }
    }

    let base_prefill_local = local_scratch_cap.min(prefill_global_cap / ranks);
    let mut prefill_rank_cap = [0usize; 16];
    for rk in 0..ranks {
        let reserve = decode_per_rank[rk].min(local_scratch_cap / 2);
        prefill_rank_cap[rk] = base_prefill_local.min(local_scratch_cap.saturating_sub(reserve));
    }

    let mut rank_used = [0usize; 16];
    let mut prefill_chunks = Vec::with_capacity(ordered_prefill.len());
    let mut prefill_tokens = 0usize;
    let mut emit_rows = Vec::new();
    let mut emit_targets = Vec::new();

    for c in &ordered_prefill {
        let owner = c.seq_slot % ranks;
        let rem_cap = prefill_rank_cap[owner]
            .saturating_sub(rank_used[owner])
            .min(dp_max_global_b.saturating_sub(prefill_tokens));
        if rem_cap == 0 {
            continue;
        }
        let can_finish = !c.has_logit_constraint && allow_sarathi_emit;
        let avail = if can_finish {
            c.prompt_len.saturating_sub(c.prefill_idx)
        } else {
            c.prompt_len.saturating_sub(c.prefill_idx + 1)
        };
        if avail == 0 {
            continue;
        }
        // CRITICAL INVARIANT: Keep 1-wave `fair_k` strictly `<= 64`
        // (`WINDOW_RING_CAP = 192 - SLIDING_WINDOW = 128`) so SWA KV ring never wraps/corrupts.
        let fair_k = (prefill_rank_cap[owner] / prefill_per_rank[owner].max(1)).clamp(1, 64);
        let next_128 = ((c.prefill_idx / 128) + 1) * 128;
        let to_128 = next_128.saturating_sub(c.prefill_idx).max(1);
        let take = avail.min(fair_k).min(to_128).min(rem_cap);
        if take > 0 {
            let finishes_prefill = can_finish && c.prefill_idx + take >= c.prompt_len;
            let row_end = prefill_tokens + take - 1;
            rank_used[owner] += take;
            prefill_tokens += take;
            prefill_chunks.push(SarathiPrefillChunk {
                active_idx: c.active_idx,
                take,
                finishes_prefill,
            });
            if finishes_prefill {
                emit_rows.push(row_end);
                emit_targets.push((c.active_idx, false));
            }
        }
    }

    let mut total_tokens = prefill_tokens;
    let mut piggyback_decode_indices = Vec::new();
    if allow_sarathi_emit && prefill_tokens > 0 && !decode_cands.is_empty() {
        let mut ordered_decode: Vec<SarathiDecodeCand> = decode_cands.to_vec();
        ordered_decode.sort_unstable_by_key(|d| {
            (
                normalize_prefix_group_id(d.prefix_group_id),
                d.seq_slot,
                d.active_idx,
            )
        });
        let mut has_synced_dspark_rider = false;
        let step_can_keep_dspark =
            has_dspark && prefill_tokens < 2048 && (0..ranks).all(|rk| rank_used[rk] <= 1024);
        for d in &ordered_decode {
            let owner = d.seq_slot % ranks;
            if total_tokens + 1 > dp_max_global_b || rank_used[owner] + 1 > local_scratch_cap {
                continue;
            }
            if has_dspark && d.dspark_synced {
                if !step_can_keep_dspark || total_tokens + 1 >= 2048 || rank_used[owner] + 1 > 1024
                {
                    continue;
                }
                has_synced_dspark_rider = true;
            } else if has_synced_dspark_rider
                && (total_tokens + 1 >= 2048 || rank_used[owner] + 1 > 1024)
            {
                continue;
            }
            let row = total_tokens;
            rank_used[owner] += 1;
            total_tokens += 1;
            piggyback_decode_indices.push(d.active_idx);
            emit_rows.push(row);
            emit_targets.push((d.active_idx, true));
        }
    }

    let max_local_tokens = rank_used[..ranks].iter().copied().max().unwrap_or(0);
    SarathiBatchPlan {
        prefill_chunks,
        piggyback_decode_indices,
        prefill_tokens,
        total_tokens,
        emit_rows,
        emit_targets,
        max_local_tokens,
    }
}

/// Per-sequence snapshot used to partition a decode batch into unconstrained speculative
/// (`DSpark`/`PLD`) and plain (`llguidance`-masked or fallback) sub-batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodeCandidate {
    active_idx: usize,
    seq_slot: usize,
    constraint_mode: DecodeConstraintMode,
    /// True when `max_emit >= 2` and position has room for full speculative drafting.
    bounds_ok: bool,
    /// True when `max_emit == 1` and position still satisfies draft/verify context bounds
    /// (`pos > 0 && pos + 6 < GB300_ACTUAL_MAX_CONTEXT_TOKENS`), allowing a finishing stream
    /// to ride inside a batched speculative verify pass with `max_extra = 0` (`vlen = 1`) at
    /// zero extra weight read instead of knocking peers out of DSpark.
    can_ride_vlen1: bool,
    dspark_sync: DsparkAvailability,
    pld_state: PldDecodeState,
}

/// Speculative-decode dispatch mode chosen for the unconstrained subset of a decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnconstrainedSpecMode {
    /// Single-stream DSpark-5 / PLD speculative decode (`B = 1`).
    SingleStream,
    /// Batched multi-stream DSpark-5 / PLD speculative decode (`B in 2..=DSPARK_MAX_BATCH_STREAMS`).
    Batched,
}

/// Partitioned decode-step execution plan enabling per-stream `llguidance` + DSpark/PLD coexistence
/// and eliminating all-or-nothing continuous-batching cliffs on stream retirement or unsynced slots.
///
/// When a decode step mixes constrained, unsynced, finishing, and active DSpark-ready streams:
/// - Finishing synced streams (`max_emit == 1`, `can_ride_vlen1 == true`) ride inside the batched
///   speculative verify pass at `vlen = 1` (`max_extra = 0`) with zero extra weight read.
/// - Unsynced, context-boundary, constrained, or `B > 8` stochastic outlier streams partition into
///   `plain_slots` and run exact plain/masked decode in the same turn (zero starvation) while all
///   eligible peers keep running batched DSpark/PLD at full speed.
/// - If no speculative subset is eligible, all streams coalesce into a single combined plain pass.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DecodeBatchPlan {
    /// Unconstrained active indices to run through DSpark/PLD first (empty if none eligible).
    speculative_indices: Vec<usize>,
    /// Speculative dispatch mode when `speculative_indices` is non-empty.
    speculative_mode: Option<UnconstrainedSpecMode>,
    /// Active `seq_slot`s to run through plain (optionally `llguidance`-masked) batched decode.
    /// Stored by `seq_slot` so retirements during the speculative sub-step never invalidate indices.
    plain_slots: Vec<usize>,
}

#[cfg(test)]
fn plan_decode_batch(
    candidates: &[DecodeCandidate],
    scratch_max_batch: usize,
    dspark_loaded: DsparkAvailability,
) -> DecodeBatchPlan {
    plan_decode_batch_with_prob_cap(
        candidates,
        scratch_max_batch,
        dspark_loaded,
        crate::model::DSPARK_MAX_PROB_BATCH_STREAMS,
    )
}

#[derive(Clone, Copy)]
enum SpecPlanFilter {
    DsparkAll,
    DsparkGreedyOnly,
    PldGreedyOnly,
}

impl SpecPlanFilter {
    #[inline]
    fn matches(self, c: &DecodeCandidate) -> bool {
        if c.constraint_mode != DecodeConstraintMode::Unconstrained
            || !(c.bounds_ok || c.can_ride_vlen1)
        {
            return false;
        }
        let is_greedy = !matches!(
            c.pld_state,
            PldDecodeState::NonGreedy | PldDecodeState::NonGreedyTopP
        );
        match self {
            Self::DsparkAll => c.dspark_sync == DsparkAvailability::Ready,
            Self::DsparkGreedyOnly => c.dspark_sync == DsparkAvailability::Ready && is_greedy,
            Self::PldGreedyOnly => is_greedy,
        }
    }
}

fn plan_decode_batch_with_prob_cap(
    candidates: &[DecodeCandidate],
    scratch_max_batch: usize,
    dspark_loaded: DsparkAvailability,
    prob_dspark_max_streams: usize,
) -> DecodeBatchPlan {
    let has_dspark = dspark_loaded == DsparkAvailability::Ready;

    // Single zero-allocation pass counts eligible DSpark / PLD candidates without constructing
    // intermediate `Vec<&DecodeCandidate>` buffers (crucial at `C = 128..4096`).
    let (mut dspark_raw_cnt, mut dspark_raw_has_drafter) = (0usize, false);
    let (mut dspark_greedy_cnt, mut dspark_greedy_has_drafter) = (0usize, false);
    let (mut pld_cnt, mut pld_has_drafter) = (0usize, false);

    for c in candidates {
        if c.constraint_mode != DecodeConstraintMode::Unconstrained
            || !(c.bounds_ok || c.can_ride_vlen1)
        {
            continue;
        }
        let is_greedy = !matches!(
            c.pld_state,
            PldDecodeState::NonGreedy | PldDecodeState::NonGreedyTopP
        );
        if has_dspark && c.dspark_sync == DsparkAvailability::Ready {
            dspark_raw_cnt += 1;
            dspark_raw_has_drafter |= c.bounds_ok;
            if is_greedy {
                dspark_greedy_cnt += 1;
                dspark_greedy_has_drafter |= c.bounds_ok;
            }
        }
        if is_greedy {
            pld_cnt += 1;
            pld_has_drafter |= c.bounds_ok && c.pld_state == PldDecodeState::GreedyMatch;
        }
    }

    let select_mode = |cnt: usize| -> Option<UnconstrainedSpecMode> {
        match cnt {
            1 if scratch_max_batch >= 6 => Some(UnconstrainedSpecMode::SingleStream),
            2..=crate::model::DSPARK_MAX_BATCH_STREAMS if scratch_max_batch >= 16 => {
                Some(UnconstrainedSpecMode::Batched)
            }
            _ => None,
        }
    };

    // 1. Try DSpark speculative path over synced, context-safe unconstrained streams.
    //    Wave 36B + 56A: Zero-gather sharded `top_p <= 1.0` markov sampling + rejection verification
    //    unlocks `NonGreedy` and `NonGreedyTopP` up to `eff_prob_cap = prob_dspark_max_streams` (1024)!
    let mut selected: Option<(UnconstrainedSpecMode, SpecPlanFilter, usize)> = None;
    if has_dspark {
        let eff_prob_cap = prob_dspark_max_streams.max(crate::model::DSPARK_MAX_PROB_BATCH_STREAMS);
        let (cnt, has_drafter, filter) = if dspark_raw_cnt <= eff_prob_cap {
            (dspark_raw_cnt, dspark_raw_has_drafter, SpecPlanFilter::DsparkAll)
        } else {
            (
                dspark_greedy_cnt,
                dspark_greedy_has_drafter,
                SpecPlanFilter::DsparkGreedyOnly,
            )
        };
        if has_drafter && let Some(m) = select_mode(cnt) {
            selected = Some((m, filter, cnt));
        }
    }

    // 2. Fall back to CPU suffix PLD over greedy unconstrained streams when DSpark is not selected.
    if selected.is_none() && pld_has_drafter && let Some(m) = select_mode(pld_cnt) {
        selected = Some((m, SpecPlanFilter::PldGreedyOnly, pld_cnt));
    }

    if let Some((mode, filter, spec_cnt)) = selected {
        let mut speculative_indices = Vec::with_capacity(spec_cnt);
        let mut plain_slots = Vec::with_capacity(candidates.len().saturating_sub(spec_cnt));
        for c in candidates {
            if filter.matches(c) {
                speculative_indices.push(c.active_idx);
            } else {
                plain_slots.push(c.seq_slot);
            }
        }
        DecodeBatchPlan {
            speculative_indices,
            speculative_mode: Some(mode),
            plain_slots,
        }
    } else {
        DecodeBatchPlan {
            speculative_indices: Vec::new(),
            speculative_mode: None,
            plain_slots: candidates.iter().map(|c| c.seq_slot).collect(),
        }
    }
}

struct ActiveSeq {
    images: Vec<ImageSpan>,
    req: GenerationRequest,
    tx: flume::Sender<StreamEvent>,
    kv_blocks: Vec<usize>,
    reserved_decode_blocks: usize,
    cached_tokens: usize,
    seq_slot: usize,
    prefill_idx: usize,
    engram_hist: [i64; 3],
    pos: usize,
    generated: usize,
    last_token: u32,
    rng_state: u64,
    queued_at: Instant,
    started_at: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    prompt_stats_sent: bool,
    scripted_chunks: Option<VecDeque<String>>,
    encoded_images: Vec<crate::vision::EncodedImage>,
    constraint: Option<crate::structured::StructuredConstraint>,
    pending_constraint: Option<crate::structured::PendingConstraint>,
    /// Static all-ones `[LOGIT_MASK_WORDS]` mask with `suppressed_tokens` cleared (built once per request).
    suppression_mask: Option<Vec<u32>>,
    /// Bounded CPU suffix / prompt-lookup drafter (`C < 16`: 32k full; `C = 16..256`: 4k tail).
    suffix_drafter: Option<SuffixDrafter>,
    /// Trailing emitted content tokens (`<= 2,048`, unconstrained streams only) ingested into
    /// the tenant's [`FleetCorpusSa`] on clean completion (`stop` / `length`) and used as a
    /// direct corpus query needle when `suffix_drafter` is `None`.
    emitted_tail: Vec<u32>,
    /// Non-zero when DP=N 21-layer YOCO parallel cold prefill skipped decoder layers `21..39`
    /// up to this even position; flushed into `slot_dec_min_win_pos` before the 40-layer tail.
    yoco_dec_min_win_pos: usize,
    /// `true` when encoder SWA `window_kv[0..21]` is guaranteed clean (`slot_enc_min_win_pos == 0`):
    /// always `true` at `cached_tokens == 0`, and set to `dspark_seeded_len > 0` after any prefix
    /// restore or `CacheSlide` jump (`dspark_seeded_len > 0` proves `!best_enc_replay`).
    enc_swa_clean_after_restore: bool,
    /// Prepared Wave 25 `CacheSlide` jump (`SAGE_CACHESLIDE=1`) triggered once prefill reaches `seam_end`.
    cache_slide_jump: Option<CacheSlidePendingJump>,
    /// Whether this sequence jumped over a RoPE-shifted suffix (`shift_generation = 1` on snapshot save).
    used_cache_slide: bool,
    /// Prefix-cache snapshot count when `prefill_idx == 0` restore / CacheSlide was last checked
    /// (`usize::MAX` = never checked). Prevents re-running GPU restore / CacheSlide on every tick
    /// while still waking coalesced peers whenever a producer saves a new snapshot.
    last_prefix_check_snaps: usize,
    /// Online per-stream speculative acceptance EWMA (`0.0..=1.0`, initialized to `0.72`).
    lane_accept_ewma: f32,
}

/// Which preallocated buffer backs a sequence's per-step logit bitmask after pass 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepMaskSource {
    /// Active `llguidance` mask buffer (already bitwise-ANDed with any static suppression mask).
    GrammarMaskBuf,
    /// Static `logit_bias: -100` suppression mask alone (or `None` when unconstrained).
    StaticSuppressionOnly,
}

impl ActiveSeq {
    fn prefix(&self) -> PrefixView<'_> {
        PrefixView {
            tokens: &self.req.prompt_tokens,
            images: &self.images,
            salt: self.req.cache_salt.as_deref(),
        }
    }

    /// Returns `true` when this sequence carries any per-step logit constraint (`llguidance`
    /// structured output or strict `logit_bias: -100` token suppression).
    #[inline]
    fn has_logit_constraint(&self) -> bool {
        self.constraint.is_some()
            || self.pending_constraint.is_some()
            || self.suppression_mask.is_some()
    }

    /// Record one emitted content token into `emitted_tail` (capped at `<= 2,048` tokens,
    /// unconstrained requests without grammar/JSON schema only).
    #[inline]
    fn record_emitted_token(&mut self, tok: u32) {
        if self.has_logit_constraint()
            || self.req.structured_output.is_some()
            || tok == FLEET_CORPUS_SEPARATOR
        {
            return;
        }
        if self.emitted_tail.len() >= FLEET_MAX_SINGLE_INGEST_TOKENS {
            let drop_n = FLEET_MAX_SINGLE_INGEST_TOKENS / 4;
            self.emitted_tail.drain(..drop_n);
        }
        self.emitted_tail.push(tok);
    }

    /// Computes the composed per-step logit mask (`llguidance & suppression_mask`, or
    /// `suppression_mask` alone) with zero per-step heap allocation.
    fn compute_step_logit_mask(&mut self) -> Option<&[u32]> {
        let suppression = self.suppression_mask.as_deref();
        if let Some(ref mut c) = self.constraint {
            match c.compute_mask_with_suppression(suppression) {
                Ok(m) => m,
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "llguidance compute_mask failed; falling back to static suppression mask"
                    );
                    suppression
                }
            }
        } else {
            suppression
        }
    }

    /// Pass 1 of batched decode masking: updates `self.constraint.mask_buf` in place (with
    /// `suppression_mask` bitwise-ANDed) and returns which buffer holds the prepared step mask.
    fn prepare_step_logit_mask(&mut self) -> StepMaskSource {
        let suppression = self.suppression_mask.as_deref();
        if let Some(ref mut c) = self.constraint {
            match c.prepare_mask_with_suppression(suppression) {
                Ok(true) => StepMaskSource::GrammarMaskBuf,
                Ok(false) => StepMaskSource::StaticSuppressionOnly,
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "llguidance prepare_mask failed; falling back to static suppression mask"
                    );
                    StepMaskSource::StaticSuppressionOnly
                }
            }
        } else {
            StepMaskSource::StaticSuppressionOnly
        }
    }

    /// Pass 2 of batched decode masking: immutably borrows the prepared mask slice (`llguidance &
    /// suppression_mask` when `GrammarMaskBuf`, else `suppression_mask` alone).
    #[inline]
    fn step_logit_mask(&self, source: StepMaskSource) -> Option<&[u32]> {
        match source {
            StepMaskSource::GrammarMaskBuf => self
                .constraint
                .as_ref()
                .map(crate::structured::StructuredConstraint::mask_buf),
            StepMaskSource::StaticSuppressionOnly => self.suppression_mask.as_deref(),
        }
    }

    /// Non-blocking poll for an off-thread compiled grammar constraint.
    fn poll_constraint_nonblocking(&mut self) {
        if self.constraint.is_some() {
            return;
        }
        if let Some(ref pc) = self.pending_constraint
            && let Some(res) = pc.try_take()
        {
            self.pending_constraint = None;
            match res {
                Ok(c) => self.constraint = Some(c),
                Err(e) => tracing::warn!(error = %e, "async structured output compile failed"),
            }
        }
    }

    /// Resolve an off-thread compiled grammar constraint (blocks only if still compiling when needed).
    fn resolve_constraint(&mut self) {
        self.poll_constraint_nonblocking();
        if self.constraint.is_none()
            && let Some(pc) = self.pending_constraint.take()
        {
            match pc.wait() {
                Ok(c) => self.constraint = Some(c),
                Err(e) => tracing::warn!(error = %e, "async structured output compile failed"),
            }
        }
    }
}

struct EngineCore {
    image_ids: parking_lot::Mutex<ImageInterner>,
    submit_tx: Option<flume::Sender<PendingJob>>,
    stats_tx: StatsBus,
    metrics: Arc<EngineMetrics>,
    grammar_compiler: Option<Arc<crate::structured::AsyncGrammarCompiler>>,
    join: Option<thread::JoinHandle<()>>,
}

impl Drop for EngineCore {
    fn drop(&mut self) {
        // Close the submission channel first so ds-engine-core exits its loop and drops
        // GPU/CUDA resources cleanly before process exit / libcudart atexit teardown.
        self.submit_tx.take();
        if let Some(handle) = self.join.take()
            && handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
    }
}

/// Clonable handle a server level holds to reach one running engine process.
#[derive(Clone)]
pub struct EngineHandle {
    core: Arc<EngineCore>,
    mode: EngineMode,
    /// Model id the engine reports on `/v1/models` (`current` and
    /// `deepseek-ai/DeepSeek-V4.1-Flash-1214` both resolve to the loaded checkpoint).
    pub model_name: String,
    /// Concurrent sequences the engine admits before further requests queue.
    pub max_num_seqs: usize,
}

impl std::fmt::Debug for EngineHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineHandle")
            .field("model_name", &self.model_name)
            .field("max_num_seqs", &self.max_num_seqs)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl EngineHandle {
    /// Reports the immutable admission mode the handle was spawned with.
    #[inline]
    pub fn mode(&self) -> EngineMode {
        self.mode
    }

    /// Subscribes to per-request completion telemetry; the server level fans it out to
    /// `/metrics` and to any admin watcher.
    pub fn subscribe_stats(&self) -> flume::Receiver<RequestStats> {
        self.core.stats_tx.subscribe()
    }

    /// Hands the server level a shared handle to the process-wide engine metrics.
    pub fn metrics(&self) -> Arc<EngineMetrics> {
        Arc::clone(&self.core.metrics)
    }

    /// Spawns a zero-GPU mock worker whose immutable admission mode is `admission_mode`.
    /// Intended strictly for CPU-only HTTP/admission tests in downstream crates.
    #[doc(hidden)]
    pub fn spawn_mock_for_admission_test(
        admission_mode: EngineMode,
        max_num_seqs: usize,
    ) -> Result<Self> {
        let mut handle = Self::spawn(EngineMode::Mock, &std::path::PathBuf::new(), max_num_seqs, None)?;
        handle.mode = admission_mode;
        Ok(handle)
    }
    /// Spawns the worker for `mode` over the model linked at `model_dir` and starts serving.
    ///
    /// # Errors
    ///
    /// Returns the model load, CUDA initialisation, or warmup error; the process must not serve
    /// after a failed spawn.
    pub fn spawn(
        mode: EngineMode,
        model_dir: &std::path::PathBuf,
        max_num_seqs: usize,
        tokenizer: Option<DeepSeekTokenizer>,
    ) -> Result<Self> {
        Self::spawn_with_progress(mode, model_dir, max_num_seqs, tokenizer, |_| {})
    }

    /// Spawns the worker, reporting each load phase to `on_phase` so the CLI can stream progress.
    ///
    /// This owns the whole engine core: admission, prefill/decode interleaving, KV pooling and
    /// retirement are one scheduler state machine (`specs/SchedulerLane.tla`), and every stage
    /// shares the same `~20` borrowed residency structures. Splitting it would only trade one long
    /// body for a long parameter list, so the length is kept and reasoned about here.
    ///
    /// # Errors
    ///
    /// Returns the weight-load, CUDA-graph warmup, or worker-thread spawn error.
    ///
    /// # Panics
    ///
    /// Panics only on a `const` shape invariant violation (e.g. a batch bound wider than the SM103
    /// kernel ABI), which is a build-time contract rather than a runtame input.
    #[expect(
        clippy::too_many_lines,
        reason = "the engine core loop is one scheduler state machine driven by SchedulerLane.tla"
    )]
    pub fn spawn_with_progress<F: FnMut(&str)>(
        mode: EngineMode,
        model_dir: &std::path::PathBuf,
        max_num_seqs: usize,
        tokenizer: Option<DeepSeekTokenizer>,
        mut on_phase: F,
    ) -> Result<Self> {
        let (submit_tx, submit_rx) = flume::unbounded::<PendingJob>();
        let stats_tx = StatsBus::default();
        let stats_tx_thread = stats_tx.clone();
        let metrics = Arc::new(EngineMetrics::new());
        let metrics_thread = Arc::clone(&metrics);
        let mut max_batch = max_num_seqs.max(1);
        if matches!(mode, EngineMode::Gb300Full | EngineMode::Gb300Probe) {
            ensure!(
                max_batch <= super::model::DP_MAX_LOCAL_BATCH * 16,
                "real-engine max_num_seqs ({max_batch}) exceeds max multi-GPU DP bound ({})",
                super::model::DP_MAX_LOCAL_BATCH * 16
            );
        }

        // Initialize GPU model synchronously before serving requests so startup errors fail fast.
        let mut runner = match mode {
            EngineMode::Gb300Full => {
                on_phase("Opening 48 safetensors shards (475 GiB zero-copy mmap)");
                let store = Arc::new(SafetensorsStore::open(
                    model_dir,
                    ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER.saturating_sub(8),
                )?);
                let engram_hasher = if let Some(ref tok) = tokenizer {
                    on_phase("Building Engram 99K compressed-vocab hasher (Grace CPU, 0 HBM)");
                    Some(Arc::new(EngramHasher::from_tokenizer(tok.inner())))
                } else {
                    None
                };
                let mut r = Gb300ModelRunner::load_full_with_engram(
                    &store,
                    engram_hasher,
                    max_batch,
                    &mut on_phase,
                )?;
                let slot_cap = r.max_global_slots();
                if max_batch > slot_cap {
                    tracing::warn!(
                        requested = max_batch,
                        runner_slot_capacity = slot_cap,
                        step_token_capacity = r.scratch_max_batch(),
                        "Clamping max_num_seqs to VRAM-sized runner slot capacity for this GPU count"
                    );
                    max_batch = slot_cap;
                }
                on_phase("Warming SM103 B=1..16 real-KV + Engram CUDA Graphs");
                r.warmup_real_b1()?;
                r.warmup_dp_c1_graphs()?;
                Some(r)
            }
            EngineMode::Gb300Probe => {
                on_phase("Loading Layer-0 SM103 probe weights (<2 GiB HBM)");
                let store = SafetensorsStore::open(model_dir, 12)?;
                Some(Gb300ModelRunner::load_single_layer_probe(&store, max_batch)?)
            }
            EngineMode::Mock => {
                on_phase("Initializing mock streaming backend");
                None
            }
        };

        if let Some(ref mut r) = runner {
            r.set_metrics(Arc::clone(&metrics_thread));
        }

        // Background 5-second stall & low-HBM watchdog (zero CUDA calls; exits via Weak drop).
        if matches!(mode, EngineMode::Gb300Full | EngineMode::Gb300Probe) {
            let weak_metrics = Arc::downgrade(&metrics);
            let _ = thread::Builder::new()
                .name("ds-watchdog".to_string())
                .spawn(move || {
                    let mut last_alert_seq = 0u64;
                    let mut low_hbm_warned = false;
                    while let Some(m) = weak_metrics.upgrade() {
                        let snap = m.flight_snapshot();
                        let hbm_mib = snap.node1_hbm_free_bytes.map(|b| wide_f64(b) / (1024.0 * 1024.0));
                        let ram_gib = snap.node0_ram_free_bytes.map(|b| wide_f64(b) / (1024.0 * 1024.0 * 1024.0));
                        if let Some(mib) = hbm_mib {
                            if mib < 128.0 && !low_hbm_warned {
                                low_hbm_warned = true;
                                tracing::warn!(
                                    node1_hbm_free_mib = format_args!("{mib:.1}"),
                                    running = snap.running,
                                    phase = snap.phase.as_str(),
                                    "Low GB300 HBM3e free memory detected (<128 MiB)"
                                );
                            } else if mib >= 256.0 {
                                low_hbm_warned = false;
                            }
                        }
                        if snap.inflight_ms > 60_000 && snap.step_seq != last_alert_seq {
                            last_alert_seq = snap.step_seq;
                            m.watchdog_stalls_total
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            tracing::error!(
                                phase = snap.phase.as_str(),
                                layer = ?snap.layer,
                                subop = snap.subop.as_str(),
                                batch = snap.batch,
                                step_seq = snap.step_seq,
                                inflight_ms = snap.inflight_ms,
                                running = snap.running,
                                waiting = snap.waiting,
                                node1_hbm_free_mib = ?hbm_mib,
                                node0_ram_free_gib = ?ram_gib,
                                "WATCHDOG: ds-engine-core step stalled >60s"
                            );
                            if let Ok(mut f) = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open("/tmp/ds-watchdog-stall.jsonl")
                            {
                                use std::io::Write as _;
                                let _ = writeln!(
                                    f,
                                    "{{\"phase\":\"{}\",\"layer\":{},\"subop\":\"{}\",\"batch\":{},\"step_seq\":{},\"inflight_ms\":{},\"running\":{},\"waiting\":{},\"node1_hbm_free_bytes\":{}}}",
                                    snap.phase.as_str(),
                                    snap.layer.map_or_else(|| "null".into(), |l| l.to_string()),
                                    snap.subop.as_str(),
                                    snap.batch,
                                    snap.step_seq,
                                    snap.inflight_ms,
                                    snap.running,
                                    snap.waiting,
                                    snap.node1_hbm_free_bytes.map_or_else(|| "null".into(), |b| b.to_string()),
                                );
                            }
                        }
                        drop(m);
                        thread::sleep(Duration::from_secs(5));
                    }
                });
        }

        let engram_hasher_for_thread = runner.as_ref().and_then(|r| r.engram_hasher.clone());
        let tok_for_thread = tokenizer.map(Arc::new);

        let think_close_id = tok_for_thread
            .as_ref()
            .and_then(|t| t.encode("</think>").ok())
            .and_then(|ids| ids.last().copied());
        let grammar_compiler = crate::structured::StructuredFactory::from_tokenizer_file(
            &model_dir.join("tokenizer.json"),
            think_close_id,
        )
        .ok()
        .map(|sf| Arc::new(crate::structured::AsyncGrammarCompiler::new(sf, 2)));
        let grammar_compiler_for_thread = grammar_compiler.clone();
        let mode_label = format!("{mode:?}");
        let mut boot_diag = if let Some(ref r) = runner {
            r.boot_diagnostics(&mode_label)
        } else {
            crate::metrics::BootDiagnostics {
                engine_mode: mode_label,
                ..Default::default()
            }
        };
        boot_diag.grammar_compiler_enabled = grammar_compiler.is_some();
        metrics.set_boot_diagnostics(boot_diag);

        let join = thread::Builder::new()
            .name("ds-engine-core".to_string())
            .spawn(move || {
                // Gb300Full uses GPU-side `PagedKvSource`; cap host bookkeeping allocator so
                // `max_batch = 2048..4096` never wastes ~16 GiB RAM on 268M dummy BlockEntry structs.
                let kv_blocks = max_batch.clamp(1, 256)
                    * (GB300_ACTUAL_MAX_CONTEXT_TOKENS / KV_BLOCK_TOKENS);
                let mut kv = PagedKvAllocator::new(kv_blocks);
                let mut waiting: VecDeque<PendingJob> = VecDeque::new();
                let mut active: Vec<ActiveSeq> = Vec::with_capacity(max_batch);
                let dp_world_slots = runner
                    .as_ref()
                    .filter(|r| r.dp_attn_enabled())
                    .map_or(1, super::model::Gb300ModelRunner::dp_world_size);
                let mut free_slots = FreeSlotPool::new(max_batch, dp_world_slots);
                let mut slot_kv_dirty: Vec<bool> = vec![false; max_batch];
                let mut slot_gpu_dec_min_win_pos: Vec<usize> = vec![0; max_batch];
                let mut reserved_decode_blocks: usize = 0;
                let mut step_arena = BumpArena::new(4 * 1024 * 1024);
                let mut slot_dspark_win = vec![DsparkSlotWindowState::new(); max_batch];
                let mut slot_dspark_steps = vec![0usize; max_batch];
                let mut slot_dspark_accepted = vec![0usize; max_batch];
                let mut slot_dspark_us = vec![[0u64; 3]; max_batch];
                let mut lane_state = lane::State::new();
                let mut deferred_sends: Vec<DeferredTokenSend> = Vec::with_capacity(max_batch);
                let mut fleet_corpora = FleetCorpusPool::new();
                let _keep_gc = grammar_compiler_for_thread;
                let pad_cid = engram_hasher_for_thread
                    .as_ref()
                    .map_or(2, |h| h.pad_compressed_id());

                info!(?mode, max_batch, "ds-engine continuous-batching scheduler started");

                loop {
                    let snaps = runner.as_ref().map_or(0, super::model::Gb300ModelRunner::prefix_cache_len);
                    metrics_thread.update_scheduler_gauges(
                        active.len(),
                        waiting.len(),
                        kv.num_blocks().saturating_sub(kv.free_blocks()),
                        kv.num_blocks(),
                        snaps,
                    );
                    // Drain newly submitted requests without blocking if active work exists.
                    // When idle with deferred post-boot CUDA Graphs still queued, warm ONE graph
                    // per tick (immediately preempted if a request arrives in `submit_rx`!).
                    if active.is_empty() && waiting.is_empty() {
                        if !deferred_sends.is_empty() {
                            flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                        }
                        if let Ok(job) = submit_rx.try_recv() {
                            waiting.push_back(job);
                        } else if let Some(ref mut r) = runner {
                            if r.has_pending_idle_warmup() {
                                if let Err(e) = r.warmup_next_idle_task() {
                                    tracing::warn!(error = %e, "Post-boot idle warmup task failed");
                                }
                                continue;
                            }
                            match submit_rx.recv() {
                                Ok(job) => waiting.push_back(job),
                                Err(_) => break,
                            }
                        } else {
                            match submit_rx.recv() {
                                Ok(job) => waiting.push_back(job),
                                Err(_) => break, // channel closed -> clean shutdown
                            }
                        }
                    }
                    while let Ok(job) = submit_rx.try_recv() {
                        waiting.push_back(job);
                    }

                    // Drop disconnected queued requests even while active batch is full
                    prune_cancelled_waiting(&mut waiting);

                    // Admit waiting sequences up to max_batch with prefix-cache matching
                    // and pool-exhaustion safety (reject impossible requests, defer transient OOM).
                    let trace_admit_t0 = if crate::trace_dump::is_trace_active() && !waiting.is_empty() {
                        Some((Instant::now(), waiting.len()))
                    } else {
                        None
                    };
                    let prev_active_len = active.len();
                    admit_waiting_sequences_with_affinity(
                        &mut waiting,
                        &mut active,
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                        max_batch,
                        mode,
                        pad_cid,
                        runner.as_ref(),
                        Some(&metrics_thread),
                    );
                    if active.len() > prev_active_len
                        && active.len() == 1
                        && let Some(ref mut r) = runner
                    {
                        r.on_new_b1_request();
                    }
                    if let Some((t0, prev_wait)) = trace_admit_t0 {
                        crate::trace_dump::record_engine_step(&crate::trace_dump::StepTraceEvent {
                            dur_us: total_u64(t0.elapsed().as_micros()),
                            kind: "admit",
                            active: active.len(),
                            waiting: waiting.len(),
                            decode_ready: 0,
                            prefill_ready: prev_wait,
                            batch: prev_wait.saturating_sub(waiting.len()),
                            pos_max: active.iter().map(|s| s.req.prompt_tokens.len()).max().unwrap_or(0),
                            prompt_tokens: active.last().map_or(0, |s| s.req.prompt_tokens.len()),
                            cached_tokens: 0,
                            temps: Vec::new(),
                            dspark_synced: 0,
                            dspark_emitted: 0,
                            dspark_accepted: 0,
                            dspark_skip_reason: None,
                            draft_us: 0,
                            verify_us: 0,
                            node1_hbm_free_mib: None,
                        });
                    }

                    // Cancel any active sequences whose client disconnected (covers both prefill and decode)
                    for s in &active {
                        slot_kv_dirty[s.seq_slot] = true;
                    }
                    prune_cancelled_active(
                        &mut active,
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                    );
                    if let Some(ref mut r) = runner {
                        for slot in free_slots.iter() {
                            if slot_kv_dirty[slot] {
                                let _ = sync_slot_dec_min_win_pos(
                                    r,
                                    &mut slot_gpu_dec_min_win_pos,
                                    slot,
                                    0,
                                );
                                r.release_idle_slot_kv_if_held(slot);
                                slot_kv_dirty[slot] = false;
                            }
                        }
                    }

                    let snaps = runner.as_ref().map_or(0, super::model::Gb300ModelRunner::prefix_cache_len);
                    metrics_thread.update_scheduler_gauges(
                        active.len(),
                        waiting.len(),
                        kv.num_blocks().saturating_sub(kv.free_blocks()),
                        kv.num_blocks(),
                        snaps,
                    );

                    if active.is_empty() {
                        if !deferred_sends.is_empty() {
                            flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                        }
                        if let Some(ref mut r) = runner {
                            let _ = r.poll_pending_prefix_save();
                        }
                        continue;
                    }

                    // Full GB300 fast path: Grace-UVA prefix snapshot reuse + power-of-2 causal
                    // chunked prefill (<=16 tokens/step) + lossless greedy DSpark-5 speculative
                    // decode at B=1 + interleaved batched decode for continuous batching!
                    if mode == EngineMode::Gb300Full
                        && let Some(ref mut r) = runner {
                            // 1. Try restoring all newly admitted sequences (or coalesced peers when a
                            // new prefix snapshot just landed) in parallel across GPUs.
                            let newly_admitted: Vec<usize> = active
                                .iter()
                                .enumerate()
                                .filter_map(|(i, s)| {
                                    (s.prefill_idx == 0
                                        && s.pos == 0
                                        && s.last_prefix_check_snaps != snaps
                                        && s.cache_slide_jump.is_none())
                                        .then_some(i)
                                })
                                .collect();
                            if !newly_admitted.is_empty() {
                                for &i in &newly_admitted {
                                    active[i].last_prefix_check_snaps = snaps;
                                    let slot = active[i].seq_slot;
                                    let _ = sync_slot_dec_min_win_pos(
                                        r,
                                        &mut slot_gpu_dec_min_win_pos,
                                        slot,
                                        0,
                                    );
                                    slot_dspark_win[slot].reset();
                                    slot_dspark_steps[slot] = 0;
                                    slot_dspark_accepted[slot] = 0;
                                    slot_dspark_us[slot] = [0; 3];
                                }
                                let trace_pr_t0 = if crate::trace_dump::is_trace_active() {
                                    Some(Instant::now())
                                } else {
                                    None
                                };
                                let batch_res = {
                                    let reqs: Vec<(usize, crate::prefix_policy::PrefixView<'_>, usize)> =
                                        newly_admitted
                                            .iter()
                                            .map(|&i| (active[i].seq_slot, active[i].prefix(), 0))
                                            .collect();
                                    r.restore_prefix_snapshots_batch(&reqs)
                                };
                                if let Ok(restored_list) = batch_res {
                                    for (&i, item) in newly_admitted.iter().zip(restored_list.into_iter()) {
                                        if let Some((restored_len, hist, dspark_seeded_len)) = item {
                                            let seq = &mut active[i];
                                            seq.prefill_idx = restored_len;
                                            seq.pos = restored_len;
                                            seq.engram_hist = hist;
                                            seq.cached_tokens = restored_len;
                                            seq.enc_swa_clean_after_restore =
                                                dspark_seeded_len > 0;
                                            // Any prior CacheSlide jump prepared at an earlier `prefill_idx`
                                            // is now stale and must be dropped so `seam_end < cur` can never occur.
                                            seq.cache_slide_jump = None;
                                            slot_dspark_win[seq.seq_slot]
                                                .on_prefix_restore(dspark_seeded_len);
                                            let dspark_restored = slot_dspark_win[seq.seq_slot]
                                                .is_decode_ready(restored_len);
                                            if let Some(t0) = trace_pr_t0 {
                                                crate::trace_dump::record_engine_step(&
                                                    crate::trace_dump::StepTraceEvent {
                                                        dur_us: total_u64(t0.elapsed().as_micros()),
                                                        kind: "prefix_restore",
                                                        active: 0,
                                                        waiting: 0,
                                                        decode_ready: 0,
                                                        prefill_ready: 1,
                                                        batch: restored_len,
                                                        pos_max: restored_len,
                                                        prompt_tokens: seq.req.prompt_tokens.len(),
                                                        cached_tokens: restored_len,
                                                        temps: Vec::new(),
                                                        dspark_synced: usize::from(dspark_restored),
                                                        dspark_emitted: 0,
                                                        dspark_accepted: 0,
                                                        dspark_skip_reason: None,
                                                        draft_us: 0,
                                                        verify_us: 0,
                                                        node1_hbm_free_mib: None,
                                                    },
                                                );
                                            }
                                        }
                                    }
                                }
                                if cacheslide::cacheslide_enabled() {
                                    for &i in &newly_admitted {
                                        let (slot, restored_len, uncached_rem, eligible) = {
                                            let seq = &active[i];
                                            let max_strict =
                                                seq.req.prompt_tokens.len().saturating_sub(1);
                                            let rem = max_strict.saturating_sub(seq.prefill_idx);
                                            let ok = seq.cache_slide_jump.is_none()
                                                && seq.images.is_empty()
                                                && seq.req.images.is_empty()
                                                && rem >= cacheslide::CACHESLIDE_MIN_SUFFIX_TOKENS;
                                            (seq.seq_slot, seq.prefill_idx, rem, ok)
                                        };
                                        if !eligible {
                                            continue;
                                        }
                                        if let Ok(Some((jump, saved))) = r
                                            .try_prepare_cacheslide_jump(
                                                slot,
                                                active[i].prefix(),
                                                restored_len,
                                            )
                                        {
                                            // Only attach a deferred seam-based jump when it saves
                                            // a meaningful share (>= 20%) of the uncached prompt;
                                            // tiny stray header matches on long prompts would otherwise
                                            // serialize 2-Wave YOCO parallel cold prefill.
                                            if jump.seam_end == restored_len {
                                                let saved = jump.saved_suffix_tokens();
                                                let suffix_end = jump.suffix_end;
                                                let suffix_hist = jump.suffix_engram_hist;
                                                let dspark_seeded = jump.dspark_seeded_len;
                                                if r.complete_cacheslide_jump(slot, jump).is_ok() {
                                                    let seq = &mut active[i];
                                                    seq.prefill_idx = suffix_end;
                                                    seq.pos = suffix_end;
                                                    seq.engram_hist = suffix_hist;
                                                    seq.cached_tokens =
                                                        seq.cached_tokens.saturating_add(saved);
                                                    seq.enc_swa_clean_after_restore =
                                                        dspark_seeded > 0;
                                                    seq.used_cache_slide = true;
                                                    slot_dspark_win[slot]
                                                        .on_prefix_restore(dspark_seeded);
                                                }
                                            } else if jump.seam_end > restored_len
                                                && saved.saturating_mul(5) >= uncached_rem
                                            {
                                                active[i].cache_slide_jump = Some(jump);
                                            }
                                        }
                                    }
                                }
                            }

                            // One explicit lane transition (`crate::lane`) replaces the scattered
                            // `has_prefill` / `has_decode` / `prefill_turn` decision.
                            let has_prefill = active.iter().any(|s| {
                                seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                    == SeqPhase::Prefilling
                            });
                            let has_decode = active.iter().any(|s| {
                                seq_phase(s.prefill_idx, s.req.prompt_tokens.len()) == SeqPhase::Decoding
                            });
                            // Coalesce same-salt peers onto active in-flight producers so
                            // concurrent requests sharing a prefix never duplicate prefill
                            // (`specs/PrefixCoalesceEvict.tla`), and identify whether the next
                            // eligible prefill candidate is a short warm-hit tail (< 1,024 tokens).
                            let prefill_candidate = if has_prefill {
                                let peers: Vec<crate::prefix_policy::PrefillPeer<'_>> = active
                                    .iter()
                                    .map(|s| crate::prefix_policy::PrefillPeer {
                                        prefill_idx: s.prefill_idx,
                                        images: &s.images,
                                        prompt_tokens: &s.req.prompt_tokens,
                                        cache_salt: s.req.cache_salt.as_deref(),
                                    })
                                    .collect();
                                crate::prefix_policy::select_prefill_candidate(&peers)
                            } else {
                                None
                            };
                            let has_short_prefill = prefill_candidate.is_some_and(|idx| {
                                active[idx]
                                    .req
                                    .prompt_tokens
                                    .len()
                                    .saturating_sub(active[idx].prefill_idx)
                                    < lane::SHORT_PREFILL_TOKENS
                            });
                            let cp4_fast_avail = r.loaded_uva_experts() == 0
                                && r.max_prefill_chunk() >= 4096
                                && crate::model::tp_prefill::cp_prefill_env_enabled();
                            let cp4_burst_prefill_enabled = {
                                static ENABLED: std::sync::OnceLock<bool> =
                                    std::sync::OnceLock::new();
                                *ENABLED.get_or_init(|| {
                                    std::env::var("SAGE_CP4_BURST_PREFILL")
                                        .map_or(true, |v| v != "0" && v != "false")
                                })
                            };
                            let cp4_long_burst = cp4_fast_avail
                                && cp4_burst_prefill_enabled
                                && prefill_candidate.is_some_and(|idx| {
                                    active[idx]
                                        .req
                                        .prompt_tokens
                                        .len()
                                        .saturating_sub(active[idx].prefill_idx)
                                        >= 16_384
                                })
                                && active
                                    .iter()
                                    .filter(|s| {
                                        s.req
                                            .prompt_tokens
                                            .len()
                                            .saturating_sub(s.prefill_idx)
                                            >= 16_384
                                    })
                                    .count()
                                    >= 1;
                            let mid_cp4_prompt = cp4_long_burst
                                || prefill_candidate.is_some_and(|idx| {
                                    should_complete_mid_cp4_prompt(
                                        cp4_fast_avail,
                                        active[idx].prefill_idx,
                                        active[idx].req.prompt_tokens.len(),
                                        active[idx].cached_tokens,
                                    )
                                });
                            lane_state = lane::step(
                                lane_state,
                                lane::Event {
                                    has_prefill,
                                    has_decode: has_decode && !mid_cp4_prompt,
                                    has_short_prefill,
                                },
                            );

                            if lane_state.chosen == Lane::Prefill {
                                let lane_t0 = Instant::now();
                                // `Lane::Prefill` can only be chosen off a Prefilling sequence,
                                // and strict total order guarantees at least one non-waiting peer.
                                let p_idx = prefill_candidate.unwrap_or(0);
                                let target = compute_shared_prefix_target(p_idx, &active, &waiting);
                                // Batched concurrent multi-token chunked prefill packing:
                                // - On DP=N (`r.dp_attn_enabled()`), pack contiguous multi-token chunks
                                //   (`take = 1..=64` tokens/seq/step, filling up to `local_max_batch` per GPU
                                //   = up to `4,096` tokens/step!) for text-only sequences with `rlen <= 512`,
                                //   stopping 1 token before `plen` (`skip_lm_head = true`, zero LM head GEMM!)
                                //   and never skipping a 128-token `WindowBlock` capture boundary!
                                // - Once sequences reach `rlen == 1`, emit ALL first tokens together in one step!
                                let p_rem = active[p_idx]
                                    .req
                                    .prompt_tokens
                                    .len()
                                    .saturating_sub(active[p_idx].prefill_idx);
                                let has_peer_shared = has_peer_shared_prefix(p_idx, &active, &waiting);

                                // DP=N Parallel 21-Layer YOCO Cold Prefill:
                                // When >= 2 GPUs have concurrent long cold prompts (`rem > 512`), pack
                                // up to 64 tokens/seq/step (safe inside `WINDOW_RING_CAP = 192`!) across
                                // ALL GPUs simultaneously (`local_max_batch` tok/GPU = up to 4,096 tok/step)
                                // executing ONLY Encoder layers `0..21` (CUDA-Graph captured `mode_tag = 3`),
                                // stopping on an even position `plen - 256` so the final 256..384 tokens
                                // run through all 40 layers with exact `slot_dec_min_win_pos`, DSpark-5 seed,
                                // and KvPark persistence!
                                if r.dp_attn_enabled() && r.dp_world_size() > 1 && !has_peer_shared {
                                    let ep_n = r.dp_world_size().max(1);
                                    let (dp_global_cap, local_cap) = effective_dp_prefill_caps(
                                        r.dp_max_global_b(),
                                        r.max_local_prefill_chunk(),
                                        ep_n,
                                        dp_prefill_max_b(),
                                    );
                                    let yoco_candidates: Vec<usize> = active
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, s)| {
                                            is_yoco_cold_prefill_candidate(
                                                s.req.prompt_tokens.len(),
                                                s.prefill_idx,
                                                s.cached_tokens,
                                                s.enc_swa_clean_after_restore,
                                                s.cache_slide_jump.is_some(),
                                                !s.req.images.is_empty()
                                                    || !s.encoded_images.is_empty(),
                                            )
                                        })
                                        .map(|(i, _)| i)
                                        .collect();
                                    let mut rank_seqs = [0usize; 16];
                                    for &idx in &yoco_candidates {
                                        rank_seqs[active[idx].seq_slot % ep_n] += 1;
                                    }
                                    let distinct_ranks = (0..ep_n).filter(|&rk| rank_seqs[rk] > 0).count();
                                    if distinct_ranks >= 2 && local_cap >= 4 {
                                        // Wave 23A / 28A / 35B: 2-Wave Sequential-Chunk YOCO scaled up to
                                        // `dp_max_global_b().min(SAGE_DP_PREFILL_MAX_B)` (default `8192`,
                                        // ready for `16384`) while strictly respecting per-GPU local scratch
                                        // capacity `max_local_prefill_chunk()`. Each sequence packs up to 256
                                        // tok/step (`half <= 64` inside `WINDOW_RING_CAP = 192`) through ONE
                                        // 1.0x-weight SM120 MoE pass + 4-slice W2||Q8-RS + CUDA Graph!
                                        let yoco_2wave_env = {
                                            static Y2W: std::sync::OnceLock<bool> =
                                                std::sync::OnceLock::new();
                                            *Y2W.get_or_init(|| {
                                                std::env::var("SAGE_YOCO_2WAVE")
                                                    .map_or(true, |v| v != "0" && v != "false")
                                            })
                                        };
                                        let can_2wave = yoco_2wave_env
                                            && local_cap >= 256
                                            && dp_global_cap >= 1024
                                            && distinct_ranks == ep_n
                                            && r.loaded_uva_experts() == 0
                                            && ds41::HIDDEN_SIZE == 5120
                                            && ds41::NUM_EXPERTS_PER_TOK == 6;
                                        let mut yoco_plan: Vec<(usize, usize)> =
                                            Vec::with_capacity(yoco_candidates.len());
                                        let mut total_toks = 0usize;
                                        let mut use_2wave_layout = false;
                                        if can_2wave {
                                            let mut r_used2 = [0usize; 16];
                                            let mut plan2: Vec<(usize, usize)> =
                                                Vec::with_capacity(yoco_candidates.len());
                                            let mut tot2 = 0usize;
                                            for &idx in &yoco_candidates {
                                                let s = &active[idx];
                                                let owner = s.seq_slot % ep_n;
                                                let rem_cap = local_cap.saturating_sub(r_used2[owner]);
                                                if rem_cap < 4 {
                                                    continue;
                                                }
                                                let cur = s.prefill_idx;
                                                if (cur & 1) != 0 {
                                                    continue;
                                                }
                                                let plen = s.req.prompt_tokens.len();
                                                let stop_pos = plen.saturating_sub(256) & !1;
                                                if stop_pos <= cur {
                                                    continue;
                                                }
                                                let avail = stop_pos - cur;
                                                let fair_k = (local_cap / rank_seqs[owner].max(1)).clamp(4, 128);
                                                let take = (avail.min(fair_k).min(rem_cap)) & !3;
                                                if take >= 4 {
                                                    r_used2[owner] += take;
                                                    tot2 += take;
                                                    plan2.push((idx, take));
                                                }
                                            }
                                            if tot2 >= 1024
                                                && (0..ep_n).all(|rk| r_used2[rk] >= 16)
                                                && plan2.iter().any(|&(_, t)| t > 64)
                                            {
                                                yoco_plan = plan2;
                                                total_toks = tot2;
                                                use_2wave_layout = true;
                                            }
                                        }
                                        if !use_2wave_layout {
                                            let mut rank_used = [0usize; 16];
                                            for &idx in &yoco_candidates {
                                                let s = &active[idx];
                                                let owner = s.seq_slot % ep_n;
                                                let rem_cap = local_cap.saturating_sub(rank_used[owner]);
                                                if rem_cap < 2 {
                                                    continue;
                                                }
                                                let cur = s.prefill_idx;
                                                if (cur & 1) != 0 {
                                                    continue;
                                                }
                                                let plen = s.req.prompt_tokens.len();
                                                let stop_pos = plen.saturating_sub(256) & !1;
                                                if stop_pos <= cur {
                                                    continue;
                                                }
                                                let avail = stop_pos - cur;
                                                let fair_k = (local_cap / rank_seqs[owner].max(1)).clamp(2, 64);
                                                let mut take = avail.min(fair_k).min(rem_cap);
                                                if ((cur + take) & 1) != 0 {
                                                    take = take.saturating_sub(1);
                                                }
                                                if take >= 2 {
                                                    rank_used[owner] += take;
                                                    total_toks += take;
                                                    yoco_plan.push((idx, take));
                                                }
                                            }
                                        }
                                        // Wave 39.2 / Wave 45D: 2-Wave 21-layer YOCO (`128` tok/seq across
                                        // all GPUs) unlocks at `>= 1,024` tokens (`8..16` concurrent long
                                        // prompts including `ctx32k` `16 x 26K = 2,048` tok/step) while
                                        // `1..4` prompts (`<= 512`) and unbalanced 1-wave steps stay on `CP4`.
                                        let yoco_min_toks =
                                            dp_yoco_min_tokens(cp4_fast_avail, use_2wave_layout);
                                        if total_toks < yoco_min_toks {
                                            // Wave 45D: If YOCO candidates landed on an ODD exact prefix
                                            // length (e.g. `cur = 65` or `113`), advance all odd-`cur`
                                            // candidates by +1 token in ONE ~1 ms packed DP step so every
                                            // prompt aligns even and immediately enters 2-Wave YOCO!
                                            let odd_align_indices: Vec<usize> = yoco_candidates
                                                .iter()
                                                .copied()
                                                .filter(|&idx| {
                                                    let s = &active[idx];
                                                    let cur = s.prefill_idx;
                                                    (cur & 1) != 0
                                                        && cur + 256 < s.req.prompt_tokens.len()
                                                })
                                                .take(r.scratch_max_batch())
                                                .collect();
                                            let aligned_would_unlock = !odd_align_indices.is_empty()
                                                && yoco_candidates.len() >= 2
                                                && (!cp4_fast_avail
                                                    || (distinct_ranks == ep_n
                                                        && yoco_candidates.len().saturating_mul(128)
                                                            >= dp_yoco_min_tokens(
                                                                cp4_fast_avail,
                                                                true,
                                                            )));
                                            if aligned_would_unlock {
                                                if !deferred_sends.is_empty() {
                                                    flush_deferred_sends(
                                                        &mut deferred_sends,
                                                        &metrics_thread,
                                                    );
                                                }
                                                let nb = odd_align_indices.len();
                                                let mut mask_sync_err: Option<anyhow::Error> = None;
                                                for &idx in &odd_align_indices {
                                                    let s = &active[idx];
                                                    if let Err(e) = sync_slot_dec_min_win_pos(
                                                        r,
                                                        &mut slot_gpu_dec_min_win_pos,
                                                        s.seq_slot,
                                                        s.yoco_dec_min_win_pos,
                                                    ) {
                                                        mask_sync_err = Some(e);
                                                        break;
                                                    }
                                                }
                                                let mut batch_tids = Vec::with_capacity(nb);
                                                let mut batch_pos = Vec::with_capacity(nb);
                                                let mut batch_slots = Vec::with_capacity(nb);
                                                let mut batch_hist = Vec::with_capacity(nb);
                                                for &idx in &odd_align_indices {
                                                    let s = &active[idx];
                                                    let cur = s.prefill_idx;
                                                    batch_tids.push(s.req.prompt_tokens[cur]);
                                                    batch_pos.push(count_i32(cur));
                                                    batch_slots.push(count_i32(s.seq_slot));
                                                    batch_hist.push(s.engram_hist);
                                                }
                                                let align_res = if let Some(e) = mask_sync_err {
                                                    Err(e)
                                                } else {
                                                    r.forward_real_prefill_step(
                                                        &batch_tids,
                                                        &batch_pos,
                                                        &batch_slots,
                                                        &batch_hist,
                                                    )
                                                };
                                                match align_res {
                                                    Ok(()) => {
                                                        let max_local_align = nb.div_ceil(ep_n);
                                                        let seeded_this_step = r.has_dspark()
                                                            && r.dp_attn_enabled()
                                                            && r.last_dp_step_seeded_dspark()
                                                            && max_local_align <= r.local_step_cap()
                                                            && (r.local_step_cap() > 1024
                                                                || (nb < 2048
                                                                    && crate::model::batch_size_overlaps_dspark_seed(
                                                                        max_local_align,
                                                                    )));
                                                        for (bi, &idx) in
                                                            odd_align_indices.iter().enumerate()
                                                        {
                                                            let cid = engram_hasher_for_thread
                                                                .as_deref()
                                                                .map_or(pad_cid, |eh| {
                                                                    eh.compress_id(batch_tids[bi])
                                                                });
                                                            let seq = &mut active[idx];
                                                            let slot_u = seq.seq_slot;
                                                            let new_pos = seq.prefill_idx + 1;
                                                            let plen = seq.req.prompt_tokens.len();
                                                            seq.prefill_idx = new_pos;
                                                            seq.pos = new_pos;
                                                            seq.engram_hist = [
                                                                seq.engram_hist[1],
                                                                seq.engram_hist[2],
                                                                cid,
                                                            ];
                                                            slot_dspark_win[slot_u]
                                                                .on_prefill_chunk(
                                                                    1,
                                                                    usize::from(seeded_this_step),
                                                                );
                                                            if should_clear_yoco_dec_min_win_pos(
                                                                seq.yoco_dec_min_win_pos,
                                                                new_pos,
                                                                plen,
                                                            ) {
                                                                seq.yoco_dec_min_win_pos = 0;
                                                                let _ = sync_slot_dec_min_win_pos(
                                                                    r,
                                                                    &mut slot_gpu_dec_min_win_pos,
                                                                    slot_u,
                                                                    0,
                                                                );
                                                            }
                                                            if new_pos.is_multiple_of(128)
                                                                && new_pos < plen
                                                            {
                                                                let capture_mtp =
                                                                    slot_dspark_win[slot_u]
                                                                        .can_capture_window_block(
                                                                            new_pos,
                                                                        );
                                                                let _ = r
                                                                    .capture_prefill_window_block(
                                                                        slot_u,
                                                                        new_pos,
                                                                        capture_mtp,
                                                                    );
                                                            }
                                                        }
                                                        let _ = r.poll_pending_prefix_save();
                                                    }
                                                    Err(e) => {
                                                        let msg = format!("{e:#}");
                                                        error!(
                                                            error = %msg,
                                                            "GPU DP=N YOCO odd-parity alignment step failed"
                                                        );
                                                        for seq in active.drain(..) {
                                                            kv.release_blocks(&seq.kv_blocks);
                                                            reserved_decode_blocks =
                                                                reserved_decode_blocks
                                                                    .saturating_sub(
                                                                        seq.reserved_decode_blocks,
                                                                    );
                                                            free_slots.push_back(seq.seq_slot);
                                                            let _ = seq
                                                                .tx
                                                                .send(StreamEvent::Error(msg.clone()));
                                                        }
                                                    }
                                                }
                                                lane_state = lane::record_elapsed_with_tokens(
                                                    lane_state,
                                                    total_u64(lane_t0.elapsed().as_micros()),
                                                    nb,
                                                );
                                                continue;
                                            }
                                        }
                                        if total_toks >= yoco_min_toks {
                                            if !deferred_sends.is_empty() {
                                                flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                                            }
                                            let mut batch_tids = Vec::with_capacity(total_toks);
                                            let mut batch_pos = Vec::with_capacity(total_toks);
                                            let mut batch_slots = Vec::with_capacity(total_toks);
                                            let mut batch_hist = Vec::with_capacity(total_toks);
                                            let mut end_hists: Vec<[i64; 3]> =
                                                Vec::with_capacity(yoco_plan.len());
                                            if use_2wave_layout {
                                                let mut mid_hists: Vec<[i64; 3]> =
                                                    Vec::with_capacity(yoco_plan.len());
                                                // Wave 0: first half (`take / 2`, even, <= 64) of every sequence.
                                                for &(idx, take) in &yoco_plan {
                                                    let s = &active[idx];
                                                    let cur = s.prefill_idx;
                                                    let half = take / 2;
                                                    let mut h = s.engram_hist;
                                                    for k in 0..half {
                                                        let tok = s.req.prompt_tokens[cur + k];
                                                        batch_tids.push(tok);
                                                        batch_pos.push(count_i32(cur + k));
                                                        batch_slots.push(count_i32(s.seq_slot));
                                                        batch_hist.push(h);
                                                        let cid = engram_hasher_for_thread
                                                            .as_deref()
                                                            .map_or(pad_cid, |eh| eh.compress_id(tok));
                                                        h = [h[1], h[2], cid];
                                                    }
                                                    mid_hists.push(h);
                                                }
                                                // Wave 1: second half (`take / 2`, even, <= 64) of every sequence.
                                                for (pi, &(idx, take)) in yoco_plan.iter().enumerate() {
                                                    let s = &active[idx];
                                                    let cur = s.prefill_idx;
                                                    let half = take / 2;
                                                    let mut h = mid_hists[pi];
                                                    for k in half..take {
                                                        let tok = s.req.prompt_tokens[cur + k];
                                                        batch_tids.push(tok);
                                                        batch_pos.push(count_i32(cur + k));
                                                        batch_slots.push(count_i32(s.seq_slot));
                                                        batch_hist.push(h);
                                                        let cid = engram_hasher_for_thread
                                                            .as_deref()
                                                            .map_or(pad_cid, |eh| eh.compress_id(tok));
                                                        h = [h[1], h[2], cid];
                                                    }
                                                    end_hists.push(h);
                                                }
                                            } else {
                                                for &(idx, take) in &yoco_plan {
                                                    let s = &active[idx];
                                                    let cur = s.prefill_idx;
                                                    let mut h = s.engram_hist;
                                                    for k in 0..take {
                                                        let tok = s.req.prompt_tokens[cur + k];
                                                        batch_tids.push(tok);
                                                        batch_pos.push(count_i32(cur + k));
                                                        batch_slots.push(count_i32(s.seq_slot));
                                                        batch_hist.push(h);
                                                        let cid = engram_hasher_for_thread
                                                            .as_deref()
                                                            .map_or(pad_cid, |eh| eh.compress_id(tok));
                                                        h = [h[1], h[2], cid];
                                                    }
                                                    end_hists.push(h);
                                                }
                                            }
                                            match r.forward_real_prefill_step_yoco(
                                                &batch_tids,
                                                &batch_pos,
                                                &batch_slots,
                                                &batch_hist,
                                                true,
                                            ) {
                                                Ok(()) => {
                                                    for (pi, &(idx, take)) in yoco_plan.iter().enumerate() {
                                                        let seq = &mut active[idx];
                                                        let slot_u = seq.seq_slot;
                                                        let new_pos = seq.prefill_idx + take;
                                                        seq.prefill_idx = new_pos;
                                                        seq.pos = new_pos;
                                                        seq.engram_hist = end_hists[pi];
                                                        seq.yoco_dec_min_win_pos = new_pos;
                                                        slot_dspark_win[slot_u].on_prefill_chunk(take, 0);
                                                    }
                                                    let _ = r.poll_pending_prefix_save();
                                                }
                                                Err(e) => {
                                                    let msg = format!("{e:#}");
                                                    error!(error = %msg, "GPU DP=N YOCO parallel cold prefill step failed");
                                                    for seq in active.drain(..) {
                                                        kv.release_blocks(&seq.kv_blocks);
                                                        reserved_decode_blocks = reserved_decode_blocks
                                                            .saturating_sub(seq.reserved_decode_blocks);
                                                        free_slots.push_back(seq.seq_slot);
                                                        let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                                    }
                                                }
                                            }
                                            lane_state = lane::record_elapsed_with_tokens(
                                                lane_state,
                                                total_u64(lane_t0.elapsed().as_micros()),
                                                total_toks,
                                            );
                                            continue;
                                        }
                                    }
                                }

                                let max_pack_rem = dp_pack_max_rem_for_cp4(
                                    r.dp_attn_enabled(),
                                    has_decode,
                                    sarathi_piggyback_enabled(),
                                    cp4_fast_avail,
                                );
                                // Wave 35A + 35B + 35C + 38C-2: Per-slot GPU `d_slot_dec_min_win_pos`
                                // masking makes `yoco_dec_min_win_pos > 0` 256-tok YOCO decoder tails
                                // 100% lossless inside packed 4-GPU DP prefill and Sarathi-Serve mixed
                                // prefill+decode; under HeteroMain (`has_decode && sarathi_piggyback`),
                                // cold 4K–32K+ prompts are admitted and stall-sliced into `<= 64`-tok
                                // strips so active decode streams never stall!
                                if !mid_cp4_prompt
                                    && !has_peer_shared
                                    && is_dp_pack_prefill_eligible(
                                        active[p_idx].req.prompt_tokens.len(),
                                        active[p_idx].prefill_idx,
                                        max_pack_rem,
                                        active[p_idx].cache_slide_jump.is_some(),
                                        !active[p_idx].req.images.is_empty()
                                            || !active[p_idx].encoded_images.is_empty(),
                                    )
                                {
                                    let max_pack = r.scratch_max_batch();
                                    let pack_indices: Vec<usize> = active
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, s)| {
                                            is_dp_pack_prefill_eligible(
                                                s.req.prompt_tokens.len(),
                                                s.prefill_idx,
                                                max_pack_rem,
                                                s.cache_slide_jump.is_some(),
                                                !s.req.images.is_empty()
                                                    || !s.encoded_images.is_empty(),
                                            )
                                        })
                                        .map(|(i, _)| i)
                                        .take(max_pack)
                                        .collect();

                                    // Fast multi-token chunked prefill + YOCO tail packing + Sarathi-Serve
                                    // Decode MoE Piggybacking (DP=N, full 40-layer step ONLY):
                                    // Packs contiguous prefill / YOCO tail tokens across all `N` GPUs AND
                                    // appends eligible active decode tokens to share ONE 70 GB MoE weight sweep!
                                    if r.dp_attn_enabled() && !pack_indices.is_empty() {
                                        let ep_n = r.dp_world_size().max(1);
                                        let dp_max_b = r.dp_max_global_b();
                                        let (raw_prefill_global_cap, _) = effective_dp_prefill_caps(
                                            dp_max_b,
                                            r.max_local_prefill_chunk(),
                                            ep_n,
                                            dp_prefill_max_b(),
                                        );
                                        // Wave 58C: When Wave 58A Super-Batch (`local_step_cap > 1024`)
                                        // is active, 2-wave strip-attention + 2-strip overlapped
                                        // `dspark_seed_kv` runs up to `dp_max_global_b = 8,192` with
                                        // 1x MoE weight reads and 100% DSpark KV sync! On legacy
                                        // `local_step_cap <= 1024`, keep packed prefills `< 2,048`
                                        // below the DBO threshold so Layer 39 seeds `DSpark` KV.
                                        let prefill_global_cap = if r.has_dspark()
                                            && r.local_step_cap() <= 1024
                                            && pack_indices.len() <= 1024
                                        {
                                            raw_prefill_global_cap.min(2_040)
                                        } else {
                                            raw_prefill_global_cap
                                        };
                                        let local_scratch_cap = r.max_local_prefill_chunk();
                                        let total_pack_rem_tokens: usize = pack_indices
                                            .iter()
                                            .map(|&idx| {
                                                active[idx]
                                                    .req
                                                    .prompt_tokens
                                                    .len()
                                                    .saturating_sub(active[idx].prefill_idx)
                                            })
                                            .sum();
                                        // Activate Sarathi decode piggybacking for chunked prefills:
                                        // `>= 64` rem tokens when decode streams are active (HeteroMain
                                        // stall slicer), `>= 512` otherwise so tiny pure-prefill bursts
                                        // drain directly into cached CUDA graphs.
                                        let sarathi_on = sarathi_piggyback_enabled()
                                            && total_pack_rem_tokens
                                                >= sarathi_min_pack_rem_tokens(has_decode)
                                            && pack_indices.len() <= 64;
                                        let all_fit_64_unconstrained =
                                            pack_indices.iter().all(|&idx| {
                                                let s = &active[idx];
                                                !s.has_logit_constraint()
                                                    && s.req
                                                        .prompt_tokens
                                                        .len()
                                                        .saturating_sub(s.prefill_idx)
                                                        <= 64
                                            });
                                        let single_seq_starts_at_zero = pack_indices.len() == 1
                                            && active[pack_indices[0]].prefill_idx == 0;
                                        let allow_packed_emit = sarathi_on
                                            || can_finish_packed_prefill_tail_for_batch(
                                                sarathi_piggyback_enabled(),
                                                has_decode,
                                                pack_indices.len(),
                                                all_fit_64_unconstrained,
                                                single_seq_starts_at_zero,
                                            );
                                        let prefill_cands: Vec<SarathiPrefillCand> = pack_indices
                                            .iter()
                                            .map(|&idx| {
                                                let s = &active[idx];
                                                SarathiPrefillCand {
                                                    active_idx: idx,
                                                    seq_slot: s.seq_slot,
                                                    prefill_idx: s.prefill_idx,
                                                    prompt_len: s.req.prompt_tokens.len(),
                                                    has_logit_constraint: s.has_logit_constraint(),
                                                    prefix_group_id: r
                                                        .slot_prefix_group_id(s.seq_slot),
                                                }
                                            })
                                            .collect();
                                        let decode_cands: Vec<SarathiDecodeCand> =
                                            if sarathi_on && has_decode {
                                                active
                                                    .iter()
                                                    .enumerate()
                                                    .filter(|(_, s)| {
                                                        is_sarathi_decode_piggyback_eligible(s)
                                                    })
                                                    .map(|(idx, s)| SarathiDecodeCand {
                                                        active_idx: idx,
                                                        seq_slot: s.seq_slot,
                                                        dspark_synced: slot_dspark_win[s.seq_slot]
                                                            .is_decode_ready(s.pos),
                                                        prefix_group_id: r
                                                            .slot_prefix_group_id(s.seq_slot),
                                                    })
                                                    .collect()
                                            } else {
                                                Vec::new()
                                            };
                                        let plan = plan_sarathi_piggyback_batch(
                                            &prefill_cands,
                                            &decode_cands,
                                            ep_n,
                                            dp_max_b,
                                            prefill_global_cap,
                                            local_scratch_cap,
                                            r.has_dspark(),
                                            allow_packed_emit,
                                        );
                                        let has_piggyback =
                                            !plan.piggyback_decode_indices.is_empty();
                                        let standalone_pack_ok = plan.prefill_tokens >= 2
                                            && (plan.prefill_chunks.len() >= 2
                                                || plan
                                                    .prefill_chunks
                                                    .first()
                                                    .is_some_and(|c| {
                                                        active[c.active_idx]
                                                            .req
                                                            .prompt_tokens
                                                            .len()
                                                            .saturating_sub(
                                                                active[c.active_idx].prefill_idx,
                                                            )
                                                            <= 64
                                                    }))
                                            && (plan.prefill_chunks.iter().any(|c| c.take > 1)
                                                || plan.prefill_chunks.len() >= 4);
                                        if plan.prefill_tokens > 0
                                            && (has_piggyback || standalone_pack_ok)
                                        {
                                            if !deferred_sends.is_empty() {
                                                flush_deferred_sends(
                                                    &mut deferred_sends,
                                                    &metrics_thread,
                                                );
                                            }
                                            // Sync per-slot GPU `d_slot_dec_min_win_pos` before the
                                            // step: YOCO tail slots carry their mask, decode slots = 0!
                                            let mut mask_sync_err: Option<anyhow::Error> = None;
                                            for c in &plan.prefill_chunks {
                                                let s = &active[c.active_idx];
                                                if let Err(e) = sync_slot_dec_min_win_pos(
                                                    r,
                                                    &mut slot_gpu_dec_min_win_pos,
                                                    s.seq_slot,
                                                    s.yoco_dec_min_win_pos,
                                                ) {
                                                    mask_sync_err = Some(e);
                                                    break;
                                                }
                                            }
                                            if mask_sync_err.is_none() {
                                                for &d_idx in &plan.piggyback_decode_indices {
                                                    let slot = active[d_idx].seq_slot;
                                                    if let Err(e) = sync_slot_dec_min_win_pos(
                                                        r,
                                                        &mut slot_gpu_dec_min_win_pos,
                                                        slot,
                                                        0,
                                                    ) {
                                                        mask_sync_err = Some(e);
                                                        break;
                                                    }
                                                }
                                            }
                                            let mut batch_tids =
                                                Vec::with_capacity(plan.total_tokens);
                                            let mut batch_pos =
                                                Vec::with_capacity(plan.total_tokens);
                                            let mut batch_slots =
                                                Vec::with_capacity(plan.total_tokens);
                                            let mut batch_hist =
                                                Vec::with_capacity(plan.total_tokens);
                                            let mut end_hists: Vec<[i64; 3]> =
                                                Vec::with_capacity(plan.prefill_chunks.len());
                                            for c in &plan.prefill_chunks {
                                                let s = &active[c.active_idx];
                                                let cur = s.prefill_idx;
                                                let mut h = s.engram_hist;
                                                for k in 0..c.take {
                                                    let tok = s.req.prompt_tokens[cur + k];
                                                    batch_tids.push(tok);
                                                    batch_pos.push(count_i32(cur + k));
                                                    batch_slots.push(count_i32(s.seq_slot));
                                                    batch_hist.push(h);
                                                    let cid = engram_hasher_for_thread
                                                        .as_deref()
                                                        .map_or(pad_cid, |eh| eh.compress_id(tok));
                                                    h = [h[1], h[2], cid];
                                                }
                                                end_hists.push(h);
                                            }
                                            for &d_idx in &plan.piggyback_decode_indices {
                                                let s = &active[d_idx];
                                                batch_tids.push(s.last_token);
                                                batch_pos.push(count_i32(s.pos));
                                                batch_slots.push(count_i32(s.seq_slot));
                                                batch_hist.push(s.engram_hist);
                                            }
                                            let step_res: Result<Option<Vec<u32>>> =
                                                if let Some(e) = mask_sync_err {
                                                    Err(e)
                                                } else if plan.emit_rows.is_empty() {
                                                    r.forward_real_prefill_step(
                                                        &batch_tids,
                                                        &batch_pos,
                                                        &batch_slots,
                                                        &batch_hist,
                                                    )
                                                    .map(|()| None)
                                                } else {
                                                    let mut emit_temps =
                                                        Vec::with_capacity(plan.emit_rows.len());
                                                    let mut emit_top_ps =
                                                        Vec::with_capacity(plan.emit_rows.len());
                                                    let mut emit_rng_seeds =
                                                        Vec::with_capacity(plan.emit_rows.len());
                                                    for &(a_idx, _) in &plan.emit_targets {
                                                        let seq = &mut active[a_idx];
                                                        emit_temps.push(seq.req.temperature);
                                                        emit_top_ps.push(seq.req.top_p);
                                                        emit_rng_seeds.push(next_step_rng_seed(
                                                            &mut seq.rng_state,
                                                        ));
                                                    }
                                                    r.forward_dp_step_skip_lm_head_and_sample_rows(
                                                        &batch_tids,
                                                        &batch_pos,
                                                        &batch_slots,
                                                        &plan.emit_rows,
                                                        &emit_temps,
                                                        &emit_top_ps,
                                                        &emit_rng_seeds,
                                                    )
                                                    .map(Some)
                                                };
                                            match step_res {
                                                Ok(emitted_opt) => {
                                                    // Only mark DSpark KV seeded when the runner actually overlapped
                                                    // `dspark_seed_kv` on `aux_stream` (never true if DBO skipped it!).
                                                    let seeded_this_step = r.has_dspark()
                                                        && r.dp_attn_enabled()
                                                        && r.last_dp_step_seeded_dspark()
                                                        && plan.max_local_tokens <= r.local_step_cap()
                                                        && (r.local_step_cap() > 1024
                                                            || (plan.total_tokens < 2048
                                                                && crate::model::batch_size_overlaps_dspark_seed(
                                                                    plan.max_local_tokens,
                                                                )));
                                                    for (pi, c) in
                                                        plan.prefill_chunks.iter().enumerate()
                                                    {
                                                        let seq = &mut active[c.active_idx];
                                                        let slot_u = seq.seq_slot;
                                                        let new_pos = seq.prefill_idx + c.take;
                                                        let plen = seq.req.prompt_tokens.len();
                                                        seq.prefill_idx = new_pos;
                                                        seq.pos = new_pos;
                                                        seq.engram_hist = end_hists[pi];
                                                        let seeded_tail =
                                                            if seeded_this_step { c.take } else { 0 };
                                                        slot_dspark_win[slot_u]
                                                            .on_prefill_chunk(c.take, seeded_tail);
                                                        if should_clear_yoco_dec_min_win_pos(
                                                            seq.yoco_dec_min_win_pos,
                                                            new_pos,
                                                            plen,
                                                        ) {
                                                            seq.yoco_dec_min_win_pos = 0;
                                                            let _ = sync_slot_dec_min_win_pos(
                                                                r,
                                                                &mut slot_gpu_dec_min_win_pos,
                                                                slot_u,
                                                                0,
                                                            );
                                                        }
                                                        if !c.finishes_prefill
                                                            && new_pos.is_multiple_of(128)
                                                            && new_pos < plen
                                                        {
                                                            let capture_mtp =
                                                                slot_dspark_win[slot_u]
                                                                    .can_capture_window_block(
                                                                        new_pos,
                                                                    );
                                                            let _ = r.capture_prefill_window_block(
                                                                slot_u,
                                                                new_pos,
                                                                capture_mtp,
                                                            );
                                                        }
                                                    }
                                                    let decode_dspark_avail = if seeded_this_step {
                                                        DsparkAvailability::Ready
                                                    } else {
                                                        DsparkAvailability::Unavailable
                                                    };
                                                    for &d_idx in &plan.piggyback_decode_indices {
                                                        let consumed_tok = active[d_idx].last_token;
                                                        let cid = engram_hasher_for_thread
                                                            .as_deref()
                                                            .map_or(pad_cid, |eh| {
                                                                eh.compress_id(consumed_tok)
                                                            });
                                                        let seq = &mut active[d_idx];
                                                        let slot_u = seq.seq_slot;
                                                        seq.engram_hist[0] = seq.engram_hist[1];
                                                        seq.engram_hist[1] = seq.engram_hist[2];
                                                        seq.engram_hist[2] = cid;
                                                        seq.pos += 1;
                                                        slot_dspark_win[slot_u].on_decode_step(
                                                            if seeded_this_step {
                                                                plan.max_local_tokens.min(1024)
                                                            } else {
                                                                plan.max_local_tokens
                                                            },
                                                            1,
                                                            decode_dspark_avail,
                                                        );
                                                    }
                                                    if let Some(toks) = emitted_opt {
                                                        let emit_active_indices: Vec<usize> = plan
                                                            .emit_targets
                                                            .iter()
                                                            .map(|&(a_idx, _)| a_idx)
                                                            .collect();
                                                        for ei in descending_active_retire_order(
                                                            &emit_active_indices,
                                                        ) {
                                                            let a_idx = emit_active_indices[ei];
                                                            let pred_tok = toks[ei];
                                                            emit_gb300_tokens_and_retire(
                                                                &mut active,
                                                                a_idx,
                                                                &[pred_tok],
                                                                &mut kv,
                                                                &mut free_slots,
                                                                &mut reserved_decode_blocks,
                                                                &slot_dspark_steps,
                                                                &slot_dspark_accepted,
                                                                &slot_dspark_us,
                                                                &stats_tx_thread,
                                                                &metrics_thread,
                                                                &mut fleet_corpora,
                                                            );
                                                        }
                                                    }
                                                    let _ = r.poll_pending_prefix_save();
                                                }
                                                Err(e) => {
                                                    let msg = format!("{e:#}");
                                                    error!(
                                                        error = %msg,
                                                        "GPU chunked multi-token / Sarathi prefill step failed"
                                                    );
                                                    for seq in active.drain(..) {
                                                        kv.release_blocks(&seq.kv_blocks);
                                                        reserved_decode_blocks =
                                                            reserved_decode_blocks.saturating_sub(
                                                                seq.reserved_decode_blocks,
                                                            );
                                                        free_slots.push_back(seq.seq_slot);
                                                        let _ = seq
                                                            .tx
                                                            .send(StreamEvent::Error(msg.clone()));
                                                    }
                                                }
                                            }
                                            lane_state = lane::record_elapsed_with_tokens(
                                                lane_state,
                                                total_u64(lane_t0.elapsed().as_micros()),
                                                plan.prefill_tokens,
                                            );
                                            continue;
                                        }
                                    }

                                    if pack_indices.len() >= 2
                                        && (pack_indices.len() >= p_rem.min(16)
                                            || (r.dp_attn_enabled() && pack_indices.len() >= 4))
                                    {
                                        if !deferred_sends.is_empty() {
                                            flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                                        }
                                        let nb = pack_indices.len();
                                        let ordered_pack: Vec<usize> = if r.dp_attn_enabled() {
                                            let order = prefix_group_sort_order(nb, |i| {
                                                let slot = active[pack_indices[i]].seq_slot;
                                                (r.slot_prefix_group_id(slot), slot)
                                            });
                                            order.into_iter().map(|i| pack_indices[i]).collect()
                                        } else {
                                            pack_indices
                                        };
                                        let mut mask_sync_err: Option<anyhow::Error> = None;
                                        for &idx in &ordered_pack {
                                            let s = &active[idx];
                                            if let Err(e) = sync_slot_dec_min_win_pos(
                                                r,
                                                &mut slot_gpu_dec_min_win_pos,
                                                s.seq_slot,
                                                s.yoco_dec_min_win_pos,
                                            ) {
                                                mask_sync_err = Some(e);
                                                break;
                                            }
                                        }
                                        let mut any_final = false;
                                        let mut batch_tids = Vec::with_capacity(nb);
                                        let mut batch_pos = Vec::with_capacity(nb);
                                        let mut batch_slots = Vec::with_capacity(nb);
                                        let mut batch_hist = Vec::with_capacity(nb);
                                        let mut batch_temps = Vec::with_capacity(nb);
                                        let mut batch_top_ps = Vec::with_capacity(nb);
                                        let mut batch_rngs = Vec::with_capacity(nb);
                                        for &idx in &ordered_pack {
                                            let cur = active[idx].prefill_idx;
                                            let plen = active[idx].req.prompt_tokens.len();
                                            let is_fin = cur + 1 >= plen;
                                            if is_fin {
                                                any_final = true;
                                                active[idx].resolve_constraint();
                                            }
                                            let s = &active[idx];
                                            batch_tids.push(s.req.prompt_tokens[cur]);
                                            batch_pos.push(count_i32(cur));
                                            batch_slots.push(count_i32(s.seq_slot));
                                            batch_hist.push(s.engram_hist);
                                            batch_temps.push(if is_fin { s.req.temperature } else { 0.0 });
                                            batch_top_ps.push(if is_fin { s.req.top_p } else { 1.0 });
                                            batch_rngs.push(s.rng_state);
                                        }
                                        let use_full_step = any_final || (nb <= 16 && r.has_dspark());
                                        let pack_res: anyhow::Result<Option<Vec<u32>>> =
                                            if let Some(e) = mask_sync_err {
                                                Err(e)
                                            } else if use_full_step {
                                            let mut owned_masks: Vec<Option<Vec<u32>>> = Vec::with_capacity(nb);
                                            for &idx in &ordered_pack {
                                                let cur = active[idx].prefill_idx;
                                                let plen = active[idx].req.prompt_tokens.len();
                                                if cur + 1 >= plen {
                                                    owned_masks.push(
                                                        active[idx]
                                                            .compute_step_logit_mask()
                                                            .map(<[u32]>::to_vec),
                                                    );
                                                } else {
                                                    owned_masks.push(None);
                                                }
                                            }
                                            let mask_refs: Vec<Option<&[u32]>> =
                                                owned_masks.iter().map(|m| m.as_deref()).collect();
                                            r.set_batch_logit_masks(&mask_refs);
                                            r.forward_real_step_with_overlap(
                                                &batch_tids,
                                                &batch_pos,
                                                &batch_slots,
                                                &batch_hist,
                                                &batch_temps,
                                                &batch_top_ps,
                                                &mut batch_rngs,
                                                || {},
                                            )
                                            .map(Some)
                                        } else {
                                            r.forward_real_prefill_step(
                                                &batch_tids,
                                                &batch_pos,
                                                &batch_slots,
                                                &batch_hist,
                                            )
                                            .map(|()| None)
                                        };
                                        match pack_res {
                                            Ok(toks_opt) => {
                                                let dspark_avail = if r.has_dspark() {
                                                    crate::dspark_control::DsparkAvailability::Ready
                                                } else {
                                                    crate::dspark_control::DsparkAvailability::Unavailable
                                                };
                                                for (bi, &idx) in ordered_pack.iter().enumerate() {
                                                    let consumed_tok = batch_tids[bi];
                                                    let cid = engram_hasher_for_thread
                                                        .as_deref()
                                                        .map_or(pad_cid, |h| h.compress_id(consumed_tok));
                                                    let seq = &mut active[idx];
                                                    let slot_u = seq.seq_slot;
                                                    let new_pos = seq.prefill_idx + 1;
                                                    let plen = seq.req.prompt_tokens.len();
                                                    seq.prefill_idx = new_pos;
                                                    seq.pos = new_pos;
                                                    seq.engram_hist[0] = seq.engram_hist[1];
                                                    seq.engram_hist[1] = seq.engram_hist[2];
                                                    seq.engram_hist[2] = cid;
                                                    seq.rng_state = batch_rngs[bi];
                                                    if should_clear_yoco_dec_min_win_pos(
                                                        seq.yoco_dec_min_win_pos,
                                                        new_pos,
                                                        plen,
                                                    ) {
                                                        seq.yoco_dec_min_win_pos = 0;
                                                        let _ = sync_slot_dec_min_win_pos(
                                                            r,
                                                            &mut slot_gpu_dec_min_win_pos,
                                                            slot_u,
                                                            0,
                                                        );
                                                    }
                                                    let ep_n = r.ep_size.max(1);
                                                    let max_local_pack = (nb + ep_n - 1) / ep_n;
                                                    if use_full_step {
                                                        slot_dspark_win[slot_u]
                                                            .on_decode_step(max_local_pack, 1, dspark_avail);
                                                    } else if r.has_dspark()
                                                        && r.dp_attn_enabled()
                                                        && crate::model::batch_size_overlaps_dspark_seed(
                                                            max_local_pack,
                                                        )
                                                    {
                                                        slot_dspark_win[slot_u].on_prefill_chunk(1, 1);
                                                    } else {
                                                        slot_dspark_win[slot_u].on_prefill_chunk(1, 0);
                                                    }
                                                    if new_pos.is_multiple_of(128) && new_pos < plen {
                                                        let capture_mtp = slot_dspark_win[slot_u]
                                                            .can_capture_window_block(new_pos);
                                                        let _ = r.capture_prefill_window_block(
                                                            slot_u,
                                                            new_pos,
                                                            capture_mtp,
                                                        );
                                                    }
                                                }
                                                // Emit first token and retire any completed sequences
                                                // in strictly descending active index order!
                                                if let Some(toks) = toks_opt {
                                                    for bi in
                                                        descending_active_retire_order(&ordered_pack)
                                                    {
                                                        let idx = ordered_pack[bi];
                                                        let plen = active[idx].req.prompt_tokens.len();
                                                        if active[idx].prefill_idx >= plen {
                                                            let pred_tok = toks[bi];
                                                            if let Some(ref mut c) = active[idx].constraint {
                                                                let _ = c.on_token(pred_tok);
                                                            }
                                                            emit_gb300_tokens_and_retire(
                                                                &mut active,
                                                                idx,
                                                                &[pred_tok],
                                                                &mut kv,
                                                                &mut free_slots,
                                                                &mut reserved_decode_blocks,
                                                                &slot_dspark_steps,
                                                                &slot_dspark_accepted,
                                                                &slot_dspark_us,
                                                                &stats_tx_thread,
                                                                &metrics_thread,
                                                                &mut fleet_corpora,
                                                            );
                                                        }
                                                    }
                                                }
                                                let _ = r.poll_pending_prefix_save();
                                            }
                                            Err(e) => {
                                                let msg = format!("{e:#}");
                                                error!(error = %msg, "GPU batched short-prefill step failed");
                                                for seq in active.drain(..) {
                                                    kv.release_blocks(&seq.kv_blocks);
                                                    reserved_decode_blocks = reserved_decode_blocks
                                                        .saturating_sub(seq.reserved_decode_blocks);
                                                    free_slots.push_back(seq.seq_slot);
                                                    let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                                }
                                            }
                                        }
                                        lane_state = lane::record_elapsed_with_tokens(
                                            lane_state,
                                            total_u64(lane_t0.elapsed().as_micros()),
                                            nb,
                                        );
                                        continue;
                                    }
                                }
                                if active[p_idx].encoded_images.is_empty()
                                    && !active[p_idx].req.images.is_empty()
                                {
                                    match r.encode_images(&active[p_idx].req.images) {
                                        Ok(enc) => active[p_idx].encoded_images = enc,
                                        Err(e) => {
                                            let msg = format!("{e:#}");
                                            let seq = active.remove(p_idx);
                                            error!(request_id = %seq.req.request_id, error = %msg, "image encoding failed");
                                            release_prefill_resources(&seq, &mut kv, &mut free_slots, &mut reserved_decode_blocks);
                                            let _ = seq.tx.send(StreamEvent::Error(msg));
                                            continue;
                                        }
                                    }
                                }
                                if !deferred_sends.is_empty() {
                                    flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                                }
                                active[p_idx].poll_constraint_nonblocking();
                                let plen = active[p_idx].req.prompt_tokens.len();
                                let cur = active[p_idx].prefill_idx;
                                let max_prefill_chunk = r.max_prefill_chunk();
                                let max_prefill_group = r.max_prefill_group();
                                let cs_seam_end =
                                    active[p_idx].cache_slide_jump.as_ref().map(|j| j.seam_end);
                                let mut stop_at = target.unwrap_or(plen);
                                if let Some(seam_end) = cs_seam_end {
                                    if seam_end > cur {
                                        stop_at = stop_at.min(seam_end);
                                    } else {
                                        // Stale jump whose seam was already passed by prefix restore.
                                        active[p_idx].cache_slide_jump = None;
                                    }
                                }
                                // Wave 45D: If a multi-rank YOCO cohort is waiting and this prompt
                                // only needs 128 tokens of encoder SWA replay (`!enc_swa_clean_after_restore`),
                                // cap `stop_at` at `even(cached_tokens + 128)` so it rejoins 2-Wave YOCO
                                // in ~3 ms instead of serially prefilling all 26K-32K tokens.
                                if r.dp_attn_enabled() && r.dp_world_size() > 1 && !has_peer_shared {
                                    let ep_n = r.dp_world_size().max(1);
                                    let mut cohort_ranks = [0usize; 16];
                                    let mut cohort_cnt = 0usize;
                                    for s in &active {
                                        if s.req.prompt_tokens.len().saturating_sub(s.prefill_idx)
                                            > 512
                                            && s.cache_slide_jump.is_none()
                                            && s.req.images.is_empty()
                                            && s.encoded_images.is_empty()
                                        {
                                            cohort_ranks[s.seq_slot % ep_n] += 1;
                                            cohort_cnt += 1;
                                        }
                                    }
                                    let has_yoco_cohort = cohort_cnt >= ep_n.saturating_mul(2)
                                        && (0..ep_n).all(|rk| cohort_ranks[rk] > 0);
                                    if let Some(replay_stop) = yoco_enc_replay_stop_at(
                                        cur,
                                        plen,
                                        active[p_idx].cached_tokens,
                                        active[p_idx].enc_swa_clean_after_restore,
                                        has_yoco_cohort,
                                    ) {
                                        stop_at = stop_at.min(replay_stop);
                                    }
                                }
                                stop_at = stop_at.min(plen).max(cur.saturating_add(1).min(plen));
                                // When using the small-chunk (k<=16) path, stop on 128-token
                                // boundaries so `capture_prefill_window_block` snapshots cleanly.
                                // Large-chunk prefill (k>=64) captures all crossed 128-token
                                // WindowBlocks internally from its rolling per-layer ring.
                                if max_prefill_chunk <= 16 || stop_at.saturating_sub(cur) < 64 {
                                    let next_128 = ((cur / 128) + 1) * 128;
                                    if next_128 < plen && next_128 < stop_at {
                                        stop_at = next_128;
                                    }
                                }
                                let group_plan = crate::model::plan_prefill_group(
                                    cur,
                                    stop_at,
                                    plen,
                                    max_prefill_chunk,
                                    max_prefill_group,
                                    target,
                                    r.num_layers(),
                                    has_decode,
                                );
                                let k: usize = if group_plan.len() >= 2 {
                                    group_plan.iter().map(|c| c.len).sum()
                                } else {
                                    choose_prefill_chunk(
                                        stop_at.saturating_sub(cur).max(1),
                                        max_prefill_chunk,
                                    )
                                }
                                .min(plen.saturating_sub(cur));
                                let is_final = cur + k >= plen;
                                let dmin = active[p_idx].yoco_dec_min_win_pos;
                                let _ = sync_slot_dec_min_win_pos(
                                    r,
                                    &mut slot_gpu_dec_min_win_pos,
                                    active[p_idx].seq_slot,
                                    dmin,
                                );
                                let prefill_mask: Option<&[u32]> = if is_final {
                                    active[p_idx].resolve_constraint();
                                    active[p_idx].compute_step_logit_mask()
                                } else {
                                    None
                                };
                                r.set_batch_logit_masks(&[prefill_mask]);
                                let seq = &active[p_idx];
                                let next_tokens = if is_final {
                                    None
                                } else {
                                    let rem_after = stop_at.saturating_sub(cur + k);
                                    if rem_after >= 64 && max_prefill_chunk >= 64 {
                                        let next_k = choose_prefill_chunk(rem_after, max_prefill_chunk);
                                        Some(&seq.req.prompt_tokens[cur + k..cur + k + next_k])
                                    } else {
                                        None
                                    }
                                };
                                let temp = if is_final { seq.req.temperature } else { 0.0 };
                                let top_p = if is_final { seq.req.top_p } else { 1.0 };
                                let slot = count_i32(seq.seq_slot);
                                let hist = seq.engram_hist;
                                let trace_on = crate::trace_dump::is_trace_active();
                                let trace_t0 = if trace_on { Some(Instant::now()) } else { None };
                                let trace_cached = seq.cached_tokens;
                                let mut seq_rng = active[p_idx].rng_state;
                                let enc_imgs = if seq.encoded_images.is_empty() {
                                    None
                                } else {
                                    Some(seq.encoded_images.as_slice())
                                };
                                let is_group_dispatch = group_plan.len() >= 2;
                                let res = if is_group_dispatch {
                                    let chunk_lens: Vec<usize> =
                                        group_plan.iter().map(|c| c.len).collect();
                                    r.forward_real_prefill_group(
                                        slot,
                                        cur,
                                        &seq.req.prompt_tokens[cur..cur + k],
                                        &chunk_lens,
                                        next_tokens,
                                        hist,
                                        temp,
                                        top_p,
                                        is_final,
                                        plen,
                                        target,
                                        enc_imgs,
                                        &mut seq_rng,
                                    )
                                } else {
                                    r.forward_real_prefill_chunk(
                                        slot,
                                        cur,
                                        &seq.req.prompt_tokens[cur..cur + k],
                                        next_tokens,
                                        hist,
                                        temp,
                                        top_p,
                                        is_final,
                                        plen,
                                        target,
                                        enc_imgs,
                                        &mut seq_rng,
                                    )
                                };
                                active[p_idx].rng_state = seq_rng;
                                if let Some(t0) = trace_t0 {
                                    let prefill_cnt = active
                                        .iter()
                                        .filter(|s| {
                                            seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                                == SeqPhase::Prefilling
                                        })
                                        .count();
                                    let decode_cnt = active.len().saturating_sub(prefill_cnt);
                                    crate::trace_dump::record_engine_step(&
                                        crate::trace_dump::StepTraceEvent {
                                            dur_us: total_u64(t0.elapsed().as_micros()),
                                            kind: if is_group_dispatch {
                                                "prefill_group"
                                            } else if k > 16 {
                                                "prefill_large"
                                            } else {
                                                "prefill_small"
                                            },
                                            active: active.len(),
                                            waiting: waiting.len(),
                                            decode_ready: decode_cnt,
                                            prefill_ready: prefill_cnt,
                                            batch: k,
                                            pos_max: cur + k,
                                            prompt_tokens: plen,
                                            cached_tokens: trace_cached,
                                            temps: vec![temp],
                                            dspark_synced: 0,
                                            dspark_emitted: 0,
                                            dspark_accepted: 0,
                                            dspark_skip_reason: None,
                                            draft_us: 0,
                                            verify_us: 0,
                                            node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                        },
                                    );
                                }
                                match res {
                                    Ok((pred_tok_opt, new_hist)) => {
                                        let slot_u = active[p_idx].seq_slot;
                                        let new_pos = cur + k;
                                        active[p_idx].prefill_idx = new_pos;
                                        active[p_idx].pos = new_pos;
                                        active[p_idx].engram_hist = new_hist;
                                        if should_clear_yoco_dec_min_win_pos(
                                            active[p_idx].yoco_dec_min_win_pos,
                                            new_pos,
                                            plen,
                                        ) {
                                            active[p_idx].yoco_dec_min_win_pos = 0;
                                            let _ = sync_slot_dec_min_win_pos(
                                                r,
                                                &mut slot_gpu_dec_min_win_pos,
                                                slot_u,
                                                0,
                                            );
                                        }
                                        // Update exact contiguous trailing DSpark KV window coverage
                                        // from the chunks actually executed by the runner.
                                        let has_ps = r.has_prefill_scratch();
                                        let strip_m = r.prefill_strip_m();
                                        let n_layers = r.num_layers();
                                        let has_dsp = r.has_dspark();
                                        let has_img = !active[p_idx].encoded_images.is_empty();
                                        if is_group_dispatch {
                                            let mut c_pos = cur;
                                            let g_len = group_plan.len();
                                            for (gi, cg) in group_plan.iter().enumerate() {
                                                let is_final_g = is_final && gi + 1 == g_len;
                                                let is_large = has_ps && (cg.len >= 64 || has_img);
                                                let seeded = prefill_chunk_dspark_seeded_tail(
                                                    c_pos,
                                                    cg.len,
                                                    plen,
                                                    is_final_g,
                                                    target,
                                                    n_layers,
                                                    has_dsp,
                                                    is_large,
                                                    strip_m,
                                                    false,
                                                );
                                                slot_dspark_win[slot_u]
                                                    .on_prefill_chunk(cg.len, seeded);
                                                c_pos += cg.len;
                                            }
                                        } else {
                                            let is_large = has_ps && (k >= 64 || has_img);
                                            let seeded = prefill_chunk_dspark_seeded_tail(
                                                cur,
                                                k,
                                                plen,
                                                is_final,
                                                target,
                                                n_layers,
                                                has_dsp,
                                                is_large,
                                                strip_m,
                                                false,
                                            );
                                            slot_dspark_win[slot_u].on_prefill_chunk(k, seeded);
                                        }
                                        if k <= 16 && new_pos.is_multiple_of(128) && new_pos < plen {
                                            let capture_mtp = slot_dspark_win[slot_u]
                                                .can_capture_window_block(new_pos);
                                            let _ = r.capture_prefill_window_block(
                                                slot_u,
                                                new_pos,
                                                capture_mtp,
                                            );
                                        }
                                        if target == Some(new_pos)
                                            && new_pos >= 64
                                            && active[p_idx].cache_slide_jump.is_none()
                                        {
                                            let snap_len = new_pos;
                                            let save_mtp = slot_dspark_win[slot_u]
                                                .can_save_tail_snapshot(snap_len);
                                            let trace_ps_t0 = if crate::trace_dump::is_trace_active() {
                                                Some(Instant::now())
                                            } else {
                                                None
                                            };
                                            let snap_kind = if snap_len < plen.saturating_sub(1)
                                                || (active[p_idx].req.has_tools
                                                    && active[p_idx].cached_tokens == 0)
                                            {
                                                crate::prefix_policy::PrefixSnapshotKind::UserBranch
                                            } else {
                                                crate::prefix_policy::PrefixSnapshotKind::TurnTail
                                            };
                                            let _ = r.save_prefix_snapshot_with_shift_gen(
                                                slot_u,
                                                active[p_idx].prefix().through(snap_len),
                                                new_hist,
                                                save_mtp,
                                                snap_kind,
                                                u8::from(active[p_idx].used_cache_slide),
                                            );
                                            if let Some(t0) = trace_ps_t0 {
                                                crate::trace_dump::record_engine_step(&
                                                    crate::trace_dump::StepTraceEvent {
                                                        dur_us: total_u64(t0.elapsed().as_micros()),
                                                        kind: "prefix_save",
                                                        active: active.len(),
                                                        waiting: waiting.len(),
                                                        decode_ready: 0,
                                                        prefill_ready: 1,
                                                        batch: snap_len,
                                                        pos_max: snap_len,
                                                        prompt_tokens: plen,
                                                        cached_tokens: active[p_idx].cached_tokens,
                                                        temps: Vec::new(),
                                                        dspark_synced: usize::from(save_mtp),
                                                        dspark_emitted: 0,
                                                        dspark_accepted: 0,
                                                        dspark_skip_reason: None,
                                                        draft_us: 0,
                                                        verify_us: 0,
                                                        node1_hbm_free_mib: None,
                                                    },
                                                );
                                            }
                                            for j in 0..active.len() {
                                                if j == p_idx {
                                                    continue;
                                                }
                                                let can_upgrade = active[j].prefill_idx < snap_len
                                                    && active[j].cache_slide_jump.is_none()
                                                    && active[j].req.prompt_tokens.len() > snap_len
                                                    && active[j].prefix().through(snap_len)
                                                        == active[p_idx].prefix().through(snap_len);
                                                if can_upgrade {
                                                    let o_slot = active[j].seq_slot;
                                                    if let Ok(Some((rlen, rhist, dspark_seeded_len))) =
                                                        r.restore_prefix_snapshot(
                                                            o_slot,
                                                            active[j].prefix(),
                                                            active[j].prefill_idx,
                                                        )
                                                    {
                                                        active[j].prefill_idx = rlen;
                                                        active[j].pos = rlen;
                                                        active[j].engram_hist = rhist;
                                                        active[j].cached_tokens = rlen;
                                                        active[j].enc_swa_clean_after_restore =
                                                            dspark_seeded_len > 0;
                                                        slot_dspark_win[o_slot]
                                                            .on_prefix_restore(dspark_seeded_len);
                                                    }
                                                }
                                            }
                                        }
                                        if active[p_idx]
                                            .cache_slide_jump
                                            .as_ref()
                                            .is_some_and(|j| new_pos == j.seam_end)
                                            && let Some(jump) = active[p_idx].cache_slide_jump.take()
                                        {
                                            let saved = jump.saved_suffix_tokens();
                                            let suffix_end = jump.suffix_end;
                                            let suffix_hist = jump.suffix_engram_hist;
                                            let dspark_seeded = jump.dspark_seeded_len;
                                            match r.complete_cacheslide_jump(slot_u, jump) {
                                                Ok(()) => {
                                                    let seq = &mut active[p_idx];
                                                    seq.prefill_idx = suffix_end;
                                                    seq.pos = suffix_end;
                                                    seq.engram_hist = suffix_hist;
                                                    seq.cached_tokens =
                                                        seq.cached_tokens.saturating_add(saved);
                                                    seq.enc_swa_clean_after_restore =
                                                        dspark_seeded > 0;
                                                    seq.used_cache_slide = true;
                                                    slot_dspark_win[slot_u]
                                                        .on_prefix_restore(dspark_seeded);
                                                }
                                                Err(e) => {
                                                    let msg = format!("{e:#}");
                                                    error!(
                                                        error = %msg,
                                                        "Wave 25 CacheSlide jump completion failed"
                                                    );
                                                    let seq = active.remove(p_idx);
                                                    let _ = sync_slot_dec_min_win_pos(
                                                        r,
                                                        &mut slot_gpu_dec_min_win_pos,
                                                        seq.seq_slot,
                                                        0,
                                                    );
                                                    r.reset_slot_prefix_blocks(seq.seq_slot);
                                                    release_prefill_resources(
                                                        &seq,
                                                        &mut kv,
                                                        &mut free_slots,
                                                        &mut reserved_decode_blocks,
                                                    );
                                                    let _ = seq.tx.send(StreamEvent::Error(msg));
                                                    lane_state = lane::record_elapsed_with_tokens(
                                                        lane_state,
                                                        total_u64(lane_t0.elapsed().as_micros()),
                                                        k,
                                                    );
                                                    continue;
                                                }
                                            }
                                        }
                                        if is_final {
                                            let pred_tok = pred_tok_opt.expect(
                                                "final prefill chunk must return predicted token",
                                            );
                                            if let Some(ref mut c) = active[p_idx].constraint {
                                                let _ = c.on_token(pred_tok);
                                            }
                                            emit_gb300_tokens_and_retire(
                                                &mut active,
                                                p_idx,
                                                &[pred_tok],
                                                &mut kv,
                                                &mut free_slots,
                                                &mut reserved_decode_blocks,
                                                &slot_dspark_steps,
                                                &slot_dspark_accepted,
                                                &slot_dspark_us,
                                                &stats_tx_thread,
                                                &metrics_thread,
                                                &mut fleet_corpora,
                                            );
                                            // Finalize any completed async prefix snapshot D2H
                                            // off the prefill -> token-1 critical path.
                                            let _ = r.poll_pending_prefix_save();
                                        }
                                    }
                                    Err(e) => {
                                        let msg = format!("{e:#}");
                                        error!(error = %msg, "GPU chunked prefill failed");
                                        for seq in active.drain(..) {
                                            kv.release_blocks(&seq.kv_blocks);
                                            reserved_decode_blocks = reserved_decode_blocks
                                                .saturating_sub(seq.reserved_decode_blocks);
                                            free_slots.push_back(seq.seq_slot);
                                            let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                        }
                                    }
                                }
                                lane_state = lane::record_elapsed_with_tokens(
                                    lane_state,
                                    total_u64(lane_t0.elapsed().as_micros()),
                                    k,
                                );
                                continue;
                            }

                            if lane_state.chosen == Lane::Decode {
                                let lane_t0 = Instant::now();
                                let decode_indices: Vec<usize> = active
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, s)| {
                                        seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                            == SeqPhase::Decoding
                                    })
                                    .map(|(i, _)| i)
                                    .collect();

                                // Exact distribution-preserving DSpark-5 / PLD fast path with per-stream
                                // `llguidance` coexistence: unconstrained peers keep running DSpark / PLD
                                // at full speed while constrained streams run exact `llguidance` masks in
                                // the same decode turn (zero starvation).
                                // Resolve any off-thread compiled structured-output constraint first.
                                for &d_idx in &decode_indices {
                                    active[d_idx].resolve_constraint();
                                }
                                // Zero-allocation fast path when `decode_indices.len() > DSPARK_MAX_BATCH_STREAMS`
                                // (C = 1025..4096): PLD is disabled (>256), and if DSpark cannot fire either,
                                // skip allocating `pld_by_decode_pos`, `decode_candidates`, and `plain_slots`.
                                let fast_plain_only = if decode_indices.len()
                                    > crate::model::DSPARK_MAX_BATCH_STREAMS
                                {
                                    if r.has_dspark() {
                                        let mut raw_cnt = 0usize;
                                        let mut raw_drafter = false;
                                        let mut greedy_cnt = 0usize;
                                        let mut greedy_drafter = false;
                                        for &idx in &decode_indices {
                                            let s = &active[idx];
                                            if s.has_logit_constraint()
                                                || !slot_dspark_win[s.seq_slot]
                                                    .is_decode_ready(s.pos)
                                            {
                                                continue;
                                            }
                                            let max_emit = s
                                                .req
                                                .max_output_tokens
                                                .saturating_sub(s.generated);
                                            let ctx_ok = s.pos > 0
                                                && s.pos + 6 < GB300_ACTUAL_MAX_CONTEXT_TOKENS;
                                            let bounds_ok = max_emit >= 2 && ctx_ok;
                                            let ride_vlen1 = max_emit == 1 && ctx_ok;
                                            if !(bounds_ok || ride_vlen1) {
                                                continue;
                                            }
                                            raw_cnt += 1;
                                            raw_drafter |= bounds_ok;
                                            if s.req.temperature <= 1e-4 {
                                                greedy_cnt += 1;
                                                greedy_drafter |= bounds_ok;
                                            }
                                        }
                                        let eff_prob_cap = r
                                            .prob_dspark_max_streams()
                                            .max(crate::model::DSPARK_MAX_PROB_BATCH_STREAMS);
                                        let (cand_cnt, has_drafter) = if raw_cnt <= eff_prob_cap {
                                            (raw_cnt, raw_drafter)
                                        } else {
                                            (greedy_cnt, greedy_drafter)
                                        };
                                        !has_drafter
                                            || cand_cnt == 0
                                            || cand_cnt > crate::model::DSPARK_MAX_BATCH_STREAMS
                                    } else {
                                        true
                                    }
                                } else {
                                    false
                                };

                                // Wave 38C-2: Scale CPU suffix / SA-16 + subordinate FleetCorpusSa
                                // lookup across `C = 1..=256` streams (0 B GPU VRAM).
                                let pld_lookup_enabled =
                                    !fast_plain_only && decode_indices.len() <= 256;
                                let sa16_stoch_ok =
                                    r.has_dspark() && crate::suffix_draft::sa16_enabled();
                                let fleet_corpus_on = fleet_corpus_enabled();
                                let pld_by_decode_pos: Vec<Option<crate::suffix_draft::SuffixMatch>> =
                                    if pld_lookup_enabled {
                                        decode_indices
                                            .iter()
                                            .map(|&idx| {
                                                let s = &active[idx];
                                                if !s.has_logit_constraint()
                                                    && (s.req.temperature <= 1e-4 || sa16_stoch_ok)
                                                {
                                                    // Wave 39.2: Keep greedy `C = 2..=8` `BatchDraftChoice::Pld` strictly
                                                    // on per-stream self-suffix matches so cross-stream `FleetCorpusSa`
                                                    // hits never starve non-matching lanes or degrade `c8` DSpark-5/7.
                                                    let allow_corpus_here =
                                                        decode_indices.len() == 1
                                                            || decode_indices.len() > 8
                                                            || s.req.temperature > 1e-4;
                                                    let corpus = (fleet_corpus_on && allow_corpus_here)
                                                        .then(|| {
                                                            fleet_corpora
                                                                .get(s.req.cache_salt.as_deref())
                                                        })
                                                        .flatten();
                                                    let copy_match =
                                                        if let Some(ref sd) = s.suffix_drafter {
                                                            sd.propose_for_temperature_with_corpus(
                                                                5,
                                                                s.req.temperature,
                                                                corpus,
                                                            )
                                                        } else {
                                                            corpus.and_then(|c| {
                                                                c.query_fallback(
                                                                    &s.emitted_tail,
                                                                    5,
                                                                    s.req.temperature,
                                                                )
                                                            })
                                                        };
                                                    copy_match.map(
                                                        crate::suffix_draft::CopyDraftMatch::as_suffix_match,
                                                    )
                                                } else {
                                                    None
                                                }
                                            })
                                            .collect()
                                    } else {
                                        Vec::new()
                                    };
                                let mut decode_plan = if fast_plain_only {
                                    DecodeBatchPlan {
                                        speculative_indices: Vec::new(),
                                        speculative_mode: None,
                                        plain_slots: Vec::new(),
                                    }
                                } else {
                                    let decode_candidates: Vec<DecodeCandidate> = decode_indices
                                        .iter()
                                        .enumerate()
                                        .map(|(di, &idx)| {
                                            let s = &active[idx];
                                            let max_emit = s
                                                .req
                                                .max_output_tokens
                                                .saturating_sub(s.generated);
                                            let constraint_mode = if s.has_logit_constraint() {
                                                DecodeConstraintMode::Constrained
                                            } else {
                                                DecodeConstraintMode::Unconstrained
                                            };
                                            let dspark_sync = if slot_dspark_win[s.seq_slot]
                                                .is_decode_ready(s.pos)
                                            {
                                                DsparkAvailability::Ready
                                            } else {
                                                DsparkAvailability::Unavailable
                                            };
                                            let pld_state = if s.req.temperature > 1e-4 {
                                                if s.req.top_p >= 0.9999 {
                                                    PldDecodeState::NonGreedy
                                                } else {
                                                    PldDecodeState::NonGreedyTopP
                                                }
                                            } else if pld_by_decode_pos
                                                .get(di)
                                                .copied()
                                                .flatten()
                                                .is_some()
                                            {
                                                PldDecodeState::GreedyMatch
                                            } else {
                                                PldDecodeState::GreedyNoMatch
                                            };
                                            let ctx_bounds_ok = s.pos > 0
                                                && s.pos + 6 < GB300_ACTUAL_MAX_CONTEXT_TOKENS;
                                            DecodeCandidate {
                                                active_idx: idx,
                                                seq_slot: s.seq_slot,
                                                constraint_mode,
                                                bounds_ok: max_emit >= 2 && ctx_bounds_ok,
                                                can_ride_vlen1: max_emit == 1 && ctx_bounds_ok,
                                                dspark_sync,
                                                pld_state,
                                            }
                                        })
                                        .collect();
                                    let uva_dspark_ok = {
                                        let cold_frac = r.uva_cold_frac();
                                        if cold_frac > 0.05 {
                                            static UVA_MAX_C: std::sync::OnceLock<Option<usize>> =
                                                std::sync::OnceLock::new();
                                            let override_c = *UVA_MAX_C.get_or_init(|| {
                                                std::env::var("SAGE_UVA_DSPARK_MAX_C")
                                                    .ok()
                                                    .and_then(|v| v.parse::<usize>().ok())
                                            });
                                            let max_c = override_c.unwrap_or(if cold_frac > 0.35 {
                                                2
                                            } else {
                                                4
                                            });
                                            decode_indices.len() <= max_c
                                        } else {
                                            true
                                        }
                                    };
                                    let dspark_avail = if r.has_dspark() && uva_dspark_ok {
                                        DsparkAvailability::Ready
                                    } else {
                                        DsparkAvailability::Unavailable
                                    };
                                    plan_decode_batch_with_prob_cap(
                                        &decode_candidates,
                                        r.scratch_max_batch(),
                                        dspark_avail,
                                        r.prob_dspark_max_streams(),
                                    )
                                };
                                // Validate DP rank & scratch capacity on the chosen speculative
                                // batch, selecting `k=5` up to `C=512` and stepping down to `k=3`
                                // for `C=513..=1024` so `C * (k + 1) <= scratch_max_batch`.
                                let batched_dspark_k: usize = if decode_plan.speculative_mode
                                    == Some(UnconstrainedSpecMode::Batched)
                                {
                                    let spec = &decode_plan.speculative_indices;
                                    let chosen_k = if r.dp_attn_enabled() {
                                        let ep_n = r.ep_size.max(1);
                                        let mut rcnt = [0usize; 16];
                                        for &i in spec {
                                            let owner = active[i].seq_slot % ep_n;
                                            if owner < 16 {
                                                rcnt[owner] += 1;
                                            }
                                        }
                                        let max_rank_cnt = rcnt[..ep_n.min(16)]
                                            .iter()
                                            .copied()
                                            .max()
                                            .unwrap_or(0);
                                        choose_dp_batched_dspark_k(
                                            spec.len(),
                                            max_rank_cnt,
                                            ep_n,
                                            r.local_step_cap(),
                                            r.scratch_max_batch(),
                                            dspark_max_streams_env(),
                                        )
                                    } else if spec.len()
                                        <= crate::model::DSPARK_MAX_PROB_BATCH_STREAMS
                                    {
                                        Some(5)
                                    } else {
                                        None
                                    };
                                    if let Some(k) = chosen_k {
                                        k
                                    } else {
                                        decode_plan.speculative_indices.clear();
                                        decode_plan.speculative_mode = None;
                                        decode_plan.plain_slots = decode_indices
                                            .iter()
                                            .map(|&i| active[i].seq_slot)
                                            .collect();
                                        0
                                    }
                                } else {
                                    5
                                };

                                if decode_plan.speculative_mode
                                    == Some(UnconstrainedSpecMode::SingleStream)
                                {
                                    if !deferred_sends.is_empty() {
                                        flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                                    }
                                    let d_idx = decode_plan.speculative_indices[0];
                                    let pld_match = decode_indices
                                        .iter()
                                        .position(|&i| i == d_idx)
                                        .and_then(|di| pld_by_decode_pos.get(di).copied().flatten());
                                    let (
                                        slot_u,
                                        trace_pos,
                                        trace_plen,
                                        trace_cached,
                                        trace_temp,
                                        safe_max_emit,
                                        slot_synced,
                                        copy_match,
                                        copy_cursor_locked,
                                    ) = {
                                        let seq = &mut active[d_idx];
                                        let out_budget = seq
                                            .req
                                            .max_output_tokens
                                            .saturating_sub(seq.generated);
                                        let held_plus_free_blocks =
                                            seq.kv_blocks.len().saturating_add(kv.free_blocks());
                                        let max_logical_tokens =
                                            held_plus_free_blocks.saturating_mul(KV_BLOCK_TOKENS);
                                        let cur_logical_tokens = seq
                                            .req
                                            .prompt_tokens
                                            .len()
                                            .saturating_add(seq.generated);
                                        let kv_budget =
                                            max_logical_tokens.saturating_sub(cur_logical_tokens);
                                        let ctx_budget = GB300_ACTUAL_MAX_CONTEXT_TOKENS
                                            .saturating_sub(seq.pos + 1);
                                        let safe_max_emit =
                                            out_budget.min(kv_budget).min(ctx_budget).max(1);
                                        let copy_env_cap =
                                            crate::dspark_control::copy_draft_max_k_env();
                                        let probe_cap = if copy_env_cap
                                            <= crate::dspark_control::DSPARK_MAX_K
                                        {
                                            crate::dspark_control::DSPARK_MAX_K
                                        } else {
                                            copy_env_cap
                                        };
                                        let max_copy_k = safe_max_emit
                                            .saturating_sub(1)
                                            .min(r.local_max_batch().saturating_sub(1))
                                            .min(crate::suffix_draft::MAX_COPY_DRAFT_K)
                                            .min(probe_cap);
                                        let slot_u = seq.seq_slot;
                                        let slot_synced = r.has_dspark()
                                            && slot_dspark_win[slot_u].is_decode_ready(seq.pos);
                                        let is_greedy = seq.req.temperature <= 1e-4;
                                        // Zero-bias invariant: `T > 0` SA-16 copy drafts ONLY fire
                                        // when the runner has real stochastic rejection verification
                                        // (`r.has_dspark()`), NEVER on a greedy-argmax-only path!
                                        let allow_copy = !seq.has_logit_constraint()
                                            && max_copy_k > 0
                                            && (is_greedy
                                                || (r.has_dspark()
                                                    && crate::suffix_draft::sa16_enabled()));
                                        let (copy_match, copy_cursor_locked) = if allow_copy {
                                            let corpus = fleet_corpus_on
                                                .then(|| {
                                                    fleet_corpora.get(seq.req.cache_salt.as_deref())
                                                })
                                                .flatten();
                                            if let Some(ref mut sd) = seq.suffix_drafter {
                                                if is_greedy && sd.has_prediction() {
                                                    let m = sd.propose_copy(max_copy_k).or_else(
                                                        || {
                                                            sd.propose_for_temperature_with_corpus(
                                                                max_copy_k,
                                                                seq.req.temperature,
                                                                corpus,
                                                            )
                                                        },
                                                    );
                                                    let locked = m
                                                        .is_some_and(|cm| cm.from_prediction)
                                                        && sd.last_copy_cursor_locked();
                                                    (m, locked)
                                                } else {
                                                    let m = sd
                                                        .propose_for_temperature_with_corpus(
                                                            max_copy_k,
                                                            seq.req.temperature,
                                                            corpus,
                                                        );
                                                    let locked = m
                                                        .is_some_and(|cm| cm.from_prediction)
                                                        && sd.prediction_cursor().is_some();
                                                    (m, locked)
                                                }
                                            } else if let Some(c) = corpus {
                                                (
                                                    c.query_fallback(
                                                        &seq.emitted_tail,
                                                        max_copy_k,
                                                        seq.req.temperature,
                                                    ),
                                                    false,
                                                )
                                            } else {
                                                (None, false)
                                            }
                                        } else {
                                            (None, false)
                                        };
                                        (
                                            slot_u,
                                            seq.pos,
                                            seq.req.prompt_tokens.len(),
                                            seq.cached_tokens,
                                            seq.req.temperature,
                                            safe_max_emit,
                                            slot_synced,
                                            copy_match,
                                            copy_cursor_locked,
                                        )
                                    };
                                    let seq = &active[d_idx];
                                    let trace_t0 = if crate::trace_dump::is_trace_active() {
                                        Some(Instant::now())
                                    } else {
                                        None
                                    };
                                    let mut b1_item = DsparkBatchItem {
                                        seq_slot: count_i32(slot_u),
                                        pos: seq.pos,
                                        tok_cur: seq.last_token,
                                        init_hist: seq.engram_hist,
                                        max_emit: safe_max_emit,
                                        ignore_eos: seq.req.ignore_eos,
                                        temperature: seq.req.temperature,
                                        top_p: seq.req.top_p,
                                        rng_state: seq.rng_state,
                                        pld_match: pld_match.or_else(|| {
                                            copy_match
                                                .map(crate::suffix_draft::CopyDraftMatch::as_suffix_match)
                                        }),
                                        lane_accept_ewma: seq.lane_accept_ewma,
                                    };
                                    let slot_avail = if slot_synced {
                                        DsparkAvailability::Ready
                                    } else {
                                        DsparkAvailability::Unavailable
                                    };
                                    let res = {
                                        let seq = &active[d_idx];
                                        let allow_chain = !seq.has_logit_constraint();
                                        let corpus = fleet_corpus_on
                                            .then(|| {
                                                fleet_corpora.get(seq.req.cache_salt.as_deref())
                                            })
                                            .flatten();
                                        r.forward_real_dspark_decode_b1_with_copy_and_chain(
                                            &mut b1_item,
                                            copy_match,
                                            copy_cursor_locked,
                                            slot_avail,
                                            |draft_prefix, k_cap, temp| {
                                                if !allow_chain || k_cap == 0 {
                                                    return None;
                                                }
                                                if let Some(ref sd) = seq.suffix_drafter {
                                                    sd.propose_continuation_after_draft(
                                                        draft_prefix,
                                                        k_cap,
                                                        temp,
                                                        corpus,
                                                    )
                                                } else if let Some(c) = corpus {
                                                    crate::suffix_draft::propose_corpus_continuation_after_draft(
                                                        &seq.emitted_tail,
                                                        draft_prefix,
                                                        k_cap,
                                                        temp,
                                                        c,
                                                    )
                                                } else {
                                                    None
                                                }
                                            },
                                        )
                                    };
                                    active[d_idx].rng_state = b1_item.rng_state;
                                    active[d_idx].lane_accept_ewma = b1_item.lane_accept_ewma;
                                    let used_pld = r.last_step_used_pld();
                                    match res {
                                        Ok((emitted, new_hist, n_acc, step_us)) => {
                                            // B=1 verify (Plain k=0, DSpark k<=5, or PLD/Copy k<=31)
                                            // uses vlen in 1..=32 <= 1024, so Layer 39 overlaps
                                            // dspark_seed_kv on aux_stream (WINDOW_RING_CAP=256 >= 128+31)
                                            // and keeps both main KV and DSpark KV 100% synced!
                                            let new_pos = trace_pos + emitted.len();
                                            let dspark_loaded = if r.has_dspark() {
                                                DsparkAvailability::Ready
                                            } else {
                                                DsparkAvailability::Unavailable
                                            };
                                            let verify_tokens = copy_match
                                                .map_or(6usize, |m| m.len + 1)
                                                .max(emitted.len())
                                                .min(crate::suffix_draft::MAX_COPY_DRAFT_K + 1);
                                            slot_dspark_win[slot_u].on_decode_step(
                                                verify_tokens,
                                                emitted.len(),
                                                dspark_loaded,
                                            );
                                            let post_synced = slot_dspark_win[slot_u]
                                                .is_decode_ready(new_pos);
                                            if let Some(t0) = trace_t0 {
                                                crate::trace_dump::record_engine_step(&
                                                    crate::trace_dump::StepTraceEvent {
                                                        dur_us: total_u64(t0.elapsed().as_micros()),
                                                        kind: if used_pld {
                                                            "decode_pld_b1"
                                                        } else {
                                                            "decode_dspark_b1"
                                                        },
                                                        active: active.len(),
                                                        waiting: waiting.len(),
                                                        decode_ready: 1,
                                                        prefill_ready: active.len().saturating_sub(1),
                                                        batch: 1,
                                                        pos_max: trace_pos,
                                                        prompt_tokens: trace_plen,
                                                        cached_tokens: trace_cached,
                                                        temps: vec![trace_temp],
                                                        dspark_synced: usize::from(post_synced),
                                                        dspark_emitted: emitted.len(),
                                                        dspark_accepted: n_acc,
                                                        dspark_skip_reason: None,
                                                        draft_us: step_us[0],
                                                        verify_us: step_us[1],
                                                        node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                            .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                                    },
                                                );
                                            }
                                            active[d_idx].pos += emitted.len();
                                            active[d_idx].engram_hist = new_hist;
                                            slot_dspark_steps[slot_u] += 1;
                                            slot_dspark_accepted[slot_u] += n_acc;
                                            slot_dspark_us[slot_u][0] += step_us[0];
                                            slot_dspark_us[slot_u][1] += step_us[1];
                                            slot_dspark_us[slot_u][2] += step_us[2];
                                            emit_gb300_tokens_and_retire(
                                                &mut active,
                                                d_idx,
                                                &emitted,
                                                &mut kv,
                                                &mut free_slots,
                                                &mut reserved_decode_blocks,
                                                &slot_dspark_steps,
                                                &slot_dspark_accepted,
                                                &slot_dspark_us,
                                                &stats_tx_thread,
                                                &metrics_thread,
                                                &mut fleet_corpora,
                                            );
                                        }
                                        Err(e) => {
                                            let msg = format!("{e:#}");
                                            error!(error = %msg, "GPU DSpark-5 decode step failed");
                                            for seq in active.drain(..) {
                                                kv.release_blocks(&seq.kv_blocks);
                                                reserved_decode_blocks = reserved_decode_blocks
                                                    .saturating_sub(seq.reserved_decode_blocks);
                                                free_slots.push_back(seq.seq_slot);
                                                let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                            }
                                        }
                                    }
                                } else if decode_plan.speculative_mode
                                    == Some(UnconstrainedSpecMode::Batched)
                                {
                                    // Batched multi-stream speculative decode for `B in 2..=8` competing
                                    // zero-GPU-cost CPU PLD (greedy batches) against confidence-scheduled
                                    // dynamic varlen DSpark-5 (budget: B=2 -> 12, B=3 -> 15, B=4..=8 -> 16).
                                    if !deferred_sends.is_empty() {
                                        flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                                    }
                                    let spec_indices = &decode_plan.speculative_indices;
                                    let nb = spec_indices.len();
                                    // Wave 35B: Sort DP batched DSpark streams by
                                    // `(slot_prefix_group_id, seq_slot)` so prefix-sharing sequences
                                    // on each GPU sit consecutively inside `Q_TILE = 8` Cascade CTAs.
                                    let ordered_spec: Vec<usize> = if r.dp_attn_enabled()
                                        && nb >= 2
                                        && spec_indices
                                            .iter()
                                            .any(|&idx| r.slot_prefix_group_id(active[idx].seq_slot) != 0)
                                    {
                                        let order = prefix_group_sort_order(nb, |i| {
                                            let slot = active[spec_indices[i]].seq_slot;
                                            (r.slot_prefix_group_id(slot), slot)
                                        });
                                        order.into_iter().map(|i| spec_indices[i]).collect()
                                    } else {
                                        spec_indices.clone()
                                    };
                                    for &idx in &ordered_spec {
                                        let _ = sync_slot_dec_min_win_pos(
                                            r,
                                            &mut slot_gpu_dec_min_win_pos,
                                            active[idx].seq_slot,
                                            0,
                                        );
                                    }
                                    let all_dspark_synced = r.has_dspark()
                                        && ordered_spec.iter().all(|&idx| {
                                            let s = &active[idx];
                                            slot_dspark_win[s.seq_slot].is_decode_ready(s.pos)
                                        });
                                    let all_greedy = ordered_spec
                                        .iter()
                                        .all(|&idx| active[idx].req.temperature <= 1e-4);
                                    let allow_stoch_sa16 = !all_greedy
                                        && ordered_spec.len() <= 256
                                        && all_dspark_synced
                                        && crate::suffix_draft::sa16_enabled();
                                    let mut batch_items: Vec<DsparkBatchItem> = ordered_spec
                                        .iter()
                                        .map(|&idx| {
                                            let s = &active[idx];
                                            let pld_match = if all_greedy || allow_stoch_sa16 {
                                                decode_indices
                                                    .iter()
                                                    .position(|&di| di == idx)
                                                    .and_then(|di| {
                                                        pld_by_decode_pos.get(di).copied().flatten()
                                                    })
                                            } else {
                                                None
                                            };
                                            let ctx_budget = GB300_ACTUAL_MAX_CONTEXT_TOKENS
                                                .saturating_sub(s.pos + 1);
                                            let max_emit = s
                                                .req
                                                .max_output_tokens
                                                .saturating_sub(s.generated)
                                                .min(ctx_budget)
                                                .min(
                                                    batched_dspark_k
                                                        .max(
                                                            crate::dspark_control::MAX_CHAINED_VERIFY_K,
                                                        )
                                                        .saturating_add(1),
                                                );
                                            DsparkBatchItem {
                                                seq_slot: count_i32(s.seq_slot),
                                                pos: s.pos,
                                                tok_cur: s.last_token,
                                                init_hist: s.engram_hist,
                                                max_emit,
                                                ignore_eos: s.req.ignore_eos,
                                                temperature: s.req.temperature,
                                                top_p: s.req.top_p,
                                                rng_state: s.rng_state,
                                                pld_match,
                                                lane_accept_ewma: s.lane_accept_ewma,
                                            }
                                        })
                                        .collect();
                                    let trace_t0 = if crate::trace_dump::is_trace_active() {
                                        Some(Instant::now())
                                    } else {
                                        None
                                    };
                                    let trace_temps: Vec<f32> = if trace_t0.is_some() {
                                        batch_items.iter().map(|b| b.temperature).collect()
                                    } else {
                                        Vec::new()
                                    };
                                    let trace_pos_max =
                                        batch_items.iter().map(|b| b.pos).max().unwrap_or(0);
                                    let batch_avail = if all_dspark_synced {
                                        DsparkAvailability::Ready
                                    } else {
                                        DsparkAvailability::Unavailable
                                    };
                                    let batch_res = {
                                        let active_ref = &active;
                                        let corpora_ref = &fleet_corpora;
                                        r.forward_real_dspark_decode_batch_superbatch_with_chain(
                                            &mut batch_items,
                                            batch_avail,
                                            |lane_idx, draft_prefix, k_cap, temp| {
                                                let &act_idx = ordered_spec.get(lane_idx)?;
                                                let s = &active_ref[act_idx];
                                                if s.has_logit_constraint() || k_cap == 0 {
                                                    return None;
                                                }
                                                let corpus = fleet_corpus_on
                                                    .then(|| {
                                                        corpora_ref
                                                            .get(s.req.cache_salt.as_deref())
                                                    })
                                                    .flatten();
                                                if let Some(ref sd) = s.suffix_drafter {
                                                    sd.propose_continuation_after_draft(
                                                        draft_prefix,
                                                        k_cap,
                                                        temp,
                                                        corpus,
                                                    )
                                                } else if let Some(c) = corpus {
                                                    crate::suffix_draft::propose_corpus_continuation_after_draft(
                                                        &s.emitted_tail,
                                                        draft_prefix,
                                                        k_cap,
                                                        temp,
                                                        c,
                                                    )
                                                } else {
                                                    None
                                                }
                                            },
                                        )
                                    };
                                    match batch_res {
                                        Ok(batch_out) => {
                                            let used_pld = r.last_step_used_pld();
                                            let dspark_loaded = if r.has_dspark() {
                                                DsparkAvailability::Ready
                                            } else {
                                                DsparkAvailability::Unavailable
                                            };
                                            for (bi, &d_idx) in ordered_spec.iter().enumerate() {
                                                active[d_idx].rng_state = batch_items[bi].rng_state;
                                                active[d_idx].lane_accept_ewma =
                                                    batch_items[bi].lane_accept_ewma;
                                                let su = active[d_idx].seq_slot;
                                                // Batch verify per-rank tokens <= 384 (Plain k=0,
                                                // PLD, or DSpark), so Layer 39 overlaps
                                                // dspark_seed_kv on aux_stream and keeps sync!
                                                slot_dspark_win[su].on_decode_step(
                                                    16,
                                                    batch_out[bi].0.len(),
                                                    dspark_loaded,
                                                );
                                            }
                                            if let Some(t0) = trace_t0 {
                                                let tot_emit: usize =
                                                    batch_out.iter().map(|r| r.0.len()).sum();
                                                let tot_acc: usize =
                                                    batch_out.iter().map(|r| r.2).sum();
                                                let (d_us, v_us) = batch_out
                                                    .first()
                                                    .map_or((0, 0), |r| (r.3[0], r.3[1]));
                                                let synced_cnt = ordered_spec
                                                    .iter()
                                                    .enumerate()
                                                    .filter(|&(bi, &i)| {
                                                        let s = &active[i];
                                                        slot_dspark_win[s.seq_slot]
                                                            .is_decode_ready(
                                                                s.pos + batch_out[bi].0.len(),
                                                            )
                                                    })
                                                    .count();
                                                crate::trace_dump::record_engine_step(&
                                                    crate::trace_dump::StepTraceEvent {
                                                        dur_us: total_u64(t0.elapsed().as_micros()),
                                                        kind: if used_pld {
                                                            match nb {
                                                                2 => "decode_pld_b2",
                                                                3 => "decode_pld_b3",
                                                                4 => "decode_pld_b4",
                                                                5 => "decode_pld_b5",
                                                                6 => "decode_pld_b6",
                                                                7 => "decode_pld_b7",
                                                                _ => "decode_pld_b8",
                                                            }
                                                        } else {
                                                            match nb {
                                                                2 => "decode_dspark_b2",
                                                                3 => "decode_dspark_b3",
                                                                4 => "decode_dspark_b4",
                                                                5 => "decode_dspark_b5",
                                                                6 => "decode_dspark_b6",
                                                                7 => "decode_dspark_b7",
                                                                _ => "decode_dspark_b8",
                                                            }
                                                        },
                                                        active: active.len(),
                                                        waiting: waiting.len(),
                                                        decode_ready: nb,
                                                        prefill_ready: active.len().saturating_sub(nb),
                                                        batch: nb,
                                                        pos_max: trace_pos_max,
                                                        prompt_tokens: 0,
                                                        cached_tokens: 0,
                                                        temps: trace_temps,
                                                        dspark_synced: synced_cnt,
                                                        dspark_emitted: tot_emit,
                                                        dspark_accepted: tot_acc,
                                                        dspark_skip_reason: None,
                                                        draft_us: d_us,
                                                        verify_us: v_us,
                                                        node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                            .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                                    },
                                                );
                                            }
                                            // Retire in strictly descending `active` index order
                                            // so `swap_remove` never shifts unprocessed rows!
                                            for bi in descending_active_retire_order(&ordered_spec) {
                                                let d_idx = ordered_spec[bi];
                                                let slot_u = active[d_idx].seq_slot;
                                                let (ref emitted, new_hist, n_acc, step_us) =
                                                    batch_out[bi];
                                                active[d_idx].pos += emitted.len();
                                                active[d_idx].engram_hist = new_hist;
                                                slot_dspark_steps[slot_u] += 1;
                                                slot_dspark_accepted[slot_u] += n_acc;
                                                slot_dspark_us[slot_u][0] += step_us[0];
                                                slot_dspark_us[slot_u][1] += step_us[1];
                                                slot_dspark_us[slot_u][2] += step_us[2];
                                                emit_gb300_tokens_and_retire(
                                                    &mut active,
                                                    d_idx,
                                                    emitted,
                                                    &mut kv,
                                                    &mut free_slots,
                                                    &mut reserved_decode_blocks,
                                                    &slot_dspark_steps,
                                                    &slot_dspark_accepted,
                                                    &slot_dspark_us,
                                                    &stats_tx_thread,
                                                    &metrics_thread,
                                                    &mut fleet_corpora,
                                                );
                                            }
                                        }
                                        Err(e) => {
                                            let msg = format!("{e:#}");
                                            error!(
                                                error = %msg,
                                                "GPU batched DSpark decode step failed"
                                            );
                                            for seq in active.drain(..) {
                                                kv.release_blocks(&seq.kv_blocks);
                                                reserved_decode_blocks = reserved_decode_blocks
                                                    .saturating_sub(seq.reserved_decode_blocks);
                                                free_slots.push_back(seq.seq_slot);
                                                let _ =
                                                    seq.tx.send(StreamEvent::Error(msg.clone()));
                                            }
                                        }
                                    }
                                }

                                // Re-resolve remaining plain/constrained sequences by stable `seq_slot`
                                // in strictly ascending `active` index order (safe for reverse `swap_remove`).
                                // O(1) reuse of `decode_indices` when no speculative sub-step ran (99.9% high-C
                                // case), and O(C) bitset lookup when mixed constrained + speculative.
                                let plain_indices: Vec<usize> = if fast_plain_only {
                                    decode_indices
                                } else if decode_plan.plain_slots.is_empty() {
                                    Vec::new()
                                } else if decode_plan.speculative_indices.is_empty() {
                                    decode_indices
                                } else if active.is_empty() {
                                    Vec::new()
                                } else {
                                    let max_slot = decode_plan
                                        .plain_slots
                                        .iter()
                                        .copied()
                                        .max()
                                        .unwrap_or(0);
                                    let mut is_plain = vec![false; max_slot + 1];
                                    for &slot in &decode_plan.plain_slots {
                                        is_plain[slot] = true;
                                    }
                                    active
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, s)| {
                                            is_plain.get(s.seq_slot).copied().unwrap_or(false)
                                        })
                                        .map(|(i, _)| i)
                                        .collect()
                                };
                                if plain_indices.is_empty() {
                                    let _ = r.poll_pending_prefix_save();
                                    lane_state = lane::record_elapsed(
                                        lane_state,
                                        total_u64(lane_t0.elapsed().as_micros()),
                                    );
                                    continue;
                                }

                                // Batched decode step for plain / llguidance / logit_bias-constrained sequences.
                                // Wave 35B: Order DP decode batches by `(slot_prefix_group_id, seq_slot)`
                                // so prefix-sharing sequences sit consecutively in `Q_TILE = 8` Cascade CTAs.
                                // Skip the `O(C log C)` sort completely when no sequence belongs to a shared prefix group.
                                let nb = plain_indices.len();
                                let ordered_plain: Vec<usize> = if r.dp_attn_enabled()
                                    && nb >= 2
                                    && plain_indices
                                        .iter()
                                        .any(|&idx| r.slot_prefix_group_id(active[idx].seq_slot) != 0)
                                {
                                    let order = prefix_group_sort_order(nb, |i| {
                                        let slot = active[plain_indices[i]].seq_slot;
                                        (r.slot_prefix_group_id(slot), slot)
                                    });
                                    order.into_iter().map(|i| plain_indices[i]).collect()
                                } else {
                                    plain_indices
                                };
                                for &idx in &ordered_plain {
                                    let _ = sync_slot_dec_min_win_pos(
                                        r,
                                        &mut slot_gpu_dec_min_win_pos,
                                        active[idx].seq_slot,
                                        0,
                                    );
                                }
                                let plain_has_constrained = ordered_plain
                                    .iter()
                                    .any(|&i| active[i].has_logit_constraint());
                                let trace_on = crate::trace_dump::is_trace_active();
                                let trace_t0 = if trace_on { Some(Instant::now()) } else { None };
                                let trace_dspark_synced = if trace_on {
                                    ordered_plain
                                        .iter()
                                        .filter(|&&idx| {
                                            let s = &active[idx];
                                            slot_dspark_win[s.seq_slot].is_decode_ready(s.pos)
                                        })
                                        .count()
                                } else {
                                    0
                                };
                                let trace_skip_reason: Option<&'static str> = if !trace_on {
                                    None
                                } else if plain_has_constrained {
                                    Some("constrained")
                                } else if !r.has_dspark() {
                                    Some("no_dspark")
                                } else if nb > 8 {
                                    Some("batch_gt_8")
                                } else if trace_dspark_synced < nb {
                                    Some("not_synced")
                                } else {
                                    Some("max_emit_or_ctx_guard")
                                };
                                let mut batch_tids = step_arena.new_vec_with_capacity::<u32>(nb);
                                let mut batch_pos = step_arena.new_vec_with_capacity::<i32>(nb);
                                let mut batch_slots = step_arena.new_vec_with_capacity::<i32>(nb);
                                let mut batch_hist =
                                    step_arena.new_vec_with_capacity::<[i64; 3]>(nb);
                                let mut batch_temps = step_arena.new_vec_with_capacity::<f32>(nb);
                                let mut batch_top_ps = step_arena.new_vec_with_capacity::<f32>(nb);
                                let mut batch_rngs = step_arena.new_vec_with_capacity::<u64>(nb);
                                let dspark_loaded = if r.has_dspark() {
                                    DsparkAvailability::Ready
                                } else {
                                    DsparkAvailability::Unavailable
                                };
                                let nb_dspark_eff = if r.dp_attn_enabled() && nb > 2048 {
                                    usize::MAX
                                } else {
                                    nb.div_ceil(r.dp_world_size())
                                };
                                for &idx in &ordered_plain {
                                    let seq = &active[idx];
                                    batch_tids.push(seq.last_token);
                                    batch_pos.push(count_i32(seq.pos));
                                    batch_slots.push(count_i32(seq.seq_slot));
                                    batch_hist.push(seq.engram_hist);
                                    batch_temps.push(seq.req.temperature);
                                    batch_top_ps.push(seq.req.top_p);
                                    batch_rngs.push(seq.rng_state);
                                    // overlap_dspark_seed runs for b in 1..=16 behind LM head!
                                    slot_dspark_win[seq.seq_slot].on_decode_step(
                                        nb_dspark_eff,
                                        1,
                                        dspark_loaded,
                                    );
                                }
                                // Stage per-row composed allowed-token bitmasks (`llguidance` &
                                // `logit_bias` suppression) only when at least one row is constrained.
                                if plain_has_constrained {
                                    let mut mask_sources =
                                        step_arena.new_vec_with_capacity::<StepMaskSource>(nb);
                                    for &d_idx in &ordered_plain {
                                        mask_sources
                                            .push(active[d_idx].prepare_step_logit_mask());
                                    }
                                    let mut mask_refs =
                                        step_arena.new_vec_with_capacity::<Option<&[u32]>>(nb);
                                    for (row, &d_idx) in ordered_plain.iter().enumerate() {
                                        mask_refs.push(
                                            active[d_idx].step_logit_mask(mask_sources[row]),
                                        );
                                    }
                                    r.set_batch_logit_masks(&mask_refs);
                                } else {
                                    // Zero-alloc reset so stale mask rows from a prior constrained step never leak.
                                    r.set_batch_logit_masks(&[]);
                                }
                                let mut prev_deferred = std::mem::take(&mut deferred_sends);
                                let res = r.forward_real_step_with_overlap(
                                    &batch_tids,
                                    &batch_pos,
                                    &batch_slots,
                                    &batch_hist,
                                    &batch_temps,
                                    &batch_top_ps,
                                    &mut batch_rngs,
                                    || {
                                        if !prev_deferred.is_empty() {
                                            flush_deferred_sends(&mut prev_deferred, &metrics_thread);
                                        }
                                    },
                                );
                                if !prev_deferred.is_empty() {
                                    flush_deferred_sends(&mut prev_deferred, &metrics_thread);
                                }
                                // Retain `prev_deferred`'s pre-allocated capacity across steps (zero Vec growth!).
                                deferred_sends = prev_deferred;
                                if let Some(t0) = trace_t0 {
                                    crate::trace_dump::record_engine_step(&
                                        crate::trace_dump::StepTraceEvent {
                                            dur_us: total_u64(t0.elapsed().as_micros()),
                                            kind: "decode_batched",
                                            active: active.len(),
                                            waiting: waiting.len(),
                                            decode_ready: nb,
                                            prefill_ready: active.len().saturating_sub(nb),
                                            batch: nb,
                                            pos_max: idx_usize(batch_pos.iter().copied().max().unwrap_or(0)),
                                            prompt_tokens: 0,
                                            cached_tokens: 0,
                                            temps: batch_temps.to_vec(),
                                            dspark_synced: trace_dspark_synced,
                                            dspark_emitted: 0,
                                            dspark_accepted: 0,
                                            dspark_skip_reason: trace_skip_reason,
                                            draft_us: 0,
                                            verify_us: 0,
                                            node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                        },
                                    );
                                }
                                match res {
                                    Ok(toks) => {
                                        for (bi, &idx) in ordered_plain.iter().enumerate() {
                                            let consumed_tok = batch_tids[bi];
                                            let cid = engram_hasher_for_thread
                                                .as_deref()
                                                .map_or(pad_cid, |h| h.compress_id(consumed_tok));
                                            let seq = &mut active[idx];
                                            seq.engram_hist[0] = seq.engram_hist[1];
                                            seq.engram_hist[1] = seq.engram_hist[2];
                                            seq.engram_hist[2] = cid;
                                            seq.pos += 1;
                                            seq.rng_state = batch_rngs[bi];
                                        }
                                        drop(batch_tids);
                                        drop(batch_pos);
                                        drop(batch_slots);
                                        drop(batch_hist);
                                        drop(batch_temps);
                                        drop(batch_top_ps);
                                        drop(batch_rngs);
                                        step_arena.reset();
                                        // Zero-overhead async decode overlap: update continuing
                                        // unconstrained sequences in-place in a single linear pass
                                        // (zero alloc, zero sort when 0 sequences retire on the step!)
                                        // and collect only retiring / constrained / KV-OOM rows to
                                        // sort & retire in strictly descending `active` index order.
                                        let now = Instant::now();
                                        let mut retiring_or_sync: Vec<(usize, usize)> = Vec::new();
                                        let mut batch_itl_recorded = false;
                                        for (bi, &idx) in ordered_plain.iter().enumerate() {
                                            let tok = toks[bi];
                                            let defer_ok = can_defer_plain_decode_seq(&active[idx], tok)
                                                && {
                                                    let logical_tokens = active[idx]
                                                        .req
                                                        .prompt_tokens
                                                        .len()
                                                        .saturating_add(active[idx].generated + 1);
                                                    ensure_decode_kv_blocks_chunked(
                                                        &mut active[idx],
                                                        logical_tokens,
                                                        &mut kv,
                                                        &mut reserved_decode_blocks,
                                                    )
                                                };
                                            if defer_ok {
                                                let seq = &mut active[idx];
                                                if seq.first_token_at.is_none() {
                                                    seq.first_token_at = Some(now);
                                                }
                                                let itl_s = if batch_itl_recorded {
                                                    None
                                                } else {
                                                    let sample = seq.last_token_at.map(|prev| {
                                                        now.duration_since(prev).as_secs_f64()
                                                    });
                                                    if sample.is_some() {
                                                        batch_itl_recorded = true;
                                                    }
                                                    sample
                                                };
                                                seq.last_token_at = Some(now);
                                                seq.last_token = tok;
                                                if let Some(ref mut sd) = seq.suffix_drafter {
                                                    sd.push(tok);
                                                }
                                                seq.record_emitted_token(tok);
                                                seq.generated += 1;
                                                deferred_sends.push(DeferredTokenSend {
                                                    tx: seq.tx.clone(),
                                                    token_id: tok,
                                                    itl_s,
                                                });
                                            } else {
                                                retiring_or_sync.push((idx, bi));
                                            }
                                        }
                                        if !retiring_or_sync.is_empty() {
                                            retiring_or_sync.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                                            for (idx, bi) in retiring_or_sync {
                                                let tok = toks[bi];
                                                let mut forced_eos = false;
                                                if let Some(ref mut c) = active[idx].constraint {
                                                    let _ = c.on_token(tok);
                                                    if c.phase() == crate::structured::ConstraintPhase::Done
                                                        && tok != ds41::EOS_TOKEN_ID
                                                    {
                                                        forced_eos = true;
                                                    }
                                                }
                                                let emit_slice: &[u32] = if forced_eos {
                                                    &[tok, ds41::EOS_TOKEN_ID]
                                                } else {
                                                    &[tok]
                                                };
                                                emit_gb300_tokens_and_retire(
                                                    &mut active,
                                                    idx,
                                                    emit_slice,
                                                    &mut kv,
                                                    &mut free_slots,
                                                    &mut reserved_decode_blocks,
                                                    &slot_dspark_steps,
                                                    &slot_dspark_accepted,
                                                    &slot_dspark_us,
                                                    &stats_tx_thread,
                                                    &metrics_thread,
                                                    &mut fleet_corpora,
                                                );
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        let msg = format!("{e:#}");
                                        error!(error = %msg, "GPU batched decode step failed");
                                        for seq in active.drain(..) {
                                            kv.release_blocks(&seq.kv_blocks);
                                            reserved_decode_blocks = reserved_decode_blocks
                                                .saturating_sub(seq.reserved_decode_blocks);
                                            free_slots.push_back(seq.seq_slot);
                                            let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                        }
                                        drop(batch_tids);
                                        drop(batch_pos);
                                        drop(batch_slots);
                                        drop(batch_hist);
                                        drop(batch_temps);
                                        drop(batch_top_ps);
                                        drop(batch_rngs);
                                        step_arena.reset();
                                    }
                                }
                                let _ = r.poll_pending_prefix_save();
                                lane_state = lane::record_elapsed(
                                    lane_state,
                                    total_u64(lane_t0.elapsed().as_micros()),
                                );
                                continue;
                            }
                        }

                    // Build batch arrays inside O(1)-reset StepArena (std::alloc::Allocator)
                    let mut batch_tids = step_arena.new_vec_with_capacity::<u32>(active.len());
                    let mut batch_pos = step_arena.new_vec_with_capacity::<i32>(active.len());
                    let mut batch_slots = step_arena.new_vec_with_capacity::<i32>(active.len());
                    let mut batch_hist = step_arena.new_vec_with_capacity::<[i64; 3]>(active.len());
                    let mut batch_temps = step_arena.new_vec_with_capacity::<f32>(active.len());
                    let mut batch_top_ps = step_arena.new_vec_with_capacity::<f32>(active.len());
                    let mut batch_rngs = step_arena.new_vec_with_capacity::<u64>(active.len());
                    for seq in &active {
                        let tok = if mode == EngineMode::Gb300Full
                            && seq_phase(seq.prefill_idx, seq.req.prompt_tokens.len())
                                == SeqPhase::Prefilling
                        {
                            seq.req.prompt_tokens[seq.prefill_idx]
                        } else {
                            seq.last_token
                        };
                        batch_tids.push(tok);
                        batch_pos.push(count_i32(seq.pos));
                        batch_slots.push(count_i32(seq.seq_slot));
                        batch_hist.push(seq.engram_hist);
                        batch_rngs.push(seq.rng_state);
                        if seq.prefill_idx + 1 >= seq.req.prompt_tokens.len() {
                            batch_temps.push(seq.req.temperature);
                            batch_top_ps.push(seq.req.top_p);
                        } else {
                            batch_temps.push(0.0);
                            batch_top_ps.push(1.0);
                        }
                    }

                    // Run real SM103 GPU step when runner is loaded!
                    let gpu_tokens = if let Some(ref mut r) = runner {
                        let res = if mode == EngineMode::Gb300Full {
                            r.forward_real_step_per_seq_rng(
                                &batch_tids,
                                &batch_pos,
                                &batch_slots,
                                &batch_hist,
                                &batch_temps,
                                &batch_top_ps,
                                &mut batch_rngs,
                            )
                        } else {
                            r.forward_step(&batch_tids, &batch_pos)
                        };
                        match res {
                            Ok(toks) => Some(toks),
                            Err(e) => {
                                let msg = format!("{e:#}");
                                error!(error = %msg, "GPU forward step failed");
                                for seq in active.drain(..) {
                                    kv.release_blocks(&seq.kv_blocks);
                                    reserved_decode_blocks =
                                        reserved_decode_blocks.saturating_sub(seq.reserved_decode_blocks);
                                    free_slots.push_back(seq.seq_slot);
                                    let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                }
                                drop(batch_tids);
                                drop(batch_pos);
                                drop(batch_slots);
                                drop(batch_hist);
                                drop(batch_temps);
                                drop(batch_top_ps);
                                drop(batch_rngs);
                                step_arena.reset();
                                continue;
                            }
                        }
                    } else {
                        None
                    };

                    // Update Engram compressed lookback histories + per-seq RNG states
                    for (idx, seq) in active.iter_mut().enumerate() {
                        if mode == EngineMode::Gb300Full {
                            let consumed_tok = batch_tids[idx];
                            let cid = engram_hasher_for_thread
                                .as_deref()
                                .map_or(pad_cid, |h| h.compress_id(consumed_tok));
                            seq.engram_hist[0] = seq.engram_hist[1];
                            seq.engram_hist[1] = seq.engram_hist[2];
                            seq.engram_hist[2] = cid;
                            seq.rng_state = batch_rngs[idx];
                        }
                    }

                    drop(batch_tids);
                    drop(batch_pos);
                    drop(batch_slots);
                    drop(batch_hist);
                    drop(batch_temps);
                    drop(batch_top_ps);
                    drop(batch_rngs);
                    step_arena.reset();

                    // Emit tokens and retire finished sequences in reverse index order so
                    // swap_remove never shifts an unprocessed sequence onto an earlier batch slot.
                    deliver_step_and_retire(
                        &mut active,
                        gpu_tokens.as_deref(),
                        tok_for_thread.as_deref(),
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                        Some(&stats_tx_thread),
                        Some(&metrics_thread),
                    );

                    // Yield briefly in pure mock mode so we don't spin CPU unnecessarily
                    if mode == EngineMode::Mock {
                        let _ = Instant::now();
                        thread::yield_now();
                    }
                }
            })?;

        Ok(Self {
            core: Arc::new(EngineCore {
                image_ids: parking_lot::Mutex::default(),
                submit_tx: Some(submit_tx),
                stats_tx,
                metrics,
                grammar_compiler,
                join: Some(join),
            }),
            mode,
            model_name: "deepseek-ai/DeepSeek-V4.1-Flash-1214".to_string(),
            max_num_seqs: max_batch,
        })
    }

    /// Answers whether `prompt_tokens + max_output_tokens` fits this handle's admission bound.
    ///
    /// # Errors
    ///
    /// Returns the admission message when the pair overflows or exceeds the real-engine context.
    pub fn validate_admission_bounds(
        &self,
        prompt_tokens: usize,
        max_output_tokens: usize,
    ) -> std::result::Result<(), String> {
        validate_admission_bounds(self.mode, prompt_tokens, max_output_tokens)
    }

    /// Returns the recorded boot-time placement & accelerator diagnostics snapshot.
    #[must_use]
    pub fn boot_diagnostics(&self) -> Option<crate::metrics::BootDiagnostics> {
        self.core.metrics.boot_diagnostics()
    }

    /// Evaluates all currently active boot-time and live NUMA/HBM degradations.
    #[must_use]
    pub fn degradations(&self) -> Vec<crate::metrics::Degradation> {
        self.core.metrics.evaluate_degradations()
    }

    /// Queues `req` for the engine worker and returns the stream of its events.
    ///
    /// # Errors
    ///
    /// Returns the admission rejection (context overflow or over-limit) without queueing, and the
    /// "engine closed" error once the worker thread is gone.
    pub fn submit(
        &self,
        req: GenerationRequest,
    ) -> Result<flume::Receiver<StreamEvent>> {
        if let Err(msg) =
            self.validate_admission_bounds(req.prompt_tokens.len(), req.max_output_tokens)
        {
            self.core.metrics.record_admission_rejection(&msg);
            anyhow::bail!(msg);
        }
        let images = if req.images.is_empty() {
            Vec::new()
        } else {
            self.core.image_ids.lock().identify(&req.images)?
        };
        let pending_constraint = req.structured_output.as_ref().and_then(|spec| {
            let gc = self.core.grammar_compiler.as_ref()?;
            let tmode = if req.thinking_enabled {
                crate::structured::ThinkingMode::Enabled
            } else {
                crate::structured::ThinkingMode::Disabled
            };
            Some(gc.compile_async(spec.clone(), tmode))
        });
        let (tx, rx) = flume::unbounded();
        self.core
            .submit_tx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("engine scheduler shut down"))?
            .send(PendingJob {
                images,
                req,
                tx,
                queued_at: Instant::now(),
                pending_constraint,
            })
            .map_err(|_| anyhow::anyhow!("engine scheduler shut down"))?;
        Ok(rx)
    }
}

/// What the deterministic mock backend scripts for one request.
///
/// The two independent request flags (`has_tools`, `thinking_enabled`) collapse into this one
/// answer, so the script builder reads as "what does this request ask for" instead of two bools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MockScript {
    /// Thinking steps, then a plain code answer.
    ThinkingAnswer,
    /// Thinking steps, then a DSML tool call round trip.
    ThinkingToolCall,
    /// A plain code answer without reasoning.
    Answer,
    /// A DSML tool call round trip without reasoning.
    ToolCall,
}

impl MockScript {
    /// Reads the two request flags into the script variant they select.
    #[inline]
    fn from_request(req: &GenerationRequest) -> Self {
        match (req.has_tools, req.thinking_enabled) {
            (false, false) => Self::Answer,
            (true, false) => Self::ToolCall,
            (false, true) => Self::ThinkingAnswer,
            (true, true) => Self::ThinkingToolCall,
        }
    }

    /// Reports whether the script opens with `think` reasoning steps.
    #[inline]
    fn thinks(self) -> bool {
        matches!(self, Self::ThinkingAnswer | Self::ThinkingToolCall)
    }

    /// Reports whether the script emits a DSML tool call instead of a plain answer.
    #[inline]
    fn calls_tool(self) -> bool {
        matches!(self, Self::ToolCall | Self::ThinkingToolCall)
    }
}

fn build_coding_agent_chunks(script: MockScript, max_output_tokens: usize) -> VecDeque<String> {
    let mut chunks = VecDeque::new();
    if script.thinks() {
        chunks.push_back("Analyzing the Rust workspace and GB300 SM103 kernel layout. ".into());
        chunks.push_back("Verifying arena allocator lifetimes and zero-copy UVA staging.\n".into());
        chunks.push_back("</think>".into());
    }
    if script.calls_tool() {
        chunks.push_back("I'll inspect the requested file first.".into());
        chunks.push_back("\n\n<｜DSML｜ calls>\n".into());
        chunks.push_back("<｜DSML｜ invoke name=\"read_file\">\n".into());
        chunks.push_back(
            "<｜DSML｜ parameter name=\"path\" string=\"true\">crates/ds-cuda/src/lib.rs</｜DSML｜ parameter>\n"
                .into(),
        );
        chunks.push_back("</｜DSML｜ invoke>\n</｜DSML｜ calls>".into());
    } else {
        let body = [
            "```python\n",
            "def fib(n: int) -> int:\n",
            "    a, b = 0, 1\n",
            "    for _ in range(n):\n",
            "        a, b = b, a + b\n",
            "    return a\n",
            "\n",
            "if __name__ == \"__main__\":\n",
            "    result = fib(10)\n",
            "    assert result == 55, f\"expected 55, got {result}\"\n",
            "    print(f\"COHERENT_PY_OK fib(10)={result}\")\n",
            "```\n",
        ];
        for piece in body {
            if chunks.len() >= max_output_tokens.min(64) {
                break;
            }
            chunks.push_back(piece.to_string());
        }
        while chunks.len() < max_output_tokens.min(64) {
            chunks.push_back("# verified\n".to_string());
        }
    }
    chunks
}

fn effective_output_budget(mode: EngineMode, req: &GenerationRequest) -> usize {
    match mode {
        EngineMode::Mock => {
            let scripted_len = build_coding_agent_chunks(
                MockScript::from_request(req),
                req.max_output_tokens,
            )
            .len();
            scripted_len.min(req.max_output_tokens)
        }
        EngineMode::Gb300Full | EngineMode::Gb300Probe => req.max_output_tokens,
    }
}

/// O(1) per-rank free-slot pool keyed by `slot % dp_world` (up to 16 DP ranks).
///
/// Replaces `O(C)` linear scans in `pop_slot_for_rank` (`O(C^2)` = 8M ops on a 4,096-req burst)
/// with `O(1)` per-rank `VecDeque<usize>` pop/push while preserving exact slot-assignment semantics.
#[derive(Debug)]
struct FreeSlotPool {
    dp_world: usize,
    buckets: [VecDeque<usize>; 16],
    total: usize,
}

impl FreeSlotPool {
    fn new(max_batch: usize, dp_world: usize) -> Self {
        let dp_world = dp_world.clamp(1, 16);
        let mut buckets: [VecDeque<usize>; 16] = std::array::from_fn(|_| VecDeque::new());
        if dp_world <= 1 {
            buckets[0] = (0..max_batch).collect();
        } else {
            let per_rank = max_batch.div_ceil(dp_world);
            for bucket in &mut buckets[..dp_world] {
                bucket.reserve(per_rank);
            }
            for slot in 0..max_batch {
                buckets[slot % dp_world].push_back(slot);
            }
        }
        Self {
            dp_world,
            buckets,
            total: max_batch,
        }
    }

    #[cfg(test)]
    fn empty() -> Self {
        Self {
            dp_world: 1,
            buckets: std::array::from_fn(|_| VecDeque::new()),
            total: 0,
        }
    }

    #[inline]
    fn bucket_idx(&self, slot: usize) -> usize {
        if self.dp_world <= 1 {
            0
        } else {
            slot % self.dp_world
        }
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.total
    }

    #[inline]
    fn rank_len(&self, rank: usize) -> usize {
        if self.dp_world <= 1 {
            if rank == 0 { self.total } else { 0 }
        } else {
            self.buckets.get(rank).map_or(0, VecDeque::len)
        }
    }

    #[inline]
    fn push_back(&mut self, slot: usize) {
        let b = self.bucket_idx(slot);
        self.buckets[b].push_back(slot);
        self.total += 1;
    }

    #[inline]
    fn pop_front(&mut self) -> Option<usize> {
        if self.total == 0 {
            return None;
        }
        if self.dp_world <= 1 {
            let s = self.buckets[0].pop_front()?;
            self.total -= 1;
            return Some(s);
        }
        for bucket in &mut self.buckets[..self.dp_world] {
            if let Some(s) = bucket.pop_front() {
                self.total -= 1;
                return Some(s);
            }
        }
        None
    }

    #[inline]
    fn pop_for_rank(&mut self, target_rank: usize, ep_n: usize) -> Option<usize> {
        if self.total == 0 {
            return None;
        }
        if ep_n <= 1 {
            return self.pop_front();
        }
        if self.dp_world == ep_n {
            let s = self.buckets.get_mut(target_rank)?.pop_front()?;
            self.total -= 1;
            return Some(s);
        }
        for bucket in &mut self.buckets[..self.dp_world] {
            if let Some(pos) = bucket.iter().position(|&s| s % ep_n == target_rank) {
                let s = bucket.swap_remove_front(pos)?;
                self.total -= 1;
                return Some(s);
            }
        }
        None
    }

    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.buckets[..self.dp_world]
            .iter()
            .flat_map(|b| b.iter().copied())
    }
}

/// Pops a free slot belonging to `target_rank` (`slot % ep_n == target_rank`) in `O(1)` time.
#[inline]
fn pop_slot_for_rank(free_slots: &mut FreeSlotPool, target_rank: usize, ep_n: usize) -> Option<usize> {
    free_slots.pop_for_rank(target_rank, ep_n)
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "admission owns the waiting/active/KV/slot state machine together; spliting it would only pass the same 8 borrows on"
)]
#[expect(
    clippy::too_many_lines,
    reason = "two passes over the waiting deque (classify, then admit) stay one body so a reject cannot be split from its slot/KV reservation"
)]
fn admit_waiting_sequences(
    waiting: &mut VecDeque<PendingJob>,
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut FreeSlotPool,
    reserved_decode_blocks: &mut usize,
    max_batch: usize,
    mode: EngineMode,
    pad_cid: i64,
) {
    admit_waiting_sequences_with_affinity(
        waiting,
        active,
        kv,
        free_slots,
        reserved_decode_blocks,
        max_batch,
        mode,
        pad_cid,
        None,
        None,
    );
}

/// Deterministic 64-bit FNV-1a hash of `(cache_salt, prompt_tokens[..64])` for in-pass
/// DP-Attention batch prefix affinity coalescing when prompts are at least 64 tokens long.
#[inline]
fn batch_prefix_hash_64(tokens: &[u32], salt: Option<&str>) -> Option<u64> {
    if tokens.len() < 64 {
        return None;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    if let Some(s) = salt {
        for &b in s.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= 0xFF;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &t in &tokens[..64] {
        h ^= u64::from(t);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    Some(h)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "two passes over the waiting deque (classify, then affinity-aware admit with soft session pinning and KvPark rebalancing)"
)]
fn admit_waiting_sequences_with_affinity(
    waiting: &mut VecDeque<PendingJob>,
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut FreeSlotPool,
    reserved_decode_blocks: &mut usize,
    max_batch: usize,
    mode: EngineMode,
    pad_cid: i64,
    runner: Option<&super::model::Gb300ModelRunner>,
    metrics: Option<&Arc<EngineMetrics>>,
) {
    if waiting.is_empty() || active.len() >= max_batch {
        return;
    }
    // Pass 1: Classify waiting jobs independently of slot/block availability so impossible
    // requests reject immediately and zero-output requests complete without scheduling a
    // decode row (preventing e.g. probe pos=8192 from failing a batch or HOL blocking).
    let mut ready = VecDeque::with_capacity(waiting.len());
    while let Some(job) = waiting.pop_front() {
        if job.tx.is_disconnected() {
            continue;
        }
        if let Err(msg) = validate_admission_bounds(
            mode,
            job.req.prompt_tokens.len(),
            job.req.max_output_tokens,
        ) {
            let _ = job.tx.send(StreamEvent::Error(msg));
            continue;
        }
        if job.req.max_output_tokens == 0 {
            let _ = job.tx.send(StreamEvent::Finished {
                finish_reason: "length",
                prompt_tokens: job.req.prompt_tokens.len(),
                cached_tokens: 0,
                output_tokens: 0,
            });
            continue;
        }
        let eff_out = effective_output_budget(mode, &job.req);
        let Some(total_tokens) = job.req.prompt_tokens.len().checked_add(eff_out) else {
            let _ = job.tx.send(StreamEvent::Error(format!(
                "context length overflow: prompt_tokens ({}) + max_output_tokens ({}) overflows usize",
                job.req.prompt_tokens.len(),
                eff_out
            )));
            continue;
        };
        let total_blocks = total_tokens.div_ceil(KV_BLOCK_TOKENS);
        if total_blocks > kv.num_blocks() {
            let _ = job.tx.send(StreamEvent::Error(format!(
                "KV cache capacity exceeded: request requires {total_blocks} blocks ({total_tokens} tokens) but pool has {} blocks ({} tokens)",
                kv.num_blocks(),
                kv.num_blocks().saturating_mul(KV_BLOCK_TOKENS)
            )));
            continue;
        }
        ready.push_back(job);
    }

    // Pass 2: Bounded admission pass over ready jobs with DP=N Soft Session Pinning
    // + Automatic KvPark Rebalancing across GPUs; retain transiently deferred jobs
    // in FIFO order so smaller fitting requests behind a large deferred head can proceed.
    let dp_world = runner
        .filter(|r| r.dp_attn_enabled())
        .map_or(1, super::model::Gb300ModelRunner::dp_world_size);
    let mut rank_active_seqs = [0usize; 16];
    let mut rank_active_tokens = [0usize; 16];
    let mut rank_free_slots = [0usize; 16];
    if dp_world > 1 {
        for s in active.iter() {
            let r = s.seq_slot % dp_world;
            rank_active_seqs[r] += 1;
            rank_active_tokens[r] = rank_active_tokens[r]
                .saturating_add(s.req.prompt_tokens.len().saturating_add(s.req.max_output_tokens));
        }
        if free_slots.dp_world == dp_world {
            for (r, cnt) in rank_free_slots.iter_mut().take(dp_world).enumerate() {
                *cnt = free_slots.rank_len(r);
            }
        } else {
            for slot in free_slots.iter() {
                rank_free_slots[slot % dp_world] += 1;
            }
        }
    }
    let (rank_free_kv_pages, _) = runner
        .filter(|r| r.dp_attn_enabled() && dp_world > 1)
        .map_or(([0usize; 16], [0usize; 16]), super::model::Gb300ModelRunner::dp_rank_free_kv_pages);
    let batch_budget = ready.len().min(max_batch.saturating_sub(active.len()));
    let total_after_batch = active.len().saturating_add(batch_budget);
    let fair_rank_cap = total_after_batch.div_ceil(dp_world.max(1));
    // Track in-pass (and in-flight) cold-L1 / warm-L2/L3 prefix owners keyed by deterministic
    // 64-token prefix hash so concurrent copies of the same document coalesce onto ONE GPU
    // (up to `fair_rank_cap`) instead of scattering round-robin across all DP ranks.
    let mut batch_prefix_owner: HashMap<u64, usize> = HashMap::new();
    if dp_world > 1 {
        for s in &*active {
            let r = s.seq_slot % dp_world;
            if rank_free_slots[r] > 0
                && rank_active_seqs[r] < fair_rank_cap
                && s.images.is_empty()
                && let Some(h) =
                    batch_prefix_hash_64(&s.req.prompt_tokens, s.req.cache_salt.as_deref())
            {
                batch_prefix_owner
                    .entry(h)
                    .and_modify(|cur| {
                        if rank_active_seqs[r] < rank_active_seqs[*cur] {
                            *cur = r;
                        }
                    })
                    .or_insert(r);
            }
        }
    }

    let mut deferred = VecDeque::new();
    while active.len() < max_batch {
        let Some(job) = ready.pop_front() else {
            break;
        };
        if job.tx.is_disconnected() {
            continue;
        }

        let eff_out = effective_output_budget(mode, &job.req);
        let total_tokens = job.req.prompt_tokens.len().saturating_add(eff_out);
        let total_prompt_blocks = job.req.prompt_tokens.len().div_ceil(KV_BLOCK_TOKENS);
        let total_blocks = total_tokens.div_ceil(KV_BLOCK_TOKENS);
        let decode_blocks_needed = total_blocks.saturating_sub(total_prompt_blocks);

        let prompt = PrefixView {
            tokens: &job.req.prompt_tokens,
            images: &job.images,
            salt: job.req.cache_salt.as_deref(),
        };
        let (mut blocks, matched_cached_tokens) = kv.match_prompt(prompt);
        let cached_tokens = effective_cached_tokens(mode, matched_cached_tokens);
        let prompt_new_blocks = total_prompt_blocks.saturating_sub(blocks.len());
        let total_new_blocks_needed = prompt_new_blocks.saturating_add(decode_blocks_needed);
        let available_free_blocks = kv.free_blocks().saturating_sub(*reserved_decode_blocks);

        if total_new_blocks_needed > available_free_blocks {
            kv.release_blocks(&blocks);
            if active.is_empty() {
                let _ = job.tx.send(StreamEvent::Error(format!(
                    "KV cache pool exhausted: request needs {total_new_blocks_needed} new blocks, only {available_free_blocks} available"
                )));
                continue;
            }
            deferred.push_back(job);
            continue;
        }

        // Allocate remaining prompt KV blocks; never silently drop alloc_block() == None.
        let mut alloc_failed = false;
        for (b_idx, key) in block_keys(prompt).enumerate() {
            if b_idx >= blocks.len() {
                if let Some(bid) = kv.alloc_prompt_block(key) {
                    blocks.push(bid);
                } else {
                    alloc_failed = true;
                    break;
                }
            }
        }
        if alloc_failed {
            kv.release_blocks(&blocks);
            if active.is_empty() {
                let _ = job
                    .tx
                    .send(StreamEvent::Error("KV cache pool exhausted during admission".to_string()));
                continue;
            }
            deferred.push_back(job);
            continue;
        }

        let seq_slot = if dp_world > 1
            && let Some(r_ref) = runner
        {
            let min_seqs = (0..dp_world)
                .filter(|&rk| rank_free_slots[rk] > 0)
                .map(|rk| rank_active_seqs[rk])
                .min()
                .unwrap_or(0);
            let l1_owners = r_ref.query_dp_l1_owners(
                &job.req.prompt_tokens,
                job.req.cache_salt.as_deref(),
            );
            let max_l1 = (0..dp_world)
                .filter(|&rk| rank_free_slots[rk] > 0)
                .map(|rk| l1_owners[rk])
                .max()
                .unwrap_or(0);
            let batch_prefix_key = if max_l1 < 64 && job.images.is_empty() {
                batch_prefix_hash_64(&job.req.prompt_tokens, job.req.cache_salt.as_deref())
            } else {
                None
            };
            let chosen_rank = if max_l1 >= 64 {
                // Soft Session Pinning: pick the least-loaded L1 owner within 256 tokens of `max_l1`.
                let best_owner = (0..dp_world)
                    .filter(|&rk| {
                        rank_free_slots[rk] > 0
                            && l1_owners[rk] >= 64
                            && l1_owners[rk].saturating_add(256) >= max_l1
                    })
                    .min_by_key(|&rk| {
                        (
                            rank_active_seqs[rk],
                            rank_active_tokens[rk],
                            usize::MAX.saturating_sub(l1_owners[rk]),
                        )
                    })
                    .unwrap_or(0);
                let needed_pages = total_tokens.div_ceil(256);
                let high_l1_reuse = l1_owners[best_owner].saturating_mul(5)
                    >= job.req.prompt_tokens.len().saturating_mul(4);
                let kv_ok = high_l1_reuse
                    || rank_free_kv_pages[best_owner] == 0
                    || rank_free_kv_pages[best_owner] >= needed_pages.saturating_add(64);
                let load_ok = rank_active_seqs[best_owner] < fair_rank_cap
                    || rank_active_seqs[best_owner] <= min_seqs.saturating_add(1);
                if load_ok && kv_ok {
                    if let Some(m) = metrics {
                        m.dp_pin_hits_total
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    best_owner
                } else {
                    // Automatic KvPark Rebalancing: migrate off overloaded/low-KV owner GPU
                    // onto the least-loaded GPU (KvPark hot_l2/L3 hydrates its KV seamlessly!).
                    if let Some(m) = metrics {
                        m.dp_rebalances_total
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    (0..dp_world)
                        .filter(|&rk| rank_free_slots[rk] > 0)
                        .min_by_key(|&rk| {
                            (
                                rank_active_seqs[rk],
                                rank_active_tokens[rk],
                                usize::MAX.saturating_sub(rank_free_kv_pages[rk]),
                            )
                        })
                        .unwrap_or(best_owner)
                }
            } else if let Some(h) = batch_prefix_key
                && let Some(&owner) = batch_prefix_owner.get(&h)
                && rank_free_slots[owner] > 0
                && rank_active_seqs[owner] < fair_rank_cap
            {
                // In-pass batch prefix affinity: coalesce concurrent copies of the same
                // cold-L1 / warm-L2/L3 document onto ONE GPU up to `fair_rank_cap`.
                owner
            } else {
                // Cold request (or coalesced owner at `fair_rank_cap`): place on least-loaded GPU.
                (0..dp_world)
                    .filter(|&rk| rank_free_slots[rk] > 0)
                    .min_by_key(|&rk| {
                        (
                            rank_active_seqs[rk],
                            rank_active_tokens[rk],
                            usize::MAX.saturating_sub(rank_free_kv_pages[rk]),
                        )
                    })
                    .unwrap_or(0)
            };
            let Some(slot) = pop_slot_for_rank(free_slots, chosen_rank, dp_world)
                .or_else(|| free_slots.pop_front())
            else {
                kv.release_blocks(&blocks);
                deferred.push_back(job);
                break;
            };
            let actual_rank = slot % dp_world;
            rank_free_slots[actual_rank] = rank_free_slots[actual_rank].saturating_sub(1);
            rank_active_seqs[actual_rank] += 1;
            rank_active_tokens[actual_rank] =
                rank_active_tokens[actual_rank].saturating_add(total_tokens);
            if let Some(h) = batch_prefix_key {
                batch_prefix_owner.insert(h, actual_rank);
            }
            slot
        } else {
            let Some(slot) = free_slots.pop_front() else {
                kv.release_blocks(&blocks);
                deferred.push_back(job);
                break;
            };
            slot
        };

        *reserved_decode_blocks += decode_blocks_needed;
        let last_tok = *job.req.prompt_tokens.first().unwrap_or(&ds41::BOS_TOKEN_ID);
        let scripted = if matches!(mode, EngineMode::Mock | EngineMode::Gb300Probe) {
            Some(build_coding_agent_chunks(
                MockScript::from_request(&job.req),
                job.req.max_output_tokens,
            ))
        } else {
            None
        };

        let init_pos = if mode == EngineMode::Gb300Full {
            0
        } else {
            job.req.prompt_tokens.len()
        };
        let seq_rng = seed_sequence_rng(job.req.seed);
        let suppression_mask =
            crate::structured::build_suppression_mask(&job.req.suppressed_tokens);
        let total_in_flight = active.len().saturating_add(ready.len());
        let is_unconstrained = suppression_mask.is_none()
            && job.pending_constraint.is_none()
            && job.req.structured_output.is_none();
        let suffix_drafter = if mode == EngineMode::Gb300Full
            && (job.req.temperature <= 1e-4 || crate::suffix_draft::sa16_enabled())
            && suppression_mask.is_none()
        {
            if total_in_flight < 16 || job.req.prediction_tokens.is_some() {
                Some(SuffixDrafter::from_prompt_with_prediction(
                    &job.req.prompt_tokens,
                    job.req.prediction_tokens.as_deref(),
                ))
            } else if total_in_flight < 256 && is_unconstrained {
                Some(SuffixDrafter::from_prompt_tail(
                    &job.req.prompt_tokens,
                    4_096,
                ))
            } else {
                None
            }
        } else {
            None
        };
        active.push(ActiveSeq {
            images: job.images,
            pos: init_pos,
            prefill_idx: 0,
            seq_slot,
            engram_hist: [pad_cid; 3],
            last_token: last_tok,
            rng_state: seq_rng,
            req: job.req,
            tx: job.tx,
            kv_blocks: blocks,
            reserved_decode_blocks: decode_blocks_needed,
            cached_tokens,
            generated: 0,
            queued_at: job.queued_at,
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: scripted,
            encoded_images: Vec::new(),
            constraint: None,
            pending_constraint: job.pending_constraint,
            suppression_mask,
            suffix_drafter,
            emitted_tail: Vec::new(),
            yoco_dec_min_win_pos: 0,
            enc_swa_clean_after_restore: true,
            cache_slide_jump: None,
            used_cache_slide: false,
            last_prefix_check_snaps: usize::MAX,
            lane_accept_ewma: 0.72,
        });
    }

    // Restore deferred jobs ahead of any unexamined ready jobs in FIFO order.
    while let Some(job) = ready.pop_front() {
        deferred.push_back(job);
    }
    *waiting = deferred;
}

fn prune_cancelled_waiting(waiting: &mut VecDeque<PendingJob>) {
    waiting.retain(|job| !job.tx.is_disconnected());
}

// A failed image encode owns the same reservations as a cancelled prefill.
fn release_prefill_resources(
    seq: &ActiveSeq,
    kv: &mut PagedKvAllocator,
    free_slots: &mut FreeSlotPool,
    reserved_decode_blocks: &mut usize,
) {
    kv.release_blocks(&seq.kv_blocks);
    *reserved_decode_blocks = reserved_decode_blocks.saturating_sub(seq.reserved_decode_blocks);
    free_slots.push_back(seq.seq_slot);
}

fn prune_cancelled_active(
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut FreeSlotPool,
    reserved_decode_blocks: &mut usize,
) {
    let mut i = 0usize;
    while i < active.len() {
        if active[i].tx.is_disconnected() {
            let cancelled = active.swap_remove(i);
            release_prefill_resources(&cancelled, kv, free_slots, reserved_decode_blocks);
        } else {
            i += 1;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "delivery mutates active rows, KV blocks, free slots, stats and metrics in one pass"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one reverse walk over the active rows retires finished sequences and delivers the rest in token order"
)]
fn deliver_step_and_retire(
    active: &mut Vec<ActiveSeq>,
    gpu_tokens: Option<&[u32]>,
    tokenizer: Option<&DeepSeekTokenizer>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut FreeSlotPool,
    reserved_decode_blocks: &mut usize,
    stats_tx: Option<&StatsBus>,
    metrics: Option<&EngineMetrics>,
) {
    let now = Instant::now();
    for i in (0..active.len()).rev() {
        let seq = &mut active[i];
        let mut finished_reason: Option<&'static str> = None;
        let mut generated_token = false;

        if let Some(ref mut chunks) = seq.scripted_chunks {
            let next_chunk = loop {
                let Some(chunk) = chunks.pop_front() else {
                    break None;
                };
                let encoded = tokenizer.and_then(|t| t.encode(&chunk).ok());
                let tid = encoded
                    .as_ref()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(100);
                if let Some(ref mask) = seq.suppression_mask {
                    let blocked = encoded.as_ref().map_or_else(
                        || !crate::structured::is_token_allowed(mask, tid),
                        |ids| {
                            ids.iter()
                                .any(|&id| !crate::structured::is_token_allowed(mask, id))
                        },
                    );
                    if blocked {
                        continue;
                    }
                }
                break Some((chunk, tid));
            };
            if let Some((chunk, tid)) = next_chunk {
                if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
                    seq.prompt_stats_sent = true;
                    let _ = seq.tx.send(StreamEvent::PromptStats {
                        prompt_tokens: seq.req.prompt_tokens.len(),
                        cached_tokens: seq.cached_tokens,
                    });
                }
                if let Some(prev) = seq.last_token_at {
                    if let Some(m) = metrics {
                        m.itl_seconds.observe(now.saturating_duration_since(prev).as_secs_f64());
                    }
                } else {
                    seq.first_token_at = Some(now);
                }
                seq.last_token_at = Some(now);
                seq.last_token = tid;
                seq.pos += 1;
                seq.generated += 1;
                generated_token = true;
                if seq
                    .tx
                    .send(StreamEvent::Token {
                        token_id: tid,
                        text_override: Some(chunk),
                    })
                    .is_err()
                {
                    finished_reason = Some("cancelled");
                }
                if seq.generated >= seq.req.max_output_tokens {
                    finished_reason = Some("length");
                }
            } else {
                finished_reason = Some("stop");
            }
        } else if let Some(toks) = gpu_tokens {
            seq.pos += 1;
            if seq.prefill_idx + 1 < seq.req.prompt_tokens.len() {
                // Still prefilling prompt tokens into KV cache
                seq.prefill_idx += 1;
            } else {
                if seq.prefill_idx < seq.req.prompt_tokens.len() {
                    seq.prefill_idx = seq.req.prompt_tokens.len();
                }
                if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
                    seq.prompt_stats_sent = true;
                    let _ = seq.tx.send(StreamEvent::PromptStats {
                        prompt_tokens: seq.req.prompt_tokens.len(),
                        cached_tokens: seq.cached_tokens,
                    });
                }
                if let Some(prev) = seq.last_token_at {
                    if let Some(m) = metrics {
                        m.itl_seconds.observe(now.saturating_duration_since(prev).as_secs_f64());
                    }
                } else {
                    seq.first_token_at = Some(now);
                }
                seq.last_token_at = Some(now);
                let next_tok = toks[i];
                seq.last_token = next_tok;
                seq.generated += 1;
                generated_token = true;

                let is_eos = !seq.req.ignore_eos && next_tok == ds41::EOS_TOKEN_ID;
                if is_eos {
                    finished_reason = Some("stop");
                } else {
                    if seq
                        .tx
                        .send(StreamEvent::Token {
                            token_id: next_tok,
                            text_override: None,
                        })
                        .is_err()
                    {
                        finished_reason = Some("cancelled");
                    }
                    if seq.generated >= seq.req.max_output_tokens {
                        finished_reason = Some("length");
                    }
                }
            }
        }

        // Decode-time KV block accounting: when a sequence will continue to a subsequent decode
        // step, ensure physical blocks cover `prompt_tokens.len() + generated`, drawing from
        // its admission reservation without silently dropping `alloc_block() == None`.
        let mut decode_oom = false;
        if generated_token && finished_reason.is_none() {
            let logical_tokens = seq.req.prompt_tokens.len().saturating_add(seq.generated);
            let needed_blocks = logical_tokens.div_ceil(KV_BLOCK_TOKENS);
            while seq.kv_blocks.len() < needed_blocks {
                if seq.reserved_decode_blocks > 0 {
                    seq.reserved_decode_blocks -= 1;
                    *reserved_decode_blocks = reserved_decode_blocks.saturating_sub(1);
                }
                if let Some(bid) = kv.alloc_block(None) {
                    seq.kv_blocks.push(bid);
                } else {
                    decode_oom = true;
                    break;
                }
            }
        }

        if decode_oom {
            let failed = active.swap_remove(i);
            kv.release_blocks(&failed.kv_blocks);
            *reserved_decode_blocks =
                reserved_decode_blocks.saturating_sub(failed.reserved_decode_blocks);
            free_slots.push_back(failed.seq_slot);
            let _ = failed
                .tx
                .send(StreamEvent::Error("KV cache pool exhausted during decode".to_string()));
        } else if let Some(reason) = finished_reason {
            let done = active.swap_remove(i);
            let fin_now = Instant::now();
            let e2e_secs = fin_now.saturating_duration_since(done.queued_at).as_secs_f64();
            let elapsed_ms = fin_now.saturating_duration_since(done.started_at).as_secs_f64() * 1000.0;
            let queue_secs = done
                .started_at
                .saturating_duration_since(done.queued_at)
                .as_secs_f64();
            let first_at = done.first_token_at.unwrap_or(fin_now);
            let prefill_secs = first_at
                .saturating_duration_since(done.started_at)
                .as_secs_f64();
            let ttft_secs = first_at
                .saturating_duration_since(done.queued_at)
                .as_secs_f64();
            let decode_secs = fin_now
                .saturating_duration_since(first_at)
                .as_secs_f64();
            if let Some(m) = metrics {
                m.record_request_finished(&RequestCompletion {
                    prompt_tokens: done.req.prompt_tokens.len(),
                    cached_tokens: done.cached_tokens,
                    output_tokens: done.generated,
                    finish_reason: reason,
                    queue_secs,
                    prefill_secs,
                    ttft_secs,
                    decode_secs,
                    e2e_secs,
                    dspark_steps: 0,
                    dspark_draft_tokens: 0,
                    dspark_accepted: 0,
                });
            }
            if let Some(tx) = stats_tx {
                tx.send(&RequestStats {
                    request_id: done.req.request_id.clone(),
                    prompt_tokens: done.req.prompt_tokens.len(),
                    cached_tokens: done.cached_tokens,
                    output_tokens: done.generated,
                    finish_reason: reason,
                    elapsed_ms,
                    dspark_steps: 0,
                    dspark_accepted: 0,
                    avg_tok_per_step: 1.0,
                    draft_ms: 0.0,
                    verify_ms: 0.0,
                    seed_ms: 0.0,
                });
            }
            kv.release_blocks(&done.kv_blocks);
            *reserved_decode_blocks =
                reserved_decode_blocks.saturating_sub(done.reserved_decode_blocks);
            free_slots.push_back(done.seq_slot);
            let _ = done.tx.send(StreamEvent::Finished {
                finish_reason: reason,
                prompt_tokens: done.req.prompt_tokens.len(),
                cached_tokens: done.cached_tokens,
                output_tokens: done.generated,
            });
        }
    }
}

fn highest_pow2_chunk(rem: usize, max_chunk: usize) -> usize {
    let cap = rem.min(max_chunk);
    if cap == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - cap.leading_zeros())
}

/// Select the next prefill chunk length:
/// - For `rem >= 64` when large-chunk prefill (`max_prefill_chunk >= 64`) is enabled, take the
///   largest multiple of 64 up to `max_prefill_chunk` (up to `2048`), minimizing cold Grace-C2C
///   expert sweeps while `forward_real_prefill_large` runs dense/attention ops in pre-warmed
///   power-of-2 strips `<= 512`.
/// - For `rem < 64` (short prompts / final tails), stay on the warm `B <= 16` CUDA-Graph path!
fn choose_prefill_chunk(rem: usize, max_prefill_chunk: usize) -> usize {
    if rem >= 64 && max_prefill_chunk >= 64 {
        rem.min(max_prefill_chunk)
    } else {
        highest_pow2_chunk(rem, max_prefill_chunk.min(16))
    }
}

/// Returns `true` iff any other active or waiting sequence shares an unprefilled prefix
/// (`>= 64` tokens, deeper than `seq_idx`'s current `prefill_idx`) with `active[seq_idx]`.
fn has_peer_shared_prefix(
    seq_idx: usize,
    active: &[ActiveSeq],
    waiting: &VecDeque<PendingJob>,
) -> bool {
    let seq = &active[seq_idx];
    let cur = seq.prefill_idx;
    let plen = seq.req.prompt_tokens.len();
    if plen < 65 || cur >= plen - 1 {
        return false;
    }
    if plen <= 256 && active.len().saturating_add(waiting.len()) > 128 {
        return false;
    }
    for (j, other) in active.iter().enumerate() {
        if j == seq_idx || other.req.cache_salt != seq.req.cache_salt {
            continue;
        }
        let lcp = seq
            .prefix()
            .shared(other.prefix())
            .min(plen - 1)
            .min(other.req.prompt_tokens.len().saturating_sub(1));
        if lcp >= 64 && lcp > cur && other.prefill_idx < lcp {
            return true;
        }
    }
    for job in waiting {
        if job.req.cache_salt != seq.req.cache_salt {
            continue;
        }
        let lcp = seq
            .prefix()
            .shared(PrefixView {
                tokens: &job.req.prompt_tokens,
                images: &job.images,
                salt: job.req.cache_salt.as_deref(),
            })
            .min(plen - 1)
            .min(job.req.prompt_tokens.len().saturating_sub(1));
        if lcp >= 64 && lcp > cur {
            return true;
        }
    }
    false
}

fn compute_shared_prefix_target(
    seq_idx: usize,
    active: &[ActiveSeq],
    waiting: &VecDeque<PendingJob>,
) -> Option<usize> {
    let seq = &active[seq_idx];
    let cur = seq.prefill_idx;
    let plen = seq.req.prompt_tokens.len();
    if plen < 65 || cur >= plen - 1 {
        return None;
    }
    if plen <= 256 && active.len().saturating_add(waiting.len()) > 128 {
        return Some(plen - 1);
    }
    let mut best_shared: Option<usize> = None;
    for (j, other) in active.iter().enumerate() {
        if j == seq_idx || other.req.cache_salt != seq.req.cache_salt {
            continue;
        }
        let lcp = seq
            .prefix()
            .shared(other.prefix())
            .min(plen - 1)
            .min(other.req.prompt_tokens.len().saturating_sub(1));
        if lcp >= 64 && lcp > cur && other.prefill_idx < lcp {
            best_shared = Some(best_shared.map_or(lcp, |prev| prev.min(lcp)));
        }
    }
    for job in waiting {
        if job.req.cache_salt != seq.req.cache_salt {
            continue;
        }
        let lcp = seq
            .prefix()
            .shared(PrefixView {
                tokens: &job.req.prompt_tokens,
                images: &job.images,
                salt: job.req.cache_salt.as_deref(),
            })
            .min(plen - 1)
            .min(job.req.prompt_tokens.len().saturating_sub(1));
        if lcp >= 64 && lcp > cur {
            best_shared = Some(best_shared.map_or(lcp, |prev| prev.min(lcp)));
        }
    }
    best_shared.or(Some(plen - 1))
}

#[expect(
    clippy::too_many_arguments,
    reason = "retirement mutates active rows, KV blocks, free slots and stats in one pass by design"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one pass publishes the verified tokens and retires/finishes the rows they belong to"
)]
fn emit_gb300_tokens_and_retire(
    active: &mut Vec<ActiveSeq>,
    idx: usize,
    emitted_tokens: &[u32],
    kv: &mut PagedKvAllocator,
    free_slots: &mut FreeSlotPool,
    reserved_decode_blocks: &mut usize,
    slot_dspark_steps: &[usize],
    slot_dspark_accepted: &[usize],
    slot_dspark_us: &[[u64; 3]],
    stats_tx: &StatsBus,
    metrics: &EngineMetrics,
    fleet_corpora: &mut FleetCorpusPool,
) {
    let now = Instant::now();
    let seq = &mut active[idx];
    if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
        seq.prompt_stats_sent = true;
        let _ = seq.tx.send(StreamEvent::PromptStats {
            prompt_tokens: seq.req.prompt_tokens.len(),
            cached_tokens: seq.cached_tokens,
        });
    }
    if !emitted_tokens.is_empty() {
        if let Some(prev) = seq.last_token_at {
            let step_dt = now.saturating_duration_since(prev).as_secs_f64();
            let per_tok_dt = step_dt / size_f64(emitted_tokens.len());
            for _ in 0..emitted_tokens.len() {
                metrics.itl_seconds.observe(per_tok_dt);
            }
        } else {
            seq.first_token_at = Some(now);
        }
        seq.last_token_at = Some(now);
    }
    let mut finished_reason: Option<&'static str> = None;
    let mut generated_any = false;
    for &next_tok in emitted_tokens {
        seq.last_token = next_tok;
        if let Some(ref mut sd) = seq.suffix_drafter {
            sd.push(next_tok);
        }
        seq.generated += 1;
        generated_any = true;
        let is_eos = !seq.req.ignore_eos && next_tok == ds41::EOS_TOKEN_ID;
        if is_eos {
            finished_reason = Some("stop");
            break;
        }
        seq.record_emitted_token(next_tok);
        if seq
            .tx
            .send(StreamEvent::Token {
                token_id: next_tok,
                text_override: None,
            })
            .is_err()
        {
            finished_reason = Some("cancelled");
            break;
        }
        if seq.generated >= seq.req.max_output_tokens {
            finished_reason = Some("length");
            break;
        }
    }

    let mut decode_oom = false;
    if generated_any && finished_reason.is_none() {
        let logical_tokens = seq.req.prompt_tokens.len().saturating_add(seq.generated);
        if !ensure_decode_kv_blocks_chunked(seq, logical_tokens, kv, reserved_decode_blocks) {
            decode_oom = true;
        }
    }

    if decode_oom {
        let failed = active.swap_remove(idx);
        kv.release_blocks(&failed.kv_blocks);
        *reserved_decode_blocks =
            reserved_decode_blocks.saturating_sub(failed.reserved_decode_blocks);
        free_slots.push_back(failed.seq_slot);
        let _ = failed
            .tx
            .send(StreamEvent::Error("KV cache pool exhausted during decode".to_string()));
    } else if let Some(reason) = finished_reason {
        let done = active.swap_remove(idx);
        if (reason == "stop" || reason == "length")
            && !done.has_logit_constraint()
            && done.req.structured_output.is_none()
            && fleet_corpus_enabled()
            && !done.emitted_tail.is_empty()
        {
            fleet_corpora.ingest(done.req.cache_salt.as_deref(), &done.emitted_tail);
        }
        let fin_now = Instant::now();
        let e2e_secs = fin_now.saturating_duration_since(done.queued_at).as_secs_f64();
        let elapsed_ms = fin_now.saturating_duration_since(done.started_at).as_secs_f64() * 1000.0;
        let queue_secs = done
            .started_at
            .saturating_duration_since(done.queued_at)
            .as_secs_f64();
        let first_at = done.first_token_at.unwrap_or(fin_now);
        let prefill_secs = first_at
            .saturating_duration_since(done.started_at)
            .as_secs_f64();
        let ttft_secs = first_at
            .saturating_duration_since(done.queued_at)
            .as_secs_f64();
        let decode_secs = fin_now
            .saturating_duration_since(first_at)
            .as_secs_f64();
        let ds_steps = slot_dspark_steps[done.seq_slot];
        let ds_acc = slot_dspark_accepted[done.seq_slot];
        let ds_draft_tokens = ds_steps * 5;
        metrics.record_request_finished(&RequestCompletion {
            prompt_tokens: done.req.prompt_tokens.len(),
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
            finish_reason: reason,
            queue_secs,
            prefill_secs,
            ttft_secs,
            decode_secs,
            e2e_secs,
            dspark_steps: ds_steps,
            dspark_draft_tokens: ds_draft_tokens,
            dspark_accepted: ds_acc,
        });
        let (avg_tok_per_step, draft_ms, verify_ms, seed_ms) = if ds_steps > 0 {
            let us = slot_dspark_us[done.seq_slot];
            let denom = size_f64(ds_steps) * 1000.0;
            (
                size_f64(ds_steps + ds_acc) / size_f64(ds_steps),
                wide_f64(us[0]) / denom,
                wide_f64(us[1]) / denom,
                wide_f64(us[2]) / denom,
            )
        } else {
            (1.0, 0.0, 0.0, 0.0)
        };
        if ds_steps > 0 {
            info!(
                request_id = %done.req.request_id,
                dspark_steps = ds_steps,
                dspark_accepted = ds_acc,
                avg_tok_per_step = format!("{avg_tok_per_step:.2}"),
                draft_ms = format!("{draft_ms:.2}"),
                verify_ms = format!("{verify_ms:.2}"),
                seed_ms = format!("{seed_ms:.2}"),
                cached_tokens = done.cached_tokens,
                "DSpark-5 speculative decode stats"
            );
        }
        stats_tx.send(&RequestStats {
            request_id: done.req.request_id.clone(),
            prompt_tokens: done.req.prompt_tokens.len(),
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
            finish_reason: reason,
            elapsed_ms,
            dspark_steps: ds_steps,
            dspark_accepted: ds_acc,
            avg_tok_per_step,
            draft_ms,
            verify_ms,
            seed_ms,
        });
        kv.release_blocks(&done.kv_blocks);
        *reserved_decode_blocks =
            reserved_decode_blocks.saturating_sub(done.reserved_decode_blocks);
        free_slots.push_back(done.seq_slot);
        let _ = done.tx.send(StreamEvent::Finished {
            finish_reason: reason,
            prompt_tokens: done.req.prompt_tokens.len(),
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn available_output_tokens_is_the_only_output_limit() {
        // The whole native window is available to a prompt-less request: no magic default cap.
        assert_eq!(
            available_output_tokens(EngineMode::Gb300Full, 0),
            GB300_ACTUAL_MAX_CONTEXT_TOKENS
        );
        assert_eq!(
            available_output_tokens(EngineMode::Gb300Probe, 1_048_576 - 131_072),
            131_072
        );
        // A prompt that fills (or somehow exceeds) the window leaves nothing and saturates to 0.
        assert_eq!(available_output_tokens(EngineMode::Gb300Full, 1_048_576), 0);
        assert_eq!(available_output_tokens(EngineMode::Gb300Full, 1_048_577), 0);
        // Mock allocates no KV buffers; its scripted completion is bounted by the script.
        assert_eq!(available_output_tokens(EngineMode::Mock, 999_999), usize::MAX);
    }

    #[test]
    fn effective_cached_tokens_is_zero_for_gb300_full_and_matches_in_mock() {
        assert_eq!(effective_cached_tokens(EngineMode::Gb300Full, 64), 0);
        assert_eq!(effective_cached_tokens(EngineMode::Mock, 64), 64);

        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 1, None)
            .expect("spawn mock engine");
        let shared_prompt: Vec<u32> = (10..50).collect(); // 40 tokens -> 2 full blocks (32 tokens)

        let rx1 = engine
            .submit(GenerationRequest {
                request_id: "r1".into(),
                prompt_tokens: shared_prompt.clone(),
                max_output_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
            })
            .unwrap();
        let mut cached1 = None;
        while let Ok(ev) = rx1.recv() {
            if let StreamEvent::Finished { cached_tokens, .. } = ev {
                cached1 = Some(cached_tokens);
            }
        }
        assert_eq!(cached1, Some(0));

        let rx2 = engine
            .submit(GenerationRequest {
                request_id: "r2".into(),
                prompt_tokens: shared_prompt,
                max_output_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
            })
            .unwrap();
        let mut cached2 = None;
        while let Ok(ev) = rx2.recv() {
            if let StreamEvent::Finished { cached_tokens, .. } = ev {
                cached2 = Some(cached_tokens);
            }
        }
        assert_eq!(cached2, Some(32));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end cancellation and KV reclamation test constructs three GenerationRequest literals"
    )]
    fn scheduler_prunes_cancelled_waiting_and_active_reclaiming_slots_and_kv() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots = FreeSlotPool::empty(); // saturated (0 free slots)
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut reserved_decode_blocks = 1usize;

        // Active sequence currently in prefill (prefill_idx=0 of 4 prompt tokens) holding slot 0 and 2 KV blocks.
        let b0 = kv.alloc_block(None).unwrap();
        let b1 = kv.alloc_block(None).unwrap();
        assert_eq!(kv.free_blocks(), 6);
        let (active_tx, active_rx) = flume::unbounded();
        let mut active = vec![ActiveSeq {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "active-prefill".into(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_output_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
            },
            tx: active_tx,
            kv_blocks: vec![b0, b1],
            reserved_decode_blocks: 1,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 0,
            engram_hist: [2; 3],
            pos: 0,
            generated: 0,
            last_token: 1,
            rng_state: 0,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),

            constraint: None,
            pending_constraint: None,
            suppression_mask: None,
            suffix_drafter: None,
            emitted_tail: Vec::new(),
            yoco_dec_min_win_pos: 0,
            enc_swa_clean_after_restore: true,
            cache_slide_jump: None,
            used_cache_slide: false,
            last_prefix_check_snaps: usize::MAX,
            lane_accept_ewma: 0.72,
        }];

        // Queue two waiting requests while batch is saturated; drop the first waiting receiver.
        let (wait_drop_tx, wait_drop_rx) = flume::unbounded();
        let (wait_live_tx, _wait_live_rx) = flume::unbounded();
        waiting.push_back(PendingJob {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "wait-dropped".into(),
                prompt_tokens: vec![10; 32],
                max_output_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
            },
            tx: wait_drop_tx,
            queued_at: Instant::now(),
            pending_constraint: None,
        });
        waiting.push_back(PendingJob {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "wait-live".into(),
                prompt_tokens: vec![20; 16],
                max_output_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
            },
            tx: wait_live_tx,
            queued_at: Instant::now(),
            pending_constraint: None,
        });

        drop(wait_drop_rx);
        prune_cancelled_waiting(&mut waiting);
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "wait-live");

        // Now drop the active prefilling request and verify slot + KV blocks + reservations are reclaimed immediately.
        drop(active_rx);
        prune_cancelled_active(
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
        );
        assert!(active.is_empty());
        assert_eq!(free_slots.iter().collect::<Vec<_>>(), vec![0]);
        assert_eq!(kv.free_blocks(), 8);
        assert_eq!(reserved_decode_blocks, 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "two-sequence retirement test builds both ActiveSeq fixtures inline"
    )]
    fn deliver_step_and_retire_preserves_token_index_when_first_row_finishes() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots = FreeSlotPool::empty();
        let mut reserved_decode_blocks = 0usize;
        let (tx_a, rx_a) = flume::unbounded();
        let (tx_b, rx_b) = flume::unbounded();
        let ba = kv.alloc_block(None).unwrap();
        let bb = kv.alloc_block(None).unwrap();

        let mut active = vec![
            ActiveSeq {
                images: Vec::new(),
                req: GenerationRequest {
                    request_id: "A".into(),
                    prompt_tokens: vec![10],
                    max_output_tokens: 1, // finishes on this step!
                    temperature: 0.0,
                    top_p: 1.0,
                seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
                },
                tx: tx_a,
                kv_blocks: vec![ba],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 0,
                prefill_idx: 0,
                engram_hist: [2; 3],
                pos: 0,
                generated: 0,
                last_token: 10,
            rng_state: 0,
                queued_at: Instant::now(),
                started_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                prompt_stats_sent: false,
                scripted_chunks: None,
            encoded_images: Vec::new(),

            constraint: None,
            pending_constraint: None,
            suppression_mask: None,
            suffix_drafter: None,
            emitted_tail: Vec::new(),
            yoco_dec_min_win_pos: 0,
            enc_swa_clean_after_restore: true,
            cache_slide_jump: None,
            used_cache_slide: false,
            last_prefix_check_snaps: usize::MAX,
            lane_accept_ewma: 0.72,
            },
            ActiveSeq {
                images: Vec::new(),
                req: GenerationRequest {
                    request_id: "B".into(),
                    prompt_tokens: vec![20],
                    max_output_tokens: 2, // continues after this step
                    temperature: 0.0,
                    top_p: 1.0,
                seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
                },
                tx: tx_b,
                kv_blocks: vec![bb],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 1,
                prefill_idx: 0,
                engram_hist: [2; 3],
                pos: 0,
                generated: 0,
                last_token: 20,
            rng_state: 0,
                queued_at: Instant::now(),
                started_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                prompt_stats_sent: false,
                scripted_chunks: None,
            encoded_images: Vec::new(),

            constraint: None,
            pending_constraint: None,
            suppression_mask: None,
            suffix_drafter: None,
            emitted_tail: Vec::new(),
            yoco_dec_min_win_pos: 0,
            enc_swa_clean_after_restore: true,
            cache_slide_jump: None,
            used_cache_slide: false,
            last_prefix_check_snaps: usize::MAX,
            lane_accept_ewma: 0.72,
            },
        ];

        // Distinct sampled tokens: row 0 (A) -> 111, row 1 (B) -> 222.
        deliver_step_and_retire(
            &mut active,
            Some(&[111, 222]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );

        match rx_a.try_recv().unwrap() {
            StreamEvent::Token { token_id, .. } => assert_eq!(token_id, 111),
            other => panic!("expected token 111 for A, got {other:?}"),
        }
        assert!(matches!(rx_a.try_recv().unwrap(), StreamEvent::Finished { .. }));

        match rx_b.try_recv().unwrap() {
            StreamEvent::Token { token_id, .. } => {
                assert_eq!(token_id, 222, "B must receive its own token 222, not A's token 111");
            }
            other => panic!("expected token 222 for B, got {other:?}"),
        }
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B");
        assert_eq!(active[0].last_token, 222);
        assert_eq!(free_slots.iter().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn admission_bounds_enforce_1m_and_overflow_for_real_engines_and_preserve_mock() {
        for mode in [EngineMode::Gb300Full, EngineMode::Gb300Probe] {
            assert_eq!(actual_max_context_tokens(mode), Some(1_048_576));
            // Real coding-agent workload (11,272 prompt + 131,072 output = 142,344) and 500k+/1M boundaries allowed
            assert!(validate_admission_bounds(mode, 11_272, 131_072).is_ok());
            assert!(validate_admission_bounds(mode, 500_000, 131_072).is_ok());
            assert!(validate_admission_bounds(mode, 1_048_575, 0).is_ok());
            assert!(validate_admission_bounds(mode, 1_048_576, 0).is_ok());
            assert!(validate_admission_bounds(mode, 524_288, 524_288).is_ok());

            let err_over = validate_admission_bounds(mode, 1_048_577, 0).unwrap_err();
            assert!(err_over.contains("1048576"));

            let err_gen = validate_admission_bounds(mode, 524_289, 524_288).unwrap_err();
            assert!(err_gen.contains("1048577"));

            let err_ovf = validate_admission_bounds(mode, 16, usize::MAX).unwrap_err();
            assert!(err_ovf.contains("overflow"));
        }

        // Mock mode preserves unconstrained admission bounds (no GPU KV buffers).
        assert_eq!(actual_max_context_tokens(EngineMode::Mock), None);
        assert!(validate_admission_bounds(EngineMode::Mock, 2_000_000, 4_096).is_ok());
        assert!(validate_admission_bounds(EngineMode::Mock, 16, usize::MAX).is_ok());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "the test drives one whole allocator-exhaustion scenario in order, mirroring the SchedulerLane.tla transition seqence"
    )]
    fn allocator_exhaustion_defers_rejects_impossible_and_reclaims_decode_blocks() {
        // Pool with 4 blocks (64 tokens total), batch capacity 2.
        let mut kv = PagedKvAllocator::new(4);
        let mut free_slots = FreeSlotPool::new(2, 1);
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let make_job = |id: &str, prompt_len: usize, max_out: usize| {
            let (tx, rx) = flume::unbounded();
            (
                PendingJob {
                    images: Vec::new(),
                    req: GenerationRequest {
                        request_id: id.to_string(),
                        prompt_tokens: vec![7; prompt_len],
                        max_output_tokens: max_out,
                        temperature: 0.0,
                        top_p: 1.0,
                seed: None,
                        ignore_eos: true,
                        has_tools: false,
                        thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
                    },
                    tx,
                    queued_at: Instant::now(),
                    pending_constraint: None,
                },
                rx,
            )
        };

        // 1. Impossible request (needs 5 blocks > 4-block pool) must be rejected immediately
        // without deadlocking the queue.
        let (job_too_big, rx_too_big) = make_job("too-big", 65, 1);
        // 2. Request A: prompt=16 (1 block) + max_out=32 (2 decode blocks reserved) = 3 blocks total.
        let (job_a, rx_a) = make_job("A", 16, 32);
        // 3. Request B: prompt=16 (1 block) + max_out=16 (1 decode block reserved) = 2 blocks total.
        // Together A+B need 5 blocks > 4, so B must be deferred (not admitted with missing blocks!).
        let (job_b, rx_b) = make_job("B", 16, 16);

        waiting.push_back(job_too_big);
        waiting.push_back(job_a);
        waiting.push_back(job_b);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Full,
            2,
        );

        // too-big rejected immediately; A admitted (1 prompt block allocated, 2 reserved); B deferred.
        assert!(matches!(rx_too_big.try_recv().unwrap(), StreamEvent::Error(_)));
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "A");
        assert_eq!(active[0].kv_blocks.len(), 1);
        assert_eq!(active[0].reserved_decode_blocks, 2);
        assert_eq!(reserved_decode_blocks, 2);
        assert_eq!(kv.free_blocks(), 3); // 1 allocated to A, 3 still free (2 reserved for A)
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "B");
        assert!(rx_b.try_recv().is_err(), "B must remain deferred, not errored");

        // Advance A through its 16-token prefill into decode step 1 (prompt_len=16 + generated=1 = 17 tokens -> 2 blocks).
        active[0].prefill_idx = 15;
        deliver_step_and_retire(
            &mut active,
            Some(&[42]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );
        assert!(matches!(rx_a.try_recv().unwrap(), StreamEvent::Token { token_id: 42, .. }));
        assert_eq!(active[0].kv_blocks.len(), 2, "decode step crossing block boundary allocates 2nd block");
        assert_eq!(active[0].reserved_decode_blocks, 1);
        assert_eq!(reserved_decode_blocks, 1);
        assert_eq!(kv.free_blocks(), 2);

        // Cancel A mid-decode: verify all allocated blocks, unused reservations, and slot reclaim,
        // allowing deferred B to be admitted cleanly.
        drop(rx_a);
        prune_cancelled_active(
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
        );
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 4);
        assert_eq!(reserved_decode_blocks, 0);
        assert_eq!(free_slots.len(), 2);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Full,
            2,
        );
        assert!(waiting.is_empty());
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B");
        assert_eq!(active[0].kv_blocks.len(), 1);
        assert_eq!(active[0].reserved_decode_blocks, 1);
        assert_eq!(reserved_decode_blocks, 1);

        // Finish B early (EOS) and verify full reclaim.
        active[0].req.ignore_eos = false;
        active[0].prefill_idx = 15;
        deliver_step_and_retire(
            &mut active,
            Some(&[ds41::EOS_TOKEN_ID]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );
        assert!(matches!(rx_b.try_recv().unwrap(), StreamEvent::Finished { finish_reason: "stop", .. }));
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 4);
        assert_eq!(reserved_decode_blocks, 0);
        assert_eq!(free_slots.len(), 2);
    }

    #[test]
    fn decode_pool_exhaustion_emits_error_and_reclaims_instead_of_skipping_block() {
        // Pool with 1 block total; active seq holds that 1 block without decode reservation.
        let mut kv = PagedKvAllocator::new(1);
        let mut free_slots = FreeSlotPool::empty();
        let mut reserved_decode_blocks = 0usize;
        let b0 = kv.alloc_block(None).unwrap();
        assert_eq!(kv.free_blocks(), 0);

        let (tx, rx) = flume::unbounded();
        let mut active = vec![ActiveSeq {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "oom-decode".into(),
                prompt_tokens: vec![5; 16],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
            },
            tx,
            kv_blocks: vec![b0],
            reserved_decode_blocks: 0,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 15,
            engram_hist: [2; 3],
            pos: 15,
            generated: 0,
            last_token: 5,
            rng_state: 0,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),

            constraint: None,
            pending_constraint: None,
            suppression_mask: None,
            suffix_drafter: None,
            emitted_tail: Vec::new(),
            yoco_dec_min_win_pos: 0,
            enc_swa_clean_after_restore: true,
            cache_slide_jump: None,
            used_cache_slide: false,
            last_prefix_check_snaps: usize::MAX,
            lane_accept_ewma: 0.72,
        }];

        deliver_step_and_retire(
            &mut active,
            Some(&[99]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );

        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Token { token_id: 99, .. }));
        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Error(_)));
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 1);
        assert_eq!(free_slots.iter().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn zero_output_8192_probe_completes_without_scheduling_or_failing_live_peer() {
        let mut kv = PagedKvAllocator::new(600);
        let mut free_slots = FreeSlotPool::new(2, 1);
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let (tx_zero, rx_zero) = flume::unbounded();
        let (tx_peer, _rx_peer) = flume::unbounded();
        waiting.push_back(PendingJob {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "probe-8192-zero".into(),
                prompt_tokens: vec![3; 8_192],
                max_output_tokens: 0,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
            },
            tx: tx_zero,
            queued_at: Instant::now(),
            pending_constraint: None,
        });
        waiting.push_back(PendingJob {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "live-peer".into(),
                prompt_tokens: vec![4; 32],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
            },
            tx: tx_peer,
            queued_at: Instant::now(),
            pending_constraint: None,
        });

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Probe,
            2,
        );

        assert!(matches!(
            rx_zero.try_recv().unwrap(),
            StreamEvent::Finished {
                finish_reason: "length",
                prompt_tokens: 8_192,
                output_tokens: 0,
                ..
            }
        ));
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "live-peer");
        assert!(active[0].pos < GB300_ACTUAL_MAX_CONTEXT_TOKENS);
    }

    #[test]
    fn deferred_queue_head_does_not_block_impossible_rejection_or_smaller_fitting_job() {
        // Pool with 4 blocks (64 tokens), batch capacity 3.
        let mut kv = PagedKvAllocator::new(4);
        let mut free_slots = FreeSlotPool::new(3, 1);
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let make_job = |id: &str, prompt_len: usize, max_out: usize| {
            let (tx, rx) = flume::unbounded();
            (
                PendingJob {
                    images: Vec::new(),
                    req: GenerationRequest {
                        request_id: id.to_string(),
                        prompt_tokens: vec![9; prompt_len],
                        max_output_tokens: max_out,
                        temperature: 0.0,
                        top_p: 1.0,
                seed: None,
                        ignore_eos: true,
                        has_tools: false,
                        thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
                    },
                    tx,
                    queued_at: Instant::now(),
                    pending_constraint: None,
                },
                rx,
            )
        };

        // A holds 2 blocks (1 prompt + 1 decode), leaving 2 blocks free.
        let (job_a, _rx_a) = make_job("A", 16, 16);
        // B needs 3 blocks -> must be deferred (2 free < 3).
        let (job_b, rx_b) = make_job("B-deferred", 16, 32);
        // C needs 5 blocks (> 4 pool total) -> must be rejected immediately despite B ahead of it.
        let (job_c, rx_c) = make_job("C-impossible", 65, 1);
        // D needs 2 blocks -> fits in remaining 2 free blocks despite B deferred ahead of it!
        let (job_d, _rx_d) = make_job("D-small", 16, 16);

        waiting.push_back(job_a);
        waiting.push_back(job_b);
        waiting.push_back(job_c);
        waiting.push_back(job_d);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            3,
            EngineMode::Gb300Full,
            2,
        );

        assert!(matches!(rx_c.try_recv().unwrap(), StreamEvent::Error(_)));
        assert!(rx_b.try_recv().is_err(), "B must remain deferred");
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "B-deferred");
        let active_ids: Vec<&str> = active.iter().map(|s| s.req.request_id.as_str()).collect();
        assert_eq!(active_ids, vec!["A", "D-small"]);
    }

    #[test]
    fn mock_submit_completes_with_usize_max_output_budget() {
        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 1, None)
            .expect("spawn mock engine");
        let rx = engine
            .submit(GenerationRequest {
                request_id: "mock-max".into(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_output_tokens: usize::MAX,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
            })
            .expect("mock submit must accept usize::MAX");

        let mut finished = false;
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Error(e) => panic!("mock must not error on usize::MAX: {e}"),
                StreamEvent::Finished { output_tokens, .. } => {
                    assert!(output_tokens > 0 && output_tokens <= 64);
                    finished = true;
                }
                StreamEvent::PromptStats { .. } | StreamEvent::Token { .. } => {}
            }
        }
        assert!(finished);
    }

    #[test]
    fn highest_pow2_chunk_supports_large_prefill_and_small_decode() {
        assert_eq!(highest_pow2_chunk(0, 512), 0);
        assert_eq!(highest_pow2_chunk(1, 512), 1);
        assert_eq!(highest_pow2_chunk(15, 512), 8);
        assert_eq!(highest_pow2_chunk(16, 512), 16);
        assert_eq!(highest_pow2_chunk(31, 512), 16);
        assert_eq!(highest_pow2_chunk(32, 512), 32);
        assert_eq!(highest_pow2_chunk(255, 512), 128);
        assert_eq!(highest_pow2_chunk(256, 512), 256);
        assert_eq!(highest_pow2_chunk(511, 512), 256);
        assert_eq!(highest_pow2_chunk(512, 512), 512);
        assert_eq!(highest_pow2_chunk(15667, 512), 512);
        assert_eq!(highest_pow2_chunk(15667, 16), 16);

        assert_eq!(choose_prefill_chunk(58, 2048), 16);
        assert_eq!(choose_prefill_chunk(63, 2048), 16);
        assert_eq!(choose_prefill_chunk(64, 2048), 64);
        assert_eq!(choose_prefill_chunk(1751, 2048), 1751);
        assert_eq!(choose_prefill_chunk(3799, 2048), 2048);
        assert_eq!(choose_prefill_chunk(63200, 2048), 2048);
        assert_eq!(choose_prefill_chunk(3799, 4096), 3799);
        assert_eq!(choose_prefill_chunk(63200, 4096), 4096);
        assert_eq!(choose_prefill_chunk(63200, 8192), 8192);
        assert_eq!(choose_prefill_chunk(15667, 8192), 8192);
        assert_eq!(choose_prefill_chunk(3799, 16), 16);
    }

    #[test]
    fn everystate_conform_expert_hot_swap_trace() {
        use std::io::Write as _;

        // Verify the exact pointer-patch-before-DMA + lazy spare UVA packing + commit protocol
        // against `specs/ExpertHotSwap.tla` via `everystate conform`.
        let trace = vec![
            r#"{"state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"ToggleWarmup","state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":true,"evictUnbackedBug":false}}"#,
            r#"{"action":"ToggleWarmup","state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"StartAsyncSwap","state":{"hbmOwner":[1,2],"hbmSlotState":["dma_writing","clean"],"gpuPtrLoc":["uva","hbm","uva","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,false,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[3,1],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"CommitAsyncSwap","state":{"hbmOwner":[3,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["uva","hbm","hbm","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,true,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"StartAsyncSwap","state":{"hbmOwner":[3,2],"hbmSlotState":["dma_writing","clean"],"gpuPtrLoc":["uva","hbm","uva","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,false,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[4,1],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"CommitAsyncSwap","state":{"hbmOwner":[4,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["uva","hbm","uva","hbm"],"gpuPtrSlot":[3,2,1,1],"hbmMask":[false,true,false,true],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ExpertHotSwap.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ExpertHotSwap.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-expert-hot-swap-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn everystate_conform_idle_warmup_trace() {
        use std::io::Write as _;

        // Verify post-boot deferred warmup + immediate incoming-request preemption + slot-0 reset
        // against `specs/IdleWarmup.tla` via `everystate conform`.
        let trace = vec![
            r#"{"state":{"warmupRemaining":3,"reqsSubmitted":0,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"StartWarmupTask","state":{"warmupRemaining":3,"reqsSubmitted":0,"waitingReqs":0,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"SubmitRequest","state":{"warmupRemaining":3,"reqsSubmitted":1,"waitingReqs":1,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"FinishWarmupTask","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":1,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"AdmitAndStepRequest","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":1,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"CompleteRequest","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"StartWarmupTask","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"FinishWarmupTask","state":{"warmupRemaining":1,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/IdleWarmup.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/IdleWarmup.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-idle-warmup-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn deferred_token_delivery_preserves_order_and_metrics() {
        let metrics = EngineMetrics::new();
        let (tx, rx) = flume::unbounded();
        let mut pending = vec![
            DeferredTokenSend {
                tx: tx.clone(),
                token_id: 101,
                itl_s: None,
            },
            DeferredTokenSend {
                tx,
                token_id: 202,
                itl_s: Some(0.002),
            },
        ];
        flush_deferred_sends(&mut pending, &metrics);
        assert_eq!(pending.len(), 0);
        match rx.try_recv().unwrap() {
            StreamEvent::Token { token_id: 101, .. } => {}
            other => panic!("expected token 101, got {other:?}"),
        }
        match rx.try_recv().unwrap() {
            StreamEvent::Token { token_id: 202, .. } => {}
            other => panic!("expected token 202, got {other:?}"),
        }
    }

    #[test]
    fn pld_greedy_verification_is_bit_exact_with_plain_greedy_decode() {
        // Deterministic oracle target model f(prefix) -> next greedy token.
        // Deliberately includes repeated code/JSON spans (high PLD acceptance),
        // partial-match edits (mid-draft rejection), and EOS termination.
        let target_stream: Vec<u32> = vec![
            10, 20, 30, 40, 50, 60, 70, 80, // initial span
            10, 20, 30, 40, 50, 60, 70, 80, // exact repeat (5/5 accept!)
            10, 20, 30, 40, 50, 99, 71, 81, // edited span (mismatch at 99!)
            20, 30, 40, 50, 60, ds41::EOS_TOKEN_ID, 999, // stops cleanly at EOS
        ];
        let prompt = vec![1, 2, 3, 4, 10, 20, 30, 40, 50, 60, 70, 80];
        let max_output = 64usize;

        // 1. Plain greedy decode reference.
        let mut plain_out = Vec::new();
        for &tok in &target_stream {
            plain_out.push(tok);
            if tok == ds41::EOS_TOKEN_ID || plain_out.len() >= max_output {
                break;
            }
        }

        // 2. PLD-accelerated greedy decode using SuffixDrafter + verify_greedy_draft_tokens.
        let mut sd = SuffixDrafter::from_prompt(&prompt);
        let mut pld_out = Vec::new();
        let mut cursor = 0usize;
        let mut pld_hits = 0usize;
        let mut pld_accepted_total = 0usize;
        while cursor < target_stream.len() && pld_out.len() < max_output {
            let max_emit = max_output - pld_out.len();
            let draft_match = sd.lookup(5);
            let (draft_slice, k) = match draft_match {
                Some(m) if max_emit >= 2 => {
                    pld_hits += 1;
                    let k = m.len.min(max_emit - 1);
                    (m.draft, k)
                }
                _ => ([0u32; crate::dspark_control::DSPARK_MAX_K], 0),
            };
            // Target model evaluates [tok_cur, draft[0..k]] and produces argmax at each position:
            // position 0 always matches `target_stream[cursor]`; position i+1 matches
            // `target_stream[cursor + i + 1]` iff all prior drafts `0..=i` matched!
            let mut target_preds = Vec::with_capacity(k + 1);
            target_preds.push(target_stream[cursor]);
            let mut prefix_ok = true;
            for i in 0..k {
                if prefix_ok && target_stream[cursor + i] == draft_slice[i] {
                    if cursor + i + 1 < target_stream.len() {
                        target_preds.push(target_stream[cursor + i + 1]);
                    } else {
                        target_preds.push(ds41::EOS_TOKEN_ID);
                    }
                } else {
                    prefix_ok = false;
                    // Divergent draft suffix can produce any garbage token; verifier MUST ignore it!
                    target_preds.push(777_777);
                }
            }
            let (emitted, n_acc) = verify_greedy_draft_tokens(
                &target_preds,
                &draft_slice[..k],
                max_emit,
                EosPolicy::StopOnEos,
            );
            pld_accepted_total += n_acc;
            let hit_eos = emitted.last() == Some(&ds41::EOS_TOKEN_ID);
            for &tok in &emitted {
                sd.push(tok);
                pld_out.push(tok);
            }
            cursor += emitted.len();
            if hit_eos {
                break;
            }
        }

        assert!(pld_hits > 0, "PLD must trigger on repeated spans");
        assert!(
            pld_accepted_total > 0,
            "PLD must accept repeated continuation tokens"
        );
        assert_eq!(
            pld_out, plain_out,
            "PLD greedy decode must be 100% bit-exact identical to plain greedy decode"
        );
    }

    #[test]
    fn dspark_sync_preserved_across_pld_to_dspark_transitions() {
        use crate::model::update_dspark_sync_after_step;

        // Synced slot stays synced across B=1 PLD (vlen=2,3,4,6), B=2..8 PLD,
        // and plain decode up to the batch_size_overlaps_dspark_seed cap (1..=1024),
        // so switching back to DSpark never sees stale KV.
        let mut synced = true;
        for b in [1usize, 2, 3, 4, 6, 8, 12, 15, 16, 64, 256, 1024] {
            let prev = if synced {
                DsparkAvailability::Ready
            } else {
                DsparkAvailability::Unavailable
            };
            synced = update_dspark_sync_after_step(prev, b);
            assert!(
                synced,
                "synced slot must remain synced after overlapped seed at b={b}"
            );
        }

        // Batch > 1024 (no overlapped Layer-39 seed) MUST clear sync so DSpark never reads stale KV.
        assert!(
            !update_dspark_sync_after_step(DsparkAvailability::Ready, 1025),
            "batch > 1024 without overlapped seed must invalidate slot_dspark_synced"
        );

        // Unsynced slot running PLD must NEVER falsely become synced.
        assert!(
            !update_dspark_sync_after_step(DsparkAvailability::Unavailable, 6),
            "unsynced slot must stay unsynced after a PLD step"
        );
    }

    #[test]
    fn dspark_k0_plain_fallback_priming_and_reengagement() {
        use crate::dspark_control::{B1DraftChoice, DsparkController, DsparkSamplingMode};

        let mut ctrl = DsparkController::new();
        let mut win = DsparkSlotWindowState::new();
        let mut pos = 512usize;
        // Cold prefill seeded the trailing 256-slot ring.
        win.on_prefill_chunk(512, 512);
        assert!(win.is_decode_ready(pos));
        assert_eq!(win.seeded_len(), crate::model::WINDOW_RING_CAP);

        // Drive acceptance to 0 with expensive speculative cost so controller picks Plain (k = 0).
        ctrl.observe_plain_step(2_000);
        for _ in 0..16 {
            ctrl.observe_dspark_step(5, 0, [0.05; crate::dspark_control::DSPARK_MAX_K], 5_000);
        }

        let mut saw_plain = false;
        let mut saw_reengaged_dspark = false;
        for _ in 0..200 {
            let avail = if win.is_decode_ready(pos) {
                DsparkAvailability::Ready
            } else {
                DsparkAvailability::Unavailable
            };
            assert_eq!(
                avail,
                DsparkAvailability::Ready,
                "k=0 plain fallback must preserve DSpark KV sync at pos={pos}"
            );
            match ctrl.choose_b1_strategy(DsparkSamplingMode::Greedy, 5, None, avail) {
                B1DraftChoice::Plain => {
                    saw_plain = true;
                    // Plain B=1 step still overlaps Layer-39 DSpark KV seeding on aux_stream.
                    win.on_decode_step(1, 1, DsparkAvailability::Ready);
                    pos += 1;
                    ctrl.observe_plain_step(2_000);
                }
                B1DraftChoice::Dspark { k } => {
                    if saw_plain {
                        saw_reengaged_dspark = true;
                        // High-acceptance regime resumes: verify full sync & ring coverage.
                        win.on_decode_step(k + 1, k + 1, DsparkAvailability::Ready);
                        pos += k + 1;
                        ctrl.observe_dspark_step(k, k, [0.95; crate::dspark_control::DSPARK_MAX_K], 3_000);
                        break;
                    }
                    win.on_decode_step(k + 1, 1, DsparkAvailability::Ready);
                    pos += 1;
                    ctrl.observe_dspark_step(k, 0, [0.05; crate::dspark_control::DSPARK_MAX_K], 5_000);
                }
                B1DraftChoice::Pld { .. } => unreachable!("no PLD hint passed"),
            }
        }
        assert!(saw_plain, "controller must fall back to k=0 Plain during 0-acceptance stretch");
        assert!(
            saw_reengaged_dspark,
            "controller must re-engage DSpark after k=0 plain fallback with unbroken KV sync"
        );
        assert!(win.is_decode_ready(pos));
        assert_eq!(win.seeded_len(), crate::model::WINDOW_RING_CAP);
    }

    #[test]
    fn dspark_window_flush_across_resumed_prefill_and_dynamic_prefix_save() {
        // 1. Dynamic shared_target arriving mid-prefill: [0..512) unseeded, then [512..600) seeded.
        //    Only 88 trailing tokens are valid in dsp.window_kv, so saving a 256-slot tail-ring
        //    mtp_window_kv snapshot at 600 MUST be refused!
        let mut win = DsparkSlotWindowState::new();
        let s0 = prefill_chunk_dspark_seeded_tail(0, 512, 2000, false, None, 40, true, true, 512, false);
        assert_eq!(s0, 0);
        win.on_prefill_chunk(512, s0);
        assert_eq!(win.seeded_len(), 0);
        let s1 = prefill_chunk_dspark_seeded_tail(
            512,
            88,
            2000,
            false,
            Some(600),
            40,
            true,
            true,
            512,
            false,
        );
        assert_eq!(s1, 88);
        win.on_prefill_chunk(88, s1);
        assert_eq!(win.seeded_len(), 88);
        assert!(
            !win.can_save_tail_snapshot(600),
            "must NOT save stale mtp_window_kv when only 88 trailing tokens were seeded"
        );
        assert!(!win.can_capture_window_block(600));

        // 2. Partial-prefix WindowBlock restore (128 tokens valid) -> resumed prefill -> prefix save.
        win.reset();
        win.on_prefix_restore(128);
        assert!(win.is_decode_ready(1024));
        assert!(
            !win.can_save_tail_snapshot(1024),
            "128-token WindowBlock restore cannot immediately save a 192-slot tail snapshot"
        );
        // Resume prefill with 32 seeded tokens -> 160 contiguous (still < WINDOW_RING_CAP = 192).
        win.on_prefill_chunk(32, 32);
        assert_eq!(win.seeded_len(), 160);
        assert!(win.can_capture_window_block(1056));
        assert!(!win.can_save_tail_snapshot(1056));
        // Resume prefill with 32 more seeded tokens -> 192 contiguous (full tail ring valid!).
        win.on_prefill_chunk(32, 32);
        assert_eq!(win.seeded_len(), 192);
        assert!(win.can_save_tail_snapshot(1088));

        // 3. Unseeded intermediate chunk after restore resets contiguous tail coverage to 0.
        win.on_prefill_chunk(512, 0);
        assert_eq!(win.seeded_len(), 0);
        assert!(!win.is_decode_ready(1600));
        assert!(!win.can_save_tail_snapshot(1600));

        // 4. Batch > 1024 decode invalidates sync; batch <= 1024 keeps sync.
        win.on_prefix_restore(crate::model::WINDOW_RING_CAP);
        win.on_decode_step(1024, 1, DsparkAvailability::Ready);
        assert!(win.is_decode_ready(1601));
        win.on_decode_step(1025, 1, DsparkAvailability::Ready);
        assert!(!win.is_decode_ready(1602));
    }

    #[test]
    fn mixed_constrained_and_unconstrained_decode_plan_partitioning() {
        use DecodeConstraintMode::{Constrained, Unconstrained};
        use DsparkAvailability::{Ready, Unavailable};
        use PldDecodeState::{GreedyMatch, GreedyNoMatch, NonGreedy};
        let mk = |active_idx, seq_slot, constraint_mode, dspark_sync, pld_state| DecodeCandidate {
            active_idx,
            seq_slot,
            constraint_mode,
            bounds_ok: true,
            can_ride_vlen1: false,
            dspark_sync,
            pld_state,
        };

        // 1. Mixed 1 unconstrained + 1 constrained with synced DSpark -> B=1 DSpark + same-turn mask.
        let plan = plan_decode_batch(
            &[
                mk(0, 10, Constrained, Ready, GreedyNoMatch),
                mk(1, 20, Unconstrained, Ready, NonGreedy),
            ],
            16,
            Ready,
        );
        assert_eq!(
            plan.speculative_mode,
            Some(UnconstrainedSpecMode::SingleStream),
            "unconstrained peer must dispatch to B=1 DSpark even with a constrained peer"
        );
        assert_eq!(plan.speculative_indices, vec![1], "only unconstrained idx runs DSpark");
        assert_eq!(plan.plain_slots, vec![10], "constrained slot runs in the same turn");

        // 2. Mixed 3 unconstrained + 2 constrained with PLD-only -> Batched PLD + masked decode.
        let plan_pld = plan_decode_batch(
            &[
                mk(0, 1, Unconstrained, Unavailable, GreedyMatch),
                mk(1, 2, Constrained, Unavailable, GreedyNoMatch),
                mk(2, 3, Unconstrained, Unavailable, GreedyNoMatch),
                mk(3, 4, Constrained, Unavailable, NonGreedy),
                mk(4, 5, Unconstrained, Unavailable, GreedyNoMatch),
            ],
            16,
            Unavailable,
        );
        assert_eq!(
            plan_pld.speculative_mode,
            Some(UnconstrainedSpecMode::Batched),
            "3 greedy unconstrained peers with a PLD hit must dispatch to Batched PLD"
        );
        assert_eq!(plan_pld.speculative_indices, vec![0, 2, 4]);
        assert_eq!(plan_pld.plain_slots, vec![2, 4]);

        // 3. Mixed batch where unconstrained peers are ineligible -> single coalesced plain pass.
        let plan_coal = plan_decode_batch(
            &[
                mk(0, 1, Constrained, Unavailable, GreedyNoMatch),
                mk(1, 2, Unconstrained, Unavailable, NonGreedy),
            ],
            16,
            Ready,
        );
        assert_eq!(plan_coal.speculative_mode, None, "ineligible peer must coalesce");
        assert!(plan_coal.speculative_indices.is_empty());
        assert_eq!(plan_coal.plain_slots, vec![1, 2]);
    }

    #[test]
    fn mixed_decode_coexistence_retire_and_zero_starvation() {
        struct SimStream {
            seq_slot: usize,
            constraint: Option<crate::structured::StructuredConstraint>,
            steps: usize,
            retire_after: usize,
        }
        let mut words: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        let eos_id = u32::try_from(words.len()).expect("synthetic vocab fits in u32");
        words.push(b"<|eos|>".to_vec());
        let vocab_size = u32::try_from(words.len()).expect("synthetic vocab fits in u32");
        let env: toktrie::TokEnv = Arc::new(toktrie::ApproximateTokEnv::new(toktrie::TokTrie::from(
            &toktrie::TokRxInfo::new(vocab_size, eos_id),
            &words,
        )));
        let factory = crate::structured::StructuredFactory::from_tok_env(&env, None)
            .expect("synthetic StructuredFactory");
        let schema = ds_frontend::StructuredOutputSpec::JsonSchema(serde_json::json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        }));
        let constrained_fsm = factory
            .build_constraint(&schema, crate::structured::ThinkingMode::Disabled)
            .expect("compile constraint");

        let mut sim_active = vec![
            SimStream { seq_slot: 100, constraint: None, steps: 0, retire_after: 1 },
            SimStream { seq_slot: 200, constraint: Some(constrained_fsm), steps: 0, retire_after: 4 },
            SimStream { seq_slot: 300, constraint: None, steps: 0, retire_after: 3 },
        ];
        let (mut constrained_masked_total, mut unconstrained_dspark_total) = (0usize, 0usize);

        for _turn in 0..3 {
            let cands: Vec<DecodeCandidate> = sim_active
                .iter()
                .enumerate()
                .map(|(i, s)| DecodeCandidate {
                    active_idx: i,
                    seq_slot: s.seq_slot,
                    constraint_mode: if s.constraint.is_some() {
                        DecodeConstraintMode::Constrained
                    } else {
                        DecodeConstraintMode::Unconstrained
                    },
                    bounds_ok: true,
                    can_ride_vlen1: false,
                    dspark_sync: DsparkAvailability::Ready,
                    pld_state: PldDecodeState::GreedyNoMatch,
                })
                .collect();
            let p = plan_decode_batch(&cands, 16, DsparkAvailability::Ready);
            assert!(p.speculative_mode.is_some(), "unconstrained peers run DSpark");
            for &idx in p.speculative_indices.iter().rev() {
                sim_active[idx].steps += 1;
                unconstrained_dspark_total += 1;
                if sim_active[idx].steps >= sim_active[idx].retire_after {
                    sim_active.swap_remove(idx);
                }
            }
            let plain_idxs: Vec<usize> = sim_active
                .iter()
                .enumerate()
                .filter(|(_, s)| p.plain_slots.contains(&s.seq_slot))
                .map(|(i, _)| i)
                .collect();
            assert_eq!(plain_idxs.len(), 1, "constrained stream survives swap_remove");
            for idx in plain_idxs.into_iter().rev() {
                let c = sim_active[idx].constraint.as_mut().expect("constrained FSM");
                let mask = c.compute_mask().expect("mask").expect("active bitmask");
                let tok = mask
                    .iter()
                    .enumerate()
                    .find_map(|(wi, &w)| {
                        (w != 0).then(|| {
                            u32::try_from(wi * 32 + usize::try_from(w.trailing_zeros()).expect("tz"))
                                .expect("tok fits u32")
                        })
                    })
                    .expect("at least one allowed token");
                c.on_token(tok).expect("advance FSM");
                sim_active[idx].steps += 1;
                constrained_masked_total += 1;
            }
        }
        assert_eq!(constrained_masked_total, 3, "zero starvation on constrained stream");
        assert_eq!(unconstrained_dspark_total, 4, "unconstrained peers ran DSpark every turn");
    }

    #[test]
    fn suppression_only_stream_coexists_with_unconstrained_dspark_peers() {
        // A stream with `logit_bias: -100` suppression ONLY (no `llguidance`) must be classified
        // as `DecodeConstraintMode::Constrained` so it runs the exact masked decode path while
        // unconstrained batch peers continue running DSpark / PLD at full speed.
        let sup_mask = crate::structured::build_suppression_mask(&[42, 100]);
        let empty_mask = crate::structured::build_suppression_mask(&[]);
        assert!(sup_mask.is_some(), "non-empty suppression builds static mask");
        assert!(empty_mask.is_none(), "empty suppression builds no mask");

        let mk_cand = |active_idx, seq_slot, has_sup: bool| DecodeCandidate {
            active_idx,
            seq_slot,
            constraint_mode: if has_sup {
                DecodeConstraintMode::Constrained
            } else {
                DecodeConstraintMode::Unconstrained
            },
            bounds_ok: true,
            can_ride_vlen1: false,
            dspark_sync: DsparkAvailability::Ready,
            pld_state: PldDecodeState::GreedyNoMatch,
        };

        // Mixed B=3 batch: 2 unconstrained peers + 1 suppression-only stream.
        let plan = plan_decode_batch(
            &[
                mk_cand(0, 10, false),
                mk_cand(1, 20, true),
                mk_cand(2, 30, false),
            ],
            16,
            DsparkAvailability::Ready,
        );
        assert_eq!(
            plan.speculative_mode,
            Some(UnconstrainedSpecMode::Batched),
            "unconstrained peers must keep running batched DSpark"
        );
        assert_eq!(
            plan.speculative_indices,
            vec![0, 2],
            "only unconstrained peers enter DSpark speculative batch"
        );
        assert_eq!(
            plan.plain_slots,
            vec![20],
            "suppression-only stream routes to exact masked plain decode"
        );

        // Mixed B=2 batch: 1 unconstrained peer + 1 suppression-only stream -> SingleStream DSpark!
        let plan_b2 = plan_decode_batch(
            &[mk_cand(0, 10, true), mk_cand(1, 20, false)],
            16,
            DsparkAvailability::Ready,
        );
        assert_eq!(
            plan_b2.speculative_mode,
            Some(UnconstrainedSpecMode::SingleStream),
            "single unconstrained peer runs SingleStream DSpark alongside suppressed stream"
        );
        assert_eq!(plan_b2.speculative_indices, vec![1]);
        assert_eq!(plan_b2.plain_slots, vec![10]);
    }

    #[test]
    fn mock_engine_never_emits_suppressed_tokens() {
        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 2, None)
            .expect("spawn Mock engine");

        // Without a tokenizer, Mock assigns token_id = 100 to scripted chunks.
        // Suppressing 100 must guarantee token 100 is never emitted.
        let rx_blocked = engine
            .submit(GenerationRequest {
                request_id: "sup-blocked".to_string(),
                prompt_tokens: vec![1, 2, 3],
                max_output_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),
                structured_output: None,
                cache_salt: None,
                suppressed_tokens: vec![100],
                prediction_tokens: None,
            })
            .expect("submit suppressed request");

        let mut emitted_blocked = Vec::new();
        while let Ok(ev) = rx_blocked.recv() {
            match ev {
                StreamEvent::Token { token_id, .. } => emitted_blocked.push(token_id),
                StreamEvent::Finished { .. } | StreamEvent::Error(_) => break,
                StreamEvent::PromptStats { .. } => {}
            }
        }
        assert!(
            !emitted_blocked.contains(&100),
            "suppressed token 100 must never be emitted (got {emitted_blocked:?})"
        );

        // Suppressing an unrelated token ID (999) allows Mock tokens (100) through normally.
        let rx_allowed = engine
            .submit(GenerationRequest {
                request_id: "sup-allowed".to_string(),
                prompt_tokens: vec![1, 2, 3],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),
                structured_output: None,
                cache_salt: None,
                suppressed_tokens: vec![999],
                prediction_tokens: None,
            })
            .expect("submit unrelated suppression request");

        let mut emitted_allowed = Vec::new();
        while let Ok(ev) = rx_allowed.recv() {
            match ev {
                StreamEvent::Token { token_id, .. } => emitted_allowed.push(token_id),
                StreamEvent::Finished { .. } | StreamEvent::Error(_) => break,
                StreamEvent::PromptStats { .. } => {}
            }
        }
        assert!(
            !emitted_allowed.is_empty(),
            "unrelated suppression must not block allowed tokens"
        );
        assert!(
            !emitted_allowed.contains(&999),
            "suppressed token 999 must never be emitted"
        );
    }

    #[test]
    fn wide_copy_draft_k15_k31_verify_is_bit_exact_and_preserves_dspark_window_sync() {
        use crate::dspark_control::{B1DraftChoice, DsparkController, DsparkSamplingMode};
        use crate::suffix_draft::MAX_COPY_DRAFT_K;

        // 600-token original file with 2 edited hunks + EOS at end.
        let orig: Vec<u32> = (20_000u32..20_600).collect();
        let mut target_stream: Vec<u32> = Vec::with_capacity(650);
        target_stream.extend_from_slice(&orig[0..180]);
        target_stream.extend(800_000u32..800_012);
        target_stream.extend_from_slice(&orig[195..420]);
        target_stream.extend(810_000u32..810_008);
        target_stream.extend_from_slice(&orig[430..600]);
        target_stream.push(ds41::EOS_TOKEN_ID);

        let prompt = vec![10u32, 11, 12, 13, 14, 15];
        let mut sd = SuffixDrafter::from_prompt_with_prediction(&prompt, Some(&orig));
        let mut ctrl = DsparkController::new();
        let mut win = DsparkSlotWindowState::new();
        win.on_prefill_chunk(256, 256);
        let mut pos = 256usize;
        assert!(win.is_decode_ready(pos), "prefill must leave DSpark window synced");

        let max_output = 2_048usize;
        let mut wide_out = Vec::new();
        let mut cursor = 0usize;
        let mut saw_k15 = false;
        let mut saw_k31 = false;

        while cursor < target_stream.len() && wide_out.len() < max_output {
            let max_emit = max_output - wide_out.len();
            let copy_match = sd.propose_copy(MAX_COPY_DRAFT_K);
            let cursor_locked = copy_match.is_some() && sd.last_copy_cursor_locked();
            let copy_hint = copy_match.map(|m| m.hint(cursor_locked));
            let pld_hint = copy_match.map(|m| m.as_suffix_match().hint());
            let choice = ctrl.choose_b1_strategy_with_copy(
                DsparkSamplingMode::Greedy,
                max_emit.saturating_sub(1).min(MAX_COPY_DRAFT_K),
                pld_hint,
                copy_hint,
                DsparkAvailability::Ready,
            );
            let (draft_slice, k, ngram_len) = match (choice, copy_match) {
                (B1DraftChoice::Pld { k }, Some(m)) if k <= m.len => {
                    if k == 15 {
                        saw_k15 = true;
                    } else if k == 31 {
                        saw_k31 = true;
                    }
                    (m.draft, k, Some(m.ngram_len))
                }
                _ => ([0u32; MAX_COPY_DRAFT_K], 0, None),
            };
            let vlen = k + 1;
            let mut target_preds = Vec::with_capacity(vlen);
            target_preds.push(target_stream[cursor]);
            let mut prefix_ok = true;
            for i in 0..k {
                if prefix_ok && target_stream[cursor + i] == draft_slice[i] {
                    if cursor + i + 1 < target_stream.len() {
                        target_preds.push(target_stream[cursor + i + 1]);
                    } else {
                        target_preds.push(ds41::EOS_TOKEN_ID);
                    }
                } else {
                    prefix_ok = false;
                    target_preds.push(999_991);
                }
            }
            let (emitted, n_acc) = verify_greedy_draft_tokens(
                &target_preds,
                &draft_slice[..k],
                max_emit,
                EosPolicy::StopOnEos,
            );
            if let Some(ng) = ngram_len {
                ctrl.observe_pld_step(ng, k, n_acc, 9_500);
            } else {
                ctrl.observe_dspark_step(5, 0, [0.5; crate::dspark_control::DSPARK_MAX_K], 10_500);
            }
            pos += emitted.len();
            win.on_decode_step(vlen, emitted.len(), DsparkAvailability::Ready);
            assert!(
                win.is_decode_ready(pos),
                "DSpark 3-layer sliding-window KV must remain synced after vlen={vlen} step"
            );
            let hit_eos = emitted.last() == Some(&ds41::EOS_TOKEN_ID);
            for &tok in &emitted {
                sd.push(tok);
                wide_out.push(tok);
            }
            cursor += emitted.len();
            if hit_eos {
                break;
            }
        }

        assert!(saw_k15, "wide copy ladder must reach k=15 (B=16 verify)");
        assert!(saw_k31, "wide copy ladder must reach k=31 (B=32 verify)");
        assert_eq!(
            wide_out, target_stream,
            "k=15/31 Copy-Draft verify must be 100% bit-identical to plain greedy decode"
        );
    }

    #[test]
    fn batched_dspark_finishing_peer_rides_at_vlen1() {
        use DecodeConstraintMode::Unconstrained;
        use DsparkAvailability::Ready;
        use PldDecodeState::GreedyNoMatch;

        let mk = |i, bounds_ok, can_ride_vlen1| DecodeCandidate {
            active_idx: i,
            seq_slot: i,
            constraint_mode: Unconstrained,
            bounds_ok,
            can_ride_vlen1,
            dspark_sync: Ready,
            pld_state: GreedyNoMatch,
        };

        // Finishing synced peer (`max_emit == 1`, `can_ride_vlen1 == true`) rides inside
        // batched DSpark alongside active peers with zero extra plain pass.
        let plan_fin = plan_decode_batch(&[mk(0, true, false), mk(1, false, true), mk(2, true, false)], 4096, Ready);
        assert_eq!(
            plan_fin.speculative_mode,
            Some(UnconstrainedSpecMode::Batched),
            "single finishing peer must not knock active batch out of DSpark"
        );
        assert_eq!(
            plan_fin.speculative_indices,
            vec![0, 1, 2],
            "finishing synced peer rides at vlen=1 inside the batched verify pass"
        );
        assert!(
            plan_fin.plain_slots.is_empty(),
            "no extra plain pass needed when finishing peer rides inside verify"
        );

        // All-finishing batch (`bounds_ok == false` for all) must NOT waste a DSpark draft pass.
        let all_fin: Vec<DecodeCandidate> = (0..4).map(|i| mk(i, false, true)).collect();
        let plan_all_fin = plan_decode_batch(&all_fin, 4096, Ready);
        assert_eq!(
            plan_all_fin.speculative_mode, None,
            "all-finishing batch must fall back to one plain pass"
        );
        assert_eq!(plan_all_fin.plain_slots, vec![0, 1, 2, 3], "all slots run plain");
    }

    #[test]
    fn batched_dspark_partitions_unsynced_and_stochastic_outliers() {
        use DecodeConstraintMode::Unconstrained;
        use DsparkAvailability::{Ready, Unavailable};
        use PldDecodeState::{GreedyNoMatch, NonGreedy};

        // Single unsynced peer among 128 streams partitions to `plain_slots` instead of
        // disabling DSpark for all 127 synced peers.
        let mut cands: Vec<DecodeCandidate> = (0..128)
            .map(|i| DecodeCandidate {
                active_idx: i,
                seq_slot: i,
                constraint_mode: Unconstrained,
                bounds_ok: true,
                can_ride_vlen1: false,
                dspark_sync: if i == 42 { Unavailable } else { Ready },
                pld_state: GreedyNoMatch,
            })
            .collect();
        let plan_unsync = plan_decode_batch(&cands, 4096, Ready);
        assert_eq!(
            plan_unsync.speculative_mode,
            Some(UnconstrainedSpecMode::Batched),
            "127 synced peers must stay in batched DSpark when 1 peer is unsynced"
        );
        assert_eq!(plan_unsync.speculative_indices.len(), 127, "all 127 synced peers stay speculative");
        assert_eq!(plan_unsync.plain_slots, vec![42], "only the unsynced peer partitions to plain");

        // Single stochastic outlier at C=128 partitions to `plain_slots` while 127 greedy
        // synced peers keep running batched DSpark (under legacy prob cap = 8).
        cands[42].dspark_sync = Ready;
        cands[42].pld_state = NonGreedy;
        let plan_stoch = plan_decode_batch(&cands, 4096, Ready);
        assert_eq!(
            plan_stoch.speculative_mode,
            Some(UnconstrainedSpecMode::Batched),
            "127 greedy synced peers must keep batched DSpark despite 1 stochastic outlier"
        );
        assert_eq!(plan_stoch.speculative_indices.len(), 127, "127 greedy peers");
        assert_eq!(plan_stoch.plain_slots, vec![42], "stochastic outlier routed to plain");
    }

    #[test]
    fn dp_sharded_stochastic_batched_dspark_scales_to_256_and_partitions_top_p() {
        use DecodeConstraintMode::Unconstrained;
        use DsparkAvailability::Ready;
        use PldDecodeState::{GreedyNoMatch, NonGreedy, NonGreedyTopP};

        let mk = |i, bounds_ok, can_ride_vlen1, pld_state| DecodeCandidate {
            active_idx: i,
            seq_slot: i,
            constraint_mode: Unconstrained,
            bounds_ok,
            can_ride_vlen1,
            dspark_sync: Ready,
            pld_state,
        };

        // 1. Pure stochastic C=256 (temp > 0, top_p == 1.0) with 1 finishing peer rides in Batched DSpark!
        let cands_256: Vec<DecodeCandidate> = (0..256)
            .map(|i| mk(i, i != 7, i == 7, NonGreedy))
            .collect();
        let plan_256 = plan_decode_batch_with_prob_cap(&cands_256, 4096, Ready, 256);
        assert_eq!(
            plan_256.speculative_mode,
            Some(UnconstrainedSpecMode::Batched),
            "C=256 stochastic batch must stay in Batched DSpark under DP sharded prob cap=256"
        );
        assert_eq!(
            plan_256.speculative_indices.len(),
            256,
            "all 256 stochastic streams (including finishing vlen=1 peer) stay speculative"
        );
        assert!(plan_256.plain_slots.is_empty(), "no extra plain pass needed");

        // 2. Mixed C=128 (64 greedy + 62 top_p==1.0 stochastic + 2 top_p<1.0 nucleus streams):
        //    Wave 36B zero-gather sharded top_p<1.0 markov + reject-verify keeps ALL 128 streams
        //    together in Batched DSpark (zero plain-decode fallback for C <= prob_dspark_max_streams!).
        let cands_mixed: Vec<DecodeCandidate> = (0..128)
            .map(|i| {
                let st = if i == 10 || i == 99 {
                    NonGreedyTopP
                } else if i % 2 == 0 {
                    GreedyNoMatch
                } else {
                    NonGreedy
                };
                mk(i, true, false, st)
            })
            .collect();
        let plan_mixed = plan_decode_batch_with_prob_cap(&cands_mixed, 4096, Ready, 256);
        assert_eq!(
            plan_mixed.speculative_mode,
            Some(UnconstrainedSpecMode::Batched),
            "mixed greedy + full-vocab + top_p<1.0 stochastic C=128 must stay in Batched DSpark"
        );
        assert_eq!(plan_mixed.speculative_indices.len(), 128, "all 128 peers stay in sharded DSpark");
        assert!(
            plan_mixed.plain_slots.is_empty(),
            "Wave 36B sharded top_p<1.0 eliminates plain-decode split for C <= 256"
        );

        // 3. C=300 mixed (290 greedy + 10 stochastic) with prob cap=256:
        //    290 greedy streams keep Batched DSpark while 10 stochastic outliers route to plain.
        let cands_300: Vec<DecodeCandidate> = (0..300)
            .map(|i| mk(i, true, false, if i < 10 { NonGreedy } else { GreedyNoMatch }))
            .collect();
        let plan_300 = plan_decode_batch_with_prob_cap(&cands_300, 4096, Ready, 256);
        assert_eq!(
            plan_300.speculative_mode,
            Some(UnconstrainedSpecMode::Batched),
            "290 greedy peers keep Batched DSpark when total > 256"
        );
        assert_eq!(plan_300.speculative_indices.len(), 290, "290 greedy peers");
        assert_eq!(plan_300.plain_slots.len(), 10, "10 stochastic peers routed to plain");

        // 4. Wave 56A: With `prob_dspark_max_streams = 1024`, BOTH `C = 512` and `C = 1024`
        //    stochastic batches (`NonGreedy` and `NonGreedyTopP`, e.g. `vok parallel-1024x`)
        //    run in Batched DSpark with zero plain-decode fallback!
        for (c, state) in [
            (512usize, NonGreedy),
            (512usize, NonGreedyTopP),
            (1024usize, NonGreedy),
            (1024usize, NonGreedyTopP),
        ] {
            let cands: Vec<DecodeCandidate> = (0..c)
                .map(|i| mk(i, i + 1 < c, i + 1 == c, state))
                .collect();
            let plan = plan_decode_batch_with_prob_cap(&cands, 4096, Ready, 1024);
            assert_eq!(
                plan.speculative_mode,
                Some(UnconstrainedSpecMode::Batched),
                "C={c} {state:?} batch must enable Batched DSpark under prob_dspark_max_streams=1024"
            );
            assert_eq!(
                plan.speculative_indices.len(),
                c,
                "all {c} {state:?} streams stay in Batched DSpark"
            );
            assert!(
                plan.plain_slots.is_empty(),
                "zero plain-decode fallback for C={c} {state:?}"
            );
        }
    }

    #[test]
    fn dp_batched_dspark_k_scales_to_1024_streams_with_k5_to_k3_stepdown() {
        // Legacy 4-GPU DP=4 (`local_step_cap = 1024`, `scratch_max_batch = 4096`, `max_streams = 1024`).
        // Wave 60A unlocks `K = 7` up to `C = 512` whenever `nb * 8 <= scratch_max_batch` and
        // `max_rank_cnt <= local_step_cap / 8`.
        assert_eq!(
            choose_dp_batched_dspark_k(256, 64, 4, 1024, 4096, 1024),
            Some(7),
            "Wave 60A: C=256 unlocks k=7 (256 * 8 = 2048 <= 4096, 64 <= 128)"
        );
        assert_eq!(
            choose_dp_batched_dspark_k(512, 128, 4, 1024, 4096, 1024),
            Some(7),
            "Wave 60A: C=512 unlocks k=7 (512 * 8 = 4096 <= 4096, 128 <= 128)"
        );
        assert_eq!(
            choose_dp_batched_dspark_k(682, 170, 4, 1024, 4096, 1024),
            Some(5),
            "C=682 fits k=5 in 4096 scratch (682 * 6 = 4092 <= 4096, 170 <= 1024/6)"
        );
        assert_eq!(
            choose_dp_batched_dspark_k(683, 171, 4, 1024, 4096, 1024),
            Some(3),
            "C=683 steps down cleanly to k=3 when 683 * 6 > 4096"
        );
        assert_eq!(
            choose_dp_batched_dspark_k(1024, 256, 4, 1024, 4096, 1024),
            Some(3),
            "C=1024 fits exactly in 4096 scratch at k=3 (1024 * 4 = 4096)"
        );
        assert_eq!(
            choose_dp_batched_dspark_k(1025, 257, 4, 1024, 4096, 1024),
            None,
            "C=1025 exceeds 1024 stream cap"
        );
        // Slightly imbalanced C=512 (rank has 180 > 1024/6=170, <= 1024/4=256) steps down to k=3!
        assert_eq!(
            choose_dp_batched_dspark_k(512, 180, 4, 1024, 4096, 1024),
            Some(3),
            "rank imbalance between local/6 and local/4 steps down to k=3"
        );
        // Wave 58A/60A Super-Batch 4-GPU DP=4 (`local_step_cap = 2048`, `scratch_max_batch = 8192`,
        // `max_streams = 4096`): C=512 -> K=7, C=1024 -> K=5, C=2048 -> K=3, C=4096 -> K=1!
        assert_eq!(
            choose_dp_batched_dspark_k(512, 128, 4, 2048, 8192, 4096),
            Some(7),
            "Wave 60A: C=512 with Super-Batch 2048/8192 unlocks K=7"
        );
        assert_eq!(
            choose_dp_batched_dspark_k(1024, 256, 4, 2048, 8192, 4096),
            Some(5),
            "Wave 58A: C=1024 with scratch_max_batch=8192 and local_step_cap=2048 must select Some(5)"
        );
        assert_eq!(
            choose_dp_batched_dspark_k(2048, 512, 4, 2048, 8192, 4096),
            Some(3),
            "Wave 60A: C=2048 with scratch_max_batch=8192 and local_step_cap=2048 must select Some(3)"
        );
        assert_eq!(
            choose_dp_batched_dspark_k(4096, 1024, 4, 2048, 8192, 4096),
            Some(1),
            "Wave 60A: C=4096 with scratch_max_batch=8192 and local_step_cap=2048 must select Some(1)"
        );
        assert_eq!(
            choose_dp_batched_dspark_k(4097, 1025, 4, 2048, 8192, 4096),
            None,
            "C=4097 exceeds 4096 stream cap"
        );
        // Verify `plan_decode_batch_with_prob_cap` keeps C=2048 and C=4096 stochastic+top_p in Batched DSpark!
        for (c, state) in [
            (2048usize, PldDecodeState::NonGreedy),
            (2048, PldDecodeState::NonGreedyTopP),
            (4096, PldDecodeState::NonGreedy),
            (4096, PldDecodeState::NonGreedyTopP),
        ] {
            let cands: Vec<DecodeCandidate> = (0..c)
                .map(|i| DecodeCandidate {
                    active_idx: i,
                    seq_slot: i,
                    constraint_mode: DecodeConstraintMode::Unconstrained,
                    bounds_ok: true,
                    can_ride_vlen1: false,
                    dspark_sync: DsparkAvailability::Ready,
                    pld_state: state,
                })
                .collect();
            let plan = plan_decode_batch_with_prob_cap(
                &cands,
                8192,
                DsparkAvailability::Ready,
                crate::model::DSPARK_MAX_DP_PROB_BATCH_STREAMS,
            );
            assert_eq!(
                plan.speculative_mode,
                Some(UnconstrainedSpecMode::Batched),
                "Wave 60A: C={c} {state:?} must enter Batched DSpark"
            );
            assert_eq!(plan.speculative_indices.len(), c);
            assert!(plan.plain_slots.is_empty());
        }
    }

    #[test]
    fn chunked_decode_kv_blocks_and_per_seq_deferral_preserve_invariants() {
        // 64 blocks (1024 tokens): prompt=16 (1 block) + max_out=512 (32 reserved decode blocks).
        let mut kv = PagedKvAllocator::new(64);
        let mut free_slots = FreeSlotPool::new(2, 1);
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;
        let (tx, _rx) = flume::unbounded();
        waiting.push_back(PendingJob {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "chunk-kv".to_string(),
                prompt_tokens: vec![1; 16],
                max_output_tokens: 512,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),
                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: None,
            },
            tx,
            queued_at: Instant::now(),
            pending_constraint: None,
        });
        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Full,
            2,
        );
        let seq = &mut active[0];
        let avail_before = kv.free_blocks() - reserved_decode_blocks;
        assert!(can_defer_plain_decode_seq(seq, 42), "continuing unconstrained stream defers");
        assert!(!can_defer_plain_decode_seq(seq, ds41::EOS_TOKEN_ID), "EOS must not defer");

        assert!(
            ensure_decode_kv_blocks_chunked(seq, 17, &mut kv, &mut reserved_decode_blocks),
            "chunk allocation must succeed"
        );
        assert_eq!(seq.kv_blocks.len(), 1 + KV_DECODE_CHUNK_BLOCKS, "allocates 16-block chunk");
        assert_eq!(seq.reserved_decode_blocks, 16, "reserved decremented by 16");
        assert_eq!(reserved_decode_blocks, 16, "global reserved decremented by 16");
        assert_eq!(
            kv.free_blocks() - reserved_decode_blocks,
            avail_before,
            "available unreserved blocks invariant remains exact"
        );

        let blocks_after_first = seq.kv_blocks.len();
        for logical in 18..=272 {
            assert!(
                ensure_decode_kv_blocks_chunked(seq, logical, &mut kv, &mut reserved_decode_blocks),
                "headroom covers logical={logical}"
            );
            assert_eq!(seq.kv_blocks.len(), blocks_after_first, "zero alloc inside 256-tok chunk");
        }

        kv.release_blocks(&seq.kv_blocks);
        reserved_decode_blocks = reserved_decode_blocks.saturating_sub(seq.reserved_decode_blocks);
        assert_eq!(kv.free_blocks(), 64, "all blocks reclaimed");
        assert_eq!(reserved_decode_blocks, 0, "all reservations reclaimed");
    }

    #[test]
    fn yoco_tail_packing_eligibility_mask_clearing_and_dp_prefill_caps() {
        // 1. YOCO 256-tok tails are eligible for DP packed prefill (`max_pack_rem = 512`),
        //    regardless of `yoco_dec_min_win_pos > 0` (handled on GPU by `d_slot_dec_min_win_pos`).
        assert!(is_dp_pack_prefill_eligible(10_256, 10_000, 512, false, false));
        assert!(is_dp_pack_prefill_eligible(10_256, 10_255, 512, false, false));
        assert!(!is_dp_pack_prefill_eligible(10_256, 10_256, 512, false, false));
        assert!(!is_dp_pack_prefill_eligible(10_256, 9_500, 512, false, false));
        assert!(!is_dp_pack_prefill_eligible(10_256, 10_000, 512, true, false));
        assert!(!is_dp_pack_prefill_eligible(10_256, 10_000, 512, false, true));

        // 2. Multi-chunk YOCO tail mask clearing: stays active until >= SLIDING_WINDOW (128)
        //    fresh 40-layer tokens past `yoco_dec_min_win_pos` OR prefill completion.
        let dmin = 10_000usize;
        let plen = 10_256usize;
        assert!(!should_clear_yoco_dec_min_win_pos(0, 10_256, plen));
        assert!(!should_clear_yoco_dec_min_win_pos(dmin, dmin + 64, plen));
        assert!(!should_clear_yoco_dec_min_win_pos(
            dmin,
            dmin + ds41::SLIDING_WINDOW - 1,
            plen
        ));
        assert!(should_clear_yoco_dec_min_win_pos(
            dmin,
            dmin + ds41::SLIDING_WINDOW,
            plen
        ));
        assert!(should_clear_yoco_dec_min_win_pos(dmin, plen, plen));
        // Short tail finishing before +128 still clears on prefill completion.
        assert!(should_clear_yoco_dec_min_win_pos(10_000, 10_064, 10_064));

        // 3. Cross-rank 2-Wave YOCO cap scaling respects both `dp_max_global_b` and local scratch.
        assert_eq!(effective_dp_prefill_caps(8_192, 2_048, 4, 8_192), (8_192, 2_048));
        assert_eq!(effective_dp_prefill_caps(16_384, 4_096, 4, 16_384), (16_384, 4_096));
        assert_eq!(effective_dp_prefill_caps(16_384, 2_048, 4, 16_384), (16_384, 2_048));
        assert_eq!(effective_dp_prefill_caps(8_192, 2_048, 4, 4_096), (4_096, 1_024));
        assert_eq!(effective_dp_prefill_caps(4_096, 1_024, 4, 8_192), (4_096, 1_024));
    }

    #[test]
    fn prefix_group_ordering_groups_shared_prefixes_and_retires_safely() {
        // 8 active sequences across 2 prefix groups (page 10 and page 42) + 2 unmapped (`0` and `u64::MAX`),
        // interleaved in arbitrary `active` index order.
        let slots = [12usize, 4, 8, 16, 0, 20, 24, 28];
        let gids = [42u64, 10, 0, 10, 42, 10, u64::MAX, 42];
        let order = prefix_group_sort_order(slots.len(), |i| (gids[i], slots[i]));
        let ordered_gids: Vec<u64> = order
            .iter()
            .map(|&i| normalize_prefix_group_id(gids[i]))
            .collect();
        let ordered_slots: Vec<usize> = order.iter().map(|&i| slots[i]).collect();
        assert_eq!(
            ordered_gids,
            vec![10, 10, 10, 42, 42, 42, u64::MAX, u64::MAX],
            "mapped prefix groups must pack first and consecutively, with unmapped (0 / u64::MAX) last"
        );
        assert_eq!(
            ordered_slots,
            vec![4, 16, 20, 0, 12, 28, 8, 24],
            "slots within each prefix group must sort ascending by seq_slot"
        );

        // Simulate permuted model outputs + mid-batch `swap_remove` retirements using
        // `descending_active_retire_order` and verify every survivor receives its exact token.
        let mut active_ids: Vec<(usize, u32)> = slots.iter().map(|&s| (s, 0u32)).collect();
        let ordered_active: Vec<usize> = order.clone();
        // Model returns `1000 + slot` for each row in `ordered_active`.
        let model_toks: Vec<u32> = ordered_active
            .iter()
            .map(|&a_idx| u32::try_from(1000 + slots[a_idx]).expect("fits u32"))
            .collect();
        let retire_slots = [4usize, 12, 20];
        let mut retired = Vec::new();
        for oi in descending_active_retire_order(&ordered_active) {
            let a_idx = ordered_active[oi];
            let tok = model_toks[oi];
            active_ids[a_idx].1 = tok;
            if retire_slots.contains(&active_ids[a_idx].0) {
                retired.push(active_ids.swap_remove(a_idx));
            }
        }
        for &(slot, tok) in &active_ids {
            assert_eq!(
                tok,
                u32::try_from(1000 + slot).expect("fits u32"),
                "surviving slot {slot} must receive its own unpacked token"
            );
        }
        for &(slot, tok) in &retired {
            assert_eq!(
                tok,
                u32::try_from(1000 + slot).expect("fits u32"),
                "retired slot {slot} must receive its own unpacked token"
            );
        }
        assert_eq!(active_ids.len() + retired.len(), slots.len());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Sarathi-Serve planner test covers emit_rows, DBO DSpark guard, caps, and eligibility"
    )]
    fn sarathi_piggyback_plan_maps_emit_rows_respects_caps_and_preserves_dspark_sync() {
        // 1. Mixed prefill (1 finishing unconstrained, 1 multi-chunk YOCO tail, 1 constrained
        //    seq at rlen==1 that must NOT emit via unconstrained Sarathi) + 4 decode seqs.
        let prefill_cands = vec![
            SarathiPrefillCand {
                active_idx: 0,
                seq_slot: 0,
                prefill_idx: 100,
                prompt_len: 120, // 20 tokens -> finishes prefill in this step!
                has_logit_constraint: false,
                prefix_group_id: 7,
            },
            SarathiPrefillCand {
                active_idx: 1,
                seq_slot: 1,
                prefill_idx: 10_000,
                prompt_len: 10_256, // 256-tok YOCO tail -> takes 64 tokens, does not finish
                has_logit_constraint: false,
                prefix_group_id: 99,
            },
            SarathiPrefillCand {
                active_idx: 2,
                seq_slot: 2,
                prefill_idx: 50,
                prompt_len: 51, // constrained rlen==1 -> must be skipped (avail == 0)
                has_logit_constraint: true,
                prefix_group_id: 7,
            },
        ];
        let decode_cands = vec![
            SarathiDecodeCand {
                active_idx: 3,
                seq_slot: 4,
                dspark_synced: true,
                prefix_group_id: 42,
            },
            SarathiDecodeCand {
                active_idx: 4,
                seq_slot: 8,
                dspark_synced: true,
                prefix_group_id: 7,
            },
            SarathiDecodeCand {
                active_idx: 5,
                seq_slot: 5,
                dspark_synced: false,
                prefix_group_id: 7,
            },
        ];

        let plan = plan_sarathi_piggyback_batch(
            &prefill_cands,
            &decode_cands,
            4,
            8_192,
            8_192,
            2_048,
            true,
            true,
        );
        assert_eq!(plan.prefill_chunks.len(), 2, "constrained rlen==1 excluded");
        assert_eq!(plan.prefill_chunks[0].active_idx, 0);
        assert_eq!(plan.prefill_chunks[0].take, 20);
        assert!(plan.prefill_chunks[0].finishes_prefill);
        assert_eq!(plan.prefill_chunks[1].active_idx, 1);
        assert_eq!(plan.prefill_chunks[1].take, 64);
        assert!(!plan.prefill_chunks[1].finishes_prefill);
        assert_eq!(plan.prefill_tokens, 84);
        assert_eq!(plan.total_tokens, 87);
        // Decode riders sorted by `(prefix_group_id, seq_slot)`:
        // gid=7 slot=5 (idx 5), gid=7 slot=8 (idx 4), gid=42 slot=4 (idx 3).
        assert_eq!(plan.piggyback_decode_indices, vec![5, 4, 3]);
        // Emit rows: finishing prefill row = 19, followed by decode rows 84, 85, 86.
        assert_eq!(plan.emit_rows, vec![19, 84, 85, 86]);
        assert_eq!(
            plan.emit_targets,
            vec![(0, false), (5, true), (4, true), (3, true)]
        );

        // 2. DSpark DBO sync guard: when prefill_tokens >= 2048, DSpark-synced decode riders are
        //    NOT piggybacked (preserving their DSpark-5 sync), while unsynced decode riders still ride!
        let large_prefill: Vec<SarathiPrefillCand> = (0..36)
            .map(|i| SarathiPrefillCand {
                active_idx: i,
                seq_slot: i,
                prefill_idx: 0,
                prompt_len: 512,
                has_logit_constraint: false,
                prefix_group_id: 1,
            })
            .collect();
        let mixed_decode = vec![
            SarathiDecodeCand {
                active_idx: 100,
                seq_slot: 36,
                dspark_synced: true,
                prefix_group_id: 1,
            },
            SarathiDecodeCand {
                active_idx: 101,
                seq_slot: 37,
                dspark_synced: false,
                prefix_group_id: 1,
            },
        ];
        let plan_dbo = plan_sarathi_piggyback_batch(
            &large_prefill,
            &mixed_decode,
            4,
            8_192,
            8_192,
            2_048,
            true,
            true,
        );
        assert_eq!(plan_dbo.prefill_tokens, 36 * 64);
        assert_eq!(
            plan_dbo.piggyback_decode_indices,
            vec![101],
            "synced DSpark stream must not ride on >=2048 DBO step; unsynced peer rides cleanly"
        );
        assert!(plan_dbo.total_tokens <= 8_192);
        assert!(plan_dbo.max_local_tokens <= 2_048);

        // 3. Per-rank local scratch cap & global cap are strictly never exceeded.
        let tight_plan = plan_sarathi_piggyback_batch(
            &prefill_cands,
            &decode_cands,
            4,
            32,
            32,
            8,
            false,
            true,
        );
        assert!(tight_plan.total_tokens <= 32);
        assert!(tight_plan.max_local_tokens <= 8);

        // 4. `is_sarathi_decode_piggyback_eligible` checks constraint, prediction, and phase.
        let (tx_ok, _rx_ok) = flume::unbounded();
        let make_seq = |prefill_idx: usize,
                        sup: Option<Vec<u32>>,
                        pred: Option<Vec<u32>>,
                        tx: flume::Sender<StreamEvent>| ActiveSeq {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "s".into(),
                prompt_tokens: vec![1; 16],
                max_output_tokens: 32,
                temperature: 0.7,
                top_p: 0.9,
                seed: Some(1),
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),
                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                prediction_tokens: pred,
            },
            tx,
            kv_blocks: Vec::new(),
            reserved_decode_blocks: 0,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx,
            engram_hist: [2; 3],
            pos: prefill_idx,
            generated: 1,
            last_token: 42,
            rng_state: 7,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),
            constraint: None,
            pending_constraint: None,
            suppression_mask: sup,
            suffix_drafter: None,
            emitted_tail: Vec::new(),
            yoco_dec_min_win_pos: 0,
            enc_swa_clean_after_restore: true,
            cache_slide_jump: None,
            used_cache_slide: false,
            last_prefix_check_snaps: usize::MAX,
            lane_accept_ewma: 0.72,
        };
        let ok_seq = make_seq(16, None, None, tx_ok.clone());
        assert!(is_sarathi_decode_piggyback_eligible(&ok_seq));
        let prefilling_seq = make_seq(8, None, None, tx_ok.clone());
        assert!(!is_sarathi_decode_piggyback_eligible(&prefilling_seq));
        let sup_seq = make_seq(16, Some(vec![0u32; 4]), None, tx_ok.clone());
        assert!(!is_sarathi_decode_piggyback_eligible(&sup_seq));
        let pred_seq = make_seq(16, None, Some(vec![1, 2, 3]), tx_ok);
        assert!(!is_sarathi_decode_piggyback_eligible(&pred_seq));
    }

    #[test]
    fn fleet_corpus_pool_enforces_tenant_isolation_and_lru_eviction() {
        let mut pool = FleetCorpusPool::with_limits(16, 1_024);

        // Tenant A (`Some("tenant-a")`) ingests a unique phrase.
        let mut seg_a: Vec<u32> = (1_000u32..1_010).collect();
        seg_a.extend(2_000u32..2_012);
        assert!(
            pool.ingest(Some("tenant-a"), &seg_a),
            "tenant-a segment must ingest"
        );

        // Default unsalted scope (`None`) ingests a distinct phrase.
        let mut seg_none: Vec<u32> = (3_000u32..3_010).collect();
        seg_none.extend(4_000u32..4_012);
        assert!(
            pool.ingest(None, &seg_none),
            "unsalted tenant segment must ingest"
        );

        // Strict tenant isolation: tenant-a matches its own phrase, NOT unsalted or tenant-b.
        let ca = pool
            .get(Some("tenant-a"))
            .expect("tenant-a corpus must exist");
        let m_a = ca
            .query_fallback(&[1_000, 1_001, 1_002, 1_003], 5, 0.0)
            .expect("tenant-a must match its own corpus");
        assert_eq!(
            &m_a.draft[..4],
            &[1_004, 1_005, 1_006, 1_007],
            "tenant-a continuation must match exactly"
        );
        assert!(
            ca.query_fallback(&[3_000, 3_001, 3_002, 3_003], 5, 0.0)
                .is_none(),
            "tenant-a must NEVER see unsalted tenant tokens"
        );

        let c_none = pool.get(None).expect("unsalted corpus must exist");
        assert!(
            c_none
                .query_fallback(&[1_000, 1_001, 1_002, 1_003], 5, 0.0)
                .is_none(),
            "unsalted tenant must NEVER see tenant-a tokens"
        );
        assert!(
            pool.get(Some("tenant-b")).is_none(),
            "unseen tenant-b must not inherit another tenant's corpus"
        );

        // Short segment (< 16 tokens) must NOT create a tenant entry or evict anything.
        assert!(
            !pool.ingest(Some("short-tenant"), &[1, 2, 3, 4, 5]),
            "short segment must be rejected before creating a pool slot"
        );
        assert_eq!(pool.len(), 2, "pool size unchanged on rejected ingest");

        // Fill remaining 14 slots to reach cap = 16, refresh `tenant-a` to MRU, then add a 17th
        // tenant: `None` (LRU) must be evicted while `tenant-a` (refreshed MRU) survives!
        for i in 0..14u32 {
            let salt = format!("tenant-extra-{i}");
            let base = 10_000 + i * 100;
            let seg: Vec<u32> = (base..base + 24).collect();
            assert!(
                pool.ingest(Some(&salt), &seg),
                "extra tenant {i} must ingest"
            );
        }
        assert_eq!(pool.len(), 16, "pool reaches exact cap of 16 tenants");

        // Touch `tenant-a` via ingest so `None` becomes the LRU entry.
        assert!(
            pool.ingest(Some("tenant-a"), &seg_a),
            "refreshing tenant-a must succeed"
        );
        let seg_new: Vec<u32> = (50_000u32..50_024).collect();
        assert!(
            pool.ingest(Some("tenant-17"), &seg_new),
            "17th tenant must ingest and evict LRU"
        );
        assert_eq!(pool.len(), 16, "pool stays strictly capped at 16 tenants");
        assert!(
            !pool.contains(None),
            "LRU unsalted tenant must be evicted at cap=16"
        );
        assert!(
            pool.contains(Some("tenant-a")),
            "MRU-refreshed tenant-a must survive eviction"
        );
        assert!(
            pool.contains(Some("tenant-17")),
            "newly ingested tenant-17 must be present"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end HeteroMain stall slicer test covers eligibility, 64-tok slicing, to_128 alignment, and DSpark sync guard"
    )]
    fn heteromain_stall_slicer_slices_single_rank_8k_prompt_alongside_decode() {
        // 1. Eligibility under HeteroMain (`dp_attn && has_decode && sarathi_enabled`):
        //    admits cold 8K / 32K prompts while still excluding CacheSlide jumps and images,
        //    and lowers Sarathi activation threshold from 512 to 64 tokens.
        let hetero_max_rem = dp_pack_max_rem(true, true, true);
        assert_eq!(
            hetero_max_rem,
            usize::MAX,
            "HeteroMain must admit arbitrary cold prompt lengths"
        );
        assert_eq!(
            dp_pack_max_rem(true, false, true),
            512,
            "pure-prefill DP keeps 512-tok pack cap"
        );
        assert_eq!(
            sarathi_min_pack_rem_tokens(true),
            64,
            "HeteroMain lowers Sarathi threshold to 64 tokens"
        );
        assert_eq!(
            sarathi_min_pack_rem_tokens(false),
            512,
            "pure-prefill keeps 512-tok Sarathi threshold"
        );
        assert!(
            is_dp_pack_prefill_eligible(8_192, 0, hetero_max_rem, false, false),
            "cold 8K prompt must be eligible under HeteroMain"
        );
        assert!(
            is_dp_pack_prefill_eligible(32_768, 0, hetero_max_rem, false, false),
            "cold 32K prompt must be eligible under HeteroMain"
        );
        assert!(
            !is_dp_pack_prefill_eligible(8_192, 0, hetero_max_rem, true, false),
            "CacheSlide jump prompt must remain excluded"
        );
        assert!(
            !is_dp_pack_prefill_eligible(8_192, 0, hetero_max_rem, false, true),
            "multimodal image prompt must remain excluded"
        );

        // 2. Single-rank cold 8K prompt at `prefill_idx = 0` alongside 32 active DSpark-synced
        //    decode streams across 4 DP ranks -> sliced to `take == 64` (<= 64 SWA ring invariant!)
        //    while all 32 decode streams piggyback with DSpark sync intact!
        let cold_8k = vec![SarathiPrefillCand {
            active_idx: 0,
            seq_slot: 0,
            prefill_idx: 0,
            prompt_len: 8_192,
            has_logit_constraint: false,
            prefix_group_id: 0,
        }];
        let active_decode: Vec<SarathiDecodeCand> = (1..=32)
            .map(|i| SarathiDecodeCand {
                active_idx: i,
                seq_slot: i,
                dspark_synced: true,
                prefix_group_id: 10,
            })
            .collect();
        let plan = plan_sarathi_piggyback_batch(
            &cold_8k,
            &active_decode,
            4,
            8_192,
            2_040,
            2_048,
            true,
            true,
        );
        assert_eq!(plan.prefill_chunks.len(), 1, "single cold 8K prompt sliced");
        assert_eq!(
            plan.prefill_chunks[0].take, 64,
            "1-wave fair_k must stay strictly <= 64 (WINDOW_RING_CAP = 192 - 128)"
        );
        assert!(
            !plan.prefill_chunks[0].finishes_prefill,
            "8K prompt must not finish in first 64-tok slice"
        );
        assert_eq!(
            plan.piggyback_decode_indices.len(),
            32,
            "all 32 active decode streams must piggyback cleanly"
        );
        assert!(
            plan.total_tokens < 2_048 && plan.max_local_tokens <= 1_024,
            "DSpark <2048 global / <=1024 per-rank sync guard must hold"
        );

        // 3. `to_128` WindowBlock capture alignment respected mid-block (`prefill_idx = 100` -> `take = 28`).
        let mid_block_8k = vec![SarathiPrefillCand {
            active_idx: 0,
            seq_slot: 0,
            prefill_idx: 100,
            prompt_len: 8_192,
            has_logit_constraint: false,
            prefix_group_id: 0,
        }];
        let plan_align = plan_sarathi_piggyback_batch(
            &mid_block_8k,
            &active_decode,
            4,
            8_192,
            2_040,
            2_048,
            true,
            true,
        );
        assert_eq!(
            plan_align.prefill_chunks[0].take, 28,
            "to_128 must land exactly on 128-token WindowBlock capture boundary"
        );
        assert_eq!(
            plan_align.piggyback_decode_indices.len(),
            32,
            "all 32 decode streams still piggyback on aligned slice"
        );

        // 4. DSpark per-rank `<= 1024` sync guard respected when one rank is heavily loaded with
        //    decode streams alongside the 8K prefill.
        let heavy_rank0_decode: Vec<SarathiDecodeCand> = (1..=1_000)
            .map(|i| SarathiDecodeCand {
                active_idx: i,
                seq_slot: i * 4, // all map to rank 0 (same rank as cold_8k slot 0)
                dspark_synced: true,
                prefix_group_id: 1,
            })
            .collect();
        let plan_heavy = plan_sarathi_piggyback_batch(
            &cold_8k,
            &heavy_rank0_decode,
            4,
            8_192,
            2_040,
            2_048,
            true,
            true,
        );
        assert_eq!(
            plan_heavy.prefill_chunks[0].take, 64,
            "cold 8K prompt still takes <= 64 tokens"
        );
        assert!(
            plan_heavy.max_local_tokens <= 1_024,
            "DSpark synced riders must strictly stop at <= 1024 per-rank tokens (got {})",
            plan_heavy.max_local_tokens
        );
        assert!(
            plan_heavy.total_tokens < 2_048,
            "DSpark synced step must remain strictly < 2048 global tokens (got {})",
            plan_heavy.total_tokens
        );
        assert_eq!(
            plan_heavy.piggyback_decode_indices.len(),
            1_024 - 64,
            "rank 0 fills up to exact 1024 DSpark sync ceiling (64 prefill + 960 decode)"
        );
    }

    #[test]
    fn cp4_ctx32k_heteromain_cap_and_mid_prompt_completion_guard() {
        // 1. Wave 47A: When CP4 is fast/available (active down to `k >= 512`), HeteroMain only
        //    admits `rlen <= 512` so `ctx32k` final chunks (`rem ~ 1,600`) and `>= 512` prompts
        //    stay on the 50K tok/s CP4 path instead of getting nibbled in 64-tok strips.
        assert_eq!(
            dp_pack_max_rem_for_cp4(true, true, true, true),
            512,
            "CP4 active must cap HeteroMain at rlen <= 512"
        );
        assert_eq!(
            dp_pack_max_rem_for_cp4(true, true, true, false),
            usize::MAX,
            "without CP4, HeteroMain keeps arbitrary cold prompt admission"
        );
        assert!(
            is_dp_pack_prefill_eligible(512, 0, dp_pack_max_rem_for_cp4(true, true, true, true), false, false),
            "512-tok prompt still fits HeteroMain"
        );
        assert!(
            !is_dp_pack_prefill_eligible(1_600, 0, dp_pack_max_rem_for_cp4(true, true, true, true), false, false),
            "1600-tok ctx32k tail must bypass HeteroMain and finish on CP4"
        );
        assert!(
            !is_dp_pack_prefill_eligible(32_768, 0, dp_pack_max_rem_for_cp4(true, true, true, true), false, false),
            "32K prompt must bypass HeteroMain when CP4 is active"
        );

        // 2. Mid-CP4-prompt completion guard: blocks decode interleaving ONLY mid-prompt
        //    (`prefill_idx >= 4096`, `rlen > 0`, cold `cached_tokens == 0`), never at `prefill_idx == 0`.
        assert!(
            !should_complete_mid_cp4_prompt(true, 0, 32_768, 0),
            "between prompts (prefill_idx == 0), decode must interleave normally"
        );
        assert!(
            should_complete_mid_cp4_prompt(true, 8_192, 32_768, 0),
            "mid-prompt CP4 chunk must finish without decode interruption"
        );
        assert!(
            !should_complete_mid_cp4_prompt(true, 32_768, 32_768, 0),
            "completed prompt must not suppress decode"
        );
        assert!(
            !should_complete_mid_cp4_prompt(true, 8_192, 32_768, 8_192),
            "warm prefix-cache restore must not trigger cold CP4 guard"
        );
        assert!(
            !should_complete_mid_cp4_prompt(false, 8_192, 32_768, 0),
            "guard must be off when CP4 is unavailable"
        );
        // Wave 44A: `ctx32k` prompt with a short shared chat-template prefix (`cached_tokens = 128`):
        // - Before first CP4 chunk (`prefill_idx == 128`): returns false so decode interleaves between prompts.
        // - After first CP4 chunk (`prefill_idx == 8_320`, `8_192` uncached tokens done): returns true!
        assert!(
            !should_complete_mid_cp4_prompt(true, 128, 26_000, 128),
            "between prompts right after short prefix restore, decode must still interleave"
        );
        assert!(
            should_complete_mid_cp4_prompt(true, 8_320, 26_000, 128),
            "mid-CP4 prompt with short shared prefix must finish remaining CP4 chunks without mid-prompt decode stalls"
        );

        // 3. Wave 44A: Pure-prefill packed short tail (`c16` rem=4, `c64` rem=6) finishes and emits
        //    directly in one step instead of stopping 1 token short.
        assert!(
            can_finish_packed_prefill_tail(true, false, 16, true),
            "c16 4-tok tail must emit directly in one step"
        );
        assert!(
            can_finish_packed_prefill_tail(true, false, 64, true),
            "c64 6-tok tail must emit directly in one step"
        );
        assert!(
            !can_finish_packed_prefill_tail(true, false, 1, true),
            "single sequence stays on single-seq path"
        );
        assert!(
            !can_finish_packed_prefill_tail(true, true, 16, true),
            "with decode active, standard sarathi_on governs piggyback emission"
        );
        let c64_tail: Vec<SarathiPrefillCand> = (0..64)
            .map(|i| SarathiPrefillCand {
                active_idx: i,
                seq_slot: i,
                prefill_idx: 62,
                prompt_len: 68,
                has_logit_constraint: false,
                prefix_group_id: 0,
            })
            .collect();
        let tail_plan = plan_sarathi_piggyback_batch(
            &c64_tail,
            &[],
            4,
            8_192,
            2_040,
            2_048,
            true,
            can_finish_packed_prefill_tail(true, false, c64_tail.len(), true),
        );
        assert_eq!(
            tail_plan.prefill_tokens,
            64 * 6,
            "c64 6-tok tail must consume all 384 remaining tokens in one step"
        );
        assert_eq!(
            tail_plan.emit_rows.len(),
            64,
            "c64 6-tok tail must emit all 64 first tokens directly without a redundant 1-token pass"
        );
    }

    #[test]
    fn wave45d_ctx32k_yoco_unlock_and_c1_single_pass_ttft() {
        // 1. Restored prefix with clean encoder SWA (`dspark_seeded_len > 0`) unlocks YOCO immediately.
        assert!(
            is_yoco_cold_prefill_candidate(26_100, 128, 128, true, false, false),
            "ctx32k prompt with clean 128-tok restored chat prefix must enter YOCO immediately"
        );
        // 2. Restored prefix with uncertain/replayed encoder SWA (`enc_swa_clean == false`) stays
        //    guarded until `+128` encoder tokens have replayed.
        assert!(
            !is_yoco_cold_prefill_candidate(26_100, 128, 128, false, false, false),
            "best_enc_replay restore must remain guarded before +128 encoder tokens"
        );
        assert!(
            is_yoco_cold_prefill_candidate(26_100, 256, 128, false, false, false),
            "after +128 replayed encoder tokens, YOCO is safe even without MTP restore"
        );
        assert!(
            !is_yoco_cold_prefill_candidate(512, 0, 0, true, false, false),
            "short prompts (rlen <= 512) stay on packed 40-layer path"
        );
        // 3. Under CP4, keep YOCO threshold at 4,096 so C=16 ctx32k stays on faster 8K-chunk CP4
        //    instead of 2,048-tok 2-Wave YOCO, while C>=32 (>=4,096 tok/step) uses 2-Wave YOCO.
        assert_eq!(dp_yoco_min_tokens(true, true), 4_096);
        assert_eq!(dp_yoco_min_tokens(true, false), 4_096);
        assert_eq!(dp_yoco_min_tokens(false, false), 64);
        // 4. Bounded 128-tok replay cap prevents serializing a full 26K prompt when `!enc_swa_clean`.
        assert_eq!(
            yoco_enc_replay_stop_at(128, 26_100, 128, false, true),
            Some(256),
            "uncertain-enc-SWA prompt in a YOCO cohort replays only 128 tokens before joining YOCO"
        );
        assert_eq!(
            yoco_enc_replay_stop_at(127, 26_100, 127, false, true),
            Some(256),
            "odd cached_tokens rounds replay target up to even for YOCO entry"
        );
        assert_eq!(
            yoco_enc_replay_stop_at(128, 26_100, 128, true, true),
            None,
            "clean encoder SWA needs no replay cap"
        );
        assert_eq!(
            yoco_enc_replay_stop_at(128, 26_100, 128, false, false),
            None,
            "without a multi-rank YOCO cohort, do not split serial CP4"
        );
        // 5. `c1` 63-tok cold prompt (`prefill_idx == 0`) finishes & emits in ONE Narrow TP4 pass,
        //    while warm single-seq tails (`prefill_idx > 0`) stay on exact-Engram single-seq path.
        assert!(
            can_finish_packed_prefill_tail_for_batch(true, false, 1, true, true),
            "c1 cold <=64-tok prompt must finish and emit in one pass (no 62+1 split)"
        );
        assert!(
            !can_finish_packed_prefill_tail_for_batch(true, false, 1, true, false),
            "warm single-seq tail (prefill_idx > 0) stays on exact-Engram single-seq path"
        );
        let c1_63 = [SarathiPrefillCand {
            active_idx: 0,
            seq_slot: 0,
            prefill_idx: 0,
            prompt_len: 63,
            has_logit_constraint: false,
            prefix_group_id: 0,
        }];
        let c1_plan = plan_sarathi_piggyback_batch(
            &c1_63,
            &[],
            4,
            8_192,
            2_040,
            2_048,
            true,
            can_finish_packed_prefill_tail_for_batch(true, false, 1, true, true),
        );
        assert_eq!(c1_plan.prefill_tokens, 63);
        assert_eq!(c1_plan.emit_rows, vec![62]);
    }
}
