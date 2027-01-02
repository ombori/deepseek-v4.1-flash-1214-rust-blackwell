//! True Arbitrary-N (`2..=16` GPUs) DP-Attention (`DP=N`) + `EP=N` Ring All-to-All execution.
//!
//! Each GPU `r in 0..ep_size` owns its own independent `local_max_batch` (`<= 64`) sequence slots,
//! pure-GDDR7 `PagedKvSource` (`14.68M` tokens/GPU -> `58.7M` on 4 GPUs, `132M` on 9 GPUs), and
//! local `prefix_cache` (backed by a shared DDR5 L2 + persistent NVMe L3 `KvParkL3`).
//!
//! Global virtual slot mapping:
//! - `owner_rank = global_slot % ep_size`
//! - `local_slot = global_slot / ep_size`
//!
//! Per transformer layer:
//! 1. Local Attention + Engram + RoPE + Indexer + Compressor on `b_r` local tokens ONLY (`N`x speedup!).
//! 2. Zero-contention PCIe Gen 5 variable-length Ring All-Gather (`(N-1)/N` traffic) -> `[B_global, 5120]`.
//! 3. `EP=N` Routed MXFP4 MoE (`384/N` experts/GPU) + Sliced Shared Expert (`2048/N` cols/GPU) on `[B_global, 5120]`.
//! 4. Zero-contention PCIe Gen 5 variable-length Ring Reduce-Scatter (`(N-1)/N` traffic) -> local `[b_r, 5120]`.
//! 5. Local HC-post + next-layer norm on `b_r` local tokens ONLY.
//! 6. Layer 39 Vocab-Sharded LM Head + 8-byte/row P2P Sharded Greedy Argmax (or chunked gather for sampling).

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, ensure};
use ds_config::ds41;
use ds_cuda::{CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, UvaPinnedBuf, check_cuda, ffi};
use half::bf16;

use crate::alined::alined_slice_mut;
use crate::metrics::{FlightPhase, FlightSubop};
use crate::nums::{addr_ptr, count_i32, id_usize, idx_usize};

use super::{EngramFlagGuard, FlightGuard, Gb300ModelRunner, LmHeadMode, uva_store_release};

/// Maximum concurrent global tokens across all `N` DP-Attention GPUs in one decode/short-prefill step.
pub(super) const DP_MAX_GLOBAL_TOKENS: usize = 8192;

/// Chunked LM-head strip height (`1024`-row LM-head strip = `126.25 MiB/GPU` at EP=4, within
/// `mod.rs`'s 2048-row reserve, cutting 331 MB `head_weight` reloads & P2P barriers 2x at `C=1024..4096`
/// while `max_global_b.min(DP_LM_HEAD_CHUNK)` allocates zero extra VRAM on small-VRAM rigs).
const DP_LM_HEAD_CHUNK: usize = 1024;

/// Maximum cached CUDA Graphs per rank for DP-Attention `(rank_counts, mode)` shapes.
/// Minimum free GDDR7 headroom required before capturing and instantiating a new DP CUDA Graph
/// so graph caching can never trigger `CUDA_ERROR_OUT_OF_MEMORY` on long-running servers.
const DP_GRAPH_CAPTURE_MIN_FREE_BYTES: usize = 256 * 1024 * 1024;

#[inline]
fn has_dp_graph_vram_headroom() -> bool {
    let mut free_b = 0usize;
    let mut total_b = 0usize;
    // SAFETY: valid out-pointers for `cudaMemGetInfo` on the current device.
    let ok = unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) } == 0;
    ok && free_b >= DP_GRAPH_CAPTURE_MIN_FREE_BYTES
}

/// Wave 65A: Opt-in on-the-fly `ZERO_SRC_F32` during colslice Reduce-Scatter (`SAGE_RS_ZERO_SRC_F32=1|true`).
/// Default OFF for safe A/B; when enabled on the 4-slice / 2-slice colslice path, zeroes `dp.sub_out_f32`
/// ONLY on `lid == 0` (1 memset per 40-layer step instead of 40) and zeroes `dp.sub_out_f32` on read in RS.
#[inline]
fn rs_zero_src_f32_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_RS_ZERO_SRC_F32")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Wave 66B: Opt-in target backbone MXFP8 `lm_head` (`SAGE_TARGET_LM_HEAD_MXFP8=1|true`,
/// default OFF so target logits stay on native checkpoint BF16; `0 MiB` extra VRAM when enabled
/// by reusing already-packed `ProgressiveLmHeadMxfp8`).
#[inline]
fn target_lm_head_mxfp8_env() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_TARGET_LM_HEAD_MXFP8")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Wave 67A: Override modes for `SAGE_RS_SLICES` (including `4front` / `4even` for clean A/B).
#[derive(Clone, Copy, Debug)]
enum RsSlicesMode {
    Auto,
    One,
    Two,
    FourAuto,
    FourEven,
    FourFront,
}

#[inline]
fn rs_slices_mode_env() -> RsSlicesMode {
    static MODE: std::sync::OnceLock<RsSlicesMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("SAGE_RS_SLICES").ok().as_deref() {
        Some("1") => RsSlicesMode::One,
        Some("2") => RsSlicesMode::Two,
        Some("4") => RsSlicesMode::FourAuto,
        Some(v) if v.eq_ignore_ascii_case("4front") => RsSlicesMode::FourFront,
        Some(v) if v.eq_ignore_ascii_case("4even") => RsSlicesMode::FourEven,
        _ => RsSlicesMode::Auto,
    })
}

/// Wave 67A: True when `SAGE_RING_RS_FMT` explicitly opts into a sub-Q8 wire format
/// (`fp4`/`nvfp4`/`e2m1`/`4` or `int6`/`q6`/`6`; default is `q8`), where `Med(RS) < Med(W2)`
/// makes front-loaded `[12, 12, 10, 6]` slicing shrink the exposed Slice 3 tail vs even `[10; 4]`.
#[inline]
fn ring_rs_sub_q8_env() -> bool {
    static SUB_Q8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SUB_Q8.get_or_init(|| {
        std::env::var("SAGE_RING_RS_FMT").is_ok_and(|v| {
            let s = v.trim();
            s.eq_ignore_ascii_case("fp4")
                || s.eq_ignore_ascii_case("nvfp4")
                || s.eq_ignore_ascii_case("e2m1")
                || s == "4"
                || s.eq_ignore_ascii_case("int6")
                || s.eq_ignore_ascii_case("q6")
                || s == "6"
        })
    })
}

const DP_MAX_CACHED_GRAPHS: usize = 256;

/// Sentinel flag in `DpGatherVocabChunk.row_off`: compute only the large-strip sharded `lm_head`
/// GEMM (`<= DP_LM_HEAD_CHUNK` rows) into `dp.local_logits` without gathering to Rank 0 yet.
const DP_GATHER_GEMM_ONLY_FLAG: usize = 1usize << 63;

/// Sentinel flag in `DpGatherVocabChunk.row_off`: gather only a `<= 64`-row sub-slice already
/// populated in `dp.local_logits` (`row_off` encodes the local row offset inside `dp.local_logits`).
const DP_GATHER_SLICE_ONLY_FLAG: usize = 1usize << 62;

/// Mask stripping the `DP_GATHER_*_FLAG` control bits from `DpGatherVocabChunk.row_off`.
const DP_GATHER_ROW_OFF_MASK: usize = !(DP_GATHER_GEMM_ONLY_FLAG | DP_GATHER_SLICE_ONLY_FLAG);

/// Compact per-GPU GDDR7 scratch buffers for `B_global <= max_global_b` MoE + LM-head execution
/// (~51.5 MiB/GPU for `max_global_b = 256` on 4 GPUs, ~103 MiB/GPU for `max_global_b = 512` on 9 GPUs).
#[derive(Debug)]
pub(crate) struct DpScratch {
    /// Maximum global tokens supported across all `ep_size` GPUs in one step.
    pub max_global_b: usize,
    /// `[max_global_b, 5120]` BF16 gathered FFN/final-norm activations.
    pub h_norm_global: DeviceBuf<u16>,
    /// `[max_global_b, 384]` F32 router gate logits.
    pub gate_logits: DeviceBuf<f32>,
    /// `[max_global_b, 8]` F32 top-k routing weights.
    pub moe_weights: DeviceBuf<f32>,
    /// `[max_global_b, 8]` i32 top-k routed expert IDs.
    pub moe_indices: DeviceBuf<i32>,
    /// MoE intermediate activations: MXFP8 (`1.03125 B/elem` for `m >= 2` Swap-AB/prefill) or
    /// FP16/BF16 (`2 B/elem` for `m <= 16` fallback), stored as `u16` elements for FFI compatibility.
    pub moe_act: DeviceBuf<u16>,
    /// `[max_global_b, 2 * shared_local_inter]` BF16 sliced shared-expert gate/up output.
    pub ffn_gate: DeviceBuf<u16>,
    /// `[max_global_b, shared_local_inter]` BF16 sliced shared-expert SwiGLU activation.
    pub ffn_act: DeviceBuf<u16>,
    /// `[max_global_b, 5120]` BF16 sliced shared-expert output + Reduce-Scatter work buffer.
    pub sub_out: DeviceBuf<u16>,
    /// `[max_global_b, 5120]` F32 local routed-expert partial sums.
    pub sub_out_f32: DeviceBuf<f32>,
    /// `[max_global_b, head_local_vocab]` F32 sharded LM head output.
    pub local_logits: DeviceBuf<f32>,
    /// `[max_global_b]` u32 portable pinned output token IDs (written by `ds_p2p_sharded_sample_f32`).
    pub out_ids: UvaPinnedBuf<u32>,
    /// `[max_global_b]` f32 portable pinned inverse temperatures (`0.0` = greedy, `1/T` = Gumbel-Max).
    pub inv_temps: UvaPinnedBuf<f32>,
    /// `[max_global_b]` f32 portable pinned nucleus `top_p` cutoffs (`1.0` = full vocab, `< 1.0` = top-p).
    pub top_ps: UvaPinnedBuf<f32>,
    /// `[max_global_b]` u64 portable pinned per-row SplitMix64 seeds for exact GPU Gumbel-Max sampling.
    pub rng_seeds: UvaPinnedBuf<u64>,
    /// Cached whole-step CUDA Graphs keyed by `(rank_counts[0..16], mode_tag)`.
    pub graphs: HashMap<([u16; 16], u8), CudaGraphExec>,
    /// Cached single-stream DP-Attention DSpark greedy draft graphs keyed by `(owner_rank, draft_k)`.
    pub draft_graphs: HashMap<(usize, usize), CudaGraphExec>,
    /// Cached B=5 DP-Attention DSpark-5 probabilistic draft graphs keyed by `(owner_rank, k_steps)`.
    pub draft_prob_graphs: HashMap<(usize, usize), CudaGraphExec>,
    /// Cached multi-stream DP-Attention DSpark-5 greedy draft graphs keyed by `(rank_counts[0..16], k_steps)`.
    pub draft_batch_graphs: HashMap<([u16; 16], u8), CudaGraphExec>,
    /// Hit counts per DP-Attention multi-stream draft shape.
    pub draft_batch_hits: HashMap<([u16; 16], u8), u32>,
    /// Hit counts per `(rank_counts[0..16], mode_tag)` so we only capture shapes that repeat or are symmetric.
    pub shape_hits: HashMap<([u16; 16], u8), u32>,
    /// Local batch sizes `local_b` whose cuBLASLt heuristics/CUBINs have been pre-warmed on an idle GPU.
    pub warmed_local_b: HashSet<usize>,
    /// Global batch sizes `b_global` whose cuBLASLt heuristics/CUBINs have been pre-warmed on an idle GPU.
    pub warmed_global_b: HashSet<usize>,
    /// Same pre-warm tracking for the SM-partitioned Green Context (`gc_compute_stream` / `gc_aux_stream`).
    pub warmed_gc_local_b: HashSet<usize>,
    pub warmed_gc_global_b: HashSet<usize>,
    /// Sharded reject-verify `lm_head` row counts whose cuBLASLt CUBINs have been synced across all ranks.
    pub warmed_verify_m: HashSet<usize>,
    /// Sharded `DSpark` draft `(nb_global, block, use_direct_prob_buf)` shapes whose `lm_head` + Markov
    /// `cuBLASLt` plans have been pre-warmed on idle GPU before `ep_barrier`.
    pub warmed_draft_lm_head: HashSet<(usize, usize, bool)>,
    /// Events for multi-slice (4-slice / 8-slice) column-split `W2 + RS` overlap on `swap_stream`.
    pub ev_w2_slice: [CudaEvent; 8],
    pub ev_rs_done: CudaEvent,
    /// Events for Green-Context Dual-Batch Overlap (DBO) ping-pong between Compute and Comm partitions.
    pub ev_dbo_pack_a: CudaEvent,
    pub ev_dbo_pack_b: CudaEvent,
    pub ev_dbo_ag_a: CudaEvent,
    pub ev_dbo_ag_b: CudaEvent,
    pub ev_dbo_moe_a: CudaEvent,
    pub ev_dbo_moe_b: CudaEvent,
    pub ev_dbo_rs_a: CudaEvent,
    pub ev_dbo_rs_b: CudaEvent,
    pub ev_dbo_hc_a: CudaEvent,
    pub ev_dbo_hc_b: CudaEvent,
}

impl DpScratch {
    /// Allocates per-GPU DP-Attention MoE & LM-head scratch buffers.
    ///
    /// # Errors
    ///
    /// Propagates GDDR7 or portable-pinned allocation errors.
    pub(crate) fn alloc(
        max_global_b: usize,
        shared_local_inter: usize,
        head_local_vocab: usize,
    ) -> Result<Self> {
        let d = ds41::HIDDEN_SIZE;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let topk = ds41::NUM_EXPERTS_PER_TOK;
        // SM120 Swap-AB & prefill write MXFP8 (`inter` FP8 bytes + `inter / 32` UE8M0 scale bytes);
        // `m <= 16` fallback writes `__half` (`2 B/elem`). Sizing in bytes saves ~105 MiB/GPU at 8192!
        let moe_act_bytes = (16 * topk * inter * 2).max(max_global_b * topk * (inter + inter / 32));
        let moe_act_u16_elems = moe_act_bytes.div_ceil(2);
        let sub_out_f32 = DeviceBuf::<f32>::alloc(max_global_b * d)?;
        if max_global_b > 0 {
            check_cuda(
                // SAFETY: `sub_out_f32` is freshly allocated with `max_global_b * d` floats.
                unsafe {
                    ffi::ds_cuda_memset_async(
                        sub_out_f32.as_ptr().cast_mut().cast(),
                        0,
                        max_global_b * d * std::mem::size_of::<f32>(),
                        std::ptr::null_mut(),
                    )
                },
                "dp_scratch_zero_sub_out_f32_init",
            )?;
            check_cuda(
                // SAFETY: ensures initial zeroing on default stream completes before any non-blocking stream reads `sub_out_f32`.
                unsafe { ffi::ds_cuda_device_sync() },
                "dp_scratch_zero_sub_out_f32_sync",
            )?;
        }
        Ok(Self {
            max_global_b,
            h_norm_global: DeviceBuf::alloc(max_global_b * d)?,
            gate_logits: DeviceBuf::alloc(max_global_b * ds41::N_ROUTED_EXPERTS)?,
            moe_weights: DeviceBuf::alloc(max_global_b * topk)?,
            moe_indices: DeviceBuf::alloc(max_global_b * topk)?,
            moe_act: DeviceBuf::alloc(moe_act_u16_elems)?,
            ffn_gate: DeviceBuf::alloc(max_global_b * shared_local_inter * 2)?,
            ffn_act: DeviceBuf::alloc(max_global_b * shared_local_inter)?,
            sub_out: DeviceBuf::alloc(max_global_b * d)?,
            sub_out_f32,
            local_logits: DeviceBuf::alloc(
                max_global_b.min(DP_LM_HEAD_CHUNK) * head_local_vocab.max(1),
            )?,
            out_ids: UvaPinnedBuf::alloc(max_global_b)?,
            inv_temps: UvaPinnedBuf::alloc(max_global_b)?,
            top_ps: UvaPinnedBuf::alloc(max_global_b)?,
            rng_seeds: UvaPinnedBuf::alloc(max_global_b)?,
            graphs: HashMap::new(),
            draft_graphs: HashMap::new(),
            draft_prob_graphs: HashMap::new(),
            draft_batch_graphs: HashMap::new(),
            draft_batch_hits: HashMap::new(),
            shape_hits: HashMap::new(),
            warmed_local_b: HashSet::new(),
            warmed_global_b: HashSet::new(),
            warmed_gc_local_b: HashSet::new(),
            warmed_gc_global_b: HashSet::new(),
            warmed_verify_m: HashSet::new(),
            warmed_draft_lm_head: HashSet::new(),
            ev_w2_slice: [
                CudaEvent::new()?,
                CudaEvent::new()?,
                CudaEvent::new()?,
                CudaEvent::new()?,
                CudaEvent::new()?,
                CudaEvent::new()?,
                CudaEvent::new()?,
                CudaEvent::new()?,
            ],
            ev_rs_done: CudaEvent::new()?,
            ev_dbo_pack_a: CudaEvent::new()?,
            ev_dbo_pack_b: CudaEvent::new()?,
            ev_dbo_ag_a: CudaEvent::new()?,
            ev_dbo_ag_b: CudaEvent::new()?,
            ev_dbo_moe_a: CudaEvent::new()?,
            ev_dbo_moe_b: CudaEvent::new()?,
            ev_dbo_rs_a: CudaEvent::new()?,
            ev_dbo_rs_b: CudaEvent::new()?,
            ev_dbo_hc_a: CudaEvent::new()?,
            ev_dbo_hc_b: CudaEvent::new()?,
        })
    }
}

/// Rank-partitioned metadata for one DP-Attention multi-stream DSpark draft step (`nb in 2..=1024`).
#[derive(Debug, Clone)]
pub(crate) struct DpDsparkDraftBatchCmd {
    pub nb_global: usize,
    pub local_nb: usize,
    pub block_size: usize,
    pub k_steps: usize,
    pub rank_counts: [i32; 16],
    pub tids: Vec<u32>,
    pub pos: Vec<i32>,
    pub slots: Vec<i32>,
    pub start_pos: Vec<i32>,
    /// Initial `tok_cur` for every packed global stream `[0..nb_global]` (needed on all ranks for sharded Markov).
    pub out_ids_init: Vec<u32>,
    /// Wave 34.5/36B: True when drafting via zero-gather sharded stochastic sampler into `dp_prob_draft_local_logits`.
    pub is_prob: bool,
    /// Wave 36B: True when any stochastic stream in this chunk uses nucleus `top_p < 0.9999`.
    pub has_top_p: bool,
    /// Wave 34.5/56A: Starting stream offset inside `dp_prob_draft_h_final` for multi-chunk drafts.
    pub draft_stream_off: usize,
    /// Wave 60A: Row stride per stream persisted into `dp_prob_draft_h_final` (`== block_size`
    /// whenever `total_slots * block_size <= h_final_cap_rows`, else `k_steps`).
    pub saved_k_stride: usize,
    /// Wave 34.5: Per-stream temperatures `[nb_global]` when `is_prob` (empty for greedy).
    pub temperatures: Vec<f32>,
    /// Wave 36B: Per-stream `top_p` cutoffs `[nb_global]` when `is_prob && has_top_p` (empty otherwise).
    pub top_ps: Vec<f32>,
    /// Wave 34.5: Step-major `[k_steps * nb_global]` SplitMix64 RNG seeds when `is_prob` (empty for greedy).
    pub rng_seeds: Vec<u64>,
}

/// Per-stream descriptor for Wave 34.5/36B/40C zero-gather sharded stochastic `DSpark` + chained `SA` verification.
#[derive(Debug, Clone, Copy)]
pub(super) struct DpProbVerifyStream {
    pub stream_idx: usize,
    pub row_off: usize,
    pub k_steps: usize,
    pub draft_slot: usize,
    /// Track 40C: Number of leading neural `DSpark` draft tokens (`0` = pure point-mass `SA-16`,
    /// `dk` = `DSpark-dk` + chained `SA-16` continuation on `dk..k_steps`).
    pub dspark_k_limit: usize,
    pub draft_ids: [u32; crate::dspark_control::MAX_CHAINED_VERIFY_K],
    pub draft_q_probs: [f32; crate::dspark_control::MAX_CHAINED_VERIFY_K],
    pub draft_q_meta: [[f32; 3]; crate::dspark_control::DSPARK_MAX_K],
    pub temperature: f32,
    pub top_p: f32,
    pub rng_seed: u64,
}

/// Lockstep command for one chunk of Wave 34.5/36B/40C zero-gather sharded chained `DSpark` + `SA` reject-verify (`k_steps in 0..=15`).
#[derive(Debug, Clone)]
pub(crate) struct DpShardedRejectVerifyCmd {
    pub n_streams: usize,
    pub k_steps: usize,
    /// Draft block stride (`1`, `3`, `5`, `7`, `9`, or `11`) inside `dp_prob_draft_local_logits`.
    pub draft_block_size: usize,
    /// Wave 60A: Row stride per stream persisted inside `dp_prob_draft_h_final`
    /// (`== draft_block_size` whenever `total_slots * draft_block_size <= h_final_cap_rows`, else `k_steps`).
    pub draft_saved_k_stride: usize,
    /// Track 40C/Wave 56A: Row stride per stream in `draft_local_logits` (`draft_block_size` on the
    /// direct `C <= 64` fast path, `max_dk` on the Wave 56A recompute path, or `0` for pure `SA-16`).
    pub draft_k_stride: usize,
    /// Wave 56A: True when `draft_k_stride > 0` and draft logits must be recomputed on demand for
    /// this `<= 64`-stream chunk from `dp_prob_draft_h_final` + `draft_prev_toks` into `dp_prob_draft_local_logits`.
    pub recompute_draft_logits: bool,
    /// When `Some(base_row)`, target `h_norm` is already contiguous at `dp.h_norm_global[base_row..]`.
    pub target_contig_base: Option<usize>,
    /// Starting row in `dp.h_norm_global` per stream when `target_contig_base` is `None`.
    pub target_row_offs: Vec<usize>,
    /// When `Some(base_slot)`, draft slots are contiguous `[base_slot..base_slot + n_streams]`
    /// inside `dp_prob_draft_local_logits` (direct path) or `dp_prob_draft_h_final` (recompute path).
    pub draft_contig_slot: Option<usize>,
    /// Per-stream `draft_slot` inside `dp_prob_draft_h_final` / `dp_prob_draft_local_logits` when
    /// `draft_k_stride > 0 && draft_contig_slot.is_none()`.
    pub draft_slots: Vec<usize>,
    /// Wave 56A: Stream-major `[n_streams * draft_k_stride]` Markov `prev_tok` IDs when
    /// `recompute_draft_logits` is `true` (`u32::MAX` for pure-SA lanes or unused steps; empty otherwise).
    pub draft_prev_toks: Vec<u32>,
    /// Track 40C: Per-stream leading `DSpark` draft count `[n_streams]` (`0` = pure point-mass, `<= draft_k_stride`).
    pub dspark_k_limits: Vec<u32>,
    /// Stream-major `[n_streams * k_steps]` draft token IDs.
    pub draft_ids: Vec<u32>,
    /// Stream-major `[n_streams * k_steps]` exact `q(d_j)` probabilities (`1.0` for SA continuation `dk..k_steps`).
    pub draft_q_probs: Vec<f32>,
    /// Wave 36B: True when any stream in this chunk uses nucleus `top_p < 0.9999`.
    pub has_top_p: bool,
    /// Per-stream temperatures `[n_streams]` (`<= 1e-4` = greedy, `> 1e-4` = exact Leviathan/Chen).
    pub temperatures: Vec<f32>,
    /// Wave 36B: Per-stream `top_p` cutoffs `[n_streams]` when `has_top_p`.
    pub top_ps: Vec<f32>,
    /// Wave 36B/40C: Stream-major `[n_streams * draft_k_stride * 3]` exact `(q_max, q_tau, q_z_nuc)`
    /// when `has_top_p && draft_k_stride > 0`.
    pub draft_q_meta_3f: Vec<f32>,
    /// Per-stream SplitMix64 RNG seeds `[n_streams]`.
    pub rng_seeds: Vec<u64>,
}

/// Wave 62B: Lockstep command for one Pass 1 chunk of global-across-chunks 2-pass sharded
/// stochastic reject-verify (target-only `lm_head`, accept/bonus/point-mass sampling, and
/// deterministic rejected-row stashing into `dp_prob_draft_local_logits[stash_off..]`).
#[derive(Debug, Clone)]
pub(crate) struct DpShardedRejectVerifyPass1Cmd {
    pub n_streams: usize,
    pub k_steps: usize,
    pub draft_k_stride: usize,
    pub stash_off: usize,
    pub stash_cap: usize,
    pub target_contig_base: Option<usize>,
    pub target_row_offs: Vec<usize>,
    pub dspark_k_limits: Vec<u32>,
    pub draft_ids: Vec<u32>,
    pub draft_q_probs: Vec<f32>,
    pub has_top_p: bool,
    pub temperatures: Vec<f32>,
    pub top_ps: Vec<f32>,
    pub rng_seeds: Vec<u64>,
}

/// Wave 62B: Lockstep command for one global Pass 2 flush over `n_rej` compacted rejected DSpark rows.
#[derive(Debug, Clone)]
pub(crate) struct DpShardedRejectVerifyPass2Cmd {
    pub n_rej: usize,
    pub r_pad: usize,
    /// `[r_pad]` row indices into `dp_prob_draft_h_final` (`u32::MAX` for padding `n_rej..r_pad`).
    pub h_row_idxs: Vec<u32>,
    /// `[r_pad]` Markov `prev_tok` IDs (`u32::MAX` for padding `n_rej..r_pad`).
    pub prev_toks: Vec<u32>,
    /// `[n_rej]` original rejected step `j*` per row for bit-exact RNG.
    pub rej_steps: Vec<u32>,
    /// `[n_rej]` temperatures.
    pub temperatures: Vec<f32>,
    pub has_top_p: bool,
    /// `[n_rej]` nucleus `top_p` cutoffs when `has_top_p`.
    pub top_ps: Vec<f32>,
    /// `[n_rej * 3]` exact `(q_max, q_tau, q_z_nuc)` when `has_top_p` and draft persisted `q_meta`.
    pub rej_q_meta_3f: Vec<f32>,
    /// `[n_rej]` SplitMix64 RNG seeds.
    pub rng_seeds: Vec<u64>,
}

/// Rank-0 bookkeeping entry for one rejected stochastic DSpark row accumulated across Pass 1 chunks.
#[derive(Debug, Clone, Copy)]
struct PendingRejRow {
    stream_idx: usize,
    j_star: usize,
    h_row_idx: u32,
    prev_tok: u32,
    temperature: f32,
    top_p: f32,
    q_meta: [f32; 3],
    rng_seed: u64,
}

/// Lockstep command for one chunk of Wave 35C/36B post-L39 sparse-row `lm_head` + sampling.
#[derive(Debug, Clone)]
pub(crate) struct DpSampleEmitRowsCmd {
    /// Number of emitted rows in this chunk (`1..=DP_LM_HEAD_CHUNK`).
    pub n_rows: usize,
    /// Packed row indices in `dp.h_norm_global` to evaluate with sharded `lm_head` (empty when `contig_base.is_some()`).
    pub packed_rows: Vec<usize>,
    /// When `Some(base_row)`, `packed_rows` are contiguous `[base_row..base_row + n_rows]`.
    pub contig_base: Option<usize>,
    /// `true`: gather `[n_rows, VOCAB_SIZE]` into Rank 0's `scratch.logits`;
    /// `false`: zero-gather P2P sharded greedy / Gumbel-Max / top-p sampling.
    pub gather_to_rank0: bool,
    /// Wave 36B: `true` when any row uses nucleus `top_p < 0.9999` (`ds_p2p_sharded_sample_top_p_f32`).
    pub has_top_p: bool,
    /// `[n_rows]` inverse temperatures (`0.0` = greedy, `1/T` = stochastic) when `!gather_to_rank0`.
    pub inv_temps: Vec<f32>,
    /// `[n_rows]` nucleus `top_p` cutoffs when `!gather_to_rank0 && has_top_p`.
    pub top_ps: Vec<f32>,
    /// `[n_rows]` SplitMix64 RNG seeds when `!gather_to_rank0`.
    pub rng_seeds: Vec<u64>,
}

struct DpEmitSampleSpec<'a> {
    emit_rows: &'a [usize],
    temps: &'a [f32],
    top_ps: &'a [f32],
    rng_seeds: &'a [u64],
}

/// Rank-partitioned metadata for one DP-Attention decode / short-prefill / YOCO-prefill step.
#[derive(Debug, Clone)]
pub(crate) struct DpWorkerStepCmd {
    pub local_b: usize,
    pub b_global: usize,
    pub engram_row_off: usize,
    pub rank_counts: [i32; 16],
    pub token_ids: Vec<u32>,
    pub pos_ids: Vec<i32>,
    pub seq_slots: Vec<i32>,
    pub lm_head_mode: LmHeadMode,
    pub skip_lm_head: bool,
    pub encoder_only: bool,
    pub use_dbo: bool,
    /// Wave 38A: True when executing Mirrored-KV Narrow `TP=2/4` decode (`160 -> 80` collectives/step).
    pub narrow_tp: bool,
    pub has_top_p: bool,
    pub ctx_bucket: u8,
    pub inv_temps: Vec<f32>,
    pub top_ps: Vec<f32>,
    pub rng_seeds: Vec<u64>,
}

#[inline]
fn dp_ctx_bucket(max_pos: i32) -> u8 {
    if max_pos < 512 {
        0
    } else if max_pos < 1_024 {
        1
    } else if max_pos < 2_048 {
        2
    } else if max_pos < 8_192 {
        3
    } else if max_pos < 36_864 {
        4
    } else if max_pos < 135_168 {
        5
    } else {
        6
    }
}

#[inline]
fn dp_eff_max_ctx(ctx_bucket: u8, max_seq_len: usize) -> usize {
    match ctx_bucket {
        0 => 512.min(max_seq_len),
        1 => 1_024.min(max_seq_len),
        2 => 2_048.min(max_seq_len),
        3 => 8_192.min(max_seq_len),
        4 => 36_864.min(max_seq_len),
        5 => 135_168.min(max_seq_len),
        _ => max_seq_len,
    }
}

/// Packs `(base_mode_tag 0..=5, ctx_bucket 0..=7, use_narrow_tp, use_gc_dec)` losslessly into `u8`:
/// - bits 0..=2: `base_mode_tag` (`0..=5`)
/// - bits 3..=4: `ctx_bucket & 3`
/// - bit 5: `use_narrow_tp`
/// - bit 6: `(ctx_bucket >> 2) & 1`
/// - bit 7: `use_gc_dec`
#[inline]
fn dp_pack_mode_tag(
    base_mode_tag: u8,
    ctx_bucket: u8,
    use_narrow_tp: bool,
    use_gc_dec: bool,
) -> u8 {
    base_mode_tag
        | ((ctx_bucket & 3) << 3)
        | (u8::from(use_narrow_tp) << 5)
        | (((ctx_bucket >> 2) & 1) << 6)
        | (u8::from(use_gc_dec) << 7)
}

/// Wave 43C-1: Fast SM80+/SM120 Tensor-Core Split-K BF16->F32 router gate GEMM (`ds_cublaslt_bf16_gemm_f32`)
/// replacing scalar `ds_bf16_gate_coop_f32` for `b <= 8`. Default OFF; set `SAGE_BF16_GATE_FAST=1` to enable.
#[inline]
pub(super) fn bf16_gate_fast_env() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_BF16_GATE_FAST")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Opt-in fused PDL 384-expert top-6 backbone router megakernel (`ds_ffn_router_hc_megakernel`,
/// `SAGE_BACKBONE_ROUTER_MEGA`, default OFF; `=1` to enable). On SM120, `bf16_gate_coop_v2` +
/// `ds_moe_gate_topk` (`0.45–0.49 ms`) beats `ds_ffn_router_hc_megakernel` (`0.65–1.24 ms`).
#[inline]
fn backbone_router_mega_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_BACKBONE_ROUTER_MEGA")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

#[inline]
pub(super) fn dp_splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn dp_use_dbo(
    b_global: usize,
    rank_counts: &[i32; 16],
    ep_size: usize,
    skip_lm_head: bool,
    encoder_only: bool,
    has_cold_uva: bool,
    local_step_cap: usize,
) -> bool {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("SAGE_DBO").ok().as_deref() {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") => 0,
        Some(v) if v.eq_ignore_ascii_case("force") => 2,
        _ => 1,
    });
    if mode == 0 {
        return false;
    }
    // Wave 58C: When Wave 58A Super-Batch (`local_step_cap > 1024`) is active, 1x-weight-read
    // 100%-CUDA-graphed 2-wave strip-attention + local Shared Expert + 2-strip overlapped
    // `dspark_seed_kv` beats 2x-weight-read ungraphed DBO for `b_global = 2048..=8192`!
    // Set `SAGE_DBO=force` to explicitly opt back into legacy DBO on superbatch rigs.
    if mode == 1 && local_step_cap > 1024 {
        return false;
    }
    // Wave 23A: Never run 2x-weight-read DBO on YOCO encoder (`encoder_only`) — 2-Half
    // Sequential-Chunk `Attn/AG` + 1x-weight-read `b_global=4096` MoE + 4-slice W2||Q8-RS
    // cuts YOCO MoE weight traffic 4.0x while staying 100% CUDA-Graph captured!
    // Also disable DBO whenever cold UVA staging is active (`has_cold_uva`) so Copy Engine owns `swap_stream`.
    !encoder_only
        && !has_cold_uva
        && ep_size > 1
        && skip_lm_head
        && b_global >= 2048
        && ds41::HIDDEN_SIZE == 5120
        && ds41::NUM_EXPERTS_PER_TOK == 6
        && (0..ep_size).all(|r| rank_counts[r] >= 2)
}

#[inline]
pub(super) fn engram_use_raw_mxfp8(b_global: usize) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ENABLED.get_or_init(|| {
        !std::env::var("SAGE_ENGRAM_RAW_MXFP8").is_ok_and(|v| v == "0" || v == "false")
    });
    env_on && b_global >= 1
}

/// Wave 43B-1 / Wave 48C: Fused `K_SPLIT=1` (`640`-thread, 1-hop Direct Block-Q8 for `b = 2..16`,
/// 1-shot BF16 for `b = 1`) PCIe P2P AllReduce + Masked TopK-Sum + HC-Post + RMSNorm (`b <= 16`).
///
/// Controlled by `SAGE_FUSED_AR_NORM`:
/// - `1` (`true`/`both`, **default** since Wave 48C): fused 1-hop Q8 on BOTH Attn AR and MoE AR
///   (proven `-0.10..0.89 ms` faster across every `b = 1..16` shape on 4x RTX PRO 6000).
/// - `2` (`moe`, opt-in): fused on MoE AR ONLY.
/// - `0` (`false`/`off`, opt-out): disabled (unfused AR + HC-Post/RMSNorm).
#[inline]
fn fused_ar_norm_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("SAGE_FUSED_AR_NORM").ok().as_deref() {
            Some(v)
                if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") =>
            {
                0
            }
            Some(v) if v == "2" || v.eq_ignore_ascii_case("moe") => 2,
            _ => 1,
        },
    )
}

#[inline]
pub(super) fn fused_ar_norm_attn_enabled() -> bool {
    fused_ar_norm_mode() == 1
}

#[inline]
pub(super) fn fused_ar_norm_moe_enabled() -> bool {
    matches!(fused_ar_norm_mode(), 1 | 2)
}

/// Wave 37B: Opt-in (`SAGE_TILED_W2_RS=1`, default OFF) for tile-signaled single-batch
/// overlapped `W2 -> Ring RS` (`SGLang PR #9660`).
/// Live A/B on 4x 300 W Max-Q showed 16 spin-waiting RS CTAs steal SMs & burn TDP while W2 runs
/// (`5,043` vs `9,289 E2E` at `C=1024`), so kept opt-in while preserving 4-slice column-split W2||RS.
#[inline]
pub(super) fn tiled_w2_rs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("SAGE_TILED_W2_RS").is_ok_and(|v| v == "1" || v == "true"))
}

/// Wave 62A: Opt-in DP-Attention Outlier-16 Exact-MX W4A4 routed MoE with `2,992 B/tok`
/// packed PCIe All-Gather, `M_TILE=128` Outlier-16 W13, and `M_TILE=128` 2-pass `36 KiB` static
/// SMEM Exact-MX W2 colslice (`SAGE_MOE_OUTLIER16_W4A4=1|true`, default OFF so MoE stays on
/// native W4A8: native MXFP4 expert weights × MXFP8 activations).
#[inline]
pub(super) fn moe_outlier16_w4a4_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_MOE_OUTLIER16_W4A4")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Wave 62A: Minimum global DP batch size (`SAGE_MOE_OUTLIER16_MIN_B`, default `256`) to route
/// DP-Attention MoE through Outlier-16 W4A4 when `SAGE_MOE_OUTLIER16_W4A4=1`.
#[inline]
pub(super) fn moe_outlier16_min_b() -> usize {
    static MIN_B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_B.get_or_init(|| {
        std::env::var("SAGE_MOE_OUTLIER16_MIN_B")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(256)
    })
}

/// Wave 63A: Opt-in (`SAGE_MOE_OUTLIER16_HYBRID_W2=1`, default OFF for clean A/B comparison
/// against pure W4A4) for Hybrid `Outlier-16 W4A4 W13 -> Exact MXFP8 SwiGLU -> W4A8 W2`:
/// keeps the `2,992 B/tok` Outlier-16 PCIe All-Gather and `M_TILE=128` Outlier-16 W13 while
/// preserving full 8-bit `MXFP8` precision through quadratic SwiGLU spikes into `W4A8` W2.
#[inline]
pub(super) fn moe_outlier16_hybrid_w2_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_MOE_OUTLIER16_HYBRID_W2")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Wave 62B: Global-across-chunks 2-pass rejected-row-only sharded stochastic verify
/// (`SAGE_VERIFY_2PASS`, default ON; set `=0` or `=false` to fall back to 1-pass per-chunk recompute).
#[inline]
fn verify_2pass_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("SAGE_VERIFY_2PASS")
            .is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
    })
}

const PACKED_MXFP8_ROW_BYTES: usize =
    ds41::HIDDEN_SIZE + (ds41::HIDDEN_SIZE >> 5) + ds41::NUM_EXPERTS_PER_TOK * 8;
const PACKED_OUTLIER16_ROW_BYTES: usize =
    (((ds41::HIDDEN_SIZE >> 1) + (ds41::HIDDEN_SIZE >> 4) + 64 + ds41::NUM_EXPERTS_PER_TOK * 8)
        + 15)
        & !15;

#[inline]
fn dp_use_gc_decode(
    b_global: usize,
    ep_size: usize,
    skip_lm_head: bool,
    encoder_only: bool,
    has_cold_uva: bool,
) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ENABLED
        .get_or_init(|| std::env::var("SAGE_GC_DECODE").is_ok_and(|v| v == "1" || v == "true"));
    env_on
        && !has_cold_uva
        && ep_size > 1
        && !skip_lm_head
        && !encoder_only
        && b_global >= 1024
        && ds41::HIDDEN_SIZE == 5120
        && ds41::NUM_EXPERTS_PER_TOK == 6
}

/// Matches `use_q8_reducescatter()` in `crates/ds-cuda/csrc/ds_p2p.cu` (`SAGE_P2P_RS_BF16=1` disables Q8).
#[inline]
fn dp_use_q8_reducescatter_env() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SAGE_P2P_RS_BF16").ok().as_deref() != Some("1"))
}

/// Wave 23B / Wave 35C: `C=1` Single-Owner `TP=N` Replicated-Weight Attention + Replicated `h_hc` + 1-Shot AR.
/// Returns `Some(owner_rank)` iff exactly 1 rank has tokens (`1 <= b_global <= 16`), `!encoder_only`,
/// `ep_size in 2..=16`, and zero cold UVA experts. Works for ANY `owner_rank in 0..ep_size`.
///
/// Exact safe maximum is `16` (covering `C=1` `k=15` / `vlen=16` lossless Copy Drafts in 4-GPU `TP=4`
/// attention): `ds_cublaslt.cu`'s 4 TP GEMM kernels (`grouped_wo_a_prequant_slice`, `kslice`,
/// `strided_out`, `rmsnorm_strided_out`), `ds_hc_mixes_sinkhorn_fused_bf16`, and
/// `scratch.moe_w2_partial_f32` (`max_batch.min(16)`) all hard-cap at `m <= 16`.
#[inline]
pub(super) fn dp_single_owner_tp_rank(
    b_global: usize,
    rank_counts: &[i32; 16],
    ep_size: usize,
    max_local_batch: usize,
    encoder_only: bool,
    has_cold_uva: bool,
) -> Option<usize> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ENABLED.get_or_init(|| {
        std::env::var("SAGE_C1_TP_ATTN").map_or(true, |v| v != "0" && v != "false")
    });
    if !env_on
        || ep_size <= 1
        || ep_size > 16
        || b_global == 0
        || b_global > 16
        || b_global > max_local_batch
        || encoder_only
        || has_cold_uva
        || ds41::HIDDEN_SIZE != 5120
        || ds41::O_GROUPS != 8
        || ds41::O_LORA_RANK != 1024
        || ds41::NUM_ATTENTION_HEADS != 64
        || ds41::HEAD_DIM != 512
    {
        return None;
    }
    let mut owner: Option<usize> = None;
    for (r, &cnt) in rank_counts.iter().enumerate().take(ep_size) {
        if cnt > 0 {
            if owner.is_some() {
                return None;
            }
            owner = Some(r);
        }
    }
    owner
}

/// Optional kill-switch for `wq_b` TP sharding (independent of `wo_a + wo_b` TP + replicated `h_hc`).
#[inline]
pub(super) fn dp_use_single_owner_tp_wqb() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("SAGE_C1_TP_WQB").map_or(true, |v| v != "0" && v != "false"))
}

/// Rotated balanced partition of `total` items across `ep_size` ranks such that `owner_rank`
/// ALWAYS maps to `rot_r = 0` (`start = 0`, largest share `ceil(total / ep_size)`) -> zero local copy!
#[inline]
pub(super) fn dp_rotated_slice(
    total: usize,
    ep_size: usize,
    rank: usize,
    owner_rank: usize,
) -> (usize, usize) {
    let rot_r = (rank + ep_size - owner_rank) % ep_size;
    let base = total / ep_size;
    let rem = total % ep_size;
    let count = base + usize::from(rot_r < rem);
    let start = rot_r * base + rot_r.min(rem);
    (start, count)
}

#[inline]
fn dp_split_rank_counts(
    rank_counts: &[i32; 16],
    ep_size: usize,
) -> ([i32; 16], [i32; 16], usize, usize) {
    let mut rc_a = [0i32; 16];
    let mut rc_b = [0i32; 16];
    let mut ga = 0usize;
    let mut gb = 0usize;
    for r in 0..ep_size.min(16) {
        let a = rank_counts[r] / 2;
        let b = rank_counts[r] - a;
        rc_a[r] = a;
        rc_b[r] = b;
        ga += idx_usize(a);
        gb += idx_usize(b);
    }
    (rc_a, rc_b, ga, gb)
}

/// Wave 69A: Single-wave strip-attention ceiling (`SAGE_SINGLE_WAVE_MAX_B` optional override;
/// defaults to `attn_strip_cap`, eliminating the artificial `1024` 2-wave cliff when the
/// transient arena is sized for `1536` / `2048` while allowing instant `1024` vs `1536` vs
/// `2048` A/B sweeps without recompiling).
#[inline]
pub(crate) fn dp_single_wave_strip_limit(attn_strip_cap: usize) -> usize {
    static ENV_MAX_B: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let override_b = *ENV_MAX_B.get_or_init(|| {
        std::env::var("SAGE_SINGLE_WAVE_MAX_B")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
    });
    match override_b {
        Some(v) => attn_strip_cap.min(v),
        None => attn_strip_cap,
    }
}

#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure dispatch predicate mirroring DP step flags (skip_lm_head, encoder_only, has_cold_uva)"
)]
#[inline]
pub(super) fn dp_use_attn_ag_overlap(
    b_global: usize,
    rank_counts: &[i32; 16],
    ep_size: usize,
    skip_lm_head: bool,
    encoder_only: bool,
    has_cold_uva: bool,
    max_single_wave_b: usize,
) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ENABLED.get_or_init(|| {
        std::env::var("SAGE_ATTN_AG_OVERLAP").is_ok_and(|v| v == "1" || v == "true")
    });
    if has_cold_uva || ep_size <= 1 || ds41::HIDDEN_SIZE != 5120 || ds41::NUM_EXPERTS_PER_TOK != 6 {
        return false;
    }
    // Wave 58A: Whenever ANY rank exceeds `max_single_wave_b` (1024 in DP superbatch mode,
    // enabling `b_global = 4097..=8192` with `local_b = 1025..=2048`), ALWAYS run 2-wave
    // strip-attention (`Attn_0 -> AG_0 || Attn_1 -> AG_1`) so every attention strip stays
    // `<= max_single_wave_b` (`<= attn_strip_cap`) and feeds ONE weight-stationary MoE pass!
    let max_rank_b = (0..ep_size.min(16))
        .map(|r| idx_usize(rank_counts[r]))
        .max()
        .unwrap_or(0);
    if max_rank_b > max_single_wave_b {
        return true;
    }
    if b_global < 96 || !(0..ep_size).all(|r| rank_counts[r] >= 16) {
        return false;
    }
    // Wave 23A / Wave 26: 2-Half Sequential-Chunk Attn/AG for 21-layer YOCO cold prefill
    // (ON by default for `b_global >= 1024`; opt-out via `SAGE_YOCO_2WAVE=0`), allowing 2x128 = 256 tok/seq (`b_global=4096`) in ONE MoE pass!
    if encoder_only {
        if b_global < 1024 {
            return false;
        }
        static YOCO_AG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        return *YOCO_AG.get_or_init(|| {
            let y2w = std::env::var("SAGE_YOCO_2WAVE").map_or(true, |v| v != "0" && v != "false");
            let explicit_ag =
                std::env::var("SAGE_YOCO_ATTN_AG").is_ok_and(|v| v == "1" || v == "true");
            y2w || explicit_ag
        });
    }
    env_on && !skip_lm_head
}

/// Split per-rank counts for 2-Half Attention/AG overlap:
/// - `c <= 0`: `(0, 0)` (zero-rank guard — never produces negative `rc1`!).
/// - `c == 1`: `(1, 0)`.
/// - `c > attn_strip_cap`: exact 50% / 50% bisection (`c / 2` + `c - c / 2`) guaranteeing
///   BOTH halves stay strictly `<= attn_strip_cap` (e.g. `1536 -> 768 + 768`, `2048 -> 1024 + 1024`).
/// - `encoder_only`: exact 50% / 50% split matching 2-wave YOCO token packing.
/// - decode (`c <= attn_strip_cap`): asymmetric 62.5% / 37.5% (5/8 + 3/8, 16-row aligned).
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure helper matching 2-wave YOCO encoder vs decode split flag"
)]
#[inline]
pub(super) fn dp_split_attn_ag_counts(
    rank_counts: &[i32; 16],
    ep_size: usize,
    encoder_only: bool,
    attn_strip_cap: usize,
) -> ([i32; 16], [i32; 16], [i32; 16], [i32; 16]) {
    let mut off0 = [0i32; 16];
    let mut rc0 = [0i32; 16];
    let mut off1 = [0i32; 16];
    let mut rc1 = [0i32; 16];
    let mut cur = 0i32;
    for r in 0..ep_size.min(16) {
        let c = rank_counts[r];
        let c0 = if c <= 0 {
            0
        } else if c == 1 {
            1
        } else if idx_usize(c) > attn_strip_cap || encoder_only {
            c / 2
        } else if c >= 32 {
            let raw0 = (c * 5) / 8;
            ((raw0 + 8) & !15).clamp(16, c - 16)
        } else {
            c / 2
        };
        let c1 = (c - c0).max(0);
        off0[r] = cur;
        rc0[r] = c0;
        off1[r] = cur + c0;
        rc1[r] = c1;
        cur += c.max(0);
    }
    (off0, rc0, off1, rc1)
}

/// Returns `true` when Wave 34C coarse symmetric bucket-padded DP CUDA Graphs are enabled
/// (`SAGE_DP_GRAPH_BUCKET`, default ON).
#[inline]
pub(super) fn dp_graph_bucket_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DP_GRAPH_BUCKET")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Wave 44A: Returns `true` when symmetric Wide-DP4 & Narrow-TP4 multi-rank tail CUDA Graph
/// padding is enabled (`SAGE_DP_SYM_PAD`, default ON; set `=0` to disable).
#[inline]
fn dp_sym_pad_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DP_SYM_PAD")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Wave 44A: Returns `true` when boot pre-warming of Narrow-TP4 `C=1` graphs (`b in {1, 6, 8}`
/// across `ctx_bucket in {0, 1, 2}`) is enabled (`SAGE_DP_C1_WARMUP`, default ON; `=0` to disable).
#[inline]
fn dp_c1_warmup_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DP_C1_WARMUP")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Wave 44A: Pure predicate deciding whether Wide DP4 (`!use_narrow_tp`) should symmetrically
/// pad all `ep_n` ranks to `[dp_pad_local_b(max_rank_count, real_local_cap); ep_n]`.
///
/// When `sym_pad_enabled` is true and `max_pad <= 128`, all ranks already synchronize at AG/RS
/// so symmetric padding costs zero extra wall time while collapsing asymmetric tail shapes
/// (`[8,8,8,6]`, `[6,6,0,0]`, `[2,2,1,0]`, ...) into ~10 reusable symmetric CUDA Graphs.
#[inline]
fn dp_wide_should_bucket_pad(
    b_global: usize,
    max_rank_count: usize,
    real_local_cap: usize,
    sym_pad_enabled: bool,
) -> bool {
    if max_rank_count == 0 {
        return false;
    }
    let max_pad = dp_pad_local_b(max_rank_count, real_local_cap);
    (sym_pad_enabled && max_pad <= 128) || b_global > 32 || max_rank_count > 8
}

/// Rounds per-rank local batch size `local_b` up to a coarse symmetric CUDA Graph bucket:
/// - Exact `1..=8` (zero-waste latency for `C=1..32` and `B=6` DSpark).
/// - Coarse ladder `[16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768, 896, 1024, ...]`
///   clamped to `local_cap` so dynamic variable-length traffic hits cached symmetric graphs ~100%!
#[inline]
pub(super) fn dp_pad_local_b(local_b: usize, local_cap: usize) -> usize {
    let b = local_b.min(local_cap);
    if b <= 8 {
        return b;
    }
    const LADDER: &[usize] = &[
        16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792,
        2048,
    ];
    for &bucket in LADDER {
        if b <= bucket {
            return bucket.min(local_cap);
        }
    }
    local_cap
}

/// Wave 38A: Coarse CUDA-Graph bucket ladder for Mirrored-KV Narrow `TP=2/4` decode (`b_global > 16`).
/// Every bucket is divisible by both 2 and 4 so balanced/nearly-balanced batches share symmetric graphs.
#[inline]
fn narrow_tp_pad_b(b: usize, cap: usize) -> usize {
    let b = b.min(cap);
    if b <= 16 {
        return b;
    }
    const LADDER: &[usize] = &[20, 24, 32, 48, 64, 96, 128, 192, 256];
    for &bucket in LADDER {
        if b <= bucket {
            return bucket.min(cap);
        }
    }
    cap
}

/// Wave 39B / Wave 43C-1: Maximum `b_global` eligible for Mirrored-KV Narrow `TP=2/4` decode.
/// Default `64` (keeps `c1..c8` on Narrow TP4 and routes `c16+` to faster Wide DP4; overrideable
/// via `SAGE_NARROW_TP_MAX_B`, clamped to `256` for Narrow TP kernel/bucket bounds).
#[inline]
fn narrow_tp_max_b_env() -> usize {
    static MAX_B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_B.get_or_init(|| {
        std::env::var("SAGE_NARROW_TP_MAX_B")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(64, |v| v.min(256))
    })
}

/// Wave 39B / Wave 43B-1: Maximum concurrent unique sequence slots eligible for Mirrored-KV
/// Narrow `TP=2/4` decode. Default `32` (matching `NARROW_MAX_SLOTS = 32`; overrideable via
/// `SAGE_NARROW_TP_MAX_SLOTS`, clamped to `narrow_max_slots`).
#[inline]
fn narrow_tp_max_slots_env() -> usize {
    static MAX_SLOTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_SLOTS.get_or_init(|| {
        std::env::var("SAGE_NARROW_TP_MAX_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(32)
    })
}

/// Wave 39B / Wave 44A: Computes bucket-padded `(exec_rank_counts, exec_rank_offsets, target_b)` for Narrow TP.
///
/// - Single active rank `r_only`: places all `target_b - b_global` tail dummies on `r_only` so
///   every `b` in a bucket shares ONE single-owner CUDA Graph (NEVER inflating `C=1 copy_draft`!).
/// - Balanced multi-rank (`max_rank_count <= target_b / ep_n`): pads symmetrically across ranks.
/// - Skewed multi-rank (`n_active >= 2`): when `sym_pad` is enabled (`SAGE_DP_SYM_PAD=1`) and
///   `sym_b = narrow_tp_pad_b(max_rank_count * ep_n, narrow_cap)` fits symmetrically across `ep_n`,
///   pads symmetrically to `[sym_b / ep_n; ep_n]` so tail transitions (`[8,8,16,16]`, `[8,8,8,16]`,
///   `[0,8,8,8]`) reuse the cached `[16;4]` / `[8;4]` graphs with zero tail captures; otherwise
///   appends `target_b - b_global` tail dummies onto rank `ep_n - 1`.
#[inline]
fn narrow_tp_pad_rank_counts_with_sym(
    rank_counts: [i32; 16],
    rank_offsets: [usize; 16],
    b_global: usize,
    max_rank_count: usize,
    ep_n: usize,
    narrow_cap: usize,
    sym_pad: bool,
) -> ([i32; 16], [usize; 16], usize) {
    let target_b = narrow_tp_pad_b(b_global, narrow_cap);
    let mut exec_rc = rank_counts;
    let mut exec_ro = rank_offsets;
    let mut n_active = 0usize;
    let mut single_rank = 0usize;
    for r in 0..ep_n {
        if exec_rc[r] > 0 {
            n_active += 1;
            single_rank = r;
        }
    }
    if n_active == 1 {
        let extra = target_b.saturating_sub(b_global);
        exec_rc[single_rank] += count_i32(extra);
        let mut off = 0usize;
        for r in 0..ep_n {
            exec_ro[r] = off;
            off += idx_usize(exec_rc[r]);
        }
        (exec_rc, exec_ro, target_b)
    } else if target_b.is_multiple_of(ep_n) && max_rank_count <= target_b / ep_n {
        let padded_local = target_b / ep_n;
        for r in 0..ep_n {
            exec_rc[r] = count_i32(padded_local);
            exec_ro[r] = r * padded_local;
        }
        (exec_rc, exec_ro, target_b)
    } else if sym_pad && n_active >= 2 {
        let sym_b = narrow_tp_pad_b(max_rank_count.saturating_mul(ep_n), narrow_cap);
        if sym_b.is_multiple_of(ep_n) && max_rank_count <= sym_b / ep_n {
            let padded_local = sym_b / ep_n;
            for r in 0..ep_n {
                exec_rc[r] = count_i32(padded_local);
                exec_ro[r] = r * padded_local;
            }
            (exec_rc, exec_ro, sym_b)
        } else {
            let extra = target_b.saturating_sub(b_global);
            exec_rc[ep_n - 1] += count_i32(extra);
            (exec_rc, exec_ro, target_b)
        }
    } else {
        let extra = target_b.saturating_sub(b_global);
        exec_rc[ep_n - 1] += count_i32(extra);
        (exec_rc, exec_ro, target_b)
    }
}

/// Legacy Narrow-TP rank-count padding wrapper (`sym_pad = false`).
#[cfg(test)]
#[inline]
fn narrow_tp_pad_rank_counts(
    rank_counts: [i32; 16],
    rank_offsets: [usize; 16],
    b_global: usize,
    max_rank_count: usize,
    ep_n: usize,
    narrow_cap: usize,
) -> ([i32; 16], [usize; 16], usize) {
    narrow_tp_pad_rank_counts_with_sym(
        rank_counts,
        rank_offsets,
        b_global,
        max_rank_count,
        ep_n,
        narrow_cap,
        false,
    )
}

/// Wave 38A: Maximum total P2P bytes copied during one `Wide -> Narrow` consolidation step (`150 MiB`).
const NARROW_CONSOLIDATE_MAX_BYTES: usize = 150 * 1024 * 1024;
/// Wave 38A: Consecutive Narrow-eligible steps required before `Wide -> Narrow` P2P consolidation (`H = 4`).
const NARROW_CONSOLIDATE_HYSTERESIS: u8 = 4;

#[inline]
pub(super) fn dp_graph_key(
    rank_counts: &[i32; 16],
    ep_size: usize,
    mode_tag: u8,
) -> ([u16; 16], u8) {
    let mut k = [0u16; 16];
    for r in 0..ep_size.min(16) {
        k[r] = u16::try_from(rank_counts[r].max(0)).unwrap_or(u16::MAX);
    }
    (k, mode_tag)
}

#[inline]
pub(super) fn is_symmetric_counts(rank_counts: &[i32; 16], ep_size: usize) -> bool {
    if ep_size <= 1 {
        return true;
    }
    let c0 = rank_counts[0];
    // Symmetric full batch (e.g. [16,16,16,16], [32,32,32,32], [64,64,64,64]) OR single-owner batch (e.g. [1,0,0,0], [6,0,0,0]).
    let all_equal = c0 > 0 && (1..ep_size).all(|r| rank_counts[r] == c0);
    let non_zero = (0..ep_size).filter(|&r| rank_counts[r] > 0).count();
    all_equal || non_zero == 1
}

/// RAII guard for Rank-0 multi-GPU cuBLASLt micro-autotuning on idle warmup streams.
struct CublasLtAutotuneGuard(bool);

impl CublasLtAutotuneGuard {
    fn enter(allow: bool) -> Self {
        if allow {
            // SAFETY: thread-local flag in `ds_cublaslt.cu`; only enabled on Rank 0's idle
            // non-capturing warmup stream (`select_best_lt_algo` also re-checks stream capture).
            unsafe {
                ffi::ds_cublaslt_set_allow_autotune(1);
            }
        }
        Self(allow)
    }
}

impl Drop for CublasLtAutotuneGuard {
    fn drop(&mut self) {
        if self.0 {
            // SAFETY: resets thread-local flag in `ds_cublaslt.cu`.
            unsafe {
                ffi::ds_cublaslt_set_allow_autotune(0);
            }
        }
    }
}

impl Gb300ModelRunner {
    /// Returns whether true arbitrary-N DP-Attention (`DP=N`) is active on this runner.
    #[inline]
    #[must_use]
    pub const fn dp_attn_enabled(&self) -> bool {
        self.dp_attn_enabled
    }

    /// Returns whether the most recent DP-Attention step actually overlapped `dspark_seed_kv` on `aux_stream`.
    #[inline]
    #[must_use]
    pub const fn last_dp_step_seeded_dspark(&self) -> bool {
        self.last_dp_step_seeded_dspark
    }

    /// Maximum concurrent streams supported by Wave 34.5 zero-gather DP-Attention sharded stochastic
    /// batched `DSpark`-5 (`0` if disabled or single-GPU, up to `256` on multi-GPU DP-Attention).
    #[inline]
    #[must_use]
    pub fn dp_prob_dspark_max_streams(&self) -> usize {
        if self.dp_attn_enabled && self.ep_size > 1 {
            self.dspark.as_ref().map_or(0, |d| d.dp_prob_max_streams)
        } else {
            0
        }
    }

    /// Effective maximum concurrent streams for batched stochastic (`temp > 0, top_p == 1.0`)
    /// `DSpark`-5 decode: up to `256` on DP-Attention, or `DSPARK_MAX_PROB_BATCH_STREAMS` (`8`) fallback.
    #[inline]
    #[must_use]
    pub fn prob_dspark_max_streams(&self) -> usize {
        self.dp_prob_dspark_max_streams()
            .max(super::DSPARK_MAX_PROB_BATCH_STREAMS)
    }

    /// Maps a global scheduler sequence slot to `(owner_rank, local_slot)`.
    #[inline]
    #[must_use]
    pub(super) const fn dp_slot_owner(&self, global_slot: usize) -> (usize, usize) {
        if self.dp_attn_enabled && self.ep_size > 1 {
            (global_slot % self.ep_size, global_slot / self.ep_size)
        } else {
            (0, global_slot)
        }
    }

    /// Pre-warms every cuBLASLt heuristic plan & lazy CUBIN module for `(local_b, b_global)` on this
    /// rank's IDLE GPU BEFORE Layer 0 launches any P2P Ring collective.
    ///
    /// Prevents AB-BA deadlocks where one GPU acquires `libcublasLt`'s global mutex and synchronizes
    /// its context during lazy heuristic/CUBIN loading while another GPU is spinning in a P2P Ring!
    pub(super) fn warm_dp_cublaslt_plans(&mut self, local_b: usize, b_global: usize) -> Result<()> {
        self.warm_dp_cublaslt_plans_on(local_b, b_global, false)
    }

    pub(super) fn warm_dp_cublaslt_plans_on(
        &mut self,
        local_b: usize,
        b_global: usize,
        use_gc: bool,
    ) -> Result<()> {
        let (need_local, need_global) = match self.dp_scratch.as_ref() {
            Some(dp) => {
                let (wl, wg) = if use_gc {
                    (&dp.warmed_gc_local_b, &dp.warmed_gc_global_b)
                } else {
                    (&dp.warmed_local_b, &dp.warmed_global_b)
                };
                (
                    local_b > 0 && !wl.contains(&local_b),
                    b_global > 0 && !wg.contains(&b_global),
                )
            }
            None => return Ok(()),
        };
        if !need_local && !need_global {
            return Ok(());
        }
        let Some(l0) = self.layers.first() else {
            return Ok(());
        };
        // Wave 30B: On Rank 0 for high-batch shapes (`local_b >= 512`, i.e. `C=2048..8192`),
        // enable cuBLASLt micro-autotuning on the idle warmup stream so winning algos are
        // cached in the process-wide `lt_disk_cache()` and persisted to `cublaslt-sm120-v1.bin`
        // before peer ranks warm their idle GPUs.
        let _autotune_guard = CublasLtAutotuneGuard::enter(self.ep_rank == 0 && local_b >= 512);
        let dp = self.dp_scratch.as_ref().expect("checked Some");
        let d = count_i32(ds41::HIDDEN_SIZE);
        let (st_main, st_aux) = if use_gc {
            (&self.gc_compute_stream, &self.gc_aux_stream)
        } else {
            (&self.stream, &self.aux_stream)
        };
        let s = st_main.raw();
        let aux = st_aux.raw();

        if need_local {
            let b = count_i32(local_b);
            let qr_kv_stride = count_i32(l0.wq_a_kv.n);
            let group_in_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS;
            // SAFETY: dummy plan-warmup GEMMs on idle scratch buffers sized for `local_b <= scratch.max_batch`.
            unsafe {
                if !l0.wq_a_kv.weight.is_empty() {
                    let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.h_norm.as_ptr(),
                        l0.wq_a_kv.weight.as_ptr(),
                        l0.wq_a_kv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        b,
                        count_i32(l0.wq_a_kv.n),
                        count_i32(l0.wq_a_kv.k),
                        s,
                    );
                }
                if !l0.wq_b.weight.is_empty() {
                    let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.qr_norm.as_ptr(),
                        l0.wq_b.weight.as_ptr(),
                        l0.wq_b.scale_swizzled.as_ptr(),
                        self.scratch.q.as_ptr().cast_mut(),
                        b,
                        count_i32(l0.wq_b.n),
                        count_i32(l0.wq_b.k),
                        s,
                    );
                    let _ = ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        self.scratch.qr.as_ptr(),
                        qr_kv_stride,
                        l0.q_norm.as_ptr(),
                        l0.wq_b.weight.as_ptr(),
                        l0.wq_b.scale_swizzled.as_ptr(),
                        self.scratch.q.as_ptr().cast_mut(),
                        b,
                        count_i32(l0.wq_b.n),
                        count_i32(l0.wq_b.k),
                        ds41::RMS_NORM_EPS,
                        s,
                    );
                }
                if !l0.wo_a.weight.is_empty() {
                    let _ = ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        l0.wo_a.weight.as_ptr(),
                        l0.wo_a.scale_swizzled.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        b,
                        count_i32(ds41::O_GROUPS),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(group_in_dim),
                        s,
                    );
                }
                if !l0.wo_b.weight.is_empty() {
                    let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        l0.wo_b.weight.as_ptr(),
                        l0.wo_b.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        b,
                        count_i32(l0.wo_b.n),
                        count_i32(l0.wo_b.k),
                        s,
                    );
                }
                // Wave 61A / 64A / 68: Pre-warm WHT-16 NVFP4 `wq_a_kv` / `wq_b` / `wo_a` / `wo_b`
                // + strided `idx.wq_b` cuBLASLt plans on idle `s` BEFORE `ep_barrier`!
                if let Some(nv) = l0.wq_a_kv.nvfp4_for_m(local_b) {
                    let _ = ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                        self.scratch.h_norm.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        b,
                        count_i32(l0.wq_a_kv.n),
                        count_i32(l0.wq_a_kv.k),
                        nv.alpha,
                        s,
                    );
                }
                if let Some(nv) = l0.wq_b.nvfp4_for_m(local_b) {
                    let _ = ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                        self.scratch.qr.as_ptr(),
                        qr_kv_stride,
                        l0.q_norm.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        self.scratch.q.as_ptr().cast_mut(),
                        b,
                        count_i32(l0.wq_b.n),
                        count_i32(l0.wq_b.k),
                        ds41::RMS_NORM_EPS,
                        nv.alpha,
                        s,
                    );
                    if let Some(idx_l) = self.layers.iter().find(|l| l.indexer.is_some())
                        && let Some(ref idx) = idx_l.indexer
                    {
                        let _ = ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            idx_l.q_norm.as_ptr(),
                            idx.wq_b.weight.as_ptr(),
                            idx.wq_b.scale_swizzled.as_ptr(),
                            self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                            b,
                            count_i32(idx.wq_b.n),
                            count_i32(idx.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        );
                    }
                }
                if let Some(nv) = l0.wo_a.nvfp4_for_m(local_b) {
                    let _ = ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                        self.scratch.q.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        b,
                        count_i32(ds41::O_GROUPS),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(group_in_dim),
                        nv.alpha,
                        s,
                    );
                }
                if let Some(nv) = l0.wo_b.nvfp4_for_m(local_b) {
                    let _ = ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        b,
                        count_i32(l0.wo_b.n),
                        count_i32(l0.wo_b.k),
                        nv.alpha,
                        s,
                    );
                }
                // Wave 38A / Wave 39B: Pre-warm TP-sliced `wq_b` (`N = my_h_count * 512`), `wo_a` (`o_groups = my_g_count`),
                // and `wo_b_tp` / K-sliced `wo_b` on idle GPU before `ep_barrier` for Mirrored-KV Narrow `TP=2/4`!
                if (self.ep_size == 2 || self.ep_size == 4)
                    && local_b <= narrow_tp_max_b_env().min(self.scratch.max_batch)
                {
                    let my_h_start = (ds41::NUM_ATTENTION_HEADS * self.ep_rank) / self.ep_size;
                    let my_h_count = ds41::NUM_ATTENTION_HEADS / self.ep_size;
                    let my_g_start = (ds41::O_GROUPS * self.ep_rank) / self.ep_size;
                    let my_g_count = ds41::O_GROUPS / self.ep_size;
                    let n_start = my_h_start * ds41::HEAD_DIM;
                    let n_len = my_h_count * ds41::HEAD_DIM;
                    let pad_k_q = ((ds41::Q_LORA_RANK >> 5) + 3) / 4 * 4;
                    let wq_b_w_off = n_start * ds41::Q_LORA_RANK;
                    let wq_b_sf_off = (n_start >> 7) * (pad_k_q >> 2) * 512;
                    let pad_k16_q = ((ds41::Q_LORA_RANK >> 4) + 3) / 4 * 4;
                    let wq_b_nv_w_off = n_start * (ds41::Q_LORA_RANK / 2);
                    let wq_b_nv_sf_off = (n_start >> 7) * (pad_k16_q >> 2) * 512;
                    let pad_k_woa = ((group_in_dim >> 5) + 3) / 4 * 4;
                    let wo_a_w_off = my_g_start * ds41::O_LORA_RANK * group_in_dim;
                    let wo_a_sf_off =
                        ((my_g_start * ds41::O_LORA_RANK) >> 7) * (pad_k_woa >> 2) * 512;
                    let wo_a_nv_w_off = my_g_start * ds41::O_LORA_RANK * (group_in_dim / 2);
                    let wo_a_nv_sf_off = my_g_start * ds41::O_LORA_RANK * (group_in_dim / 16);

                    if !l0.wq_b.weight.is_empty() {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.scratch.qr_norm.as_ptr(),
                            l0.wq_b.weight.as_ptr().add(wq_b_w_off),
                            l0.wq_b.scale_swizzled.as_ptr().add(wq_b_sf_off),
                            self.scratch.q.as_ptr().cast_mut(),
                            b,
                            count_i32(n_len),
                            count_i32(l0.wq_b.k),
                            s,
                        );
                        let _ = ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            l0.q_norm.as_ptr(),
                            l0.wq_b.weight.as_ptr().add(wq_b_w_off),
                            l0.wq_b.scale_swizzled.as_ptr().add(wq_b_sf_off),
                            self.scratch.q.as_ptr().cast_mut(),
                            b,
                            count_i32(n_len),
                            count_i32(l0.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        );
                    }
                    if n_start.is_multiple_of(128)
                        && n_len.is_multiple_of(128)
                        && let Some(nv) = l0.wq_b.nvfp4_for_m(local_b)
                    {
                        let _ = ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            l0.q_norm.as_ptr(),
                            nv.weight.as_ptr().add(wq_b_nv_w_off),
                            nv.scale_swizzled.as_ptr().add(wq_b_nv_sf_off),
                            self.scratch.q.as_ptr().cast_mut(),
                            b,
                            count_i32(n_len),
                            count_i32(l0.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            nv.alpha,
                            s,
                        );
                    }
                    if !l0.wo_a.weight.is_empty() {
                        let _ = ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                            l0.wo_a.weight.as_ptr().add(wo_a_w_off),
                            l0.wo_a.scale_swizzled.as_ptr().add(wo_a_sf_off),
                            self.scratch.o_lora.as_ptr().cast_mut(),
                            b,
                            count_i32(my_g_count),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(group_in_dim),
                            s,
                        );
                    }
                    if let Some(nv) = l0.wo_a.nvfp4_for_m(local_b) {
                        let _ = ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                            self.scratch.q.as_ptr(),
                            nv.weight.as_ptr().add(wo_a_nv_w_off),
                            nv.scale_swizzled.as_ptr().add(wo_a_nv_sf_off),
                            self.scratch.o_lora.as_ptr().cast_mut(),
                            b,
                            count_i32(my_g_count),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(group_in_dim),
                            nv.alpha,
                            s,
                        );
                    }
                    if let Some(ref w_tp) = l0.wo_b_tp {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.scratch.o_lora.as_ptr(),
                            w_tp.weight.as_ptr(),
                            w_tp.scale_swizzled.as_ptr(),
                            self.scratch.sub_out.as_ptr().cast_mut(),
                            b,
                            count_i32(w_tp.n),
                            count_i32(w_tp.k),
                            s,
                        );
                    } else if !l0.wo_b.weight.is_empty() {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_kslice(
                            self.scratch.o_lora.as_ptr(),
                            l0.wo_b.weight.as_ptr(),
                            l0.wo_b.scale_swizzled.as_ptr(),
                            self.scratch.sub_out.as_ptr().cast_mut(),
                            b,
                            count_i32(l0.wo_b.n),
                            count_i32(l0.wo_b.k),
                            count_i32(my_g_start * ds41::O_LORA_RANK),
                            count_i32(my_g_count * ds41::O_LORA_RANK),
                            s,
                        );
                    }
                }
                if local_b > 8 {
                    let _ = ffi::ds_cublaslt_bf16_gemm_f32(
                        self.scratch.h_norm.as_ptr(),
                        l0.gate_weight.as_ptr(),
                        self.scratch.gate_logits.as_ptr().cast_mut(),
                        b,
                        count_i32(ds41::N_ROUTED_EXPERTS),
                        d,
                        s,
                    );
                }
                if self.dp_shared_full {
                    // Wave 34C: Pre-warm local un-sliced Shared Expert GEMMs (`M = local_b`)
                    // on idle `aux` stream so `CE_AG || SharedExpert` never triggers lazy cuBLASLt
                    // plan loading mid-P2P collective.
                    if !l0.shared_w13.weight.is_empty() {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                            self.scratch.h_norm.as_ptr(),
                            l0.shared_w13.weight.as_ptr(),
                            l0.shared_w13.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            b,
                            count_i32(l0.shared_w13.n),
                            count_i32(l0.shared_w13.k),
                            aux,
                        );
                    }
                    if !l0.shared_w2.weight.is_empty() {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            l0.shared_w2.weight.as_ptr(),
                            l0.shared_w2.scale_swizzled.as_ptr(),
                            self.scratch.sub_out.as_ptr().cast_mut(),
                            b,
                            count_i32(l0.shared_w2.n),
                            count_i32(l0.shared_w2.k),
                            aux,
                        );
                    }
                    if let Some(nv) = l0.shared_w13.nvfp4_for_m(local_b) {
                        let _ = ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                            self.scratch.h_norm.as_ptr(),
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            b,
                            count_i32(l0.shared_w13.n),
                            count_i32(l0.shared_w13.k),
                            nv.alpha,
                            aux,
                        );
                    }
                    if let Some(nv) = l0.shared_w2.nvfp4_for_m(local_b) {
                        let _ = ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                            dp.ffn_gate.as_ptr(),
                            b,
                            count_i32(l0.shared_w2.k),
                            ds41::SWIGLU_LIMIT,
                            aux,
                        );
                        let _ = ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            self.scratch.sub_out.as_ptr().cast_mut(),
                            b,
                            count_i32(l0.shared_w2.n),
                            count_i32(l0.shared_w2.k),
                            nv.alpha,
                            aux,
                        );
                    }
                }
                if let Some(eng_l) = self.layers.iter().find(|l| l.engram.is_some())
                    && let Some(ref eng) = eng_l.engram
                {
                    let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.engram_emb_ptr_at(eng.layer_hash_idx, 0),
                        eng.wkv.weight.as_ptr(),
                        eng.wkv.scale_swizzled.as_ptr(),
                        self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                        b,
                        count_i32(eng.wkv.n),
                        count_i32(eng.wkv.k),
                        s,
                    );
                    let (a_fp8_raw, a_sf_raw) =
                        self.engram_raw_mxfp8_ptrs_at(eng.layer_hash_idx, local_b, 0);
                    let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_raw_mxfp8(
                        a_fp8_raw,
                        a_sf_raw,
                        eng.wkv.weight.as_ptr(),
                        eng.wkv.scale_swizzled.as_ptr(),
                        self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                        b,
                        count_i32(eng.wkv.n),
                        count_i32(eng.wkv.k),
                        s,
                    );
                }
                if let Some(idx_l) = self
                    .layers
                    .iter()
                    .find(|l| l.indexer.is_some() && l.compressor.is_some())
                {
                    if let Some(ref comp) = idx_l.compressor {
                        let _ = ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            comp.wkv.as_ptr(),
                            self.scratch.comp_kv_f32.as_ptr().cast_mut(),
                            b,
                            count_i32(ds41::HEAD_DIM),
                            d,
                            aux,
                        );
                    }
                    if let Some(ref idx) = idx_l.indexer {
                        if let Some(ref wk) = idx.wk {
                            let _ = ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.comp_latent.as_ptr(),
                                wk.as_ptr(),
                                self.scratch.idx_k_raw_f32.as_ptr().cast_mut(),
                                b,
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::HEAD_DIM),
                                aux,
                            );
                        }
                        let _ = ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            idx.weights_proj.as_ptr(),
                            self.scratch.idx_w_f32.as_ptr().cast_mut(),
                            b,
                            count_i32(ds41::INDEX_N_HEADS),
                            d,
                            aux,
                        );
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            idx.wq_b.weight.as_ptr(),
                            idx.wq_b.scale_swizzled.as_ptr(),
                            self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                            b,
                            count_i32(idx.wq_b.n),
                            count_i32(idx.wq_b.k),
                            s,
                        );
                    }
                }
                if let Some(ref dsp) = self.dspark {
                    if super::batch_size_overlaps_dspark_seed(local_b) {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                            dsp.main_hidden.as_ptr(),
                            dsp.main_proj.weight.as_ptr(),
                            dsp.main_proj.scale_swizzled.as_ptr(),
                            dsp.main_x_raw.as_ptr().cast_mut(),
                            b,
                            count_i32(dsp.main_proj.n),
                            count_i32(dsp.main_proj.k),
                            aux,
                        );
                        let _ = ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_aux(
                            dsp.main_x_raw.as_ptr(),
                            dsp.main_norm.as_ptr(),
                            dsp.main_kv_proj.weight.as_ptr(),
                            dsp.main_kv_proj.scale_swizzled.as_ptr(),
                            dsp.main_kv_raw.as_ptr().cast_mut(),
                            b,
                            count_i32(dsp.main_kv_proj.n),
                            count_i32(dsp.main_kv_proj.k),
                            ds41::RMS_NORM_EPS,
                            aux,
                        );
                    } else if local_b > 1024 {
                        // Wave 69A: Single-wave `local_b in 1025..=2048` seeds DSpark KV in two
                        // `<= 1024` strips reusing `dsp.main_x_raw` / `dsp.main_kv_raw` (`max_batch`);
                        // pre-warm both strip widths on idle `aux` BEFORE `ep_barrier` / capture!
                        let h0 = local_b / 2;
                        let h1 = local_b - h0;
                        for sb in [h0, h1] {
                            if super::batch_size_overlaps_dspark_seed(sb) {
                                let sb_i = count_i32(sb);
                                let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                                    dsp.main_hidden.as_ptr(),
                                    dsp.main_proj.weight.as_ptr(),
                                    dsp.main_proj.scale_swizzled.as_ptr(),
                                    dsp.main_x_raw.as_ptr().cast_mut(),
                                    sb_i,
                                    count_i32(dsp.main_proj.n),
                                    count_i32(dsp.main_proj.k),
                                    aux,
                                );
                                let _ = ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_aux(
                                    dsp.main_x_raw.as_ptr(),
                                    dsp.main_norm.as_ptr(),
                                    dsp.main_kv_proj.weight.as_ptr(),
                                    dsp.main_kv_proj.scale_swizzled.as_ptr(),
                                    dsp.main_kv_raw.as_ptr().cast_mut(),
                                    sb_i,
                                    count_i32(dsp.main_kv_proj.n),
                                    count_i32(dsp.main_kv_proj.k),
                                    ds41::RMS_NORM_EPS,
                                    aux,
                                );
                            }
                            if h1 == h0 {
                                break;
                            }
                        }
                    }
                }
            }
        }

        if need_global {
            let bg = count_i32(b_global);
            // SAFETY: dummy plan-warmup GEMMs on idle DP scratch buffers sized for `b_global <= dp.max_global_b`.
            unsafe {
                if !l0.shared_w13.weight.is_empty() {
                    if b_global >= 16 {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_moe_prequant_aux(
                            l0.shared_w13.weight.as_ptr(),
                            l0.shared_w13.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            bg,
                            count_i32(l0.shared_w13.n),
                            count_i32(l0.shared_w13.k),
                            aux,
                        );
                    } else {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                            dp.h_norm_global.as_ptr(),
                            l0.shared_w13.weight.as_ptr(),
                            l0.shared_w13.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            bg,
                            count_i32(l0.shared_w13.n),
                            count_i32(l0.shared_w13.k),
                            aux,
                        );
                    }
                }
                if !l0.shared_w2.weight.is_empty() {
                    let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        l0.shared_w2.weight.as_ptr(),
                        l0.shared_w2.scale_swizzled.as_ptr(),
                        dp.sub_out.as_ptr().cast_mut(),
                        bg,
                        count_i32(l0.shared_w2.n),
                        count_i32(l0.shared_w2.k),
                        aux,
                    );
                }
                // Wave 61A / 64A: Pre-warm global-batch WHT-16 NVFP4 shared expert plans on idle `aux`.
                if let Some(nv) = l0.shared_w13.nvfp4_for_m(b_global) {
                    let _ = ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                        dp.h_norm_global.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        dp.ffn_gate.as_ptr().cast_mut(),
                        bg,
                        count_i32(l0.shared_w13.n),
                        count_i32(l0.shared_w13.k),
                        nv.alpha,
                        aux,
                    );
                }
                if let Some(nv) = l0.shared_w2.nvfp4_for_m(b_global) {
                    let _ = ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                        dp.ffn_gate.as_ptr(),
                        bg,
                        count_i32(l0.shared_w2.k),
                        ds41::SWIGLU_LIMIT,
                        aux,
                    );
                    let _ = ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        dp.sub_out.as_ptr().cast_mut(),
                        bg,
                        count_i32(l0.shared_w2.n),
                        count_i32(l0.shared_w2.k),
                        nv.alpha,
                        aux,
                    );
                }
                // Wave 38A / Wave 39B: Pre-warm TP-sliced `shared_w13_tp` / `shared_w2_tp`
                // and global router GEMM (`b_global <= narrow_tp_max_b_env()`) before `ep_barrier`!
                if (self.ep_size == 2 || self.ep_size == 4)
                    && b_global <= narrow_tp_max_b_env().min(self.scratch.max_batch)
                {
                    let sw13 = l0.shared_w13_tp.as_ref().unwrap_or(&l0.shared_w13);
                    let sw2 = l0.shared_w2_tp.as_ref().unwrap_or(&l0.shared_w2);
                    if let Some(nv) = sw13.nvfp4_for_m(b_global) {
                        let _ = ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                            dp.h_norm_global.as_ptr(),
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            bg,
                            count_i32(sw13.n),
                            count_i32(sw13.k),
                            nv.alpha,
                            aux,
                        );
                    } else {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            sw13.weight.as_ptr(),
                            sw13.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            bg,
                            count_i32(sw13.n),
                            count_i32(sw13.k),
                            aux,
                        );
                    }
                    if let Some(nv) = sw2.nvfp4_for_m(b_global) {
                        let _ = ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                            dp.ffn_gate.as_ptr(),
                            bg,
                            count_i32(sw2.k),
                            ds41::SWIGLU_LIMIT,
                            aux,
                        );
                        let _ = ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            dp.sub_out.as_ptr().cast_mut(),
                            bg,
                            count_i32(sw2.n),
                            count_i32(sw2.k),
                            nv.alpha,
                            aux,
                        );
                    } else {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            sw2.weight.as_ptr(),
                            sw2.scale_swizzled.as_ptr(),
                            dp.sub_out.as_ptr().cast_mut(),
                            bg,
                            count_i32(sw2.n),
                            count_i32(sw2.k),
                            aux,
                        );
                    }
                    if b_global > 8 {
                        let _ = ffi::ds_cublaslt_bf16_gemm_f32(
                            dp.h_norm_global.as_ptr(),
                            l0.gate_weight.as_ptr(),
                            dp.gate_logits.as_ptr().cast_mut(),
                            bg,
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        );
                    }
                }
                if b_global > 8 && b_global < 16 {
                    let _ = ffi::ds_cublaslt_bf16_gemm_f32(
                        dp.h_norm_global.as_ptr(),
                        l0.gate_weight.as_ptr(),
                        dp.gate_logits.as_ptr().cast_mut(),
                        bg,
                        count_i32(ds41::N_ROUTED_EXPERTS),
                        d,
                        s,
                    );
                }
                if b_global <= super::DSPARK_MAX_BATCH_TOKENS
                    && let Some(ref dsp) = self.dspark
                    && let Some(dlayer) = dsp.layers.first()
                {
                    let _ = ffi::ds_cublaslt_bf16_gemm_f32(
                        dp.h_norm_global.as_ptr(),
                        dlayer.gate_weight.as_ptr(),
                        dp.gate_logits.as_ptr().cast_mut(),
                        bg,
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        d,
                        s,
                    );
                    if b_global >= 16 {
                        let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_moe_prequant_aux(
                            dlayer.shared_w13.weight.as_ptr(),
                            dlayer.shared_w13.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            bg,
                            count_i32(dlayer.shared_w13.n),
                            count_i32(dlayer.shared_w13.k),
                            aux,
                        );
                    }
                    if local_b > 8 && local_b <= self.scratch.attn_strip_cap {
                        let _ = ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            dlayer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            count_i32(local_b),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            d,
                            s,
                        );
                    }
                    // Pre-warm Tensor-Core DSpark Markov head GEMM (`beta=1.0`, `ldc = block * head_local_vocab`)
                    // on idle GPU before any P2P Ring collective to prevent cuBLASLt AB-BA deadlocks.
                    if self.head_weight.is_some() {
                        let dp_local_logits_rows =
                            dp.local_logits.len() / self.head_local_vocab.max(1);
                        for &blk in &[
                            ds41::DSPARK_BLOCK_SIZE,
                            7,
                            9,
                            crate::dspark_control::DSPARK_MAX_K,
                        ] {
                            if !b_global.is_multiple_of(blk) {
                                continue;
                            }
                            let nb_est = b_global / blk;
                            let m_head_shard = dsp.markov_head_shard_ptr(self.head_vocab_offset);
                            let row_stride = count_i32(blk * self.head_local_vocab);
                            let chunk_streams = (dp_local_logits_rows / blk)
                                .clamp(1, super::DSPARK_DP_CHUNK_MAX_STREAMS);
                            let mut s_off = 0usize;
                            while s_off < nb_est {
                                let cur_s = (nb_est - s_off).min(chunk_streams);
                                if cur_s >= 8 {
                                    let _ = ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                                        dsp.markov_emb_tmp.as_ptr(),
                                        m_head_shard,
                                        dp.local_logits.as_ptr().cast_mut(),
                                        count_i32(cur_s),
                                        count_i32(self.head_local_vocab),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        row_stride,
                                        s,
                                    );
                                }
                                s_off += cur_s;
                            }
                        }
                    }
                }
                if super::cert_lm_head_backbone_enabled()
                    && b_global <= super::PROGRESSIVE_LM_HEAD_MAX_M.min(512)
                    && let Some(ref prog) = self.progressive_lm_head
                {
                    let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        prog.w_mxfp8.as_ptr(),
                        prog.w_scale_swizzled.as_ptr(),
                        prog.ws_coarse_bf16.as_ptr().cast_mut(),
                        bg,
                        count_i32(self.head_local_vocab),
                        d,
                        s,
                    );
                }
                if b_global == 1
                    && self.dspark.is_some()
                    && super::dspark_mxfp8_head_enabled()
                    && self.head_local_vocab.is_multiple_of(8)
                    && let Some(ref prog) = self.progressive_lm_head
                    && prog.w_mxfp8.len() >= self.head_local_vocab * ds41::HIDDEN_SIZE
                {
                    // Pre-warm single-stream DSpark MXFP8 draft `lm_head` (`rows in {5, 7}`) on
                    // an idle GPU before `ep_barrier` so P2P draft never stalls on cuBLASLt JIT.
                    for rows in [ds41::DSPARK_BLOCK_SIZE, 7usize] {
                        if rows <= dp.max_global_b
                            && rows <= super::PROGRESSIVE_LM_HEAD_MAX_M
                            && prog.ws_coarse_bf16.len() >= rows * self.head_local_vocab
                        {
                            let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                dp.h_norm_global.as_ptr(),
                                prog.w_mxfp8.as_ptr(),
                                prog.w_scale_swizzled.as_ptr(),
                                prog.ws_coarse_bf16.as_ptr().cast_mut(),
                                count_i32(rows),
                                count_i32(self.head_local_vocab),
                                d,
                                s,
                            );
                        }
                    }
                }
                if let Some(ref head) = self.head_weight {
                    let full_c = b_global.min(DP_LM_HEAD_CHUNK);
                    let rem_c = b_global % DP_LM_HEAD_CHUNK;
                    let gather_c = b_global.min(self.scratch.max_batch.min(64));
                    for cur in [full_c, rem_c, gather_c] {
                        if cur > 0 {
                            let _ = ffi::ds_cublaslt_bf16_gemm_f32(
                                dp.h_norm_global.as_ptr(),
                                head.as_ptr(),
                                dp.local_logits.as_ptr().cast_mut(),
                                count_i32(cur),
                                count_i32(self.head_local_vocab),
                                d,
                                s,
                            );
                        }
                    }
                    if target_lm_head_mxfp8_env()
                        && self.head_local_vocab.is_multiple_of(32)
                        && let Some(ref prog) = self.progressive_lm_head
                        && prog.w_mxfp8.len() >= self.head_local_vocab * ds41::HIDDEN_SIZE
                    {
                        for cur in [full_c, rem_c, gather_c] {
                            if cur >= 32
                                && cur <= dp.max_global_b
                                && cur <= super::PROGRESSIVE_LM_HEAD_MAX_M
                                && prog.ws_coarse_bf16.len() >= cur * self.head_local_vocab
                            {
                                let _ = ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                    dp.h_norm_global.as_ptr(),
                                    prog.w_mxfp8.as_ptr(),
                                    prog.w_scale_swizzled.as_ptr(),
                                    prog.ws_coarse_bf16.as_ptr().cast_mut(),
                                    count_i32(cur),
                                    count_i32(self.head_local_vocab),
                                    d,
                                    s,
                                );
                            }
                        }
                    }
                }
            }
        }

        st_main.sync()?;
        st_aux.sync()?;
        if let Some(ref mut dp_mut) = self.dp_scratch {
            let (wl, wg) = if use_gc {
                (
                    &mut dp_mut.warmed_gc_local_b,
                    &mut dp_mut.warmed_gc_global_b,
                )
            } else {
                (&mut dp_mut.warmed_local_b, &mut dp_mut.warmed_global_b)
            };
            if need_local {
                wl.insert(local_b);
            }
            if need_global {
                wg.insert(b_global);
            }
        }
        Ok(())
    }

    fn warm_dp_dbo_plans(
        &mut self,
        local_b: usize,
        b_global: usize,
        rank_counts: &[i32; 16],
        ep_size: usize,
    ) -> Result<()> {
        let full_local_warm = if local_b <= self.scratch.attn_strip_cap {
            local_b
        } else {
            0
        };
        self.warm_dp_cublaslt_plans_on(full_local_warm, b_global, true)?;
        let (rc_a, rc_b, ga, gb) = dp_split_rank_counts(rank_counts, ep_size);
        let la = idx_usize(rc_a[self.ep_rank]);
        let lb2 = idx_usize(rc_b[self.ep_rank]);
        self.warm_dp_cublaslt_plans_on(la, ga, true)?;
        if lb2 != la || gb != ga {
            self.warm_dp_cublaslt_plans_on(lb2, gb, true)?;
        }
        Ok(())
    }

    fn warm_dp_dbo_plans_synced(
        &mut self,
        local_b: usize,
        b_global: usize,
        rank_counts: &[i32; 16],
        ep_size: usize,
    ) -> Result<()> {
        let autotune_sync = rank_counts[0] >= 512;
        if autotune_sync
            && self.ep_rank != 0
            && let Some(ref bar) = self.ep_barrier
        {
            bar.wait();
        }
        let warm_res = self.warm_dp_dbo_plans(local_b, b_global, rank_counts, ep_size);
        if autotune_sync
            && self.ep_rank == 0
            && let Some(ref bar) = self.ep_barrier
        {
            bar.wait();
        }
        if let Some(ref bar) = self.ep_barrier {
            bar.wait();
        }
        warm_res
    }

    fn warm_dp_step_plans(
        &mut self,
        warm_local_b: usize,
        b_global: usize,
        extra_dspark_local_b: usize,
        attn_ag_halves: Option<(usize, usize)>,
        use_gc: bool,
    ) -> Result<()> {
        // Wave 58A / 69A: In 2-wave strip-attention (`local_b > strip_limit`), never launch
        // full-size local warmup GEMMs into the transient arena; warm `b_global` plus the
        // two strip sizes `(h0, h1)` (`<= strip_limit <= attn_strip_cap`) instead.
        let strip_limit = dp_single_wave_strip_limit(self.scratch.attn_strip_cap);
        let safe_local_b = if attn_ag_halves.is_some() && warm_local_b > strip_limit {
            0
        } else {
            warm_local_b
        };
        self.warm_dp_cublaslt_plans_on(safe_local_b, b_global, use_gc)?;
        if extra_dspark_local_b > 0
            && extra_dspark_local_b != safe_local_b
            && extra_dspark_local_b <= self.scratch.attn_strip_cap
        {
            self.warm_dp_cublaslt_plans_on(extra_dspark_local_b, 0, use_gc)?;
        }
        if let Some((h0, h1)) = attn_ag_halves {
            self.warm_dp_cublaslt_plans_on(h0, 0, use_gc)?;
            if h1 != h0 {
                self.warm_dp_cublaslt_plans_on(h1, 0, use_gc)?;
            }
        }
        Ok(())
    }

    fn warm_dp_step_plans_synced(
        &mut self,
        warm_local_b: usize,
        b_global: usize,
        extra_dspark_local_b: usize,
        rank0_local_b: i32,
        attn_ag_halves: Option<(usize, usize)>,
        use_gc: bool,
    ) -> Result<()> {
        let autotune_sync = rank0_local_b >= 512;
        if autotune_sync
            && self.ep_rank != 0
            && let Some(ref bar) = self.ep_barrier
        {
            bar.wait();
        }
        let warm_res = self.warm_dp_step_plans(
            warm_local_b,
            b_global,
            extra_dspark_local_b,
            attn_ag_halves,
            use_gc,
        );
        if autotune_sync
            && self.ep_rank == 0
            && let Some(ref bar) = self.ep_barrier
        {
            bar.wait();
        }
        if let Some(ref bar) = self.ep_barrier {
            bar.wait();
        }
        warm_res
    }

    /// Records the EP=N Ring All-Gather -> Routed MXFP4 MoE + Sliced Shared Expert -> Ring Reduce-Scatter
    /// portion of layer `lid` across all `ep_size` GPUs for `b_global` tokens.
    pub(super) fn record_layer_moe_dp(
        &self,
        lid: usize,
        b_global: usize,
        rank_counts: &[i32; 16],
        stream: &CudaStream,
        moe_prof: Option<&[CudaEvent; 6]>,
    ) -> Result<()> {
        self.record_layer_moe_dp_streams(
            lid,
            b_global,
            rank_counts,
            stream,
            &self.aux_stream,
            &self.swap_stream,
            false,
            false,
            moe_prof,
        )
    }

    /// Wave 62A / 63A: Single shared predicate gating Outlier-16 Exact-MX (`2,992 B/tok` AG +
    /// `M_TILE=128` W13, with pure W4A4 W2 or Wave 63A Hybrid MXFP8 W2) across BOTH single-wave
    /// and 2-wave `use_attn_ag` strip-attention.
    #[inline]
    fn dp_use_outlier16_w4a4(&self, b_global: usize, has_cold_uva: bool) -> bool {
        (moe_outlier16_w4a4_enabled() || moe_outlier16_hybrid_w2_enabled())
            && self.ep_size > 1
            && b_global >= 16
            && b_global >= moe_outlier16_min_b()
            && self.dp_shared_full
            && !has_cold_uva
            && self.expert_layout.local_inter.is_multiple_of(128)
            && ds41::HIDDEN_SIZE == 5120
            && ds41::NUM_EXPERTS_PER_TOK == 6
    }

    #[expect(clippy::too_many_arguments, clippy::too_many_lines)]
    fn record_layer_moe_dp_streams(
        &self,
        lid: usize,
        b_global: usize,
        rank_counts: &[i32; 16],
        stream: &CudaStream,
        aux_stream: &CudaStream,
        comm_stream: &CudaStream,
        use_4slice_gc: bool,
        skip_ag: bool,
        moe_prof: Option<&[CudaEvent; 6]>,
    ) -> Result<()> {
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for DP-Attention")?;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();
        let layer = &self.layers[lid];
        let n_loaded = count_i32(layer.n_routed_experts);
        let shared_inter = count_i32(layer.shared_w2.k);

        let local_b = idx_usize(rank_counts[self.ep_rank]);
        // On 4x RTX PRO 6000 (`uva_expert_slab.is_none()`), keep `b_global >= 16` packed MXFP8 unchanged.
        // On `<4`-GPU rigs with cold UVA experts, keep `b_global <= MAX_CPU_SPLIT_B` (16) on the BF16
        // path so `dp.h_norm_global` feeds both Layer `l+1` Router Lookahead and AVX-512 `q*` CPU split!
        let min_packed_b = if layer.uva_expert_slab.is_some() {
            super::MAX_CPU_SPLIT_B + 1
        } else {
            16
        };
        let use_packed_mxfp8 = b_global >= min_packed_b
            && ds41::HIDDEN_SIZE == 5120
            && ds41::NUM_EXPERTS_PER_TOK == 6
            && self.ep_size > 1;
        let use_outlier16 = self.dp_use_outlier16_w4a4(b_global, self.loaded_uva_experts > 0);
        let use_outlier16_hybrid_w2 = use_outlier16 && moe_outlier16_hybrid_w2_enabled();
        let mut local_shared_overlap_ran = false;

        if use_packed_mxfp8 {
            // High-concurrency DP=N path (B_global > 32):
            // 1. Local Router Gate + TopK ONLY on this rank's `local_b` tokens (N x less router compute!).
            // 2. Pack local `h_norm[local_b, 5120]` -> MXFP8+routes (`5,328 B/tok`) or Outlier-16+routes
            //    (`2,992 B/tok`, Wave 62A) directly into this rank's slice of `dp.h_norm_global`.
            // 3. Compact PCIe 5.0 Ring All-Gather (`ds_p2p_allgather_var_bytes`).
            //    Wave 34C (`dp_shared_full`): launch `CE_AG` on `comm_stream` (0 SMs) CONCURRENTLY while
            //    `aux_stream` zeroes `dp.sub_out` and runs full local `SharedExpert(scratch.h_norm)` on
            //    ONLY this rank's `local_b` rows (writing `shared_out` back into dead `scratch.h_norm`)!
            // 4. Unpack into contiguous prequant scratch + `dp.moe_{indices,weights}` -> feed SM120 `moe_prefill_w13`.
            let packed_row_bytes = if use_outlier16 {
                PACKED_OUTLIER16_ROW_BYTES
            } else {
                PACKED_MXFP8_ROW_BYTES
            };
            let overlap_local_shared = self.dp_shared_full && !skip_ag;
            if !skip_ag {
                let mut my_tok_off = 0usize;
                for r in 0..self.ep_rank {
                    my_tok_off += idx_usize(rank_counts[r]);
                }
                if local_b > 0 {
                    check_cuda(
                        // SAFETY: live device buffers sized for `local_b <= scratch.max_batch`.
                        unsafe {
                            if local_b <= 8 && !bf16_gate_fast_env() {
                                ffi::ds_bf16_gate_coop_f32(
                                    self.scratch.h_norm.as_ptr(),
                                    layer.gate_weight.as_ptr(),
                                    self.scratch.gate_logits.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(ds41::N_ROUTED_EXPERTS),
                                    d,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    self.scratch.h_norm.as_ptr(),
                                    layer.gate_weight.as_ptr(),
                                    self.scratch.gate_logits.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(ds41::N_ROUTED_EXPERTS),
                                    d,
                                    s,
                                )
                            }
                        },
                        "dp_local_moe_gate_proj",
                    )?;
                    check_cuda(
                        // SAFETY: live device buffers sized for `local_b`.
                        unsafe {
                            ffi::ds_moe_gate_topk(
                                self.scratch.gate_logits.as_ptr(),
                                layer.gate_bias.as_ptr(),
                                self.scratch.moe_weights.as_ptr().cast_mut(),
                                self.scratch.moe_indices.as_ptr().cast_mut(),
                                count_i32(local_b),
                                count_i32(ds41::N_ROUTED_EXPERTS),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                ds41::ROUTED_SCALING_FACTOR,
                                s,
                            )
                        },
                        "dp_local_moe_gate_topk",
                    )?;
                    check_cuda(
                        // SAFETY: `dp.h_norm_global` has `10,240 B/tok >= packed_row_bytes`; writing in-place at `my_tok_off`.
                        unsafe {
                            let dst_u8 = dp
                                .h_norm_global
                                .as_ptr()
                                .cast::<u8>()
                                .cast_mut()
                                .add(my_tok_off * packed_row_bytes);
                            if use_outlier16 {
                                ffi::ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
                                    self.scratch.h_norm.as_ptr(),
                                    self.scratch.moe_indices.as_ptr(),
                                    self.scratch.moe_weights.as_ptr(),
                                    dst_u8,
                                    count_i32(local_b),
                                    d,
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    s,
                                )
                            } else {
                                ffi::ds_moe_pack_bf16_to_mxfp8_routes(
                                    self.scratch.h_norm.as_ptr(),
                                    self.scratch.moe_indices.as_ptr(),
                                    self.scratch.moe_weights.as_ptr(),
                                    dst_u8,
                                    count_i32(local_b),
                                    d,
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    s,
                                )
                            }
                        },
                        if use_outlier16 {
                            "dp_pack_outlier16_routes"
                        } else {
                            "dp_pack_mxfp8_routes"
                        },
                    )?;
                }
                if overlap_local_shared {
                    // Fork 0-SM Copy-Engine Ring AG on `comm_stream` while `aux_stream` executes
                    // `memset(dp.sub_out) + local SharedExpert(scratch.h_norm -> scratch.h_norm)`!
                    dp.ev_dbo_pack_a.record(stream)?;
                    dp.ev_dbo_pack_a.wait_on(comm_stream)?;
                    check_cuda(
                        // SAFETY: in-place Ring AG (`local_src = null`) over `b_global * packed_row_bytes` inside `dp.h_norm_global`.
                        unsafe {
                            ffi::ds_p2p_allgather_var_bytes(
                                count_i32(self.ep_rank),
                                std::ptr::null(),
                                dp.h_norm_global.as_ptr().cast::<u8>().cast_mut(),
                                rank_counts.as_ptr(),
                                count_i32(packed_row_bytes),
                                comm_stream.raw(),
                            )
                        },
                        if use_outlier16 {
                            "dp_p2p_allgather_outlier16_routes_ce_overlap"
                        } else {
                            "dp_p2p_allgather_mxfp8_routes_ce_overlap"
                        },
                    )?;
                    dp.ev_dbo_ag_a.record(comm_stream)?;

                    self.ev_fork_shared.record(stream)?;
                    self.ev_fork_shared.wait_on(aux_stream)?;
                    // Wave 41A: Opt-in `SAGE_RS_NULL_WORK=1` skips zeroing `[b_global, 5120]` BF16
                    // and passes `work_bf16 = null` (`HAS_WORK = false`) to Q8-RS.
                    static RS_NULL_WORK_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let rs_null_work_env = *RS_NULL_WORK_ENV.get_or_init(|| {
                        std::env::var("SAGE_RS_NULL_WORK")
                            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    });
                    let q8_rs_null_work_ok = rs_null_work_env
                        && self.ep_size > 1
                        && b_global >= 64
                        && dp_use_q8_reducescatter_env()
                        && (ds41::HIDDEN_SIZE & 31) == 0
                        && (!tiled_w2_rs_enabled() || use_outlier16);
                    if !q8_rs_null_work_ok {
                        check_cuda(
                            // SAFETY: zeroes `[b_global, 5120]` BF16 so BF16/Q8 RS reduces ONLY routed `dp.sub_out_f32`.
                            // Previous layer's `ev_rs_done.wait_on(stream)` strictly preceded `ev_fork_shared`.
                            unsafe {
                                ffi::ds_cuda_memset_async(
                                    dp.sub_out.as_ptr().cast_mut().cast(),
                                    0,
                                    b_global * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>(),
                                    aux_stream.raw(),
                                )
                            },
                            "dp_zero_sub_out_for_local_shared",
                        )?;
                    }
                    if local_b > 0 {
                        check_cuda(
                            // SAFETY: `scratch.h_norm` is read-only here (already packed into `dp.h_norm_global`).
                            unsafe {
                                if let Some(nv) = layer.shared_w13.nvfp4_for_m(local_b) {
                                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                                        self.scratch.h_norm.as_ptr(),
                                        nv.weight.as_ptr(),
                                        nv.scale_swizzled.as_ptr(),
                                        dp.ffn_gate.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        count_i32(layer.shared_w13.n),
                                        count_i32(layer.shared_w13.k),
                                        nv.alpha,
                                        aux_stream.raw(),
                                    )
                                } else if local_b == 1 {
                                    ffi::ds_fp8_block32_gemm_bf16(
                                        self.scratch.h_norm.as_ptr(),
                                        layer.shared_w13.weight.as_ptr(),
                                        layer.shared_w13.scale.as_ptr(),
                                        dp.ffn_gate.as_ptr().cast_mut(),
                                        1,
                                        count_i32(layer.shared_w13.n),
                                        count_i32(layer.shared_w13.k),
                                        aux_stream.raw(),
                                    )
                                } else {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                                        self.scratch.h_norm.as_ptr(),
                                        layer.shared_w13.weight.as_ptr(),
                                        layer.shared_w13.scale_swizzled.as_ptr(),
                                        dp.ffn_gate.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        count_i32(layer.shared_w13.n),
                                        count_i32(layer.shared_w13.k),
                                        aux_stream.raw(),
                                    )
                                }
                            },
                            "dp_local_shared_w13_overlap",
                        )?;
                        let local_w2_nv = layer.shared_w2.nvfp4_for_m(local_b);
                        check_cuda(
                            // SAFETY: live device buffers on `aux_stream`.
                            unsafe {
                                if local_w2_nv.is_some() {
                                    ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                                        dp.ffn_gate.as_ptr(),
                                        count_i32(local_b),
                                        shared_inter,
                                        ds41::SWIGLU_LIMIT,
                                        aux_stream.raw(),
                                    )
                                } else if local_b == 1 {
                                    ffi::ds_swiglu_stacked_bf16(
                                        dp.ffn_gate.as_ptr(),
                                        dp.ffn_act.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        shared_inter,
                                        ds41::SWIGLU_LIMIT,
                                        aux_stream.raw(),
                                    )
                                } else {
                                    ffi::ds_swiglu_stacked_mxfp8_aux(
                                        dp.ffn_gate.as_ptr(),
                                        count_i32(local_b),
                                        shared_inter,
                                        ds41::SWIGLU_LIMIT,
                                        aux_stream.raw(),
                                    )
                                }
                            },
                            "dp_local_shared_swiglu_overlap",
                        )?;
                        check_cuda(
                            // SAFETY: writes local `[local_b, 5120]` BF16 shared output into dead `scratch.h_norm`,
                            // strictly ordered after `shared_w13` on `aux_stream`.
                            unsafe {
                                if let Some(nv) = local_w2_nv {
                                    ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                                        nv.weight.as_ptr(),
                                        nv.scale_swizzled.as_ptr(),
                                        self.scratch.h_norm.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        count_i32(layer.shared_w2.n),
                                        count_i32(layer.shared_w2.k),
                                        nv.alpha,
                                        aux_stream.raw(),
                                    )
                                } else if local_b == 1 {
                                    ffi::ds_fp8_block32_gemm_bf16(
                                        dp.ffn_act.as_ptr(),
                                        layer.shared_w2.weight.as_ptr(),
                                        layer.shared_w2.scale.as_ptr(),
                                        self.scratch.h_norm.as_ptr().cast_mut(),
                                        1,
                                        count_i32(layer.shared_w2.n),
                                        count_i32(layer.shared_w2.k),
                                        aux_stream.raw(),
                                    )
                                } else {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                        layer.shared_w2.weight.as_ptr(),
                                        layer.shared_w2.scale_swizzled.as_ptr(),
                                        self.scratch.h_norm.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        count_i32(layer.shared_w2.n),
                                        count_i32(layer.shared_w2.k),
                                        aux_stream.raw(),
                                    )
                                }
                            },
                            "dp_local_shared_w2_overlap",
                        )?;
                    }
                    self.ev_join_ffn.record(aux_stream)?;
                    dp.ev_dbo_ag_a.wait_on(stream)?;
                    local_shared_overlap_ran = true;
                } else {
                    check_cuda(
                        // SAFETY: in-place Ring AG (`local_src = null`) over `b_global * packed_row_bytes` inside `dp.h_norm_global`.
                        unsafe {
                            ffi::ds_p2p_allgather_var_bytes(
                                count_i32(self.ep_rank),
                                std::ptr::null(),
                                dp.h_norm_global.as_ptr().cast::<u8>().cast_mut(),
                                rank_counts.as_ptr(),
                                count_i32(packed_row_bytes),
                                s,
                            )
                        },
                        if use_outlier16 {
                            "dp_p2p_allgather_outlier16_routes"
                        } else {
                            "dp_p2p_allgather_mxfp8_routes"
                        },
                    )?;
                }
            }
            if let Some(ev) = moe_prof {
                ev[0].record(stream)?;
            }
            check_cuda(
                // SAFETY: unpacks `[b_global, packed_row_bytes]` into internal prequant scratch + `dp.moe_{indices,weights}`.
                unsafe {
                    if use_outlier16 {
                        ffi::ds_moe_unpack_nvfp4_outlier16_routes(
                            dp.h_norm_global.as_ptr().cast::<u8>(),
                            dp.moe_indices.as_ptr().cast_mut(),
                            dp.moe_weights.as_ptr().cast_mut(),
                            count_i32(b_global),
                            d,
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            s,
                        )
                    } else {
                        ffi::ds_moe_unpack_mxfp8_routes(
                            dp.h_norm_global.as_ptr().cast::<u8>(),
                            dp.moe_indices.as_ptr().cast_mut(),
                            dp.moe_weights.as_ptr().cast_mut(),
                            count_i32(b_global),
                            d,
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            s,
                        )
                    }
                },
                if use_outlier16 {
                    "dp_unpack_outlier16_routes"
                } else {
                    "dp_unpack_mxfp8_routes"
                },
            )?;
            if let Some(ev) = moe_prof {
                ev[1].record(stream)?;
            }

            if !local_shared_overlap_ran {
                // Wave 58C: When `skip_ag && self.dp_shared_full` (2-wave strip-attention Super-Batch
                // & 2-wave YOCO), every rank's `self.scratch.h_norm[0..local_b]` is STILL intact!
                // Run local `SharedExpert` on ONLY this rank's `local_b` rows on `aux_stream`
                // behind `W13` (4x less Shared Expert compute on Rank 0, ZERO `dp.sub_out` memset,
                // and `HAS_WORK = false` `Q8-RS`!), split into `(h0, h1)` strips matching
                // `dp_split_attn_ag_counts` whenever `local_b > strip_limit` so cuBLASLt plans are
                // already pre-warmed on `aux_stream`.
                if skip_ag && self.dp_shared_full {
                    self.ev_fork_shared.record(stream)?;
                    self.ev_fork_shared.wait_on(aux_stream)?;
                    static RS_NULL_WORK_SKIPAG_ENV: std::sync::OnceLock<bool> =
                        std::sync::OnceLock::new();
                    let rs_null_work_env = *RS_NULL_WORK_SKIPAG_ENV.get_or_init(|| {
                        std::env::var("SAGE_RS_NULL_WORK")
                            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    });
                    let q8_rs_null_work_ok = rs_null_work_env
                        && self.ep_size > 1
                        && b_global >= 64
                        && dp_use_q8_reducescatter_env()
                        && (ds41::HIDDEN_SIZE & 31) == 0
                        && (!tiled_w2_rs_enabled() || use_outlier16);
                    if !q8_rs_null_work_ok {
                        check_cuda(
                            // SAFETY: zeroes `[b_global, 5120]` BF16 when fallback BF16/tiled RS reads `dp.sub_out`.
                            unsafe {
                                ffi::ds_cuda_memset_async(
                                    dp.sub_out.as_ptr().cast_mut().cast(),
                                    0,
                                    b_global * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>(),
                                    aux_stream.raw(),
                                )
                            },
                            "dp_zero_sub_out_for_2wave_local_shared",
                        )?;
                    }
                    if local_b > 0 {
                        let strip_limit = dp_single_wave_strip_limit(self.scratch.attn_strip_cap);
                        let strips: [(usize, usize); 2] = if local_b > strip_limit {
                            let c0 = local_b / 2;
                            [(0, c0), (c0, local_b - c0)]
                        } else {
                            [(0, local_b), (local_b, 0)]
                        };
                        for (row_off, sb) in strips {
                            if sb == 0 {
                                continue;
                            }
                            // SAFETY: `scratch.h_norm` holds `>= row_off + sb` BF16 rows, read-only until `shared_w2` overwrites in-place after `shared_w13` finishes on `aux_stream`.
                            let h_ptr = unsafe {
                                self.scratch
                                    .h_norm
                                    .as_ptr()
                                    .add(row_off * ds41::HIDDEN_SIZE)
                            };
                            check_cuda(
                                unsafe {
                                    if let Some(nv) = layer.shared_w13.nvfp4_for_m(sb) {
                                        ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                                            h_ptr,
                                            nv.weight.as_ptr(),
                                            nv.scale_swizzled.as_ptr(),
                                            dp.ffn_gate.as_ptr().cast_mut(),
                                            count_i32(sb),
                                            count_i32(layer.shared_w13.n),
                                            count_i32(layer.shared_w13.k),
                                            nv.alpha,
                                            aux_stream.raw(),
                                        )
                                    } else if sb == 1 {
                                        ffi::ds_fp8_block32_gemm_bf16(
                                            h_ptr,
                                            layer.shared_w13.weight.as_ptr(),
                                            layer.shared_w13.scale.as_ptr(),
                                            dp.ffn_gate.as_ptr().cast_mut(),
                                            1,
                                            count_i32(layer.shared_w13.n),
                                            count_i32(layer.shared_w13.k),
                                            aux_stream.raw(),
                                        )
                                    } else {
                                        ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                                            h_ptr,
                                            layer.shared_w13.weight.as_ptr(),
                                            layer.shared_w13.scale_swizzled.as_ptr(),
                                            dp.ffn_gate.as_ptr().cast_mut(),
                                            count_i32(sb),
                                            count_i32(layer.shared_w13.n),
                                            count_i32(layer.shared_w13.k),
                                            aux_stream.raw(),
                                        )
                                    }
                                },
                                "dp_2wave_local_shared_w13",
                            )?;
                            let sb_w2_nv = layer.shared_w2.nvfp4_for_m(sb);
                            check_cuda(
                                unsafe {
                                    if sb_w2_nv.is_some() {
                                        ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                                            dp.ffn_gate.as_ptr(),
                                            count_i32(sb),
                                            shared_inter,
                                            ds41::SWIGLU_LIMIT,
                                            aux_stream.raw(),
                                        )
                                    } else if sb == 1 {
                                        ffi::ds_swiglu_stacked_bf16(
                                            dp.ffn_gate.as_ptr(),
                                            dp.ffn_act.as_ptr().cast_mut(),
                                            count_i32(sb),
                                            shared_inter,
                                            ds41::SWIGLU_LIMIT,
                                            aux_stream.raw(),
                                        )
                                    } else {
                                        ffi::ds_swiglu_stacked_mxfp8_aux(
                                            dp.ffn_gate.as_ptr(),
                                            count_i32(sb),
                                            shared_inter,
                                            ds41::SWIGLU_LIMIT,
                                            aux_stream.raw(),
                                        )
                                    }
                                },
                                "dp_2wave_local_shared_swiglu",
                            )?;
                            check_cuda(
                                unsafe {
                                    if let Some(nv) = sb_w2_nv {
                                        ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                                            nv.weight.as_ptr(),
                                            nv.scale_swizzled.as_ptr(),
                                            h_ptr.cast_mut(),
                                            count_i32(sb),
                                            count_i32(layer.shared_w2.n),
                                            count_i32(layer.shared_w2.k),
                                            nv.alpha,
                                            aux_stream.raw(),
                                        )
                                    } else if sb == 1 {
                                        ffi::ds_fp8_block32_gemm_bf16(
                                            dp.ffn_act.as_ptr(),
                                            layer.shared_w2.weight.as_ptr(),
                                            layer.shared_w2.scale.as_ptr(),
                                            h_ptr.cast_mut(),
                                            1,
                                            count_i32(layer.shared_w2.n),
                                            count_i32(layer.shared_w2.k),
                                            aux_stream.raw(),
                                        )
                                    } else {
                                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                            layer.shared_w2.weight.as_ptr(),
                                            layer.shared_w2.scale_swizzled.as_ptr(),
                                            h_ptr.cast_mut(),
                                            count_i32(sb),
                                            count_i32(layer.shared_w2.n),
                                            count_i32(layer.shared_w2.k),
                                            aux_stream.raw(),
                                        )
                                    }
                                },
                                "dp_2wave_local_shared_w2",
                            )?;
                        }
                    }
                    self.ev_join_ffn.record(aux_stream)?;
                    local_shared_overlap_ran = true;
                } else {
                    // Fork aux_stream for shared expert reading pre-quantized `(a_fp8, a_sf)` directly!
                    // When `dp_shared_full && skip_ag` (2-wave YOCO), only Rank 0 computes the full shared
                    // expert while Ranks 1..N zero `dp.sub_out` so RS produces the exact 1.0x shared sum.
                    self.ev_fork_shared.record(stream)?;
                    self.ev_fork_shared.wait_on(aux_stream)?;
                    if self.dp_shared_full && self.ep_rank != 0 {
                        check_cuda(
                            unsafe {
                                ffi::ds_cuda_memset_async(
                                    dp.sub_out.as_ptr().cast_mut().cast(),
                                    0,
                                    b_global * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>(),
                                    aux_stream.raw(),
                                )
                            },
                            "dp_shared_zero_nonrank0_aux",
                        )?;
                    } else {
                        check_cuda(
                            // SAFETY: `a_fp8` is read-only across `aux_stream` (`shared_w13`) and `main_stream` (`moe_prefill_w13`).
                            unsafe {
                                if let Some(nv) = layer.shared_w13.nvfp4_for_m(b_global) {
                                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_moe_prequant_aux(
                                        nv.weight.as_ptr(),
                                        nv.scale_swizzled.as_ptr(),
                                        dp.ffn_gate.as_ptr().cast_mut(),
                                        count_i32(b_global),
                                        count_i32(layer.shared_w13.n),
                                        count_i32(layer.shared_w13.k),
                                        nv.alpha,
                                        aux_stream.raw(),
                                    )
                                } else {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16_moe_prequant_aux(
                                        layer.shared_w13.weight.as_ptr(),
                                        layer.shared_w13.scale_swizzled.as_ptr(),
                                        dp.ffn_gate.as_ptr().cast_mut(),
                                        count_i32(b_global),
                                        count_i32(layer.shared_w13.n),
                                        count_i32(layer.shared_w13.k),
                                        aux_stream.raw(),
                                    )
                                }
                            },
                            "dp_shared_w13_prequant_aux",
                        )?;
                        let bg_w2_nv = layer.shared_w2.nvfp4_for_m(b_global);
                        check_cuda(
                            // SAFETY: live device buffers on `aux_stream`.
                            unsafe {
                                if bg_w2_nv.is_some() {
                                    ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                                        dp.ffn_gate.as_ptr(),
                                        count_i32(b_global),
                                        shared_inter,
                                        ds41::SWIGLU_LIMIT,
                                        aux_stream.raw(),
                                    )
                                } else {
                                    ffi::ds_swiglu_stacked_mxfp8_aux(
                                        dp.ffn_gate.as_ptr(),
                                        count_i32(b_global),
                                        shared_inter,
                                        ds41::SWIGLU_LIMIT,
                                        aux_stream.raw(),
                                    )
                                }
                            },
                            "dp_shared_swiglu_aux",
                        )?;
                        check_cuda(
                            // SAFETY: live device buffers on `aux_stream`.
                            unsafe {
                                if let Some(nv) = bg_w2_nv {
                                    ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                                        nv.weight.as_ptr(),
                                        nv.scale_swizzled.as_ptr(),
                                        dp.sub_out.as_ptr().cast_mut(),
                                        count_i32(b_global),
                                        count_i32(layer.shared_w2.n),
                                        count_i32(layer.shared_w2.k),
                                        nv.alpha,
                                        aux_stream.raw(),
                                    )
                                } else {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                        layer.shared_w2.weight.as_ptr(),
                                        layer.shared_w2.scale_swizzled.as_ptr(),
                                        dp.sub_out.as_ptr().cast_mut(),
                                        count_i32(b_global),
                                        count_i32(layer.shared_w2.n),
                                        count_i32(layer.shared_w2.k),
                                        aux_stream.raw(),
                                    )
                                }
                            },
                            "dp_shared_w2_aux",
                        )?;
                    }
                    self.ev_join_ffn.record(aux_stream)?;
                }
            }

            // Main stream: SM120 routed MXFP4 MoE directly on pre-quantized `(a_fp8, a_sf)`!
            // Wave 24 Pillar 1: When this rank has cold UVA experts, stage active cold experts via
            // Copy Engine H2D DMA (`swap_stream`) into the GDDR7 staging ring instead of strided SM cp.async!
            if layer.uva_expert_slab.is_some()
                && self
                    .prefill_scratch
                    .as_ref()
                    .is_some_and(|p| p.cold_stage_slab.is_some())
            {
                self.record_layer_moe_dp_staged_cold(lid, b_global, std::ptr::null(), stream)?;
                self.ev_join_ffn.wait_on(stream)?;
                if let Some(ev) = moe_prof {
                    ev[2].record(stream)?;
                    ev[3].record(stream)?;
                    ev[4].record(stream)?;
                }
            } else if !use_outlier16 && tiled_w2_rs_enabled() && ds41::HIDDEN_SIZE == 5120 {
                // Wave 37B (`SGLang PR #9660`): Tile-Signaled Single-Batch Overlap (`W2 -> Ring RS`)!
                // 1. W13+SwiGLU on `stream` (zeroes `dp.sub_out_f32` and writes `group_ws[0] = num_tiles`).
                check_cuda(
                    // SAFETY: live device buffers on `stream`; `(a_fp8, a_sf)` populated by `ds_moe_unpack_mxfp8_routes`.
                    unsafe {
                        ffi::ds_moe_prefill_mxfp4_w13_prequant(
                            layer.expert_ptr_table.as_ptr(),
                            dp.moe_indices.as_ptr(),
                            dp.moe_weights.as_ptr(),
                            dp.moe_act.as_ptr().cast_mut(),
                            dp.sub_out_f32.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            n_loaded,
                            d,
                            count_i32(self.expert_layout.local_inter),
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "dp_moe_prefill_w13_prequant_tiled",
                )?;
                // 2. Join `aux_stream` (`shared_w2` / `memset(dp.sub_out)` done!) and hand off to `comm_stream`.
                self.ev_join_ffn.wait_on(stream)?;
                if let Some(ev) = moe_prof {
                    ev[2].record(stream)?;
                    ev[3].record(stream)?;
                }
                dp.ev_w2_slice[0].record(stream)?;
                dp.ev_w2_slice[0].wait_on(comm_stream)?;

                // 3. Single slice-major W2 launch on `stream` signaling `w2_ctrl[24..31]` as each slice retires,
                //    concurrently consumed slice-by-slice by 1 tiled Ring RS launch on `comm_stream` (<=16 CTAs)!
                let _ = use_4slice_gc;
                let n_slices: i32 = if b_global >= 64 { 8 } else { 4 };
                // SAFETY: host-side static lookup returning device pointers owned by P2P / MoE subsystems.
                let (w2_ctrl, group_ws, signals_per_tile) = unsafe {
                    (
                        ffi::ds_p2p_get_w2_ctrl_ptr(count_i32(self.ep_rank)),
                        ffi::ds_moe_get_group_ws_ptr(),
                        ffi::ds_moe_w2_tiled_signals_per_tile(
                            count_i32(b_global),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            n_loaded,
                            d,
                            count_i32(self.expert_layout.local_inter),
                            n_slices,
                        ),
                    )
                };
                check_cuda(
                    // SAFETY: `w2_ctrl` is `local_ctrl[rank]` with `[24..31]` tile counters; `n_slices in {4, 8}` divides `5120`.
                    unsafe {
                        ffi::ds_moe_prefill_mxfp4_w2_tiled_signal_prequant(
                            layer.expert_ptr_table.as_ptr(),
                            dp.moe_act.as_ptr().cast_mut(),
                            dp.sub_out_f32.as_ptr().cast_mut(),
                            w2_ctrl,
                            count_i32(b_global),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            n_loaded,
                            d,
                            count_i32(self.expert_layout.local_inter),
                            n_slices,
                            s,
                        )
                    },
                    "dp_moe_prefill_w2_tiled_signal",
                )?;
                if let Some(ev) = moe_prof {
                    ev[4].record(stream)?;
                }
                check_cuda(
                    // SAFETY: `signals_per_tile` matches `gridDim.y` of `ds_moe_prefill_mxfp4_w2_tiled_signal_prequant` 100%;
                    // `blks <= 16` CTAs guarantees >= 172 SMs for W2 so W2->RS can never deadlock.
                    unsafe {
                        ffi::ds_p2p_reducescatter_var_ring_tiled_add_f32_to_bf16(
                            count_i32(self.ep_rank),
                            dp.sub_out.as_ptr().cast_mut(),
                            dp.sub_out_f32.as_ptr().cast_mut(),
                            self.scratch.sub_out.as_ptr().cast_mut(),
                            rank_counts.as_ptr(),
                            group_ws,
                            d,
                            n_slices,
                            signals_per_tile,
                            0,
                            comm_stream.raw(),
                        )
                    },
                    "dp_p2p_reducescatter_ring_tiled",
                )?;
                dp.ev_rs_done.record(comm_stream)?;
                dp.ev_rs_done.wait_on(stream)?;
                if local_shared_overlap_ran && local_b > 0 {
                    check_cuda(
                        // SAFETY: adds local full `SharedExpert` output (`scratch.h_norm`) into
                        // reduced routed FFN (`scratch.sub_out`) for this rank's `local_b` rows.
                        unsafe {
                            ffi::ds_bf16_add_inplace(
                                self.scratch.sub_out.as_ptr().cast_mut(),
                                self.scratch.h_norm.as_ptr(),
                                count_i32(local_b * ds41::HIDDEN_SIZE),
                                s,
                            )
                        },
                        "dp_add_local_shared_out_tiled",
                    )?;
                }
                if let Some(ev) = moe_prof {
                    ev[5].record(stream)?;
                }
                return Ok(());
            } else if b_global >= 96 && ds41::HIDDEN_SIZE == 5120 {
                // Wave 65A: When `SAGE_RS_ZERO_SRC_F32=1` (and all experts are GDDR7-resident so every layer
                // executes this exact colslice path), zero `dp.sub_out_f32` ONLY on `lid == 0` (eliminating
                // 39/40 = 97.5% of `[CUDA memset]` traffic while staying 100% immune to cross-step state)
                // and let every RS slice zero its exact `[0..b_global, col_off..col_off+cols_slice]` on read!
                let use_rs_zero_src_f32 = rs_zero_src_f32_enabled() && self.loaded_uva_experts == 0;
                let w13_zero_out_f32 = i32::from(!use_rs_zero_src_f32 || lid == 0);
                let rs_zero_src_f32_flag = i32::from(use_rs_zero_src_f32);
                check_cuda(
                    // SAFETY: live device buffers on `stream`; prequant scratch populated by unpack.
                    unsafe {
                        if use_outlier16_hybrid_w2 {
                            ffi::ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant_ex(
                                layer.expert_ptr_table.as_ptr(),
                                dp.moe_indices.as_ptr(),
                                dp.moe_weights.as_ptr(),
                                dp.moe_act.as_ptr().cast_mut(),
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                n_loaded,
                                d,
                                count_i32(self.expert_layout.local_inter),
                                ds41::SWIGLU_LIMIT,
                                w13_zero_out_f32,
                                s,
                            )
                        } else if use_outlier16 {
                            ffi::ds_moe_prefill_nvfp4_outlier16_w13_prequant_ex(
                                layer.expert_ptr_table.as_ptr(),
                                dp.moe_indices.as_ptr(),
                                dp.moe_weights.as_ptr(),
                                dp.moe_act.as_ptr().cast_mut(),
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                n_loaded,
                                d,
                                count_i32(self.expert_layout.local_inter),
                                ds41::SWIGLU_LIMIT,
                                w13_zero_out_f32,
                                s,
                            )
                        } else {
                            ffi::ds_moe_prefill_mxfp4_w13_prequant_ex(
                                layer.expert_ptr_table.as_ptr(),
                                dp.moe_indices.as_ptr(),
                                dp.moe_weights.as_ptr(),
                                dp.moe_act.as_ptr().cast_mut(),
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                n_loaded,
                                d,
                                count_i32(self.expert_layout.local_inter),
                                ds41::SWIGLU_LIMIT,
                                w13_zero_out_f32,
                                s,
                            )
                        }
                    },
                    if use_outlier16_hybrid_w2 {
                        "dp_moe_prefill_outlier16_w13_mxfp8_prequant"
                    } else if use_outlier16 {
                        "dp_moe_prefill_outlier16_w13_prequant"
                    } else {
                        "dp_moe_prefill_w13_prequant"
                    },
                )?;
                // Join `aux_stream` (shared_w2 already completed during W13!) before launching W2 + RS slices.
                self.ev_join_ffn.wait_on(stream)?;
                if let Some(ev) = moe_prof {
                    ev[2].record(stream)?;
                }

                // Wave 21B-2 + Wave 55B + Wave 67A: Column-split W2/RS overlap:
                // - `b_global >= 1024`: front-loaded `[12, 12, 10, 6]` for Ring FP4/INT6 (`Med(RS) < Med(W2)`),
                //   even `[10, 10, 10, 10]` for Q8 (or override via `SAGE_RS_SLICES=4front|4even`).
                // - `b_global < 1024`: 2-slice (`24/16`, `30/10`, `18/22`).
                let _ = use_4slice_gc;
                let slice_1: [(i32, i32); 1] = [(0, 40)];
                let slice_4_even: [(i32, i32); 4] = [(0, 10), (10, 10), (20, 10), (30, 10)];
                let slice_4_front: [(i32, i32); 4] = [(0, 12), (12, 12), (24, 10), (34, 6)];
                let slice_2: [(i32, i32); 2] = if b_global >= 512 {
                    [(0, 18), (18, 22)]
                } else if b_global >= 256 {
                    [(0, 30), (30, 10)]
                } else {
                    [(0, 24), (24, 16)]
                };
                let slice_4_high_c: &[(i32, i32)] = if ring_rs_sub_q8_env() {
                    &slice_4_front
                } else {
                    &slice_4_even
                };
                let slice_blks: &[(i32, i32)] = match rs_slices_mode_env() {
                    RsSlicesMode::One => &slice_1,
                    RsSlicesMode::Two => &slice_2,
                    RsSlicesMode::FourEven => &slice_4_even,
                    RsSlicesMode::FourFront => &slice_4_front,
                    RsSlicesMode::FourAuto => {
                        if b_global >= 1024 {
                            slice_4_high_c
                        } else {
                            &slice_4_front
                        }
                    }
                    RsSlicesMode::Auto => {
                        if b_global >= 1024 {
                            slice_4_high_c
                        } else {
                            &slice_2
                        }
                    }
                };
                static RS_NULL_WORK_SLICE_ENV: std::sync::OnceLock<bool> =
                    std::sync::OnceLock::new();
                let rs_null_work_slice = *RS_NULL_WORK_SLICE_ENV.get_or_init(|| {
                    std::env::var("SAGE_RS_NULL_WORK")
                        .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
                });
                let rs_work_ptr = if local_shared_overlap_ran && rs_null_work_slice {
                    std::ptr::null_mut()
                } else {
                    dp.sub_out.as_ptr().cast_mut()
                };
                // Wave 65A: `ev_join_ffn.wait_on(stream)` above already synced `scratch.h_norm`
                // (in both single-wave and 2-wave paths) before slice 0 launches on `stream -> comm_stream`.
                // Fuse `local_shared_bf16` directly into RS final write, eliminating `ds_bf16_add_inplace`!
                let rs_local_shared_ptr = if local_shared_overlap_ran && local_b > 0 {
                    self.scratch.h_norm.as_ptr()
                } else {
                    std::ptr::null()
                };
                for (sl, &(blk_off, n_blks)) in slice_blks.iter().enumerate() {
                    let col_off = blk_off * 128;
                    let cols_slice = n_blks * 128;
                    check_cuda(
                        unsafe {
                            if use_outlier16 && !use_outlier16_hybrid_w2 {
                                ffi::ds_moe_prefill_nvfp4_outlier16_w2_colslice_prequant(
                                    layer.expert_ptr_table.as_ptr(),
                                    dp.moe_act.as_ptr().cast_mut(),
                                    dp.sub_out_f32.as_ptr().cast_mut(),
                                    count_i32(b_global),
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    n_loaded,
                                    d,
                                    count_i32(self.expert_layout.local_inter),
                                    blk_off,
                                    n_blks,
                                    s,
                                )
                            } else {
                                ffi::ds_moe_prefill_mxfp4_w2_colslice_prequant(
                                    layer.expert_ptr_table.as_ptr(),
                                    dp.moe_act.as_ptr().cast_mut(),
                                    dp.sub_out_f32.as_ptr().cast_mut(),
                                    count_i32(b_global),
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    n_loaded,
                                    d,
                                    count_i32(self.expert_layout.local_inter),
                                    blk_off,
                                    n_blks,
                                    s,
                                )
                            }
                        },
                        if use_outlier16_hybrid_w2 {
                            "dp_moe_prefill_outlier16_hybrid_w2_slice"
                        } else if use_outlier16 {
                            "dp_moe_prefill_outlier16_w2_slice"
                        } else {
                            "dp_moe_prefill_w2_slice"
                        },
                    )?;
                    if let Some(ev) = moe_prof {
                        if sl == 0 {
                            ev[3].record(stream)?;
                        }
                        if sl + 1 == slice_blks.len() {
                            ev[4].record(stream)?;
                        }
                    }
                    dp.ev_w2_slice[sl].record(stream)?;
                    dp.ev_w2_slice[sl].wait_on(comm_stream)?;
                    check_cuda(
                        // SAFETY: `scratch.h_norm` is synced via `ev_join_ffn -> stream -> ev_w2_slice[0] -> comm_stream`
                        // and remains immutable across all slices while RS fuses it into `scratch.sub_out`.
                        unsafe {
                            ffi::ds_p2p_reducescatter_var_colslice_add_f32_shared_to_bf16_zero(
                                count_i32(self.ep_rank),
                                rs_work_ptr,
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                rs_local_shared_ptr,
                                self.scratch.sub_out.as_ptr().cast_mut(),
                                rank_counts.as_ptr(),
                                d,
                                col_off,
                                cols_slice,
                                rs_zero_src_f32_flag,
                                comm_stream.raw(),
                            )
                        },
                        "dp_p2p_reducescatter_slice",
                    )?;
                }
                dp.ev_rs_done.record(comm_stream)?;
                dp.ev_rs_done.wait_on(stream)?;
                if let Some(ev) = moe_prof {
                    ev[5].record(stream)?;
                }
                return Ok(());
            } else if use_outlier16 {
                check_cuda(
                    // SAFETY: live device buffers on `stream`; Outlier-16 prequant populated by unpack.
                    unsafe {
                        if use_outlier16_hybrid_w2 {
                            ffi::ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant(
                                layer.expert_ptr_table.as_ptr(),
                                dp.moe_indices.as_ptr(),
                                dp.moe_weights.as_ptr(),
                                dp.moe_act.as_ptr().cast_mut(),
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                n_loaded,
                                d,
                                count_i32(self.expert_layout.local_inter),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        } else {
                            ffi::ds_moe_prefill_nvfp4_outlier16_w13_prequant(
                                layer.expert_ptr_table.as_ptr(),
                                dp.moe_indices.as_ptr(),
                                dp.moe_weights.as_ptr(),
                                dp.moe_act.as_ptr().cast_mut(),
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                n_loaded,
                                d,
                                count_i32(self.expert_layout.local_inter),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        }
                    },
                    if use_outlier16_hybrid_w2 {
                        "dp_moe_prefill_outlier16_w13_mxfp8_small"
                    } else {
                        "dp_moe_prefill_outlier16_w13_small"
                    },
                )?;
                check_cuda(
                    // SAFETY: single full-width W2 slice `(0, 40)` for `D=5120`.
                    unsafe {
                        if use_outlier16_hybrid_w2 {
                            ffi::ds_moe_prefill_mxfp4_w2_colslice_prequant(
                                layer.expert_ptr_table.as_ptr(),
                                dp.moe_act.as_ptr().cast_mut(),
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                n_loaded,
                                d,
                                count_i32(self.expert_layout.local_inter),
                                0,
                                count_i32(ds41::HIDDEN_SIZE / 128),
                                s,
                            )
                        } else {
                            ffi::ds_moe_prefill_nvfp4_outlier16_w2_colslice_prequant(
                                layer.expert_ptr_table.as_ptr(),
                                dp.moe_act.as_ptr().cast_mut(),
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                n_loaded,
                                d,
                                count_i32(self.expert_layout.local_inter),
                                0,
                                count_i32(ds41::HIDDEN_SIZE / 128),
                                s,
                            )
                        }
                    },
                    if use_outlier16_hybrid_w2 {
                        "dp_moe_prefill_outlier16_hybrid_w2_small"
                    } else {
                        "dp_moe_prefill_outlier16_w2_small"
                    },
                )?;
                self.ev_join_ffn.wait_on(stream)?;
                if let Some(ev) = moe_prof {
                    ev[2].record(stream)?;
                    ev[3].record(stream)?;
                    ev[4].record(stream)?;
                }
            } else {
                check_cuda(
                    // SAFETY: live device buffers on `stream`; `(a_fp8, a_sf)` populated by `ds_moe_unpack_mxfp8_routes`.
                    unsafe {
                        ffi::ds_moe_prefill_mxfp4_forward_prequant(
                            layer.expert_ptr_table.as_ptr(),
                            dp.moe_indices.as_ptr(),
                            dp.moe_weights.as_ptr(),
                            dp.moe_act.as_ptr().cast_mut(),
                            dp.sub_out_f32.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            n_loaded,
                            d,
                            count_i32(self.expert_layout.local_inter),
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "dp_moe_prefill_prequant",
                )?;
                self.ev_join_ffn.wait_on(stream)?;
                if let Some(ev) = moe_prof {
                    ev[2].record(stream)?;
                    ev[3].record(stream)?;
                    ev[4].record(stream)?;
                }
            }
        } else {
            // 1. Zero-contention 1-to-1 Ring All-Gather: local scratch.h_norm[b_r, 5120] -> dp.h_norm_global[b_global, 5120]
            check_cuda(
                // SAFETY: live per-rank buffers sized for `b_global <= dp.max_global_b`.
                unsafe {
                    ffi::ds_p2p_allgather_var_bf16(
                        count_i32(self.ep_rank),
                        self.scratch.h_norm.as_ptr(),
                        dp.h_norm_global.as_ptr().cast_mut(),
                        rank_counts.as_ptr(),
                        d,
                        s,
                    )
                },
                "dp_p2p_allgather_h_norm",
            )?;
            if let Some(ev) = moe_prof {
                ev[0].record(stream)?;
                ev[1].record(stream)?;
            }

            // 2. Fork aux_stream for shared expert on all `b_global` tokens!
            // When `dp_shared_full`, only Rank 0 runs the full shared expert while Ranks 1..N
            // zero `dp.sub_out` so RS sums `rank0 + 0 + ... = exact 1.0x shared_out`.
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;
            if self.dp_shared_full && self.ep_rank != 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memset_async(
                            dp.sub_out.as_ptr().cast_mut().cast(),
                            0,
                            b_global * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>(),
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_shared_zero_small_nonrank0_aux",
                )?;
            } else {
                check_cuda(
                    // SAFETY: live device buffers on `aux_stream`.
                    unsafe {
                        if let Some(nv) = layer.shared_w13.nvfp4_for_m(b_global) {
                            ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                                dp.h_norm_global.as_ptr(),
                                nv.weight.as_ptr(),
                                nv.scale_swizzled.as_ptr(),
                                dp.ffn_gate.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(layer.shared_w13.n),
                                count_i32(layer.shared_w13.k),
                                nv.alpha,
                                self.aux_stream.raw(),
                            )
                        } else if b_global == 1 {
                            ffi::ds_fp8_block32_gemm_bf16(
                                dp.h_norm_global.as_ptr(),
                                layer.shared_w13.weight.as_ptr(),
                                layer.shared_w13.scale.as_ptr(),
                                dp.ffn_gate.as_ptr().cast_mut(),
                                1,
                                count_i32(layer.shared_w13.n),
                                count_i32(layer.shared_w13.k),
                                self.aux_stream.raw(),
                            )
                        } else {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                                dp.h_norm_global.as_ptr(),
                                layer.shared_w13.weight.as_ptr(),
                                layer.shared_w13.scale_swizzled.as_ptr(),
                                dp.ffn_gate.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(layer.shared_w13.n),
                                count_i32(layer.shared_w13.k),
                                self.aux_stream.raw(),
                            )
                        }
                    },
                    "dp_shared_w13_aux",
                )?;
                let sm_w2_nv = layer.shared_w2.nvfp4_for_m(b_global);
                check_cuda(
                    // SAFETY: live device buffers on `aux_stream`.
                    unsafe {
                        if sm_w2_nv.is_some() {
                            ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                                dp.ffn_gate.as_ptr(),
                                count_i32(b_global),
                                shared_inter,
                                ds41::SWIGLU_LIMIT,
                                self.aux_stream.raw(),
                            )
                        } else if b_global == 1 {
                            ffi::ds_swiglu_stacked_bf16(
                                dp.ffn_gate.as_ptr(),
                                dp.ffn_act.as_ptr().cast_mut(),
                                count_i32(b_global),
                                shared_inter,
                                ds41::SWIGLU_LIMIT,
                                self.aux_stream.raw(),
                            )
                        } else {
                            ffi::ds_swiglu_stacked_mxfp8_aux(
                                dp.ffn_gate.as_ptr(),
                                count_i32(b_global),
                                shared_inter,
                                ds41::SWIGLU_LIMIT,
                                self.aux_stream.raw(),
                            )
                        }
                    },
                    "dp_shared_swiglu_aux",
                )?;
                check_cuda(
                    // SAFETY: live device buffers on `aux_stream`.
                    unsafe {
                        if let Some(nv) = sm_w2_nv {
                            ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                                nv.weight.as_ptr(),
                                nv.scale_swizzled.as_ptr(),
                                dp.sub_out.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(layer.shared_w2.n),
                                count_i32(layer.shared_w2.k),
                                nv.alpha,
                                self.aux_stream.raw(),
                            )
                        } else if b_global == 1 {
                            ffi::ds_fp8_block32_gemm_bf16(
                                dp.ffn_act.as_ptr(),
                                layer.shared_w2.weight.as_ptr(),
                                layer.shared_w2.scale.as_ptr(),
                                dp.sub_out.as_ptr().cast_mut(),
                                1,
                                count_i32(layer.shared_w2.n),
                                count_i32(layer.shared_w2.k),
                                self.aux_stream.raw(),
                            )
                        } else {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                layer.shared_w2.weight.as_ptr(),
                                layer.shared_w2.scale_swizzled.as_ptr(),
                                dp.sub_out.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(layer.shared_w2.n),
                                count_i32(layer.shared_w2.k),
                                self.aux_stream.raw(),
                            )
                        }
                    },
                    "dp_shared_w2_aux",
                )?;
            }
            self.ev_join_ffn.record(&self.aux_stream)?;

            // 3. Main stream: router gate + top-k + EP=N routed MXFP4 MoE (`384/N` experts/GPU).
            check_cuda(
                // SAFETY: live device buffers on `stream`.
                unsafe {
                    if b_global <= 8 && !bf16_gate_fast_env() {
                        ffi::ds_bf16_gate_coop_f32(
                            dp.h_norm_global.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            dp.gate_logits.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            dp.h_norm_global.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            dp.gate_logits.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    }
                },
                "dp_moe_gate_proj",
            )?;
            check_cuda(
                // SAFETY: live device buffers on `stream`.
                unsafe {
                    ffi::ds_moe_gate_topk(
                        dp.gate_logits.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        dp.moe_weights.as_ptr().cast_mut(),
                        dp.moe_indices.as_ptr().cast_mut(),
                        count_i32(b_global),
                        count_i32(ds41::N_ROUTED_EXPERTS),
                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                        ds41::ROUTED_SCALING_FACTOR,
                        s,
                    )
                },
                "dp_moe_gate_topk",
            )?;
            if layer.uva_expert_slab.is_some()
                && self
                    .prefill_scratch
                    .as_ref()
                    .is_some_and(|p| p.cold_stage_slab.is_some())
            {
                self.record_layer_moe_dp_staged_cold(
                    lid,
                    b_global,
                    dp.h_norm_global.as_ptr(),
                    stream,
                )?;
            } else {
                check_cuda(
                    // SAFETY: live device buffers on `stream`; handles all `b_global in 1..=4096` cleanly!
                    unsafe {
                        ffi::ds_moe_grouped_mxfp4_forward(
                            dp.h_norm_global.as_ptr(),
                            layer.expert_ptr_table.as_ptr(),
                            dp.moe_indices.as_ptr(),
                            dp.moe_weights.as_ptr(),
                            dp.moe_act.as_ptr().cast_mut(),
                            dp.sub_out_f32.as_ptr().cast_mut(),
                            self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                            self.scratch.moe_group_ws.as_ptr().cast_mut(),
                            std::ptr::null_mut(),
                            count_i32(b_global),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            n_loaded,
                            d,
                            count_i32(self.expert_layout.local_inter),
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "dp_moe_grouped_mxfp4",
                )?;
            }

            self.ev_join_ffn.wait_on(stream)?;
            if let Some(ev) = moe_prof {
                ev[2].record(stream)?;
                ev[3].record(stream)?;
                ev[4].record(stream)?;
            }
        }

        // 4. Zero-contention 1-to-1 Ring Reduce-Scatter: folds `(dp.sub_out + dp.sub_out_f32)` across
        //    all `N` GPUs and writes ONLY this rank's `[b_r, 5120]` directly into `self.scratch.sub_out`.
        //    Keep `zero_src_f32 = false` so the 16-SM P2P kernel stays 100% focused on BAR1 posted
        //    writes while `ds_moe_grouped_mxfp4_forward` zeroes `sub_out_f32` via the L2/DMA zero engine.
        static RS_NULL_WORK_FULL_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let rs_null_work_full = *RS_NULL_WORK_FULL_ENV.get_or_init(|| {
            std::env::var("SAGE_RS_NULL_WORK")
                .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
        });
        let full_rs_work_ptr = if local_shared_overlap_ran
            && rs_null_work_full
            && self.ep_size > 1
            && b_global >= 64
            && dp_use_q8_reducescatter_env()
            && (ds41::HIDDEN_SIZE & 31) == 0
        {
            std::ptr::null_mut()
        } else {
            dp.sub_out.as_ptr().cast_mut()
        };
        self.record_dp_reducescatter_zero_f32(
            full_rs_work_ptr,
            dp.sub_out_f32.as_ptr().cast_mut(),
            self.scratch.sub_out.as_ptr().cast_mut(),
            rank_counts,
            b_global,
            false,
            stream,
            "dp_p2p_reducescatter_ffn",
        )?;
        if local_shared_overlap_ran && local_b > 0 {
            check_cuda(
                // SAFETY: adds local full `SharedExpert` output (`scratch.h_norm`) into
                // reduced routed FFN (`scratch.sub_out`) for this rank's `local_b` rows.
                unsafe {
                    ffi::ds_bf16_add_inplace(
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        self.scratch.h_norm.as_ptr(),
                        count_i32(local_b * ds41::HIDDEN_SIZE),
                        s,
                    )
                },
                "dp_add_local_shared_out",
            )?;
        }
        if let Some(ev) = moe_prof {
            ev[5].record(stream)?;
        }
        Ok(())
    }

    /// Wave 35C: Zero-on-read DP Reduce-Scatter (`Q8` for `b >= 64` unless `SAGE_P2P_RS_BF16=1`,
    /// else `BF16`). When `zero_src_f32 == true` and `ep_size > 1`, each rank zeroes `src_f32`
    /// as it reads it during Reduce-Scatter so `dp.sub_out_f32` is already clean for the next layer!
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the exact P2P reduce-scatter FFI arguments and tag"
    )]
    fn record_dp_reducescatter_zero_f32(
        &self,
        work_bf16: *mut u16,
        src_f32: *mut f32,
        local_dst: *mut u16,
        rank_counts: &[i32; 16],
        b_sub_global: usize,
        zero_src_f32: bool,
        stream: &CudaStream,
        tag: &'static str,
    ) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();
        if self.ep_size > 1 {
            let zflag = i32::from(zero_src_f32);
            if dp_use_q8_reducescatter_env() && b_sub_global >= 64 && (ds41::HIDDEN_SIZE & 31) == 0
            {
                check_cuda(
                    // SAFETY: live device buffers sized for `b_sub_global` and local rank slice.
                    unsafe {
                        ffi::ds_p2p_reducescatter_var_q8_bf16_zero_f32(
                            count_i32(self.ep_rank),
                            work_bf16,
                            src_f32,
                            local_dst,
                            rank_counts.as_ptr(),
                            d,
                            zflag,
                            s,
                        )
                    },
                    tag,
                )
            } else {
                check_cuda(
                    // SAFETY: live device buffers sized for `b_sub_global` and local rank slice.
                    unsafe {
                        ffi::ds_p2p_reducescatter_var_bf16_zero_f32(
                            count_i32(self.ep_rank),
                            work_bf16,
                            src_f32,
                            local_dst,
                            rank_counts.as_ptr(),
                            d,
                            zflag,
                            s,
                        )
                    },
                    tag,
                )
            }
        } else {
            check_cuda(
                // SAFETY: single-GPU fallback (`ep_size == 1`) folds `src_f32` into `work_bf16` -> `local_dst`.
                unsafe {
                    ffi::ds_p2p_reducescatter_var_add_f32_to_bf16(
                        count_i32(self.ep_rank),
                        work_bf16,
                        src_f32,
                        local_dst,
                        rank_counts.as_ptr(),
                        d,
                        s,
                    )
                },
                tag,
            )
        }
    }

    /// Wave 24 + Wave 33C: Copy-Engine double-buffered Cold-UVA MoE staging + Layer `l+1` Router
    /// Lookahead Prefetch + Zen 5 AVX-512 CPU-GPU `q*` Co-Execution for DP-Attention (`N=2,3`).
    fn record_layer_moe_dp_staged_cold(
        &self,
        lid: usize,
        b_global: usize,
        a_bf16_opt: *const u16,
        stream: &CudaStream,
    ) -> Result<()> {
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for staged cold MoE")?;
        self.record_layer_moe_staged_cold_core(
            lid,
            b_global,
            a_bf16_opt,
            dp.moe_indices.as_ptr(),
            dp.moe_weights.as_ptr(),
            dp.moe_act.as_ptr().cast_mut(),
            dp.sub_out_f32.as_ptr().cast_mut(),
            stream,
        )
    }

    /// Unified Wave 33C `<4`-GPU & Single-GPU Staged Cold-UVA MoE executor shared by DP-Attention
    /// (`dp_attn.rs`) and Single-GPU replicated FFN (`layers.rs`):
    /// - Phase 0: `ds_moe_dp_staged_prepare_and_hbm` runs HBM MoE on `stream` immediately while CPU
    ///   wakes on `ev_routes_ready` (~15 us).
    /// - Step A: Consumes any cold experts already prefetched into ping-pong lookahead bank `lid & 1`
    ///   with ZERO PCIe DMA (waits only on `ev_lookahead_dma_done[lid & 1]`).
    /// - Step B: When `n_rem >= 2`, `b <= MAX_CPU_SPLIT_B`, `!a_bf16_opt.is_null()`, and
    ///   `SAGE_COLD_CPU_SPLIT` is ON, partitions remaining cold experts via `cpu_mxfp4::choose_cpu_split_k`
    ///   (assigning lowest-`B_e` cold experts to Zen 5 AVX-512 `ColdCpuExecutor` in parallel with GPU
    ///   Copy-Engine H2D DMA + SM120 Tensor Cores for higher-`B_e` cold experts, then folds CPU partials
    ///   via `ds_add_uva_f32_inplace`).
    /// - Step C: When `lid + 1 < layers.len()`, `b <= MAX_CPU_SPLIT_B`, `!a_bf16_opt.is_null()`, and
    ///   `SAGE_COLD_LOOKAHEAD` is ON, runs Layer `lid + 1` router lookahead into dedicated 24 KiB
    ///   `d_lookahead_logits` -> `ds_moe_lookahead_select_cold_topk` -> async `swap_stream` H2D DMA
    ///   into ping-pong bank `(lid + 1) & 1`, overlapping next-layer cold PCIe transfers behind
    ///   Layer `lid + 1` Attention + Indexer + MLA + Shared Expert + HBM MoE!
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "unified staged-cold + lookahead + CPU-GPU co-execution sequence keeping exact stream/event ordering visible in one place"
    )]
    pub(super) fn record_layer_moe_staged_cold_core(
        &self,
        lid: usize,
        b: usize,
        a_bf16_opt: *const u16,
        moe_indices: *const i32,
        moe_weights: *const f32,
        moe_act: *mut u16,
        sub_out_f32: *mut f32,
        stream: &CudaStream,
    ) -> Result<()> {
        struct CpuColdCandidate {
            u: usize,
            uva_slot: i16,
            tok_idxs: Vec<usize>,
            tok_wts: Vec<f32>,
        }

        let prefill = self
            .prefill_scratch
            .as_ref()
            .context("prefill_scratch not allocated for staged cold MoE")?;
        let stage_slab = prefill
            .cold_stage_slab
            .as_ref()
            .context("cold_stage_slab not allocated")?;
        let layer = &self.layers[lid];
        let uva_slab = layer
            .uva_expert_slab
            .as_ref()
            .context("uva_expert_slab not allocated")?;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let n_loaded = count_i32(layer.n_routed_experts);
        let topk = ds41::NUM_EXPERTS_PER_TOK;
        let s = stream.raw();
        let swap_s = self.swap_stream.raw();
        // SAFETY: `d_layer_used_mask` has `NUM_HIDDEN_LAYERS * 6` u64 entries owned by this rank.
        let used_mask_ptr = unsafe {
            self.scratch
                .d_layer_used_mask
                .as_ptr()
                .cast_mut()
                .add(lid * 6)
        };
        check_cuda(
            // SAFETY: live device/UVA buffers owned by this rank for the step.
            unsafe {
                ffi::ds_moe_dp_staged_prepare_and_hbm(
                    a_bf16_opt,
                    layer.expert_ptr_table.as_ptr(),
                    layer.expert_hbm_mask.as_ptr(),
                    moe_indices,
                    moe_weights,
                    moe_act,
                    sub_out_f32,
                    prefill.d_cold_meta_uva.as_ptr().cast_mut(),
                    used_mask_ptr,
                    prefill.ev_routes_ready.raw(),
                    count_i32(b),
                    count_i32(topk),
                    n_loaded,
                    d,
                    count_i32(self.expert_layout.local_inter),
                    ds41::SWIGLU_LIMIT,
                    s,
                )
            },
            "moe_staged_prepare_and_hbm",
        )?;
        // Flush pushbuffer immediately so GPU executes HBM MoE + aux shared expert while CPU wakes!
        let _ = stream.is_idle();
        prefill.ev_routes_ready.sync()?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);

        let cold_meta = prefill.d_cold_meta_uva.as_slice();
        let n_uva = idx_usize(cold_meta[0].max(0)).min(ds41::N_ROUTED_EXPERTS);

        // Publish up to 8 cold expert misses for Pillar 2 inter-step LFU/LRU hot-expert swapping.
        #[expect(
            clippy::multiple_unsafe_ops_per_block,
            reason = "contiguous 8-entry write into this rank's layer-indexed UVA miss table"
        )]
        // SAFETY: `d_layer_uva_miss` has `NUM_HIDDEN_LAYERS * 8` i32 entries; single-threaded per rank.
        unsafe {
            let miss_p = self
                .scratch
                .d_layer_uva_miss
                .as_ptr()
                .cast_mut()
                .add(lid * 8);
            for j in 0..8 {
                let e_id = if j < n_uva { cold_meta[1 + j] } else { -1 };
                miss_p.add(j).write(e_id);
            }
        }

        let cold_la = prefill.cold_lookahead.as_ref();

        // Step A: Consume any Layer `lid` cold experts already prefetched in ping-pong bank `lid & 1`!
        let mut hit_u: Vec<usize> = Vec::new();
        let mut rem_u: Vec<usize> = Vec::with_capacity(n_uva);
        if let Some(la) = cold_la
            && la.lookahead_per_bank > 0
        {
            let la_bank = lid & 1;
            let (la_match, la_count, la_ids, la_dma_armed) = {
                let mut banks = la.banks.lock();
                if lid == 0 {
                    // Fresh step at Layer 0: clear any stale lookahead metadata from a prior step.
                    if banks[0].layer_id != 0 {
                        banks[0].layer_id = usize::MAX;
                        banks[0].count = 0;
                        banks[0].dma_armed = false;
                    }
                    if banks[1].layer_id != 1 {
                        banks[1].layer_id = usize::MAX;
                        banks[1].count = 0;
                        banks[1].dma_armed = false;
                    }
                }
                let st = &mut banks[la_bank];
                let matched = st.layer_id == lid && st.count > 0;
                let info = (matched, st.count, st.expert_ids, st.dma_armed);
                // Consume this bank's prediction regardless of hit/miss so it never aliases a later step.
                st.layer_id = usize::MAX;
                st.count = 0;
                st.dma_armed = false;
                info
            };

            if la_match && n_uva > 0 {
                for u in 0..n_uva {
                    let e_cold = cold_meta[1 + u];
                    if la_ids[..la_count].contains(&e_cold) {
                        hit_u.push(u);
                    } else {
                        rem_u.push(u);
                    }
                }
                if !hit_u.is_empty() {
                    if la_dma_armed {
                        la.ev_lookahead_dma_done[la_bank].wait_on(stream)?;
                    }
                    let mut se_la = [-1i32; 16];
                    for (j, &eid) in la_ids[..la_count].iter().enumerate() {
                        se_la[j] = eid;
                    }
                    let la_slot_off = la.lookahead_base_slot + la_bank * la.lookahead_per_bank;
                    // SAFETY: `la_slot_off + la.lookahead_per_bank <= raw_stage_slots` stays strictly inside `stage_slab`.
                    let la_bank_base = unsafe {
                        stage_slab
                            .as_ptr()
                            .add(la_slot_off * self.expert_layout.stride)
                    };
                    for (u_first, u_last) in group_contiguous_u_runs(&hit_u) {
                        let t_start = cold_meta[1 + ds41::N_ROUTED_EXPERTS + u_first];
                        let t_end = cold_meta[1 + 2 * ds41::N_ROUTED_EXPERTS + u_last];
                        check_cuda(
                            // SAFETY: live device buffers; `la_bank_base` holds prefetched experts `se_la[..la_count]`.
                            unsafe {
                                ffi::ds_moe_dp_staged_cold_range(
                                    layer.expert_ptr_table.as_ptr(),
                                    la_bank_base,
                                    se_la.as_ptr(),
                                    count_i32(la_count),
                                    moe_weights,
                                    moe_act,
                                    sub_out_f32,
                                    t_start,
                                    t_end,
                                    count_i32(b),
                                    count_i32(topk),
                                    n_loaded,
                                    d,
                                    count_i32(self.expert_layout.local_inter),
                                    ds41::SWIGLU_LIMIT,
                                    s,
                                )
                            },
                            "moe_cold_lookahead_hit_range",
                        )?;
                    }
                    la.ev_lookahead_comp_done[la_bank].record(stream)?;
                    la.banks.lock()[la_bank].comp_armed = true;
                }
            } else {
                rem_u.extend(0..n_uva);
            }
        } else {
            rem_u.extend(0..n_uva);
        }

        // Step B: Zen 5 AVX-512 CPU-GPU `q*` Co-Execution split for remaining cold experts
        // when `n_rem >= 2`, `b <= MAX_CPU_SPLIT_B`, `!a_bf16_opt.is_null()`, and `SAGE_COLD_CPU_SPLIT` is ON.
        let mut cpu_cands: Vec<CpuColdCandidate> = Vec::new();
        let mut gpu_u: Vec<usize> = Vec::with_capacity(rem_u.len());
        let mut bounce_guard: Option<parking_lot::MutexGuard<'_, super::ColdCpuBounceBufs>> = None;

        let can_cpu_split = rem_u.len() >= 2
            && b > 0
            && b <= super::MAX_CPU_SPLIT_B
            && !a_bf16_opt.is_null()
            && layer.n_routed_experts == ds41::N_ROUTED_EXPERTS
            && ds41::HIDDEN_SIZE == super::cpu_mxfp4::HIDDEN_DIM
            && self.expert_layout.local_inter == super::cpu_mxfp4::MOE_INTER_DIM
            && super::cold_cpu_split_enabled(self.ep_size);

        let (t_cpu_us, t_dma_us) = super::cold_cpu_split_timings_us(self.ep_size);
        let target_n_cpu = if can_cpu_split {
            super::cpu_mxfp4::choose_cpu_split_k(rem_u.len(), t_cpu_us, t_dma_us)
        } else {
            0
        };

        if target_n_cpu > 0
            && let Some(la) = cold_la
            && la.cpu_executor.is_some()
        {
            let mut guard = la.cpu_bounce.lock();
            // `ev_routes_ready.sync()` already guaranteed `a_bf16_opt`, `moe_indices`, and `moe_weights`
            // are finalized in GDDR7 and any prior layer's `ds_add_uva_f32_inplace` finished reading `cpu_out_uva`.
            check_cuda(
                // SAFETY: `a_bf16_opt` holds `[b, HIDDEN_SIZE]` BF16 and `h_norm_uva` is sized for `MAX_CPU_SPLIT_B`.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        guard.h_norm_uva.as_mut_ptr().cast(),
                        a_bf16_opt.cast(),
                        b * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>(),
                        swap_s,
                    )
                },
                "moe_cold_cpu_d2h_h_norm",
            )?;
            check_cuda(
                // SAFETY: `moe_indices` holds `[b, topk]` i32 and `indices_uva` is sized for `MAX_CPU_SPLIT_B * 8`.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        guard.indices_uva.as_mut_ptr().cast(),
                        moe_indices.cast(),
                        b * topk * std::mem::size_of::<i32>(),
                        swap_s,
                    )
                },
                "moe_cold_cpu_d2h_indices",
            )?;
            check_cuda(
                // SAFETY: `moe_weights` holds `[b, topk]` f32 and `weights_uva` is sized for `MAX_CPU_SPLIT_B * 8`.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        guard.weights_uva.as_mut_ptr().cast(),
                        moe_weights.cast(),
                        b * topk * std::mem::size_of::<f32>(),
                        swap_s,
                    )
                },
                "moe_cold_cpu_d2h_weights",
            )?;
            la.ev_cpu_inputs_ready.record(&self.swap_stream)?;
            let _ = self.swap_stream.is_idle();
            la.ev_cpu_inputs_ready.sync()?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);

            let idx_host = &guard.indices_uva.as_slice()[..b * topk];
            let wt_host = &guard.weights_uva.as_slice()[..b * topk];

            let mut backed_cands: Vec<CpuColdCandidate> = Vec::with_capacity(rem_u.len());
            for &u in &rem_u {
                let e_cold = cold_meta[1 + u];
                let backed_slot = if e_cold >= 0
                    && idx_usize(e_cold) < layer.uva_backing_slot.len()
                    && layer.uva_backing_slot[idx_usize(e_cold)] >= 0
                {
                    Some(layer.uva_backing_slot[idx_usize(e_cold)])
                } else {
                    None
                };
                if let Some(uva_slot) = backed_slot {
                    let mut tok_idxs = Vec::new();
                    let mut tok_wts = Vec::new();
                    for tok in 0..b {
                        let base = tok * topk;
                        for k in 0..topk {
                            if idx_host[base + k] == e_cold {
                                tok_idxs.push(tok);
                                tok_wts.push(wt_host[base + k]);
                            }
                        }
                    }
                    if tok_idxs.is_empty() {
                        gpu_u.push(u);
                    } else {
                        backed_cands.push(CpuColdCandidate {
                            u,
                            uva_slot,
                            tok_idxs,
                            tok_wts,
                        });
                    }
                } else {
                    gpu_u.push(u);
                }
            }

            // Prefer lower-token-count cold experts (`B_e = 1..2`, pure memory-bandwidth bound) on
            // Zen 5 DDR5 + AVX-512, keeping higher-`B_e` experts on GPU CE-DMA + SM120 Tensor Cores!
            backed_cands.sort_by_key(|c| (c.tok_idxs.len(), c.u));
            let take_cpu = target_n_cpu.min(backed_cands.len());
            let gpu_tail = backed_cands.split_off(take_cpu);
            cpu_cands = backed_cands;
            for c in gpu_tail {
                gpu_u.push(c.u);
            }
            gpu_u.sort_unstable();
            if !cpu_cands.is_empty() {
                bounce_guard = Some(guard);
            }
        } else {
            gpu_u = rem_u;
        }

        let uva_bytes = uva_slab.as_slice();
        let (cpu_ran, lookahead_launched) = {
            let mut cpu_job: Option<super::cpu_mxfp4::ColdCpuJob<'_>> = None;
            if !cpu_cands.is_empty()
                && let Some(la) = cold_la
                && let Some(ref cpu_exec) = la.cpu_executor
                && let Some(ref mut guard) = bounce_guard
            {
                let b_ref = &mut **guard;
                let x_slice = &b_ref.h_norm_uva.as_slice()[..b * ds41::HIDDEN_SIZE];
                let out_slice = &mut b_ref.cpu_out_uva.as_mut_slice()[..b * ds41::HIDDEN_SIZE];
                let mut tasks = Vec::with_capacity(cpu_cands.len());
                for cand in &cpu_cands {
                    let slot_off = crate::nums::dim_usize(cand.uva_slot) * super::EXP_STRIDE;
                    let expert = super::cpu_mxfp4::Mxfp4ExpertSlice::from_uva_slab_slot(
                        &uva_bytes[slot_off..slot_off + super::EXP_STRIDE],
                    )?;
                    tasks.push(super::cpu_mxfp4::ColdExpertTask {
                        expert,
                        token_indices: &cand.tok_idxs,
                        token_weights: &cand.tok_wts,
                    });
                }
                cpu_job = Some(cpu_exec.spawn_experts_batch_bf16(
                    &tasks,
                    x_slice,
                    ds41::HIDDEN_SIZE,
                    ds41::SWIGLU_LIMIT,
                    out_slice,
                    true,
                )?);
            }

            // GPU Copy-Engine staged cold loop for `gpu_u` (runs in parallel with `cpu_job`!).
            if !gpu_u.is_empty() {
                let total_slots = prefill.cold_stage_banks * prefill.cold_stage_per_bank;
                let max_ev = prefill.ev_stage_dma_done.len();
                let (num_banks, bank_slots) = if total_slots >= 8 && max_ev >= 4 {
                    let nb = (total_slots / 4).clamp(2, max_ev);
                    (nb, total_slots / nb)
                } else {
                    (
                        prefill.cold_stage_banks.max(1),
                        prefill.cold_stage_per_bank.max(1),
                    )
                };
                let n_gpu = gpu_u.len();
                let chunk_max = if n_gpu <= 4 {
                    1
                } else if n_gpu <= 12 {
                    2
                } else {
                    4
                }
                .min(bank_slots)
                .min(16)
                .max(1);

                let mut g_idx = 0usize;
                while g_idx < n_gpu {
                    let g_end = (g_idx + chunk_max).min(n_gpu);
                    let batch_u = &gpu_u[g_idx..g_end];
                    let b_len = batch_u.len();
                    let mut se = [-1i32; 16];
                    let mut uva_slots = [-1i16; 16];
                    let mut all_backed = true;
                    for (j, &u) in batch_u.iter().enumerate() {
                        let e_cold = cold_meta[1 + u];
                        se[j] = e_cold;
                        if e_cold >= 0
                            && idx_usize(e_cold) < layer.uva_backing_slot.len()
                            && layer.uva_backing_slot[idx_usize(e_cold)] >= 0
                        {
                            uva_slots[j] = layer.uva_backing_slot[idx_usize(e_cold)];
                        } else {
                            all_backed = false;
                        }
                    }

                    let runs = group_contiguous_u_runs(batch_u);
                    if all_backed && num_banks >= 2 && bank_slots >= b_len {
                        let cursor = prefill
                            .stage_bank_cursor
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let bank = cursor % num_banks;
                        if prefill.stage_bank_used[bank].load(std::sync::atomic::Ordering::Relaxed)
                        {
                            prefill.ev_stage_comp_done[bank].wait_on(&self.swap_stream)?;
                        }
                        // SAFETY: `bank * bank_slots + b_len <= total_slots <= lookahead_base_slot`
                        // stays strictly inside the normal prefix of `stage_slab`.
                        let exp_stride = self.expert_layout.stride;
                        let bank_base =
                            unsafe { stage_slab.as_ptr().add(bank * bank_slots * exp_stride) };
                        for (j, &uva_slot) in uva_slots[..b_len].iter().enumerate() {
                            // SAFETY: disjoint expert slot inside `bank`.
                            let dst_p = unsafe { bank_base.cast_mut().add(j * exp_stride) };
                            // SAFETY: live host UVA backing slot inside `uva_slab`.
                            let src_p = unsafe {
                                uva_slab
                                    .as_ptr()
                                    .add(crate::nums::dim_usize(uva_slot) * exp_stride)
                            };
                            check_cuda(
                                // SAFETY: non-overlapping live device and pinned UVA buffers of `exp_stride` bytes.
                                unsafe {
                                    ffi::ds_cuda_memcpy_h2d(
                                        dst_p.cast(),
                                        src_p.cast(),
                                        exp_stride,
                                        swap_s,
                                    )
                                },
                                "moe_cold_stage_h2d",
                            )?;
                        }
                        prefill.ev_stage_dma_done[bank].record(&self.swap_stream)?;
                        prefill.ev_stage_dma_done[bank].wait_on(stream)?;
                        for (u_first, u_last) in runs {
                            let t_start = cold_meta[1 + ds41::N_ROUTED_EXPERTS + u_first];
                            let t_end = cold_meta[1 + 2 * ds41::N_ROUTED_EXPERTS + u_last];
                            check_cuda(
                                // SAFETY: live device buffers; `bank_base` holds staged experts `se[..b_len]`.
                                unsafe {
                                    ffi::ds_moe_dp_staged_cold_range(
                                        layer.expert_ptr_table.as_ptr(),
                                        bank_base,
                                        se.as_ptr(),
                                        count_i32(b_len),
                                        moe_weights,
                                        moe_act,
                                        sub_out_f32,
                                        t_start,
                                        t_end,
                                        count_i32(b),
                                        count_i32(topk),
                                        n_loaded,
                                        d,
                                        count_i32(self.expert_layout.local_inter),
                                        ds41::SWIGLU_LIMIT,
                                        s,
                                    )
                                },
                                "moe_cold_staged_range",
                            )?;
                        }
                        prefill.ev_stage_comp_done[bank].record(stream)?;
                        prefill.stage_bank_used[bank]
                            .store(true, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        for (u_first, u_last) in runs {
                            let t_start = cold_meta[1 + ds41::N_ROUTED_EXPERTS + u_first];
                            let t_end = cold_meta[1 + 2 * ds41::N_ROUTED_EXPERTS + u_last];
                            check_cuda(
                                // SAFETY: direct UVA fallback over live device buffers for `[t_start, t_end)`.
                                unsafe {
                                    ffi::ds_moe_dp_staged_cold_range(
                                        layer.expert_ptr_table.as_ptr(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        0,
                                        moe_weights,
                                        moe_act,
                                        sub_out_f32,
                                        t_start,
                                        t_end,
                                        count_i32(b),
                                        count_i32(topk),
                                        n_loaded,
                                        d,
                                        count_i32(self.expert_layout.local_inter),
                                        ds41::SWIGLU_LIMIT,
                                        s,
                                    )
                                },
                                "moe_cold_direct_fallback",
                            )?;
                        }
                    }
                    g_idx = g_end;
                }
            }

            // Step C-1: Launch Layer `lid + 1` Router Lookahead GEMM + cold top-k selector on `stream`
            // using live `a_bf16_opt` as the residual proxy (`h_l ~= h_{l+1}`) into dedicated 24 KiB
            // `la.d_lookahead_logits` (NEVER clobbering Layer `lid`'s live `gate_logits`!).
            let mut la_launched = false;
            if let Some(la) = cold_la
                && la.lookahead_per_bank > 0
                && lid + 1 < self.layers.len()
                && b > 0
                && b <= super::MAX_CPU_SPLIT_B
                && !a_bf16_opt.is_null()
                && super::cold_lookahead_enabled(self.ep_size)
            {
                let next_layer = &self.layers[lid + 1];
                if next_layer.uva_expert_slab.is_some()
                    && next_layer.n_routed_experts == ds41::N_ROUTED_EXPERTS
                {
                    check_cuda(
                        // SAFETY: `a_bf16_opt` holds `[b, 5120]` BF16, `next_layer.gate_weight` is `[384, 5120]`,
                        // and `la.d_lookahead_logits` is dedicated `[MAX_CPU_SPLIT_B, 384]` F32.
                        unsafe {
                            if b <= 8 && !bf16_gate_fast_env() {
                                ffi::ds_bf16_gate_coop_f32(
                                    a_bf16_opt,
                                    next_layer.gate_weight.as_ptr(),
                                    la.d_lookahead_logits.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(ds41::N_ROUTED_EXPERTS),
                                    d,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    a_bf16_opt,
                                    next_layer.gate_weight.as_ptr(),
                                    la.d_lookahead_logits.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(ds41::N_ROUTED_EXPERTS),
                                    d,
                                    s,
                                )
                            }
                        },
                        "moe_lookahead_gate_proj",
                    )?;
                    check_cuda(
                        // SAFETY: live device/UVA buffers sized for `b <= MAX_CPU_SPLIT_B` and `max_k <= 8`.
                        unsafe {
                            ffi::ds_moe_lookahead_select_cold_topk(
                                la.d_lookahead_logits.as_ptr(),
                                next_layer.gate_bias.as_ptr(),
                                next_layer.expert_hbm_mask.as_ptr(),
                                next_layer.expert_ptr_table.as_ptr(),
                                la.d_lookahead_meta_uva.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(la.lookahead_per_bank),
                                s,
                            )
                        },
                        "moe_lookahead_select_cold_topk",
                    )?;
                    la.ev_lookahead_ready.record(stream)?;
                    la_launched = true;
                }
            }

            // Wait for Zen 5 AVX-512 `cpu_job` to complete before releasing borrows on `bounce_guard`.
            let did_cpu = if let Some(job) = cpu_job {
                job.wait();
                true
            } else {
                false
            };
            (did_cpu, la_launched)
        };

        // Step B-join: Accumulate Zen 5 AVX-512 CPU expert partials directly into GPU `sub_out_f32`!
        if cpu_ran {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let cpu_out_ptr = bounce_guard
                .as_ref()
                .expect("bounce_guard held while cpu_ran is true")
                .cpu_out_uva
                .as_ptr();
            check_cuda(
                // SAFETY: `cpu_job.wait()` + Release fence guarantees `cpu_out_uva` is finalized,
                // and `sub_out_f32` is live on `stream` with `b * HIDDEN_SIZE` elements.
                unsafe {
                    ffi::ds_add_uva_f32_inplace(
                        sub_out_f32,
                        cpu_out_ptr,
                        count_i32(b * ds41::HIDDEN_SIZE),
                        s,
                    )
                },
                "moe_cold_add_cpu_uva_f32",
            )?;
        }
        drop(bounce_guard);

        // Step C-2: Read Layer `lid + 1` lookahead predictions and enqueue async Copy-Engine H2D DMA
        // on `swap_stream` into ping-pong bank `(lid + 1) & 1`, overlapping behind Layer `lid + 1` Attn!
        if lookahead_launched
            && let Some(la) = cold_la
            && let Some(next_uva_slab) = self.layers[lid + 1].uva_expert_slab.as_ref()
        {
            let _ = stream.is_idle();
            la.ev_lookahead_ready.sync()?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);

            let next_lid = lid + 1;
            let next_layer = &self.layers[next_lid];
            let next_bank = next_lid & 1;
            let meta = la.d_lookahead_meta_uva.as_slice();
            let n_pred = idx_usize(meta[0].max(0))
                .min(la.lookahead_per_bank)
                .min(super::COLD_LOOKAHEAD_K);

            let mut pred_ids = [-1i32; super::COLD_LOOKAHEAD_K];
            let mut pred_uva_slots = [-1i16; super::COLD_LOOKAHEAD_K];
            let mut staged_cnt = 0usize;
            for j in 0..n_pred {
                let e_pred = meta[1 + j];
                if e_pred >= 0
                    && idx_usize(e_pred) < next_layer.uva_backing_slot.len()
                    && next_layer.uva_backing_slot[idx_usize(e_pred)] >= 0
                    && !pred_ids[..staged_cnt].contains(&e_pred)
                {
                    pred_ids[staged_cnt] = e_pred;
                    pred_uva_slots[staged_cnt] = next_layer.uva_backing_slot[idx_usize(e_pred)];
                    staged_cnt += 1;
                }
            }

            if staged_cnt > 0 {
                let comp_armed = la.banks.lock()[next_bank].comp_armed;
                if comp_armed {
                    la.ev_lookahead_comp_done[next_bank].wait_on(&self.swap_stream)?;
                }
                let la_slot_off = la.lookahead_base_slot + next_bank * la.lookahead_per_bank;
                let exp_stride = self.expert_layout.stride;
                // SAFETY: `la_slot_off + staged_cnt <= raw_stage_slots` stays strictly inside `stage_slab`.
                let dst_bank_base = unsafe { stage_slab.as_ptr().add(la_slot_off * exp_stride) };
                for (j, &uva_slot) in pred_uva_slots[..staged_cnt].iter().enumerate() {
                    // SAFETY: disjoint expert slot inside lookahead bank `next_bank`.
                    let dst_p = unsafe { dst_bank_base.cast_mut().add(j * exp_stride) };
                    // SAFETY: live host UVA backing slot inside `next_uva_slab`.
                    let src_p = unsafe {
                        next_uva_slab
                            .as_ptr()
                            .add(crate::nums::dim_usize(uva_slot) * exp_stride)
                    };
                    check_cuda(
                        // SAFETY: non-overlapping live device and pinned UVA buffers of `exp_stride` bytes.
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(dst_p.cast(), src_p.cast(), exp_stride, swap_s)
                        },
                        "moe_lookahead_stage_h2d",
                    )?;
                }
                la.ev_lookahead_dma_done[next_bank].record(&self.swap_stream)?;
                let mut banks = la.banks.lock();
                banks[next_bank] = super::LookaheadBankState {
                    layer_id: next_lid,
                    count: staged_cnt,
                    expert_ids: pred_ids,
                    dma_armed: true,
                    comp_armed: false,
                };
            } else {
                let mut banks = la.banks.lock();
                banks[next_bank].layer_id = usize::MAX;
                banks[next_bank].count = 0;
                banks[next_bank].dma_armed = false;
            }
        }

        Ok(())
    }

    /// Wave 46A: Shared MoE router dispatch for replicated-activation Narrow-TP and Single-Owner-TP
    /// decode. Uses the fused PDL 384-expert top-6 megakernel (`ds_ffn_router_hc_megakernel`,
    /// `h_b_hc = null`, 384 CTAs) when `SAGE_BACKBONE_ROUTER_MEGA` is enabled (default ON) and
    /// `1 <= b_global <= 16`, falling back to `gate_proj` + `ds_moe_gate_topk` otherwise.
    fn record_tp_moe_router(
        &self,
        dp: &DpScratch,
        lid: usize,
        b_global: usize,
        stream: &CudaStream,
        tags: [&'static str; 3],
    ) -> Result<()> {
        let [mega_tag, gate_tag, topk_tag] = tags;
        let layer = &self.layers[lid];
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();
        let use_router_mega = backbone_router_mega_enabled()
            && !bf16_gate_fast_env()
            && (1..=16).contains(&b_global)
            && layer.n_routed_experts == ds41::N_ROUTED_EXPERTS;
        if use_router_mega {
            return check_cuda(
                // SAFETY: Wave 46A fused PDL 384-expert top-6 router megakernel (`1 <= b_global <= 16`,
                // `h_b_hc = null` -> 384 CTAs router-only, `lid < 64`), writing `dp.gate_logits`,
                // `dp.moe_weights`, and `dp.moe_indices` identically for `ds_moe_grouped_mxfp4_forward`.
                unsafe {
                    ffi::ds_ffn_router_hc_megakernel(
                        self.scratch.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        dp.gate_logits.as_ptr().cast_mut(),
                        dp.moe_weights.as_ptr().cast_mut(),
                        dp.moe_indices.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        count_i32(lid),
                        count_i32(b_global),
                        ds41::ROUTED_SCALING_FACTOR,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        s,
                    )
                },
                mega_tag,
            );
        }
        if b_global <= 8 && !bf16_gate_fast_env() {
            check_cuda(
                // SAFETY: `self.scratch.h_norm` is bit-identical across all ranks (`b_global <= 8`).
                unsafe {
                    ffi::ds_bf16_gate_coop_f32(
                        self.scratch.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        dp.gate_logits.as_ptr().cast_mut(),
                        count_i32(b_global),
                        count_i32(ds41::N_ROUTED_EXPERTS),
                        d,
                        s,
                    )
                },
                gate_tag,
            )?;
        } else {
            check_cuda(
                // SAFETY: `self.scratch.h_norm` is bit-identical across all ranks (`b_global <= dp.max_global_b`).
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        self.scratch.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        dp.gate_logits.as_ptr().cast_mut(),
                        count_i32(b_global),
                        count_i32(ds41::N_ROUTED_EXPERTS),
                        d,
                        s,
                    )
                },
                gate_tag,
            )?;
        }
        check_cuda(
            // SAFETY: live device buffers sized for `b_global <= dp.max_global_b`.
            unsafe {
                ffi::ds_moe_gate_topk(
                    dp.gate_logits.as_ptr(),
                    layer.gate_bias.as_ptr(),
                    dp.moe_weights.as_ptr().cast_mut(),
                    dp.moe_indices.as_ptr().cast_mut(),
                    count_i32(b_global),
                    count_i32(ds41::N_ROUTED_EXPERTS),
                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                    ds41::ROUTED_SCALING_FACTOR,
                    s,
                )
            },
            topk_tag,
        )
    }

    /// Wave 23B: Zero-AG, 1-shot-AR MoE stage for single-owner `TP=N` mode (`1 <= b_global <= 8`).
    /// `self.scratch.h_norm` is already bit-identical on all ranks and `act_fp8_aux/act_sf_aux` is
    /// pre-quantized by `tp_hc_post_attn_pre_ffn_norm` (`out_extra=4`) when `b_global >= 2`!
    #[expect(
        clippy::too_many_arguments,
        reason = "single-owner TP MoE optionally fuses AR + masked TopK-sum + HC-Post + next/final RMSNorm"
    )]
    fn record_layer_moe_single_owner_tp(
        &self,
        lid: usize,
        b_global: usize,
        is_last: bool,
        fused_ar_norm: bool,
        stream: &CudaStream,
        aux_stream: &CudaStream,
    ) -> Result<()> {
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for DP-Attention")?;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();
        let aux = aux_stream.raw();
        let layer = &self.layers[lid];
        let n_loaded = count_i32(layer.n_routed_experts);
        let shared_inter = count_i32(layer.shared_w2.k);

        // `ev_fork_ffn` was already waited on `aux_stream` in `record_layer_attn_single_owner_tp`!
        // Enqueue shared expert on `aux_stream` immediately behind `hc_ffn_mixes_aux`.
        // When `dp_shared_full`, only Rank 0 runs the full shared expert while Ranks 1..N zero
        // `dp.sub_out` so the 1-shot AllReduce produces the exact 1.0x shared sum!
        if self.dp_shared_full && self.ep_rank != 0 {
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memset_async(
                        dp.sub_out.as_ptr().cast_mut().cast(),
                        0,
                        b_global * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>(),
                        aux,
                    )
                },
                "tp_shared_zero_nonrank0_aux",
            )?;
        } else {
            check_cuda(
                // SAFETY: `act_fp8_aux/sf_aux` prequantized by `out_extra=4` for MXFP8 `b_global >= 2`.
                unsafe {
                    if let Some(nv) = layer.shared_w13.nvfp4_for_m(b_global) {
                        ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                            self.scratch.h_norm.as_ptr(),
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            nv.alpha,
                            aux,
                        )
                    } else if b_global == 1 {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.h_norm.as_ptr(),
                            layer.shared_w13.weight.as_ptr(),
                            layer.shared_w13.scale.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            1,
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            aux,
                        )
                    } else {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w13.weight.as_ptr(),
                            layer.shared_w13.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            aux,
                        )
                    }
                },
                "tp_shared_w13_aux",
            )?;
            let tp_w2_nv = layer.shared_w2.nvfp4_for_m(b_global);
            check_cuda(
                // SAFETY: live device buffers on `aux_stream`.
                unsafe {
                    if tp_w2_nv.is_some() {
                        ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                            dp.ffn_gate.as_ptr(),
                            count_i32(b_global),
                            shared_inter,
                            ds41::SWIGLU_LIMIT,
                            aux,
                        )
                    } else if b_global == 1 {
                        ffi::ds_swiglu_stacked_bf16(
                            dp.ffn_gate.as_ptr(),
                            dp.ffn_act.as_ptr().cast_mut(),
                            1,
                            shared_inter,
                            ds41::SWIGLU_LIMIT,
                            aux,
                        )
                    } else {
                        ffi::ds_swiglu_stacked_mxfp8_aux(
                            dp.ffn_gate.as_ptr(),
                            count_i32(b_global),
                            shared_inter,
                            ds41::SWIGLU_LIMIT,
                            aux,
                        )
                    }
                },
                "tp_shared_swiglu_aux",
            )?;
            check_cuda(
                // SAFETY: live device buffers on `aux_stream`.
                unsafe {
                    if let Some(nv) = tp_w2_nv {
                        ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            dp.sub_out.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            nv.alpha,
                            aux,
                        )
                    } else if b_global == 1 {
                        ffi::ds_fp8_block32_gemm_bf16(
                            dp.ffn_act.as_ptr(),
                            layer.shared_w2.weight.as_ptr(),
                            layer.shared_w2.scale.as_ptr(),
                            dp.sub_out.as_ptr().cast_mut(),
                            1,
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            aux,
                        )
                    } else {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w2.weight.as_ptr(),
                            layer.shared_w2.scale_swizzled.as_ptr(),
                            dp.sub_out.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            aux,
                        )
                    }
                },
                "tp_shared_w2_aux",
            )?;
        }
        self.ev_join_ffn.record(aux_stream)?;

        // Main stream: router + Swap-AB PDL MoE reading local replicated `self.scratch.h_norm` directly!
        self.record_tp_moe_router(
            dp,
            lid,
            b_global,
            stream,
            [
                "tp_moe_router_megakernel",
                "tp_moe_gate_proj",
                "tp_moe_gate_topk",
            ],
        )?;
        let sub_out_f32_ptr = if fused_ar_norm {
            std::ptr::null_mut()
        } else {
            dp.sub_out_f32.as_ptr().cast_mut()
        };
        check_cuda(
            // SAFETY: when `fused_ar_norm`, `sub_out_f32 = null` enables zero-atomic `direct_partials`
            // Swap-AB (`b=2..16`) and skips `moe_w2_m1_reduce` (`b=1`), writing `[b*topk, 5120]` F32
            // directly into `self.scratch.moe_w2_partial_f32`!
            unsafe {
                ffi::ds_moe_grouped_mxfp4_forward(
                    self.scratch.h_norm.as_ptr(),
                    layer.expert_ptr_table.as_ptr(),
                    dp.moe_indices.as_ptr(),
                    dp.moe_weights.as_ptr(),
                    dp.moe_act.as_ptr().cast_mut(),
                    sub_out_f32_ptr,
                    self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                    self.scratch.moe_group_ws.as_ptr().cast_mut(),
                    std::ptr::null_mut(),
                    count_i32(b_global),
                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                    n_loaded,
                    d,
                    count_i32(self.expert_layout.local_inter),
                    ds41::SWIGLU_LIMIT,
                    s,
                )
            },
            "tp_moe_routed_mxfp4",
        )?;

        // Wait for `hc_ffn_mixes_aux + shared_w13 + swiglu + shared_w2`, then execute AR (+ fused epilogue)!
        self.ev_join_ffn.wait_on(stream)?;
        if fused_ar_norm {
            let fuse_next_attn = !(is_last || self.layers[lid + 1].engram.is_some());
            let (out_extra, next_pre_mix, norm_weight, out_norm) = if is_last {
                (
                    0,
                    self.scratch.pre_mix.as_ptr(),
                    self.final_norm.as_ptr(),
                    dp.h_norm_global.as_ptr().cast_mut(),
                )
            } else if fuse_next_attn {
                let next_out_extra = if self.layers[lid + 1].wq_a_kv.nvfp4_for_m(b_global).is_some()
                {
                    0
                } else {
                    2
                };
                (
                    next_out_extra,
                    self.scratch.pre_mix.as_ptr(),
                    self.layers[lid + 1].attn_norm.as_ptr(),
                    self.scratch.h_norm.as_ptr().cast_mut(),
                )
            } else {
                // Next layer has Engram (L0 -> L1, L13 -> L14): skip pre-attn RMSNorm (`out_extra = -1`).
                (-1, std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
            };
            check_cuda(
                // SAFETY: Wave 37B fused masked TopK-Sum (`src_mode=2`) + PCIe AR + HC-Post + RMSNorm!
                unsafe {
                    ffi::ds_p2p_allreduce_hc_post_norm_5120_bf16(
                        count_i32(self.ep_rank),
                        dp.sub_out.as_ptr(),
                        self.scratch.moe_w2_partial_f32.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        dp.moe_indices.as_ptr(),
                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                        n_loaded,
                        2,
                        self.scratch.h_hc_alt.as_ptr(),
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        self.scratch.h_hc.as_ptr().cast_mut(),
                        next_pre_mix,
                        norm_weight,
                        out_norm,
                        count_i32(b_global),
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "tp_moe_p2p_allreduce_hc_post_norm",
            )?;
        } else {
            check_cuda(
                // SAFETY: deterministic rank-order 1-shot (b<=6) / Ring (b=7,8) AR -> bit-identical `scratch.sub_out`!
                unsafe {
                    ffi::ds_p2p_allreduce_add_f32_to_bf16(
                        count_i32(self.ep_rank),
                        dp.sub_out.as_ptr(),
                        dp.sub_out_f32.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b_global * ds41::HIDDEN_SIZE),
                        s,
                    )
                },
                "tp_moe_p2p_allreduce",
            )?;
        }
        Ok(())
    }

    /// Wave 38A: Mirrored-KV Narrow `TP=2/4` MoE + TP-sliced Shared Expert on ALL ranks + PCIe Collective #2
    /// (FFN AR + HC-Post + Next Attn/Final Norm) + rank-local DSpark KV seed overlap at Layer 39.
    ///
    /// Returns `Ok(true)` iff Layer-39 `aux_stream` DSpark KV seeding was launched and awaits `ev_join_ffn`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirrored-KV Narrow TP MoE runs TP-sliced shared expert, routed MoE, P2P AR, HC-post/norm, and L39 DSpark seed"
    )]
    fn record_layer_moe_narrow_tp(
        &self,
        lid: usize,
        b_global: usize,
        local_b: usize,
        tok_off: usize,
        is_last: bool,
        allow_dspark_seed: bool,
        fused_ar_norm: bool,
        stream: &CudaStream,
        aux_stream: &CudaStream,
        phase_evs: Option<&[CudaEvent; 4]>,
    ) -> Result<bool> {
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for DP-Attention")?;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let aux = aux_stream.raw();
        let layer = &self.layers[lid];
        let n_loaded = count_i32(layer.n_routed_experts);
        let sw13 = layer.shared_w13_tp.as_ref().unwrap_or(&layer.shared_w13);
        let sw2 = layer.shared_w2_tp.as_ref().unwrap_or(&layer.shared_w2);
        let shared_inter = count_i32(sw2.k);

        // 1. Aux stream: 1/N TP-sliced Shared Expert on ALL ranks (`ev_fork_ffn` already waited in attn)!
        check_cuda(
            // SAFETY: `act_fp8_aux/sf_aux` prequantized by `narrow_out_extra=4` for all `b_global >= 1`
            // (routing `m == 1` `shared_w13_tp` [1152, 5120] to SM120 MXFP8 `NW2_KW2 sk=5` = 360 CTAs!).
            unsafe {
                if let Some(nv) = sw13.nvfp4_for_m(b_global) {
                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                        self.scratch.h_norm.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        dp.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b_global),
                        count_i32(sw13.n),
                        count_i32(sw13.k),
                        nv.alpha,
                        aux,
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        sw13.weight.as_ptr(),
                        sw13.scale_swizzled.as_ptr(),
                        dp.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b_global),
                        count_i32(sw13.n),
                        count_i32(sw13.k),
                        aux,
                    )
                }
            },
            "narrow_tp_shared_w13_aux",
        )?;
        let narrow_w2_nv = sw2.nvfp4_for_m(b_global);
        check_cuda(
            // SAFETY: live device buffers on `aux_stream`.
            unsafe {
                if narrow_w2_nv.is_some() {
                    ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                        dp.ffn_gate.as_ptr(),
                        count_i32(b_global),
                        shared_inter,
                        ds41::SWIGLU_LIMIT,
                        aux,
                    )
                } else if b_global == 1 {
                    ffi::ds_swiglu_stacked_bf16(
                        dp.ffn_gate.as_ptr(),
                        dp.ffn_act.as_ptr().cast_mut(),
                        1,
                        shared_inter,
                        ds41::SWIGLU_LIMIT,
                        aux,
                    )
                } else {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        dp.ffn_gate.as_ptr(),
                        count_i32(b_global),
                        shared_inter,
                        ds41::SWIGLU_LIMIT,
                        aux,
                    )
                }
            },
            "narrow_tp_shared_swiglu_aux",
        )?;
        check_cuda(
            // SAFETY: live device buffers on `aux_stream`; writes 1/N partial into `dp.sub_out`.
            unsafe {
                if let Some(nv) = narrow_w2_nv {
                    ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        dp.sub_out.as_ptr().cast_mut(),
                        count_i32(b_global),
                        count_i32(sw2.n),
                        count_i32(sw2.k),
                        nv.alpha,
                        aux,
                    )
                } else if b_global == 1 {
                    ffi::ds_fp8_block32_gemm_bf16(
                        dp.ffn_act.as_ptr(),
                        sw2.weight.as_ptr(),
                        sw2.scale.as_ptr(),
                        dp.sub_out.as_ptr().cast_mut(),
                        1,
                        count_i32(sw2.n),
                        count_i32(sw2.k),
                        aux,
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        sw2.weight.as_ptr(),
                        sw2.scale_swizzled.as_ptr(),
                        dp.sub_out.as_ptr().cast_mut(),
                        count_i32(b_global),
                        count_i32(sw2.n),
                        count_i32(sw2.k),
                        aux,
                    )
                }
            },
            "narrow_tp_shared_w2_aux",
        )?;
        self.ev_join_ffn.record(aux_stream)?;

        // 2. Main stream: router + TopK + Routed MXFP4 MoE on replicated `self.scratch.h_norm`!
        self.record_tp_moe_router(
            dp,
            lid,
            b_global,
            stream,
            [
                "narrow_tp_moe_router_megakernel",
                "narrow_tp_moe_gate_proj",
                "narrow_tp_moe_gate_topk",
            ],
        )?;
        if let Some(ev) = phase_evs {
            ev[0].record(stream)?;
        }
        let use_fused = fused_ar_norm && b_global <= 16;
        let sub_out_f32_ptr = if use_fused {
            std::ptr::null_mut()
        } else {
            dp.sub_out_f32.as_ptr().cast_mut()
        };
        check_cuda(
            // SAFETY: `sub_out_f32 = null` only when `fused_ar_norm && b_global <= 16` (`moe_w2_partial_f32` cap = 16).
            unsafe {
                ffi::ds_moe_grouped_mxfp4_forward(
                    self.scratch.h_norm.as_ptr(),
                    layer.expert_ptr_table.as_ptr(),
                    dp.moe_indices.as_ptr(),
                    dp.moe_weights.as_ptr(),
                    dp.moe_act.as_ptr().cast_mut(),
                    sub_out_f32_ptr,
                    self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                    self.scratch.moe_group_ws.as_ptr().cast_mut(),
                    std::ptr::null_mut(),
                    count_i32(b_global),
                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                    n_loaded,
                    d,
                    count_i32(self.expert_layout.local_inter),
                    ds41::SWIGLU_LIMIT,
                    s,
                )
            },
            "narrow_tp_moe_routed_mxfp4",
        )?;
        if let Some(ev) = phase_evs {
            ev[1].record(stream)?;
        }

        // 3. Wait for `hc_ffn_mixes + shared_w13_tp + swiglu + shared_w2_tp`, then run PCIe Collective #2!
        self.ev_join_ffn.wait_on(stream)?;
        if let Some(ev) = phase_evs {
            ev[2].record(stream)?;
        }
        let fuse_next_attn = !(is_last || self.layers[lid + 1].engram.is_some());
        if use_fused {
            let (out_extra, next_pre_mix, norm_weight, out_norm) = if is_last {
                (
                    0,
                    self.scratch.pre_mix.as_ptr(),
                    self.final_norm.as_ptr(),
                    dp.h_norm_global.as_ptr().cast_mut(),
                )
            } else if fuse_next_attn {
                let next_out_extra = if self.layers[lid + 1].wq_a_kv.nvfp4_for_m(b_global).is_some()
                {
                    0
                } else {
                    2
                };
                (
                    next_out_extra,
                    self.scratch.pre_mix.as_ptr(),
                    self.layers[lid + 1].attn_norm.as_ptr(),
                    self.scratch.h_norm.as_ptr().cast_mut(),
                )
            } else {
                // Next layer has Engram (L0 -> L1, L13 -> L14): skip pre-attn RMSNorm (`out_extra = -1`).
                (-1, std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
            };
            check_cuda(
                // SAFETY: fused masked TopK-Sum (`src_mode=2`) + PCIe AR + HC-Post + next/final RMSNorm.
                unsafe {
                    ffi::ds_p2p_allreduce_hc_post_norm_5120_bf16(
                        count_i32(self.ep_rank),
                        dp.sub_out.as_ptr(),
                        self.scratch.moe_w2_partial_f32.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        dp.moe_indices.as_ptr(),
                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                        n_loaded,
                        2,
                        self.scratch.h_hc_alt.as_ptr(),
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        self.scratch.h_hc.as_ptr().cast_mut(),
                        next_pre_mix,
                        norm_weight,
                        out_norm,
                        count_i32(b_global),
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "narrow_tp_moe_p2p_allreduce_hc_post_norm",
            )?;
        } else {
            check_cuda(
                // SAFETY: 100% CUDA-Graph safe AR of `(shared_tp_bf16 + routed_f32)` -> bit-identical `scratch.sub_out`.
                unsafe {
                    ffi::ds_p2p_allreduce_add_f32_to_bf16(
                        count_i32(self.ep_rank),
                        dp.sub_out.as_ptr(),
                        dp.sub_out_f32.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b_global * ds41::HIDDEN_SIZE),
                        s,
                    )
                },
                "narrow_tp_moe_p2p_allreduce",
            )?;
            if is_last || fuse_next_attn {
                let norm_w = if is_last {
                    self.final_norm.as_ptr()
                } else {
                    self.layers[lid + 1].attn_norm.as_ptr()
                };
                let out_norm = if is_last {
                    dp.h_norm_global.as_ptr().cast_mut()
                } else {
                    self.scratch.h_norm.as_ptr().cast_mut()
                };
                let out_extra = if fuse_next_attn
                    && self.layers[lid + 1].wq_a_kv.nvfp4_for_m(b_global).is_none()
                {
                    2
                } else {
                    0
                };
                check_cuda(
                    // SAFETY: live device buffers; writes Layer-39 `final_norm` straight into `dp.h_norm_global`.
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            self.scratch.sub_out.as_ptr(),
                            std::ptr::null_mut(),
                            self.scratch.h_hc_alt.as_ptr(),
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            self.scratch.h_hc.as_ptr().cast_mut(),
                            self.scratch.pre_mix.as_ptr(),
                            norm_w,
                            out_norm,
                            count_i32(b_global),
                            0,
                            0,
                            out_extra,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "narrow_tp_hc_post_ffn_pre_next_norm",
                )?;
            } else {
                // Next layer has Engram (L0 -> L1, L13 -> L14): skip pre-attn RMSNorm cleanly via `ds_hc_post_bf16`.
                check_cuda(
                    // SAFETY: live device buffers sized for `b_global`.
                    unsafe {
                        ffi::ds_hc_post_bf16(
                            self.scratch.sub_out.as_ptr(),
                            self.scratch.h_hc_alt.as_ptr(),
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            self.scratch.h_hc.as_ptr().cast_mut(),
                            count_i32(b_global),
                            d,
                            hc,
                            s,
                        )
                    },
                    "narrow_tp_hc_post_ffn",
                )?;
            }
        }

        let seeded = if is_last && local_b > 0 && allow_dspark_seed {
            self.record_dspark_seed_overlap_aux(local_b, tok_off, stream, aux_stream)?
        } else {
            false
        };
        if let Some(ev) = phase_evs {
            ev[3].record(stream)?;
        }
        Ok(seeded)
    }

    /// Records a full 40-layer DP-Attention + EP=N step (100% CUDA-Graph capturable!).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the exact per-step DP-Attention dimensions for graph capture"
    )]
    pub(super) fn record_dp_full_step(
        &self,
        local_b: usize,
        b_global: usize,
        engram_row_off: usize,
        rank_counts: &[i32; 16],
        lm_head_mode: LmHeadMode,
        skip_lm_head: bool,
        encoder_only: bool,
        use_dbo: bool,
        narrow_tp: bool,
        has_top_p: bool,
        ctx_bucket: u8,
        stream: &CudaStream,
    ) -> Result<()> {
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for DP-Attention")?;
        let eff_max_ctx = dp_eff_max_ctx(ctx_bucket, self.scratch.max_seq_len);
        let n_layers = self.layers.len();
        let active_layers = if encoder_only {
            super::ENC_SWA_LAYERS.min(n_layers)
        } else {
            n_layers
        };
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();

        let has_cold_uva = self.loaded_uva_experts > 0;
        if use_dbo {
            return self.record_dp_full_step_dbo(
                local_b,
                b_global,
                engram_row_off,
                rank_counts,
                lm_head_mode,
                skip_lm_head,
                encoder_only,
                has_top_p,
                ctx_bucket,
                stream,
            );
        }

        let use_gc_dec = dp_use_gc_decode(
            b_global,
            self.ep_size,
            skip_lm_head,
            encoder_only,
            has_cold_uva,
        );
        let aux_st = if use_gc_dec {
            &self.gc_aux_stream
        } else {
            &self.aux_stream
        };
        let comm_st = if use_gc_dec {
            &self.gc_comm_stream
        } else {
            &self.swap_stream
        };

        let strip_limit = dp_single_wave_strip_limit(self.scratch.attn_strip_cap);
        let use_attn_ag = dp_use_attn_ag_overlap(
            b_global,
            rank_counts,
            self.ep_size,
            skip_lm_head,
            encoder_only,
            has_cold_uva,
            strip_limit,
        );

        let single_owner_tp = if narrow_tp
            || self.layers[0].wq_b.weight.is_empty()
            || self.layers[0].wo_b.weight.is_empty()
        {
            None
        } else {
            dp_single_owner_tp_rank(
                b_global,
                rank_counts,
                self.ep_size,
                self.scratch.max_batch,
                encoder_only,
                has_cold_uva,
            )
        };

        let mut dspark_seed_inflight = false;
        let allow_dspark_seed =
            skip_lm_head || (local_b <= self.scratch.local_step_cap && b_global <= dp.max_global_b);
        let engram_raw_cap_rows = engram_use_raw_mxfp8(b_global).then_some(b_global);
        if narrow_tp {
            // Wave 38A / Wave 39B / Wave 43B-1: Mirrored-KV Narrow `TP=2/4` Decode (`C=1..32`, `B <= 128`
            // default / up to `256`, `160 -> 80` PCIe collectives/step with Q8 RHD/Ring AR for `b >= 16`,
            // 4x local 16-head MLA, boot-time `wo_b_tp` + TP-sliced shared expert, ZERO MoE AG, ZERO Final Norm AG).
            let fused_ar_ok = b_global <= 16 && self.ep_size >= 2 && self.ep_size.is_power_of_two();
            let use_fused_attn = fused_ar_norm_attn_enabled() && fused_ar_ok;
            let use_fused_moe = fused_ar_norm_moe_enabled() && fused_ar_ok;
            let tok_off = engram_row_off;
            for lid in 0..active_layers {
                let is_last = lid + 1 == active_layers;
                self.record_layer_attn_narrow_tp(
                    lid,
                    b_global,
                    local_b,
                    tok_off,
                    allow_dspark_seed,
                    eff_max_ctx,
                    use_fused_attn,
                    stream,
                    aux_st,
                    engram_raw_cap_rows,
                    None,
                )?;
                dspark_seed_inflight |= self.record_layer_moe_narrow_tp(
                    lid,
                    b_global,
                    local_b,
                    tok_off,
                    is_last,
                    allow_dspark_seed,
                    use_fused_moe,
                    stream,
                    aux_st,
                    None,
                )?;
            }
        } else if let Some(owner_rank) = single_owner_tp {
            // Wave 23B / Wave 37B / Wave 43B-1: `C=1` Single-Owner `TP=N` Replicated-Weight Attention + Replicated `h_hc`
            // + Fused `K_SPLIT=1` PCIe MoE AR + Masked TopK-Sum + HC-Post + RMSNorm (ZERO MoE AG, ZERO Final Norm AG).
            let is_owner = self.ep_rank == owner_rank;
            let use_fused_moe = fused_ar_norm_moe_enabled()
                && b_global <= 16
                && self.ep_size >= 2
                && self.ep_size.is_power_of_two();
            for lid in 0..active_layers {
                let is_last = lid + 1 == active_layers;
                self.record_layer_attn_single_owner_tp_ex(
                    lid,
                    b_global,
                    owner_rank,
                    allow_dspark_seed,
                    eff_max_ctx,
                    stream,
                    aux_st,
                    engram_raw_cap_rows,
                )?;
                self.record_layer_moe_single_owner_tp(
                    lid,
                    b_global,
                    is_last,
                    use_fused_moe,
                    stream,
                    aux_st,
                )?;
                if use_fused_moe {
                    if is_last && is_owner && allow_dspark_seed {
                        dspark_seed_inflight |=
                            self.record_dspark_seed_overlap_aux(b_global, 0, stream, aux_st)?;
                    }
                } else {
                    let norm_dst = if is_last {
                        Some(dp.h_norm_global.as_ptr().cast_mut())
                    } else {
                        None
                    };
                    dspark_seed_inflight |= self.record_layer_post_moe_local_dp_slice_out(
                        lid,
                        0,
                        b_global,
                        true,
                        is_owner && allow_dspark_seed,
                        norm_dst,
                        stream,
                        aux_st,
                    )?;
                }
            }
        } else if use_attn_ag {
            // Wave 21A / 23A / 58A / 62A: 2-Wave Strip-Attention (`Attn_0 -> AG_0 || Attn_1 -> AG_1`)
            // into ONE weight-stationary Super-Batch MoE pass (`B_global <= 8,192`) + 4-slice
            // W2/Q8-RS overlap + 2-strip overlapped Layer-39 `DSpark` KV seeding — 100% CUDA-Graph safe!
            let use_outlier16 = self.dp_use_outlier16_w4a4(b_global, has_cold_uva);
            let packed_row_bytes = if use_outlier16 {
                PACKED_OUTLIER16_ROW_BYTES
            } else {
                PACKED_MXFP8_ROW_BYTES
            };
            let (off0, rc0, off1, rc1) =
                dp_split_attn_ag_counts(rank_counts, self.ep_size, encoder_only, strip_limit);
            let h0 = idx_usize(rc0[self.ep_rank]);
            let h1 = idx_usize(rc1[self.ep_rank]);
            let my_off0 = idx_usize(off0[self.ep_rank]);
            let my_off1 = idx_usize(off1[self.ep_rank]);
            let ag_buf = dp.h_norm_global.as_ptr().cast::<u8>().cast_mut();
            let hc = count_i32(ds41::HC_MULT);

            let mut skipped_last_post_moe = false;
            for lid in 0..active_layers {
                if lid > 0 && h0 > 0 {
                    let _ = self.record_layer_post_moe_local_dp_slice(
                        lid - 1,
                        0,
                        h0,
                        true,
                        false,
                        stream,
                    )?;
                }
                if encoder_only
                    && lid + 1 == active_layers
                    && lid > 0
                    && self.layers[lid].engram.is_none()
                {
                    // Wave 27A: Final YOCO encoder layer (L20) — write `window_kv[20]` and
                    // `paged_kv[3]` for both halves, then skip dead `wq_b`, Indexer score/topk,
                    // Sparse MLA, `wo_a/wo_b`, P2P AG, Layer 20 MoE + Shared FFN, P2P RS, and `hc_post_ffn`!
                    if h0 > 0 {
                        self.record_layer_attn_kv_only_slice(lid, 0, h0, stream, aux_st)?;
                    }
                    if h1 > 0 {
                        let _ = self.record_layer_post_moe_local_dp_slice(
                            lid - 1,
                            h0,
                            h1,
                            true,
                            false,
                            stream,
                        )?;
                        self.record_layer_attn_kv_only_slice(lid, h0, h1, stream, aux_st)?;
                    }
                    skipped_last_post_moe = true;
                    break;
                }
                if h0 > 0 {
                    if !encoder_only
                        && allow_dspark_seed
                        && (37..=39).contains(&lid)
                        && let Some(ref dsp) = self.dspark
                    {
                        check_cuda(
                            // SAFETY: `h_hc` and `dsp.main_hidden` are sized for `local_step_cap >= h0`;
                            // extraction does not touch cuBLASLt's prequant activation buffer.
                            unsafe {
                                ffi::ds_extract_hc_mean_bf16(
                                    self.scratch.h_hc.as_ptr(),
                                    dsp.main_hidden.as_ptr().cast_mut(),
                                    count_i32(lid - 37),
                                    3,
                                    count_i32(h0),
                                    d,
                                    hc,
                                    s,
                                )
                            },
                            "dp_attn_ag_dspark_extract_h0",
                        )?;
                    }
                    let _ = self.record_layer_attn_inner_slice(
                        lid,
                        0,
                        h0,
                        engram_row_off,
                        engram_raw_cap_rows,
                        true,
                        true,
                        false,
                        false,
                        eff_max_ctx,
                        stream,
                        aux_st,
                        None,
                    )?;
                    self.record_dp_gate_pack_slice(
                        lid,
                        0,
                        h0,
                        my_off0,
                        ag_buf,
                        use_outlier16,
                        stream,
                    )?;
                }
                dp.ev_dbo_pack_a.record(stream)?;
                dp.ev_dbo_pack_a.wait_on(comm_st)?;
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_allgather_var_bytes_strided(
                            count_i32(self.ep_rank),
                            std::ptr::null(),
                            ag_buf,
                            off0.as_ptr(),
                            rc0.as_ptr(),
                            count_i32(packed_row_bytes),
                            comm_st.raw(),
                        )
                    },
                    "dp_p2p_ag_half0_strided",
                )?;

                if lid > 0 && h1 > 0 {
                    let _ = self.record_layer_post_moe_local_dp_slice(
                        lid - 1,
                        h0,
                        h1,
                        true,
                        false,
                        stream,
                    )?;
                }
                if h1 > 0 {
                    if !encoder_only
                        && allow_dspark_seed
                        && (37..=39).contains(&lid)
                        && let Some(ref dsp) = self.dspark
                    {
                        // SAFETY: `h0 + h1 == local_b <= local_step_cap`; `h_hc` holds `local_step_cap` rows.
                        let h_src = unsafe {
                            self.scratch
                                .h_hc
                                .as_ptr()
                                .add(h0 * ds41::HC_MULT * ds41::HIDDEN_SIZE)
                        };
                        // SAFETY: `dsp.main_hidden` holds `local_step_cap` rows.
                        let main_dst = unsafe {
                            dsp.main_hidden
                                .as_ptr()
                                .cast_mut()
                                .add(h0 * 3 * ds41::HIDDEN_SIZE)
                        };
                        check_cuda(
                            // SAFETY: live device buffers sized for `h1` rows at offset `h0`.
                            unsafe {
                                ffi::ds_extract_hc_mean_bf16(
                                    h_src,
                                    main_dst,
                                    count_i32(lid - 37),
                                    3,
                                    count_i32(h1),
                                    d,
                                    hc,
                                    s,
                                )
                            },
                            "dp_attn_ag_dspark_extract_h1",
                        )?;
                    }
                    let _ = self.record_layer_attn_inner_slice(
                        lid,
                        h0,
                        h1,
                        engram_row_off,
                        engram_raw_cap_rows,
                        true,
                        true,
                        false,
                        h0 > 0,
                        eff_max_ctx,
                        stream,
                        aux_st,
                        None,
                    )?;
                    self.record_dp_gate_pack_slice(
                        lid,
                        h0,
                        h1,
                        my_off1,
                        ag_buf,
                        use_outlier16,
                        stream,
                    )?;
                }
                dp.ev_dbo_pack_b.record(stream)?;
                dp.ev_dbo_pack_b.wait_on(comm_st)?;
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_allgather_var_bytes_strided(
                            count_i32(self.ep_rank),
                            std::ptr::null(),
                            ag_buf,
                            off1.as_ptr(),
                            rc1.as_ptr(),
                            count_i32(packed_row_bytes),
                            comm_st.raw(),
                        )
                    },
                    "dp_p2p_ag_half1_strided",
                )?;
                dp.ev_dbo_ag_b.record(comm_st)?;
                dp.ev_dbo_ag_b.wait_on(stream)?;

                self.record_layer_moe_dp_streams(
                    lid,
                    b_global,
                    rank_counts,
                    stream,
                    aux_st,
                    comm_st,
                    true,
                    true,
                    None,
                )?;
            }
            if !skipped_last_post_moe && local_b > 0 {
                let _ = self.record_layer_post_moe_local_dp(
                    active_layers - 1,
                    local_b,
                    true,
                    false,
                    stream,
                )?;
                if !encoder_only && allow_dspark_seed {
                    dspark_seed_inflight |=
                        self.record_dspark_seed_overlap_aux_2strip(h0, h1, stream, aux_st)?;
                }
            }
        } else {
            for lid in 0..active_layers {
                if encoder_only
                    && lid + 1 == active_layers
                    && lid > 0
                    && self.layers[lid].engram.is_none()
                {
                    // Wave 27A: Final YOCO encoder layer (L20) — write `window_kv[20]` and
                    // `paged_kv[3]`, then skip dead attention body, P2P AG, MoE, P2P RS, and `hc_post_ffn`!
                    if local_b > 0 {
                        self.record_layer_attn_kv_only_slice(lid, 0, local_b, stream, aux_st)?;
                    }
                    break;
                }
                if local_b > 0 {
                    let _ = self.record_layer_attn_inner_slice(
                        lid,
                        0,
                        local_b,
                        engram_row_off,
                        engram_raw_cap_rows,
                        true,
                        true,
                        allow_dspark_seed,
                        false,
                        eff_max_ctx,
                        stream,
                        aux_st,
                        None,
                    )?;
                }
                self.record_layer_moe_dp_streams(
                    lid,
                    b_global,
                    rank_counts,
                    stream,
                    aux_st,
                    comm_st,
                    use_gc_dec,
                    false,
                    None,
                )?;
                if local_b > 0 {
                    let is_last = lid + 1 == active_layers;
                    let seed_1strip =
                        allow_dspark_seed && super::batch_size_overlaps_dspark_seed(local_b);
                    dspark_seed_inflight |= self.record_layer_post_moe_local_dp_slice_out(
                        lid,
                        0,
                        local_b,
                        true,
                        seed_1strip,
                        None,
                        stream,
                        aux_st,
                    )?;
                    if is_last && !encoder_only && allow_dspark_seed && !seed_1strip {
                        // Wave 69A: Single-wave `local_b in 1025..=2048` reuses `dsp.main_x_raw`
                        // and `dsp.main_kv_raw` (`max_batch = 1057`) in two `<= 1024` strips on
                        // `aux_st` behind Layer-39 `final_norm` AG + `lm_head` (0 extra VRAM!).
                        let h0 = local_b / 2;
                        let h1 = local_b - h0;
                        dspark_seed_inflight |=
                            self.record_dspark_seed_overlap_aux_2strip(h0, h1, stream, aux_st)?;
                    }
                }
            }
        }

        if !skip_lm_head && !encoder_only && self.head_weight.is_some() {
            if !narrow_tp && single_owner_tp.is_none() {
                // Gather Layer-39 final_norm output [b_r, 5120] -> dp.h_norm_global[b_global, 5120]
                check_cuda(
                    // SAFETY: live device buffers on `stream`.
                    unsafe {
                        ffi::ds_p2p_allgather_var_bf16(
                            count_i32(self.ep_rank),
                            self.scratch.h_norm.as_ptr(),
                            dp.h_norm_global.as_ptr().cast_mut(),
                            rank_counts.as_ptr(),
                            d,
                            s,
                        )
                    },
                    "dp_p2p_allgather_final_norm",
                )?;
            }
            // Certified-exact MXFP8 progressive LM head (`b_global <= 16`) OR chunked BF16 vocab-sharded
            // LM head (`<= 2048` rows/strip -> cuts `head_weight` reloads 4x at B=4096!).
            // For `FullLogitsArgmax` (masked / legacy reject), LM head runs on-demand per chunk below.
            self.record_dp_lm_head_select(b_global, lm_head_mode, has_top_p, stream)?;
        }
        if dspark_seed_inflight {
            self.ev_join_ffn.wait_on(stream)?;
        }
        Ok(())
    }

    /// Wave 66B: Sharded target backbone `lm_head` GEMM (`[rows, HIDDEN_SIZE] -> [rows, lv]` f32).
    ///
    /// When `SAGE_TARGET_LM_HEAD_MXFP8=1` and the already-packed `ProgressiveLmHeadMxfp8` weight
    /// plane & workspace fit (`32 <= rows <= PROGRESSIVE_LM_HEAD_MAX_M`, `lv == self.head_local_vocab`,
    /// `(lv & 31) == 0`), executes `ds_cublaslt_mxfp8_gemm_bf16` into `prog.ws_coarse_bf16` followed
    /// by `ds_bf16_to_f32` into `out_f32` (`0 MiB` extra VRAM). Otherwise falls back to exact BF16
    /// `ds_cublaslt_bf16_gemm_f32`.
    fn record_target_lm_head_gemm_f32(
        &self,
        h_bf16: *const u16,
        out_f32: *mut f32,
        rows: usize,
        lv: usize,
        stream: &CudaStream,
        label: &str,
    ) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();
        if target_lm_head_mxfp8_env()
            && rows >= 32
            && rows <= super::PROGRESSIVE_LM_HEAD_MAX_M
            && lv == self.head_local_vocab
            && lv.is_multiple_of(32)
            && let Some(ref prog) = self.progressive_lm_head
            && prog.ws_coarse_bf16.len() >= rows * lv
            && prog.w_mxfp8.len() >= lv * ds41::HIDDEN_SIZE
        {
            check_cuda(
                // SAFETY: `prog.w_mxfp8` & `prog.w_scale_swizzled` are packed in exact SM120/cuBLASLt
                // MXFP8 layout for `[head_local_vocab, HIDDEN_SIZE]`, and `prog.ws_coarse_bf16` holds
                // `>= rows * lv` BF16 elements (never live across target `lm_head` call sites, which
                // execute sequentially on `stream` without overlapping DSpark draft).
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        h_bf16,
                        prog.w_mxfp8.as_ptr(),
                        prog.w_scale_swizzled.as_ptr(),
                        prog.ws_coarse_bf16.as_ptr().cast_mut(),
                        count_i32(rows),
                        count_i32(lv),
                        d,
                        s,
                    )
                },
                label,
            )?;
            check_cuda(
                // SAFETY: casts `[rows, lv]` BF16 logits from `prog.ws_coarse_bf16` into `out_f32`
                // on `stream` immediately after the MXFP8 GEMM completes.
                unsafe {
                    ffi::ds_bf16_to_f32(
                        prog.ws_coarse_bf16.as_ptr(),
                        out_f32,
                        count_i32(rows * lv),
                        s,
                    )
                },
                label,
            )?;
            return Ok(());
        }
        let head = self
            .head_weight
            .as_ref()
            .with_context(|| format!("head_weight not loaded for {label}"))?;
        check_cuda(
            // SAFETY: caller guarantees `h_bf16` holds `>= rows * HIDDEN_SIZE` BF16 elements and
            // `out_f32` holds `>= rows * lv` f32 elements on `stream`.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_f32(
                    h_bf16,
                    head.as_ptr(),
                    out_f32,
                    count_i32(rows),
                    count_i32(lv),
                    d,
                    s,
                )
            },
            label,
        )
    }

    /// Records the sharded Layer-39 `lm_head` + P2P winner selection on `stream` (100% CUDA-Graph safe!).
    ///
    /// - `LmHeadMode::ProgressiveMxfp8Greedy`: certified-exact SM120 MXFP8 coarse GEMM + 4 B/row BAR1
    ///   P2P global floor reduce + exact BF16 candidate refine + 8 B/row BAR1 P2P winner reduce
    ///   (supports both greedy `inv_t == 0` and exact Gumbel-Max `inv_t > 0`, `b_global <= 16`).
    /// - `LmHeadMode::ShardedGreedyArgmax`: chunked BF16 sharded GEMM + P2P sample/argmax
    ///   (uses Wave 36B `ds_p2p_sharded_sample_top_p_f32` when `has_top_p`, else `ds_p2p_sharded_sample_f32`).
    fn record_dp_lm_head_select(
        &self,
        b_global: usize,
        lm_head_mode: LmHeadMode,
        has_top_p: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for DP lm_head")?;
        let Some(ref head) = self.head_weight else {
            return Ok(());
        };
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();
        if super::cert_lm_head_backbone_enabled()
            && lm_head_mode == LmHeadMode::ProgressiveMxfp8Greedy
            && !has_top_p
            && b_global <= super::PROGRESSIVE_LM_HEAD_MAX_M.min(512)
            && let Some(ref prog) = self.progressive_lm_head
        {
            check_cuda(
                // SAFETY: all device & portable-pinned buffers are owned by `self` and sized for
                // `b_global <= PROGRESSIVE_LM_HEAD_MAX_M`, `head_local_vocab`, and `HIDDEN_SIZE`.
                // `ws_x_mxfp8`/`ws_x_sf` are unused (kernel uses cuBLASLt's main prequant buffers).
                unsafe {
                    ffi::ds_p2p_progressive_lm_head_select_mxfp8_bf16(
                        count_i32(self.ep_rank),
                        count_i32(self.head_vocab_offset),
                        count_i32(self.head_local_vocab),
                        count_i32(b_global),
                        d,
                        dp.h_norm_global.as_ptr(),
                        head.as_ptr(),
                        prog.w_mxfp8.as_ptr(),
                        prog.w_scale_swizzled.as_ptr(),
                        prog.w_row_meta.as_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        prog.ws_x_meta.as_ptr().cast_mut(),
                        prog.ws_coarse_bf16.as_ptr().cast_mut(),
                        prog.ws_cand_ids.as_ptr().cast_mut(),
                        prog.ws_cand_count.as_ptr().cast_mut(),
                        prog.ws_floor_key.as_ptr().cast_mut(),
                        count_i32(super::PROGRESSIVE_LM_HEAD_MAX_CANDS),
                        dp.inv_temps.as_ptr(),
                        dp.rng_seeds.as_ptr(),
                        dp.out_ids.as_ptr().cast_mut(),
                        s,
                    )
                },
                "dp_p2p_progressive_lm_head_mxfp8",
            )?;
            return Ok(());
        }
        if matches!(
            lm_head_mode,
            LmHeadMode::ShardedGreedyArgmax | LmHeadMode::ProgressiveMxfp8Greedy
        ) {
            let mut row_off = 0usize;
            while row_off < b_global {
                let cur = (b_global - row_off).min(DP_LM_HEAD_CHUNK);
                // SAFETY: `row_off + cur <= b_global <= dp.max_global_b`.
                let h_ptr = unsafe { dp.h_norm_global.as_ptr().add(row_off * ds41::HIDDEN_SIZE) };
                self.record_target_lm_head_gemm_f32(
                    h_ptr,
                    dp.local_logits.as_ptr().cast_mut(),
                    cur,
                    self.head_local_vocab,
                    stream,
                    "dp_lm_head_sharded",
                )?;
                if has_top_p {
                    check_cuda(
                        // SAFETY: Wave 36B zero-gather P2P exact nucleus (`top_p < 1.0`) sampler!
                        unsafe {
                            ffi::ds_p2p_sharded_sample_top_p_f32(
                                count_i32(self.ep_rank),
                                dp.local_logits.as_ptr(),
                                dp.inv_temps.as_ptr().add(row_off),
                                dp.top_ps.as_ptr().add(row_off),
                                dp.rng_seeds.as_ptr().add(row_off),
                                dp.out_ids.as_ptr().cast_mut().add(row_off),
                                count_i32(cur),
                                count_i32(self.head_vocab_offset),
                                count_i32(self.head_local_vocab),
                                s,
                            )
                        },
                        "dp_lm_head_sharded_sample_top_p",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: zero-bandwidth 8-byte/row P2P exact greedy or Gumbel-Max sampler!
                        unsafe {
                            ffi::ds_p2p_sharded_sample_f32(
                                count_i32(self.ep_rank),
                                dp.local_logits.as_ptr(),
                                dp.inv_temps.as_ptr().add(row_off),
                                dp.rng_seeds.as_ptr().add(row_off),
                                dp.out_ids.as_ptr().cast_mut().add(row_off),
                                count_i32(cur),
                                count_i32(self.head_vocab_offset),
                                count_i32(self.head_local_vocab),
                                s,
                            )
                        },
                        "dp_lm_head_sharded_sample",
                    )?;
                }
                row_off += cur;
            }
        }
        Ok(())
    }

    /// Wave 58A: 2-strip overlapped Layer-39 `DSpark` KV seeding on `aux_stream` behind `lm_head`
    /// for 2-wave strip-attention steps (`local_b = h0 + h1 <= local_step_cap = 2048`).
    /// Each strip (`h0 <= 1024`, `h1 <= 1024`) reuses `dsp.main_x_raw` and `dsp.main_kv_raw`
    /// (`max_batch = 1057`) with ZERO extra VRAM while keeping all 1,024 sequences' `DSpark`
    /// sliding-window KV 100% synced at `C = 1,024 x K = 5` (`B_global = 6,144`) and `K = 7` (`8,192`)!
    fn record_dspark_seed_overlap_aux_2strip(
        &self,
        h0: usize,
        h1: usize,
        stream: &CudaStream,
        aux_stream: &CudaStream,
    ) -> Result<bool> {
        let Some(ref dsp) = self.dspark else {
            return Ok(false);
        };
        let s0_ok = super::batch_size_overlaps_dspark_seed(h0);
        let s1_ok = super::batch_size_overlaps_dspark_seed(h1);
        if !s0_ok && !s1_ok {
            return Ok(false);
        }
        let aux = aux_stream.raw();
        let layer_stride_bytes =
            self.scratch.max_batch * super::WINDOW_RING_CAP * super::WIN_KV_BYTES;
        self.ev_fork_shared.record(stream)?;
        self.ev_fork_shared.wait_on(aux_stream)?;
        for (row_off, strip_b) in [(0usize, h0), (h0, h1)] {
            if !super::batch_size_overlaps_dspark_seed(strip_b) {
                continue;
            }
            // SAFETY: `dsp.main_hidden` holds `local_step_cap >= row_off + strip_b` rows.
            let main_hidden_src = unsafe {
                dsp.main_hidden
                    .as_ptr()
                    .add(row_off * 3 * ds41::HIDDEN_SIZE)
            };
            check_cuda(
                // SAFETY: `main_hidden_src` and `dsp.main_x_raw` (`max_batch >= strip_b <= 1024`) are live.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                        main_hidden_src,
                        dsp.main_proj.weight.as_ptr(),
                        dsp.main_proj.scale_swizzled.as_ptr(),
                        dsp.main_x_raw.as_ptr().cast_mut(),
                        count_i32(strip_b),
                        count_i32(dsp.main_proj.n),
                        count_i32(dsp.main_proj.k),
                        aux,
                    )
                },
                "dp_dspark_main_proj_aux_2strip",
            )?;
            check_cuda(
                // SAFETY: fused `RMSNorm(main_x_raw, main_norm)` + merged 3-layer `main_kv_proj`.
                unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_aux(
                        dsp.main_x_raw.as_ptr(),
                        dsp.main_norm.as_ptr(),
                        dsp.main_kv_proj.weight.as_ptr(),
                        dsp.main_kv_proj.scale_swizzled.as_ptr(),
                        dsp.main_kv_raw.as_ptr().cast_mut(),
                        count_i32(strip_b),
                        count_i32(dsp.main_kv_proj.n),
                        count_i32(dsp.main_kv_proj.k),
                        ds41::RMS_NORM_EPS,
                        aux,
                    )
                },
                "dp_dspark_main_kv_proj_aux_2strip",
            )?;
            // SAFETY: `d_pos_ids` holds `local_step_cap >= row_off + strip_b` entries.
            let pos_slice = unsafe { self.scratch.d_pos_ids.as_ptr().add(row_off) };
            // SAFETY: `d_seq_slots` holds `local_step_cap >= row_off + strip_b` entries.
            let slot_slice = unsafe { self.scratch.d_seq_slots.as_ptr().add(row_off) };
            check_cuda(
                // SAFETY: `dsp.window_kv` uses `layer_stride_bytes` keyed by `scratch.max_batch`.
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_multi_layer_mxfp8(
                        dsp.main_kv_raw.as_ptr(),
                        dsp.main_kv_norm.as_ptr(),
                        self.rope_cos_sin_sw.as_ptr(),
                        pos_slice,
                        slot_slice,
                        dsp.window_kv.as_ptr().cast_mut(),
                        layer_stride_bytes,
                        count_i32(ds41::NUM_MTP_LAYERS),
                        count_i32(super::WINDOW_RING_CAP),
                        count_i32(strip_b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        aux,
                    )
                },
                "dp_dspark_seed_kv_scatter_multi_aux_2strip",
            )?;
        }
        self.ev_join_ffn.record(aux_stream)?;
        Ok(true)
    }

    /// Local router gate + top-k + in-place MXFP8+routes (or Wave 62A Outlier-16+routes) pack
    /// for one strip-attention / DBO micro-batch slice.
    #[expect(clippy::too_many_arguments)]
    fn record_dp_gate_pack_slice(
        &self,
        lid: usize,
        local_row_off: usize,
        local_b: usize,
        my_tok_off: usize,
        ag_buf_base: *mut u8,
        use_outlier16: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        if local_b == 0 {
            return Ok(());
        }
        let packed_row_bytes = if use_outlier16 {
            PACKED_OUTLIER16_ROW_BYTES
        } else {
            PACKED_MXFP8_ROW_BYTES
        };
        let layer = &self.layers[lid];
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();
        // SAFETY: `scratch.h_norm` holds `>= local_row_off + local_b` rows; `ag_buf_base` holds `>= my_tok_off + local_b` packed rows.
        unsafe {
            let h_norm_p = self
                .scratch
                .h_norm
                .as_ptr()
                .add(local_row_off * ds41::HIDDEN_SIZE);
            check_cuda(
                if local_b <= 8 && !bf16_gate_fast_env() {
                    ffi::ds_bf16_gate_coop_f32(
                        h_norm_p,
                        layer.gate_weight.as_ptr(),
                        self.scratch.gate_logits.as_ptr().cast_mut(),
                        count_i32(local_b),
                        count_i32(ds41::N_ROUTED_EXPERTS),
                        d,
                        s,
                    )
                } else {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        h_norm_p,
                        layer.gate_weight.as_ptr(),
                        self.scratch.gate_logits.as_ptr().cast_mut(),
                        count_i32(local_b),
                        count_i32(ds41::N_ROUTED_EXPERTS),
                        d,
                        s,
                    )
                },
                "dbo_local_moe_gate_proj",
            )?;
            check_cuda(
                ffi::ds_moe_gate_topk(
                    self.scratch.gate_logits.as_ptr(),
                    layer.gate_bias.as_ptr(),
                    self.scratch.moe_weights.as_ptr().cast_mut(),
                    self.scratch.moe_indices.as_ptr().cast_mut(),
                    count_i32(local_b),
                    count_i32(ds41::N_ROUTED_EXPERTS),
                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                    ds41::ROUTED_SCALING_FACTOR,
                    s,
                ),
                "dbo_local_moe_gate_topk",
            )?;
            let dst_u8 = ag_buf_base.add(my_tok_off * packed_row_bytes);
            check_cuda(
                if use_outlier16 {
                    ffi::ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
                        h_norm_p,
                        self.scratch.moe_indices.as_ptr(),
                        self.scratch.moe_weights.as_ptr(),
                        dst_u8,
                        count_i32(local_b),
                        d,
                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                        s,
                    )
                } else {
                    ffi::ds_moe_pack_bf16_to_mxfp8_routes(
                        h_norm_p,
                        self.scratch.moe_indices.as_ptr(),
                        self.scratch.moe_weights.as_ptr(),
                        dst_u8,
                        count_i32(local_b),
                        d,
                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                        s,
                    )
                },
                if use_outlier16 {
                    "dbo_pack_outlier16_routes"
                } else {
                    "dbo_pack_mxfp8_routes"
                },
            )?;
        }
        Ok(())
    }

    /// Unpack + concurrent sliced shared expert (`aux`) + full-width routed MXFP4 MoE (`comp`)
    /// for one DBO micro-batch slice, writing into disjoint `(sub_bf16, sub_f32)` halves.
    #[expect(clippy::too_many_arguments)]
    fn record_dp_moe_compute_slice(
        &self,
        lid: usize,
        b_sub_global: usize,
        ag_buf_base: *const u8,
        sub_bf16_out: *mut u16,
        sub_f32_out: *mut f32,
        comp: &CudaStream,
        aux: &CudaStream,
    ) -> Result<()> {
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for DBO")?;
        let layer = &self.layers[lid];
        let d = count_i32(ds41::HIDDEN_SIZE);
        let n_loaded = count_i32(layer.n_routed_experts);
        let shared_inter = count_i32(layer.shared_w2.k);
        let s = comp.raw();
        let a = aux.raw();

        check_cuda(
            // SAFETY: unpacks `[b_sub_global, 5328]` into internal `(a_fp8, a_sf)` + `dp.moe_{indices,weights}`.
            unsafe {
                ffi::ds_moe_unpack_mxfp8_routes(
                    ag_buf_base,
                    dp.moe_indices.as_ptr().cast_mut(),
                    dp.moe_weights.as_ptr().cast_mut(),
                    count_i32(b_sub_global),
                    d,
                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                    s,
                )
            },
            "dbo_unpack_mxfp8_routes",
        )?;

        self.ev_fork_shared.record(comp)?;
        self.ev_fork_shared.wait_on(aux)?;
        if self.dp_shared_full && self.ep_rank != 0 {
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memset_async(
                        sub_bf16_out.cast(),
                        0,
                        b_sub_global * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>(),
                        a,
                    )
                },
                "dbo_shared_zero_nonrank0_aux",
            )?;
        } else {
            check_cuda(
                // SAFETY: live device buffers on `aux`; reads pre-quantized `(a_fp8, a_sf)`.
                unsafe {
                    if let Some(nv) = layer.shared_w13.nvfp4_for_m(b_sub_global) {
                        ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_moe_prequant_aux(
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            count_i32(b_sub_global),
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            nv.alpha,
                            a,
                        )
                    } else {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_moe_prequant_aux(
                            layer.shared_w13.weight.as_ptr(),
                            layer.shared_w13.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            count_i32(b_sub_global),
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            a,
                        )
                    }
                },
                "dbo_shared_w13_aux",
            )?;
            let dbo_w2_nv = layer.shared_w2.nvfp4_for_m(b_sub_global);
            check_cuda(
                // SAFETY: live device buffers on `aux`.
                unsafe {
                    if dbo_w2_nv.is_some() {
                        ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                            dp.ffn_gate.as_ptr(),
                            count_i32(b_sub_global),
                            shared_inter,
                            ds41::SWIGLU_LIMIT,
                            a,
                        )
                    } else {
                        ffi::ds_swiglu_stacked_mxfp8_aux(
                            dp.ffn_gate.as_ptr(),
                            count_i32(b_sub_global),
                            shared_inter,
                            ds41::SWIGLU_LIMIT,
                            a,
                        )
                    }
                },
                "dbo_shared_swiglu_aux",
            )?;
            check_cuda(
                // SAFETY: writes disjoint `[b_sub_global, 5120]` BF16 slice into `sub_bf16_out`.
                unsafe {
                    if let Some(nv) = dbo_w2_nv {
                        ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            sub_bf16_out,
                            count_i32(b_sub_global),
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            nv.alpha,
                            a,
                        )
                    } else {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w2.weight.as_ptr(),
                            layer.shared_w2.scale_swizzled.as_ptr(),
                            sub_bf16_out,
                            count_i32(b_sub_global),
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            a,
                        )
                    }
                },
                "dbo_shared_w2_aux",
            )?;
        }
        self.ev_join_ffn.record(aux)?;

        // Single full-width W13 + W2 (ZERO column-split re-reads since RS overlaps 100% with the other micro-batch!).
        check_cuda(
            // SAFETY: writes disjoint `[b_sub_global, 5120]` F32 slice into `sub_f32_out`.
            unsafe {
                ffi::ds_moe_prefill_mxfp4_forward_prequant(
                    layer.expert_ptr_table.as_ptr(),
                    dp.moe_indices.as_ptr(),
                    dp.moe_weights.as_ptr(),
                    dp.moe_act.as_ptr().cast_mut(),
                    sub_f32_out,
                    count_i32(b_sub_global),
                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                    n_loaded,
                    d,
                    count_i32(self.expert_layout.local_inter),
                    ds41::SWIGLU_LIMIT,
                    s,
                )
            },
            "dbo_moe_prefill_prequant",
        )?;
        self.ev_join_ffn.wait_on(comp)?;
        Ok(())
    }

    /// True SM-Partitioned CUDA Green Context Dual-Batch Overlap (DBO) across all 40 layers!
    ///
    /// Splits `[0..b_global]` into Microbatch A and Microbatch B ping-ponging across:
    /// - Compute Green Context (`172 SMs`, `comp` + `aux`): `Attn_A -> Attn_B -> MoE_A -> MoE_B`
    /// - Comm Green Context (`16 SMs`, `comm`, zero SM starvation): `AG_A -> AG_B -> RS_A -> RS_B`
    ///
    /// Hides ~100% of BOTH PCIe Gen 5 Ring All-Gather AND Ring Reduce-Scatter behind Attention + MoE compute
    /// with ZERO extra VRAM, ZERO token reordering, and 100% CUDA-Graph capture compatibility!
    #[expect(clippy::too_many_arguments, clippy::too_many_lines)]
    fn record_dp_full_step_dbo(
        &self,
        _local_b: usize,
        b_global: usize,
        engram_row_off: usize,
        rank_counts: &[i32; 16],
        lm_head_mode: LmHeadMode,
        skip_lm_head: bool,
        encoder_only: bool,
        has_top_p: bool,
        ctx_bucket: u8,
        comp: &CudaStream,
    ) -> Result<()> {
        const PACKED_ROW_BYTES: usize =
            ds41::HIDDEN_SIZE + (ds41::HIDDEN_SIZE >> 5) + ds41::NUM_EXPERTS_PER_TOK * 8;
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for DBO")?;
        let eff_max_ctx = dp_eff_max_ctx(ctx_bucket, self.scratch.max_seq_len);
        let n_layers = if encoder_only {
            super::ENC_SWA_LAYERS.min(self.layers.len())
        } else {
            self.layers.len()
        };
        let d = count_i32(ds41::HIDDEN_SIZE);
        let aux = &self.gc_aux_stream;
        let comm = &self.gc_comm_stream;

        let (rc_a, rc_b, global_a, global_b) = dp_split_rank_counts(rank_counts, self.ep_size);
        let local_a = idx_usize(rc_a[self.ep_rank]);
        let local_b2 = idx_usize(rc_b[self.ep_rank]);
        let mut my_off_a = 0usize;
        let mut my_off_b = 0usize;
        for r in 0..self.ep_rank {
            my_off_a += idx_usize(rc_a[r]);
            my_off_b += idx_usize(rc_b[r]);
        }

        // Disjoint halves inside existing `dp.h_norm_global`, `dp.sub_out`, `dp.sub_out_f32`, `scratch.sub_out`!
        let ag_half_bytes = (dp.max_global_b / 2) * ds41::HIDDEN_SIZE * 2;
        let ag_buf_a = dp.h_norm_global.as_ptr().cast::<u8>().cast_mut();
        // SAFETY: `ag_half_bytes` is the exact midpoint of `dp.h_norm_global` (`20 MiB` at 4096) and 256B-aligned.
        let ag_buf_b = unsafe { ag_buf_a.add(ag_half_bytes) };
        let sub_bf16_a = dp.sub_out.as_ptr().cast_mut();
        let sub_f32_a = dp.sub_out_f32.as_ptr().cast_mut();
        // SAFETY: `global_a + global_b == b_global <= dp.max_global_b`.
        let (sub_bf16_b, sub_f32_b) = unsafe {
            (
                sub_bf16_a.add(global_a * ds41::HIDDEN_SIZE),
                sub_f32_a.add(global_a * ds41::HIDDEN_SIZE),
            )
        };
        let local_sub_a = self.scratch.sub_out.as_ptr().cast_mut();
        // SAFETY: `local_a + local_b2 == local_b <= scratch.max_batch`.
        let local_sub_b = unsafe { local_sub_a.add(local_a * ds41::HIDDEN_SIZE) };
        let engram_raw_cap_rows = engram_use_raw_mxfp8(b_global).then_some(b_global);

        for lid in 0..n_layers {
            // 1. PostMoE_A(lid-1) + Attn_A(lid) + Gate/Pack_A -> fork AG_A on `comm`!
            if lid > 0 {
                dp.ev_dbo_rs_a.wait_on(comp)?;
                dp.ev_dbo_hc_a.wait_on(comp)?;
                let _ = self.record_layer_post_moe_local_dp_slice(
                    lid - 1,
                    0,
                    local_a,
                    true,
                    false,
                    comp,
                )?;
            }
            let _ = self.record_layer_attn_inner_slice(
                lid,
                0,
                local_a,
                engram_row_off,
                engram_raw_cap_rows,
                true,
                true,
                false,
                false,
                eff_max_ctx,
                comp,
                aux,
                None,
            )?;
            dp.ev_dbo_hc_a.record(aux)?;
            self.record_dp_gate_pack_slice(lid, 0, local_a, my_off_a, ag_buf_a, false, comp)?;
            dp.ev_dbo_pack_a.record(comp)?;
            dp.ev_dbo_pack_a.wait_on(comm)?;
            check_cuda(
                // SAFETY: `ag_buf_a` holds `global_a * PACKED_ROW_BYTES`; `comm` runs on isolated Comm GreenCtx!
                unsafe {
                    ffi::ds_p2p_allgather_var_bytes(
                        count_i32(self.ep_rank),
                        std::ptr::null(),
                        ag_buf_a,
                        rc_a.as_ptr(),
                        count_i32(PACKED_ROW_BYTES),
                        comm.raw(),
                    )
                },
                "dbo_p2p_ag_a",
            )?;
            dp.ev_dbo_ag_a.record(comm)?;

            // 2. PostMoE_B(lid-1) + Attn_B(lid) + Gate/Pack_B (OVERLAPS WITH AG_A!) -> fork AG_B on `comm`!
            if lid > 0 {
                dp.ev_dbo_rs_b.wait_on(comp)?;
                dp.ev_dbo_hc_b.wait_on(comp)?;
                let _ = self.record_layer_post_moe_local_dp_slice(
                    lid - 1,
                    local_a,
                    local_b2,
                    true,
                    false,
                    comp,
                )?;
            }
            let _ = self.record_layer_attn_inner_slice(
                lid,
                local_a,
                local_b2,
                engram_row_off,
                engram_raw_cap_rows,
                true,
                true,
                false,
                true,
                eff_max_ctx,
                comp,
                aux,
                None,
            )?;
            dp.ev_dbo_hc_b.record(aux)?;
            self.record_dp_gate_pack_slice(
                lid, local_a, local_b2, my_off_b, ag_buf_b, false, comp,
            )?;
            dp.ev_dbo_pack_b.record(comp)?;
            dp.ev_dbo_pack_b.wait_on(comm)?;
            check_cuda(
                // SAFETY: `ag_buf_b` holds `global_b * PACKED_ROW_BYTES`, completely disjoint from `ag_buf_a`!
                unsafe {
                    ffi::ds_p2p_allgather_var_bytes(
                        count_i32(self.ep_rank),
                        std::ptr::null(),
                        ag_buf_b,
                        rc_b.as_ptr(),
                        count_i32(PACKED_ROW_BYTES),
                        comm.raw(),
                    )
                },
                "dbo_p2p_ag_b",
            )?;
            dp.ev_dbo_ag_b.record(comm)?;

            // 3. MoE_A(lid) (OVERLAPS WITH AG_B!) -> fork RS_A on `comm`!
            dp.ev_dbo_ag_a.wait_on(comp)?;
            self.record_dp_moe_compute_slice(
                lid, global_a, ag_buf_a, sub_bf16_a, sub_f32_a, comp, aux,
            )?;
            dp.ev_dbo_moe_a.record(comp)?;
            dp.ev_dbo_moe_a.wait_on(comm)?;
            self.record_dp_reducescatter_zero_f32(
                sub_bf16_a,
                sub_f32_a,
                local_sub_a,
                &rc_a,
                global_a,
                false,
                comm,
                "dbo_p2p_rs_a",
            )?;
            dp.ev_dbo_rs_a.record(comm)?;

            // 4. MoE_B(lid) (OVERLAPS WITH RS_A!) -> fork RS_B on `comm`!
            dp.ev_dbo_ag_b.wait_on(comp)?;
            self.record_dp_moe_compute_slice(
                lid, global_b, ag_buf_b, sub_bf16_b, sub_f32_b, comp, aux,
            )?;
            dp.ev_dbo_moe_b.record(comp)?;
            dp.ev_dbo_moe_b.wait_on(comm)?;
            self.record_dp_reducescatter_zero_f32(
                sub_bf16_b,
                sub_f32_b,
                local_sub_b,
                &rc_b,
                global_b,
                false,
                comm,
                "dbo_p2p_rs_b",
            )?;
            dp.ev_dbo_rs_b.record(comm)?;
        }

        // Final layer post-MoE + RMSNorm for both micro-batches (re-assembles contiguous `scratch.h_norm[0..local_b]`).
        dp.ev_dbo_rs_a.wait_on(comp)?;
        dp.ev_dbo_hc_a.wait_on(comp)?;
        let _ =
            self.record_layer_post_moe_local_dp_slice(n_layers - 1, 0, local_a, true, false, comp)?;
        dp.ev_dbo_rs_b.wait_on(comp)?;
        dp.ev_dbo_hc_b.wait_on(comp)?;
        let _ = self.record_layer_post_moe_local_dp_slice(
            n_layers - 1,
            local_a,
            local_b2,
            true,
            false,
            comp,
        )?;

        if !skip_lm_head && self.head_weight.is_some() {
            let s = comp.raw();
            check_cuda(
                // SAFETY: live device buffers on `comp`; `comm` is idle after `ev_dbo_rs_b`.
                unsafe {
                    ffi::ds_p2p_allgather_var_bf16(
                        count_i32(self.ep_rank),
                        self.scratch.h_norm.as_ptr(),
                        dp.h_norm_global.as_ptr().cast_mut(),
                        rank_counts.as_ptr(),
                        d,
                        s,
                    )
                },
                "dbo_p2p_allgather_final_norm",
            )?;
            self.record_dp_lm_head_select(b_global, lm_head_mode, has_top_p, comp)?;
        }
        Ok(())
    }

    /// Executes one DP-Attention real-KV step on Rank 0 (coordinating workers `1..ep_size`).
    /// Supports both decode (`skip_lm_head = false`) and packed short prefill (`skip_lm_head = true`),
    /// across arbitrary `1 <= B_global <= dp_max_global_b` (up to 256 on 4 GPUs, 512 on 8-9 GPUs!).
    #[expect(
        clippy::too_many_arguments,
        reason = "public-crate forward entry matching decode.rs signature"
    )]
    pub(super) fn dp_forward_real_step_inner<F: FnOnce()>(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
        skip_lm_head: bool,
        encoder_only: bool,
        force_full_logits: bool,
        batch_reject_rows: &[super::decode::BatchRejectRow],
        post_step_hook: F,
    ) -> Result<Vec<u32>> {
        let (out, _) = self.dp_forward_real_step_impl(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            rng_states,
            skip_lm_head,
            encoder_only,
            force_full_logits,
            batch_reject_rows,
            None,
            None,
            post_step_hook,
        )?;
        Ok(out)
    }

    /// Wave 35C: Runs ONE lockstep DP step across all `token_ids` (skipping full-batch `lm_head`),
    /// then evaluates sharded `lm_head` and samples ONLY on `emit_rows`!
    ///
    /// Uses zero-gather 8 B/row P2P sharded sampling (`ds_p2p_sharded_sample_f32`) when every
    /// emitted row has `temp <= 1e-4 || top_p >= 0.9999`, and falls back cleanly to chunked
    /// `ds_p2p_gather_vocab_f32` + GPU exact top-p sampling otherwise. Returns sampled token IDs
    /// in exact `emit_rows` order.
    ///
    /// # Errors
    ///
    /// Fails if DP-Attention is disabled, shapes mismatch, or any CUDA/worker step errors.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches the public Wave 35B/35C scheduler contract signature"
    )]
    pub fn forward_dp_step_skip_lm_head_and_sample_rows(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        emit_rows: &[usize],
        temps: &[f32],
        top_ps: &[f32],
        rng_seeds: &[u64],
    ) -> Result<Vec<u32>> {
        let b_global = token_ids.len();
        ensure!(
            self.dp_attn_enabled,
            "forward_dp_step_skip_lm_head_and_sample_rows requires DP-Attention"
        );
        ensure!(
            pos_ids.len() == b_global && seq_slots.len() == b_global,
            "forward_dp_step_skip_lm_head_and_sample_rows length mismatch: tids={b_global} pos={} slots={}",
            pos_ids.len(),
            seq_slots.len()
        );
        let n_emit = emit_rows.len();
        if n_emit > 0 {
            let per_emit =
                temps.len() == n_emit && top_ps.len() == n_emit && rng_seeds.len() == n_emit;
            let per_full =
                temps.len() == b_global && top_ps.len() == b_global && rng_seeds.len() == b_global;
            ensure!(
                per_emit || per_full,
                "forward_dp_step_skip_lm_head_and_sample_rows param length mismatch: emit={n_emit} b={b_global} temps={} top_ps={} seeds={}",
                temps.len(),
                top_ps.len(),
                rng_seeds.len()
            );
        }

        // Synthesize per-token 3-token Engram histories from per-slot state (advancing sequentially
        // across multi-token chunks belonging to the same `seq_slot` within this batch).
        let pad_cid = self
            .engram_hasher
            .as_deref()
            .map_or(2i64, |h| h.pad_compressed_id());
        let mut engram_histories = Vec::with_capacity(b_global);
        for i in 0..b_global {
            let gslot = idx_usize(seq_slots[i]);
            let mut h = if pos_ids[i] <= 0 {
                [pad_cid; 3]
            } else {
                self.dp_slot_engram_hist
                    .get(gslot)
                    .copied()
                    .unwrap_or([pad_cid; 3])
            };
            engram_histories.push(h);
            if let Some(ref hasher) = self.engram_hasher {
                let cid = hasher.compress_id(token_ids[i]);
                h = [h[1], h[2], cid];
                if let Some(slot_h) = self.dp_slot_engram_hist.get_mut(gslot) {
                    *slot_h = h;
                }
            }
        }

        let dummy_temps = vec![0.0f32; b_global];
        let dummy_top_ps = vec![1.0f32; b_global];
        let mut dummy_rngs = vec![0u64; b_global];
        if emit_rows.is_empty() {
            let _ = self.dp_forward_real_step_impl(
                token_ids,
                pos_ids,
                seq_slots,
                &engram_histories,
                &dummy_temps,
                &dummy_top_ps,
                &mut dummy_rngs,
                true,
                false,
                false,
                &[],
                None,
                None,
                || {},
            )?;
            return Ok(Vec::new());
        }
        let spec = DpEmitSampleSpec {
            emit_rows,
            temps,
            top_ps,
            rng_seeds,
        };
        let (out, _) = self.dp_forward_real_step_impl(
            token_ids,
            pos_ids,
            seq_slots,
            &engram_histories,
            &dummy_temps,
            &dummy_top_ps,
            &mut dummy_rngs,
            false,
            false,
            false,
            &[],
            None,
            Some(spec),
            || {},
        )?;
        Ok(out)
    }

    /// Wave 34.5/36B/40C: Executes Layers 0..39 in lockstep DP-Attention followed by zero-gather sharded
    /// exact Leviathan/Chen chained rejection verify (`ds_p2p_sharded_reject_verify_chained_top_p_f32`)
    /// for all streams (`temp > 0` with `top_p <= 1.0`, `temp == 0`, chained `DSpark + SA-16`, pure
    /// `SA-16`, and `vlen == 1` finishing peers) with ZERO vocab gather!
    pub(super) fn dp_forward_real_step_sharded_prob_verify(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        verify_streams: &[DpProbVerifyStream],
        draft_block_size: usize,
        has_top_p: bool,
    ) -> Result<
        Vec<(
            [u32; crate::dspark_control::MAX_CHAINED_VERIFY_K + 1],
            usize,
        )>,
    > {
        let b_global = token_ids.len();
        let temps = vec![0.0f32; b_global];
        let top_ps = vec![1.0f32; b_global];
        let mut rngs = vec![0u64; b_global];
        let (_, verify_out) = self.dp_forward_real_step_impl(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            &temps,
            &top_ps,
            &mut rngs,
            false,
            false,
            false,
            &[],
            Some((verify_streams, draft_block_size, has_top_p)),
            None,
            || {},
        )?;
        Ok(verify_out)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "coordinates rank partitioning, Engram gather, graph launch/capture, and sampling/verify in one linear path"
    )]
    fn dp_forward_real_step_impl<F: FnOnce()>(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
        skip_lm_head: bool,
        encoder_only: bool,
        force_full_logits: bool,
        batch_reject_rows: &[super::decode::BatchRejectRow],
        sharded_prob_verify: Option<(&[DpProbVerifyStream], usize, bool)>,
        emit_sample: Option<DpEmitSampleSpec<'_>>,
        post_step_hook: F,
    ) -> Result<(
        Vec<u32>,
        Vec<(
            [u32; crate::dspark_control::MAX_CHAINED_VERIFY_K + 1],
            usize,
        )>,
    )> {
        let b_global = token_ids.len();
        let dp_max = self.dp_scratch.as_ref().map_or(0, |d| d.max_global_b);
        ensure!(
            b_global > 0 && b_global <= dp_max,
            "dp_forward_real_step b_global ({b_global}) out of range 1..={dp_max}"
        );
        self.flush_async_prefill()?;

        let ep_n = self.ep_size;
        let mut rank_counts = [0i32; 16];
        let mut per_rank_indices: Vec<Vec<usize>> = (0..ep_n).map(|_| Vec::new()).collect();
        // Wave 39B: Only scan `unique_slots` when Narrow TP is actually eligible (`b_global <= narrow_cap`)
        // and early-break once `unique_slots.len() > narrow_max_slots_gate` (eliminates O(B^2) 8.4M scan at B=4096!).
        let narrow_cap = narrow_tp_max_b_env().min(self.scratch.max_batch);
        let narrow_max_slots_gate = narrow_tp_max_slots_env().min(self.narrow_max_slots);
        let scan_narrow_slots = super::narrow_tp_env_enabled()
            && narrow_max_slots_gate > 0
            && !encoder_only
            && (ep_n == 2 || ep_n == 4)
            && b_global <= narrow_cap;
        let mut unique_slots: Vec<(usize, usize, usize)> = Vec::new();
        let mut narrow_slots_overflow = false;
        for (i, &gslot_i) in seq_slots.iter().enumerate() {
            let gslot = idx_usize(gslot_i);
            let (owner, lslot) = self.dp_slot_owner(gslot);
            ensure!(
                lslot < self.scratch.max_batch,
                "dp local_slot ({lslot}) >= scratch.max_batch ({}) for gslot={gslot}",
                self.scratch.max_batch
            );
            per_rank_indices[owner].push(i);
            if scan_narrow_slots && !narrow_slots_overflow {
                let p = usize::try_from(pos_ids[i].max(0)).unwrap_or(0);
                if let Some(entry) = unique_slots.iter_mut().find(|e| e.0 == gslot) {
                    entry.1 = entry.1.min(p);
                    entry.2 = entry.2.max(p);
                } else if unique_slots.len() >= narrow_max_slots_gate {
                    narrow_slots_overflow = true;
                } else {
                    unique_slots.push((gslot, p, p));
                }
            }
        }
        let mut rank_offsets = [0usize; 16];
        let mut cur_off = 0usize;
        let mut max_rank_count = 0usize;
        for r in 0..ep_n {
            let cnt = per_rank_indices[r].len();
            ensure!(
                cnt <= self.scratch.local_step_cap,
                "DP rank {r} received {cnt} tokens > local_step_cap {}",
                self.scratch.local_step_cap
            );
            rank_offsets[r] = cur_off;
            rank_counts[r] = count_i32(cnt);
            cur_off += cnt;
            max_rank_count = max_rank_count.max(cnt);
        }

        let has_cold_uva = self.loaded_uva_experts > 0;
        let real_local_cap = (dp_max / ep_n).min(self.scratch.local_step_cap);
        let has_reserved_dummy_slot =
            self.scratch.max_batch > self.narrow_mirror_base + self.narrow_max_slots;
        let raw_use_dbo = dp_use_dbo(
            b_global,
            &rank_counts,
            ep_n,
            skip_lm_head,
            encoder_only,
            has_cold_uva,
            self.scratch.local_step_cap,
        );

        // Wave 38A / Wave 39B: Mirrored-KV Narrow `TP=2/4` entry (capped by `SAGE_NARROW_TP_MAX_B`
        // default `32` and `SAGE_NARROW_TP_MAX_SLOTS` default `4`), `0.00 ms` Widen, and `< 3 ms` Consolidate.
        let narrow_eligible = scan_narrow_slots
            && !narrow_slots_overflow
            && !has_cold_uva
            && !raw_use_dbo
            && !unique_slots.is_empty()
            && unique_slots.len() <= narrow_max_slots_gate
            && b_global >= 1
            && b_global <= narrow_cap;

        let use_narrow_tp = if !narrow_eligible {
            // 0.00 ms Widen: release all non-owner mirrors immediately (pure CPU, 0 bytes copied).
            self.widen_release_all_narrow_mirrors(true);
            false
        } else {
            self.prepare_narrow_tp_mirrors(&unique_slots)?
        };

        if use_narrow_tp {
            self.ensure_narrow_kv_pages_writable_batch(pos_ids, seq_slots)?;
        } else {
            self.ensure_kv_pages_writable_batch(pos_ids, seq_slots)?;
        }

        let single_owner_tp = if use_narrow_tp {
            None
        } else {
            dp_single_owner_tp_rank(
                b_global,
                &rank_counts,
                ep_n,
                self.scratch.max_batch,
                encoder_only,
                has_cold_uva,
            )
        };

        // Wave 34C (Wide) / Wave 38A (Narrow) / Wave 44A (Symmetric <=128 Wide & Multi-Rank Narrow):
        // Coarse symmetric bucket-padded CUDA Graphs using the reserved tail local KV slot
        // (`scratch.max_batch - 1`, pre-mapped at `pos = 0` and strictly disjoint from both
        // canonical slots and Narrow mirror slots!).
        let sym_pad = dp_sym_pad_enabled();
        let use_bucket_pad = dp_graph_bucket_enabled()
            && has_reserved_dummy_slot
            && !encoder_only
            && single_owner_tp.is_none()
            && !has_cold_uva
            && !raw_use_dbo
            && batch_reject_rows.is_empty()
            && if use_narrow_tp {
                b_global > 16
            } else {
                dp_wide_should_bucket_pad(b_global, max_rank_count, real_local_cap, sym_pad)
            };

        let dummy_slot = count_i32(self.scratch.max_batch.saturating_sub(1));
        let pad_cid = self
            .engram_hasher
            .as_deref()
            .map_or(2i64, |h| h.pad_compressed_id());
        let mut exec_rank_counts = rank_counts;
        let mut exec_rank_offsets = rank_offsets;
        let exec_b_global = if use_narrow_tp && use_bucket_pad {
            let (rc, ro, target_b) = narrow_tp_pad_rank_counts_with_sym(
                rank_counts,
                rank_offsets,
                b_global,
                max_rank_count,
                ep_n,
                narrow_cap,
                sym_pad,
            );
            exec_rank_counts = rc;
            exec_rank_offsets = ro;
            target_b
        } else if use_bucket_pad {
            let padded_local = dp_pad_local_b(max_rank_count, real_local_cap);
            for r in 0..ep_n {
                exec_rank_counts[r] = count_i32(padded_local);
                exec_rank_offsets[r] = r * padded_local;
            }
            padded_local * ep_n
        } else {
            b_global
        };
        let exec_local_b0 = idx_usize(exec_rank_counts[0]);

        // Pack all `exec_b_global` tokens in rank-contiguous order for Engram gather and sampling un-permutation.
        // Padded tail rows (`None`) receive `(tid=0, pos=0, slot=dummy_slot, hist=[pad_cid; 3])` and are discarded.
        let mut packed_tids = Vec::with_capacity(exec_b_global);
        let mut packed_pos = if use_narrow_tp {
            Vec::with_capacity(exec_b_global)
        } else {
            Vec::new()
        };
        let mut packed_hists = Vec::with_capacity(exec_b_global);
        let mut packed_orig_idx: Vec<Option<usize>> = Vec::with_capacity(exec_b_global);
        let mut narrow_rank_slots: Vec<Vec<i32>> = if use_narrow_tp {
            (0..ep_n)
                .map(|_| Vec::with_capacity(exec_b_global))
                .collect()
        } else {
            Vec::new()
        };
        for r in 0..ep_n {
            for &orig_i in &per_rank_indices[r] {
                packed_tids.push(token_ids[orig_i]);
                packed_hists.push(engram_histories[orig_i]);
                packed_orig_idx.push(Some(orig_i));
                if use_narrow_tp {
                    packed_pos.push(pos_ids[orig_i]);
                    let gslot = idx_usize(seq_slots[orig_i]);
                    let (owner, owner_lslot) = self.dp_slot_owner(gslot);
                    for (dst_r, dst_vec) in narrow_rank_slots.iter_mut().enumerate() {
                        let rslot = self
                            .narrow_mirrors
                            .rank_local_slot(gslot, owner, owner_lslot, dst_r)
                            .expect("narrow mirror must be allocated for every active slot");
                        dst_vec.push(count_i32(rslot));
                    }
                }
            }
            let target_r = idx_usize(exec_rank_counts[r]);
            for _ in per_rank_indices[r].len()..target_r {
                packed_tids.push(0u32);
                packed_hists.push([pad_cid; 3]);
                packed_orig_idx.push(None);
                if use_narrow_tp {
                    packed_pos.push(0i32);
                    for dst_vec in &mut narrow_rank_slots {
                        dst_vec.push(dummy_slot);
                    }
                }
            }
        }

        let flight = FlightGuard::enter(
            self.metrics.as_ref(),
            if skip_lm_head {
                FlightPhase::PrefillSmall
            } else {
                FlightPhase::DecodeBatched
            },
            b_global,
        );
        flight.set_subop(FlightSubop::GpuExec);

        self.engram_epoch = self.engram_epoch.wrapping_add(1);
        if self.engram_epoch == 0 {
            self.engram_epoch = 1;
        }
        let epoch = self.engram_epoch;

        // Populate Rank 0's input arrays:
        // - Wave 38A Narrow TP: full `[0..exec_b_global)` replicated `(tids, pos)` + Rank 0's local slots.
        // - Wide DP: Rank 0's `[0..exec_local_b0)` local slice (or replicated tids for single-owner TP).
        let local_b0 = per_rank_indices[0].len();
        if use_narrow_tp {
            self.scratch.d_token_ids.as_mut_slice()[..exec_b_global].copy_from_slice(&packed_tids);
            self.scratch.d_pos_ids.as_mut_slice()[..exec_b_global].copy_from_slice(&packed_pos);
            self.scratch.d_seq_slots.as_mut_slice()[..exec_b_global]
                .copy_from_slice(&narrow_rank_slots[0]);
            self.sync_d_slot_dec_min_win_pos_for_slots(&narrow_rank_slots[0]);
        } else if exec_local_b0 > 0 {
            let d_tids = self.scratch.d_token_ids.as_mut_slice();
            let d_pos = self.scratch.d_pos_ids.as_mut_slice();
            let d_slots = self.scratch.d_seq_slots.as_mut_slice();
            let d_dec_min = self.scratch.d_slot_dec_min_win_pos.as_mut_slice();
            let mut dec_min_dirty = false;
            for (li, &orig_i) in per_rank_indices[0].iter().enumerate() {
                let lslot = idx_usize(seq_slots[orig_i]) / ep_n;
                d_tids[li] = token_ids[orig_i];
                d_pos[li] = pos_ids[orig_i];
                d_slots[li] = count_i32(lslot);
                if let Some(&host_v) = self.slot_dec_min_win_pos.get(lslot)
                    && let Some(dst) = d_dec_min.get_mut(lslot)
                {
                    let v = count_i32(host_v);
                    if *dst != v {
                        *dst = v;
                        dec_min_dirty = true;
                    }
                }
            }
            for li in local_b0..exec_local_b0 {
                d_tids[li] = 0u32;
                d_pos[li] = 0i32;
                d_slots[li] = dummy_slot;
            }
            if local_b0 < exec_local_b0
                && let Ok(du) = usize::try_from(dummy_slot)
                && let Some(dst) = d_dec_min.get_mut(du)
                && *dst != 0
            {
                *dst = 0;
                dec_min_dirty = true;
            }
            if dec_min_dirty {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            }
        } else if single_owner_tp.is_some() {
            self.scratch.d_token_ids.as_mut_slice()[..b_global].copy_from_slice(&packed_tids);
        }
        // Keep per-global-slot trailing Engram history up to date for `forward_dp_step_skip_lm_head_and_sample_rows`.
        if self.ep_rank == 0
            && !self.dp_slot_engram_hist.is_empty()
            && let Some(ref hasher) = self.engram_hasher
        {
            for i in 0..b_global {
                let gslot = idx_usize(seq_slots[i]);
                if let Some(slot_h) = self.dp_slot_engram_hist.get_mut(gslot) {
                    let h = engram_histories[i];
                    let cid = hasher.compress_id(token_ids[i]);
                    *slot_h = [h[1], h[2], cid];
                }
            }
        }
        // SAFETY: live portable pinned flag cell owned by Rank 0.
        unsafe {
            uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
        }

        let mask_rows = self.logit_mask_rows;
        self.logit_mask_rows = 0;
        let max_pos = pos_ids.iter().copied().max().unwrap_or(0);
        let ctx_bucket = dp_ctx_bucket(max_pos);
        let eff_max_ctx = dp_eff_max_ctx(ctx_bucket, self.scratch.max_seq_len);
        // Exact GPU-side zero-gather sharded greedy, Gumbel-Max (`top_p == 1.0`), or Wave 36B
        // nucleus (`top_p < 1.0`) sampling inside the CUDA Graph (ZERO 129k vocab gather!).
        let has_top_p = temperatures
            .iter()
            .zip(top_ps.iter())
            .any(|(&t, &p)| t > 1e-4 && p < 0.9999);
        let can_sharded_sample = !skip_lm_head
            && mask_rows == 0
            && !force_full_logits
            && batch_reject_rows.is_empty()
            && sharded_prob_verify.is_none()
            && emit_sample.is_none();
        let can_progressive_mxfp8 = super::cert_lm_head_backbone_enabled()
            && can_sharded_sample
            && !has_top_p
            && self.progressive_lm_head.is_some()
            && exec_b_global <= super::PROGRESSIVE_LM_HEAD_MAX_M.min(512)
            && self.head_local_vocab.is_multiple_of(32)
            && ds41::HIDDEN_SIZE.is_multiple_of(32);
        let lm_head_mode = if can_progressive_mxfp8 {
            LmHeadMode::ProgressiveMxfp8Greedy
        } else if can_sharded_sample {
            LmHeadMode::ShardedGreedyArgmax
        } else {
            LmHeadMode::FullLogitsArgmax
        };
        let mut packed_inv_temps = Vec::new();
        let mut packed_top_ps = Vec::new();
        let mut packed_rng_seeds = Vec::new();
        if can_sharded_sample {
            packed_inv_temps.resize(exec_b_global, 0.0f32);
            packed_rng_seeds.resize(exec_b_global, 0u64);
            if has_top_p {
                packed_top_ps.resize(exec_b_global, 1.0f32);
            }
            for (packed_i, opt_orig) in packed_orig_idx.iter().enumerate() {
                let Some(orig_i) = *opt_orig else {
                    continue;
                };
                let t = temperatures.get(orig_i).copied().unwrap_or(0.0);
                if t > 1e-4 {
                    packed_inv_temps[packed_i] = 1.0 / t;
                    if has_top_p {
                        packed_top_ps[packed_i] = top_ps.get(orig_i).copied().unwrap_or(1.0);
                    }
                    let seed = if let Some(st) = rng_states.get_mut(orig_i) {
                        dp_splitmix64_next(st)
                    } else {
                        0x9E37_79B9_7F4A_7C15u64.wrapping_mul((packed_i as u64).wrapping_add(1))
                    };
                    packed_rng_seeds[packed_i] = seed;
                }
            }
            if let Some(ref mut dp) = self.dp_scratch {
                dp.inv_temps.as_mut_slice()[..exec_b_global].copy_from_slice(&packed_inv_temps);
                dp.rng_seeds.as_mut_slice()[..exec_b_global].copy_from_slice(&packed_rng_seeds);
                if has_top_p {
                    dp.top_ps.as_mut_slice()[..exec_b_global].copy_from_slice(&packed_top_ps);
                }
            }
        }
        let base_mode_tag: u8 = if encoder_only {
            3
        } else if skip_lm_head {
            2
        } else if lm_head_mode == LmHeadMode::ProgressiveMxfp8Greedy {
            4
        } else if lm_head_mode == LmHeadMode::ShardedGreedyArgmax && has_top_p {
            5
        } else if lm_head_mode == LmHeadMode::ShardedGreedyArgmax {
            1
        } else {
            0
        };
        // CRITICAL: Decide DBO strictly from ACTUAL unpadded `(b_global, rank_counts)` (`raw_use_dbo`)
        // so bucket-padding `local_b = 480 -> 512` (`exec_b_global = 2048`) NEVER silently trips
        // eager 2-microbatch DBO, live cuBLASLt autotuning, or skipped DSpark KV seeding!
        let use_dbo = raw_use_dbo;
        let max_exec_local = (0..ep_n)
            .map(|r| idx_usize(exec_rank_counts[r]))
            .max()
            .unwrap_or(0);
        self.last_dp_step_seeded_dspark = self.dspark.is_some()
            && !encoder_only
            && !use_dbo
            && max_exec_local <= self.scratch.local_step_cap
            && (skip_lm_head || exec_b_global <= dp_max);
        let use_gc_dec = !use_dbo
            && !use_narrow_tp
            && dp_use_gc_decode(
                exec_b_global,
                ep_n,
                skip_lm_head,
                encoder_only,
                has_cold_uva,
            );
        let mode_tag: u8 = dp_pack_mode_tag(base_mode_tag, ctx_bucket, use_narrow_tp, use_gc_dec);
        let gkey = dp_graph_key(&exec_rank_counts, ep_n, mode_tag);

        // Dispatch lockstep DP step to all worker ranks `1..ep_size`.
        if let Some(ref mut pool) = self.ep_pool {
            pool.dispatch(|wi| {
                let r = wi + 1;
                let real_lb = per_rank_indices[r].len();
                let exec_lb = idx_usize(exec_rank_counts[r]);
                let (wtids, wpos, wslots) = if use_narrow_tp {
                    (
                        packed_tids.clone(),
                        packed_pos.clone(),
                        std::mem::take(&mut narrow_rank_slots[r]),
                    )
                } else {
                    let mut wtids = if single_owner_tp.is_some() {
                        packed_tids.clone()
                    } else {
                        Vec::with_capacity(exec_lb)
                    };
                    let mut wpos = Vec::with_capacity(exec_lb);
                    let mut wslots = Vec::with_capacity(exec_lb);
                    for &orig_i in &per_rank_indices[r] {
                        let (_, lslot) = (r, idx_usize(seq_slots[orig_i]) / ep_n);
                        if single_owner_tp.is_none() {
                            wtids.push(token_ids[orig_i]);
                        }
                        wpos.push(pos_ids[orig_i]);
                        wslots.push(count_i32(lslot));
                    }
                    for _ in real_lb..exec_lb {
                        if single_owner_tp.is_none() {
                            wtids.push(0u32);
                        }
                        wpos.push(0i32);
                        wslots.push(dummy_slot);
                    }
                    (wtids, wpos, wslots)
                };
                super::ep_mesh::EpCommand::DpForwardRealStep(DpWorkerStepCmd {
                    local_b: exec_lb,
                    b_global: exec_b_global,
                    engram_row_off: exec_rank_offsets[r],
                    rank_counts: exec_rank_counts,
                    token_ids: wtids,
                    pos_ids: wpos,
                    seq_slots: wslots,
                    lm_head_mode,
                    skip_lm_head,
                    encoder_only,
                    use_dbo,
                    narrow_tp: use_narrow_tp,
                    has_top_p: can_sharded_sample && has_top_p,
                    ctx_bucket,
                    inv_temps: packed_inv_temps.clone(),
                    top_ps: packed_top_ps.clone(),
                    rng_seeds: packed_rng_seeds.clone(),
                })
            });
        }

        let use_raw_engram = engram_use_raw_mxfp8(exec_b_global);
        let engram_raw_cap_rows = use_raw_engram.then_some(exec_b_global);
        let gather_engram = |eng_idx: usize,
                             ptrs: [(usize, usize, usize, usize); 2],
                             hasher: &ds_engram::EngramHasher,
                             engram_emb_uva: &mut [UvaPinnedBuf<u16>; 2]|
         -> Result<()> {
            let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
            // SAFETY: immutable mmap backed by `self.store` for the full lifetime of `self`.
            let (w_bytes, s_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                    std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                )
            };
            if use_raw_engram {
                let fp8_bytes = exec_b_global * ds_engram::ENGRAM_RAW_FP8_BYTES_PER_TOK;
                let sf_bytes = exec_b_global * ds_engram::ENGRAM_RAW_SCALE_BYTES_PER_TOK;
                let buf_u16 = engram_emb_uva[eng_idx].as_mut_slice();
                let total_bytes = buf_u16.len() * std::mem::size_of::<u16>();
                ensure!(
                    fp8_bytes + sf_bytes <= total_bytes,
                    "dp engram raw MXFP8 buffer too small: need {}, have {}",
                    fp8_bytes + sf_bytes,
                    total_bytes
                );
                // SAFETY: `buf_u16` is an exclusively borrowed, page-aligned `u16` staging buffer.
                let buf_u8 = unsafe {
                    std::slice::from_raw_parts_mut(buf_u16.as_mut_ptr().cast::<u8>(), total_bytes)
                };
                let (out_fp8, rest) = buf_u8.split_at_mut(fp8_bytes);
                let out_scales = &mut rest[..sf_bytes];
                hasher.hash_and_gather_raw_mxfp8(
                    eng_idx,
                    &packed_tids,
                    &packed_hists,
                    w_bytes,
                    s_bytes,
                    out_fp8,
                    out_scales,
                )
            } else {
                let out_u16 = &mut engram_emb_uva[eng_idx].as_mut_slice()
                    [..exec_b_global * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
                let out_bf16: &mut [bf16] =
                    alined_slice_mut(out_u16).context("dp engram bf16 destination")?;
                hasher.hash_and_gather_dequant_bf16(
                    eng_idx,
                    &packed_tids,
                    &packed_hists,
                    w_bytes,
                    s_bytes,
                    out_bf16,
                )
            }
        };

        let prof_enabled = {
            static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *PROF.get_or_init(|| {
                std::env::var("SAGE_STEP_PROFILE").is_ok_and(|v| v == "1" || v == "true")
            })
        };
        let t_step0 = if prof_enabled {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut eng0_ms = 0.0f64;
        let mut eng1_ms = 0.0f64;
        let mut post_ms = 0.0f64;
        let mut sync_ms = 0.0f64;

        if has_cold_uva && !self.pending_swaps.is_empty() {
            self.commit_completed_hot_swaps()?;
        }
        let graph_hit = !use_dbo
            && !has_cold_uva
            && self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.graphs.contains_key(&gkey));
        if use_dbo {
            // SM-partitioned CUDA Green Context Dual-Batch Overlap (DBO) for Prefill / YOCO:
            // 2-microbatch ping-pong hiding 100% of AG + RS (+14% TTFT).
            if let (Some(ptrs), Some(hasher)) =
                (self.engram_table_ptrs, self.engram_hasher.as_deref())
            {
                let te0 = prof_enabled.then(std::time::Instant::now);
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                if let Some(t) = te0 {
                    eng0_ms = t.elapsed().as_secs_f64() * 1e3;
                }
                let te1 = prof_enabled.then(std::time::Instant::now);
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                if let Some(t) = te1 {
                    eng1_ms = t.elapsed().as_secs_f64() * 1e3;
                }
            }
            // SAFETY: live portable pinned flag cells.
            unsafe {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                uva_store_release(rp, epoch);
                uva_store_release(rp.add(1), epoch);
            }
            self.warm_dp_dbo_plans_synced(exec_local_b0, exec_b_global, &exec_rank_counts, ep_n)?;
            self.record_dp_full_step(
                exec_local_b0,
                exec_b_global,
                0,
                &exec_rank_counts,
                lm_head_mode,
                skip_lm_head,
                encoder_only,
                use_dbo,
                false,
                can_sharded_sample && has_top_p,
                ctx_bucket,
                &self.gc_compute_stream,
            )?;
            let _ = self.gc_compute_stream.is_idle();
            let tp = prof_enabled.then(std::time::Instant::now);
            post_step_hook();
            if let Some(t) = tp {
                post_ms = t.elapsed().as_secs_f64() * 1e3;
            }
            let ts = prof_enabled.then(std::time::Instant::now);
            self.gc_compute_stream.sync()?;
            if let Some(t) = ts {
                sync_ms = t.elapsed().as_secs_f64() * 1e3;
            }
        } else if graph_hit {
            // Wave 70D Deadlock Fix: Under CUDA 13.5, `cuGraphLaunch` on a large 40-layer PDL
            // graph can block inside the driver waiting for GPU pushbuffer space while Layer 1's
            // `wait_uva_flag_u32_kernel` is already spinning on `d_engram_ready`.
            // - For `exec_b_global <= 64`, gather Engram eagerly BEFORE `launch` (~5–15 us, zero
            //   thread-spawn tax, zero GPU spin cycles).
            // - For `exec_b_global > 64`, overlap Engram gather on a scoped thread concurrently
            //   with `graphs[&gkey].launch(launch_st)` so `uva_store_release` ALWAYS fires even
            //   if `cuGraphLaunch` blocks inside the driver!
            let launch_st = if use_gc_dec {
                &self.gc_compute_stream
            } else {
                &self.stream
            };
            let graph = &self.dp_scratch.as_ref().expect("checked Some").graphs[&gkey];
            if let (Some(ptrs), Some(hasher)) =
                (self.engram_table_ptrs, self.engram_hasher.as_deref())
            {
                if exec_b_global <= 64 {
                    let rp = self.scratch.d_engram_ready.as_mut_ptr();
                    let mut guard = EngramFlagGuard {
                        ready_ptr: rp,
                        epoch,
                        done0: false,
                        done1: false,
                    };
                    let te0 = prof_enabled.then(std::time::Instant::now);
                    gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                    if let Some(t) = te0 {
                        eng0_ms = t.elapsed().as_secs_f64() * 1e3;
                    }
                    // SAFETY: live portable pinned flag cell 0.
                    unsafe {
                        uva_store_release(rp, epoch);
                    }
                    guard.done0 = true;
                    let te1 = prof_enabled.then(std::time::Instant::now);
                    gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                    if let Some(t) = te1 {
                        eng1_ms = t.elapsed().as_secs_f64() * 1e3;
                    }
                    // SAFETY: `d_engram_ready` holds 2 words.
                    let rp1 = unsafe { rp.add(1) };
                    // SAFETY: live portable pinned flag cell 1.
                    unsafe {
                        uva_store_release(rp1, epoch);
                    }
                    guard.done1 = true;
                    graph.launch(launch_st)?;
                    let _ = launch_st.is_idle();
                } else {
                    let engram_emb_uva = &mut self.scratch.engram_emb_uva;
                    let d_engram_ready = &mut self.scratch.d_engram_ready;
                    let (launch_res, engram_res): (Result<()>, Result<(f64, f64)>) =
                        std::thread::scope(|sc| {
                            let h = sc.spawn(|| -> Result<(f64, f64)> {
                                let rp = d_engram_ready.as_mut_ptr();
                                let mut guard = EngramFlagGuard {
                                    ready_ptr: rp,
                                    epoch,
                                    done0: false,
                                    done1: false,
                                };
                                let te0 = prof_enabled.then(std::time::Instant::now);
                                gather_engram(0, ptrs, hasher, engram_emb_uva)?;
                                let e0 = te0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                                // SAFETY: live portable pinned flag cell 0.
                                unsafe {
                                    uva_store_release(rp, epoch);
                                }
                                guard.done0 = true;
                                let te1 = prof_enabled.then(std::time::Instant::now);
                                gather_engram(1, ptrs, hasher, engram_emb_uva)?;
                                let e1 = te1.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                                // SAFETY: `d_engram_ready` holds 2 words.
                                let rp1 = unsafe { rp.add(1) };
                                // SAFETY: live portable pinned flag cell 1.
                                unsafe {
                                    uva_store_release(rp1, epoch);
                                }
                                guard.done1 = true;
                                Ok((e0, e1))
                            });
                            let lr = graph.launch(launch_st);
                            let _ = launch_st.is_idle();
                            let er = h.join().unwrap_or_else(|_| {
                                Err(anyhow::anyhow!("engram gather thread panicked"))
                            });
                            (lr, er)
                        });
                    let (e0, e1) = engram_res?;
                    eng0_ms = e0;
                    eng1_ms = e1;
                    launch_res?;
                }
            } else {
                graph.launch(launch_st)?;
                let _ = launch_st.is_idle();
            }
            let tp = prof_enabled.then(std::time::Instant::now);
            post_step_hook();
            if let Some(t) = tp {
                post_ms = t.elapsed().as_secs_f64() * 1e3;
            }
            let ts = prof_enabled.then(std::time::Instant::now);
            launch_st.sync()?;
            if let Some(t) = ts {
                sync_ms = t.elapsed().as_secs_f64() * 1e3;
            }
        } else {
            if use_gc_dec {
                // SM-partitioned CUDA Green Context Decode (`172 Compute SMs` + `16 Comm SMs`):
                // Pre-warm plans on GC streams, gather Engram BEFORE launching eager kernels
                // (prevents pushbuffer deadlock on `wait_uva_flag_u32`), then capture GC CUDA Graph!
                let strip_limit = dp_single_wave_strip_limit(self.scratch.attn_strip_cap);
                let attn_ag_halves = dp_use_attn_ag_overlap(
                    exec_b_global,
                    &exec_rank_counts,
                    ep_n,
                    skip_lm_head,
                    encoder_only,
                    has_cold_uva,
                    strip_limit,
                )
                .then(|| {
                    let (_, rc0, _, rc1) =
                        dp_split_attn_ag_counts(&exec_rank_counts, ep_n, encoder_only, strip_limit);
                    (idx_usize(rc0[0]), idx_usize(rc1[0]))
                });
                self.warm_dp_step_plans_synced(
                    exec_local_b0,
                    exec_b_global,
                    0,
                    exec_rank_counts[0],
                    attn_ag_halves,
                    true,
                )?;
                if let (Some(ptrs), Some(hasher)) =
                    (self.engram_table_ptrs, self.engram_hasher.as_deref())
                {
                    let rp = self.scratch.d_engram_ready.as_mut_ptr();
                    let mut guard = EngramFlagGuard {
                        ready_ptr: rp,
                        epoch,
                        done0: false,
                        done1: false,
                    };
                    let te0 = prof_enabled.then(std::time::Instant::now);
                    gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                    if let Some(t) = te0 {
                        eng0_ms = t.elapsed().as_secs_f64() * 1e3;
                    }
                    // SAFETY: live portable pinned flag cell 0.
                    unsafe {
                        uva_store_release(rp, epoch);
                    }
                    guard.done0 = true;
                    let te1 = prof_enabled.then(std::time::Instant::now);
                    gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                    if let Some(t) = te1 {
                        eng1_ms = t.elapsed().as_secs_f64() * 1e3;
                    }
                    // SAFETY: `d_engram_ready` holds 2 words.
                    let rp1 = unsafe { rp.add(1) };
                    // SAFETY: live portable pinned flag cell 1.
                    unsafe {
                        uva_store_release(rp1, epoch);
                    }
                    guard.done1 = true;
                } else {
                    let rp = self.scratch.d_engram_ready.as_mut_ptr();
                    // SAFETY: live portable pinned flag cell 0.
                    unsafe {
                        uva_store_release(rp, epoch);
                    }
                    // SAFETY: `d_engram_ready` holds 2 words.
                    let rp1 = unsafe { rp.add(1) };
                    // SAFETY: live portable pinned flag cell 1.
                    unsafe {
                        uva_store_release(rp1, epoch);
                    }
                }
                self.record_dp_full_step(
                    exec_local_b0,
                    exec_b_global,
                    0,
                    &exec_rank_counts,
                    lm_head_mode,
                    skip_lm_head,
                    encoder_only,
                    false,
                    false,
                    can_sharded_sample && has_top_p,
                    ctx_bucket,
                    &self.gc_compute_stream,
                )?;
                let _ = self.gc_compute_stream.is_idle();
                let tp = prof_enabled.then(std::time::Instant::now);
                post_step_hook();
                if let Some(t) = tp {
                    post_ms = t.elapsed().as_secs_f64() * 1e3;
                }
                let ts = prof_enabled.then(std::time::Instant::now);
                self.gc_compute_stream.sync()?;
                if let Some(t) = ts {
                    sync_ms = t.elapsed().as_secs_f64() * 1e3;
                }
            } else {
                let tp = prof_enabled.then(std::time::Instant::now);
                post_step_hook();
                if let Some(t) = tp {
                    post_ms = t.elapsed().as_secs_f64() * 1e3;
                }
                if let (Some(ptrs), Some(hasher)) =
                    (self.engram_table_ptrs, self.engram_hasher.as_deref())
                {
                    let te0 = prof_enabled.then(std::time::Instant::now);
                    gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                    if let Some(t) = te0 {
                        eng0_ms = t.elapsed().as_secs_f64() * 1e3;
                    }
                    let te1 = prof_enabled.then(std::time::Instant::now);
                    gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                    if let Some(t) = te1 {
                        eng1_ms = t.elapsed().as_secs_f64() * 1e3;
                    }
                }
                // SAFETY: live portable pinned flag cells.
                unsafe {
                    let rp = self.scratch.d_engram_ready.as_mut_ptr();
                    uva_store_release(rp, epoch);
                    uva_store_release(rp.add(1), epoch);
                }
                // Pre-warm all cuBLASLt heuristics & lazy CUBINs on this idle GPU before Layer 0's P2P Ring!
                let warm_local_b0 = if use_narrow_tp || single_owner_tp.is_some() {
                    exec_b_global
                } else {
                    exec_local_b0
                };
                let extra_dspark_b0 = if use_narrow_tp { exec_local_b0 } else { 0 };
                let strip_limit = dp_single_wave_strip_limit(self.scratch.attn_strip_cap);
                let use_attn_ag_r0 = !use_narrow_tp
                    && dp_use_attn_ag_overlap(
                        exec_b_global,
                        &exec_rank_counts,
                        ep_n,
                        skip_lm_head,
                        encoder_only,
                        has_cold_uva,
                        strip_limit,
                    );
                let attn_ag_halves = use_attn_ag_r0.then(|| {
                    let (_, rc0, _, rc1) =
                        dp_split_attn_ag_counts(&exec_rank_counts, ep_n, encoder_only, strip_limit);
                    (idx_usize(rc0[0]), idx_usize(rc1[0]))
                });
                self.warm_dp_step_plans_synced(
                    warm_local_b0,
                    exec_b_global,
                    extra_dspark_b0,
                    exec_rank_counts[0],
                    attn_ag_halves,
                    false,
                )?;
                let phase_prof = {
                    static PP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *PP.get_or_init(|| {
                        std::env::var("SAGE_PHASE_PROFILE").is_ok_and(|v| v == "1" || v == "true")
                    })
                };
                if phase_prof
                    && self.ep_rank == 0
                    && !encoder_only
                    && !use_narrow_tp
                    && !use_attn_ag_r0
                    && single_owner_tp.is_none()
                {
                    let n_layers = self.layers.len();
                    let mut l_evs: Vec<[CudaEvent; 9]> = Vec::with_capacity(n_layers);
                    let mut a_evs: Vec<[CudaEvent; 6]> = Vec::with_capacity(n_layers);
                    for _ in 0..n_layers {
                        l_evs.push([
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                        ]);
                        a_evs.push([
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                        ]);
                    }
                    let lm_ev0 = CudaEvent::new_timed()?;
                    let lm_ev1 = CudaEvent::new_timed()?;
                    let dp = self.dp_scratch.as_ref().context("dp_scratch")?;
                    let d = count_i32(ds41::HIDDEN_SIZE);
                    let s = self.stream.raw();
                    let allow_dspark_seed = skip_lm_head
                        || (exec_local_b0 <= self.scratch.local_step_cap
                            && exec_b_global <= dp.max_global_b);
                    let mut dspark_seed_inflight = false;
                    for lid in 0..n_layers {
                        l_evs[lid][0].record(&self.stream)?;
                        if exec_local_b0 > 0 {
                            let _ = self.record_layer_attn_inner(
                                lid,
                                exec_local_b0,
                                0,
                                engram_raw_cap_rows,
                                true,
                                true,
                                eff_max_ctx,
                                &self.stream,
                                Some(&a_evs[lid]),
                            )?;
                        }
                        l_evs[lid][1].record(&self.stream)?;
                        let m_arr = [
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                        ];
                        self.record_layer_moe_dp(
                            lid,
                            exec_b_global,
                            &exec_rank_counts,
                            &self.stream,
                            Some(&m_arr),
                        )?;
                        let [m0, m1, m2, m3, m4, m5] = m_arr;
                        l_evs[lid][2] = m0;
                        l_evs[lid][3] = m1;
                        l_evs[lid][4] = m2;
                        l_evs[lid][5] = m3;
                        l_evs[lid][6] = m4;
                        l_evs[lid][7] = m5;
                        if exec_local_b0 > 0 {
                            let is_last = lid + 1 == n_layers;
                            let seed_1strip = allow_dspark_seed
                                && super::batch_size_overlaps_dspark_seed(exec_local_b0);
                            dspark_seed_inflight |= self.record_layer_post_moe_local_dp(
                                lid,
                                exec_local_b0,
                                true,
                                seed_1strip,
                                &self.stream,
                            )?;
                            if is_last && allow_dspark_seed && !seed_1strip {
                                let h0 = exec_local_b0 / 2;
                                let h1 = exec_local_b0 - h0;
                                dspark_seed_inflight |= self
                                    .record_dspark_seed_overlap_aux_2strip(
                                        h0,
                                        h1,
                                        &self.stream,
                                        &self.aux_stream,
                                    )?;
                            }
                        }
                        l_evs[lid][8].record(&self.stream)?;
                    }
                    lm_ev0.record(&self.stream)?;
                    if !skip_lm_head && self.head_weight.is_some() {
                        check_cuda(
                            unsafe {
                                ffi::ds_p2p_allgather_var_bf16(
                                    count_i32(self.ep_rank),
                                    self.scratch.h_norm.as_ptr(),
                                    dp.h_norm_global.as_ptr().cast_mut(),
                                    exec_rank_counts.as_ptr(),
                                    d,
                                    s,
                                )
                            },
                            "dp_p2p_allgather_final_norm",
                        )?;
                        self.record_dp_lm_head_select(
                            exec_b_global,
                            lm_head_mode,
                            can_sharded_sample && has_top_p,
                            &self.stream,
                        )?;
                    }
                    if dspark_seed_inflight {
                        self.ev_join_ffn.wait_on(&self.stream)?;
                    }
                    lm_ev1.record(&self.stream)?;
                    let ts = prof_enabled.then(std::time::Instant::now);
                    self.stream.sync()?;
                    if let Some(t) = ts {
                        sync_ms = t.elapsed().as_secs_f64() * 1e3;
                    }
                    let (
                        mut attn_us,
                        mut ag_us,
                        mut unp_us,
                        mut w13_us,
                        mut w2s0_us,
                        mut w2s1_us,
                        mut rsexp_us,
                        mut post_us,
                    ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                    let (mut awqa, mut awqb, mut aidx, mut amla, mut awo, mut ahc) =
                        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                    for (lid, ev) in l_evs.iter().enumerate() {
                        attn_us += ev[1].elapsed_us(&ev[0]).unwrap_or(0.0);
                        ag_us += ev[2].elapsed_us(&ev[1]).unwrap_or(0.0);
                        unp_us += ev[3].elapsed_us(&ev[2]).unwrap_or(0.0);
                        w13_us += ev[4].elapsed_us(&ev[3]).unwrap_or(0.0);
                        w2s0_us += ev[5].elapsed_us(&ev[4]).unwrap_or(0.0);
                        w2s1_us += ev[6].elapsed_us(&ev[5]).unwrap_or(0.0);
                        rsexp_us += ev[7].elapsed_us(&ev[6]).unwrap_or(0.0);
                        post_us += ev[8].elapsed_us(&ev[7]).unwrap_or(0.0);
                        if exec_local_b0 > 0 {
                            let ae = &a_evs[lid];
                            awqa += ae[0].elapsed_us(&ev[0]).unwrap_or(0.0);
                            awqb += ae[1].elapsed_us(&ae[0]).unwrap_or(0.0);
                            aidx += ae[2].elapsed_us(&ae[1]).unwrap_or(0.0);
                            amla += ae[3].elapsed_us(&ae[2]).unwrap_or(0.0);
                            awo += ae[4].elapsed_us(&ae[3]).unwrap_or(0.0);
                            ahc += ae[5].elapsed_us(&ae[4]).unwrap_or(0.0);
                        }
                    }
                    let lm_us = lm_ev1.elapsed_us(&lm_ev0).unwrap_or(0.0);
                    let tot_ms = (attn_us
                        + ag_us
                        + unp_us
                        + w13_us
                        + w2s0_us
                        + w2s1_us
                        + rsexp_us
                        + post_us
                        + lm_us)
                        * 1e-3;
                    tracing::info!(
                        b_global,
                        local_b0,
                        tot_ms = format_args!("{tot_ms:.2}"),
                        attn = format_args!(
                            "{:.2} (wqa={:.2} wqb={:.2} idx={:.2} mla={:.2} wo={:.2} hc={:.2})",
                            attn_us * 1e-3,
                            awqa * 1e-3,
                            awqb * 1e-3,
                            aidx * 1e-3,
                            amla * 1e-3,
                            awo * 1e-3,
                            ahc * 1e-3
                        ),
                        ag = format_args!("{:.2}", ag_us * 1e-3),
                        unp = format_args!("{:.2}", unp_us * 1e-3),
                        w13 = format_args!("{:.2}", w13_us * 1e-3),
                        w2s0 = format_args!("{:.2}", w2s0_us * 1e-3),
                        w2s1 = format_args!("{:.2}", w2s1_us * 1e-3),
                        rs_exp = format_args!("{:.2}", rsexp_us * 1e-3),
                        post = format_args!("{:.2}", post_us * 1e-3),
                        lm = format_args!("{:.2}", lm_us * 1e-3),
                        "SAGE_PHASE_PROFILE"
                    );
                } else if phase_prof && self.ep_rank == 0 && !encoder_only && use_narrow_tp {
                    let n_layers = self.layers.len();
                    let mut l_start: Vec<CudaEvent> = Vec::with_capacity(n_layers);
                    let mut a_evs: Vec<[CudaEvent; 7]> = Vec::with_capacity(n_layers);
                    let mut m_evs: Vec<[CudaEvent; 4]> = Vec::with_capacity(n_layers);
                    for _ in 0..n_layers {
                        l_start.push(CudaEvent::new_timed()?);
                        a_evs.push([
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                        ]);
                        m_evs.push([
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                            CudaEvent::new_timed()?,
                        ]);
                    }
                    let lm_ev0 = CudaEvent::new_timed()?;
                    let lm_ev1 = CudaEvent::new_timed()?;
                    let allow_dspark_seed =
                        skip_lm_head || (exec_local_b0 <= 1024 && exec_b_global <= 4096);
                    let fused_ar_ok =
                        exec_b_global <= 16 && self.ep_size >= 2 && self.ep_size.is_power_of_two();
                    let use_fused_attn = fused_ar_norm_attn_enabled() && fused_ar_ok;
                    let use_fused_moe = fused_ar_norm_moe_enabled() && fused_ar_ok;
                    let mut dspark_seed_inflight = false;
                    for lid in 0..n_layers {
                        let is_last = lid + 1 == n_layers;
                        l_start[lid].record(&self.stream)?;
                        self.record_layer_attn_narrow_tp(
                            lid,
                            exec_b_global,
                            exec_local_b0,
                            0,
                            allow_dspark_seed,
                            eff_max_ctx,
                            use_fused_attn,
                            &self.stream,
                            &self.aux_stream,
                            engram_raw_cap_rows,
                            Some(&a_evs[lid]),
                        )?;
                        dspark_seed_inflight |= self.record_layer_moe_narrow_tp(
                            lid,
                            exec_b_global,
                            exec_local_b0,
                            0,
                            is_last,
                            allow_dspark_seed,
                            use_fused_moe,
                            &self.stream,
                            &self.aux_stream,
                            Some(&m_evs[lid]),
                        )?;
                    }
                    lm_ev0.record(&self.stream)?;
                    if !skip_lm_head && self.head_weight.is_some() {
                        self.record_dp_lm_head_select(
                            exec_b_global,
                            lm_head_mode,
                            can_sharded_sample && has_top_p,
                            &self.stream,
                        )?;
                    }
                    if dspark_seed_inflight {
                        self.ev_join_ffn.wait_on(&self.stream)?;
                    }
                    lm_ev1.record(&self.stream)?;
                    let ts = prof_enabled.then(std::time::Instant::now);
                    self.stream.sync()?;
                    if let Some(t) = ts {
                        sync_ms = t.elapsed().as_secs_f64() * 1e3;
                    }
                    let (
                        mut pre_us,
                        mut wqa_us,
                        mut wqb_us,
                        mut idx_us,
                        mut mla_us,
                        mut wo_us,
                        mut ar_attn_us,
                        mut gate_us,
                        mut moe_us,
                        mut sh_wait_us,
                        mut ar_moe_us,
                    ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                    for lid in 0..n_layers {
                        let ae = &a_evs[lid];
                        let me = &m_evs[lid];
                        pre_us += ae[0].elapsed_us(&l_start[lid]).unwrap_or(0.0);
                        wqa_us += ae[1].elapsed_us(&ae[0]).unwrap_or(0.0);
                        wqb_us += ae[2].elapsed_us(&ae[1]).unwrap_or(0.0);
                        idx_us += ae[3].elapsed_us(&ae[2]).unwrap_or(0.0);
                        mla_us += ae[4].elapsed_us(&ae[3]).unwrap_or(0.0);
                        wo_us += ae[5].elapsed_us(&ae[4]).unwrap_or(0.0);
                        ar_attn_us += ae[6].elapsed_us(&ae[5]).unwrap_or(0.0);
                        gate_us += me[0].elapsed_us(&ae[6]).unwrap_or(0.0);
                        moe_us += me[1].elapsed_us(&me[0]).unwrap_or(0.0);
                        sh_wait_us += me[2].elapsed_us(&me[1]).unwrap_or(0.0);
                        ar_moe_us += me[3].elapsed_us(&me[2]).unwrap_or(0.0);
                    }
                    let lm_us = lm_ev1.elapsed_us(&lm_ev0).unwrap_or(0.0);
                    let tot_ms = (pre_us
                        + wqa_us
                        + wqb_us
                        + idx_us
                        + mla_us
                        + wo_us
                        + ar_attn_us
                        + gate_us
                        + moe_us
                        + sh_wait_us
                        + ar_moe_us
                        + lm_us)
                        * 1e-3;
                    tracing::info!(
                        b_global,
                        exec_b_global,
                        fused_ar_attn = use_fused_attn,
                        fused_ar_moe = use_fused_moe,
                        tot_ms = format_args!("{tot_ms:.2}"),
                        pre = format_args!("{:.2}", pre_us * 1e-3),
                        wq_a_kv = format_args!("{:.2}", wqa_us * 1e-3),
                        wq_b = format_args!("{:.2}", wqb_us * 1e-3),
                        mla_idx = format_args!(
                            "{:.2} (idx={:.2} mla={:.2})",
                            (idx_us + mla_us) * 1e-3,
                            idx_us * 1e-3,
                            mla_us * 1e-3
                        ),
                        wo_a_wo_b = format_args!("{:.2}", wo_us * 1e-3),
                        ar_attn = format_args!("{:.2}", ar_attn_us * 1e-3),
                        gate_shared = format_args!(
                            "{:.2} (gate={:.2} sh_wait={:.2})",
                            (gate_us + sh_wait_us) * 1e-3,
                            gate_us * 1e-3,
                            sh_wait_us * 1e-3
                        ),
                        moe_w13_w2 = format_args!("{:.2}", moe_us * 1e-3),
                        ar_moe = format_args!("{:.2}", ar_moe_us * 1e-3),
                        lm = format_args!("{:.2}", lm_us * 1e-3),
                        "NARROW_TP_PHASE_PROFILE"
                    );
                } else {
                    self.record_dp_full_step(
                        exec_local_b0,
                        exec_b_global,
                        0,
                        &exec_rank_counts,
                        lm_head_mode,
                        skip_lm_head,
                        encoder_only,
                        false,
                        use_narrow_tp,
                        can_sharded_sample && has_top_p,
                        ctx_bucket,
                        &self.stream,
                    )?;
                    let ts = prof_enabled.then(std::time::Instant::now);
                    self.stream.sync()?;
                    if let Some(t) = ts {
                        sync_ms = t.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }

            // Capture CUDA Graph on symmetric shapes immediately, or on repeat hits for asymmetric shapes
            // (require >=4 hits for large asymmetric shapes so ramp-down tails never fill the graph cache!).
            // Wave 44A: Large non-YOCO `skip_lm_head` prefill steps (`exec_b_global > 64`) require >= 3 hits
            // so 1-2 step short-prompt bursts (`c16/c32/c64`) never pay a ~90 ms throw-away prefill capture.
            // Skip graph capture when cold UVA staging is active (`has_cold_uva`) because per-layer Copy Engine
            // staging requires CPU route inspection on `ev_routes_ready`.
            let should_capture = if has_cold_uva {
                false
            } else if let Some(ref mut dp) = self.dp_scratch {
                let hits = dp.shape_hits.entry(gkey).or_insert(0);
                *hits = hits.saturating_add(1);
                let sym = is_symmetric_counts(&exec_rank_counts, ep_n);
                let large_oneshot_prefill = skip_lm_head && !encoder_only && exec_b_global > 64;
                let min_hits = if large_oneshot_prefill {
                    3
                } else if self.in_warmup || exec_b_global <= 32 {
                    1
                } else if exec_b_global > 64 {
                    4
                } else {
                    2
                };
                dp.graphs.len() < DP_MAX_CACHED_GRAPHS
                    && ((sym && !large_oneshot_prefill) || *hits >= min_hits)
            } else {
                false
            };
            if should_capture && has_dp_graph_vram_headroom() {
                let cap_st = if use_gc_dec {
                    &self.gc_compute_stream
                } else {
                    &self.stream
                };
                match CudaGraphExec::capture(cap_st, |st| {
                    self.record_dp_full_step(
                        exec_local_b0,
                        exec_b_global,
                        0,
                        &exec_rank_counts,
                        lm_head_mode,
                        skip_lm_head,
                        encoder_only,
                        false,
                        use_narrow_tp,
                        can_sharded_sample && has_top_p,
                        ctx_bucket,
                        st,
                    )
                }) {
                    Ok(g) => {
                        if let Some(ref mut dp) = self.dp_scratch {
                            dp.graphs.insert(gkey, g);
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            b_global = exec_b_global,
                            ctx_bucket,
                            "Skipping DP CUDA Graph cache insert after capture error: {err:#}"
                        );
                    }
                }
            }
        }

        if let Some(ref pool) = self.ep_pool {
            pool.wait_all()?;
        }
        if use_narrow_tp {
            for &(gslot, _min_pos, max_pos) in &unique_slots {
                if let Some(entry) = self.narrow_mirrors.get_mut(gslot) {
                    entry.synced_pos = max_pos + 1;
                }
            }
        }
        if has_cold_uva && !self.is_probe_mode && !self.in_warmup {
            let max_sw = if b_global <= 24 { 8 } else { 0 };
            self.step_async_hot_swap(max_sw, 2)?;
        }
        if let Some(t0) = t_step0 {
            if b_global >= 256 {
                let tot_ms = t0.elapsed().as_secs_f64() * 1e3;
                let n_graphs = self.dp_scratch.as_ref().map_or(0, |d| d.graphs.len());
                eprintln!(
                    "[SAGE_PROF] b={b_global} r0={local_b0} skip_lm={} ghit={graph_hit} ng={n_graphs} eng0={eng0_ms:.2}ms eng1={eng1_ms:.2}ms post={post_ms:.2}ms sync={sync_ms:.2}ms tot={tot_ms:.2}ms",
                    skip_lm_head
                );
            } else if b_global <= 16 && std::env::var_os("SAGE_TRACE_B1").is_some() {
                let tot_ms = t0.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "[SAGE_B1] b={b_global} eb={exec_b_global} nar={use_narrow_tp} ghit={graph_hit} lm={lm_head_mode:?} sync={sync_ms:.2}ms tot={tot_ms:.2}ms"
                );
            }
        }

        if skip_lm_head {
            return Ok((Vec::new(), Vec::new()));
        }

        // Wave 34.5/36B: Zero-gather sharded exact Leviathan/Chen stochastic speculative verify!
        if let Some((verify_streams, draft_block_size, verify_has_top_p)) = sharded_prob_verify {
            let verify_out = self.dp_sharded_prob_verify_post_l39(
                &packed_orig_idx,
                verify_streams,
                draft_block_size,
                verify_has_top_p,
            )?;
            return Ok((Vec::new(), verify_out));
        }

        // Wave 35C: Sparse-row post-L39 `lm_head` + sampling ONLY on `emit_rows`!
        if let Some(spec) = emit_sample {
            let emit_out = self.dp_sample_emit_rows_post_l39(&packed_orig_idx, b_global, spec)?;
            return Ok((emit_out, Vec::new()));
        }

        // Fast path: ShardedGreedyArgmax / ProgressiveMxfp8Greedy already populated `dp.out_ids[0..exec_b_global]`!
        if matches!(
            lm_head_mode,
            LmHeadMode::ShardedGreedyArgmax | LmHeadMode::ProgressiveMxfp8Greedy
        ) {
            let mut out = vec![0u32; b_global];
            let ids = self
                .dp_scratch
                .as_ref()
                .expect("dp_scratch allocated")
                .out_ids
                .as_slice();
            for (packed_i, opt_orig) in packed_orig_idx.iter().enumerate() {
                if let Some(orig_i) = *opt_orig {
                    out[orig_i] = ids[packed_i];
                }
            }
            return Ok((out, Vec::new()));
        }

        // Stochastic / logit-masked path: compute sharded LM head in large strips (`<= DP_LM_HEAD_CHUNK`
        // = 2048 rows) into `dp.local_logits` so `head_weight` (331 MB) is loaded ONLY `ceil(B/2048)` times
        // (up to 32x fewer reloads at `B=4096`!), then gather & sample `<= 64`-row sub-chunks into Rank 0's
        // `scratch.logits` (slot 0, allocated for `max_batch.min(64)` rows) so `MB_MAX_ROWS=64` stays hot!
        let gather_cap = self.scratch.max_batch.min(64);
        let gemm_cap = self
            .dp_scratch
            .as_ref()
            .expect("dp_scratch allocated")
            .max_global_b
            .min(DP_LM_HEAD_CHUNK);
        let vocab = ds41::VOCAB_SIZE;
        let mut out = vec![0u32; b_global];
        let mut gemm_off = 0usize;
        while gemm_off < exec_b_global {
            let gemm_cur = (exec_b_global - gemm_off).min(gemm_cap);
            let split_gemm_gather = gemm_cur > gather_cap;
            if split_gemm_gather {
                // Phase 1: Compute sharded `lm_head` GEMM ONCE for all `gemm_cur` rows into `dp.local_logits`.
                if let Some(ref mut pool) = self.ep_pool {
                    pool.dispatch(|_| super::ep_mesh::EpCommand::DpGatherVocabChunk {
                        row_off: gemm_off | DP_GATHER_GEMM_ONLY_FLAG,
                        n_rows: gemm_cur,
                    });
                }
                let dp = self.dp_scratch.as_ref().expect("dp_scratch allocated");
                if let Some(ref head) = self.head_weight {
                    // SAFETY: `gemm_off + gemm_cur <= b_global <= dp.max_global_b`.
                    let h_ptr =
                        unsafe { dp.h_norm_global.as_ptr().add(gemm_off * ds41::HIDDEN_SIZE) };
                    check_cuda(
                        // SAFETY: `dp.local_logits` holds `>= gemm_cur <= dp.max_global_b.min(DP_LM_HEAD_CHUNK)` rows.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_ptr,
                                head.as_ptr(),
                                dp.local_logits.as_ptr().cast_mut(),
                                count_i32(gemm_cur),
                                count_i32(self.head_local_vocab),
                                count_i32(ds41::HIDDEN_SIZE),
                                self.stream.raw(),
                            )
                        },
                        "dp_lm_head_strip",
                    )?;
                }
                if let Some(ref pool) = self.ep_pool {
                    pool.wait_all()?;
                }
            }

            let mut sub_off = 0usize;
            while sub_off < gemm_cur {
                let cur = (gemm_cur - sub_off).min(gather_cap);
                let off = gemm_off + sub_off;
                if split_gemm_gather {
                    if let Some(ref mut pool) = self.ep_pool {
                        pool.dispatch(|_| super::ep_mesh::EpCommand::DpGatherVocabChunk {
                            row_off: sub_off | DP_GATHER_SLICE_ONLY_FLAG,
                            n_rows: cur,
                        });
                    }
                    let dp = self.dp_scratch.as_ref().expect("dp_scratch allocated");
                    // SAFETY: `sub_off + cur <= gemm_cur <= dp.max_global_b.min(DP_LM_HEAD_CHUNK)`.
                    let src_ptr = unsafe {
                        dp.local_logits
                            .as_ptr()
                            .add(sub_off * self.head_local_vocab)
                    };
                    check_cuda(
                        // SAFETY: gathers `cur <= gather_cap` rows into slot 0 (`scratch.logits`, sized for `max_batch.min(64)` rows).
                        unsafe {
                            ffi::ds_p2p_gather_vocab_f32(
                                0,
                                0,
                                src_ptr,
                                count_i32(cur),
                                count_i32(self.head_vocab_offset),
                                count_i32(self.head_local_vocab),
                                count_i32(vocab),
                                self.stream.raw(),
                            )
                        },
                        "dp_gather_vocab_slice",
                    )?;
                } else {
                    if let Some(ref mut pool) = self.ep_pool {
                        pool.dispatch(|_| super::ep_mesh::EpCommand::DpGatherVocabChunk {
                            row_off: off,
                            n_rows: cur,
                        });
                    }
                    let dp = self.dp_scratch.as_ref().expect("dp_scratch allocated");
                    if let Some(ref head) = self.head_weight {
                        check_cuda(
                            // SAFETY: `off + cur <= b_global`; `dp.local_logits` holds `>= cur` rows.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    dp.h_norm_global.as_ptr().add(off * ds41::HIDDEN_SIZE),
                                    head.as_ptr(),
                                    dp.local_logits.as_ptr().cast_mut(),
                                    count_i32(cur),
                                    count_i32(self.head_local_vocab),
                                    count_i32(ds41::HIDDEN_SIZE),
                                    self.stream.raw(),
                                )
                            },
                            "dp_lm_head_chunk",
                        )?;
                    }
                    check_cuda(
                        // SAFETY: gathers `cur` rows from `dp.local_logits[0..cur]` into slot 0 (`scratch.logits`).
                        unsafe {
                            ffi::ds_p2p_gather_vocab_f32(
                                0,
                                0,
                                dp.local_logits.as_ptr(),
                                count_i32(cur),
                                count_i32(self.head_vocab_offset),
                                count_i32(self.head_local_vocab),
                                count_i32(vocab),
                                self.stream.raw(),
                            )
                        },
                        "dp_gather_vocab_chunk",
                    )?;
                }
                // Apply optional logit mask rows if present (note: masks were staged in original order;
                // apply per-row mask when `mask_rows > 0` by checking original indices).
                if mask_rows > 0 {
                    // Masks are only non-empty for constrained sequences; rare path, apply per row.
                    let mask_words = vocab.div_ceil(32);
                    for ci in 0..cur {
                        let Some(orig_i) = packed_orig_idx[off + ci] else {
                            continue;
                        };
                        let mask_row = if mask_rows == 1 && b_global > 1 {
                            if orig_i + 1 == b_global {
                                Some(0)
                            } else {
                                None
                            }
                        } else if orig_i < mask_rows {
                            Some(orig_i)
                        } else {
                            None
                        };
                        if let Some(mr) = mask_row {
                            check_cuda(
                                // SAFETY: `ci < cur <= scratch.max_batch` and `mr < mask_rows`.
                                unsafe {
                                    ffi::ds_apply_logit_mask_f32(
                                        self.scratch.logits.as_ptr().cast_mut().add(ci * vocab),
                                        self.scratch.d_logit_mask.as_ptr().add(mr * mask_words),
                                        1,
                                        count_i32(vocab),
                                        self.stream.raw(),
                                    )
                                },
                                "dp_apply_logit_mask",
                            )?;
                        }
                    }
                }
                let mut chunk_temps = vec![0.0f32; cur];
                let mut chunk_top_ps = vec![1.0f32; cur];
                let mut chunk_rngs = vec![0u64; cur];
                for ci in 0..cur {
                    if let Some(orig_i) = packed_orig_idx[off + ci] {
                        chunk_temps[ci] = temperatures[orig_i];
                        chunk_top_ps[ci] = top_ps[orig_i];
                        chunk_rngs[ci] = rng_states[orig_i];
                    }
                }
                let mut chunk_out = vec![0u32; cur];
                let skip_unused_argmax = batch_reject_rows.len() == 1
                    && batch_reject_rows[0].stream_idx == usize::MAX
                    && off == 0
                    && cur == b_global;
                if !skip_unused_argmax {
                    if chunk_temps.iter().all(|&t| t <= 1e-4) {
                        check_cuda(
                            // SAFETY: `scratch.logits` and `scratch.out_ids` sized for `cur <= scratch.max_batch`.
                            unsafe {
                                ffi::ds_argmax_f32(
                                    self.scratch.logits.as_ptr(),
                                    self.scratch.out_ids.as_mut_ptr(),
                                    count_i32(cur),
                                    count_i32(vocab),
                                    self.stream.raw(),
                                )
                            },
                            "dp_argmax_chunk",
                        )?;
                        self.stream.sync()?;
                        chunk_out.copy_from_slice(&self.scratch.out_ids.as_slice()[..cur]);
                    } else {
                        self.sample_logits_on_gpu(
                            cur,
                            &chunk_temps,
                            &chunk_top_ps,
                            &mut chunk_rngs,
                            &mut chunk_out,
                        )?;
                    }
                }
                if !batch_reject_rows.is_empty() && off == 0 && cur == b_global {
                    let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                    let k_prob_draft = crate::dspark_control::DSPARK_MAX_K;
                    for row in batch_reject_rows {
                        let packed_row_off = packed_orig_idx
                            .iter()
                            .position(|&oi| oi == Some(row.row_off))
                            .unwrap_or(row.row_off);
                        if row.stream_idx == usize::MAX {
                            check_cuda(
                                // SAFETY: single-stream stochastic verify on gathered Rank-0 `scratch.logits`.
                                unsafe {
                                    ffi::ds_dspark_reject_sample_reuse_k_f32(
                                        self.scratch.logits.as_ptr().add(packed_row_off * vocab),
                                        dsp.draft_logits.as_ptr(),
                                        dsp.d_out_ids.as_ptr().add(1),
                                        dsp.d_reject_params.as_ptr(),
                                        dsp.d_reject_tokens.as_ptr().cast_mut(),
                                        dsp.d_reject_count.as_ptr().cast_mut(),
                                        count_i32(row.k_steps),
                                        count_i32(vocab),
                                        self.stream.raw(),
                                    )
                                },
                                "dp_dspark_reject_sample_reuse_k_f32",
                            )?;
                        } else {
                            check_cuda(
                                // SAFETY: batched B<=8 stochastic verify on gathered Rank-0 `scratch.logits`.
                                unsafe {
                                    ffi::ds_dspark_reject_sample_k_reuse_f32(
                                        self.scratch.logits.as_ptr().add(packed_row_off * vocab),
                                        dsp.draft_logits_batch
                                            .as_ptr()
                                            .add(row.stream_idx * k_prob_draft * vocab),
                                        dsp.d_batch_draft_ids
                                            .as_ptr()
                                            .add(row.stream_idx * k_prob_draft),
                                        dsp.d_reject_params.as_ptr().add(
                                            row.stream_idx * super::DSPARK_REJECT_PARAMS_STRIDE,
                                        ),
                                        dsp.d_reject_tokens
                                            .as_ptr()
                                            .cast_mut()
                                            .add(row.stream_idx * (k_prob_draft + 1)),
                                        dsp.d_reject_count.as_ptr().cast_mut().add(row.stream_idx),
                                        count_i32(row.k_steps),
                                        count_i32(
                                            super::DSPARK_BATCH_META_BASE
                                                + row.stream_idx * k_prob_draft,
                                        ),
                                        count_i32(vocab),
                                        self.stream.raw(),
                                    )
                                },
                                "dp_dspark_reject_sample_k_reuse_f32",
                            )?;
                        }
                    }
                    self.stream.sync()?;
                }
                if let Some(ref pool) = self.ep_pool {
                    pool.wait_all()?;
                }
                for ci in 0..cur {
                    if let Some(orig_i) = packed_orig_idx[off + ci] {
                        out[orig_i] = chunk_out[ci];
                        rng_states[orig_i] = chunk_rngs[ci];
                    }
                }
                sub_off += cur;
            }
            gemm_off += gemm_cur;
        }
        Ok((out, Vec::new()))
    }

    /// Coordinator-side Wave 34.5/36B/40C post-Layer-39 zero-gather sharded chained reject-verify across all ranks.
    ///
    /// Groups streams by `k_steps in 0..=MAX_CHAINED_VERIFY_K`, reuses `dp.local_logits` (zero extra
    /// target-logits VRAM), reads `dp_prob_draft_local_logits` directly with zero copy whenever
    /// `draft_k_stride == draft_block_size` with contiguous draft slots (including chained `k_steps > draft_block_size`,
    /// e.g. `DSpark-5 + SA-10` with `k_steps = 15, draft_k_stride = 5`), and compacts irregular groups
    /// D2D inside GDDR7 at 1.8 TB/s.
    #[expect(
        clippy::too_many_lines,
        reason = "groups verify streams by k_steps, packs zero-copy or compacted chunks, dispatches workers, and unpacks Rank-0 results"
    )]
    fn dp_sharded_prob_verify_post_l39(
        &mut self,
        packed_orig_idx: &[Option<usize>],
        verify_streams: &[DpProbVerifyStream],
        draft_block_size: usize,
        has_top_p: bool,
    ) -> Result<
        Vec<(
            [u32; crate::dspark_control::MAX_CHAINED_VERIFY_K + 1],
            usize,
        )>,
    > {
        const MAX_VERIFY_K: usize = crate::dspark_control::MAX_CHAINED_VERIFY_K;
        // Kernel scratch bounds in `ds_p2p.cu` (`P2P_VERIFY_CHUNK_MAX = 1024`, `P2P_VERIFY_MAX_ROWS = 4096`).
        const P2P_VERIFY_CHUNK_MAX: usize = 1024;
        const P2P_VERIFY_MAX_ROWS: usize = 4096;
        let nb = verify_streams.len();
        let mut results = vec![([0u32; MAX_VERIFY_K + 1], 1usize); nb];
        if nb == 0 {
            return Ok(results);
        }
        let max_orig_row = packed_orig_idx
            .iter()
            .filter_map(|&opt| opt)
            .max()
            .map_or(0, |m| m + 1);
        let mut orig_to_packed = vec![usize::MAX; max_orig_row];
        for (packed_i, &opt_orig) in packed_orig_idx.iter().enumerate() {
            if let Some(orig_i) = opt_orig {
                orig_to_packed[orig_i] = packed_i;
            }
        }
        let dp_max_global_b = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated")?
            .max_global_b;
        let local_logits_cap_rows = dp_max_global_b.min(DP_LM_HEAD_CHUNK);
        let draft_logits_direct_valid = self
            .dspark
            .as_ref()
            .is_some_and(|d| d.dp_prob_logits_direct_valid);
        let draft_logits_cap_rows = self
            .dspark
            .as_ref()
            .and_then(|d| d.dp_prob_draft_local_logits.as_ref())
            .map_or(0, |buf| buf.len() / self.head_local_vocab.max(1));
        let draft_saved_k_stride = if draft_block_size == 0 {
            0
        } else {
            self.dspark.as_ref().map_or(draft_block_size, |d| {
                d.dp_prob_last_saved_k_stride.clamp(1, draft_block_size)
            })
        };
        let draft_has_q_meta = self
            .dspark
            .as_ref()
            .is_some_and(|d| d.dp_prob_last_has_top_p);
        let max_r_pad = local_logits_cap_rows
            .min(super::PROGRESSIVE_LM_HEAD_MAX_M)
            .min(P2P_VERIFY_CHUNK_MAX);
        let stash_cap = draft_logits_cap_rows.min(max_r_pad);
        let use_2pass_global =
            !draft_logits_direct_valid && verify_2pass_enabled() && stash_cap > 0;
        let mut pending_rej: Vec<PendingRejRow> = Vec::new();

        // Track 40C: Single `by_k[0..=15]` partition handles pure `DSpark`, chained `DSpark + SA-16`,
        // pure point-mass `SA-16` (`dspark_k_limit == 0`), and `vlen == 1` peers via per-stream `dspark_k_limits`.
        let mut by_k: [Vec<(&DpProbVerifyStream, usize)>; MAX_VERIFY_K + 1] =
            std::array::from_fn(|_| Vec::new());
        for st in verify_streams {
            ensure!(
                st.k_steps <= MAX_VERIFY_K,
                "dp_sharded_prob_verify invalid k_steps={}",
                st.k_steps
            );
            let vlen = st.k_steps + 1;
            let base_packed = orig_to_packed
                .get(st.row_off)
                .copied()
                .unwrap_or(usize::MAX);
            ensure!(
                base_packed != usize::MAX,
                "dp_sharded_prob_verify missing packed row for orig_row={}",
                st.row_off
            );
            for j in 1..vlen {
                ensure!(
                    orig_to_packed.get(st.row_off + j).copied() == Some(base_packed + j),
                    "dp_sharded_prob_verify non-contiguous target rows for stream {}",
                    st.stream_idx
                );
            }
            by_k[st.k_steps].push((st, base_packed));
        }

        for k_steps in (0..=MAX_VERIFY_K).rev() {
            let grp = &mut by_k[k_steps];
            if grp.is_empty() {
                continue;
            }
            grp.sort_unstable_by_key(|&(_, target_row)| target_row);
            let any_dspark = k_steps > 0
                && grp
                    .iter()
                    .any(|&(st, _)| st.dspark_k_limit > 0 && st.draft_slot != usize::MAX);
            let stride_t = k_steps + 1;

            // Wave 62B: Global-across-chunks 2-pass rejected-row-only verify when `!draft_logits_direct_valid`.
            // Pass 1 evaluates target logits, emits accepted/greedy/bonus/point-mass tokens, and stashes ONLY
            // the single rejected target row per stochastic DSpark rejection into `dp_prob_draft_local_logits`.
            // Pass 2 runs ONCE globally across all chunks & `k_steps` groups (or whenever stash fills),
            // recomputing draft logits ONLY for the `R` rejected rows (`~4-7x` less draft work!).
            if use_2pass_global && any_dspark {
                let max_p1_streams = P2P_VERIFY_CHUNK_MAX
                    .min(P2P_VERIFY_MAX_ROWS / stride_t)
                    .min(stash_cap)
                    .min(super::DSPARK_MAX_DP_PROB_BATCH_STREAMS)
                    .max(1);
                let max_chunk = (local_logits_cap_rows / stride_t).clamp(1, max_p1_streams);
                let mut off = 0usize;
                while off < grp.len() {
                    let chunk_s = (grp.len() - off).min(max_chunk);
                    if !pending_rej.is_empty() && pending_rej.len() + chunk_s > stash_cap {
                        self.flush_dp_sharded_reject_verify_pass2(
                            &pending_rej,
                            max_r_pad,
                            has_top_p,
                            draft_has_q_meta,
                            &mut results,
                        )?;
                        pending_rej.clear();
                    }
                    let slice = &grp[off..off + chunk_s];
                    let draft_k_stride = slice
                        .iter()
                        .map(|&(st, _)| {
                            if st.draft_slot == usize::MAX {
                                0
                            } else {
                                st.dspark_k_limit.min(k_steps).min(draft_block_size)
                            }
                        })
                        .max()
                        .unwrap_or(0);
                    let target_contig_base = if slice
                        .iter()
                        .enumerate()
                        .all(|(i, &(_, tr))| tr == slice[0].1 + i * stride_t)
                    {
                        Some(slice[0].1)
                    } else {
                        None
                    };
                    let target_row_offs = if target_contig_base.is_some() {
                        Vec::new()
                    } else {
                        slice.iter().map(|&(_, tr)| tr).collect()
                    };
                    let chunk_has_top_p = has_top_p
                        || slice
                            .iter()
                            .any(|&(st, _)| st.temperature > 1e-4 && st.top_p < 0.9999);
                    let mut dspark_k_limits = Vec::with_capacity(chunk_s);
                    let mut draft_ids = Vec::with_capacity(chunk_s * k_steps);
                    let mut draft_q_probs = Vec::with_capacity(chunk_s * k_steps);
                    let mut temperatures = Vec::with_capacity(chunk_s);
                    let mut top_ps = if chunk_has_top_p {
                        Vec::with_capacity(chunk_s)
                    } else {
                        Vec::new()
                    };
                    let mut rng_seeds = Vec::with_capacity(chunk_s);
                    for &(st, _) in slice {
                        let dk = if st.draft_slot == usize::MAX || draft_k_stride == 0 {
                            0
                        } else {
                            st.dspark_k_limit.min(k_steps).min(draft_k_stride)
                        };
                        dspark_k_limits.push(u32::try_from(dk).unwrap_or(0));
                        draft_ids.extend_from_slice(&st.draft_ids[..k_steps]);
                        draft_q_probs.extend_from_slice(&st.draft_q_probs[..k_steps]);
                        temperatures.push(st.temperature);
                        if chunk_has_top_p {
                            top_ps.push(st.top_p);
                        }
                        rng_seeds.push(st.rng_seed);
                    }
                    let cmd = DpShardedRejectVerifyPass1Cmd {
                        n_streams: chunk_s,
                        k_steps,
                        draft_k_stride,
                        stash_off: pending_rej.len(),
                        stash_cap,
                        target_contig_base,
                        target_row_offs,
                        dspark_k_limits,
                        draft_ids,
                        draft_q_probs,
                        has_top_p: chunk_has_top_p,
                        temperatures,
                        top_ps,
                        rng_seeds,
                    };
                    if let Some(ref mut pool) = self.ep_pool {
                        pool.dispatch(|_| {
                            super::ep_mesh::EpCommand::DpShardedRejectVerifyPass1(cmd.clone())
                        });
                    }
                    let run_res = self.run_dp_sharded_reject_verify_pass1_chunk(&cmd);
                    if let Some(ref pool) = self.ep_pool {
                        pool.wait_all()?;
                    }
                    run_res?;

                    {
                        let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                        let out_t = dsp.d_dp_prob_out_toks.as_slice();
                        let out_c = dsp.d_dp_prob_out_counts.as_slice();
                        let all_prev = &dsp.dp_prob_draft_prev_toks;
                        for (i, &(st, _)) in slice.iter().enumerate() {
                            let cnt = id_usize(out_c[i]).clamp(1, stride_t);
                            let n_acc = cnt - 1;
                            let mut toks = [0u32; MAX_VERIFY_K + 1];
                            toks[..cnt].copy_from_slice(&out_t[i * stride_t..i * stride_t + cnt]);
                            results[st.stream_idx] = (toks, cnt);
                            let dk = id_usize(cmd.dspark_k_limits[i]).min(draft_k_stride);
                            if st.temperature > 1e-4 && n_acc < dk && n_acc < k_steps {
                                let h_row = st.draft_slot * draft_saved_k_stride + n_acc;
                                let prev_tok = all_prev.get(h_row).copied().unwrap_or(u32::MAX);
                                let q_meta =
                                    st.draft_q_meta.get(n_acc).copied().unwrap_or([0.0f32; 3]);
                                pending_rej.push(PendingRejRow {
                                    stream_idx: st.stream_idx,
                                    j_star: n_acc,
                                    h_row_idx: u32::try_from(h_row).unwrap_or(u32::MAX),
                                    prev_tok,
                                    temperature: st.temperature,
                                    top_p: st.top_p,
                                    q_meta,
                                    rng_seed: st.rng_seed,
                                });
                            }
                        }
                    }
                    off += chunk_s;
                }
                continue;
            }

            // Wave 56A/57B: On the direct `C <= 128` fast path (`draft_logits_direct_valid`), keep
            // `draft_k_stride = draft_block_size` so contiguous chunks read `dp_prob_draft_local_logits`
            // zero-copy. On the high-C (`nb > 128`) 1-pass fallback (`SAGE_VERIFY_2PASS=0`), tighten
            // `draft_k_stride` to the group's max active `dspark_k_limit`.
            let bucket_draft_k_stride = if !any_dspark {
                0
            } else if draft_logits_direct_valid {
                draft_block_size
            } else {
                grp.iter()
                    .map(|&(st, _)| {
                        if st.draft_slot == usize::MAX {
                            0
                        } else {
                            st.dspark_k_limit.min(k_steps).min(draft_block_size)
                        }
                    })
                    .max()
                    .unwrap_or(0)
            };
            let mut off = 0usize;
            while off < grp.len() {
                let chunk_s = if bucket_draft_k_stride == 0 {
                    let max_direct = (local_logits_cap_rows / stride_t)
                        .clamp(1, super::DSPARK_MAX_DP_PROB_BATCH_STREAMS);
                    (grp.len() - off).min(max_direct)
                } else if !draft_logits_direct_valid {
                    // Wave 57B recompute path: cap streams by `DSPARK_DP_CHUNK_MAX_STREAMS` (256,
                    // matching `markov_emb_tmp` and `d_dp_prob_verify_prev_toks`), `P2P_VERIFY_CHUNK_MAX` (512),
                    // `P2P_VERIFY_MAX_ROWS / stride_t` (4096 / stride_t), `dp_prob_draft_local_logits` rows (896),
                    // and `dp.sub_out` (`dp_max_global_b`). At `K = 3`, `max_recompute_streams = 256` ->
                    // `1,024` target rows + `768` MXFP8 draft rows per chunk (`4` chunks for `C = 1,024`!).
                    let max_recompute_streams = super::DSPARK_DP_CHUNK_MAX_STREAMS
                        .min(P2P_VERIFY_CHUNK_MAX)
                        .min(P2P_VERIFY_MAX_ROWS / stride_t)
                        .min(draft_logits_cap_rows / bucket_draft_k_stride)
                        .min(dp_max_global_b / bucket_draft_k_stride)
                        .max(1);
                    let max_chunk =
                        (local_logits_cap_rows / stride_t).clamp(1, max_recompute_streams);
                    (grp.len() - off).min(max_chunk)
                } else {
                    // Direct `C <= 128` fast path: zero-copy `draft_contig_slot` whenever contiguous,
                    // else D2D compact from `dp_prob_draft_local_logits` into `dp.local_logits` tail.
                    let max_direct = (local_logits_cap_rows / stride_t)
                        .clamp(1, super::DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS);
                    let direct_end = (off + max_direct).min(grp.len());
                    let direct_draft_ok = any_dspark
                        && bucket_draft_k_stride == draft_block_size
                        && grp[off].0.draft_slot != usize::MAX
                        && grp[off..direct_end]
                            .iter()
                            .enumerate()
                            .all(|(i, &(st, _))| {
                                grp[off].0.draft_slot.checked_add(i) == Some(st.draft_slot)
                            });
                    if direct_draft_ok {
                        direct_end - off
                    } else {
                        let max_compact = (local_logits_cap_rows
                            / (stride_t + bucket_draft_k_stride))
                            .clamp(1, super::DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS);
                        (grp.len() - off).min(max_compact)
                    }
                };
                let slice = &grp[off..off + chunk_s];
                let chunk_any_dspark = k_steps > 0
                    && slice
                        .iter()
                        .any(|&(st, _)| st.dspark_k_limit > 0 && st.draft_slot != usize::MAX);
                let draft_k_stride = if !chunk_any_dspark {
                    0
                } else if draft_logits_direct_valid {
                    draft_block_size
                } else {
                    slice
                        .iter()
                        .map(|&(st, _)| {
                            if st.draft_slot == usize::MAX {
                                0
                            } else {
                                st.dspark_k_limit.min(k_steps).min(draft_block_size)
                            }
                        })
                        .max()
                        .unwrap_or(0)
                };
                let recompute_draft_logits = draft_k_stride > 0 && !draft_logits_direct_valid;

                let target_contig_base = if slice
                    .iter()
                    .enumerate()
                    .all(|(i, &(_, tr))| tr == slice[0].1 + i * stride_t)
                {
                    Some(slice[0].1)
                } else {
                    None
                };
                let target_row_offs = if target_contig_base.is_some() {
                    Vec::new()
                } else {
                    slice.iter().map(|&(_, tr)| tr).collect()
                };

                let draft_contig_slot = if draft_k_stride == 0 {
                    None
                } else if chunk_any_dspark
                    && slice[0].0.draft_slot != usize::MAX
                    && slice.iter().enumerate().all(|(i, &(st, _))| {
                        slice[0].0.draft_slot.checked_add(i) == Some(st.draft_slot)
                    })
                {
                    Some(slice[0].0.draft_slot)
                } else {
                    None
                };
                let draft_slots = if draft_k_stride == 0 || draft_contig_slot.is_some() {
                    Vec::new()
                } else {
                    slice
                        .iter()
                        .map(|&(st, _)| {
                            if st.dspark_k_limit > 0 {
                                st.draft_slot
                            } else {
                                usize::MAX
                            }
                        })
                        .collect()
                };
                let draft_prev_toks = if recompute_draft_logits {
                    let all_prev = &self
                        .dspark
                        .as_ref()
                        .context("dspark not loaded")?
                        .dp_prob_draft_prev_toks;
                    let mut out = Vec::with_capacity(chunk_s * draft_k_stride);
                    for &(st, _) in slice {
                        let dk = if st.draft_slot == usize::MAX {
                            0
                        } else {
                            st.dspark_k_limit.min(k_steps).min(draft_k_stride)
                        };
                        if dk == 0 {
                            out.extend(std::iter::repeat_n(u32::MAX, draft_k_stride));
                        } else {
                            let base = st.draft_slot * draft_saved_k_stride;
                            for step in 0..draft_k_stride {
                                let tok = if step < dk {
                                    all_prev.get(base + step).copied().unwrap_or(u32::MAX)
                                } else {
                                    u32::MAX
                                };
                                out.push(tok);
                            }
                        }
                    }
                    out
                } else {
                    Vec::new()
                };

                let chunk_has_top_p = has_top_p
                    || slice
                        .iter()
                        .any(|&(st, _)| st.temperature > 1e-4 && st.top_p < 0.9999);
                let mut dspark_k_limits = Vec::with_capacity(chunk_s);
                let mut draft_ids = Vec::with_capacity(chunk_s * k_steps);
                let mut draft_q_probs = Vec::with_capacity(chunk_s * k_steps);
                let mut temperatures = Vec::with_capacity(chunk_s);
                let mut top_ps = if chunk_has_top_p {
                    Vec::with_capacity(chunk_s)
                } else {
                    Vec::new()
                };
                let mut draft_q_meta_3f = if chunk_has_top_p && draft_k_stride > 0 {
                    Vec::with_capacity(chunk_s * draft_k_stride * 3)
                } else {
                    Vec::new()
                };
                let mut rng_seeds = Vec::with_capacity(chunk_s);
                for &(st, _) in slice {
                    let dk = if st.draft_slot == usize::MAX || draft_k_stride == 0 {
                        0
                    } else {
                        st.dspark_k_limit.min(k_steps).min(draft_k_stride)
                    };
                    dspark_k_limits.push(u32::try_from(dk).unwrap_or(0));
                    if k_steps > 0 {
                        draft_ids.extend_from_slice(&st.draft_ids[..k_steps]);
                        draft_q_probs.extend_from_slice(&st.draft_q_probs[..k_steps]);
                    }
                    if chunk_has_top_p && draft_k_stride > 0 {
                        for j in 0..draft_k_stride {
                            let meta = st.draft_q_meta.get(j).copied().unwrap_or([0.0f32; 3]);
                            draft_q_meta_3f.extend_from_slice(&meta);
                        }
                    }
                    temperatures.push(st.temperature);
                    if chunk_has_top_p {
                        top_ps.push(st.top_p);
                    }
                    rng_seeds.push(st.rng_seed);
                }

                let cmd = DpShardedRejectVerifyCmd {
                    n_streams: chunk_s,
                    k_steps,
                    draft_block_size,
                    draft_saved_k_stride,
                    draft_k_stride,
                    recompute_draft_logits,
                    target_contig_base,
                    target_row_offs,
                    draft_contig_slot,
                    draft_slots,
                    draft_prev_toks,
                    dspark_k_limits,
                    draft_ids,
                    draft_q_probs,
                    has_top_p: chunk_has_top_p,
                    temperatures,
                    top_ps,
                    draft_q_meta_3f,
                    rng_seeds,
                };
                if let Some(ref mut pool) = self.ep_pool {
                    pool.dispatch(|_| {
                        super::ep_mesh::EpCommand::DpShardedRejectVerify(cmd.clone())
                    });
                }
                let run_res = self.run_dp_sharded_reject_verify_chunk(&cmd);
                if let Some(ref pool) = self.ep_pool {
                    pool.wait_all()?;
                }
                run_res?;

                {
                    let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                    let out_t = dsp.d_dp_prob_out_toks.as_slice();
                    let out_c = dsp.d_dp_prob_out_counts.as_slice();
                    for (i, &(st, _)) in slice.iter().enumerate() {
                        let cnt = id_usize(out_c[i]).clamp(1, stride_t);
                        let mut toks = [0u32; MAX_VERIFY_K + 1];
                        toks[..cnt].copy_from_slice(&out_t[i * stride_t..i * stride_t + cnt]);
                        results[st.stream_idx] = (toks, cnt);
                    }
                }
                off += chunk_s;
            }
        }
        if !pending_rej.is_empty() {
            self.flush_dp_sharded_reject_verify_pass2(
                &pending_rej,
                max_r_pad,
                has_top_p,
                draft_has_q_meta,
                &mut results,
            )?;
            pending_rej.clear();
        }
        Ok(results)
    }

    /// Wave 62B: Coordinator-side global Pass 2 flush over `pending_rej` compacted rejected rows.
    /// Buckets `R -> R_pad`, dispatches `EpCommand::DpShardedRejectVerifyPass2` to all ranks, and
    /// scatters Rank 0's exact residual token IDs back into `results[row.stream_idx].0[row.j_star]`.
    fn flush_dp_sharded_reject_verify_pass2(
        &mut self,
        pending_rej: &[PendingRejRow],
        max_r_pad: usize,
        has_top_p: bool,
        draft_has_q_meta: bool,
        results: &mut [(
            [u32; crate::dspark_control::MAX_CHAINED_VERIFY_K + 1],
            usize,
        )],
    ) -> Result<()> {
        const PASS2_BUCKETS: [usize; 15] = [
            16, 32, 64, 96, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024,
        ];
        let n_rej = pending_rej.len();
        if n_rej == 0 {
            return Ok(());
        }
        let r_pad = PASS2_BUCKETS
            .iter()
            .copied()
            .find(|&b| b >= n_rej)
            .unwrap_or(max_r_pad)
            .min(max_r_pad)
            .max(n_rej);
        let pass2_has_top_p = has_top_p
            || pending_rej
                .iter()
                .any(|row| row.temperature > 1e-4 && row.top_p < 0.9999);
        let mut h_row_idxs = Vec::with_capacity(r_pad);
        let mut prev_toks = Vec::with_capacity(r_pad);
        let mut rej_steps = Vec::with_capacity(n_rej);
        let mut temperatures = Vec::with_capacity(n_rej);
        let mut top_ps = if pass2_has_top_p {
            Vec::with_capacity(n_rej)
        } else {
            Vec::new()
        };
        let mut rej_q_meta_3f = if pass2_has_top_p && draft_has_q_meta {
            Vec::with_capacity(n_rej * 3)
        } else {
            Vec::new()
        };
        let mut rng_seeds = Vec::with_capacity(n_rej);
        for row in pending_rej {
            h_row_idxs.push(row.h_row_idx);
            prev_toks.push(row.prev_tok);
            rej_steps.push(u32::try_from(row.j_star).unwrap_or(0));
            temperatures.push(row.temperature);
            if pass2_has_top_p {
                top_ps.push(row.top_p);
                if draft_has_q_meta {
                    rej_q_meta_3f.extend_from_slice(&row.q_meta);
                }
            }
            rng_seeds.push(row.rng_seed);
        }
        h_row_idxs.resize(r_pad, u32::MAX);
        prev_toks.resize(r_pad, u32::MAX);

        let cmd = DpShardedRejectVerifyPass2Cmd {
            n_rej,
            r_pad,
            h_row_idxs,
            prev_toks,
            rej_steps,
            temperatures,
            has_top_p: pass2_has_top_p,
            top_ps,
            rej_q_meta_3f,
            rng_seeds,
        };
        if let Some(ref mut pool) = self.ep_pool {
            pool.dispatch(|_| super::ep_mesh::EpCommand::DpShardedRejectVerifyPass2(cmd.clone()));
        }
        let run_res = self.run_dp_sharded_reject_verify_pass2(&cmd);
        if let Some(ref pool) = self.ep_pool {
            pool.wait_all()?;
        }
        run_res?;

        let dsp = self.dspark.as_ref().context("dspark not loaded")?;
        let out_rej = dsp.d_dp_prob_rej_out_toks.as_slice();
        for (i, row) in pending_rej.iter().enumerate() {
            results[row.stream_idx].0[row.j_star] = out_rej[i];
        }
        Ok(())
    }

    /// Executes one chunk of Wave 34.5/36B/40C zero-gather sharded chained reject-verify on THIS rank (`0..ep_size`).
    #[expect(
        clippy::too_many_lines,
        reason = "stages UVA params, runs optional D2D compaction + sharded lm_head + ds_p2p_sharded_reject_verify_chained_top_p_f32 in one linear GPU sequence"
    )]
    fn run_dp_sharded_reject_verify_chunk(&mut self, cmd: &DpShardedRejectVerifyCmd) -> Result<()> {
        let n_streams = cmd.n_streams;
        let k_steps = cmd.k_steps;
        let draft_block = cmd.draft_block_size.max(1);
        let draft_saved_stride = cmd.draft_saved_k_stride.max(1);
        let draft_k_stride = cmd.draft_k_stride;
        let stride_t = k_steps + 1;
        let n_target_rows = n_streams * stride_t;
        if n_streams == 0 {
            return Ok(());
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            dsp.d_dp_prob_temps.as_mut_slice()[..n_streams].copy_from_slice(&cmd.temperatures);
            dsp.d_dp_prob_seeds.as_mut_slice()[..n_streams].copy_from_slice(&cmd.rng_seeds);
            dsp.d_dp_prob_dspark_k_limits.as_mut_slice()[..n_streams]
                .copy_from_slice(&cmd.dspark_k_limits);
            if cmd.has_top_p {
                dsp.d_dp_prob_top_ps.as_mut_slice()[..n_streams].copy_from_slice(&cmd.top_ps);
            }
            if k_steps > 0 {
                dsp.d_dp_prob_verify_draft_ids.as_mut_slice()[..n_streams * k_steps]
                    .copy_from_slice(&cmd.draft_ids);
                dsp.d_dp_prob_verify_q_probs.as_mut_slice()[..n_streams * k_steps]
                    .copy_from_slice(&cmd.draft_q_probs);
            }
            if cmd.has_top_p && draft_k_stride > 0 && !cmd.draft_q_meta_3f.is_empty() {
                dsp.d_dp_prob_verify_q_meta.as_mut_slice()[..n_streams * draft_k_stride * 3]
                    .copy_from_slice(&cmd.draft_q_meta_3f);
            }
            if cmd.recompute_draft_logits && draft_k_stride > 0 {
                dsp.d_dp_prob_verify_prev_toks.as_mut_slice()[..n_streams * draft_k_stride]
                    .copy_from_slice(&cmd.draft_prev_toks);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for sharded reject verify")?;
        let d = ds41::HIDDEN_SIZE;
        let lv = self.head_local_vocab;
        let s = self.stream.raw();

        // 1. Target `h_norm` pointer (zero-copy when contiguous, else D2D compact into `dp.sub_out`).
        let h_norm_ptr = if let Some(base_row) = cmd.target_contig_base {
            // SAFETY: `base_row + n_target_rows <= dp.max_global_b`.
            unsafe { dp.h_norm_global.as_ptr().add(base_row * d) }
        } else {
            let chunk_bytes = stride_t * d * std::mem::size_of::<u16>();
            for (i, &src_row) in cmd.target_row_offs.iter().enumerate() {
                // SAFETY: `i * stride_t + stride_t <= n_target_rows <= dp.max_global_b`.
                let dst_p = unsafe { dp.sub_out.as_ptr().cast_mut().add(i * stride_t * d) };
                // SAFETY: `src_row + stride_t <= dp.max_global_b`.
                let src_p = unsafe { dp.h_norm_global.as_ptr().add(src_row * d) };
                check_cuda(
                    // SAFETY: non-overlapping GDDR7 `dp.h_norm_global` -> `dp.sub_out` D2D copy.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            dst_p.cast::<std::ffi::c_void>(),
                            src_p.cast::<std::ffi::c_void>(),
                            chunk_bytes,
                            s,
                        )
                    },
                    "dp_sharded_verify_compact_h_norm",
                )?;
            }
            dp.sub_out.as_ptr()
        };

        // 2. Sharded target `lm_head` -> `dp.local_logits[0..n_target_rows, lv]`.
        self.record_target_lm_head_gemm_f32(
            h_norm_ptr,
            dp.local_logits.as_ptr().cast_mut(),
            n_target_rows,
            lv,
            &self.stream,
            "dp_sharded_verify_lm_head",
        )?;
        // First time any verify GEMM shape hits cuBLASLt (target `lm_head`, recompute draft `lm_head`,
        // or recompute strided Markov add), sync + `ep_barrier` BEFORE launching the P2P verify kernel
        // so no peer can stall on `libcublasLt` `pthread_once` lazy CUBIN loading while another rank
        // spins inside `p2p_sharded_reject_step1_target_kernel`!
        let mut need_verify_barrier = self
            .dp_scratch
            .as_mut()
            .is_some_and(|d| d.warmed_verify_m.insert(n_target_rows));

        // 3. Draft local logits pointer:
        //    - null if `k_steps == 0 || draft_k_stride == 0` (pure `SA-16` / `vlen == 1`),
        //    - Wave 56A/57B high-C (`nb > 128`) on-demand recompute: gather `n_streams * draft_k_stride`
        //      hidden states from `dp_prob_draft_h_final` into `dp.sub_out` (100% dead on stream `s`
        //      after step 2's target `lm_head`, never touching `dp.h_norm_global`!) or zero-copy when
        //      contiguous at `draft_k_stride == draft_block`, run the EXACT SAME `record_dspark_lm_head_gemm`
        //      (MXFP8 `lm_head` + `ds_bf16_to_f32` when `n_draft_rows <= PROGRESSIVE_LM_HEAD_MAX_M`) into
        //      `dp_prob_draft_local_logits` so `q_verify(x) == q_draft(x)` bit-for-bit at 2x speed,
        //      and add exact per-step Markov head via `ds_cublaslt_bf16_gemm_f32_strided_add`,
        //    - `C <= 128` direct fast path: zero-copy `draft_contig_slot` or D2D compact into `dp.local_logits` tail.
        let draft_logits_ptr = if k_steps == 0 || draft_k_stride == 0 {
            std::ptr::null()
        } else if cmd.recompute_draft_logits {
            let n_draft_rows = n_streams * draft_k_stride;
            {
                let dp = self
                    .dp_scratch
                    .as_ref()
                    .context("dp_scratch not allocated for sharded reject verify")?;
                let head = self
                    .head_weight
                    .as_ref()
                    .context("head_weight not loaded for sharded reject verify")?;
                let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                let h_final_buf = dsp
                    .dp_prob_draft_h_final
                    .as_ref()
                    .context("dp_prob_draft_h_final not allocated")?;
                let draft_buf = dsp
                    .dp_prob_draft_local_logits
                    .as_ref()
                    .context("dp_prob_draft_local_logits not allocated")?;

                let draft_h_ptr = if let Some(base_slot) = cmd.draft_contig_slot
                    && draft_k_stride == draft_saved_stride
                {
                    // Zero-copy directly from `dp_prob_draft_h_final` when contiguous at saved stride!
                    // SAFETY: `(base_slot + n_streams) * draft_saved_stride <= h_final_buf.len() / d`.
                    unsafe { h_final_buf.as_ptr().add(base_slot * draft_saved_stride * d) }
                } else {
                    let stream_h_bytes = draft_k_stride * d * std::mem::size_of::<u16>();
                    for i in 0..n_streams {
                        let dslot = if let Some(base_slot) = cmd.draft_contig_slot {
                            base_slot + i
                        } else {
                            cmd.draft_slots[i]
                        };
                        if dslot == usize::MAX {
                            continue;
                        }
                        // SAFETY: `(i + 1) * draft_k_stride <= n_draft_rows <= dp.max_global_b`.
                        let dst_p =
                            unsafe { dp.sub_out.as_ptr().cast_mut().add(i * draft_k_stride * d) };
                        // SAFETY: `dslot * draft_saved_stride + draft_k_stride <= h_final_buf.len() / d`.
                        let src_p =
                            unsafe { h_final_buf.as_ptr().add(dslot * draft_saved_stride * d) };
                        check_cuda(
                            // SAFETY: disjoint GDDR7 `dp_prob_draft_h_final` -> `dp.sub_out` D2D copy
                            // (stream `s` already finished reading `dp.sub_out` in step 2 target `lm_head`).
                            unsafe {
                                ffi::ds_cuda_memcpy_d2d(
                                    dst_p.cast::<std::ffi::c_void>(),
                                    src_p.cast::<std::ffi::c_void>(),
                                    stream_h_bytes,
                                    s,
                                )
                            },
                            "dp_sharded_verify_gather_draft_h_final",
                        )?;
                    }
                    dp.sub_out.as_ptr()
                };

                // Wave 57B: Share `record_dspark_lm_head_gemm` (`is_prob = true`) with drafting so
                // `q_verify(x)` uses the EXACT SAME MXFP8 `lm_head` + `ds_bf16_to_f32` path (or identical
                // BF16 fallback) as `q_draft(x)`, guaranteeing 100% lossless bit-exact rejection sampling
                // while halving recompute `lm_head` bandwidth!
                self.record_dspark_lm_head_gemm(
                    draft_h_ptr,
                    head.as_ptr(),
                    draft_buf.as_ptr().cast_mut(),
                    n_draft_rows,
                    lv,
                    true,
                    "dp_sharded_verify_recompute_draft_lm_head",
                    &self.stream,
                )?;

                let m_head_shard = dsp.markov_head_shard_ptr(self.head_vocab_offset);
                let draft_row_stride = count_i32(draft_k_stride * lv);
                let prev_tok_stride = count_i32(draft_k_stride);
                for step in 0..draft_k_stride {
                    // SAFETY: `d_dp_prob_verify_prev_toks` holds `n_streams * draft_k_stride` entries (`n_streams <= 256`).
                    let prev_toks = unsafe { dsp.d_dp_prob_verify_prev_toks.as_ptr().add(step) };
                    check_cuda(
                        // SAFETY: gathers `n_streams <= 256` Markov embeddings into `markov_emb_tmp` (`[256, 256]`).
                        unsafe {
                            ffi::ds_dspark_gather_markov_embed_bf16(
                                dsp.markov_embed.as_ptr(),
                                prev_toks,
                                dsp.markov_emb_tmp.as_ptr().cast_mut(),
                                count_i32(n_streams),
                                prev_tok_stride,
                                count_i32(ds41::VOCAB_SIZE),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                s,
                            )
                        },
                        "dp_sharded_verify_recompute_markov_gather",
                    )?;
                    // SAFETY: `step < draft_k_stride`, `draft_buf` holds `>= n_streams * draft_k_stride * lv` f32s.
                    let logits_step = unsafe { draft_buf.as_ptr().cast_mut().add(step * lv) };
                    check_cuda(
                        // SAFETY: Tensor-Core BF16->FP32 in-place Markov add (`beta=1.0`, `ldc = draft_k_stride * lv`).
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                                dsp.markov_emb_tmp.as_ptr(),
                                m_head_shard,
                                logits_step,
                                count_i32(n_streams),
                                count_i32(lv),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                draft_row_stride,
                                s,
                            )
                        },
                        "dp_sharded_verify_recompute_markov_add",
                    )?;
                }
            }
            if let Some(ref mut dp_mut) = self.dp_scratch {
                // Distinct bit 29 tag so MXFP8 draft recompute `lm_head` never aliases BF16 target `lm_head`
                // for the same row count `m` in `warmed_verify_m`.
                need_verify_barrier |= dp_mut.warmed_verify_m.insert((1usize << 29) | n_draft_rows);
                need_verify_barrier |= dp_mut
                    .warmed_verify_m
                    .insert((1usize << 30) | (draft_k_stride << 16) | n_streams);
            }
            self.dspark
                .as_ref()
                .context("dspark not loaded")?
                .dp_prob_draft_local_logits
                .as_ref()
                .context("dp_prob_draft_local_logits not allocated")?
                .as_ptr()
        } else {
            let dp = self
                .dp_scratch
                .as_ref()
                .context("dp_scratch not allocated for sharded reject verify")?;
            let dsp = self.dspark.as_ref().context("dspark not loaded")?;
            let draft_buf = dsp
                .dp_prob_draft_local_logits
                .as_ref()
                .context("dp_prob_draft_local_logits not allocated")?;
            if let Some(base_slot) = cmd.draft_contig_slot {
                // SAFETY: `(base_slot + n_streams) * draft_block <= DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS * DSPARK_MAX_DP_BATCH_K`.
                unsafe { draft_buf.as_ptr().add(base_slot * draft_block * lv) }
            } else {
                // SAFETY: `n_target_rows + n_streams * draft_k_stride <= local_logits_cap_rows`.
                let dst_base =
                    unsafe { dp.local_logits.as_ptr().cast_mut().add(n_target_rows * lv) };
                let stream_bytes = draft_k_stride * lv * std::mem::size_of::<f32>();
                for (i, &dslot) in cmd.draft_slots.iter().enumerate() {
                    if dslot == usize::MAX {
                        continue;
                    }
                    // SAFETY: `(i + 1) * draft_k_stride` fits in the compacted tail of `dp.local_logits`.
                    let dst_p = unsafe { dst_base.add(i * draft_k_stride * lv) };
                    // SAFETY: `dslot * draft_block + draft_k_stride <= DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS * DSPARK_MAX_DP_BATCH_K`.
                    let src_p = unsafe { draft_buf.as_ptr().add(dslot * draft_block * lv) };
                    check_cuda(
                        // SAFETY: disjoint GDDR7 `dp_prob_draft_local_logits` -> `dp.local_logits` tail D2D copy.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                dst_p.cast::<std::ffi::c_void>(),
                                src_p.cast::<std::ffi::c_void>(),
                                stream_bytes,
                                s,
                            )
                        },
                        "dp_sharded_verify_compact_draft_logits",
                    )?;
                }
                dst_base.cast_const()
            }
        };

        if need_verify_barrier {
            self.stream.sync()?;
            if let Some(ref bar) = self.ep_barrier {
                bar.wait();
            }
        }
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for sharded reject verify")?;
        let dsp = self.dspark.as_ref().context("dspark not loaded")?;

        // 4. Exact zero-gather sharded chained Leviathan/Chen rejection verify + residual/bonus sampling!
        let (out_toks_ptr, out_counts_ptr) = if self.ep_rank == 0 {
            (
                dsp.d_dp_prob_out_toks.as_ptr().cast_mut(),
                dsp.d_dp_prob_out_counts.as_ptr().cast_mut(),
            )
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        let draft_ids_ptr = if k_steps > 0 {
            dsp.d_dp_prob_verify_draft_ids.as_ptr()
        } else {
            std::ptr::null()
        };
        let draft_q_ptr = if k_steps > 0 {
            dsp.d_dp_prob_verify_q_probs.as_ptr()
        } else {
            std::ptr::null()
        };
        let top_ps_ptr = if cmd.has_top_p {
            dsp.d_dp_prob_top_ps.as_ptr()
        } else {
            std::ptr::null()
        };
        let dq_meta_ptr = if cmd.has_top_p && draft_k_stride > 0 && !cmd.draft_q_meta_3f.is_empty()
        {
            dsp.d_dp_prob_verify_q_meta.as_ptr()
        } else {
            std::ptr::null()
        };
        check_cuda(
            // SAFETY: Track 40C exact zero-gather sharded chained Leviathan/Chen verifier supporting
            // per-lane `dspark_k_limits`, `draft_k_stride`, point-mass SA continuations, and `top_p <= 1.0`.
            unsafe {
                ffi::ds_p2p_sharded_reject_verify_chained_top_p_f32(
                    count_i32(self.ep_rank),
                    dp.local_logits.as_ptr(),
                    draft_logits_ptr,
                    draft_ids_ptr,
                    draft_q_ptr,
                    dsp.d_dp_prob_dspark_k_limits.as_ptr(),
                    dsp.d_dp_prob_temps.as_ptr(),
                    top_ps_ptr,
                    dq_meta_ptr,
                    dsp.d_dp_prob_seeds.as_ptr(),
                    out_toks_ptr,
                    out_counts_ptr,
                    count_i32(n_streams),
                    count_i32(k_steps),
                    count_i32(draft_k_stride),
                    count_i32(self.head_vocab_offset),
                    count_i32(lv),
                    s,
                )
            },
            "dp_p2p_sharded_reject_verify_chained_top_p_f32",
        )?;
        self.stream.sync()?;
        Ok(())
    }

    /// Worker-side execution of `EpCommand::DpShardedRejectVerify` on ranks `1..ep_size`.
    pub(super) fn worker_dp_sharded_reject_verify(
        &mut self,
        cmd: &DpShardedRejectVerifyCmd,
    ) -> Result<()> {
        self.run_dp_sharded_reject_verify_chunk(cmd)
    }

    /// Wave 62B Pass 1: Executes target-only sharded `lm_head` + `ds_p2p_sharded_reject_verify_pass1_f32`
    /// on THIS rank (`0..ep_size`), stashing only rejected DSpark target rows into `dp_prob_draft_local_logits`.
    #[expect(
        clippy::too_many_lines,
        reason = "stages Pass 1 UVA params, compacts target h_norm if needed, runs target lm_head + Pass 1 P2P verify kernel"
    )]
    fn run_dp_sharded_reject_verify_pass1_chunk(
        &mut self,
        cmd: &DpShardedRejectVerifyPass1Cmd,
    ) -> Result<()> {
        let n_streams = cmd.n_streams;
        let k_steps = cmd.k_steps;
        let stride_t = k_steps + 1;
        let n_target_rows = n_streams * stride_t;
        if n_streams == 0 {
            return Ok(());
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            dsp.d_dp_prob_temps.as_mut_slice()[..n_streams].copy_from_slice(&cmd.temperatures);
            dsp.d_dp_prob_seeds.as_mut_slice()[..n_streams].copy_from_slice(&cmd.rng_seeds);
            dsp.d_dp_prob_dspark_k_limits.as_mut_slice()[..n_streams]
                .copy_from_slice(&cmd.dspark_k_limits);
            if cmd.has_top_p {
                dsp.d_dp_prob_top_ps.as_mut_slice()[..n_streams].copy_from_slice(&cmd.top_ps);
            }
            if k_steps > 0 {
                dsp.d_dp_prob_verify_draft_ids.as_mut_slice()[..n_streams * k_steps]
                    .copy_from_slice(&cmd.draft_ids);
                dsp.d_dp_prob_verify_q_probs.as_mut_slice()[..n_streams * k_steps]
                    .copy_from_slice(&cmd.draft_q_probs);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for sharded reject verify pass1")?;
        let d = ds41::HIDDEN_SIZE;
        let lv = self.head_local_vocab;
        let s = self.stream.raw();

        // 1. Target `h_norm` pointer (zero-copy when contiguous, else D2D compact into `dp.sub_out`).
        let h_norm_ptr = if let Some(base_row) = cmd.target_contig_base {
            // SAFETY: `base_row + n_target_rows <= dp.max_global_b`.
            unsafe { dp.h_norm_global.as_ptr().add(base_row * d) }
        } else {
            let chunk_bytes = stride_t * d * std::mem::size_of::<u16>();
            for (i, &src_row) in cmd.target_row_offs.iter().enumerate() {
                // SAFETY: `i * stride_t + stride_t <= n_target_rows <= dp.max_global_b`.
                let dst_p = unsafe { dp.sub_out.as_ptr().cast_mut().add(i * stride_t * d) };
                // SAFETY: `src_row + stride_t <= dp.max_global_b`.
                let src_p = unsafe { dp.h_norm_global.as_ptr().add(src_row * d) };
                check_cuda(
                    // SAFETY: non-overlapping GDDR7 `dp.h_norm_global` -> `dp.sub_out` D2D copy.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            dst_p.cast::<std::ffi::c_void>(),
                            src_p.cast::<std::ffi::c_void>(),
                            chunk_bytes,
                            s,
                        )
                    },
                    "dp_sharded_verify_pass1_compact_h_norm",
                )?;
            }
            dp.sub_out.as_ptr()
        };

        // 2. Wave 67A: When MXFP8 target `lm_head` is active and preconditions match, write BF16
        //    logits directly into `prog.ws_coarse_bf16` (skipping `ds_bf16_to_f32`) and consume
        //    them directly in `ds_p2p_sharded_reject_verify_pass1_bf16` (2x less GDDR7 traffic).
        let use_direct_bf16 = if target_lm_head_mxfp8_env()
            && n_target_rows >= 32
            && n_target_rows <= super::PROGRESSIVE_LM_HEAD_MAX_M
            && lv == self.head_local_vocab
            && lv.is_multiple_of(32)
            && let Some(ref prog) = self.progressive_lm_head
            && prog.ws_coarse_bf16.len() >= n_target_rows * lv
            && prog.w_mxfp8.len() >= lv * d
        {
            check_cuda(
                // SAFETY: `prog.w_mxfp8` & `prog.w_scale_swizzled` are packed in exact SM120/cuBLASLt
                // MXFP8 layout for `[head_local_vocab, HIDDEN_SIZE]`, and `prog.ws_coarse_bf16` holds
                // `>= n_target_rows * lv` BF16 elements (consumed immediately below on `stream`).
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        h_norm_ptr,
                        prog.w_mxfp8.as_ptr(),
                        prog.w_scale_swizzled.as_ptr(),
                        prog.ws_coarse_bf16.as_ptr().cast_mut(),
                        count_i32(n_target_rows),
                        count_i32(lv),
                        count_i32(d),
                        s,
                    )
                },
                "dp_sharded_verify_pass1_lm_head_mxfp8_bf16",
            )?;
            true
        } else {
            self.record_target_lm_head_gemm_f32(
                h_norm_ptr,
                dp.local_logits.as_ptr().cast_mut(),
                n_target_rows,
                lv,
                &self.stream,
                "dp_sharded_verify_pass1_lm_head",
            )?;
            false
        };

        let need_verify_barrier = self
            .dp_scratch
            .as_mut()
            .is_some_and(|d| d.warmed_verify_m.insert(n_target_rows));
        if need_verify_barrier {
            self.stream.sync()?;
            if let Some(ref bar) = self.ep_barrier {
                bar.wait();
            }
        }

        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for sharded reject verify pass1")?;
        let dsp = self.dspark.as_ref().context("dspark not loaded")?;
        let stash_ptr = dsp
            .dp_prob_draft_local_logits
            .as_ref()
            .context("dp_prob_draft_local_logits not allocated for pass1 stash")?
            .as_ptr()
            .cast_mut();
        let (out_toks_ptr, out_counts_ptr) = if self.ep_rank == 0 {
            (
                dsp.d_dp_prob_out_toks.as_ptr().cast_mut(),
                dsp.d_dp_prob_out_counts.as_ptr().cast_mut(),
            )
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        let draft_ids_ptr = if k_steps > 0 {
            dsp.d_dp_prob_verify_draft_ids.as_ptr()
        } else {
            std::ptr::null()
        };
        let draft_q_ptr = if k_steps > 0 {
            dsp.d_dp_prob_verify_q_probs.as_ptr()
        } else {
            std::ptr::null()
        };
        let top_ps_ptr = if cmd.has_top_p {
            dsp.d_dp_prob_top_ps.as_ptr()
        } else {
            std::ptr::null()
        };

        if use_direct_bf16 {
            let prog = self
                .progressive_lm_head
                .as_ref()
                .context("progressive_lm_head missing for direct BF16 pass1")?;
            check_cuda(
                // SAFETY: Wave 67A Direct BF16 Pass 1 target-only sharded verifier; `prog.ws_coarse_bf16`
                // holds `[n_target_rows, lv]` BF16 logits and `stash_ptr` holds `>= stash_cap * lv` f32s.
                unsafe {
                    ffi::ds_p2p_sharded_reject_verify_pass1_bf16(
                        count_i32(self.ep_rank),
                        prog.ws_coarse_bf16.as_ptr(),
                        stash_ptr,
                        draft_ids_ptr,
                        draft_q_ptr,
                        dsp.d_dp_prob_dspark_k_limits.as_ptr(),
                        dsp.d_dp_prob_temps.as_ptr(),
                        top_ps_ptr,
                        dsp.d_dp_prob_seeds.as_ptr(),
                        out_toks_ptr,
                        out_counts_ptr,
                        count_i32(n_streams),
                        count_i32(k_steps),
                        count_i32(cmd.draft_k_stride),
                        count_i32(cmd.stash_off),
                        count_i32(cmd.stash_cap),
                        count_i32(self.head_vocab_offset),
                        count_i32(lv),
                        s,
                    )
                },
                "dp_p2p_sharded_reject_verify_pass1_bf16",
            )?;
        } else {
            check_cuda(
                // SAFETY: Wave 62B Pass 1 target-only sharded verifier; `stash_ptr` holds `>= stash_cap * lv` f32s.
                unsafe {
                    ffi::ds_p2p_sharded_reject_verify_pass1_f32(
                        count_i32(self.ep_rank),
                        dp.local_logits.as_ptr(),
                        stash_ptr,
                        draft_ids_ptr,
                        draft_q_ptr,
                        dsp.d_dp_prob_dspark_k_limits.as_ptr(),
                        dsp.d_dp_prob_temps.as_ptr(),
                        top_ps_ptr,
                        dsp.d_dp_prob_seeds.as_ptr(),
                        out_toks_ptr,
                        out_counts_ptr,
                        count_i32(n_streams),
                        count_i32(k_steps),
                        count_i32(cmd.draft_k_stride),
                        count_i32(cmd.stash_off),
                        count_i32(cmd.stash_cap),
                        count_i32(self.head_vocab_offset),
                        count_i32(lv),
                        s,
                    )
                },
                "dp_p2p_sharded_reject_verify_pass1_f32",
            )?;
        }
        self.stream.sync()?;
        Ok(())
    }

    /// Wave 62B Pass 2: Gathers ONLY the `n_rej` rejected draft hidden rows (padded to `r_pad`),
    /// recomputes bit-exact MXFP8 draft `lm_head` + Markov logits into `dp.local_logits`, and runs
    /// `ds_p2p_sharded_reject_verify_pass2_f32` against the stashed target rows in `dp_prob_draft_local_logits`.
    #[expect(
        clippy::too_many_lines,
        reason = "stages Pass 2 UVA params, gathers rejected BF16 h_final rows, recomputes MXFP8 lm_head + Markov, and runs Pass 2 P2P residual kernel"
    )]
    fn run_dp_sharded_reject_verify_pass2(
        &mut self,
        cmd: &DpShardedRejectVerifyPass2Cmd,
    ) -> Result<()> {
        let n_rej = cmd.n_rej;
        let r_pad = cmd.r_pad;
        if n_rej == 0 {
            return Ok(());
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            dsp.d_dp_prob_rej_h_rows.as_mut_slice()[..r_pad].copy_from_slice(&cmd.h_row_idxs);
            dsp.d_dp_prob_verify_prev_toks.as_mut_slice()[..r_pad].copy_from_slice(&cmd.prev_toks);
            dsp.d_dp_prob_rej_steps.as_mut_slice()[..n_rej].copy_from_slice(&cmd.rej_steps);
            dsp.d_dp_prob_temps.as_mut_slice()[..n_rej].copy_from_slice(&cmd.temperatures);
            dsp.d_dp_prob_seeds.as_mut_slice()[..n_rej].copy_from_slice(&cmd.rng_seeds);
            if cmd.has_top_p {
                dsp.d_dp_prob_top_ps.as_mut_slice()[..n_rej].copy_from_slice(&cmd.top_ps);
            }
            if !cmd.rej_q_meta_3f.is_empty() {
                dsp.d_dp_prob_verify_q_meta.as_mut_slice()[..n_rej * 3]
                    .copy_from_slice(&cmd.rej_q_meta_3f);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let d = ds41::HIDDEN_SIZE;
        let lv = self.head_local_vocab;
        let s = self.stream.raw();
        {
            let dp = self
                .dp_scratch
                .as_ref()
                .context("dp_scratch not allocated for sharded reject verify pass2")?;
            let head = self
                .head_weight
                .as_ref()
                .context("head_weight not loaded for sharded reject verify pass2")?;
            let dsp = self.dspark.as_ref().context("dspark not loaded")?;
            let h_final_buf = dsp
                .dp_prob_draft_h_final
                .as_ref()
                .context("dp_prob_draft_h_final not allocated for pass2")?;

            // 1. Gather ONLY `n_rej` rejected draft hidden rows (zero-padded to `r_pad`) into `dp.sub_out`.
            check_cuda(
                // SAFETY: `dp.sub_out` holds `>= r_pad * HIDDEN_SIZE` BF16; `h_final_buf` holds all draft rows.
                unsafe {
                    ffi::ds_gather_rows_bf16(
                        h_final_buf.as_ptr(),
                        dsp.d_dp_prob_rej_h_rows.as_ptr(),
                        dp.sub_out.as_ptr().cast_mut(),
                        count_i32(n_rej),
                        count_i32(r_pad),
                        count_i32(d),
                        s,
                    )
                },
                "dp_sharded_verify_pass2_gather_h_final",
            )?;

            // 2. Bit-exact MXFP8 draft `lm_head` (`r_pad` bucketed rows) -> `dp.local_logits[0..r_pad, lv]`.
            self.record_dspark_lm_head_gemm(
                dp.sub_out.as_ptr(),
                head.as_ptr(),
                dp.local_logits.as_ptr().cast_mut(),
                r_pad,
                lv,
                true,
                "dp_sharded_verify_pass2_draft_lm_head",
                &self.stream,
            )?;

            // 3. Gather `r_pad` Markov embeddings -> `markov_emb_tmp` (`[1024, 256]`) and add Markov head in-place.
            let m_head_shard = dsp.markov_head_shard_ptr(self.head_vocab_offset);
            check_cuda(
                // SAFETY: `markov_emb_tmp` holds `1024 * 256` BF16 (`r_pad <= 1024`), `prev_toks` has `r_pad` entries.
                unsafe {
                    ffi::ds_dspark_gather_markov_embed_bf16(
                        dsp.markov_embed.as_ptr(),
                        dsp.d_dp_prob_verify_prev_toks.as_ptr(),
                        dsp.markov_emb_tmp.as_ptr().cast_mut(),
                        count_i32(r_pad),
                        1,
                        count_i32(ds41::VOCAB_SIZE),
                        count_i32(ds41::DSPARK_MARKOV_RANK),
                        s,
                    )
                },
                "dp_sharded_verify_pass2_markov_gather",
            )?;
            check_cuda(
                // SAFETY: Tensor-Core BF16->FP32 in-place Markov add (`beta=1.0`, `ldc = lv`, `r_pad <= local_logits_cap`).
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                        dsp.markov_emb_tmp.as_ptr(),
                        m_head_shard,
                        dp.local_logits.as_ptr().cast_mut(),
                        count_i32(r_pad),
                        count_i32(lv),
                        count_i32(ds41::DSPARK_MARKOV_RANK),
                        count_i32(lv),
                        s,
                    )
                },
                "dp_sharded_verify_pass2_markov_add",
            )?;
        }

        let mut need_verify_barrier = false;
        if let Some(ref mut dp_mut) = self.dp_scratch {
            need_verify_barrier |= dp_mut.warmed_verify_m.insert((1usize << 29) | r_pad);
            need_verify_barrier |= dp_mut
                .warmed_verify_m
                .insert((1usize << 30) | (1usize << 16) | r_pad);
        }
        if need_verify_barrier {
            self.stream.sync()?;
            if let Some(ref bar) = self.ep_barrier {
                bar.wait();
            }
        }

        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for sharded reject verify pass2")?;
        let dsp = self.dspark.as_ref().context("dspark not loaded")?;
        let stash_ptr = dsp
            .dp_prob_draft_local_logits
            .as_ref()
            .context("dp_prob_draft_local_logits not allocated for pass2")?
            .as_ptr();
        let top_ps_ptr = if cmd.has_top_p {
            dsp.d_dp_prob_top_ps.as_ptr()
        } else {
            std::ptr::null()
        };
        let rej_q_meta_ptr = if !cmd.rej_q_meta_3f.is_empty() {
            dsp.d_dp_prob_verify_q_meta.as_ptr()
        } else {
            std::ptr::null()
        };
        let out_rej_ptr = if self.ep_rank == 0 {
            dsp.d_dp_prob_rej_out_toks.as_ptr().cast_mut()
        } else {
            std::ptr::null_mut()
        };

        // 4. Exact rejected-row-only residual CDF / fallback sampling on exact `n_rej` rows!
        check_cuda(
            // SAFETY: `stash_ptr` holds `>= n_rej * lv` stashed target logits, `dp.local_logits` holds
            // `>= r_pad * lv >= n_rej * lv` recomputed draft logits, and all UVA buffers hold `>= n_rej` entries.
            unsafe {
                ffi::ds_p2p_sharded_reject_verify_pass2_f32(
                    count_i32(self.ep_rank),
                    stash_ptr,
                    dp.local_logits.as_ptr(),
                    dsp.d_dp_prob_rej_steps.as_ptr(),
                    dsp.d_dp_prob_temps.as_ptr(),
                    top_ps_ptr,
                    rej_q_meta_ptr,
                    dsp.d_dp_prob_seeds.as_ptr(),
                    out_rej_ptr,
                    count_i32(n_rej),
                    count_i32(self.head_vocab_offset),
                    count_i32(lv),
                    s,
                )
            },
            "dp_p2p_sharded_reject_verify_pass2_f32",
        )?;
        self.stream.sync()?;
        Ok(())
    }

    /// Worker-side execution of `EpCommand::DpShardedRejectVerifyPass1` on ranks `1..ep_size`.
    pub(super) fn worker_dp_sharded_reject_verify_pass1(
        &mut self,
        cmd: &DpShardedRejectVerifyPass1Cmd,
    ) -> Result<()> {
        self.run_dp_sharded_reject_verify_pass1_chunk(cmd)
    }

    /// Worker-side execution of `EpCommand::DpShardedRejectVerifyPass2` on ranks `1..ep_size`.
    pub(super) fn worker_dp_sharded_reject_verify_pass2(
        &mut self,
        cmd: &DpShardedRejectVerifyPass2Cmd,
    ) -> Result<()> {
        self.run_dp_sharded_reject_verify_pass2(cmd)
    }

    /// Coordinator-side Wave 35C post-Layer-39 sparse-row `lm_head` + sampling on ONLY `emit_rows`.
    #[expect(
        clippy::too_many_lines,
        reason = "maps packed rows, dispatches lockstep chunks, and handles sharded vs top-p gather in one linear path"
    )]
    fn dp_sample_emit_rows_post_l39(
        &mut self,
        packed_orig_idx: &[Option<usize>],
        b_global: usize,
        spec: DpEmitSampleSpec<'_>,
    ) -> Result<Vec<u32>> {
        let n_emit = spec.emit_rows.len();
        if n_emit == 0 {
            return Ok(Vec::new());
        }
        let mut orig_to_packed = vec![usize::MAX; b_global];
        for (packed_i, &opt_orig) in packed_orig_idx.iter().enumerate() {
            if let Some(orig_i) = opt_orig
                && orig_i < b_global
            {
                orig_to_packed[orig_i] = packed_i;
            }
        }
        let per_emit = spec.temps.len() == n_emit
            && spec.top_ps.len() == n_emit
            && spec.rng_seeds.len() == n_emit;
        let mut packed_rows = Vec::with_capacity(n_emit);
        let mut emit_temps = Vec::with_capacity(n_emit);
        let mut emit_top_ps = Vec::with_capacity(n_emit);
        let mut emit_seeds = Vec::with_capacity(n_emit);
        for (i, &orig_row) in spec.emit_rows.iter().enumerate() {
            ensure!(
                orig_row < b_global,
                "dp_sample_emit_rows emit_row={orig_row} >= b_global={b_global}"
            );
            let packed_row = orig_to_packed[orig_row];
            ensure!(
                packed_row != usize::MAX,
                "dp_sample_emit_rows missing packed row for orig_row={orig_row}"
            );
            let p_idx = if per_emit { i } else { orig_row };
            packed_rows.push(packed_row);
            emit_temps.push(spec.temps[p_idx]);
            emit_top_ps.push(spec.top_ps[p_idx]);
            emit_seeds.push(spec.rng_seeds[p_idx]);
        }

        // Wave 36B: Zero-gather sharded sampling handles BOTH `top_p == 1.0` AND `top_p < 1.0`!
        let chunk_cap = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated")?
            .max_global_b
            .min(DP_LM_HEAD_CHUNK)
            .max(1);

        let mut out = vec![0u32; n_emit];
        let mut off = 0usize;
        while off < n_emit {
            let cur = (n_emit - off).min(chunk_cap);
            let slice_rows = &packed_rows[off..off + cur];
            let contig_base = if slice_rows
                .iter()
                .enumerate()
                .all(|(j, &pr)| pr == slice_rows[0] + j)
            {
                Some(slice_rows[0])
            } else {
                None
            };
            let chunk_has_top_p = emit_temps[off..off + cur]
                .iter()
                .zip(emit_top_ps[off..off + cur].iter())
                .any(|(&t, &p)| t > 1e-4 && p < 0.9999);
            let mut inv_temps = Vec::with_capacity(cur);
            let mut top_ps = if chunk_has_top_p {
                Vec::with_capacity(cur)
            } else {
                Vec::new()
            };
            let mut rng_seeds = Vec::with_capacity(cur);
            for j in 0..cur {
                let t = emit_temps[off + j];
                if t > 1e-4 {
                    inv_temps.push(1.0 / t);
                    if chunk_has_top_p {
                        top_ps.push(emit_top_ps[off + j]);
                    }
                    rng_seeds.push(emit_seeds[off + j]);
                } else {
                    inv_temps.push(0.0f32);
                    if chunk_has_top_p {
                        top_ps.push(1.0f32);
                    }
                    rng_seeds.push(0u64);
                }
            }

            let cmd = DpSampleEmitRowsCmd {
                n_rows: cur,
                packed_rows: if contig_base.is_some() {
                    Vec::new()
                } else {
                    slice_rows.to_vec()
                },
                contig_base,
                gather_to_rank0: false,
                has_top_p: chunk_has_top_p,
                inv_temps,
                top_ps,
                rng_seeds,
            };
            if let Some(ref mut pool) = self.ep_pool {
                pool.dispatch(|_| super::ep_mesh::EpCommand::DpSampleEmitRows(cmd.clone()));
            }
            let run_res = self.run_dp_sample_emit_rows_chunk(&cmd);
            if let Some(ref pool) = self.ep_pool {
                pool.wait_all()?;
            }
            run_res?;

            let ids = self
                .dp_scratch
                .as_ref()
                .context("dp_scratch not allocated")?
                .out_ids
                .as_slice();
            out[off..off + cur].copy_from_slice(&ids[..cur]);
            off += cur;
        }
        Ok(out)
    }

    /// Executes one chunk of Wave 35C/36B sparse-row `lm_head` + sampling/gather on THIS rank.
    #[expect(
        clippy::too_many_lines,
        reason = "linear stream-ordered compact + sharded lm_head + deadlock barrier + P2P sample/gather"
    )]
    fn run_dp_sample_emit_rows_chunk(&mut self, cmd: &DpSampleEmitRowsCmd) -> Result<()> {
        let n_rows = cmd.n_rows;
        if n_rows == 0 {
            return Ok(());
        }
        if !cmd.gather_to_rank0
            && let Some(ref mut dp) = self.dp_scratch
        {
            dp.inv_temps.as_mut_slice()[..n_rows].copy_from_slice(&cmd.inv_temps[..n_rows]);
            dp.rng_seeds.as_mut_slice()[..n_rows].copy_from_slice(&cmd.rng_seeds[..n_rows]);
            if cmd.has_top_p {
                dp.top_ps.as_mut_slice()[..n_rows].copy_from_slice(&cmd.top_ps[..n_rows]);
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }

        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for dp_sample_emit_rows")?;
        let d = ds41::HIDDEN_SIZE;
        let lv = self.head_local_vocab;
        let s = self.stream.raw();

        // 1. Slice `dp.h_norm_global` directly when contiguous, else compact D2D into `dp.sub_out`.
        let h_norm_ptr = if let Some(base_row) = cmd.contig_base {
            // SAFETY: `base_row + n_rows <= dp.max_global_b`.
            unsafe { dp.h_norm_global.as_ptr().add(base_row * d) }
        } else {
            let row_bytes = d * std::mem::size_of::<u16>();
            for (i, &src_row) in cmd.packed_rows.iter().take(n_rows).enumerate() {
                // SAFETY: `i < n_rows <= dp.max_global_b`.
                let dst_p = unsafe { dp.sub_out.as_ptr().cast_mut().add(i * d) };
                // SAFETY: `src_row < dp.max_global_b`.
                let src_p = unsafe { dp.h_norm_global.as_ptr().add(src_row * d) };
                check_cuda(
                    // SAFETY: non-overlapping GDDR7 `dp.h_norm_global` -> `dp.sub_out` D2D copy.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            dst_p.cast::<std::ffi::c_void>(),
                            src_p.cast::<std::ffi::c_void>(),
                            row_bytes,
                            s,
                        )
                    },
                    "dp_sample_emit_compact_h_norm",
                )?;
            }
            dp.sub_out.as_ptr()
        };

        // 2. Sharded `lm_head` ONLY on `n_rows` into `dp.local_logits[0..n_rows, lv]`.
        self.record_target_lm_head_gemm_f32(
            h_norm_ptr,
            dp.local_logits.as_ptr().cast_mut(),
            n_rows,
            lv,
            &self.stream,
            "dp_sample_emit_lm_head",
        )?;

        // Deadlock guard: sync + barrier on first-seen `n_rows` cuBLASLt shape BEFORE P2P!
        let need_barrier = self
            .dp_scratch
            .as_mut()
            .is_some_and(|d| d.warmed_verify_m.insert(n_rows));
        if need_barrier {
            self.stream.sync()?;
            if let Some(ref bar) = self.ep_barrier {
                bar.wait();
            }
        }
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for dp_sample_emit_rows")?;

        // 3. Either zero-gather 8 B/row P2P sharded sampler OR chunked vocab gather to Rank 0.
        if cmd.gather_to_rank0 {
            check_cuda(
                // SAFETY: gathers `n_rows <= max_batch.min(64)` into Rank 0's `scratch.logits`.
                unsafe {
                    ffi::ds_p2p_gather_vocab_f32(
                        count_i32(self.ep_rank),
                        0,
                        dp.local_logits.as_ptr(),
                        count_i32(n_rows),
                        count_i32(self.head_vocab_offset),
                        count_i32(lv),
                        count_i32(ds41::VOCAB_SIZE),
                        s,
                    )
                },
                "dp_sample_emit_gather_vocab",
            )?;
            if self.ep_rank > 0 {
                self.stream.sync()?;
            }
        } else if cmd.has_top_p {
            check_cuda(
                // SAFETY: Wave 36B zero-gather P2P exact nucleus (`top_p < 1.0`) sampler!
                unsafe {
                    ffi::ds_p2p_sharded_sample_top_p_f32(
                        count_i32(self.ep_rank),
                        dp.local_logits.as_ptr(),
                        dp.inv_temps.as_ptr(),
                        dp.top_ps.as_ptr(),
                        dp.rng_seeds.as_ptr(),
                        dp.out_ids.as_ptr().cast_mut(),
                        count_i32(n_rows),
                        count_i32(self.head_vocab_offset),
                        count_i32(lv),
                        s,
                    )
                },
                "dp_sample_emit_sharded_sample_top_p",
            )?;
            self.stream.sync()?;
        } else {
            check_cuda(
                // SAFETY: zero-gather 8 B/row P2P exact greedy or Gumbel-Max sampler!
                unsafe {
                    ffi::ds_p2p_sharded_sample_f32(
                        count_i32(self.ep_rank),
                        dp.local_logits.as_ptr(),
                        dp.inv_temps.as_ptr(),
                        dp.rng_seeds.as_ptr(),
                        dp.out_ids.as_ptr().cast_mut(),
                        count_i32(n_rows),
                        count_i32(self.head_vocab_offset),
                        count_i32(lv),
                        s,
                    )
                },
                "dp_sample_emit_sharded_sample",
            )?;
            self.stream.sync()?;
        }
        Ok(())
    }

    /// Worker-side execution of `EpCommand::DpSampleEmitRows` on ranks `1..ep_size`.
    pub(super) fn worker_dp_sample_emit_rows(&mut self, cmd: &DpSampleEmitRowsCmd) -> Result<()> {
        self.run_dp_sample_emit_rows_chunk(cmd)
    }

    /// Worker-side execution of `EpCommand::DpForwardRealStep` on ranks `1..ep_size`.
    pub(super) fn worker_dp_forward_real_step(&mut self, cmd: &DpWorkerStepCmd) -> Result<()> {
        if !cmd.token_ids.is_empty() {
            self.scratch.d_token_ids.as_mut_slice()[..cmd.token_ids.len()]
                .copy_from_slice(&cmd.token_ids);
        }
        let kv_stage_len = if cmd.narrow_tp {
            cmd.b_global
        } else {
            cmd.local_b
        };
        if kv_stage_len > 0 {
            self.scratch.d_pos_ids.as_mut_slice()[..kv_stage_len]
                .copy_from_slice(&cmd.pos_ids[..kv_stage_len]);
            self.scratch.d_seq_slots.as_mut_slice()[..kv_stage_len]
                .copy_from_slice(&cmd.seq_slots[..kv_stage_len]);
            self.sync_d_slot_dec_min_win_pos_for_slots(&cmd.seq_slots[..kv_stage_len]);
        }
        if !cmd.inv_temps.is_empty()
            && let Some(ref mut dp) = self.dp_scratch
        {
            dp.inv_temps.as_mut_slice()[..cmd.b_global]
                .copy_from_slice(&cmd.inv_temps[..cmd.b_global]);
            dp.rng_seeds.as_mut_slice()[..cmd.b_global]
                .copy_from_slice(&cmd.rng_seeds[..cmd.b_global]);
            if cmd.has_top_p && !cmd.top_ps.is_empty() {
                dp.top_ps.as_mut_slice()[..cmd.b_global]
                    .copy_from_slice(&cmd.top_ps[..cmd.b_global]);
            }
        }
        let base_mode_tag: u8 = if cmd.encoder_only {
            3
        } else if cmd.skip_lm_head {
            2
        } else if cmd.lm_head_mode == LmHeadMode::ProgressiveMxfp8Greedy {
            4
        } else if cmd.lm_head_mode == LmHeadMode::ShardedGreedyArgmax && cmd.has_top_p {
            5
        } else if cmd.lm_head_mode == LmHeadMode::ShardedGreedyArgmax {
            1
        } else {
            0
        };
        let has_cold_uva = self.loaded_uva_experts > 0;
        if has_cold_uva && !self.pending_swaps.is_empty() {
            self.commit_completed_hot_swaps()?;
        }
        let use_dbo = cmd.use_dbo;
        let use_gc_dec = !use_dbo
            && !cmd.narrow_tp
            && dp_use_gc_decode(
                cmd.b_global,
                self.ep_size,
                cmd.skip_lm_head,
                cmd.encoder_only,
                has_cold_uva,
            );
        let mode_tag: u8 =
            dp_pack_mode_tag(base_mode_tag, cmd.ctx_bucket, cmd.narrow_tp, use_gc_dec);
        let gkey = dp_graph_key(&cmd.rank_counts, self.ep_size, mode_tag);
        if use_dbo {
            self.warm_dp_dbo_plans_synced(
                cmd.local_b,
                cmd.b_global,
                &cmd.rank_counts,
                self.ep_size,
            )?;
            self.record_dp_full_step(
                cmd.local_b,
                cmd.b_global,
                cmd.engram_row_off,
                &cmd.rank_counts,
                cmd.lm_head_mode,
                cmd.skip_lm_head,
                cmd.encoder_only,
                true,
                false,
                cmd.has_top_p,
                cmd.ctx_bucket,
                &self.gc_compute_stream,
            )?;
            self.gc_compute_stream.sync()?;
            return Ok(());
        }
        let graph_hit = !has_cold_uva
            && self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.graphs.contains_key(&gkey));
        if graph_hit {
            let launch_st = if use_gc_dec {
                &self.gc_compute_stream
            } else {
                &self.stream
            };
            self.dp_scratch.as_ref().expect("checked Some").graphs[&gkey].launch(launch_st)?;
            launch_st.sync()?;
            return Ok(());
        }
        // Pre-warm all cuBLASLt heuristics & lazy CUBINs on this idle GPU before Layer 0's P2P Ring!
        let single_owner_tp = if cmd.narrow_tp {
            None
        } else {
            dp_single_owner_tp_rank(
                cmd.b_global,
                &cmd.rank_counts,
                self.ep_size,
                self.scratch.max_batch,
                cmd.encoder_only,
                has_cold_uva,
            )
        };
        let warm_local_b = if cmd.narrow_tp || single_owner_tp.is_some() {
            cmd.b_global
        } else {
            cmd.local_b
        };
        let extra_dspark_b = if cmd.narrow_tp { cmd.local_b } else { 0 };
        let strip_limit = dp_single_wave_strip_limit(self.scratch.attn_strip_cap);
        let use_attn_ag_w = !cmd.narrow_tp
            && dp_use_attn_ag_overlap(
                cmd.b_global,
                &cmd.rank_counts,
                self.ep_size,
                cmd.skip_lm_head,
                cmd.encoder_only,
                has_cold_uva,
                strip_limit,
            );
        let attn_ag_halves = use_attn_ag_w.then(|| {
            let (_, rc0, _, rc1) = dp_split_attn_ag_counts(
                &cmd.rank_counts,
                self.ep_size,
                cmd.encoder_only,
                strip_limit,
            );
            (idx_usize(rc0[self.ep_rank]), idx_usize(rc1[self.ep_rank]))
        });
        self.warm_dp_step_plans_synced(
            warm_local_b,
            cmd.b_global,
            extra_dspark_b,
            cmd.rank_counts[0],
            attn_ag_halves,
            use_gc_dec,
        )?;
        let phase_prof_worker = {
            static WPP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *WPP.get_or_init(|| {
                std::env::var("SAGE_PHASE_PROFILE").is_ok_and(|v| v == "1" || v == "true")
            })
        };
        let engram_raw_cap_rows = engram_use_raw_mxfp8(cmd.b_global).then_some(cmd.b_global);
        if phase_prof_worker
            && !use_gc_dec
            && !cmd.encoder_only
            && !cmd.narrow_tp
            && !use_attn_ag_w
            && cmd.b_global >= 128
        {
            let eff_max_ctx = dp_eff_max_ctx(cmd.ctx_bucket, self.scratch.max_seq_len);
            let n_layers = self.layers.len();
            let mut l_evs: Vec<[CudaEvent; 9]> = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                l_evs.push([
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                ]);
            }
            let dp = self.dp_scratch.as_ref().context("dp_scratch")?;
            let d = count_i32(ds41::HIDDEN_SIZE);
            let s = self.stream.raw();
            let allow_dspark_seed = cmd.skip_lm_head
                || (cmd.local_b <= self.scratch.local_step_cap && cmd.b_global <= dp.max_global_b);
            let mut dspark_seed_inflight = false;
            for lid in 0..n_layers {
                l_evs[lid][0].record(&self.stream)?;
                if cmd.local_b > 0 {
                    let _ = self.record_layer_attn_inner(
                        lid,
                        cmd.local_b,
                        cmd.engram_row_off,
                        engram_raw_cap_rows,
                        true,
                        true,
                        eff_max_ctx,
                        &self.stream,
                        None,
                    )?;
                }
                l_evs[lid][1].record(&self.stream)?;
                let m_arr = [
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                    CudaEvent::new_timed()?,
                ];
                self.record_layer_moe_dp(
                    lid,
                    cmd.b_global,
                    &cmd.rank_counts,
                    &self.stream,
                    Some(&m_arr),
                )?;
                let [m0, m1, m2, m3, m4, m5] = m_arr;
                l_evs[lid][2] = m0;
                l_evs[lid][3] = m1;
                l_evs[lid][4] = m2;
                l_evs[lid][5] = m3;
                l_evs[lid][6] = m4;
                l_evs[lid][7] = m5;
                if cmd.local_b > 0 {
                    let is_last = lid + 1 == n_layers;
                    let seed_1strip =
                        allow_dspark_seed && super::batch_size_overlaps_dspark_seed(cmd.local_b);
                    dspark_seed_inflight |= self.record_layer_post_moe_local_dp(
                        lid,
                        cmd.local_b,
                        true,
                        seed_1strip,
                        &self.stream,
                    )?;
                    if is_last && allow_dspark_seed && !seed_1strip {
                        let h0 = cmd.local_b / 2;
                        let h1 = cmd.local_b - h0;
                        dspark_seed_inflight |= self.record_dspark_seed_overlap_aux_2strip(
                            h0,
                            h1,
                            &self.stream,
                            &self.aux_stream,
                        )?;
                    }
                }
                l_evs[lid][8].record(&self.stream)?;
            }
            if !cmd.skip_lm_head && self.head_weight.is_some() {
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_allgather_var_bf16(
                            count_i32(self.ep_rank),
                            self.scratch.h_norm.as_ptr(),
                            dp.h_norm_global.as_ptr().cast_mut(),
                            cmd.rank_counts.as_ptr(),
                            d,
                            s,
                        )
                    },
                    "worker_dp_p2p_allgather_final_norm",
                )?;
                self.record_dp_lm_head_select(
                    cmd.b_global,
                    cmd.lm_head_mode,
                    cmd.has_top_p,
                    &self.stream,
                )?;
            }
            if dspark_seed_inflight {
                self.ev_join_ffn.wait_on(&self.stream)?;
            }
            self.stream.sync()?;
            let (
                mut attn_us,
                mut ag_us,
                mut unp_us,
                mut w13_us,
                mut w2_us,
                mut rsexp_us,
                mut post_us,
            ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let mut layer_moe_us: Vec<(usize, f64)> = Vec::with_capacity(n_layers);
            for (lid, ev) in l_evs.iter().enumerate() {
                attn_us += ev[1].elapsed_us(&ev[0]).unwrap_or(0.0);
                ag_us += ev[2].elapsed_us(&ev[1]).unwrap_or(0.0);
                unp_us += ev[3].elapsed_us(&ev[2]).unwrap_or(0.0);
                let lw13 = ev[4].elapsed_us(&ev[3]).unwrap_or(0.0);
                let lw2 = ev[6].elapsed_us(&ev[4]).unwrap_or(0.0);
                w13_us += lw13;
                w2_us += lw2;
                rsexp_us += ev[7].elapsed_us(&ev[6]).unwrap_or(0.0);
                post_us += ev[8].elapsed_us(&ev[7]).unwrap_or(0.0);
                layer_moe_us.push((lid, (lw13 + lw2) / 1e3));
            }
            layer_moe_us.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top3: Vec<String> = layer_moe_us
                .iter()
                .take(3)
                .map(|(l, ms)| format!("L{l}:{ms:.2}ms"))
                .collect();
            tracing::info!(
                rank = self.ep_rank,
                b_global = cmd.b_global,
                attn_ms = format_args!("{:.2}", attn_us / 1e3),
                ag_ms = format_args!("{:.2}", ag_us / 1e3),
                unp_ms = format_args!("{:.2}", unp_us / 1e3),
                w13_ms = format_args!("{:.2}", w13_us / 1e3),
                w2_ms = format_args!("{:.2}", w2_us / 1e3),
                rs_exp_ms = format_args!("{:.2}", rsexp_us / 1e3),
                post_ms = format_args!("{:.2}", post_us / 1e3),
                top3_moe = ?top3,
                "SAGE_PHASE_PROFILE_RANK"
            );
        } else {
            let run_st = if use_gc_dec {
                &self.gc_compute_stream
            } else {
                &self.stream
            };
            self.record_dp_full_step(
                cmd.local_b,
                cmd.b_global,
                cmd.engram_row_off,
                &cmd.rank_counts,
                cmd.lm_head_mode,
                cmd.skip_lm_head,
                cmd.encoder_only,
                false,
                cmd.narrow_tp,
                cmd.has_top_p,
                cmd.ctx_bucket,
                run_st,
            )?;
            run_st.sync()?;
        }
        if has_cold_uva && !self.is_probe_mode && !self.in_warmup {
            let max_sw = if cmd.b_global <= 24 { 8 } else { 0 };
            self.step_async_hot_swap(max_sw, 2)?;
        }
        let should_capture = if has_cold_uva {
            false
        } else if let Some(ref mut dp) = self.dp_scratch {
            let hits = dp.shape_hits.entry(gkey).or_insert(0);
            *hits = hits.saturating_add(1);
            let sym = is_symmetric_counts(&cmd.rank_counts, self.ep_size);
            let large_oneshot_prefill = cmd.skip_lm_head && !cmd.encoder_only && cmd.b_global > 64;
            let min_hits = if large_oneshot_prefill {
                3
            } else if cmd.b_global <= 32 {
                1
            } else if cmd.b_global > 64 {
                4
            } else {
                2
            };
            dp.graphs.len() < DP_MAX_CACHED_GRAPHS
                && ((sym && !large_oneshot_prefill) || *hits >= min_hits)
        } else {
            false
        };
        if should_capture && has_dp_graph_vram_headroom() {
            let cap_st = if use_gc_dec {
                &self.gc_compute_stream
            } else {
                &self.stream
            };
            match CudaGraphExec::capture(cap_st, |st| {
                self.record_dp_full_step(
                    cmd.local_b,
                    cmd.b_global,
                    cmd.engram_row_off,
                    &cmd.rank_counts,
                    cmd.lm_head_mode,
                    cmd.skip_lm_head,
                    cmd.encoder_only,
                    false,
                    cmd.narrow_tp,
                    cmd.has_top_p,
                    cmd.ctx_bucket,
                    st,
                )
            }) {
                Ok(g) => {
                    if let Some(ref mut dp) = self.dp_scratch {
                        dp.graphs.insert(gkey, g);
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        ep_rank = self.ep_rank,
                        b_global = cmd.b_global,
                        ctx_bucket = cmd.ctx_bucket,
                        "Skipping worker DP CUDA Graph cache insert after capture error: {err:#}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Worker-side execution of `EpCommand::DpGatherVocabChunk` for stochastic/masked DP steps.
    pub(super) fn worker_dp_gather_vocab_chunk(
        &mut self,
        row_off: usize,
        n_rows: usize,
    ) -> Result<()> {
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated")?;
        let gemm_only = (row_off & DP_GATHER_GEMM_ONLY_FLAG) != 0;
        let slice_only = (row_off & DP_GATHER_SLICE_ONLY_FLAG) != 0;
        let raw_off = row_off & DP_GATHER_ROW_OFF_MASK;
        if !slice_only && let Some(ref head) = self.head_weight {
            // SAFETY: `raw_off + n_rows <= dp.max_global_b`.
            let h_ptr = unsafe { dp.h_norm_global.as_ptr().add(raw_off * ds41::HIDDEN_SIZE) };
            check_cuda(
                // SAFETY: computes `[n_rows, head_local_vocab]` directly into `dp.local_logits[0..n_rows]`.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        h_ptr,
                        head.as_ptr(),
                        dp.local_logits.as_ptr().cast_mut(),
                        count_i32(n_rows),
                        count_i32(self.head_local_vocab),
                        count_i32(ds41::HIDDEN_SIZE),
                        self.stream.raw(),
                    )
                },
                "worker_dp_lm_head_chunk",
            )?;
        }
        if gemm_only {
            return Ok(());
        }
        let src_logits = if slice_only {
            // SAFETY: `raw_off + n_rows <= dp.max_global_b.min(DP_LM_HEAD_CHUNK)`.
            unsafe {
                dp.local_logits
                    .as_ptr()
                    .add(raw_off * self.head_local_vocab)
            }
        } else {
            dp.local_logits.as_ptr()
        };
        check_cuda(
            // SAFETY: pushes `[n_rows, head_local_vocab]` directly into Rank 0's registered `scratch.logits`.
            unsafe {
                ffi::ds_p2p_gather_vocab_f32(
                    count_i32(self.ep_rank),
                    0,
                    src_logits,
                    count_i32(n_rows),
                    count_i32(self.head_vocab_offset),
                    count_i32(self.head_local_vocab),
                    count_i32(ds41::VOCAB_SIZE),
                    self.stream.raw(),
                )
            },
            "worker_dp_gather_vocab_chunk",
        )?;
        self.stream.sync()?;
        Ok(())
    }

    /// Broadcasts `owner_rank`'s `[k, 5120]` BF16 `h_norm` across all `ep_size` GPUs in ring-safe
    /// strips (`<= 2048` tokens/strip -> fits cleanly in `40 MiB` P2P ring `recv_buf`)!
    pub(super) fn dp_prefill_broadcast_h_norm(
        &self,
        owner_rank: usize,
        h_norm_ptr: *mut u16,
        k: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        const STRIP: usize = 2048;
        let d = ds41::HIDDEN_SIZE;
        let mut off = 0usize;
        while off < k {
            let cur = (k - off).min(STRIP);
            let mut rc = [0i32; 16];
            rc[owner_rank] = count_i32(cur);
            // SAFETY: `h_norm_ptr` has `k * d` BF16 elements on every rank (`prefill_scratch.h_norm`).
            let p = unsafe { h_norm_ptr.add(off * d) };
            check_cuda(
                unsafe {
                    ffi::ds_p2p_allgather_var_bf16(
                        count_i32(self.ep_rank),
                        p,
                        p,
                        rc.as_ptr(),
                        count_i32(d),
                        stream.raw(),
                    )
                },
                "dp_prefill_bcast_h_norm",
            )?;
            off += cur;
        }
        Ok(())
    }

    /// Reduce-scatters `(sub_out_bf16 + sub_out_f32)` across all `ep_size` GPUs back into
    /// `owner_rank`'s `dst_bf16` in ring-safe strips (`<= 2048` tokens/strip)!
    pub(super) fn dp_prefill_reducescatter_ffn(
        &self,
        owner_rank: usize,
        work_bf16: *mut u16,
        src_f32: *const f32,
        dst_bf16: *mut u16,
        k: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        const STRIP: usize = 2048;
        let d = ds41::HIDDEN_SIZE;
        let mut off = 0usize;
        while off < k {
            let cur = (k - off).min(STRIP);
            let mut rc = [0i32; 16];
            rc[owner_rank] = count_i32(cur);
            // SAFETY: all buffers hold `k * d` elements in `prefill_scratch`.
            let wb = unsafe { work_bf16.add(off * d) };
            let sf = unsafe { src_f32.add(off * d) };
            let db = unsafe { dst_bf16.add(off * d) };
            check_cuda(
                unsafe {
                    ffi::ds_p2p_reducescatter_var_add_f32_to_bf16(
                        count_i32(self.ep_rank),
                        wb,
                        sf,
                        db,
                        rc.as_ptr(),
                        count_i32(d),
                        stream.raw(),
                    )
                },
                "dp_prefill_rs_ffn",
            )?;
            off += cur;
        }
        Ok(())
    }

    /// Pre-warms every cuBLASLt `(M, N, K)` GEMM heuristic used in `forward_real_prefill_large`
    /// for all distinct strip sizes (`strip_cap`, `k % strip_cap`, `dec_k % strip_cap`) on this
    /// rank BEFORE entering Layer 0, then synchronizes all `ep_size` CPU threads on `ep_barrier`
    /// so no rank can ever trigger `cuLibraryLoadData()` while another GPU is spinning in P2P Ring!
    pub(super) fn warm_prefill_cublaslt_and_sync(
        &mut self,
        k: usize,
        dec_k: usize,
        is_owner: bool,
    ) -> Result<()> {
        if self.ep_size <= 1 || self.layers.is_empty() {
            return Ok(());
        }
        let Some(ps) = self.prefill_scratch.as_ref() else {
            return Ok(());
        };
        let strip_cap = ps.strip_m;
        let mut shapes = [0usize; 4];
        let mut n_shapes = 0usize;
        for raw in [k, dec_k] {
            if raw == 0 {
                continue;
            }
            for cand in [raw.min(strip_cap), raw % strip_cap] {
                if cand > 0 && !shapes[..n_shapes].contains(&cand) {
                    shapes[n_shapes] = cand;
                    n_shapes += 1;
                }
            }
        }
        let mut any_warmed = false;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let s = self.stream.raw();
        for &wm in &shapes[..n_shapes] {
            if self.warmed_prefill_m.contains(&(is_owner, wm)) {
                continue;
            }
            any_warmed = true;
            let sm = count_i32(wm);
            let l0 = &self.layers[0];
            // Shared expert + router gate (executed on ALL ranks).
            if let Some(nv) = l0.shared_w13.nvfp4_for_m(wm) {
                let _ = unsafe {
                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                        ps.h_norm.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        ps.ffn_gate.as_ptr().cast_mut(),
                        sm,
                        count_i32(l0.shared_w13.n),
                        count_i32(l0.shared_w13.k),
                        nv.alpha,
                        s,
                    )
                };
            } else {
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                        ps.h_norm.as_ptr(),
                        l0.shared_w13.weight.as_ptr(),
                        l0.shared_w13.scale_swizzled.as_ptr(),
                        ps.ffn_gate.as_ptr().cast_mut(),
                        sm,
                        count_i32(l0.shared_w13.n),
                        count_i32(l0.shared_w13.k),
                        s,
                    )
                };
            }
            if let Some(nv) = l0.shared_w2.nvfp4_for_m(wm) {
                let _ = unsafe {
                    ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                        ps.ffn_gate.as_ptr(),
                        sm,
                        count_i32(l0.shared_w2.k),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                };
                let _ = unsafe {
                    ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        ps.sub_out.as_ptr().cast_mut(),
                        sm,
                        count_i32(l0.shared_w2.n),
                        count_i32(l0.shared_w2.k),
                        nv.alpha,
                        s,
                    )
                };
            } else {
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        l0.shared_w2.weight.as_ptr(),
                        l0.shared_w2.scale_swizzled.as_ptr(),
                        ps.sub_out.as_ptr().cast_mut(),
                        sm,
                        count_i32(l0.shared_w2.n),
                        count_i32(l0.shared_w2.k),
                        s,
                    )
                };
            }
            let _ = unsafe {
                ffi::ds_cublaslt_bf16_gemm_f32(
                    ps.h_norm.as_ptr(),
                    l0.gate_weight.as_ptr(),
                    ps.gate_logits.as_ptr().cast_mut(),
                    sm,
                    count_i32(ds41::N_ROUTED_EXPERTS),
                    d,
                    s,
                )
            };
            if is_owner {
                // Attention + MLA + Indexer + Engram GEMMs executed on the owner rank.
                if let Some(nv) = l0.wq_a_kv.nvfp4_for_m(wm) {
                    let _ = unsafe {
                        ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                            ps.h_norm.as_ptr(),
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            ps.qr.as_ptr().cast_mut(),
                            sm,
                            count_i32(l0.wq_a_kv.n),
                            count_i32(l0.wq_a_kv.k),
                            nv.alpha,
                            s,
                        )
                    };
                } else if !l0.wq_a_kv.weight.is_empty() {
                    let _ = unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            l0.wq_a_kv.weight.as_ptr(),
                            l0.wq_a_kv.scale_swizzled.as_ptr(),
                            ps.qr.as_ptr().cast_mut(),
                            sm,
                            count_i32(l0.wq_a_kv.n),
                            count_i32(l0.wq_a_kv.k),
                            s,
                        )
                    };
                }
                let pf_wq_b_nv = l0.wq_b.nvfp4_for_m(wm);
                if let Some(nv) = pf_wq_b_nv {
                    let _ = unsafe {
                        ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                            ps.qr.as_ptr(),
                            qr_kv_stride,
                            l0.q_norm.as_ptr(),
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            ps.q_bf16_ptr(),
                            sm,
                            count_i32(l0.wq_b.n),
                            count_i32(l0.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            nv.alpha,
                            s,
                        )
                    };
                } else if !l0.wq_b.weight.is_empty() {
                    let _ = unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            l0.wq_b.weight.as_ptr(),
                            l0.wq_b.scale_swizzled.as_ptr(),
                            ps.q_bf16_ptr(),
                            sm,
                            count_i32(l0.wq_b.n),
                            count_i32(l0.wq_b.k),
                            s,
                        )
                    };
                }
                if let Some(nv) = l0.wo_a.nvfp4_for_m(wm) {
                    let _ = unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                            ps.q_bf16_ptr(),
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            ps.o_lora.as_ptr().cast_mut(),
                            sm,
                            count_i32(ds41::O_GROUPS),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                            nv.alpha,
                            s,
                        )
                    };
                } else if !l0.wo_a.weight.is_empty() {
                    let _ = unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                            l0.wo_a.weight.as_ptr(),
                            l0.wo_a.scale_swizzled.as_ptr(),
                            ps.o_lora.as_ptr().cast_mut(),
                            sm,
                            count_i32(ds41::O_GROUPS),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                            s,
                        )
                    };
                }
                if let Some(nv) = l0.wo_b.nvfp4_for_m(wm) {
                    let _ = unsafe {
                        ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                            ps.o_lora.as_ptr(),
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            ps.sub_out.as_ptr().cast_mut(),
                            sm,
                            count_i32(l0.wo_b.n),
                            count_i32(l0.wo_b.k),
                            nv.alpha,
                            s,
                        )
                    };
                } else {
                    let _ = unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            ps.o_lora.as_ptr(),
                            l0.wo_b.weight.as_ptr(),
                            l0.wo_b.scale_swizzled.as_ptr(),
                            ps.sub_out.as_ptr().cast_mut(),
                            sm,
                            count_i32(l0.wo_b.n),
                            count_i32(l0.wo_b.k),
                            s,
                        )
                    };
                }
                if let Some(eng) = self.layers.iter().find_map(|l| l.engram.as_ref()) {
                    // `eng.wkv.k` is `ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM = 6144 > HIDDEN_SIZE (5120)`;
                    // use `ps.h_hc` (`[max_m, 4 * 5120]`) which safely covers `wm * 6144` BF16 elements!
                    let _ = unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            ps.h_hc.as_ptr(),
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale_swizzled.as_ptr(),
                            ps.engram_kv_proj.as_ptr().cast_mut(),
                            sm,
                            count_i32(eng.wkv.n),
                            count_i32(eng.wkv.k),
                            s,
                        )
                    };
                }
                if let Some((comp, idx)) = self
                    .layers
                    .iter()
                    .find_map(|l| l.compressor.as_ref().zip(l.indexer.as_ref()))
                {
                    let _ = unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            ps.h_norm.as_ptr(),
                            comp.wkv.as_ptr(),
                            ps.comp_kv_f32.as_ptr().cast_mut(),
                            sm,
                            count_i32(ds41::HEAD_DIM),
                            d,
                            s,
                        )
                    };
                    if let Some(ref wk) = idx.wk {
                        let _ = unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                ps.comp_latent.as_ptr(),
                                wk.as_ptr(),
                                ps.idx_k_raw_f32.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::HEAD_DIM),
                                s,
                            )
                        };
                    }
                    let _ = unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            ps.h_norm.as_ptr(),
                            idx.weights_proj.as_ptr(),
                            ps.idx_w_f32.as_ptr().cast_mut(),
                            sm,
                            count_i32(ds41::INDEX_N_HEADS),
                            d,
                            s,
                        )
                    };
                    if pf_wq_b_nv.is_some() {
                        let _ = unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                ps.qr.as_ptr(),
                                qr_kv_stride,
                                l0.q_norm.as_ptr(),
                                idx.wq_b.weight.as_ptr(),
                                idx.wq_b.scale_swizzled.as_ptr(),
                                ps.idx_q_bf16.as_ptr().cast_mut(),
                                sm,
                                count_i32(idx.wq_b.n),
                                count_i32(idx.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        };
                    } else {
                        let _ = unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                idx.wq_b.weight.as_ptr(),
                                idx.wq_b.scale_swizzled.as_ptr(),
                                ps.idx_q_bf16.as_ptr().cast_mut(),
                                sm,
                                count_i32(idx.wq_b.n),
                                count_i32(idx.wq_b.k),
                                s,
                            )
                        };
                    }
                }
            }
            self.warmed_prefill_m.insert((is_owner, wm));
        }
        let sync_res = if any_warmed {
            self.stream.sync()
        } else {
            Ok(())
        };
        // Always synchronize all `ep_size` threads before returning (even on CUDA error!) so no
        // sibling rank can ever deadlock on `ep_barrier` if one rank hit a stream error.
        if let Some(ref bar) = self.ep_barrier {
            bar.wait();
        }
        sync_res?;
        Ok(())
    }

    /// Non-owner DP helper for `forward_real_prefill_large`: skips Attention & KV completely and
    /// participates ONLY in per-layer `h_norm` broadcast -> EP=N routed MoE + sliced shared expert
    /// -> Reduce-Scatter back to `owner_rank` (+ final-token vocab-sharded `lm_head` when `is_final`)!
    pub(super) fn dp_prefill_large_moe_helper(
        &mut self,
        owner_rank: usize,
        k: usize,
        active_layers: usize,
        dec_off: usize,
        dec_k: usize,
        is_final: bool,
    ) -> Result<()> {
        self.warm_prefill_cublaslt_and_sync(k, dec_k, false)?;
        let ps = self
            .prefill_scratch
            .as_ref()
            .context("prefill_scratch required for dp_prefill_large_moe_helper")?;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let inter = count_i32(self.expert_layout.local_inter);
        let topk = count_i32(ds41::NUM_EXPERTS_PER_TOK);
        let s = self.stream.raw();

        for lid in 0..active_layers {
            let is_last = lid + 1 == self.layers.len();
            if is_last && !is_final {
                continue;
            }
            let cur_k = if lid >= super::ENC_SWA_LAYERS && dec_k > 0 {
                dec_k
            } else {
                k
            };
            let _ = dec_off;
            let layer = &self.layers[lid];
            let n_loaded = count_i32(layer.n_routed_experts);
            let shared_inter = count_i32(layer.shared_w2.k);

            // 1. Receive `owner_rank`'s `[cur_k, 5120]` BF16 `h_norm` over 1-to-1 Ring!
            self.dp_prefill_broadcast_h_norm(
                owner_rank,
                ps.h_norm.as_ptr().cast_mut(),
                cur_k,
                &self.stream,
            )?;

            // 2. Phase 6: Shared expert on `self.stream` BEFORE Phase 7 (`gate_logits`) and
            //    Phase 8 (`q_or_shared`), strictly honoring `PrefillScratch._transient_arena` coloring!
            //    When `dp_shared_full`, the owner rank computes the full un-sliced shared expert in
            //    `prefill.rs`, so non-owner helper ranks simply zero `ps.sub_out` for exact RS sum!
            let strip_cap = ps.strip_m;
            if self.dp_shared_full {
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memset_async(
                            ps.sub_out.as_ptr().cast_mut().cast(),
                            0,
                            cur_k * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>(),
                            s,
                        )
                    },
                    "dp_pf_shared_zero_helper",
                )?;
            } else {
                let mut sh_off = 0usize;
                while sh_off < cur_k {
                    let sh_cur = (cur_k - sh_off).min(strip_cap);
                    check_cuda(
                        // SAFETY: live prefill scratch buffers sliced by `sh_off..sh_off+sh_cur`.
                        unsafe {
                            if let Some(nv) = layer.shared_w13.nvfp4_for_m(sh_cur) {
                                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                                    ps.h_norm.as_ptr().add(sh_off * ds41::HIDDEN_SIZE),
                                    nv.weight.as_ptr(),
                                    nv.scale_swizzled.as_ptr(),
                                    ps.ffn_gate.as_ptr().cast_mut(),
                                    count_i32(sh_cur),
                                    count_i32(layer.shared_w13.n),
                                    count_i32(layer.shared_w13.k),
                                    nv.alpha,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                                    ps.h_norm.as_ptr().add(sh_off * ds41::HIDDEN_SIZE),
                                    layer.shared_w13.weight.as_ptr(),
                                    layer.shared_w13.scale_swizzled.as_ptr(),
                                    ps.ffn_gate.as_ptr().cast_mut(),
                                    count_i32(sh_cur),
                                    count_i32(layer.shared_w13.n),
                                    count_i32(layer.shared_w13.k),
                                    s,
                                )
                            }
                        },
                        "dp_pf_shared_w13",
                    )?;
                    let sh_w2_nv = layer.shared_w2.nvfp4_for_m(sh_cur);
                    check_cuda(
                        unsafe {
                            if sh_w2_nv.is_some() {
                                ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                                    ps.ffn_gate.as_ptr(),
                                    count_i32(sh_cur),
                                    shared_inter,
                                    ds41::SWIGLU_LIMIT,
                                    s,
                                )
                            } else {
                                ffi::ds_swiglu_stacked_mxfp8_aux(
                                    ps.ffn_gate.as_ptr(),
                                    count_i32(sh_cur),
                                    shared_inter,
                                    ds41::SWIGLU_LIMIT,
                                    s,
                                )
                            }
                        },
                        "dp_pf_shared_swiglu",
                    )?;
                    check_cuda(
                        unsafe {
                            if let Some(nv) = sh_w2_nv {
                                ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                                    nv.weight.as_ptr(),
                                    nv.scale_swizzled.as_ptr(),
                                    ps.sub_out
                                        .as_ptr()
                                        .cast_mut()
                                        .add(sh_off * ds41::HIDDEN_SIZE),
                                    count_i32(sh_cur),
                                    count_i32(layer.shared_w2.n),
                                    count_i32(layer.shared_w2.k),
                                    nv.alpha,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                    layer.shared_w2.weight.as_ptr(),
                                    layer.shared_w2.scale_swizzled.as_ptr(),
                                    ps.sub_out
                                        .as_ptr()
                                        .cast_mut()
                                        .add(sh_off * ds41::HIDDEN_SIZE),
                                    count_i32(sh_cur),
                                    count_i32(layer.shared_w2.n),
                                    count_i32(layer.shared_w2.k),
                                    s,
                                )
                            }
                        },
                        "dp_pf_shared_w2",
                    )?;
                    sh_off += sh_cur;
                }
            }

            // 3. Phase 7 + Phase 8: router gate + top-k + EP=N SM120 FP4 Tensor Core MoE!
            let mut g_off = 0usize;
            while g_off < cur_k {
                let g_cur = (cur_k - g_off).min(strip_cap);
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            ps.h_norm.as_ptr().add(g_off * ds41::HIDDEN_SIZE),
                            layer.gate_weight.as_ptr(),
                            ps.gate_logits.as_ptr().cast_mut(),
                            count_i32(g_cur),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "dp_pf_gate",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            ps.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            ps.moe_weights
                                .as_ptr()
                                .cast_mut()
                                .add(g_off * ds41::NUM_EXPERTS_PER_TOK),
                            ps.moe_indices
                                .as_ptr()
                                .cast_mut()
                                .add(g_off * ds41::NUM_EXPERTS_PER_TOK),
                            count_i32(g_cur),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            topk,
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "dp_pf_gate_topk",
                )?;
                g_off += g_cur;
            }
            let prefill_nvf4 = if self.expert_layout.local_inter.is_multiple_of(128) {
                // SAFETY: host-side cached env lookup returning `SAGE_PREFILL_NVFP4_ACT` mode in `0..=2`.
                unsafe { ffi::ds_moe_prefill_nvfp4_act_mode() }
            } else {
                0
            };
            check_cuda(
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_forward_mode(
                        ps.h_norm.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        std::ptr::null(),
                        ps.moe_indices.as_ptr(),
                        ps.moe_weights.as_ptr(),
                        ps.moe_a_f16_ptr(),
                        std::ptr::null_mut(),
                        ps.moe_act_f16_ptr(),
                        ps.q_or_shared.as_ptr().cast_mut(),
                        ps.moe_group_ws.as_ptr().cast_mut(),
                        count_i32(cur_k),
                        topk,
                        n_loaded,
                        d,
                        inter,
                        ds41::SWIGLU_LIMIT,
                        prefill_nvf4,
                        s,
                    )
                },
                "dp_pf_moe",
            )?;

            // 4. Reduce-scatter `(ps.sub_out + ps.q_or_shared_f32)` back into `owner_rank`!
            self.dp_prefill_reducescatter_ffn(
                owner_rank,
                ps.sub_out.as_ptr().cast_mut(),
                ps.q_or_shared.as_ptr(),
                ps.sub_out.as_ptr().cast_mut(),
                cur_k,
                &self.stream,
            )?;
        }

        // Final-token vocab-sharded LM head when `is_final`!
        if is_final
            && let (Some(head), Some(local_logits)) = (&self.head_weight, &self.head_local_logits)
        {
            self.dp_prefill_broadcast_h_norm(
                owner_rank,
                ps.h_norm.as_ptr().cast_mut(),
                1,
                &self.stream,
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        ps.h_norm.as_ptr(),
                        head.as_ptr(),
                        local_logits.as_ptr().cast_mut(),
                        1,
                        count_i32(self.head_local_vocab),
                        d,
                        s,
                    )
                },
                "dp_pf_lm_head_sharded",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_p2p_gather_vocab_f32(
                        count_i32(self.ep_rank),
                        0,
                        local_logits.as_ptr(),
                        1,
                        count_i32(self.head_vocab_offset),
                        count_i32(self.head_local_vocab),
                        count_i32(ds41::VOCAB_SIZE),
                        s,
                    )
                },
                "dp_pf_lm_head_gather",
            )?;
        }
        self.stream.sync()?;
        Ok(())
    }

    /// Wave 38A: Releases a single global slot's non-owner mirror across all ranks (`0.00 ms` CPU op).
    pub(crate) fn release_narrow_mirror_for_slot(&mut self, global_slot: usize) {
        if self.ep_rank != 0 || self.narrow_max_slots == 0 {
            return;
        }
        if let Some(ms) = self.narrow_mirrors.release(global_slot) {
            self.release_narrow_mirrors_all_ranks(&[ms]);
        }
    }

    /// Wave 38A: Releases a slice of local mirror slot indices on Rank 0 and all workers (`0.00 ms` CPU op).
    pub(crate) fn release_narrow_mirrors_all_ranks(&mut self, mirror_slots: &[usize]) {
        if mirror_slots.is_empty() {
            return;
        }
        if let Some(ref mut pool) = self.ep_pool {
            let slots_vec = mirror_slots.to_vec();
            pool.dispatch(|_| super::ep_mesh::EpCommand::NarrowReleaseMirrors {
                mirror_slots: slots_vec.clone(),
            });
        }
        self.exec_narrow_release_mirrors(mirror_slots);
        if let Some(ref pool) = self.ep_pool {
            let _ = pool.wait_all();
        }
    }

    /// Wave 38A: `0.00 ms` Widen — releases all active Narrow mirror slots across all ranks
    /// with zero GPU copies and optionally resets `consolidate_streak` to `0`.
    pub(crate) fn widen_release_all_narrow_mirrors(&mut self, reset_streak: bool) {
        if reset_streak {
            self.narrow_mirrors.consolidate_streak = 0;
        }
        if !self.narrow_mirrors.has_active() {
            return;
        }
        let released = self.narrow_mirrors.clear_all();
        self.release_narrow_mirrors_all_ranks(&released);
    }

    /// Wave 38A: Local pure-CPU mirror slot release (`paged_kv[0..4].release_slot` + reset `dec_min_win_pos`).
    pub(super) fn exec_narrow_release_mirrors(&mut self, mirror_slots: &[usize]) {
        for &ms in mirror_slots {
            for pkv in &mut self.scratch.paged_kv {
                pkv.release_slot(ms);
            }
            self.set_local_slot_dec_min_win_pos(ms, 0);
        }
        self.publish_dp_free_kv_pages();
    }

    /// Wave 38A: Syncs this owner rank's stream and exports live `phys_pages` + `dec_min_win_pos`
    /// for each `(owner_local_slot, cur_pos)` being consolidated into Narrow `TP=2/4`.
    pub(super) fn export_narrow_owner_slot_meta(
        &mut self,
        slots: &[(usize, usize)],
    ) -> Result<Vec<super::ep_mesh::NarrowOwnerSlotMeta>> {
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        // Guarantee all owner GDDR7 KV writes are visible before peers read via `cudaMemcpyPeerAsync`.
        self.stream.sync()?;
        let mut out = Vec::with_capacity(slots.len());
        for &(owner_local_slot, cur_pos) in slots {
            let dec_min_win_pos = self
                .slot_dec_min_win_pos
                .get(owner_local_slot)
                .copied()
                .unwrap_or(0);
            let mut phys_pages: [Vec<u32>; 4] = std::array::from_fn(|_| Vec::new());
            for (src, pkv) in self.scratch.paged_kv.iter().enumerate().take(4) {
                let ratio = if src < 3 { 2 } else { 1 };
                let comp_len = (cur_pos / ratio).min(self.scratch.compress_max_lens[src]);
                let n_pages = comp_len.div_ceil(super::KV_PAGE_SIZE);
                let max_p = pkv.max_pages();
                ensure!(
                    owner_local_slot < self.scratch.max_batch && n_pages <= max_p,
                    "export_narrow_owner_slot_meta out of bounds: slot={owner_local_slot} n_pages={n_pages} max_p={max_p}"
                );
                let row = &pkv.page_table.as_slice()
                    [owner_local_slot * max_p..owner_local_slot * max_p + n_pages];
                let mut pages = Vec::with_capacity(n_pages);
                for (lp, &p_i32) in row.iter().enumerate() {
                    ensure!(
                        p_i32 >= 0,
                        "export_narrow_owner_slot_meta: unmapped owner page src={src} slot={owner_local_slot} lp={lp} cur_pos={cur_pos}"
                    );
                    pages.push(u32::try_from(p_i32).expect("checked non-negative"));
                }
                phys_pages[src] = pages;
            }
            out.push(super::ep_mesh::NarrowOwnerSlotMeta {
                owner_local_slot,
                dec_min_win_pos,
                phys_pages,
            });
        }
        Ok(out)
    }

    /// Wave 38A: Executes direct PCIe 5.0 P2P mirror copies (`ds_cuda_memcpy_peer`) from each
    /// item's `owner_rank` into this non-owner rank's `mirror_slot` on `self.stream`.
    pub(super) fn exec_narrow_sync_mirrors(
        &mut self,
        items: &[super::ep_mesh::NarrowMirrorSyncItem],
    ) -> Result<()> {
        let my_rank = self.ep_rank;
        let my_dev = self.device.device_id;
        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let win_ring_bytes = super::WINDOW_RING_CAP * super::WIN_KV_BYTES;
        let st_elems = super::COMP_STATE_RING * ds41::HEAD_DIM;
        let st_bytes = st_elems * std::mem::size_of::<f32>();
        let comp_page_bytes = super::KV_PAGE_SIZE * super::COMP_KV_BYTES;
        let idx_page_bytes = super::KV_PAGE_SIZE * super::INDEX_K_BYTES;
        let s = self.stream.raw();
        let mut did_any_copy = false;

        for item in items {
            if item.owner_rank == my_rank {
                continue;
            }
            let ms = item.mirror_slot;
            let owner_lslot = item.owner_local_slot;
            let owner_ptrs = self.peer_kv_ptrs[item.owner_rank];
            ensure!(
                owner_ptrs.win_kv_ptr != 0
                    && ms >= self.narrow_mirror_base
                    && ms < self.narrow_mirror_base + self.narrow_max_slots
                    && owner_lslot < max_b,
                "exec_narrow_sync_mirrors invalid peer pointers or slot (owner={} ms={ms} owner_lslot={owner_lslot})",
                item.owner_rank
            );

            // Release any stale pages previously mapped on `ms` and mirror `dec_min_win_pos`.
            for pkv in &mut self.scratch.paged_kv {
                pkv.release_slot(ms);
            }
            self.set_local_slot_dec_min_win_pos(ms, item.dec_min_win_pos);

            if item.cur_pos == 0 {
                continue;
            }
            did_any_copy = true;

            // 1. Copy `window_kv[0..40]` (only `cur_pos` rows if `< WINDOW_RING_CAP`, else full ring).
            let win_copy_bytes = if item.cur_pos < super::WINDOW_RING_CAP {
                item.cur_pos * super::WIN_KV_BYTES
            } else {
                win_ring_bytes
            };
            let src_win_base = addr_ptr::<u8>(owner_ptrs.win_kv_ptr);
            let dst_win_base = self.scratch.window_kv.as_ptr().cast_mut();
            for lid in 0..n_layers {
                let src_off = (lid * max_b + owner_lslot) * win_ring_bytes;
                let dst_off = (lid * max_b + ms) * win_ring_bytes;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "layer+slot byte offsets and P2P copy are one stream-ordered op"
                    )]
                    // SAFETY: owner and local `window_kv` are live for the full runner lifetime;
                    // owner stream was synced prior to dispatch.
                    unsafe {
                        ffi::ds_cuda_memcpy_peer(
                            dst_win_base.add(dst_off).cast(),
                            my_dev,
                            src_win_base.add(src_off).cast(),
                            owner_ptrs.dev_id,
                            win_copy_bytes,
                            s,
                        )
                    },
                    "narrow_p2p_sync_win_kv",
                )?;
            }

            // 2. Copy `comp_kv_state[0..3]` and `comp_sc_state[0..3]`.
            for src in 0..3 {
                let src_kv = addr_ptr::<u8>(owner_ptrs.comp_kv_state_ptrs[src]);
                let src_sc = addr_ptr::<u8>(owner_ptrs.comp_sc_state_ptrs[src]);
                let dst_kv = self.scratch.comp_kv_state[src].as_ptr().cast_mut();
                let dst_sc = self.scratch.comp_sc_state[src].as_ptr().cast_mut();
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "slot offsets and P2P copy of compressor kv state are one stream op"
                    )]
                    // SAFETY: live static `comp_kv_state` device buffers on owner and local rank.
                    unsafe {
                        ffi::ds_cuda_memcpy_peer(
                            dst_kv.add(ms * st_elems).cast(),
                            my_dev,
                            src_kv.add(owner_lslot * st_bytes).cast(),
                            owner_ptrs.dev_id,
                            st_bytes,
                            s,
                        )
                    },
                    "narrow_p2p_sync_comp_kv_state",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "slot offsets and P2P copy of compressor scale state are one stream op"
                    )]
                    // SAFETY: live static `comp_sc_state` device buffers on owner and local rank.
                    unsafe {
                        ffi::ds_cuda_memcpy_peer(
                            dst_sc.add(ms * st_elems).cast(),
                            my_dev,
                            src_sc.add(owner_lslot * st_bytes).cast(),
                            owner_ptrs.dev_id,
                            st_bytes,
                            s,
                        )
                    },
                    "narrow_p2p_sync_comp_sc_state",
                )?;
            }

            // 3. Allocate mirror pages and copy mapped `paged_kv[0..4]` (`compress_kv_pool` + `index_k_pool`).
            for src in 0..self.scratch.paged_kv.len().min(4) {
                let ratio = if src < 3 { 2 } else { 1 };
                let comp_len = (item.cur_pos / ratio).min(self.scratch.compress_max_lens[src]);
                let n_pages = comp_len
                    .div_ceil(super::KV_PAGE_SIZE)
                    .min(item.owner_phys_pages[src].len())
                    .min(owner_ptrs.paged_max_pages[src]);
                if n_pages == 0 {
                    continue;
                }
                for lp in 0..n_pages {
                    while !self.scratch.paged_kv[src].ensure_writable_page(
                        ms,
                        lp,
                        0,
                        &self.stream,
                    )? {
                        if !self.evict_one_prefix_snapshot() {
                            anyhow::bail!(
                                "narrow_p2p_sync: paged KV pool exhausted on rank={my_rank} src={src} ms={ms} lp={lp}"
                            );
                        }
                    }
                }
                let pkv = &self.scratch.paged_kv[src];
                let max_p = pkv.max_pages();
                let dst_row = &pkv.page_table.as_slice()[ms * max_p..ms * max_p + n_pages];
                let src_comp_base = addr_ptr::<u8>(owner_ptrs.paged_comp_ptrs[src]);
                let src_idx_base = addr_ptr::<u8>(owner_ptrs.paged_idx_ptrs[src]);
                let dst_comp_base = pkv.compress_kv_pool.as_ptr().cast_mut();
                let dst_idx_base = pkv.index_k_pool.as_ptr().cast_mut();

                let mut lp = 0usize;
                while lp < n_pages {
                    let src_p0 = id_usize(item.owner_phys_pages[src][lp]);
                    let dst_p0 = idx_usize(dst_row[lp]);
                    let is_last_partial =
                        lp + 1 == n_pages && !comp_len.is_multiple_of(super::KV_PAGE_SIZE);
                    if is_last_partial {
                        let rem = comp_len - lp * super::KV_PAGE_SIZE;
                        let c_bytes = rem * super::COMP_KV_BYTES;
                        let i_bytes = rem * super::INDEX_K_BYTES;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "page pool offsets and P2P copy are one stream-ordered op"
                            )]
                            // SAFETY: valid physical page indices inside owner and local GDDR7 pools.
                            unsafe {
                                ffi::ds_cuda_memcpy_peer(
                                    dst_comp_base.add(dst_p0 * comp_page_bytes).cast(),
                                    my_dev,
                                    src_comp_base.add(src_p0 * comp_page_bytes).cast(),
                                    owner_ptrs.dev_id,
                                    c_bytes,
                                    s,
                                )
                            },
                            "narrow_p2p_sync_paged_comp_tail",
                        )?;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "page pool offsets and P2P copy are one stream-ordered op"
                            )]
                            // SAFETY: valid physical page indices inside owner and local GDDR7 pools.
                            unsafe {
                                ffi::ds_cuda_memcpy_peer(
                                    dst_idx_base.add(dst_p0 * idx_page_bytes).cast(),
                                    my_dev,
                                    src_idx_base.add(src_p0 * idx_page_bytes).cast(),
                                    owner_ptrs.dev_id,
                                    i_bytes,
                                    s,
                                )
                            },
                            "narrow_p2p_sync_paged_idx_tail",
                        )?;
                        lp += 1;
                    } else {
                        // Coalesce contiguous full-page runs to maximize PCIe 5.0 P2P bandwidth!
                        let mut run = 1usize;
                        while lp + run < n_pages {
                            let next_partial = lp + run + 1 == n_pages
                                && !comp_len.is_multiple_of(super::KV_PAGE_SIZE);
                            if next_partial {
                                break;
                            }
                            let sp = id_usize(item.owner_phys_pages[src][lp + run]);
                            let dp_i = idx_usize(dst_row[lp + run]);
                            if sp == src_p0 + run && dp_i == dst_p0 + run {
                                run += 1;
                            } else {
                                break;
                            }
                        }
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "contiguous page run offsets and P2P copy are one stream op"
                            )]
                            // SAFETY: contiguous physical page run strictly within owner and local pools.
                            unsafe {
                                ffi::ds_cuda_memcpy_peer(
                                    dst_comp_base.add(dst_p0 * comp_page_bytes).cast(),
                                    my_dev,
                                    src_comp_base.add(src_p0 * comp_page_bytes).cast(),
                                    owner_ptrs.dev_id,
                                    run * comp_page_bytes,
                                    s,
                                )
                            },
                            "narrow_p2p_sync_paged_comp_run",
                        )?;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "contiguous page run offsets and P2P copy are one stream op"
                            )]
                            // SAFETY: contiguous physical page run strictly within owner and local pools.
                            unsafe {
                                ffi::ds_cuda_memcpy_peer(
                                    dst_idx_base.add(dst_p0 * idx_page_bytes).cast(),
                                    my_dev,
                                    src_idx_base.add(src_p0 * idx_page_bytes).cast(),
                                    owner_ptrs.dev_id,
                                    run * idx_page_bytes,
                                    s,
                                )
                            },
                            "narrow_p2p_sync_paged_idx_run",
                        )?;
                        lp += run;
                    }
                }
            }
        }
        if did_any_copy {
            self.stream.sync()?;
        }
        self.publish_dp_free_kv_pages();
        Ok(())
    }

    /// Estimates exact bytes copied per destination GPU for syncing `slots` (`(gslot, cur_pos)`).
    fn estimate_narrow_sync_bytes(&self, slots: &[(usize, usize)]) -> usize {
        let n_layers = self.layers.len();
        let comp_st_bytes =
            6 * super::COMP_STATE_RING * ds41::HEAD_DIM * std::mem::size_of::<f32>();
        let mut total = 0usize;
        for &(_gslot, cur_pos) in slots {
            if cur_pos == 0 {
                continue;
            }
            let win_b = n_layers * cur_pos.min(super::WINDOW_RING_CAP) * super::WIN_KV_BYTES;
            let mut paged_b = 0usize;
            for src in 0..self.scratch.paged_kv.len().min(4) {
                let ratio = if src < 3 { 2 } else { 1 };
                let comp_len = (cur_pos / ratio).min(self.scratch.compress_max_lens[src]);
                paged_b += comp_len * (super::COMP_KV_BYTES + super::INDEX_K_BYTES);
            }
            total = total.saturating_add(win_b + comp_st_bytes + paged_b);
        }
        total
    }

    /// Wave 38A: Synchronizes one or more slots from their owner ranks onto all non-owner ranks'
    /// allocated mirror slots via parallel `ds_cuda_memcpy_peer`.
    ///
    /// Each request tuple is `(global_slot, owner_rank, owner_local_slot, mirror_slot, cur_pos)`.
    /// Returns `Ok(true)` if all mirrors synchronized cleanly, or `Ok(false)` if any rank could
    /// not materialize the mirror (caller should release mirrors and fall back to Wide).
    pub(crate) fn sync_narrow_mirrors_from_owners(
        &mut self,
        reqs: &[(usize, usize, usize, usize, usize)],
    ) -> Result<bool> {
        if reqs.is_empty() {
            return Ok(true);
        }
        let ep_n = self.ep_size;
        let mut per_owner_reqs: Vec<Vec<(usize, usize, usize, usize)>> =
            (0..ep_n).map(|_| Vec::new()).collect();
        for &(gslot, owner_rank, owner_lslot, mirror_slot, cur_pos) in reqs {
            per_owner_reqs[owner_rank].push((gslot, owner_lslot, mirror_slot, cur_pos));
        }

        // Phase 1: Export owner page tables + `dec_min_win_pos` in parallel (syncs each owner's stream).
        let mut replies: Vec<
            Option<std::sync::Arc<parking_lot::Mutex<Vec<super::ep_mesh::NarrowOwnerSlotMeta>>>>,
        > = vec![None; ep_n];
        if let Some(ref mut pool) = self.ep_pool {
            for r in 1..ep_n {
                if !per_owner_reqs[r].is_empty() {
                    let slots: Vec<(usize, usize)> = per_owner_reqs[r]
                        .iter()
                        .map(|&(_, lslot, _, cur_pos)| (lslot, cur_pos))
                        .collect();
                    let reply = std::sync::Arc::new(parking_lot::Mutex::new(Vec::new()));
                    pool.dispatch_one(
                        r - 1,
                        super::ep_mesh::EpCommand::NarrowExportOwnerMeta {
                            slots,
                            reply: std::sync::Arc::clone(&reply),
                        },
                    );
                    replies[r] = Some(reply);
                }
            }
        }
        let mut owner0_metas = Vec::new();
        let mut export_ok = true;
        if !per_owner_reqs[0].is_empty() {
            let slots: Vec<(usize, usize)> = per_owner_reqs[0]
                .iter()
                .map(|&(_, lslot, _, cur_pos)| (lslot, cur_pos))
                .collect();
            match self.export_narrow_owner_slot_meta(&slots) {
                Ok(m) => owner0_metas = m,
                Err(e) => {
                    tracing::warn!(error = %e, "narrow_tp owner0 meta export failed; falling back to Wide");
                    export_ok = false;
                }
            }
        }
        if let Some(ref pool) = self.ep_pool {
            for r in 1..ep_n {
                if replies[r].is_some()
                    && let Err(e) = pool.wait_one(r - 1)
                {
                    tracing::warn!(owner = r, error = %e, "narrow_tp worker meta export failed; falling back to Wide");
                    export_ok = false;
                }
            }
        }
        if !export_ok {
            return Ok(false);
        }

        // Phase 2: Build lockstep `NarrowMirrorSyncItem` list and run P2P copies in parallel across all ranks.
        let mut items = Vec::with_capacity(reqs.len());
        for (i, &(gslot, owner_lslot, mirror_slot, cur_pos)) in per_owner_reqs[0].iter().enumerate()
        {
            let m = &owner0_metas[i];
            debug_assert_eq!(m.owner_local_slot, owner_lslot);
            items.push(super::ep_mesh::NarrowMirrorSyncItem {
                global_slot: gslot,
                owner_rank: 0,
                owner_local_slot: owner_lslot,
                mirror_slot,
                cur_pos,
                dec_min_win_pos: m.dec_min_win_pos,
                owner_phys_pages: m.phys_pages.clone(),
            });
        }
        for r in 1..ep_n {
            if let Some(ref rep) = replies[r] {
                let metas = rep.lock();
                for (i, &(gslot, owner_lslot, mirror_slot, cur_pos)) in
                    per_owner_reqs[r].iter().enumerate()
                {
                    let m = &metas[i];
                    debug_assert_eq!(m.owner_local_slot, owner_lslot);
                    items.push(super::ep_mesh::NarrowMirrorSyncItem {
                        global_slot: gslot,
                        owner_rank: r,
                        owner_local_slot: owner_lslot,
                        mirror_slot,
                        cur_pos,
                        dec_min_win_pos: m.dec_min_win_pos,
                        owner_phys_pages: m.phys_pages.clone(),
                    });
                }
            }
        }

        if let Some(ref mut pool) = self.ep_pool {
            pool.dispatch(|_| super::ep_mesh::EpCommand::NarrowSyncMirrors {
                items: items.clone(),
            });
        }
        let r0_res = self.exec_narrow_sync_mirrors(&items);
        let w_res = if let Some(ref pool) = self.ep_pool {
            pool.wait_all()
        } else {
            Ok(())
        };
        if let Err(e) = r0_res.and(w_res) {
            tracing::warn!(error = %e, "narrow_tp P2P mirror sync failed; releasing mirrors and falling back to Wide");
            return Ok(false);
        }

        for item in &items {
            self.narrow_mirrors
                .set_synced(item.global_slot, item.cur_pos, item.dec_min_win_pos);
        }
        Ok(true)
    }

    /// Wave 38A: Checks active `unique_slots` (`(gslot, min_pos, max_pos)`), handles fresh `pos == 0`
    /// zero-copy entry, speculative rollback reuse, `H = 4` `Wide -> Narrow` hysteresis, and
    /// `<= 150 MiB` P2P consolidation. Returns `Ok(true)` iff all active slots are mirrored & ready!
    fn prepare_narrow_tp_mirrors(
        &mut self,
        unique_slots: &[(usize, usize, usize)],
    ) -> Result<bool> {
        let mut fresh_zero: Vec<usize> = Vec::new();
        let mut stale_zero_mirrors: Vec<usize> = Vec::new();
        let mut need_sync: Vec<(usize, usize)> = Vec::new();

        for &(gslot, min_pos, _max_pos) in unique_slots {
            if min_pos == 0 {
                match self.narrow_mirrors.get(gslot) {
                    Some(e) if e.synced_pos == 0 => {}
                    Some(e) => {
                        stale_zero_mirrors.push(self.narrow_mirrors.mirror_base + e.mirror_idx);
                        if let Some(em) = self.narrow_mirrors.get_mut(gslot) {
                            em.synced_pos = 0;
                            em.dec_min_win_pos = 0;
                            em.reset_writable();
                        }
                    }
                    None => fresh_zero.push(gslot),
                }
            } else {
                let valid = self
                    .narrow_mirrors
                    .get(gslot)
                    .is_some_and(|e| min_pos <= e.synced_pos && (e.synced_pos - min_pos) <= 64);
                if !valid {
                    need_sync.push((gslot, min_pos));
                }
            }
        }

        let keep_gslots: Vec<usize> = unique_slots.iter().map(|&(g, _, _)| g).collect();

        // Fast path: every active slot is either already synced or fresh `pos == 0` (0 bytes copied!).
        if need_sync.is_empty() {
            let mut to_release = stale_zero_mirrors;
            if !fresh_zero.is_empty() {
                to_release.extend(
                    self.narrow_mirrors
                        .evict_idle_for(&keep_gslots, fresh_zero.len()),
                );
            }
            if !to_release.is_empty() {
                self.release_narrow_mirrors_all_ranks(&to_release);
            }
            for gslot in fresh_zero {
                if self.narrow_mirrors.alloc(gslot).is_none() {
                    self.widen_release_all_narrow_mirrors(false);
                    return Ok(false);
                }
            }
            self.narrow_mirrors.consolidate_streak = self
                .narrow_mirrors
                .consolidate_streak
                .max(NARROW_CONSOLIDATE_HYSTERESIS);
            return Ok(true);
        }

        // Consolidation path (`min_pos > 0` not yet mirrored): immediate for `C=1`, else `H = 4` hysteresis.
        let can_consolidate = unique_slots.len() == 1
            || self.narrow_mirrors.consolidate_streak >= NARROW_CONSOLIDATE_HYSTERESIS;
        if !can_consolidate {
            self.widen_release_all_narrow_mirrors(false);
            self.narrow_mirrors.consolidate_streak =
                self.narrow_mirrors.consolidate_streak.saturating_add(1);
            return Ok(false);
        }

        let est_bytes = self.estimate_narrow_sync_bytes(&need_sync);
        if est_bytes > NARROW_CONSOLIDATE_MAX_BYTES {
            self.widen_release_all_narrow_mirrors(false);
            self.narrow_mirrors.consolidate_streak =
                self.narrow_mirrors.consolidate_streak.saturating_add(1);
            return Ok(false);
        }

        let unmirrored_sync_cnt = need_sync
            .iter()
            .filter(|&&(g, _)| self.narrow_mirrors.get(g).is_none())
            .count();
        let needed_new = fresh_zero.len() + unmirrored_sync_cnt;
        let mut to_release = stale_zero_mirrors;
        if needed_new > 0 {
            to_release.extend(self.narrow_mirrors.evict_idle_for(&keep_gslots, needed_new));
        }
        if !to_release.is_empty() {
            self.release_narrow_mirrors_all_ranks(&to_release);
        }

        for gslot in fresh_zero {
            if self.narrow_mirrors.alloc(gslot).is_none() {
                self.widen_release_all_narrow_mirrors(false);
                return Ok(false);
            }
        }
        let mut sync_reqs = Vec::with_capacity(need_sync.len());
        for (gslot, cur_pos) in need_sync {
            let Some(ms) = self.narrow_mirrors.alloc(gslot) else {
                self.widen_release_all_narrow_mirrors(false);
                return Ok(false);
            };
            let (owner_rank, owner_lslot) = self.dp_slot_owner(gslot);
            sync_reqs.push((gslot, owner_rank, owner_lslot, ms, cur_pos));
        }

        if !self.sync_narrow_mirrors_from_owners(&sync_reqs)? {
            self.widen_release_all_narrow_mirrors(false);
            return Ok(false);
        }
        self.narrow_mirrors.consolidate_streak = self
            .narrow_mirrors
            .consolidate_streak
            .max(NARROW_CONSOLIDATE_HYSTERESIS);
        Ok(true)
    }

    /// Wave 38A / Wave 39B: Ensures compressed KV pages are writable on ALL `ep_size` ranks for a
    /// Narrow TP batch (using `owner_local_slot` on `owner_rank` and `mirror_slot` on non-owner ranks).
    ///
    /// Fast path: when every active `(pos, gslot)` is already covered by `entry.writable_r{1,2}`,
    /// returns `Ok(())` immediately with ZERO `Vec` allocations and ZERO worker RPCs!
    fn ensure_narrow_kv_pages_writable_batch(
        &mut self,
        pos_ids: &[i32],
        seq_slots: &[i32],
    ) -> Result<()> {
        self.wait_pending_prefix_save_for_slots(seq_slots)?;
        if self.scratch.paged_kv.is_empty() {
            return Ok(());
        }
        let n_pkv = self.scratch.paged_kv.len();
        let max_r2 = (0..n_pkv.min(3))
            .map(|s| self.scratch.compress_max_lens[s])
            .max()
            .unwrap_or(0);
        let max_r1 = if n_pkv > 3 {
            self.scratch.compress_max_lens[3]
        } else {
            0
        };

        let mut all_covered = true;
        for (&pos_i, &slot_i) in pos_ids.iter().zip(seq_slots.iter()) {
            if pos_i < 0 || slot_i < 0 {
                continue;
            }
            let pos = usize::try_from(pos_i).expect("checked non-negative");
            let gslot = usize::try_from(slot_i).expect("checked non-negative");
            let need_r2 = (pos + 1).is_multiple_of(2) && (pos / 2) < max_r2;
            let need_r1 = pos < max_r1;
            if !need_r2 && !need_r1 {
                continue;
            }
            if !self
                .narrow_mirrors
                .get(gslot)
                .is_some_and(|e| e.covers_pos(pos, need_r2, need_r1))
            {
                all_covered = false;
                break;
            }
        }
        if all_covered {
            return Ok(());
        }

        let ep_n = self.ep_size;
        let mut per_rank_slots: Vec<Vec<i32>> = (0..ep_n)
            .map(|_| Vec::with_capacity(seq_slots.len()))
            .collect();
        for &slot_i in seq_slots {
            if slot_i < 0 {
                for v in &mut per_rank_slots {
                    v.push(-1);
                }
                continue;
            }
            let gslot = usize::try_from(slot_i).expect("checked non-negative");
            let (owner, owner_lslot) = self.dp_slot_owner(gslot);
            for (r, v) in per_rank_slots.iter_mut().enumerate() {
                let rslot = self
                    .narrow_mirrors
                    .rank_local_slot(gslot, owner, owner_lslot, r)
                    .expect("narrow mirror must be allocated for every active slot");
                v.push(count_i32(rslot));
            }
        }
        if let Some(ref mut pool) = self.ep_pool {
            let pos_vec = pos_ids.to_vec();
            pool.dispatch(|wi| super::ep_mesh::EpCommand::KvEnsureWritableBatch {
                pos_ids: pos_vec.clone(),
                seq_slots: std::mem::take(&mut per_rank_slots[wi + 1]),
            });
        }
        let mut result = self.ensure_local_kv_pages_writable_batch(pos_ids, &per_rank_slots[0]);
        // Join every dispatched worker even if Rank 0 failed so EpChannel never desyncs.
        if let Some(ref pool) = self.ep_pool {
            result = result.and(pool.wait_all());
        }
        result?;
        for (&pos_i, &slot_i) in pos_ids.iter().zip(seq_slots.iter()) {
            if pos_i < 0 || slot_i < 0 {
                continue;
            }
            let pos = usize::try_from(pos_i).expect("checked non-negative");
            let gslot = usize::try_from(slot_i).expect("checked non-negative");
            let wrote_r2 = (pos + 1).is_multiple_of(2) && (pos / 2) < max_r2;
            let wrote_r1 = pos < max_r1;
            if let Some(entry) = self.narrow_mirrors.get_mut(gslot) {
                entry.mark_pos_writable(pos, wrote_r2, wrote_r1);
            }
        }
        Ok(())
    }

    /// Helper for [`Self::warmup_dp_c1_graphs`]: runs one dummy `b_w`-token step on `slot`
    /// starting at `pos_base` to pre-capture its Narrow-TP4 CUDA Graph.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal boot warmup helper forwarding exact step parameters to dp_forward_real_step_impl"
    )]
    fn warmup_dp_c1_step(
        &mut self,
        slot: i32,
        pos_base: usize,
        b_w: usize,
        pad: i64,
        temp: f32,
        top_p: f32,
        force_full_logits: bool,
        rng: &mut u64,
    ) -> Result<()> {
        let tids = vec![ds41::BOS_TOKEN_ID; b_w];
        let pos: Vec<i32> = (pos_base..pos_base + b_w).map(count_i32).collect();
        let slots = vec![slot; b_w];
        let hists = vec![[pad, pad, pad]; b_w];
        let temps = vec![temp; b_w];
        let top_ps = vec![top_p; b_w];
        let mut rngs = vec![*rng; b_w];
        let _ = self.dp_forward_real_step_impl(
            &tids,
            &pos,
            &slots,
            &hists,
            &temps,
            &top_ps,
            &mut rngs,
            false,
            false,
            force_full_logits,
            &[],
            None,
            None,
            || {},
        )?;
        *rng = rngs[0];
        Ok(())
    }

    /// Helper for [`Self::warmup_dp_c1_graphs`]: runs one dummy `b_w`-token single-row emit prefill
    /// step (`emit_rows = &[b_w - 1]`, `ctx_bucket = 0`, `base_mode_tag = 0`) matching `c1`'s
    /// single-pass `forward_dp_step_skip_lm_head_and_sample_rows` CUDA Graph key.
    fn warmup_dp_c1_prefill_emit_step(
        &mut self,
        slot: i32,
        b_w: usize,
        pad: i64,
        rng: &mut u64,
    ) -> Result<()> {
        let tids = vec![ds41::BOS_TOKEN_ID; b_w];
        let pos: Vec<i32> = (0..b_w).map(count_i32).collect();
        let slots = vec![slot; b_w];
        let hists = vec![[pad, pad, pad]; b_w];
        let dummy_temps = vec![0.0f32; b_w];
        let dummy_top_ps = vec![1.0f32; b_w];
        let mut dummy_rngs = vec![0u64; b_w];
        let emit_rows = [b_w - 1];
        let emit_temps = [0.6f32];
        let emit_top_ps = [0.95f32];
        let emit_seeds = [dp_splitmix64_next(rng)];
        let spec = DpEmitSampleSpec {
            emit_rows: &emit_rows,
            temps: &emit_temps,
            top_ps: &emit_top_ps,
            rng_seeds: &emit_seeds,
        };
        let _ = self.dp_forward_real_step_impl(
            &tids,
            &pos,
            &slots,
            &hists,
            &dummy_temps,
            &dummy_top_ps,
            &mut dummy_rngs,
            false,
            false,
            false,
            &[],
            None,
            Some(spec),
            || {},
        )?;
        Ok(())
    }

    /// Wave 44A / Wave 46A: Pre-captures Narrow-TP4 `C=1` CUDA Graphs (`b in {1, 6, 8}`, greedy +
    /// stochastic verify across `ctx_bucket in {0, 1, 2}` covering `pos = 0..2047`, plus ONE `b = 64`
    /// `ctx_bucket = 0` single-row emit prefill graph) at boot so single-stream `c1` prefill & decode
    /// hit zero mid-run CUDA Graph capture stalls (`SAGE_DP_C1_WARMUP=0` to disable).
    ///
    /// # Errors
    ///
    /// Propagates any CUDA allocation, mirror sync, or graph capture error.
    pub fn warmup_dp_c1_graphs(&mut self) -> Result<()> {
        if !dp_c1_warmup_enabled()
            || !self.dp_attn_enabled
            || self.ep_size < 2
            || self.loaded_uva_experts > 0
            || self.is_probe_mode
        {
            return Ok(());
        }
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let max_b = self.scratch.max_batch.min(16);
        let dp_max_global = self.dp_scratch.as_ref().map_or(0, |d| d.max_global_b);
        let narrow_cap = narrow_tp_max_b_env().min(self.scratch.max_batch);
        let dspark_max_k = crate::dspark_control::dspark_max_k_env();
        let has_dspark = self.dspark.is_some();
        let ep_n = self.ep_size;
        let max_seq_len = self.scratch.max_seq_len;

        self.in_warmup = true;
        // Pre-warm only owner 0 (the primary idle C=1 slot): cuts boot graph count 4x (60 -> 15)
        // and saves ~650 MiB of GDDR7 graph headroom while eliminating single-stream C=1 stalls.
        let warm_owners = 1usize.min(ep_n);
        let warm_res: Result<()> = (|| {
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            for owner in 0..warm_owners {
                let slot = count_i32(owner);
                // Pre-map dummy KV pages through pos=1025 on the owner rank so `prepare_narrow_tp_mirrors`
                // can cleanly sync pages 0..4 when capturing `ctx_bucket = 1` (512) and `2` (1024).
                let seed_candidates = [0usize, 1, 256, 257, 512, 513, 768, 769, 1_024, 1_025];
                let mut seed_pos = Vec::with_capacity(seed_candidates.len());
                let mut seed_slots = Vec::with_capacity(seed_candidates.len());
                for p in seed_candidates {
                    if p < max_seq_len {
                        seed_pos.push(count_i32(p));
                        seed_slots.push(slot);
                    }
                }
                if !seed_pos.is_empty() {
                    self.ensure_kv_pages_writable_batch(&seed_pos, &seed_slots)?;
                }

                // ctx_bucket = 0: ensure stochastic top-p b=1 (mode 5) + K=7 b=8 (modes 4 & 0) are warm.
                self.warmup_dp_c1_step(slot, 0, 1, pad, 0.6, 0.95, false, &mut rng)?;
                if has_dspark && dspark_max_k >= 7 && max_b >= 8 && 9 < max_seq_len {
                    self.warmup_dp_c1_step(slot, 1, 8, pad, 0.0, 1.0, false, &mut rng)?;
                    self.warmup_dp_c1_step(slot, 1, 8, pad, 0.0, 1.0, true, &mut rng)?;
                }

                // Wave 46A: Pre-warm ONE `b = 64` Narrow-TP4 `ctx_bucket = 0` single-row emit prefill
                // graph on owner 0 so `c1` single-pass prefill (`<= 64` tokens) hits an already-warm
                // cuBLASLt plan + CUDA Graph on request #1. Run twice so worker ranks (`min_hits = 2`
                // for `b_global == 64`) also capture the exact graph at boot.
                const PREFILL_WARM_B: usize = 64;
                if super::narrow_tp_env_enabled()
                    && narrow_cap >= PREFILL_WARM_B
                    && dp_max_global >= PREFILL_WARM_B
                    && PREFILL_WARM_B < max_seq_len
                {
                    for _ in 0..2 {
                        self.warmup_dp_c1_prefill_emit_step(slot, PREFILL_WARM_B, pad, &mut rng)?;
                    }
                }

                // ctx_bucket = 1 (pos 512..1023, eff=1024) & ctx_bucket = 2 (pos 1024..2047, eff=2048):
                // pre-capture b=1 (greedy + stoch top-p), b=6 (K=5), and b=8 (K=7) in greedy + verify modes.
                for pos_base in [512usize, 1_024usize] {
                    if pos_base.saturating_add(max_b) >= max_seq_len {
                        continue;
                    }
                    self.warmup_dp_c1_step(slot, pos_base, 1, pad, 0.0, 1.0, false, &mut rng)?;
                    self.warmup_dp_c1_step(slot, pos_base, 1, pad, 0.6, 0.95, false, &mut rng)?;
                    if has_dspark {
                        for b_w in [6usize, 8usize] {
                            if (b_w == 8 && dspark_max_k < 7) || max_b < b_w {
                                continue;
                            }
                            self.warmup_dp_c1_step(
                                slot, pos_base, b_w, pad, 0.0, 1.0, false, &mut rng,
                            )?;
                            self.warmup_dp_c1_step(
                                slot, pos_base, b_w, pad, 0.0, 1.0, true, &mut rng,
                            )?;
                        }
                    }
                }
                self.widen_release_all_narrow_mirrors(true);
                self.reset_slot_prefix_blocks(owner);
                self.release_idle_slot_kv_if_held(owner);
            }
            Ok(())
        })();
        self.in_warmup = false;
        self.widen_release_all_narrow_mirrors(true);
        for owner in 0..warm_owners {
            self.reset_slot_prefix_blocks(owner);
            self.release_idle_slot_kv_if_held(owner);
        }
        self.flush_pending_dspark_seed()?;
        self.stream.sync()?;
        if let Some(ref mut dsp) = self.dspark {
            dsp.window_kv.zero_async(&self.stream)?;
        }
        self.scratch.window_kv.zero_async(&self.stream)?;
        for buf in &mut self.scratch.comp_kv_state {
            buf.zero_async(&self.stream)?;
        }
        for buf in &mut self.scratch.comp_sc_state {
            buf.zero_async(&self.stream)?;
        }
        self.stream.sync()?;
        warm_res
    }
}

/// Groups a strictly ascending slice of `cold_meta` indices into maximal contiguous `(first, last)`
/// inclusive runs so `ds_moe_dp_staged_cold_range` never skips or double-executes interleaved tiles.
#[must_use]
fn group_contiguous_u_runs(sorted_u: &[usize]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut iter = sorted_u.iter().copied();
    let Some(mut start) = iter.next() else {
        return runs;
    };
    let mut prev = start;
    for u in iter {
        if u == prev + 1 {
            prev = u;
        } else {
            runs.push((start, prev));
            start = u;
            prev = u;
        }
    }
    runs.push((start, prev));
    runs
}

#[cfg(test)]
mod cold_stage_tests {
    use super::group_contiguous_u_runs;
    use crate::model::{COLD_LOOKAHEAD_K, carve_cold_stage_lookahead_slots};

    #[test]
    fn carve_cold_stage_lookahead_slots_zero_aliasing() {
        for &(raw_b, raw_pb, expect_la) in &[
            (3usize, 16usize, COLD_LOOKAHEAD_K),
            (2, 16, COLD_LOOKAHEAD_K),
            (2, 8, COLD_LOOKAHEAD_K),
            (2, 4, 0),
            (2, 2, 0),
            (2, 1, 0),
            (0, 0, 0),
        ] {
            let raw_total = raw_b * raw_pb;
            let (nb, pb, la_base, la_pb) = carve_cold_stage_lookahead_slots(raw_b, raw_pb);
            assert_eq!(
                la_pb, expect_la,
                "unexpected lookahead_per_bank for ({raw_b}, {raw_pb})"
            );
            if expect_la > 0 {
                assert!(
                    nb >= 2 && nb <= 12,
                    "normal_banks={nb} must stay inside [2, 12] for ({raw_b}, {raw_pb})"
                );
                assert!(
                    pb >= 1 && pb <= 16,
                    "normal_per_bank={pb} must stay inside [1, 16] for ({raw_b}, {raw_pb})"
                );
                assert!(
                    nb * pb <= la_base,
                    "normal slots {} must not alias lookahead_base_slot={la_base}",
                    nb * pb
                );
                assert!(
                    la_base + 2 * la_pb <= raw_total,
                    "lookahead tail {} must fit strictly inside raw_total={raw_total}",
                    la_base + 2 * la_pb
                );
            } else {
                assert_eq!(
                    (nb, pb, la_base),
                    (raw_b, raw_pb, 0),
                    "small slab ({raw_b}, {raw_pb}) must keep all slots for normal staging"
                );
            }
        }
    }

    #[test]
    fn group_contiguous_u_runs_exact_partition() {
        assert_eq!(
            group_contiguous_u_runs(&[]),
            Vec::<(usize, usize)>::new(),
            "empty input must produce zero runs"
        );
        assert_eq!(
            group_contiguous_u_runs(&[3]),
            vec![(3, 3)],
            "single element must produce one unit run"
        );
        assert_eq!(
            group_contiguous_u_runs(&[0, 1, 2, 5, 7, 8]),
            vec![(0, 2), (5, 5), (7, 8)],
            "interleaved lookahead/CPU/GPU indices must split strictly at gaps"
        );
    }

    #[test]
    fn narrow_mirror_pool_lifecycle_and_slot_disjointness() {
        use crate::model::{NARROW_MAX_SLOTS, NarrowMirrorPool};
        let real_local_cap = 64usize;
        let max_batch = real_local_cap + NARROW_MAX_SLOTS + 1;
        let dummy_slot = max_batch - 1;
        let mut pool = NarrowMirrorPool::new(real_local_cap * 4, real_local_cap, NARROW_MAX_SLOTS);
        assert!(!pool.has_active());
        assert_eq!(pool.active_count(), 0);

        // Allocate all 32 mirror slots; verify every slot stays strictly inside [64..96) and never aliases dummy_slot (96).
        let mut slots = Vec::new();
        for g in 0..NARROW_MAX_SLOTS {
            let ms = pool.alloc(g).expect("alloc within 32 cap");
            assert!(ms >= real_local_cap && ms < real_local_cap + NARROW_MAX_SLOTS);
            assert_ne!(ms, dummy_slot);
            assert_eq!(pool.mirror_slot_for(g, g % 4, g % 4), None);
            assert_eq!(pool.mirror_slot_for(g, g % 4, (g + 1) % 4), Some(ms));
            assert_eq!(pool.rank_local_slot(g, g % 4, g / 4, g % 4), Some(g / 4));
            assert_eq!(pool.rank_local_slot(g, g % 4, g / 4, (g + 1) % 4), Some(ms));
            slots.push(ms);
        }
        assert_eq!(pool.active_count(), NARROW_MAX_SLOTS);
        // 33rd distinct slot returns None until idle slots are evicted.
        assert_eq!(pool.alloc(NARROW_MAX_SLOTS), None);

        // Evict idle slots to make room for 2 new slots.
        let keep: Vec<usize> = (0..30).collect();
        let evicted = pool.evict_idle_for(&keep, 2);
        assert_eq!(evicted.len(), 2);
        assert_eq!(pool.active_count(), 30);
        let new_ms = pool.alloc(NARROW_MAX_SLOTS).expect("alloc after eviction");
        assert!(evicted.contains(&new_ms));

        // Release and clear_all conserve all 32 slots cleanly.
        assert_eq!(pool.release(NARROW_MAX_SLOTS), Some(new_ms));
        assert_eq!(pool.release(NARROW_MAX_SLOTS), None);
        let cleared = pool.clear_all();
        assert_eq!(cleared.len(), 30);
        assert!(!pool.has_active());
        assert_eq!(pool.free_list.len(), NARROW_MAX_SLOTS);
    }

    #[test]
    fn narrow_tp_pad_b_ladder_divisible_by_ep2_and_ep4() {
        use super::narrow_tp_pad_b;
        for b in 1..=16 {
            assert_eq!(narrow_tp_pad_b(b, 256), b);
        }
        for &(raw, expect) in &[
            (17, 20),
            (20, 20),
            (21, 24),
            (25, 32),
            (33, 48),
            (49, 64),
            (65, 96),
            (97, 128),
            (129, 192),
            (193, 256),
            (256, 256),
        ] {
            let p = narrow_tp_pad_b(raw, 256);
            assert_eq!(p, expect);
            assert_eq!(p % 4, 0);
            assert_eq!(p % 2, 0);
        }
    }

    #[test]
    fn narrow_tp_pad_rank_counts_no_single_owner_bloat() {
        use super::narrow_tp_pad_rank_counts;
        // C=1 copy_draft on rank 0: b=17..32 must pad strictly to narrow_tp_pad_b(b_global) (20/24/32),
        // NEVER 4x/5.6x to 96/128!
        for &(b, expect) in &[
            (17usize, 20usize),
            (20, 20),
            (21, 24),
            (24, 24),
            (25, 32),
            (32, 32),
        ] {
            let mut rc = [0i32; 16];
            rc[0] = b as i32;
            let ro = [0, b, b, b, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let (erc, ero, tb) = narrow_tp_pad_rank_counts(rc, ro, b, b, 4, 32);
            assert_eq!(tb, expect);
            assert_eq!(&erc[..4], &[expect as i32, 0, 0, 0]);
            assert_eq!(&ero[..4], &[0, expect, expect, expect]);
            assert_eq!(erc[..4].iter().sum::<i32>() as usize, tb);
        }
        // Single-owner on rank 2: b=19 -> [0, 0, 20, 0]
        let mut rc2 = [0i32; 16];
        rc2[2] = 19;
        let ro2 = [0, 0, 0, 19, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (erc2, ero2, tb2) = narrow_tp_pad_rank_counts(rc2, ro2, 19, 19, 4, 32);
        assert_eq!(tb2, 20);
        assert_eq!(&erc2[..4], &[0, 0, 20, 0]);
        assert_eq!(&ero2[..4], &[0, 0, 0, 20]);

        // Balanced C=4: [6, 6, 6, 4] (b=22 -> 24) pads symmetrically to [6, 6, 6, 6]
        let mut rcb = [0i32; 16];
        rcb[..4].copy_from_slice(&[6, 6, 6, 4]);
        let rob = [0, 6, 12, 18, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (ercb, erob, tbb) = narrow_tp_pad_rank_counts(rcb, rob, 22, 6, 4, 32);
        assert_eq!(tbb, 24);
        assert_eq!(&ercb[..4], &[6, 6, 6, 6]);
        assert_eq!(&erob[..4], &[0, 6, 12, 18]);

        // Skewed C=2: [12, 6, 0, 0] (b=18 -> 20) puts only 2 dummies on tail rank 3
        let mut rcs = [0i32; 16];
        rcs[..4].copy_from_slice(&[12, 6, 0, 0]);
        let ros = [0, 12, 18, 18, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (ercs, eros, tbs) = narrow_tp_pad_rank_counts(rcs, ros, 18, 12, 4, 32);
        assert_eq!(tbs, 20);
        assert_eq!(&ercs[..4], &[12, 6, 0, 2]);
        assert_eq!(&eros[..4], &[0, 12, 18, 18]);
    }

    #[test]
    fn narrow_mirror_entry_writable_page_fast_path() {
        use crate::model::{KV_PAGE_SIZE, NarrowMirrorPool};
        let mut pool = NarrowMirrorPool::new(16, 8, 4);
        let _ = pool.alloc(0).expect("alloc");
        let e = pool.get_mut(0).expect("entry");
        assert_eq!(e.writable_until_pos(), 0);
        assert!(!e.covers_pos(0, false, true));

        // Fresh pos=0 writes only ratio=1 (src=3), NOT ratio=2 (src=0..3).
        e.mark_pos_writable(0, false, true);
        assert!(e.covers_pos(0, false, true));
        assert!(!e.covers_pos(1, true, true)); // pos=1 still needs ratio=2 page 0!

        // pos=1 writes both ratio=2 and ratio=1 -> covers [0..256) for all sources!
        e.mark_pos_writable(1, true, true);
        assert_eq!(e.writable_until_pos(), KV_PAGE_SIZE);
        for p in 0..KV_PAGE_SIZE {
            assert!(e.covers_pos(p, (p + 1) % 2 == 0, true));
        }
        // Page boundary at 256 misses ratio=1, then extends [0..512).
        assert!(!e.covers_pos(KV_PAGE_SIZE, false, true));
        e.mark_pos_writable(KV_PAGE_SIZE, false, true);
        assert_eq!(e.writable_until_pos(), 2 * KV_PAGE_SIZE);
        assert!(e.covers_pos(2 * KV_PAGE_SIZE - 1, true, true));
        assert!(!e.covers_pos(2 * KV_PAGE_SIZE, false, true));

        // set_synced resets writable bounds so post-consolidation / post-prefill always checks once.
        pool.set_synced(0, 1000, 0);
        let e2 = pool.get_mut(0).expect("entry");
        assert_eq!(e2.writable_until_pos(), 0);
        assert!(!e2.covers_pos(1000, false, true));
        e2.mark_pos_writable(1000, false, true);
        e2.mark_pos_writable(1001, true, true);
        assert!(e2.covers_pos(1023, true, true));
        // Rollback before verified page_lo (768) safely triggers slow path!
        assert!(!e2.covers_pos(767, true, true));
    }

    #[test]
    fn wave44a_wide_sym_pad_and_narrow_multi_rank_tail_padding() {
        use super::{dp_wide_should_bucket_pad, narrow_tp_pad_rank_counts_with_sym};

        // Wide DP4 symmetric padding covers max_pad <= 128 even when b_global <= 32 & max_rank_count <= 8.
        assert!(
            !dp_wide_should_bucket_pad(0, 0, 1024, true),
            "empty batch must never bucket-pad"
        );
        assert!(
            dp_wide_should_bucket_pad(12, 6, 1024, true),
            "sym_pad=true must pad [6,6,0,0] (max_pad=6 <= 128) symmetrically"
        );
        assert!(
            !dp_wide_should_bucket_pad(12, 6, 1024, false),
            "sym_pad=false must preserve legacy b_global > 32 || max_rank_count > 8 gate"
        );
        assert!(
            dp_wide_should_bucket_pad(384, 96, 1024, true),
            "c64 local_b=96 (max_pad=96 <= 128) must pad symmetrically"
        );
        assert!(
            dp_wide_should_bucket_pad(512, 128, 1024, true),
            "c64 K=7 local_b=128 (max_pad=128 <= 128) must pad symmetrically"
        );
        assert!(
            dp_wide_should_bucket_pad(768, 192, 1024, false),
            "large batches (>128) still bucket-pad under legacy rule when sym_pad=false"
        );

        // Narrow TP4 multi-rank tail padding (`sym_pad = true`):
        // - c8 tail `[8, 8, 16, 16]` (b=48) pads symmetrically to `[16, 16, 16, 16]` (b=64).
        let mut rc6 = [0i32; 16];
        rc6[..4].copy_from_slice(&[8, 8, 16, 16]);
        let ro6 = [0, 8, 16, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (erc6, ero6, tb6) = narrow_tp_pad_rank_counts_with_sym(rc6, ro6, 48, 16, 4, 64, true);
        assert_eq!(tb6, 64, "c8 6-stream tail must reuse b=64 symmetric graph");
        assert_eq!(
            &erc6[..4],
            &[16, 16, 16, 16],
            "c8 6-stream tail counts must be symmetric"
        );
        assert_eq!(
            &ero6[..4],
            &[0, 16, 32, 48],
            "c8 6-stream tail offsets must be symmetric"
        );

        // - c8 tail `[8, 8, 8, 16]` (b=40) pads symmetrically to `[16, 16, 16, 16]` (b=64).
        let mut rc5 = [0i32; 16];
        rc5[..4].copy_from_slice(&[8, 8, 8, 16]);
        let ro5 = [0, 8, 16, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (erc5, _, tb5) = narrow_tp_pad_rank_counts_with_sym(rc5, ro5, 40, 16, 4, 64, true);
        assert_eq!(tb5, 64, "c8 5-stream tail must reuse b=64 symmetric graph");
        assert_eq!(
            &erc5[..4],
            &[16, 16, 16, 16],
            "c8 5-stream tail counts must be symmetric"
        );

        // - c8 tail `[0, 8, 8, 8]` (b=24) pads symmetrically to `[8, 8, 8, 8]` (b=32).
        let mut rc3 = [0i32; 16];
        rc3[..4].copy_from_slice(&[0, 8, 8, 8]);
        let ro3 = [0, 0, 8, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (erc3, _, tb3) = narrow_tp_pad_rank_counts_with_sym(rc3, ro3, 24, 8, 4, 64, true);
        assert_eq!(tb3, 32, "c8 3-stream tail must reuse b=32 symmetric graph");
        assert_eq!(
            &erc3[..4],
            &[8, 8, 8, 8],
            "c8 3-stream tail counts must be symmetric"
        );

        // - Single-owner C=1 copy_draft (`[17, 0, 0, 0]`) NEVER bloats even with `sym_pad = true`!
        let mut rc1 = [0i32; 16];
        rc1[0] = 17;
        let ro1 = [0, 17, 17, 17, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (erc1, _, tb1) = narrow_tp_pad_rank_counts_with_sym(rc1, ro1, 17, 17, 4, 64, true);
        assert_eq!(
            tb1, 20,
            "single-owner C=1 copy_draft must stay unbloated at b=20"
        );
        assert_eq!(
            &erc1[..4],
            &[20, 0, 0, 0],
            "single-owner C=1 must stay on owner rank only"
        );
    }

    #[test]
    fn wave46a_seven_tier_ctx_bucket_and_mode_tag_pack() {
        use super::{dp_ctx_bucket, dp_eff_max_ctx, dp_pack_mode_tag};

        for &(pos, expect_b, expect_eff) in &[
            (0i32, 0u8, 512usize),
            (511, 0, 512),
            (512, 1, 1_024),
            (1_023, 1, 1_024),
            (1_024, 2, 2_048),
            (1_163, 2, 2_048),
            (2_047, 2, 2_048),
            (2_048, 3, 8_192),
            (8_191, 3, 8_192),
            (8_192, 4, 36_864),
            (36_863, 4, 36_864),
            (36_864, 5, 135_168),
            (135_167, 5, 135_168),
            (135_168, 6, 262_144),
            (262_000, 6, 262_144),
        ] {
            let b = dp_ctx_bucket(pos);
            assert_eq!(b, expect_b, "dp_ctx_bucket({pos}) mismatch");
            assert_eq!(
                dp_eff_max_ctx(b, 262_144),
                expect_eff,
                "dp_eff_max_ctx({b}, 262144) mismatch"
            );
            assert_eq!(
                dp_eff_max_ctx(b, 1_024),
                expect_eff.min(1_024),
                "dp_eff_max_ctx({b}, 1024) must clamp to max_seq_len"
            );
        }

        // All 6 base modes x 7 ctx buckets x 2 narrow_tp x 2 gc_dec = 168 unique tags fit in u8!
        let mut seen = std::collections::HashSet::new();
        for base in 0u8..=5 {
            for ctx in 0u8..=6 {
                for narrow in [false, true] {
                    for gc in [false, true] {
                        let tag = dp_pack_mode_tag(base, ctx, narrow, gc);
                        assert!(
                            seen.insert(tag),
                            "mode_tag collision for base={base} ctx={ctx} narrow={narrow} gc={gc}"
                        );
                    }
                }
            }
        }
        assert_eq!(
            seen.len(),
            6 * 7 * 2 * 2,
            "all 168 (base, ctx_bucket, narrow_tp, gc_dec) combinations must map to distinct tags"
        );
    }
}
