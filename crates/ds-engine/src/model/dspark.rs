use std::time::Instant;

use crate::metrics::{FlightPhase, FlightSubop};
use crate::nums::{count_i32, id_usize, idx_usize, size_f32, total_u64};

use super::{
    COMP_KV_BYTES, Context, CudaGraphExec, CudaStream, DSPARK_MAX_BATCH_STREAMS, DsparkBatchItem,
    DsparkState, FlightGuard, Gb300ModelRunner, Result, WIN_KV_BYTES, WINDOW_RING_CAP, bail,
    check_cuda, ds41, ensure, ffi, next_uniform_f32,
};

/// Per-stream draft tokens (`[u32; DSPARK_MAX_K]`) and raw confidence rates (`[f32; DSPARK_MAX_K]`)
/// returned by `dspark_draft_batch`.
pub(super) type DsparkBatchDraftOutput = (
    Vec<[u32; crate::dspark_control::DSPARK_MAX_K]>,
    Vec<[f32; crate::dspark_control::DSPARK_MAX_K]>,
);

/// Wave 58C + Wave 60A: Coarse symmetric per-rank stream buckets for DP-Attention `DSpark` batch
/// drafting (`1..=8` exact, coarse ladder `12..=1024` streams/rank -> covers `C = 4,096 -> 1`
/// retirement tail including single-pass `C = 4,096, block = 1` at `1,024` streams/rank!).
const DP_DRAFT_STREAM_BUCKETS: [usize; 22] = [
    1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024,
];

#[inline]
fn dp_pad_draft_streams(raw_local_streams: usize, cap: usize) -> usize {
    let s = raw_local_streams.min(cap);
    if s <= 8 {
        return s;
    }
    for &b in &DP_DRAFT_STREAM_BUCKETS[8..] {
        if s <= b {
            return b.min(cap);
        }
    }
    cap
}

/// Maps a requested `DSpark` draft depth (`1..=11`) onto its compact graphed block size
/// (`5`, `7`, `9`, or `11`).
#[inline]
pub(super) const fn dspark_block_for_k(draft_k: usize) -> usize {
    if draft_k > 9 {
        11
    } else if draft_k > 7 {
        9
    } else if draft_k > 5 {
        7
    } else {
        ds41::DSPARK_BLOCK_SIZE
    }
}

/// Encodes a `DSpark` block size (`1`, `3`, `5`, `7`, `9`, or `11`) into bits `4..=5` of the `u8`
/// DP graph tag (`0x00`, `0x10`, `0x20`, `0x30`), keeping every valid
/// `(k_steps in 1..=11, block >= k_steps, has_top_p, is_prob)` combination collision-free:
/// - `k_steps in 1..=3` pairs only with `block in {1 (0x20), 3 (0x10), 5 (0x00)}` (all distinct!),
/// - `k_steps in 4..=5` pairs only with `block = 5 (0x00)`,
/// - `k_steps in 6..=7` pairs only with `block = 7 (0x10)`,
/// - `k_steps in 8..=9` pairs only with `block = 9 (0x20)`,
/// - `k_steps in 10..=11` pairs only with `block = 11 (0x30)`.
#[inline]
pub(super) const fn dspark_block_tag_bits(block: usize) -> u8 {
    match block {
        1 => 0x20,
        3 => 0x10,
        5 => 0x00,
        7 => 0x10,
        9 => 0x20,
        _ => 0x30,
    }
}

/// Whether Wave 32C Top-256 fused DSpark Markov argmax is enabled (`SAGE_DSPARK_TOPK_MARKOV`, default ON).
#[inline]
fn dspark_use_topk_markov() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DSPARK_TOPK_MARKOV").map_or(true, |v| v != "0" && v != "false")
    })
}

/// Whether Wave 43B-2 TP-sharded single-owner DSpark attention (`wq_b` + `wo_a` + `wo_b` across all
/// `ep_size` GPUs with replicated `h_hc` / `h_norm` and zero AG/RS) is enabled
/// (`SAGE_C1_TP_DSPARK`, default ON).
#[inline]
fn dspark_tp_attn_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_C1_TP_DSPARK")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Maximum DSpark draft `lm_head` row count eligible for SM120 MXFP4 (`83 MiB`, 4.0x smaller
/// than BF16; `SAGE_DSPARK_MXFP4_MAX_M`, default `64` covering `c1` `m=5/7` and `c8` `m=56`).
#[inline]
fn dspark_mxfp4_lm_head_max_m() -> usize {
    static MAX_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_M.get_or_init(|| {
        std::env::var("SAGE_DSPARK_MXFP4_MAX_M")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(64, |v| v.min(64))
    })
}

/// Whether Wave 43B-2 MXFP8 DSpark draft `lm_head` (reusing `self.progressive_lm_head` for
/// `rows <= PROGRESSIVE_LM_HEAD_MAX_M` to halve HBM weight reads from 331 MB to 165 MB/GPU) is enabled
/// (`SAGE_DSPARK_MXFP8_HEAD`, default ON).
#[inline]
fn dspark_use_mxfp8_lm_head() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DSPARK_MXFP8_HEAD")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Wave 66A: Post-Layer-2 `h_norm` compaction (`block -> n_steps = k_steps.min(block)`)
/// before Final-Norm PCIe All-Gather + sharded `lm_head` + Markov (`SAGE_DSPARK_COMPACT_HEAD`,
/// default ON; set `=0` or `=false` to keep full `block` rows through `lm_head`).
#[inline]
pub(super) fn dspark_compact_head_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DSPARK_COMPACT_HEAD")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Wave 66A: Effective post-Layer-2 row stride per stream entering Final-Norm All-Gather,
/// sharded `lm_head`, Markov sampling, and `dp_prob_draft_h_final` persistence.
///
/// All 3 MTP layers always run at full `block` (preserving the exact 5-token bidirectional
/// attention mask -> 0.0% acceptance drop), then compact `[local_nb, block, 5120]` ->
/// `[local_nb, head_stride, 5120]` when `n_steps < block`.
#[inline]
pub(super) fn dspark_dp_head_stride(block: usize, k_steps: usize) -> usize {
    let n_steps = k_steps.min(block).max(1);
    if dspark_compact_head_enabled() && n_steps < block {
        n_steps
    } else {
        block.max(1)
    }
}

/// Wave 66A: Route `DSpark-5` MTP MoE (`3` layers, `E = 128`, `topk = 3`) through Outlier-16 W4A4
/// (`2,976 B/tok` AG + `M_TILE=128` W13 & W2 colslice; `SAGE_DSPARK_OUTLIER16_W4A4`, default ON
/// whenever `SAGE_MOE_OUTLIER16_W4A4=1` or `SAGE_MOE_OUTLIER16_HYBRID_W2=1`, opt-out `=0`).
#[inline]
pub(super) fn dspark_outlier16_w4a4_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(
        || match std::env::var("SAGE_DSPARK_OUTLIER16_W4A4").ok().as_deref() {
            Some(v) if v == "0" || v.eq_ignore_ascii_case("false") => false,
            Some(v) if v == "1" || v.eq_ignore_ascii_case("true") => true,
            _ => {
                super::dp_attn::moe_outlier16_w4a4_enabled()
                    || super::dp_attn::moe_outlier16_hybrid_w2_enabled()
            }
        },
    )
}

/// Whether fused P2P `AllReduce` + Masked `TopK`-Sum + HC-Post + `RMSNorm` is enabled for `DSpark` `MoE`
/// (`SAGE_FUSED_AR_NORM=1|true|both|2|moe`, default OFF — proven faster on `c1`/`ctx128k` draft_ms).
#[inline]
fn dspark_fused_ar_norm_moe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("SAGE_FUSED_AR_NORM").ok().as_deref(),
            Some(v)
                if v == "1"
                    || v == "2"
                    || v.eq_ignore_ascii_case("true")
                    || v.eq_ignore_ascii_case("both")
                    || v.eq_ignore_ascii_case("moe")
        )
    })
}

/// Device/UVA buffer pointers shared by `record_dspark_single_owner_tp_layers` across both
/// `record_dspark_draft_inner` (single-stream `scratch`) and `record_dspark_draft_batch_dp`
/// (`nb_global == 1` `batch_scratch`).
#[derive(Debug)]
struct DsparkTpBufs {
    h_a: *mut u16,
    h_b: *mut u16,
    pm_a: *mut f32,
    pm_b: *mut f32,
    init_pre: *const f32,
    h_norm: *mut u16,
    qr: *mut u16,
    q: *mut u16,
    o_lora: *mut u16,
    sub_out: *mut u16,
    post_mix: *mut f32,
    comb_mix: *mut f32,
    draft_tids: *const u32,
    draft_pos: *const i32,
    draft_slots: *const i32,
    start_pos: *const i32,
    is_batch_topk: bool,
}

/// Which Markov sampling kernel the recorded DSpark-5 draft graph launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsparkDraftMath {
    /// Greody argmax over the Markov-augmented draft logits.
    Greedy,
    /// Exact probabilistic sampling from the Markov-augmented draft logits.
    Probabilistic,
}

impl DsparkDraftMath {
    /// Reports whether the draft graph samples instead of taking the argmax.
    #[inline]
    fn samples(self) -> bool {
        matches!(self, Self::Probabilistic)
    }
}

impl DsparkState {}

impl Gb300ModelRunner {
    /// Borrows the loaded DSpark-5 state.
    ///
    /// Every caller returns early (or reports a load failure) when `self.dspark` is `None`, so this
    /// is the one place the option is unwrapped instead of 17 separate call sites.
    #[expect(
        clippy::unwrap_used,
        reason = "all callers return early when `self.dspark` is `None`; the accessor is the single documented unwrap"
    )]
    #[inline]
    fn dspark(&self) -> &DsparkState {
        self.dspark.as_ref().unwrap()
    }

    /// Borrows the loaded DSpark-5 state mutably (same contract as `dspark`).
    #[expect(
        clippy::unwrap_used,
        reason = "all callers return early when `self.dspark` is `None`; the accessor is the single documented unwrap"
    )]
    #[inline]
    fn dspark_mut(&mut self) -> &mut DsparkState {
        self.dspark.as_mut().unwrap()
    }

    /// Seed `DSpark` MTP sliding-window KV caches for `n_tokens` accepted backbone positions.
    ///
    /// # Errors
    ///
    /// Returns the CUDA launch/sync error of the seeding graph (or of the capture on first use).
    pub fn dspark_seed_kv(&mut self, seq_slot: i32, start_pos: i32, n_tokens: usize) -> Result<()> {
        if self.dspark.is_none() || n_tokens == 0 {
            return Ok(());
        }
        // Drain any prior async `dspark_seed_kv` launch before overwriting UVA `d_seed_{pos,slots}`.
        self.flush_pending_dspark_seed()?;
        let seq_slot = if self.dp_attn_enabled && self.ep_rank == 0 {
            let slot_u = usize::try_from(seq_slot).unwrap_or(0);
            let (owner, local_slot) = self.dp_slot_owner(slot_u);
            if owner > 0 {
                if let Some(ref mut pool) = self.ep_pool {
                    pool.run_one_sync(
                        owner - 1,
                        super::ep_mesh::EpCommand::DsparkSeedKv {
                            seq_slot: count_i32(local_slot),
                            start_pos,
                            n_tokens,
                        },
                    )?;
                }
                return Ok(());
            }
            count_i32(local_slot)
        } else {
            seq_slot
        };
        if let Ok(slot_u) = usize::try_from(seq_slot) {
            self.wait_pending_prefix_save_for_slot(slot_u)?;
        }
        {
            let dsp = self.dspark_mut();
            let pos_sl = dsp.d_seed_pos.as_mut_slice();
            let slot_sl = dsp.d_seed_slots.as_mut_slice();
            for i in 0..n_tokens {
                pos_sl[i] = start_pos + count_i32(i);
                slot_sl[i] = seq_slot;
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        if !self.dp_attn_enabled
            && let Some(ref mut pool) = self.ep_pool
        {
            pool.dispatch(|_| super::ep_mesh::EpCommand::DsparkSeedKv {
                seq_slot,
                start_pos,
                n_tokens,
            });
        }
        let has_graph = self.dspark().seed_graphs.contains_key(&n_tokens);
        if has_graph {
            self.dspark().seed_graphs[&n_tokens].launch(&self.stream)?;
            self.dspark_seed_state = super::AsyncDsparkSeedState::InFlight;
        } else {
            self.record_dspark_seed(n_tokens, &self.stream)?;
            self.stream.sync()?;
            let graph =
                CudaGraphExec::capture(&self.stream, |st| self.record_dspark_seed(n_tokens, st))?;
            self.dspark_mut().seed_graphs.insert(n_tokens, graph);
        }
        if !self.dp_attn_enabled
            && let Some(ref pool) = self.ep_pool
        {
            pool.wait_all()?;
        }
        Ok(())
    }

    /// Whether single-owner TP-sharded DSpark attention is eligible for `b` draft tokens.
    #[inline]
    fn can_use_dspark_single_owner_tp(&self, b: usize) -> bool {
        dspark_tp_attn_enabled()
            && self.ep_size > 1
            && self.ep_size <= 16
            && b > 0
            && b <= 16
            && b <= self.scratch.max_batch
            && ds41::HIDDEN_SIZE == 5120
            && ds41::O_GROUPS == 8
            && ds41::O_LORA_RANK == 1024
            && ds41::NUM_ATTENTION_HEADS == 64
            && ds41::HEAD_DIM == 512
    }

    /// Launches the DSpark draft `lm_head` GEMM (`[rows, HIDDEN_SIZE] -> [rows, n_vocab]` FP32),
    /// preferring:
    /// 1. Opt-in greedy MXFP4 (`SAGE_DSPARK_MXFP4_HEAD=1`, `rows <= 64`, `!is_prob`),
    /// 2. Wave 43B-2 / 57B MXFP8 (`SAGE_DSPARK_MXFP8_HEAD`, default ON, reusing `self.progressive_lm_head`
    ///    for `rows <= PROGRESSIVE_LM_HEAD_MAX_M` (1024) via `ds_cublaslt_mxfp8_gemm_bf16` + `ds_bf16_to_f32`),
    /// 3. Exact BF16 -> FP32 `cuBLASLt` GEMM fallback.
    ///
    /// Shared by BOTH `record_dspark_draft_batch_dp` AND `run_dp_sharded_reject_verify_chunk`
    /// recompute so `q_draft(x) == q_verify(x)` bit-for-bit while halving `lm_head` bandwidth!
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the exact GEMM operands (input, weight, output, shape, stochastic flag, stream)"
    )]
    pub(super) fn record_dspark_lm_head_gemm(
        &self,
        in_bf16: *const u16,
        head_bf16: *const u16,
        dst_f32: *mut f32,
        rows: usize,
        n_vocab: usize,
        is_prob: bool,
        tag_prefix: &str,
        stream: &CudaStream,
    ) -> Result<()> {
        let _ = self.record_dspark_lm_head_gemm_ex(
            in_bf16, head_bf16, dst_f32, rows, n_vocab, is_prob, false, tag_prefix, stream,
        )?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors record_dspark_lm_head_gemm with skip_f32_cast flag for fused BF16 Markov TopK"
    )]
    fn record_dspark_lm_head_gemm_ex(
        &self,
        in_bf16: *const u16,
        head_bf16: *const u16,
        dst_f32: *mut f32,
        rows: usize,
        n_vocab: usize,
        is_prob: bool,
        skip_f32_cast: bool,
        tag_prefix: &str,
        stream: &CudaStream,
    ) -> Result<Option<*const u16>> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();
        let dsp = self.dspark();
        if !is_prob
            && rows <= dspark_mxfp4_lm_head_max_m()
            && n_vocab.is_multiple_of(32)
            && ds41::HIDDEN_SIZE.is_multiple_of(128)
            && let (Some(w_mxfp4), Some(w_sf)) = (&dsp.dspark_lm_head_mxfp4, &dsp.dspark_lm_head_sf)
        {
            check_cuda(
                // SAFETY: greedy-only MXFP4 draft `lm_head` (`rows <= 64, n_vocab % 32 == 0, k % 128 == 0`);
                // backbone verification guarantees 100% lossless exactness.
                unsafe {
                    ffi::ds_sm120_mxfp4_smallm_gemm_f32(
                        in_bf16,
                        w_mxfp4.as_ptr(),
                        w_sf.as_ptr(),
                        dst_f32,
                        count_i32(rows),
                        count_i32(n_vocab),
                        d,
                        s,
                    )
                },
                tag_prefix,
            )?;
            Ok(None)
        } else if dspark_use_mxfp8_lm_head()
            && rows <= super::PROGRESSIVE_LM_HEAD_MAX_M
            && n_vocab.is_multiple_of(8)
            && let Some(ref prog) = self.progressive_lm_head
            && prog.ws_coarse_bf16.len() >= rows * n_vocab
            && prog.w_mxfp8.len() >= n_vocab * ds41::HIDDEN_SIZE
        {
            check_cuda(
                // SAFETY: `prog.w_mxfp8` and `prog.w_scale_swizzled` are packed in exact SM120/cuBLASLt
                // MXFP8 layout for `[n_vocab, HIDDEN_SIZE]`, and `prog.ws_coarse_bf16` holds `>= rows * n_vocab`.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        in_bf16,
                        prog.w_mxfp8.as_ptr(),
                        prog.w_scale_swizzled.as_ptr(),
                        prog.ws_coarse_bf16.as_ptr().cast_mut(),
                        count_i32(rows),
                        count_i32(n_vocab),
                        d,
                        s,
                    )
                },
                tag_prefix,
            )?;
            if skip_f32_cast {
                return Ok(Some(prog.ws_coarse_bf16.as_ptr()));
            }
            check_cuda(
                // SAFETY: casts `[rows, n_vocab]` BF16 coarse logits in `ws_coarse_bf16` to FP32 `dst_f32`.
                unsafe {
                    ffi::ds_bf16_to_f32(
                        prog.ws_coarse_bf16.as_ptr(),
                        dst_f32,
                        count_i32(rows * n_vocab),
                        s,
                    )
                },
                tag_prefix,
            )?;
            Ok(None)
        } else {
            check_cuda(
                // SAFETY: exact BF16 -> FP32 `lm_head` GEMM over live buffers sized for `[rows, n_vocab]`.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        in_bf16,
                        head_bf16,
                        dst_f32,
                        count_i32(rows),
                        count_i32(n_vocab),
                        d,
                        s,
                    )
                },
                tag_prefix,
            )?;
            Ok(None)
        }
    }

    /// Wave 43B-2: Single-owner TP-sharded 3-layer DSpark MTP execution (`C = 1`, `b <= 16`).
    ///
    /// Keeps `dsp.window_kv` strictly owner-only (100% coherent with every DP KV seed/restore path),
    /// while ALL `ep_size` GPUs execute `wq_b` (`64 / N` heads), `wo_a` (`8 / N` groups), `wo_b`
    /// (`8192 / N` K-slice), shared expert, and routed MoE in parallel with replicated `(h_a, pm_a, h_norm)` —
    /// eliminating all 3 `ag_h_norm`, all 3 `rs_ffn`, `ag_final_norm`, and owner confidence P2P gathers!
    #[expect(
        clippy::too_many_lines,
        reason = "one linear stream-ordered 3-layer TP-sharded DSpark MTP forward matching cross-rank P2P lockstep"
    )]
    fn record_dspark_single_owner_tp_layers(
        &self,
        owner_rank: usize,
        b: usize,
        bufs: &DsparkTpBufs,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch for tp dspark")?;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let aux = self.aux_stream.raw();
        let is_owner = self.ep_rank == owner_rank;
        let tp_wqb = super::dp_attn::dp_use_single_owner_tp_wqb();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();
        let group_in_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS;

        // Precompute rotated balanced partitions so `owner_rank` ALWAYS maps to offset 0 (zero local copy!).
        let mut g_starts = [0i32; 16];
        let mut g_counts = [0i32; 16];
        let mut h_starts = [0i32; 16];
        let mut h_counts = [0i32; 16];
        for r in 0..self.ep_size.min(16) {
            let (gs, gc) =
                super::dp_attn::dp_rotated_slice(ds41::O_GROUPS, self.ep_size, r, owner_rank);
            let (hs, hc_n) = super::dp_attn::dp_rotated_slice(
                ds41::NUM_ATTENTION_HEADS,
                self.ep_size,
                r,
                owner_rank,
            );
            g_starts[r] = count_i32(gs);
            g_counts[r] = count_i32(gc);
            h_starts[r] = count_i32(hs);
            h_counts[r] = count_i32(hc_n);
        }
        let (my_g_start, my_g_count) = super::dp_attn::dp_rotated_slice(
            ds41::O_GROUPS,
            self.ep_size,
            self.ep_rank,
            owner_rank,
        );
        let (my_h_start, my_h_count) = super::dp_attn::dp_rotated_slice(
            ds41::NUM_ATTENTION_HEADS,
            self.ep_size,
            self.ep_rank,
            owner_rank,
        );

        // 0. Replicated embed + init pre_mix on ALL ranks (`draft_tids` & `embed_weight` are identical).
        check_cuda(
            // SAFETY: live device buffers sized for `b <= 16`.
            unsafe {
                ffi::ds_cuda_memcpy_d2d(
                    bufs.pm_a.cast(),
                    bufs.init_pre.cast(),
                    b * ds41::HC_MULT * 4,
                    s,
                )
            },
            "tp_dspark_init_pre_mix",
        )?;
        if let Some(ref embed) = self.embed_weight {
            check_cuda(
                // SAFETY: `draft_tids` holds all `b` replicated draft token IDs on every rank.
                unsafe {
                    ffi::ds_embed_expand_hc_bf16(
                        bufs.draft_tids,
                        embed.as_ptr(),
                        bufs.h_a,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "tp_dspark_embed_expand",
            )?;
        }
        if is_owner {
            if bufs.is_batch_topk {
                check_cuda(
                    // SAFETY: owner builds sliding-window + self top-k indices for `nb = 1, block = b`.
                    unsafe {
                        ffi::ds_build_dspark_topk_idxs_batch(
                            bufs.start_pos,
                            dsp.d_topk_idxs.as_ptr().cast_mut(),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(b),
                            1,
                            s,
                        )
                    },
                    "tp_dspark_topk_idxs_batch",
                )?;
            } else {
                check_cuda(
                    // SAFETY: owner builds sliding-window + self top-k indices for `b` draft positions.
                    unsafe {
                        ffi::ds_build_dspark_topk_idxs(
                            bufs.start_pos,
                            dsp.d_topk_idxs.as_ptr().cast_mut(),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(b),
                            s,
                        )
                    },
                    "tp_dspark_topk_idxs",
                )?;
            }
        }
        if is_owner || tp_wqb {
            check_cuda(
                // SAFETY: writes `h_norm` + prequant `act_fp8/act_sf` for `mtp.0` `wq_a_kv`/`wq_a`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                        bufs.h_a,
                        bufs.pm_a,
                        dsp.layers[0].attn_norm.as_ptr(),
                        bufs.h_norm,
                        count_i32(b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "tp_dspark_l0_pre_attn_norm",
            )?;
        }

        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * WIN_KV_BYTES;
            let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

            if is_owner {
                check_cuda(
                    // SAFETY: owner computes full `[b, 1792]` (`wq_a + wkv`) from prequant `act_fp8/sf`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            layer.wq_a_kv.weight.as_ptr(),
                            layer.wq_a_kv.scale_swizzled.as_ptr(),
                            bufs.qr,
                            count_i32(b),
                            count_i32(layer.wq_a_kv.n),
                            count_i32(layer.wq_a_kv.k),
                            s,
                        )
                    },
                    "tp_dspark_owner_wq_a_kv",
                )?;
                self.ev_fork_attn.record(stream)?;
                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                // SAFETY: `qr` holds `[b, Q_LORA_RANK + HEAD_DIM]` rows, so `+ Q_LORA_RANK` stays in bounds.
                let qr_kv_ptr = unsafe { bufs.qr.add(ds41::Q_LORA_RANK) };
                check_cuda(
                    // SAFETY: owner populates `dsp.self_kv` (`[b, 288]`) on `aux_stream`.
                    unsafe {
                        ffi::ds_kv_norm_rope_write_strided_fp4(
                            qr_kv_ptr,
                            qr_kv_stride,
                            layer.kv_norm.as_ptr(),
                            rope_ptr,
                            bufs.draft_pos,
                            dsp.self_kv.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            ds41::RMS_NORM_EPS,
                            aux,
                        )
                    },
                    "tp_dspark_owner_self_kv_aux",
                )?;
                self.ev_join_kv.record(&self.aux_stream)?;

                if tp_wqb {
                    let my_n_len = my_h_count * ds41::HEAD_DIM;
                    check_cuda(
                        // SAFETY: owner maps to `my_h_start == 0` -> writes directly into `q` with `c_ld = 32768`.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided_out(
                                bufs.qr,
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale_swizzled.as_ptr(),
                                bufs.q,
                                count_i32(b),
                                count_i32(my_n_len),
                                count_i32(layer.wq_b.k),
                                count_i32(layer.wq_b.n),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_dspark_owner_q_norm_wq_b_slice",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: full `[b, 32768]` `q_norm + wq_b` on owner when `SAGE_C1_TP_WQB=0`.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                bufs.qr,
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale_swizzled.as_ptr(),
                                bufs.q,
                                count_i32(b),
                                count_i32(layer.wq_b.n),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_dspark_owner_q_norm_wq_b",
                    )?;
                }
                self.ev_join_kv.wait_on(stream)?;
                if tp_wqb {
                    check_cuda(
                        // SAFETY: owner unpacks peer ranks' TP-sliced `wq_b` outputs into `bufs.q`.
                        unsafe {
                            ffi::ds_p2p_gather_q_bf16(
                                count_i32(self.ep_rank),
                                count_i32(owner_rank),
                                std::ptr::null(),
                                bufs.q,
                                h_starts.as_ptr(),
                                h_counts.as_ptr(),
                                count_i32(b),
                                count_i32(ds41::NUM_ATTENTION_HEADS),
                                count_i32(ds41::HEAD_DIM),
                                s,
                            )
                        },
                        "tp_dspark_owner_gather_q_bf16",
                    )?;
                }
                self.ev_fork_shared.record(stream)?;
                self.ev_fork_shared.wait_on(&self.aux_stream)?;
                // SAFETY: `win_off` selects MTP layer `m_lid` inside `dsp.window_kv`.
                let window_kv_ptr = unsafe { dsp.window_kv.as_ptr().add(win_off) };
                check_cuda(
                    // SAFETY: owner runs 64-head MLA over owner's coherent `dsp.window_kv` + `dsp.self_kv`,
                    // writing MXFP8 output directly into `act_fp8/act_sf`.
                    unsafe {
                        ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                            bufs.q,
                            window_kv_ptr,
                            dsp.self_kv.as_ptr(),
                            bufs.draft_slots,
                            layer.attn_sink.as_ptr(),
                            dsp.d_topk_idxs.as_ptr(),
                            rope_ptr,
                            bufs.draft_pos,
                            count_i32(b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            count_i32(ds41::O_GROUPS),
                            count_i32(WINDOW_RING_CAP),
                            0,
                            count_i32(ds41::SLIDING_WINDOW + b),
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            s,
                        )
                    },
                    "tp_dspark_owner_mla",
                )?;
                check_cuda(
                    // SAFETY: live device buffers sized for `b <= 16`.
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                            bufs.h_a,
                            layer.hc_attn_fn.as_ptr(),
                            layer.hc_attn_scale.as_ptr(),
                            layer.hc_attn_base.as_ptr(),
                            bufs.pm_b,
                            bufs.post_mix,
                            bufs.comb_mix,
                            mega_lid,
                            count_i32(b),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            aux,
                        )
                    },
                    "tp_dspark_owner_hc_attn_aux",
                )?;
                self.ev_join_attn.record(&self.aux_stream)?;
            } else {
                // Peer rank: overlap `hc_attn_mixes_aux` behind TP-sliced `wq_a + wq_b` + `gather_q`!
                self.ev_fork_shared.record(stream)?;
                self.ev_fork_shared.wait_on(&self.aux_stream)?;
                check_cuda(
                    // SAFETY: `h_a` is ready before `ev_fork_shared`; sized for `b <= 16`.
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                            bufs.h_a,
                            layer.hc_attn_fn.as_ptr(),
                            layer.hc_attn_scale.as_ptr(),
                            layer.hc_attn_base.as_ptr(),
                            bufs.pm_b,
                            bufs.post_mix,
                            bufs.comb_mix,
                            mega_lid,
                            count_i32(b),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            aux,
                        )
                    },
                    "tp_dspark_peer_hc_attn_aux",
                )?;
                self.ev_join_attn.record(&self.aux_stream)?;

                if tp_wqb {
                    check_cuda(
                        // SAFETY: `Q_LORA_RANK = 1280` is a multiple of 128 -> exact prefix of `wq_a_kv`.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                layer.wq_a_kv.weight.as_ptr(),
                                layer.wq_a_kv.scale_swizzled.as_ptr(),
                                bufs.qr,
                                count_i32(b),
                                count_i32(ds41::Q_LORA_RANK),
                                count_i32(layer.wq_a_kv.k),
                                s,
                            )
                        },
                        "tp_dspark_peer_wq_a",
                    )?;
                    let n_start = my_h_start * ds41::HEAD_DIM;
                    let n_len = my_h_count * ds41::HEAD_DIM;
                    let pad_k_q = (ds41::Q_LORA_RANK >> 5).div_ceil(4) * 4;
                    let sf_byte_off = (n_start >> 7) * (pad_k_q >> 2) * 512;
                    // SAFETY: `n_start` and `n_len` are multiples of 512 (`4 * 128`), strictly within `wq_b`.
                    let wq_b_w =
                        unsafe { layer.wq_b.weight.as_ptr().add(n_start * ds41::Q_LORA_RANK) };
                    // SAFETY: aligned 128-row swizzled scale slice offset inside `layer.wq_b.scale_swizzled`.
                    let wq_b_sf = unsafe { layer.wq_b.scale_swizzled.as_ptr().add(sf_byte_off) };
                    check_cuda(
                        // SAFETY: peer computes compact `[b, n_len]` `wq_b` slice into `bufs.q`.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided_out(
                                bufs.qr,
                                count_i32(ds41::Q_LORA_RANK),
                                layer.q_norm.as_ptr(),
                                wq_b_w,
                                wq_b_sf,
                                bufs.q,
                                count_i32(b),
                                count_i32(n_len),
                                count_i32(ds41::Q_LORA_RANK),
                                count_i32(n_len),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_dspark_peer_q_norm_wq_b_slice",
                    )?;
                    check_cuda(
                        // SAFETY: pushes compact `[b, n_len]` to `owner_rank` in daisy-chain order.
                        unsafe {
                            ffi::ds_p2p_gather_q_bf16(
                                count_i32(self.ep_rank),
                                count_i32(owner_rank),
                                bufs.q,
                                std::ptr::null_mut(),
                                h_starts.as_ptr(),
                                h_counts.as_ptr(),
                                count_i32(b),
                                count_i32(ds41::NUM_ATTENTION_HEADS),
                                count_i32(ds41::HEAD_DIM),
                                s,
                            )
                        },
                        "tp_dspark_peer_gather_q_bf16",
                    )?;
                }
            }

            // 2. 1-hop PCIe Gen 5 scatter of MLA MXFP8 output from `owner_rank` to active peers.
            check_cuda(
                // SAFETY: all ranks participate with identical rotated `(g_starts, g_counts)`.
                unsafe {
                    ffi::ds_p2p_scatter_mla_mxfp8(
                        count_i32(self.ep_rank),
                        count_i32(owner_rank),
                        g_starts.as_ptr(),
                        g_counts.as_ptr(),
                        count_i32(b),
                        count_i32(group_in_dim),
                        s,
                    )
                },
                "tp_dspark_p2p_scatter_mla_mxfp8",
            )?;

            // 3. TP-sharded `wo_a` (`8 / N` groups) + K-sliced `wo_b` (`8192 / N` K-slice).
            if my_g_count > 0 {
                check_cuda(
                    // SAFETY: `act_fp8/act_sf` holds compact `[0..my_g_count)` groups on every active rank.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant_slice(
                            layer.wo_a.weight.as_ptr(),
                            layer.wo_a.scale_swizzled.as_ptr(),
                            bufs.o_lora,
                            count_i32(b),
                            count_i32(my_g_start),
                            count_i32(my_g_count),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(group_in_dim),
                            s,
                        )
                    },
                    "tp_dspark_grouped_wo_a_slice",
                )?;
            }
            check_cuda(
                // SAFETY: `k_start` and `k_len` are multiples of 1024 (`8 * 128`); `k_len == 0` zeroes `bufs.sub_out`.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_kslice(
                        bufs.o_lora,
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        bufs.sub_out,
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        count_i32(my_g_start * ds41::O_LORA_RANK),
                        count_i32(my_g_count * ds41::O_LORA_RANK),
                        s,
                    )
                },
                "tp_dspark_wo_b_kslice",
            )?;

            // 4. Attention AllReduce + HC-Post + FFN RMSNorm (+ `out_extra=4` MXFP8 aux prequant for `shared_w13_aux`).
            if super::dp_attn::fused_ar_norm_attn_enabled()
                && self.ep_size >= 2
                && self.ep_size.is_power_of_two()
            {
                self.ev_join_attn.wait_on(stream)?;
                check_cuda(
                    // SAFETY: fused P2P AR + HC-Post + FFN RMSNorm (`out_extra=4` writes MXFP8 `aux`).
                    unsafe {
                        ffi::ds_p2p_allreduce_hc_post_norm_5120_bf16(
                            count_i32(self.ep_rank),
                            bufs.sub_out,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            0,
                            0,
                            bufs.h_a,
                            bufs.post_mix,
                            bufs.comb_mix,
                            bufs.h_b,
                            bufs.pm_b,
                            layer.ffn_norm.as_ptr(),
                            bufs.h_norm,
                            count_i32(b),
                            4,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_dspark_attn_p2p_allreduce_hc_post_norm",
                )?;
            } else {
                check_cuda(
                    // SAFETY: in-place BF16 P2P AllReduce producing bit-identical `[b, 5120]` on every rank.
                    unsafe {
                        ffi::ds_p2p_allreduce_bf16(
                            count_i32(self.ep_rank),
                            bufs.sub_out,
                            bufs.sub_out,
                            count_i32(b * ds41::HIDDEN_SIZE),
                            s,
                        )
                    },
                    "tp_dspark_attn_p2p_allreduce",
                )?;
                self.ev_join_attn.wait_on(stream)?;
                check_cuda(
                    // SAFETY: live device buffers; `out_extra=4` writes prequant MXFP8 into `aux` buffers.
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            bufs.sub_out,
                            std::ptr::null_mut(),
                            bufs.h_a,
                            bufs.post_mix,
                            bufs.comb_mix,
                            bufs.h_b,
                            bufs.pm_b,
                            layer.ffn_norm.as_ptr(),
                            bufs.h_norm,
                            count_i32(b),
                            0,
                            0,
                            4,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_dspark_hc_post_attn_pre_ffn",
                )?;
            }

            // 5. Zero-AG FFN: sliced shared expert + `hc_ffn_mixes_aux` || Swap-AB routed MoE on ALL ranks!
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;
            check_cuda(
                // SAFETY: `act_fp8_aux/sf_aux` was pre-quantized by `out_extra=4` above on all ranks.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        dp.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        aux,
                    )
                },
                "tp_dspark_shared_w13_aux",
            )?;
            check_cuda(
                // SAFETY: live `dp.ffn_gate` on `aux_stream`.
                unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        dp.ffn_gate.as_ptr(),
                        count_i32(b),
                        count_i32(layer.shared_w2.k),
                        ds41::SWIGLU_LIMIT,
                        aux,
                    )
                },
                "tp_dspark_shared_swiglu_aux",
            )?;
            check_cuda(
                // SAFETY: sliced shared `w2` writes partial `[b, 5120]` BF16 into `dp.sub_out`.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        dp.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        aux,
                    )
                },
                "tp_dspark_shared_w2_aux",
            )?;
            check_cuda(
                // SAFETY: `h_b` is ready on all ranks; computes FFN HC mixes into `pm_a, post_mix, comb_mix`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        bufs.h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        bufs.pm_a,
                        bufs.post_mix,
                        bufs.comb_mix,
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux,
                    )
                },
                "tp_dspark_hc_ffn_aux",
            )?;
            self.ev_join_ffn.record(&self.aux_stream)?;

            let use_router_mega = b == ds41::DSPARK_BLOCK_SIZE || b == 7;
            if use_router_mega {
                check_cuda(
                    // SAFETY: Wave 45D fused PDL 128-expert top-3 router megakernel (`m in {5, 7}`);
                    // 0-ULP bit-identical to `ds_bf16_gate_coop_f32` + `ds_moe_gate_topk`, writing
                    // `dp.moe_indices` / `dp.moe_weights` directly for SM120 Swap-AB MoE.
                    unsafe {
                        ffi::ds_dspark_router_megakernel(
                            bufs.h_norm,
                            layer.gate_weight.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            layer.expert_ptr_table.as_ptr(),
                            dp.gate_logits.as_ptr().cast_mut(),
                            dp.moe_weights.as_ptr().cast_mut(),
                            dp.moe_indices.as_ptr().cast_mut(),
                            self.scratch.moe_group_ws.as_ptr().cast_mut(),
                            mega_lid,
                            count_i32(b),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "tp_dspark_router_megakernel",
                )?;
            } else {
                check_cuda(
                    // SAFETY: `bufs.h_norm` is bit-identical across all ranks (`b <= 16`).
                    unsafe {
                        ffi::ds_bf16_gate_coop_f32(
                            bufs.h_norm,
                            layer.gate_weight.as_ptr(),
                            dp.gate_logits.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "tp_dspark_gate_proj",
                )?;
                check_cuda(
                    // SAFETY: live gate/MoE routing scratch sized for `b <= 16`.
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            dp.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            dp.moe_weights.as_ptr().cast_mut(),
                            dp.moe_indices.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "tp_dspark_gate_topk",
                )?;
            }
            let use_fused_ffn_ar = dspark_fused_ar_norm_moe_enabled()
                && self.ep_size >= 2
                && self.ep_size.is_power_of_two();
            let sub_out_f32_ptr = if use_fused_ffn_ar {
                std::ptr::null_mut()
            } else {
                dp.sub_out_f32.as_ptr().cast_mut()
            };
            check_cuda(
                // SAFETY: Swap-AB SM120 routed MXFP4 MoE (`TILE_N=8` for `b<=8`, `TILE_N=16` for `b>=9`).
                // Passing `sub_out_f32 = null` when `use_fused_ffn_ar` enables zero-atomic `direct_partials`
                // into `self.scratch.moe_w2_partial_f32` (`[b * 3, 5120] <= [16 * 6, 5120]`), while keeping
                // `dp.moe_indices` non-null so SM120 Swap-AB stays active.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        bufs.h_norm,
                        layer.expert_ptr_table.as_ptr(),
                        dp.moe_indices.as_ptr(),
                        dp.moe_weights.as_ptr(),
                        dp.moe_act.as_ptr().cast_mut(),
                        sub_out_f32_ptr,
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        d,
                        count_i32(self.expert_layout.local_inter),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "tp_dspark_moe_forward",
            )?;
            self.ev_join_ffn.wait_on(stream)?;

            // 6. Fused masked TopK-Sum (`src_mode=2`) + P2P AllReduce + HC-Post + Next-Attn / Final RMSNorm
            //    on ALL ranks (falls back to unfused AR + HC-Post when `SAGE_FUSED_AR_NORM_MOE=0` or non-pow2).
            let is_last = m_lid + 1 == dsp.layers.len();
            let norm_w = if is_last {
                dsp.final_norm.as_ptr()
            } else {
                dsp.layers[m_lid + 1].attn_norm.as_ptr()
            };
            let out_extra = if is_last { 0 } else { 2 };
            if use_fused_ffn_ar {
                check_cuda(
                    // SAFETY: Wave 45D fused masked TopK-Sum (`src_mode=2`, `topk=3`, `n_loaded=128`)
                    // + 2-hop RHD register-resident P2P AR + HC-Post + RMSNorm (+ `out_extra=2` MXFP8
                    // prequant for next MTP layer's `wq_a_kv`/`wq_a`), bit-identical across all ranks.
                    unsafe {
                        ffi::ds_p2p_allreduce_hc_post_norm_5120_bf16(
                            count_i32(self.ep_rank),
                            dp.sub_out.as_ptr(),
                            self.scratch.moe_w2_partial_f32.as_ptr(),
                            layer.expert_ptr_table.as_ptr(),
                            dp.moe_indices.as_ptr(),
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            2,
                            bufs.h_b,
                            bufs.post_mix,
                            bufs.comb_mix,
                            bufs.h_a,
                            bufs.pm_a,
                            norm_w,
                            bufs.h_norm,
                            count_i32(b),
                            out_extra,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_dspark_ffn_p2p_allreduce_hc_post_norm",
                )?;
            } else {
                check_cuda(
                    // SAFETY: deterministic P2P AllReduce across all `ep_size` GPUs.
                    unsafe {
                        ffi::ds_p2p_allreduce_add_f32_to_bf16(
                            count_i32(self.ep_rank),
                            dp.sub_out.as_ptr(),
                            dp.sub_out_f32.as_ptr(),
                            bufs.sub_out,
                            count_i32(b * ds41::HIDDEN_SIZE),
                            s,
                        )
                    },
                    "tp_dspark_ffn_p2p_allreduce",
                )?;
                check_cuda(
                    // SAFETY: updates replicated `(h_a, pm_a, h_norm)` bit-identically on every rank;
                    // `out_extra=2` pre-quantizes `h_norm` into `act_fp8/act_sf` for next layer's `wq_a_kv`/`wq_a`.
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            bufs.sub_out,
                            std::ptr::null_mut(),
                            bufs.h_b,
                            bufs.post_mix,
                            bufs.comb_mix,
                            bufs.h_a,
                            bufs.pm_a,
                            norm_w,
                            bufs.h_norm,
                            count_i32(b),
                            0,
                            0,
                            out_extra,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_dspark_hc_post_ffn_pre_next",
                )?;
            }
        }
        Ok(())
    }

    /// Record the complete B=draft_k (`5` or `7`) DSpark draft graph (3 MTP layers + LM head + `k_steps` Markov steps).
    #[expect(
        clippy::too_many_lines,
        reason = "one CUDA graph capture of the whole draft: 3 MTP layers, LM head and the Markov steps in launch order"
    )]
    fn record_dspark_draft(
        &self,
        math: DsparkDraftMath,
        draft_k: usize,
        k_steps: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.record_dspark_draft_inner(None, math, draft_k, k_steps, stream)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "shared B=5/B=7 DSpark draft graph supporting both DP=1 and DP=N single-owner attention"
    )]
    fn record_dspark_draft_inner(
        &self,
        dp_owner: Option<usize>,
        math: DsparkDraftMath,
        draft_k: usize,
        k_steps: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let b = draft_k.clamp(1, crate::dspark_control::DSPARK_MAX_K);
        let d = count_i32(ds41::HIDDEN_SIZE);
        let is_owner = dp_owner.is_none_or(|o| self.ep_rank == o);
        let tp_dspark_attn = dp_owner.is_some() && self.can_use_dspark_single_owner_tp(b);
        let mut dp_rc = [0i32; 16];
        if let Some(o) = dp_owner {
            dp_rc[o] = count_i32(b);
        }
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = self.scratch.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();

        if let Some(owner_rank) = dp_owner
            && tp_dspark_attn
        {
            let bufs = DsparkTpBufs {
                h_a,
                h_b,
                pm_a,
                pm_b,
                init_pre: self.scratch.d_init_pre.as_ptr(),
                h_norm: self.scratch.h_norm.as_ptr().cast_mut(),
                qr: self.scratch.qr.as_ptr().cast_mut(),
                q: self.scratch.q.as_ptr().cast_mut(),
                o_lora: self.scratch.o_lora.as_ptr().cast_mut(),
                sub_out: self.scratch.sub_out.as_ptr().cast_mut(),
                post_mix: self.scratch.post_mix.as_ptr().cast_mut(),
                comb_mix: self.scratch.comb_mix.as_ptr().cast_mut(),
                draft_tids: dsp.d_draft_tids.as_ptr(),
                draft_pos: dsp.d_draft_pos.as_ptr(),
                draft_slots: dsp.d_draft_slots.as_ptr(),
                start_pos: dsp.d_start_pos.as_ptr(),
                is_batch_topk: false,
            };
            self.record_dspark_single_owner_tp_layers(owner_rank, b, &bufs, stream)?;
        } else {
            if is_owner {
                check_cuda(
                    // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            pm_a.cast(),
                            self.scratch.d_init_pre.as_ptr().cast(),
                            b * ds41::HC_MULT * 4,
                            s,
                        )
                    },
                    "dspark_init_pre_mix",
                )?;
                if let Some(ref embed) = self.embed_weight {
                    check_cuda(
                        // SAFETY: `ds_embed_expand_hc_bf16` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_embed_expand_hc_bf16(
                                dsp.d_draft_tids.as_ptr(),
                                embed.as_ptr(),
                                h_a,
                                count_i32(b),
                                d,
                                hc,
                                s,
                            )
                        },
                        "dspark_embed_expand",
                    )?;
                }
                check_cuda(
                    // SAFETY: `ds_build_dspark_topk_idxs` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_build_dspark_topk_idxs(
                            dsp.d_start_pos.as_ptr(),
                            dsp.d_topk_idxs.as_ptr().cast_mut(),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(b),
                            s,
                        )
                    },
                    "dspark_topk_idxs",
                )?;

                // Initial hc_pre + attn_norm + MXFP8 quant for mtp.0 (layers 1 & 2 are cross-layer fused!)
                check_cuda(
                    // SAFETY: `ds_hc_pre_rmsnorm_mxfp8_bf16` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                            h_a,
                            pm_a,
                            dsp.layers[0].attn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "dspark_l0_pre_attn_norm",
                )?;
            }

            for (m_lid, layer) in dsp.layers.iter().enumerate() {
                let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * WIN_KV_BYTES;
                let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

                if is_owner {
                    check_cuda(
                        // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                layer.wq_a_kv.weight.as_ptr(),
                                layer.wq_a_kv.scale_swizzled.as_ptr(),
                                self.scratch.qr.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(layer.wq_a_kv.n),
                                count_i32(layer.wq_a_kv.k),
                                s,
                            )
                        },
                        "dspark_wq_a_kv",
                    )?;
                    self.ev_fork_attn.record(stream)?;
                    self.ev_fork_attn.wait_on(&self.aux_stream)?;
                    // SAFETY: `qr` holds `[b, Q_LORA_RANK + HEAD_DIM]` rows, so the `Q_LORA_RANK` offset
                    // stays inside the buffer for every draft row.
                    let qr_kv_ptr = unsafe { self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK) };
                    // SAFETY: `self_kv` is this layer's live `[5, 288]` FP4-E4M3 scratch, written only by the
                    // kernel below on the step stream.
                    let self_kv_ptr = dsp.self_kv.as_ptr().cast_mut();
                    check_cuda(
                        // SAFETY: `ds_kv_norm_rope_write_strided_fp4` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_kv_norm_rope_write_strided_fp4(
                                qr_kv_ptr,
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                dsp.d_draft_pos.as_ptr(),
                                self_kv_ptr,
                                count_i32(b),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                self.aux_stream.raw(),
                            )
                        },
                        "dspark_self_kv_aux",
                    )?;
                    self.ev_join_kv.record(&self.aux_stream)?;

                    check_cuda(
                        // SAFETY: `ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                self.scratch.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale_swizzled.as_ptr(),
                                self.scratch.q.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(layer.wq_b.n),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "dspark_q_norm_wq_b",
                    )?;

                    self.ev_join_kv.wait_on(stream)?;
                    self.ev_fork_shared.record(stream)?;
                    self.ev_fork_shared.wait_on(&self.aux_stream)?;
                    // SAFETY: `win_off` walks the `[3, max_batch, 256, 512]` window KVs of the drafted rows,
                    // so the offset stays inside this layer's allocation.
                    let window_kv_ptr = unsafe { dsp.window_kv.as_ptr().add(win_off) };
                    check_cuda(
                        // SAFETY: `ds_sparse_mla_attn_rope_dual_qkv_mxfp8` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                                self.scratch.q.as_ptr(),
                                window_kv_ptr,
                                dsp.self_kv.as_ptr(),
                                dsp.d_draft_slots.as_ptr(),
                                layer.attn_sink.as_ptr(),
                                dsp.d_topk_idxs.as_ptr(),
                                rope_ptr,
                                dsp.d_draft_pos.as_ptr(),
                                count_i32(b),
                                count_i32(ds41::NUM_ATTENTION_HEADS),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                count_i32(ds41::O_GROUPS),
                                count_i32(WINDOW_RING_CAP),
                                0, // comp_kv_seq = dsp.self_kv directly!
                                count_i32(ds41::SLIDING_WINDOW + b),
                                size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                s,
                            )
                        },
                        "dspark_mla",
                    )?;
                    check_cuda(
                        // SAFETY: `ds_hc_mixes_sinkhorn_fused_bf16` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                h_a,
                                layer.hc_attn_fn.as_ptr(),
                                layer.hc_attn_scale.as_ptr(),
                                layer.hc_attn_base.as_ptr(),
                                pm_b,
                                self.scratch.post_mix.as_ptr().cast_mut(),
                                self.scratch.comb_mix.as_ptr().cast_mut(),
                                mega_lid,
                                count_i32(b),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                self.aux_stream.raw(),
                            )
                        },
                        "dspark_hc_attn_aux",
                    )?;
                    self.ev_join_attn.record(&self.aux_stream)?;

                    check_cuda(
                        // SAFETY: `ds_cublaslt_grouped_wo_a_mxfp8_prequant` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                                layer.wo_a.weight.as_ptr(),
                                layer.wo_a.scale_swizzled.as_ptr(),
                                self.scratch.o_lora.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::O_GROUPS),
                                count_i32(ds41::O_LORA_RANK),
                                count_i32(
                                    ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS,
                                ),
                                s,
                            )
                        },
                        "dspark_wo_a",
                    )?;
                    check_cuda(
                        // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                self.scratch.o_lora.as_ptr(),
                                layer.wo_b.weight.as_ptr(),
                                layer.wo_b.scale_swizzled.as_ptr(),
                                self.scratch.sub_out.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(layer.wo_b.n),
                                count_i32(layer.wo_b.k),
                                s,
                            )
                        },
                        "dspark_wo_b",
                    )?;
                    self.ev_join_attn.wait_on(stream)?;

                    // Fused hc_post_attn + hc_pre_ffn_norm (+ write moe_f16 + act_fp8_aux for shared_w13_aux!)
                    check_cuda(
                        // SAFETY: `ds_hc_post_pre_rmsnorm_5120_bf16` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                self.scratch.sub_out.as_ptr(),
                                std::ptr::null_mut(),
                                h_a,
                                self.scratch.post_mix.as_ptr(),
                                self.scratch.comb_mix.as_ptr(),
                                h_b,
                                pm_b,
                                layer.ffn_norm.as_ptr(),
                                self.scratch.h_norm.as_ptr().cast_mut(),
                                count_i32(b),
                                0,
                                0,
                                3, // write moe_f16 + act_fp8_aux!
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "dspark_hc_post_attn_pre_ffn",
                    )?;
                }
                if let Some(owner) = dp_owner {
                    let dp = self.dp_scratch.as_ref().context("dp_scratch for dspark")?;
                    if is_owner {
                        self.ev_fork_shared.record(stream)?;
                        self.ev_fork_shared.wait_on(&self.aux_stream)?;
                        check_cuda(
                            unsafe {
                                ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                    h_b,
                                    layer.hc_ffn_fn.as_ptr(),
                                    layer.hc_ffn_scale.as_ptr(),
                                    layer.hc_ffn_base.as_ptr(),
                                    pm_a,
                                    self.scratch.post_mix.as_ptr().cast_mut(),
                                    self.scratch.comb_mix.as_ptr().cast_mut(),
                                    mega_lid,
                                    count_i32(b),
                                    ds41::RMS_NORM_EPS,
                                    ds41::HC_EPS,
                                    self.aux_stream.raw(),
                                )
                            },
                            "dp_dspark_hc_ffn_aux",
                        )?;
                        self.ev_join_ffn.record(&self.aux_stream)?;
                        self.ev_join_ffn.wait_on(stream)?;
                    }
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allgather_var_bf16(
                                count_i32(self.ep_rank),
                                self.scratch.h_norm.as_ptr(),
                                dp.h_norm_global.as_ptr().cast_mut(),
                                dp_rc.as_ptr(),
                                d,
                                s,
                            )
                        },
                        "dp_dspark_ag_h_norm",
                    )?;
                    self.ev_fork_shared.record(stream)?;
                    self.ev_fork_shared.wait_on(&self.aux_stream)?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                                dp.h_norm_global.as_ptr(),
                                layer.shared_w13.weight.as_ptr(),
                                layer.shared_w13.scale_swizzled.as_ptr(),
                                dp.ffn_gate.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(layer.shared_w13.n),
                                count_i32(layer.shared_w13.k),
                                self.aux_stream.raw(),
                            )
                        },
                        "dp_dspark_shared_w13_aux",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_swiglu_stacked_mxfp8_aux(
                                dp.ffn_gate.as_ptr(),
                                count_i32(b),
                                count_i32(layer.shared_w2.k),
                                ds41::SWIGLU_LIMIT,
                                self.aux_stream.raw(),
                            )
                        },
                        "dp_dspark_shared_swiglu_aux",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                layer.shared_w2.weight.as_ptr(),
                                layer.shared_w2.scale_swizzled.as_ptr(),
                                dp.sub_out.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(layer.shared_w2.n),
                                count_i32(layer.shared_w2.k),
                                self.aux_stream.raw(),
                            )
                        },
                        "dp_dspark_shared_w2_aux",
                    )?;
                    self.ev_join_ffn.record(&self.aux_stream)?;
                    check_cuda(
                        unsafe {
                            ffi::ds_bf16_gate_coop_f32(
                                dp.h_norm_global.as_ptr(),
                                layer.gate_weight.as_ptr(),
                                dp.gate_logits.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                d,
                                s,
                            )
                        },
                        "dp_dspark_gate_proj",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_moe_gate_topk(
                                dp.gate_logits.as_ptr(),
                                layer.gate_bias.as_ptr(),
                                dp.moe_weights.as_ptr().cast_mut(),
                                dp.moe_indices.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                ds41::ROUTED_SCALING_FACTOR,
                                s,
                            )
                        },
                        "dp_dspark_gate_topk",
                    )?;
                    check_cuda(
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
                                count_i32(b),
                                count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                d,
                                count_i32(self.expert_layout.local_inter),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "dp_dspark_moe_forward",
                    )?;
                    self.ev_join_ffn.wait_on(stream)?;
                    let _ = owner;
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_reducescatter_var_add_f32_to_bf16(
                                count_i32(self.ep_rank),
                                dp.sub_out.as_ptr().cast_mut(),
                                dp.sub_out_f32.as_ptr(),
                                self.scratch.sub_out.as_ptr().cast_mut(),
                                dp_rc.as_ptr(),
                                d,
                                s,
                            )
                        },
                        "dp_dspark_rs_ffn",
                    )?;
                } else {
                    self.ev_fork_shared.record(stream)?;
                    self.ev_fork_shared.wait_on(&self.aux_stream)?;

                    // Shared expert (sliced 1/N per GPU!) + hc_ffn_mixes on aux_stream || 128-expert top-3 MoE on main stream
                    check_cuda(
                        // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant_aux` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                layer.shared_w13.weight.as_ptr(),
                                layer.shared_w13.scale_swizzled.as_ptr(),
                                self.scratch.ffn_gate.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(layer.shared_w13.n),
                                count_i32(layer.shared_w13.k),
                                self.aux_stream.raw(),
                            )
                        },
                        "dspark_shared_w13_aux",
                    )?;
                    check_cuda(
                        // SAFETY: `ds_swiglu_stacked_mxfp8_aux` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_swiglu_stacked_mxfp8_aux(
                                self.scratch.ffn_gate.as_ptr(),
                                count_i32(b),
                                count_i32(layer.shared_w2.k),
                                ds41::SWIGLU_LIMIT,
                                self.aux_stream.raw(),
                            )
                        },
                        "dspark_shared_swiglu_aux",
                    )?;
                    check_cuda(
                        // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant_aux` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                layer.shared_w2.weight.as_ptr(),
                                layer.shared_w2.scale_swizzled.as_ptr(),
                                self.scratch.sub_out.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(layer.shared_w2.n),
                                count_i32(layer.shared_w2.k),
                                self.aux_stream.raw(),
                            )
                        },
                        "dspark_shared_w2_aux",
                    )?;
                    check_cuda(
                        // SAFETY: `ds_hc_mixes_sinkhorn_fused_bf16` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                h_b,
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a,
                                self.scratch.post_mix.as_ptr().cast_mut(),
                                self.scratch.comb_mix.as_ptr().cast_mut(),
                                mega_lid,
                                count_i32(b),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                self.aux_stream.raw(),
                            )
                        },
                        "dspark_hc_ffn_aux",
                    )?;
                    self.ev_join_ffn.record(&self.aux_stream)?;

                    let use_router_mega = b == ds41::DSPARK_BLOCK_SIZE || b == 7;
                    if use_router_mega {
                        check_cuda(
                            // SAFETY: `ds_dspark_router_megakernel` supports `m in {5, 7}` and runs on the
                            // step stream over live buffers owned by this runner.
                            unsafe {
                                ffi::ds_dspark_router_megakernel(
                                    self.scratch.h_norm.as_ptr(),
                                    layer.gate_weight.as_ptr(),
                                    layer.gate_bias.as_ptr(),
                                    layer.expert_ptr_table.as_ptr(),
                                    self.scratch.gate_logits.as_ptr().cast_mut(),
                                    self.scratch.moe_weights.as_ptr().cast_mut(),
                                    self.scratch.moe_indices.as_ptr().cast_mut(),
                                    self.scratch.moe_group_ws.as_ptr().cast_mut(),
                                    mega_lid,
                                    count_i32(b),
                                    ds41::ROUTED_SCALING_FACTOR,
                                    s,
                                )
                            },
                            "dspark_router_megakernel",
                        )?;
                    } else {
                        check_cuda(
                            // SAFETY: `b in {9, 11} <= scratch.max_batch`; runs standard BF16 gate + top-3 router.
                            unsafe {
                                ffi::ds_bf16_gate_coop_f32(
                                    self.scratch.h_norm.as_ptr(),
                                    layer.gate_weight.as_ptr(),
                                    self.scratch.gate_logits.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                    d,
                                    s,
                                )
                            },
                            "dspark_gate_proj",
                        )?;
                        check_cuda(
                            // SAFETY: live gate/MoE routing scratch sized for `b <= scratch.max_batch`.
                            unsafe {
                                ffi::ds_moe_gate_topk(
                                    self.scratch.gate_logits.as_ptr(),
                                    layer.gate_bias.as_ptr(),
                                    self.scratch.moe_weights.as_ptr().cast_mut(),
                                    self.scratch.moe_indices.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                    count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                    ds41::ROUTED_SCALING_FACTOR,
                                    s,
                                )
                            },
                            "dspark_gate_topk",
                        )?;
                    }
                    check_cuda(
                        // SAFETY: `ds_moe_grouped_mxfp4_forward` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_moe_grouped_mxfp4_forward(
                                std::ptr::null(), // moe_f16 already written!
                                layer.expert_ptr_table.as_ptr(),
                                if use_router_mega {
                                    std::ptr::null() // group_ws already built by dspark_router_megakernel!
                                } else {
                                    self.scratch.moe_indices.as_ptr()
                                },
                                self.scratch.moe_weights.as_ptr(),
                                self.scratch.moe_act.as_ptr().cast_mut(),
                                if self.ep_size > 1 {
                                    self.scratch.sub_out_f32.as_ptr().cast_mut()
                                } else {
                                    std::ptr::null_mut()
                                },
                                self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                                self.scratch.moe_group_ws.as_ptr().cast_mut(),
                                std::ptr::null_mut(),
                                count_i32(b),
                                count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                d,
                                count_i32(self.expert_layout.local_inter),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "dspark_moe_forward",
                    )?;
                    self.ev_join_ffn.wait_on(stream)?;
                    if self.ep_size > 1 {
                        check_cuda(
                            // SAFETY: direct PCIe P2P AllReduce across all `ep_size` GPUs (each folds 1/N shared + local routed).
                            unsafe {
                                ffi::ds_p2p_allreduce_add_f32_to_bf16(
                                    count_i32(self.ep_rank),
                                    self.scratch.sub_out.as_ptr(),
                                    self.scratch.sub_out_f32.as_ptr(),
                                    self.scratch.sub_out.as_ptr().cast_mut(),
                                    count_i32(b * ds41::HIDDEN_SIZE),
                                    s,
                                )
                            },
                            "dspark_ep_p2p_allreduce",
                        )?;
                    }
                }

                if is_owner {
                    let is_last = m_lid + 1 == dsp.layers.len();
                    let norm_w = if is_last {
                        dsp.final_norm.as_ptr()
                    } else {
                        dsp.layers[m_lid + 1].attn_norm.as_ptr()
                    };
                    let out_extra = if is_last { 0 } else { 2 };
                    check_cuda(
                        // SAFETY: `ds_hc_post_pre_rmsnorm_5120_bf16` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                self.scratch.sub_out.as_ptr(),
                                if self.ep_size > 1 {
                                    std::ptr::null_mut()
                                } else {
                                    self.scratch.moe_w2_partial_f32.as_ptr().cast_mut()
                                },
                                h_b,
                                self.scratch.post_mix.as_ptr(),
                                self.scratch.comb_mix.as_ptr(),
                                h_a,
                                pm_a,
                                norm_w,
                                self.scratch.h_norm.as_ptr().cast_mut(),
                                count_i32(b),
                                if self.ep_size > 1 { 0 } else { 2 },
                                if self.ep_size > 1 {
                                    0
                                } else {
                                    count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK)
                                },
                                out_extra,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "dspark_hc_post_ffn_pre_next",
                    )?;
                }
            }
        }

        if let Some(ref head) = self.head_weight {
            let lm_in_ptr = if dp_owner.is_some() && !tp_dspark_attn {
                let dp = self
                    .dp_scratch
                    .as_ref()
                    .context("dp_scratch for dspark lm_head")?;
                check_cuda(
                    // SAFETY: gathers owner rank's `[b, 5120]` final norm to all ranks when TP DSpark is off.
                    unsafe {
                        ffi::ds_p2p_allgather_var_bf16(
                            count_i32(self.ep_rank),
                            self.scratch.h_norm.as_ptr(),
                            dp.h_norm_global.as_ptr().cast_mut(),
                            dp_rc.as_ptr(),
                            d,
                            s,
                        )
                    },
                    "dp_dspark_ag_final_norm",
                )?;
                dp.h_norm_global.as_ptr()
            } else {
                self.scratch.h_norm.as_ptr()
            };
            let logits_dst = if math.samples() {
                dsp.draft_logits.as_ptr().cast_mut()
            } else {
                self.scratch.logits.as_ptr().cast_mut()
            };
            let n_steps = k_steps.min(b);
            if self.ep_size > 1
                && let Some(ref local_logits) = self.head_local_logits
            {
                let use_bf16_topk = !math.samples()
                    && dspark_use_topk_markov()
                    && dsp.dspark_markov_topk_pairs.is_some();
                let lm_bf16_ptr = self.record_dspark_lm_head_gemm_ex(
                    lm_in_ptr,
                    head.as_ptr(),
                    local_logits.as_ptr().cast_mut(),
                    b,
                    self.head_local_vocab,
                    math.samples(),
                    use_bf16_topk,
                    "dspark_lm_head_sharded",
                    stream,
                )?;
                if !math.samples() {
                    // Sharded Markov + 8-byte/step P2P argmax across ALL ranks in lockstep:
                    // Wave 32C/56B Top-256 extracts the top-256 local logits ONCE across all `n_steps` rows
                    // (reading `ws_coarse_bf16` directly via vectorized 2-pass BF16 radix when MXFP8 lm_head ran),
                    // then runs 1-CTA/stream fused Markov + BAR1 P2P reduce over ONLY 256 candidates!
                    let markov_sharded = i32::from(dsp.markov_head_sharded);
                    if dspark_use_topk_markov()
                        && let Some(ref topk_pairs) = dsp.dspark_markov_topk_pairs
                    {
                        const MARKOV_TOPK: usize = super::DSPARK_MARKOV_TOPK;
                        if let Some(bf16_ptr) = lm_bf16_ptr {
                            check_cuda(
                                // SAFETY: `bf16_ptr` (`ws_coarse_bf16`) holds `[>= n_steps, head_local_vocab]`
                                // and `topk_pairs` holds `[DSPARK_MAX_BATCH_TOKENS >= n_steps, MARKOV_TOPK]`.
                                unsafe {
                                    ffi::ds_p2p_dspark_markov_extract_topk_bf16(
                                        bf16_ptr,
                                        topk_pairs.as_ptr().cast_mut(),
                                        count_i32(n_steps),
                                        count_i32(self.head_local_vocab),
                                        count_i32(self.head_local_vocab),
                                        count_i32(MARKOV_TOPK),
                                        s,
                                    )
                                },
                                "dspark_markov_extract_topk_bf16",
                            )?;
                        } else {
                            check_cuda(
                                // SAFETY: `local_logits` holds `[>= n_steps, head_local_vocab]` and
                                // `topk_pairs` holds `[DSPARK_MAX_BATCH_TOKENS >= n_steps, MARKOV_TOPK]`.
                                unsafe {
                                    ffi::ds_p2p_dspark_markov_extract_topk_f32(
                                        local_logits.as_ptr(),
                                        topk_pairs.as_ptr().cast_mut(),
                                        count_i32(n_steps),
                                        count_i32(self.head_local_vocab),
                                        count_i32(self.head_local_vocab),
                                        count_i32(MARKOV_TOPK),
                                        s,
                                    )
                                },
                                "dspark_markov_extract_topk",
                            )?;
                        }
                        for i in 0..n_steps {
                            // SAFETY: `i < n_steps <= 5`, so `i * MARKOV_TOPK` is within `topk_pairs`.
                            let pairs_row = unsafe { topk_pairs.as_ptr().add(i * MARKOV_TOPK) };
                            // SAFETY: `d_out_ids` is `[6]` and `i < 5`.
                            let out_id = unsafe { dsp.d_out_ids.as_ptr().add(i) };
                            // SAFETY: the draft slot written by the kernel for this step is `i + 1 <= 5`.
                            let out_id_next =
                                unsafe { dsp.d_out_ids.as_ptr().cast_mut().add(i + 1) };
                            check_cuda(
                                // SAFETY: live device/UVA slabs; all `ep_size` ranks invoke in lockstep.
                                unsafe {
                                    ffi::ds_p2p_dspark_markov_step_topk_argmax_f32(
                                        count_i32(self.ep_rank),
                                        pairs_row,
                                        dsp.markov_embed.as_ptr(),
                                        dsp.markov_head.as_ptr(),
                                        out_id,
                                        out_id_next,
                                        1,
                                        count_i32(MARKOV_TOPK),
                                        1,
                                        count_i32(self.head_vocab_offset),
                                        count_i32(self.head_local_vocab),
                                        count_i32(ds41::VOCAB_SIZE),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        count_i32(MARKOV_TOPK),
                                        markov_sharded,
                                        s,
                                    )
                                },
                                "dspark_markov_step_topk_argmax",
                            )?;
                        }
                    } else {
                        for i in 0..n_steps {
                            // SAFETY: `i < n_steps <= b = 5`, so `i * head_local_vocab` stays inside
                            // `local_logits` (`[>= 40, head_local_vocab]`).
                            let logits_row =
                                unsafe { local_logits.as_ptr().add(i * self.head_local_vocab) };
                            // SAFETY: `d_out_ids` is `[6]` and `i < 5`.
                            let out_id = unsafe { dsp.d_out_ids.as_ptr().add(i) };
                            // SAFETY: the draft slot written by the kernel for this step is `i + 1 <= 5`.
                            let out_id_next =
                                unsafe { dsp.d_out_ids.as_ptr().cast_mut().add(i + 1) };
                            check_cuda(
                                // SAFETY: live device/UVA slabs; all `ep_size` ranks invoke in lockstep.
                                unsafe {
                                    ffi::ds_p2p_dspark_markov_sharded_argmax_ex_f32(
                                        count_i32(self.ep_rank),
                                        logits_row,
                                        dsp.markov_embed.as_ptr(),
                                        dsp.markov_head.as_ptr(),
                                        out_id,
                                        out_id_next,
                                        1,
                                        count_i32(self.head_local_vocab),
                                        1,
                                        count_i32(self.head_vocab_offset),
                                        count_i32(self.head_local_vocab),
                                        count_i32(ds41::VOCAB_SIZE),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        markov_sharded,
                                        s,
                                    )
                                },
                                "dspark_markov_sharded_step",
                            )?;
                        }
                    }
                    if let Some(ref conf_w) = dsp.confidence_weight {
                        if let Some(owner) = dp_owner
                            && owner != 0
                            && !tp_dspark_attn
                        {
                            // Owner rank holds valid `(h_a, pm_a)` and all ranks hold `d_out_ids`:
                            // score locally on `owner`, then gather `n_steps` floats (`<= 20 B`) to Rank 0.
                            let dp = self
                                .dp_scratch
                                .as_ref()
                                .context("dp_scratch for dspark confidence")?;
                            if is_owner {
                                check_cuda(
                                    // SAFETY: owner rank holds live `(h_a, pm_a, d_out_ids)` and
                                    // `dp.sub_out_f32` (`>= b * 5120 >= n_steps` floats).
                                    unsafe {
                                        ffi::ds_dspark_confidence_hc_f32(
                                            h_a,
                                            pm_a,
                                            dsp.markov_embed.as_ptr(),
                                            dsp.d_out_ids.as_ptr(),
                                            conf_w.as_ptr(),
                                            dp.sub_out_f32.as_ptr().cast_mut(),
                                            count_i32(n_steps),
                                            d,
                                            hc,
                                            count_i32(ds41::DSPARK_MARKOV_RANK),
                                            count_i32(ds41::VOCAB_SIZE),
                                            1.0,
                                            s,
                                        )
                                    },
                                    "dspark_confidence_hc_owner",
                                )?;
                            }
                            let mut conf_rc = [0i32; 16];
                            conf_rc[owner] = count_i32(n_steps);
                            let conf_dst = if self.ep_rank == 0 {
                                dsp.d_confidence.as_ptr().cast_mut()
                            } else {
                                std::ptr::null_mut()
                            };
                            check_cuda(
                                // SAFETY: all ranks call in lockstep; gathers `n_steps` floats
                                // (`<= 20 B`) from `owner` into Rank 0's `dsp.d_confidence`.
                                unsafe {
                                    ffi::ds_p2p_allgather_small_f32(
                                        count_i32(self.ep_rank),
                                        dp.sub_out_f32.as_ptr(),
                                        conf_dst,
                                        conf_rc.as_ptr(),
                                        s,
                                    )
                                },
                                "dspark_confidence_p2p_gather",
                            )?;
                        } else if self.ep_rank == 0 {
                            check_cuda(
                                // SAFETY: Rank 0 holds valid `(h_a, pm_a)` (either owner or replicated via TP DSpark),
                                // so `(h_a, pm_a, d_out_ids, d_confidence)` are all live locally.
                                unsafe {
                                    ffi::ds_dspark_confidence_hc_f32(
                                        h_a,
                                        pm_a,
                                        dsp.markov_embed.as_ptr(),
                                        dsp.d_out_ids.as_ptr(),
                                        conf_w.as_ptr(),
                                        dsp.d_confidence.as_ptr().cast_mut(),
                                        count_i32(n_steps),
                                        d,
                                        hc,
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        count_i32(ds41::VOCAB_SIZE),
                                        1.0,
                                        s,
                                    )
                                },
                                "dspark_confidence_hc",
                            )?;
                        }
                    }
                    return Ok(());
                }
                check_cuda(
                    // SAFETY: gathers `[b, local_vocab]` directly into Rank 0's registered
                    // `dsp.draft_logits` (slot 1) for probabilistic rejection sampling.
                    unsafe {
                        ffi::ds_p2p_gather_vocab_f32(
                            count_i32(self.ep_rank),
                            1,
                            local_logits.as_ptr(),
                            count_i32(b),
                            count_i32(self.head_vocab_offset),
                            count_i32(self.head_local_vocab),
                            count_i32(ds41::VOCAB_SIZE),
                            s,
                        )
                    },
                    "dspark_lm_head_p2p_gather",
                )?;
            } else {
                self.record_dspark_lm_head_gemm(
                    self.scratch.h_norm.as_ptr(),
                    head.as_ptr(),
                    logits_dst,
                    b,
                    ds41::VOCAB_SIZE,
                    math.samples(),
                    "dspark_lm_head",
                    stream,
                )?;
            }
            if self.ep_rank == 0 {
                let markov_head_full = dsp.markov_head_full_ptr();
                for i in 0..n_steps {
                    // SAFETY: `i < min(k_steps, b) <= 5`, so the `i * VOCAB_SIZE` row offset stays inside
                    // the draft logits slab `[5, VOCAB_SIZE]`.
                    let logits_row = unsafe { logits_dst.add(i * ds41::VOCAB_SIZE) };
                    // SAFETY: `d_out_ids` is `[6]` and `i < 5`, so token slot `i` reads in bounds and the
                    // written draft slot `i + 1 <= 5` does too.
                    let out_id = unsafe { dsp.d_out_ids.as_ptr().add(i) };
                    // SAFETY: the draft slot written by the kernel for this step is `i + 1 <= 5`.
                    let out_id_next = unsafe { dsp.d_out_ids.as_ptr().cast_mut().add(i + 1) };
                    // SAFETY: `d_prob_rng_u` is `[5]` and `i < 5`.
                    let rng_u = unsafe { dsp.d_prob_rng_u.as_ptr().add(i) };
                    if math.samples() {
                        check_cuda(
                            // SAFETY: `ds_dspark_markov_add_sample_save_meta_f32` runs on the step stream over buffers whose
                            // residency this runner holds for the whole step, so every pointer and shape is
                            // live and no other writer races it.
                            unsafe {
                                ffi::ds_dspark_markov_add_sample_save_meta_f32(
                                    logits_row,
                                    dsp.markov_embed.as_ptr(),
                                    markov_head_full,
                                    out_id,
                                    dsp.d_prob_temp.as_ptr(),
                                    dsp.d_prob_top_p.as_ptr(),
                                    rng_u,
                                    out_id_next,
                                    count_i32(ds41::VOCAB_SIZE),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    count_i32(12 + i),
                                    s,
                                )
                            },
                            "dspark_markov_prob_step",
                        )?;
                    } else {
                        check_cuda(
                            // SAFETY: `ds_dspark_markov_add_argmax_f32` runs on the step stream over buffers whose
                            // residency this runner holds for the whole step, so every pointer and shape is
                            // live and no other writer races it.
                            unsafe {
                                ffi::ds_dspark_markov_add_argmax_f32(
                                    logits_row,
                                    dsp.markov_embed.as_ptr(),
                                    markov_head_full,
                                    out_id,
                                    out_id_next,
                                    count_i32(ds41::VOCAB_SIZE),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    s,
                                )
                            },
                            "dspark_markov_step",
                        )?;
                    }
                }
                if let Some(ref conf_w) = dsp.confidence_weight {
                    let n_conf = k_steps.min(b);
                    check_cuda(
                        // SAFETY: `h_a`, `pm_a`, `markov_embed`, `d_out_ids`, `conf_w`, and `d_confidence`
                        // are live device/UVA slabs owned by this runner for the whole draft graph.
                        unsafe {
                            ffi::ds_dspark_confidence_hc_f32(
                                h_a,
                                pm_a,
                                dsp.markov_embed.as_ptr(),
                                dsp.d_out_ids.as_ptr(),
                                conf_w.as_ptr(),
                                dsp.d_confidence.as_ptr().cast_mut(),
                                count_i32(n_conf),
                                d,
                                hc,
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                count_i32(ds41::VOCAB_SIZE),
                                1.0,
                                s,
                            )
                        },
                        "dspark_confidence_hc",
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Returns the last `DSPARK_MAX_K` (`11`) per-draft-token confidence rates emitted by the `DSpark`
    /// Confidence Head (all `1.0` when the checkpoint has no confidence head).
    #[inline]
    pub(super) fn dspark_last_confidences(&self) -> [f32; crate::dspark_control::DSPARK_MAX_K] {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        if let Some(ref dsp) = self.dspark {
            let sl = dsp.d_confidence.as_slice();
            let mut out = [1.0f32; MAX_K];
            out.copy_from_slice(&sl[..MAX_K]);
            out
        } else {
            [1.0; MAX_K]
        }
    }

    /// On-GPU exact FP32 temperature + nucleus top-p categorical sampling into `out_tokens`.
    /// Replaces `B * 129,280 * 4 B` D2H logits transfer + CPU `sort_by` (~30 ms/step at B=8 -> ~40 us).
    pub(super) fn sample_logits_on_gpu(
        &mut self,
        b: usize,
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
        out_tokens: &mut [u32],
    ) -> Result<()> {
        let temps_uva = self.scratch.d_sample_temps.as_mut_slice();
        let top_ps_uva = self.scratch.d_sample_top_ps.as_mut_slice();
        let rng_u_uva = self.scratch.d_sample_rng_u.as_mut_slice();
        for i in 0..b {
            temps_uva[i] = temperatures[i];
            top_ps_uva[i] = top_ps[i];
            rng_u_uva[i] = next_uniform_f32(&mut rng_states[i]);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        check_cuda(
            // SAFETY: `ds_sample_top_p_f32` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_sample_top_p_f32(
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_sample_temps.as_ptr(),
                    self.scratch.d_sample_top_ps.as_ptr(),
                    self.scratch.d_sample_rng_u.as_ptr(),
                    self.scratch.out_ids.as_mut_ptr(),
                    count_i32(b),
                    count_i32(ds41::VOCAB_SIZE),
                    self.stream.raw(),
                )
            },
            "ds_sample_top_p_f32",
        )?;
        self.stream.sync()?;
        out_tokens[..b].copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
        Ok(())
    }

    /// Fail explicitly with non-finite logit diagnostics if any GPU-emitted token ID is invalid.
    /// Zero overhead on healthy steps (only copies `self.scratch.logits` on error).
    pub(super) fn validate_output_tokens(&self, stage: &str, out_ids: &[u32]) -> Result<()> {
        let vocab = ds41::VOCAB_SIZE;
        if out_ids.iter().all(|&t| id_usize(t) < vocab) {
            return Ok(());
        }
        let mut host_logits = vec![0.0f32; out_ids.len() * vocab];
        let logits_ok = self
            .scratch
            .logits
            .copy_prefix_to_host(&mut host_logits, &self.stream)
            .is_ok();
        let mut details = Vec::new();
        for (i, &tok) in out_ids.iter().enumerate() {
            if id_usize(tok) >= vocab {
                if logits_ok {
                    let row = &host_logits[i * vocab..(i + 1) * vocab];
                    let nan = row.iter().filter(|v| v.is_nan()).count();
                    let inf = row.iter().filter(|v| v.is_infinite()).count();
                    details.push(format!(
                        "row={i} tok={tok:#x} (non_finite={}/{vocab}, nan={nan}, inf={inf})",
                        nan + inf
                    ));
                } else {
                    details.push(format!("row={i} tok={tok:#x} (logits unavailable)"));
                }
            }
        }
        bail!(
            "invalid output token in {stage} (vocab={vocab}): {}",
            details.join("; ")
        );
    }

    /// Generate `draft_k` (`1..=11`, graphed as `B in {5, 7, 9, 11}`) greedy draft tokens in ONE parallel DSpark CUDA graph launch!
    ///
    /// # Errors
    ///
    /// Returns the draft-graph launch/sync error and the emitted-token validation error.
    pub fn dspark_draft_k(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        draft_k: usize,
    ) -> Result<[u32; crate::dspark_control::DSPARK_MAX_K]> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        ensure!(
            id_usize(first_tok) < ds41::VOCAB_SIZE,
            "dspark_draft_k first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        self.flush_pending_dspark_seed()?;
        let b = dspark_block_for_k(draft_k);
        let (dp_owner, local_slot) = self.dp_slot_owner(usize::try_from(seq_slot).unwrap_or(0));
        let eff_slot = if self.dp_attn_enabled {
            count_i32(local_slot)
        } else {
            seq_slot
        };
        if !self.dp_attn_enabled || dp_owner == 0 {
            if let Ok(slot_u) = usize::try_from(eff_slot) {
                self.wait_pending_prefix_save_for_slot(slot_u)?;
            }
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for tid in tids.iter_mut().take(b).skip(1) {
                *tid = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..b {
                pos[i] = start_pos + 1 + count_i32(i);
                slots[i] = eff_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        if let Some(ref mut pool) = self.ep_pool {
            pool.dispatch(|_| super::ep_mesh::EpCommand::DsparkDraftSingle {
                seq_slot,
                start_pos,
                first_tok,
                is_prob: false,
                k_steps: b,
            });
        }
        if self.dp_attn_enabled {
            let gkey = (dp_owner, b);
            let has_graph = self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.draft_graphs.contains_key(&gkey));
            if has_graph {
                self.dp_scratch.as_ref().expect("dp_scratch").draft_graphs[&gkey]
                    .launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                self.record_dspark_draft_inner(
                    Some(dp_owner),
                    DsparkDraftMath::Greedy,
                    b,
                    b,
                    &self.stream,
                )?;
                self.stream.sync()?;
                let g = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft_inner(
                        Some(dp_owner),
                        DsparkDraftMath::Greedy,
                        b,
                        b,
                        st,
                    )
                })?;
                if let Some(ref mut dp) = self.dp_scratch {
                    dp.draft_graphs.insert(gkey, g);
                }
            }
        } else {
            let has_graph = self.dspark().draft_graphs.contains_key(&b);
            if has_graph {
                self.dspark().draft_graphs[&b].launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                self.record_dspark_draft(DsparkDraftMath::Greedy, b, b, &self.stream)?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft(DsparkDraftMath::Greedy, b, b, st)
                })?;
                self.dspark_mut().draft_graphs.insert(b, graph);
            }
        }
        if let Some(ref pool) = self.ep_pool {
            pool.wait_all()?;
        }
        let mut draft = [0u32; MAX_K];
        {
            let out = self.dspark().d_out_ids.as_slice();
            draft[..b].copy_from_slice(&out[1..=b]);
        }
        self.validate_output_tokens("dspark_draft_k", &draft[..b])?;
        Ok(draft)
    }

    /// Generate 5 draft tokens in ONE parallel B=5 DSpark-5 CUDA graph launch!
    ///
    /// # Errors
    ///
    /// Returns the draft-graph launch/sync error and the emitted-token validation error.
    pub fn dspark_draft_5(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
    ) -> Result<[u32; 5]> {
        let full = self.dspark_draft_k(seq_slot, start_pos, first_tok, 5)?;
        let mut out = [0u32; 5];
        out.copy_from_slice(&full[..5]);
        Ok(out)
    }

    /// Generate 5 probabilistic draft tokens (`J-M-Recipes` Card BR4) in ONE CUDA graph launch,
    /// leaving Markov-augmented `[5, vocab]` F32 draft logits in `dsp.draft_logits` for exact
    /// on-GPU speculative rejection sampling against the backbone target logits!
    ///
    /// # Errors
    ///
    /// Returns the drafter's `# Errors` (launch, sync, or emitted-token validation).
    pub fn dspark_draft_5_prob(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<[u32; 5]> {
        let full = self.dspark_draft_k_prob(
            seq_slot,
            start_pos,
            first_tok,
            temperature,
            top_p,
            rng_state,
            5,
            None,
        )?;
        let mut out = [0u32; 5];
        out.copy_from_slice(&full[..5]);
        Ok(out)
    }

    /// Generate `k_steps` (`1..=7`) probabilistic drafts, optionally stashing the draft logits for a batched verify.
    ///
    /// # Errors
    ///
    /// Returns the CUDA launch/sync error, a missing recorded graph, and the emitted-token
    /// validation error.
    #[expect(
        clippy::too_many_arguments,
        reason = "the drafter's ABI is the request's sampling state (slot, position, token, temp, top-p, RNG, k, stash)"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one launch of the recorded k-step graph plus its optional draft-logits stash"
    )]
    pub fn dspark_draft_k_prob(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
        k_steps: usize,
        stash_batch_idx: Option<usize>,
    ) -> Result<[u32; crate::dspark_control::DSPARK_MAX_K]> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        ensure!(
            id_usize(first_tok) < ds41::VOCAB_SIZE,
            "dspark_draft_k_prob first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        self.flush_pending_dspark_seed()?;
        let ks = match k_steps {
            1 => 1,
            2 => 2,
            3 => 3,
            6 | 7 => 7,
            8 | 9 => 9,
            k if k >= 10 => MAX_K,
            _ => ds41::DSPARK_BLOCK_SIZE,
        };
        let b = dspark_block_for_k(ks);
        let (dp_owner, local_slot) = self.dp_slot_owner(usize::try_from(seq_slot).unwrap_or(0));
        let eff_slot = if self.dp_attn_enabled {
            count_i32(local_slot)
        } else {
            seq_slot
        };
        if !self.dp_attn_enabled || dp_owner == 0 {
            if let Ok(slot_u) = usize::try_from(eff_slot) {
                self.wait_pending_prefix_save_for_slot(slot_u)?;
            }
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for tid in tids.iter_mut().take(b).skip(1) {
                *tid = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..b {
                pos[i] = start_pos + 1 + count_i32(i);
                slots[i] = eff_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
            dsp.d_prob_temp.as_mut_slice()[0] = temperature;
            dsp.d_prob_top_p.as_mut_slice()[0] = top_p;
            for slot in dsp.d_prob_rng_u.as_mut_slice().iter_mut().take(b) {
                *slot = next_uniform_f32(rng_state);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        if let Some(ref mut pool) = self.ep_pool {
            pool.dispatch(|_| super::ep_mesh::EpCommand::DsparkDraftSingle {
                seq_slot,
                start_pos,
                first_tok,
                is_prob: true,
                k_steps: ks,
            });
        }
        let ran_graph = if self.dp_attn_enabled {
            let pkey = (dp_owner, ks);
            let has_graph = self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.draft_prob_graphs.contains_key(&pkey));
            if has_graph {
                self.dp_scratch
                    .as_ref()
                    .expect("dp_scratch")
                    .draft_prob_graphs[&pkey]
                    .launch(&self.stream)?;
                true
            } else {
                self.record_dspark_draft_inner(
                    Some(dp_owner),
                    DsparkDraftMath::Probabilistic,
                    b,
                    ks,
                    &self.stream,
                )?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft_inner(
                        Some(dp_owner),
                        DsparkDraftMath::Probabilistic,
                        b,
                        ks,
                        st,
                    )
                })?;
                if let Some(ref mut dp) = self.dp_scratch {
                    dp.draft_prob_graphs.insert(pkey, graph);
                }
                false
            }
        } else {
            let has_graph = self.dspark().draft_prob_graphs.contains_key(&ks);
            if has_graph {
                self.dspark().draft_prob_graphs[&ks].launch(&self.stream)?;
                true
            } else {
                self.record_dspark_draft(DsparkDraftMath::Probabilistic, b, ks, &self.stream)?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft(DsparkDraftMath::Probabilistic, b, ks, st)
                })?;
                self.dspark_mut().draft_prob_graphs.insert(ks, graph);
                false
            }
        };
        if let Some(s_idx) = stash_batch_idx {
            let dsp = self.dspark();
            let vocab = ds41::VOCAB_SIZE;
            // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over buffers whose
            // residency this runner holds for the whole step.
            let dst = unsafe {
                dsp.draft_logits_batch
                    .as_ptr()
                    .cast_mut()
                    .add(s_idx * MAX_K * vocab)
            };
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        dst.cast(),
                        dsp.draft_logits.as_ptr().cast(),
                        ks * vocab * std::mem::size_of::<f32>(),
                        self.stream.raw(),
                    )
                },
                "dspark_batch_save_draft_logits",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_dspark_stash_draft_meta(
                        count_i32(super::DSPARK_BATCH_META_BASE + s_idx * MAX_K),
                        count_i32(ks),
                        self.stream.raw(),
                    )
                },
                "dspark_stash_draft_meta",
            )?;
            self.stream.sync()?;
        } else if ran_graph {
            self.stream.sync()?;
        }
        if let Some(ref pool) = self.ep_pool {
            pool.wait_all()?;
        }
        let mut draft = [0u32; MAX_K];
        {
            let out = self.dspark().d_out_ids.as_slice();
            draft[..ks].copy_from_slice(&out[1..=ks]);
        }
        self.validate_output_tokens("dspark_draft_k_prob", &draft[..k_steps.min(ks)])?;
        Ok(draft)
    }

    /// Record the complete batched `nb x 5` `DSpark`-5 draft graph (3 MTP layers + LM head +
    /// `k_steps` batched Markov steps + batched confidence head), reading MTP weights and
    /// `lm_head` ONCE across all `nb` concurrent streams (`2..=8`).
    #[expect(
        clippy::too_many_lines,
        reason = "one CUDA graph capture of the whole batched nb x 5 draft: 3 MTP layers, LM head, batched Markov steps and confidence head in launch order"
    )]
    fn record_dspark_draft_batch(
        &self,
        nb: usize,
        math: DsparkDraftMath,
        k_steps: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let block = if math.samples() {
            crate::dspark_control::DSPARK_MAX_K
        } else {
            dspark_block_for_k(k_steps)
        };
        let b = nb * block;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let bs = &dsp.batch_scratch;
        let h_a = bs.h_hc.as_ptr().cast_mut();
        let h_b = bs.h_hc_alt.as_ptr().cast_mut();
        let pm_a = bs.pre_mix.as_ptr().cast_mut();
        let pm_b = bs.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();
        let use_small_b = b <= 16;

        check_cuda(
            // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over `DsparkBatchScratch` buffers
            // sized for `DSPARK_MAX_BATCH_TOKENS = 40 >= b`, owned by this runner.
            unsafe {
                ffi::ds_cuda_memcpy_d2d(
                    pm_a.cast(),
                    bs.d_init_pre.as_ptr().cast(),
                    b * ds41::HC_MULT * 4,
                    s,
                )
            },
            "dspark_batch_init_pre_mix",
        )?;
        if let Some(ref embed) = self.embed_weight {
            check_cuda(
                // SAFETY: `d_batch_draft_tids` (`[40]`), `embed`, and `h_a` (`[40, 4, 5120]`) are
                // live buffers owned by this runner for the entire graph execution.
                unsafe {
                    ffi::ds_embed_expand_hc_bf16(
                        dsp.d_batch_draft_tids.as_ptr(),
                        embed.as_ptr(),
                        h_a,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "dspark_batch_embed_expand",
            )?;
        }
        check_cuda(
            // SAFETY: `d_batch_start_pos` (`[8]`) and `d_topk_idxs` (`[40, 133]`) are sized for
            // `nb <= 8` streams and owned by this runner.
            unsafe {
                ffi::ds_build_dspark_topk_idxs_batch(
                    dsp.d_batch_start_pos.as_ptr(),
                    dsp.d_topk_idxs.as_ptr().cast_mut(),
                    count_i32(ds41::SLIDING_WINDOW),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(block),
                    count_i32(nb),
                    s,
                )
            },
            "dspark_batch_topk_idxs",
        )?;

        check_cuda(
            // SAFETY: `h_a`, `pm_a`, `attn_norm`, and `bs.h_norm` are live `[>=b, ...]` slabs.
            unsafe {
                ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                    h_a,
                    pm_a,
                    dsp.layers[0].attn_norm.as_ptr(),
                    bs.h_norm.as_ptr().cast_mut(),
                    count_i32(b),
                    d,
                    hc,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_batch_l0_pre_attn_norm",
        )?;

        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * WIN_KV_BYTES;
            let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

            check_cuda(
                // SAFETY: `wq_a_kv` and `bs.qr` (`[40, 1280]`) are live buffers owned by this runner.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        bs.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        s,
                    )
                },
                "dspark_batch_wq_a_kv",
            )?;
            self.ev_fork_attn.record(stream)?;
            self.ev_fork_attn.wait_on(&self.aux_stream)?;
            // SAFETY: `bs.qr` holds `[40, Q_LORA_RANK + HEAD_DIM]` rows, so `add(Q_LORA_RANK)` is in bounds.
            let qr_kv_ptr = unsafe { bs.qr.as_ptr().add(ds41::Q_LORA_RANK) };
            let self_kv_ptr = dsp.self_kv.as_ptr().cast_mut();
            check_cuda(
                // SAFETY: `dsp.self_kv` (`[40, 288]`) and `d_batch_draft_pos` (`[40]`) hold `b <= 40` rows.
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_fp4(
                        qr_kv_ptr,
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        dsp.d_batch_draft_pos.as_ptr(),
                        self_kv_ptr,
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_self_kv_aux",
            )?;
            self.ev_join_kv.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `bs.qr` and `bs.q` (`[40, 32768]`) are sized for `b <= 40`.
                unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        bs.qr.as_ptr(),
                        qr_kv_stride,
                        layer.q_norm.as_ptr(),
                        layer.wq_b.weight.as_ptr(),
                        layer.wq_b.scale_swizzled.as_ptr(),
                        bs.q.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_b.n),
                        count_i32(layer.wq_b.k),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_batch_q_norm_wq_b",
            )?;

            self.ev_join_kv.wait_on(stream)?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;
            // SAFETY: `win_off` indexes layer `m_lid` inside `[3, max_batch, WINDOW_RING_CAP, WIN_KV_BYTES]`.
            let window_kv_ptr = unsafe { dsp.window_kv.as_ptr().add(win_off) };
            check_cuda(
                // SAFETY: each token `s * 5 + j` attends only to `window_kv[slot_s]` and its own
                // `self_kv[s * 5 .. s * 5 + 5]` via `d_topk_idxs` with `max_comp_len = 0`.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                        bs.q.as_ptr(),
                        window_kv_ptr,
                        dsp.self_kv.as_ptr(),
                        dsp.d_batch_draft_slots.as_ptr(),
                        layer.attn_sink.as_ptr(),
                        dsp.d_topk_idxs.as_ptr(),
                        rope_ptr,
                        dsp.d_batch_draft_pos.as_ptr(),
                        count_i32(b),
                        count_i32(ds41::NUM_ATTENTION_HEADS),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(ds41::O_GROUPS),
                        count_i32(WINDOW_RING_CAP),
                        0, // comp_kv_seq = dsp.self_kv directly, indexed per-stream via topk_idxs!
                        count_i32(ds41::SLIDING_WINDOW + block),
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        s,
                    )
                },
                "dspark_batch_mla",
            )?;
            let hc_attn_rc = if use_small_b {
                // SAFETY: `h_a`, `pm_b`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`;
                // fused kernel is used only when `b <= 16`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            } else {
                // SAFETY: `h_a`, `pm_b`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            };
            check_cuda(hc_attn_rc, "dspark_batch_hc_attn_aux")?;
            self.ev_join_attn.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `wo_a` and `bs.o_lora` (`[40, 8192]`) are live buffers owned by this runner.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        bs.o_lora.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::O_GROUPS),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                        s,
                    )
                },
                "dspark_batch_wo_a",
            )?;
            check_cuda(
                // SAFETY: `bs.o_lora`, `wo_b`, and `bs.sub_out` (`[40, 5120]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        bs.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        bs.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        s,
                    )
                },
                "dspark_batch_wo_b",
            )?;
            self.ev_join_attn.wait_on(stream)?;

            // Fused hc_post_attn + hc_pre_ffn_norm (+ write moe_f16 + act_fp8_aux for shared_w13_aux!)
            check_cuda(
                // SAFETY: all `bs.*` buffers are sized for `b <= 40`; `moe_a_f16` holds `64 * 6 * 5120`.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        bs.sub_out.as_ptr(),
                        std::ptr::null_mut(),
                        h_a,
                        bs.post_mix.as_ptr(),
                        bs.comb_mix.as_ptr(),
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        bs.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        0,
                        0,
                        3, // write moe_f16 + act_fp8_aux!
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_batch_hc_post_attn_pre_ffn",
            )?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;

            // Shared expert (sliced 1/N per GPU!) + hc_ffn_mixes on aux_stream || 128-expert top-3 MoE on main stream
            check_cuda(
                // SAFETY: `shared_w13` and `bs.ffn_gate` (`[40, 4608]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        bs.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_shared_w13_aux",
            )?;
            check_cuda(
                // SAFETY: `bs.ffn_gate` holds `b <= 40` rows; `act_fp8_aux` is sized for `M <= 8192`.
                unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        bs.ffn_gate.as_ptr(),
                        count_i32(b),
                        count_i32(layer.shared_w2.k),
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_shared_swiglu_aux",
            )?;
            check_cuda(
                // SAFETY: `shared_w2` and `bs.sub_out` (`[40, 5120]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        bs.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_shared_w2_aux",
            )?;
            let hc_ffn_rc = if use_small_b {
                // SAFETY: `h_b`, `pm_a`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`;
                // fused kernel is used only when `b <= 16`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            } else {
                // SAFETY: `h_b`, `pm_a`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            };
            check_cuda(hc_ffn_rc, "dspark_batch_hc_ffn_aux")?;
            self.ev_join_ffn.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `bs.h_norm` (`[40, 5120]`), `gate_weight` (`[128, 5120]`), and
                // `bs.gate_logits` (`[40, 128]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        bs.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        bs.gate_logits.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        d,
                        s,
                    )
                },
                "dspark_batch_gate_proj",
            )?;
            check_cuda(
                // SAFETY: `bs.gate_logits`, `gate_bias`, `bs.moe_weights`, `bs.moe_indices` are sized for `b <= 40`.
                unsafe {
                    ffi::ds_moe_gate_topk(
                        bs.gate_logits.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        bs.moe_weights.as_ptr().cast_mut(),
                        bs.moe_indices.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        ds41::ROUTED_SCALING_FACTOR,
                        s,
                    )
                },
                "dspark_batch_gate_topk",
            )?;
            check_cuda(
                // SAFETY: `moe_a_f16` was pre-populated by `ds_hc_post_pre_rmsnorm_5120_bf16(..., out_extra=3)`.
                // For `b <= 16` and single-GPU, writes deterministic direct partials to `self.scratch.moe_w2_partial_f32`;
                // for `b > 16` or `ep_size > 1`, writes `bs.sub_out_f32` (`[40, 5120]`).
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        if use_small_b {
                            std::ptr::null()
                        } else {
                            bs.h_norm.as_ptr()
                        },
                        layer.expert_ptr_table.as_ptr(),
                        bs.moe_indices.as_ptr(),
                        bs.moe_weights.as_ptr(),
                        bs.moe_act.as_ptr().cast_mut(),
                        if use_small_b && self.ep_size <= 1 {
                            std::ptr::null_mut()
                        } else {
                            bs.sub_out_f32.as_ptr().cast_mut()
                        },
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        d,
                        count_i32(self.expert_layout.local_inter),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "dspark_batch_moe_forward",
            )?;
            self.ev_join_ffn.wait_on(stream)?;
            if self.ep_size > 1 {
                check_cuda(
                    // SAFETY: direct PCIe P2P AllReduce across all `ep_size` GPUs (each folds 1/N shared + local routed).
                    unsafe {
                        ffi::ds_p2p_allreduce_add_f32_to_bf16(
                            count_i32(self.ep_rank),
                            bs.sub_out.as_ptr(),
                            bs.sub_out_f32.as_ptr(),
                            bs.sub_out.as_ptr().cast_mut(),
                            count_i32(b * ds41::HIDDEN_SIZE),
                            s,
                        )
                    },
                    "dspark_batch_ep_p2p_allreduce",
                )?;
            }

            let is_last = m_lid + 1 == dsp.layers.len();
            let norm_w = if is_last {
                dsp.final_norm.as_ptr()
            } else {
                dsp.layers[m_lid + 1].attn_norm.as_ptr()
            };
            let out_extra = if is_last { 0 } else { 2 };
            check_cuda(
                // SAFETY: `bs.sub_out`, `moe_out_f32`, `h_b`, `bs.post_mix`, `bs.comb_mix`, `h_a`, `pm_a`,
                // and `bs.h_norm` are all live buffers sized for `b <= 40`.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        bs.sub_out.as_ptr(),
                        if self.ep_size > 1 {
                            std::ptr::null_mut()
                        } else if use_small_b {
                            self.scratch.moe_w2_partial_f32.as_ptr().cast_mut()
                        } else {
                            bs.sub_out_f32.as_ptr().cast_mut()
                        },
                        h_b,
                        bs.post_mix.as_ptr(),
                        bs.comb_mix.as_ptr(),
                        h_a,
                        pm_a,
                        norm_w,
                        bs.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        if self.ep_size > 1 {
                            0
                        } else if use_small_b {
                            2
                        } else {
                            1
                        },
                        if self.ep_size > 1 || !use_small_b {
                            0
                        } else {
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK)
                        },
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_batch_hc_post_ffn_pre_next",
            )?;
        }

        if let Some(ref head) = self.head_weight {
            let vocab = ds41::VOCAB_SIZE;
            let logits_dst = dsp.draft_logits_batch.as_ptr().cast_mut();
            if self.ep_size > 1
                && let Some(ref local_logits) = self.head_local_logits
            {
                self.record_dspark_lm_head_gemm(
                    bs.h_norm.as_ptr(),
                    head.as_ptr(),
                    local_logits.as_ptr().cast_mut(),
                    b,
                    self.head_local_vocab,
                    math.samples(),
                    "dspark_batch_lm_head_sharded",
                    stream,
                )?;
                check_cuda(
                    // SAFETY: slot 2 is Rank 0's registered `dsp.draft_logits_batch`.
                    unsafe {
                        ffi::ds_p2p_gather_vocab_f32(
                            count_i32(self.ep_rank),
                            2,
                            local_logits.as_ptr(),
                            count_i32(b),
                            count_i32(self.head_vocab_offset),
                            count_i32(self.head_local_vocab),
                            count_i32(vocab),
                            s,
                        )
                    },
                    "dspark_batch_lm_head_p2p_gather",
                )?;
            } else {
                self.record_dspark_lm_head_gemm(
                    bs.h_norm.as_ptr(),
                    head.as_ptr(),
                    logits_dst,
                    b,
                    vocab,
                    math.samples(),
                    "dspark_batch_lm_head",
                    stream,
                )?;
            }
            if self.ep_rank == 0 {
                let markov_head_full = dsp.markov_head_full_ptr();
                let row_stride = count_i32(block * vocab);
                let tok_stride = count_i32(block + 1);
                let rng_stride = count_i32(block);
                let n_steps = k_steps.min(block);
                for step in 0..n_steps {
                    // SAFETY: `step < 5` and stream `s < nb <= 8` accesses `step + s * 5 < 40`.
                    let logits_step = unsafe { logits_dst.add(step * vocab) };
                    // SAFETY: `d_batch_out_ids` is `[8 * 6]`; stream `s` reads `s * 6 + step` and writes `s * 6 + step + 1`.
                    let prev_toks = unsafe { dsp.d_batch_out_ids.as_ptr().add(step) };
                    // SAFETY: `step + 1 <= 5`, so `s * 6 + step + 1 < 48`.
                    let out_toks = unsafe { dsp.d_batch_out_ids.as_ptr().cast_mut().add(step + 1) };
                    // SAFETY: `d_batch_prob_rng_u` is `[8 * 5]`; stream `s` reads `s * 5 + step < 40`.
                    let rng_step = unsafe { dsp.d_batch_prob_rng_u.as_ptr().add(step) };
                    if math.samples() {
                        check_cuda(
                            // SAFETY: saves `DsDistMeta` directly into `g_mb_ws->meta[24 + s * block + step]`
                            // (`<= 111 < MB_MAX_ROWS = 128`), matching `ds_dspark_reject_sample_k_reuse_f32`.
                            unsafe {
                                ffi::ds_dspark_markov_add_sample_save_meta_batch_f32(
                                    logits_step,
                                    dsp.markov_embed.as_ptr(),
                                    markov_head_full,
                                    prev_toks,
                                    dsp.d_batch_prob_temp.as_ptr(),
                                    dsp.d_batch_prob_top_p.as_ptr(),
                                    rng_step,
                                    out_toks,
                                    count_i32(nb),
                                    row_stride,
                                    tok_stride,
                                    rng_stride,
                                    count_i32(vocab),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    count_i32(super::DSPARK_BATCH_META_BASE + step),
                                    count_i32(block),
                                    s,
                                )
                            },
                            "dspark_batch_markov_prob_step",
                        )?;
                    } else {
                        check_cuda(
                            // SAFETY: batched greedy Markov add + argmax over `nb <= 8` strided streams.
                            unsafe {
                                ffi::ds_dspark_markov_add_argmax_batch_f32(
                                    logits_step,
                                    dsp.markov_embed.as_ptr(),
                                    markov_head_full,
                                    prev_toks,
                                    out_toks,
                                    count_i32(nb),
                                    row_stride,
                                    tok_stride,
                                    count_i32(vocab),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    s,
                                )
                            },
                            "dspark_batch_markov_step",
                        )?;
                    }
                }
                if let Some(ref conf_w) = dsp.confidence_weight {
                    check_cuda(
                        // SAFETY: `h_a` (`[40, 4, 5120]`), `pm_a` (`[40, 4]`), `d_batch_out_ids` (`[8 * 6]`),
                        // `conf_w`, and `d_batch_confidence` (`[40]`) are live buffers owned by this runner.
                        unsafe {
                            ffi::ds_dspark_confidence_hc_batch_f32(
                                h_a,
                                pm_a,
                                dsp.markov_embed.as_ptr(),
                                dsp.d_batch_out_ids.as_ptr(),
                                conf_w.as_ptr(),
                                dsp.d_batch_confidence.as_ptr().cast_mut(),
                                count_i32(nb),
                                count_i32(n_steps),
                                count_i32(block),
                                tok_stride,
                                d,
                                hc,
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                count_i32(vocab),
                                1.0,
                                s,
                            )
                        },
                        "dspark_batch_confidence_hc",
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Generate `nb` concurrent streams' draft tokens and confidences in ONE batched `nb x 5`
    /// `DSpark`-5 CUDA graph launch, reading the 3-layer MTP weights and `lm_head` once per round.
    ///
    /// Supports all-greedy, all-stochastic, and mixed greedy/stochastic batches with exact
    /// per-stream sampling and direct `DsDistMeta` population for `ds_dspark_reject_sample_k_reuse_f32`.
    ///
    /// # Errors
    ///
    /// Returns an error if `items.len()` is outside `2..=8`, any token is out of vocab bounds,
    /// `DSpark` is not loaded, or CUDA capture/launch/sync fails.
    #[expect(
        clippy::too_many_lines,
        reason = "one linear UVA staging -> graph launch/capture -> draft & confidence readback sequence"
    )]
    pub fn dspark_draft_batch(
        &mut self,
        items: &mut [DsparkBatchItem],
        max_extra: &[usize],
    ) -> Result<DsparkBatchDraftOutput> {
        self.dspark_draft_batch_k(items, max_extra, ds41::DSPARK_BLOCK_SIZE)
    }

    /// Generate `nb` concurrent streams' draft tokens up to `draft_k` (`1..=7`) and confidences.
    #[expect(
        clippy::too_many_lines,
        reason = "one linear UVA staging -> graph launch/capture -> draft & confidence readback sequence"
    )]
    pub fn dspark_draft_batch_k(
        &mut self,
        items: &mut [DsparkBatchItem],
        max_extra: &[usize],
        draft_k: usize,
    ) -> Result<DsparkBatchDraftOutput> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        if self.dp_attn_enabled {
            return self.dspark_draft_batch_dp(items, max_extra, draft_k);
        }
        let nb = items.len();
        ensure!(
            (2..=DSPARK_MAX_BATCH_STREAMS).contains(&nb),
            "dspark_draft_batch nb ({nb}) must be in 2..={DSPARK_MAX_BATCH_STREAMS}"
        );
        ensure!(max_extra.len() == nb, "max_extra length mismatch");
        for (s_idx, it) in items.iter().enumerate() {
            ensure!(
                id_usize(it.tok_cur) < ds41::VOCAB_SIZE,
                "dspark_draft_batch items[{s_idx}].tok_cur ({:#x}) out of vocab bounds [0, {})",
                it.tok_cur,
                ds41::VOCAB_SIZE
            );
        }
        self.flush_pending_dspark_seed()?;
        let batch_slots: Vec<i32> = items.iter().map(|it| it.seq_slot).collect();
        self.wait_pending_prefix_save_for_slots(&batch_slots)?;
        let any_stochastic = items.iter().any(|it| it.temperature > 1e-4);
        let math = if any_stochastic {
            DsparkDraftMath::Probabilistic
        } else {
            DsparkDraftMath::Greedy
        };
        let ks = if any_stochastic {
            let max_cap = max_extra
                .iter()
                .copied()
                .max()
                .unwrap_or(draft_k)
                .min(draft_k);
            self.dspark_controller.choose_batch_draft_k(max_cap)
        } else {
            draft_k.clamp(1, MAX_K)
        };
        let block = if any_stochastic {
            MAX_K
        } else {
            dspark_block_for_k(ks)
        };
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_batch_draft_tids.as_mut_slice();
            let pos = dsp.d_batch_draft_pos.as_mut_slice();
            let slots = dsp.d_batch_draft_slots.as_mut_slice();
            let start_pos = dsp.d_batch_start_pos.as_mut_slice();
            let out_ids = dsp.d_batch_out_ids.as_mut_slice();
            let temps = dsp.d_batch_prob_temp.as_mut_slice();
            let top_ps = dsp.d_batch_prob_top_p.as_mut_slice();
            let rng_u = dsp.d_batch_prob_rng_u.as_mut_slice();
            for (s_idx, it) in items.iter_mut().enumerate() {
                let sp = count_i32(it.pos - 1);
                let base = s_idx * block;
                tids[base] = it.tok_cur;
                for j in 1..block {
                    tids[base + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                }
                for j in 0..block {
                    pos[base + j] = sp + 1 + count_i32(j);
                    slots[base + j] = it.seq_slot;
                }
                start_pos[s_idx] = sp;
                out_ids[s_idx * (block + 1)] = it.tok_cur;
                if any_stochastic {
                    temps[s_idx] = it.temperature;
                    top_ps[s_idx] = it.top_p;
                    for j in 0..block {
                        rng_u[base + j] = if it.temperature > 1e-4 {
                            next_uniform_f32(&mut it.rng_state)
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        if self.ep_pool.is_some() {
            let b = nb * block;
            let (tids_v, pos_v, slots_v, sp_v) = {
                let dsp = self.dspark();
                (
                    dsp.d_batch_draft_tids.as_slice()[..b].to_vec(),
                    dsp.d_batch_draft_pos.as_slice()[..b].to_vec(),
                    dsp.d_batch_draft_slots.as_slice()[..b].to_vec(),
                    dsp.d_batch_start_pos.as_slice()[..nb].to_vec(),
                )
            };
            if let Some(ref mut pool) = self.ep_pool {
                pool.dispatch(|_| super::ep_mesh::EpCommand::DsparkDraftBatch {
                    nb,
                    k_steps: ks,
                    is_prob: any_stochastic,
                    tids: tids_v.clone(),
                    pos: pos_v.clone(),
                    slots: slots_v.clone(),
                    start_pos: sp_v.clone(),
                });
            }
        }

        match math {
            DsparkDraftMath::Greedy => {
                let gkey = nb * 16 + block;
                let has_graph = self.dspark().draft_batch_greedy_graphs.contains_key(&gkey);
                if has_graph {
                    self.dspark().draft_batch_greedy_graphs[&gkey].launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_batch(nb, math, ks, &self.stream)?;
                    self.stream.sync()?;
                    let graph = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_batch(nb, math, ks, st)
                    })?;
                    self.dspark_mut()
                        .draft_batch_greedy_graphs
                        .insert(gkey, graph);
                }
            }
            DsparkDraftMath::Probabilistic => {
                let key = (nb, ks);
                let has_graph = self.dspark().draft_batch_prob_graphs.contains_key(&key);
                if has_graph {
                    self.dspark().draft_batch_prob_graphs[&key].launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_batch(nb, math, ks, &self.stream)?;
                    self.stream.sync()?;
                    let graph = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_batch(nb, math, ks, st)
                    })?;
                    self.dspark_mut().draft_batch_prob_graphs.insert(key, graph);
                }
            }
        }
        if let Some(ref pool) = self.ep_pool {
            pool.wait_all()?;
        }

        let mut all_drafts = Vec::with_capacity(nb);
        let mut raw_confs = Vec::with_capacity(nb);
        let has_conf = self.dspark().confidence_weight.is_some();
        {
            let dsp = self.dspark_mut();
            let out = dsp.d_batch_out_ids.as_slice();
            let conf_sl = dsp.d_batch_confidence.as_slice();
            let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
            for s_idx in 0..nb {
                let o_base = s_idx * (block + 1) + 1;
                let mut d = [0u32; MAX_K];
                d[..ks].copy_from_slice(&out[o_base..o_base + ks]);
                b_ids[s_idx * MAX_K..s_idx * MAX_K + ks].copy_from_slice(&d[..ks]);
                all_drafts.push(d);

                let mut rc = [0.0f32; MAX_K];
                if has_conf {
                    let c_base = s_idx * block;
                    rc[..ks].copy_from_slice(&conf_sl[c_base..c_base + ks]);
                } else {
                    rc[..ks].fill(1.0);
                }
                raw_confs.push(rc);
            }
        }
        for d in &all_drafts {
            self.validate_output_tokens("dspark_draft_batch", &d[..ks])?;
        }
        Ok((all_drafts, raw_confs))
    }

    /// Worker-rank execution of single-stream B=5/B=7 DSpark draft (runs MTP layers 0..2,
    /// sharded `lm_head`, and sharded greedy Markov argmax in P2P lockstep with Rank 0).
    pub(super) fn worker_dspark_draft_single(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        is_prob: bool,
        k_steps: usize,
    ) -> Result<()> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        if self.dspark.is_none() {
            return Ok(());
        }
        self.flush_pending_dspark_seed()?;
        let ks = if is_prob {
            match k_steps {
                1 => 1,
                2 => 2,
                3 => 3,
                6 | 7 => 7,
                8 | 9 => 9,
                k if k >= 10 => MAX_K,
                _ => ds41::DSPARK_BLOCK_SIZE,
            }
        } else {
            dspark_block_for_k(k_steps)
        };
        let b = dspark_block_for_k(ks);
        let (dp_owner, local_slot) = self.dp_slot_owner(usize::try_from(seq_slot).unwrap_or(0));
        let eff_slot = if self.dp_attn_enabled {
            count_i32(local_slot)
        } else {
            seq_slot
        };
        {
            let dsp = self.dspark_mut();
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for tid in tids.iter_mut().take(b).skip(1) {
                *tid = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..b {
                pos[i] = start_pos + 1 + count_i32(i);
                slots[i] = eff_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let math = if is_prob {
            DsparkDraftMath::Probabilistic
        } else {
            DsparkDraftMath::Greedy
        };
        if !is_prob {
            if self.dp_attn_enabled {
                let gkey = (dp_owner, b);
                let has_graph = self
                    .dp_scratch
                    .as_ref()
                    .is_some_and(|d| d.draft_graphs.contains_key(&gkey));
                if has_graph {
                    self.dp_scratch.as_ref().expect("dp_scratch").draft_graphs[&gkey]
                        .launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_inner(Some(dp_owner), math, b, b, &self.stream)?;
                    self.stream.sync()?;
                    let g = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_inner(Some(dp_owner), math, b, b, st)
                    })?;
                    if let Some(ref mut dp) = self.dp_scratch {
                        dp.draft_graphs.insert(gkey, g);
                    }
                }
            } else if self.dspark().draft_graphs.contains_key(&b) {
                self.dspark().draft_graphs[&b].launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                self.record_dspark_draft(math, b, b, &self.stream)?;
                self.stream.sync()?;
                let g = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft(math, b, b, st)
                })?;
                self.dspark_mut().draft_graphs.insert(b, g);
            }
        } else if self.dp_attn_enabled {
            let pkey = (dp_owner, ks);
            let has_graph = self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.draft_prob_graphs.contains_key(&pkey));
            if has_graph {
                self.dp_scratch
                    .as_ref()
                    .expect("dp_scratch")
                    .draft_prob_graphs[&pkey]
                    .launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                self.record_dspark_draft_inner(Some(dp_owner), math, b, ks, &self.stream)?;
                self.stream.sync()?;
                let g = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft_inner(Some(dp_owner), math, b, ks, st)
                })?;
                if let Some(ref mut dp) = self.dp_scratch {
                    dp.draft_prob_graphs.insert(pkey, g);
                }
            }
        } else if self.dspark().draft_prob_graphs.contains_key(&ks) {
            self.dspark().draft_prob_graphs[&ks].launch(&self.stream)?;
            self.stream.sync()?;
        } else {
            self.record_dspark_draft(math, b, ks, &self.stream)?;
            self.stream.sync()?;
            let g = CudaGraphExec::capture(&self.stream, |st| {
                self.record_dspark_draft(math, b, ks, st)
            })?;
            self.dspark_mut().draft_prob_graphs.insert(ks, g);
        }
        Ok(())
    }

    /// Worker-rank execution of batched `nb x block` DSpark draft in P2P lockstep with Rank 0.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors DsparkDraftBatch command fields"
    )]
    pub(super) fn worker_dspark_draft_batch(
        &mut self,
        nb: usize,
        k_steps: usize,
        is_prob: bool,
        tids: &[u32],
        pos: &[i32],
        slots: &[i32],
        start_pos: &[i32],
    ) -> Result<()> {
        if self.dspark.is_none() {
            return Ok(());
        }
        self.flush_pending_dspark_seed()?;
        let block = if is_prob {
            crate::dspark_control::DSPARK_MAX_K
        } else {
            dspark_block_for_k(k_steps)
        };
        let b = nb * block;
        {
            let dsp = self.dspark_mut();
            dsp.d_batch_draft_tids.as_mut_slice()[..b].copy_from_slice(&tids[..b]);
            dsp.d_batch_draft_pos.as_mut_slice()[..b].copy_from_slice(&pos[..b]);
            dsp.d_batch_draft_slots.as_mut_slice()[..b].copy_from_slice(&slots[..b]);
            dsp.d_batch_start_pos.as_mut_slice()[..nb].copy_from_slice(&start_pos[..nb]);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let math = if is_prob {
            DsparkDraftMath::Probabilistic
        } else {
            DsparkDraftMath::Greedy
        };
        match math {
            DsparkDraftMath::Greedy => {
                let gkey = nb * 16 + block;
                if self.dspark().draft_batch_greedy_graphs.contains_key(&gkey) {
                    self.dspark().draft_batch_greedy_graphs[&gkey].launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_batch(nb, math, k_steps, &self.stream)?;
                    self.stream.sync()?;
                    let g = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_batch(nb, math, k_steps, st)
                    })?;
                    self.dspark_mut().draft_batch_greedy_graphs.insert(gkey, g);
                }
            }
            DsparkDraftMath::Probabilistic => {
                let key = (nb, k_steps);
                if self.dspark().draft_batch_prob_graphs.contains_key(&key) {
                    self.dspark().draft_batch_prob_graphs[&key].launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_batch(nb, math, k_steps, &self.stream)?;
                    self.stream.sync()?;
                    let g = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_batch(nb, math, k_steps, st)
                    })?;
                    self.dspark_mut().draft_batch_prob_graphs.insert(key, g);
                }
            }
        }
        Ok(())
    }

    /// Computes `(use_direct_prob_buf, chunk_streams)` for the sharded `lm_head` + Markov loop in
    /// `record_dspark_draft_batch_dp` and its `cuBLASLt` pre-warming loops.
    ///
    /// - Single-chunk stochastic batches (`math.samples() && draft_stream_off == 0 && nb_global <= min(128, prob_cap)`)
    ///   write straight into `dp_prob_draft_local_logits` in 1 chunk (zero verify recompute for `C = 1..=128`).
    /// - All other batches (greedy AND high-C stochastic `C = 129..=1024`) write into `dp.local_logits`
    ///   (`1,024` rows, 100% free during drafting), slashing `lm_head` + Markov chunks ~3x
    ///   (`204` streams/chunk at `block = 5`, `146` at `block = 7`, capped at `DSPARK_DP_CHUNK_MAX_STREAMS = 256`).
    #[inline]
    fn dspark_dp_lm_head_chunk_plan(
        &self,
        nb_global: usize,
        block: usize,
        math: DsparkDraftMath,
        draft_stream_off: usize,
    ) -> (bool, usize) {
        let lv = self.head_local_vocab.max(1);
        let blk = block.max(1);
        let prob_cap_streams = self
            .dspark
            .as_ref()
            .and_then(|d| d.dp_prob_draft_local_logits.as_ref())
            .map_or(0, |buf| (buf.len() / lv) / blk);
        let use_direct_prob_buf = math.samples()
            && draft_stream_off == 0
            && nb_global <= super::DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS
            && nb_global <= prob_cap_streams;
        let chunk_streams = if use_direct_prob_buf {
            super::DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS
                .min(prob_cap_streams)
                .max(1)
        } else {
            let dp_local_logits_rows = self
                .dp_scratch
                .as_ref()
                .map_or(super::DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS * blk, |dp| {
                    dp.local_logits.len() / lv
                });
            (dp_local_logits_rows / blk).clamp(1, super::DSPARK_DP_CHUNK_MAX_STREAMS)
        };
        (use_direct_prob_buf, chunk_streams)
    }

    /// Wave 58A: Maximum per-rank local draft tokens runnable in ONE single DP `DSpark` MTP pass
    /// by reusing idle main `ScratchBuffers` (`attn_strip_cap = 1,280` on 4x 96 GiB -> all `1,024`
    /// streams x `block = 5` draft in 1 single 100%-CUDA-graphed pass!).
    #[inline]
    pub(crate) fn dspark_dp_max_local_tokens(&self) -> usize {
        let dsp = self.dspark();
        let self_kv_cap = dsp.self_kv.len() / COMP_KV_BYTES;
        let topk_cap =
            dsp.d_topk_idxs.len() / (ds41::SLIDING_WINDOW + crate::dspark_control::DSPARK_MAX_K);
        let init_cap = dsp.batch_scratch.d_init_pre.len() / ds41::HC_MULT;
        self.scratch
            .attn_strip_cap
            .min(self_kv_cap)
            .min(topk_cap)
            .min(init_cap)
    }

    /// Wave 67B: Pre-warms DSpark dense (`wq_b`, `wo_b`, `shared_w13_full`, `shared_w2_full`,
    /// `gate_weight`) cuBLASLt plans (both WHT-16 NVFP4 and MXFP8, even when backbone MXFP8 was
    /// dropped via `SAGE_DENSE_WHT16_DROP_FP8=1`) on idle `self.stream` + `self.aux_stream`
    /// BEFORE `ep_barrier` and CUDA Graph capture.
    #[expect(
        clippy::too_many_lines,
        reason = "one linear per-shape cuBLASLt plan warmup sequence across DSpark dense GEMMs on stream and aux_stream"
    )]
    fn warm_dspark_dp_dense_plans(&mut self, local_b: usize) -> Result<()> {
        if local_b == 0 {
            return Ok(());
        }
        let already_warmed = self
            .dspark
            .as_ref()
            .is_none_or(|d| d.warmed_dspark_local_b.contains(&local_b));
        if already_warmed {
            return Ok(());
        }
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let Some(l0) = dsp.layers.first() else {
            return Ok(());
        };
        let Some(ref dp) = self.dp_scratch else {
            return Ok(());
        };
        let bs = &self.scratch;
        let b = count_i32(local_b);
        let d = count_i32(ds41::HIDDEN_SIZE);
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let s = self.stream.raw();
        let aux = self.aux_stream.raw();
        let group_in_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS;
        if let Some(nv) = l0.wq_a_kv.nvfp4_for_m(local_b) {
            // SAFETY: idle scratch warmup sized for `local_b <= attn_strip_cap`.
            let _ = unsafe {
                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                    bs.h_norm.as_ptr(),
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    bs.qr.as_ptr().cast_mut(),
                    b,
                    count_i32(l0.wq_a_kv.n),
                    count_i32(l0.wq_a_kv.k),
                    nv.alpha,
                    s,
                )
            };
        } else if !l0.wq_a_kv.weight.is_empty() {
            // SAFETY: idle scratch warmup sized for `local_b <= attn_strip_cap`.
            let _ = unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    bs.h_norm.as_ptr(),
                    l0.wq_a_kv.weight.as_ptr(),
                    l0.wq_a_kv.scale_swizzled.as_ptr(),
                    bs.qr.as_ptr().cast_mut(),
                    b,
                    count_i32(l0.wq_a_kv.n),
                    count_i32(l0.wq_a_kv.k),
                    s,
                )
            };
        }
        if let Some(nv) = l0.wq_b.nvfp4_for_m(local_b) {
            // SAFETY: idle scratch warmup sized for `local_b <= attn_strip_cap`.
            let _ = unsafe {
                ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                    bs.qr.as_ptr(),
                    qr_kv_stride,
                    l0.q_norm.as_ptr(),
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    bs.q.as_ptr().cast_mut(),
                    b,
                    count_i32(l0.wq_b.n),
                    count_i32(l0.wq_b.k),
                    ds41::RMS_NORM_EPS,
                    nv.alpha,
                    s,
                )
            };
        } else if !l0.wq_b.weight.is_empty() {
            // SAFETY: idle scratch warmup sized for `local_b <= attn_strip_cap`.
            let _ = unsafe {
                ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                    bs.qr.as_ptr(),
                    qr_kv_stride,
                    l0.q_norm.as_ptr(),
                    l0.wq_b.weight.as_ptr(),
                    l0.wq_b.scale_swizzled.as_ptr(),
                    bs.q.as_ptr().cast_mut(),
                    b,
                    count_i32(l0.wq_b.n),
                    count_i32(l0.wq_b.k),
                    ds41::RMS_NORM_EPS,
                    s,
                )
            };
        }
        if let Some(nv) = l0.wo_a.nvfp4_for_m(local_b) {
            // SAFETY: idle scratch warmup sized for `local_b <= attn_strip_cap`; for `local_b <= 2048`
            // `ds_cublaslt_grouped_wo_a_wht16_nvfp4` populates valid scales in `act_fp8/act_sf` and
            // warms the exact same `ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant` batched plan.
            let _ = unsafe {
                ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                    bs.q.as_ptr(),
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    bs.o_lora.as_ptr().cast_mut(),
                    b,
                    count_i32(ds41::O_GROUPS),
                    count_i32(ds41::O_LORA_RANK),
                    count_i32(group_in_dim),
                    nv.alpha,
                    s,
                )
            };
        } else if !l0.wo_a.weight.is_empty() {
            // SAFETY: idle scratch warmup sized for `local_b <= attn_strip_cap`.
            let _ = unsafe {
                ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                    l0.wo_a.weight.as_ptr(),
                    l0.wo_a.scale_swizzled.as_ptr(),
                    bs.o_lora.as_ptr().cast_mut(),
                    b,
                    count_i32(ds41::O_GROUPS),
                    count_i32(ds41::O_LORA_RANK),
                    count_i32(group_in_dim),
                    s,
                )
            };
        }
        if let Some(nv) = l0.wo_b.nvfp4_for_m(local_b) {
            // SAFETY: idle scratch warmup sized for `local_b <= attn_strip_cap`.
            let _ = unsafe {
                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                    bs.o_lora.as_ptr(),
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    bs.sub_out.as_ptr().cast_mut(),
                    b,
                    count_i32(l0.wo_b.n),
                    count_i32(l0.wo_b.k),
                    nv.alpha,
                    s,
                )
            };
        } else if !l0.wo_b.weight.is_empty() {
            // SAFETY: idle scratch warmup sized for `local_b <= attn_strip_cap`.
            let _ = unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    bs.o_lora.as_ptr(),
                    l0.wo_b.weight.as_ptr(),
                    l0.wo_b.scale_swizzled.as_ptr(),
                    bs.sub_out.as_ptr().cast_mut(),
                    b,
                    count_i32(l0.wo_b.n),
                    count_i32(l0.wo_b.k),
                    s,
                )
            };
        }
        if local_b > 8 {
            // SAFETY: idle scratch warmup sized for `local_b <= local_step_cap`.
            let _ = unsafe {
                ffi::ds_cublaslt_bf16_gemm_f32(
                    bs.h_norm.as_ptr(),
                    l0.gate_weight.as_ptr(),
                    bs.gate_logits.as_ptr().cast_mut(),
                    b,
                    count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                    d,
                    s,
                )
            };
        }
        if let (Some(sw13), Some(sw2)) = (l0.shared_w13_full.as_ref(), l0.shared_w2_full.as_ref()) {
            if let Some(nv) = sw13.nvfp4_for_m(local_b) {
                // SAFETY: `aux_stream` writes disjoint `dp.ffn_gate`; both streams sync below.
                let _ = unsafe {
                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                        bs.h_norm.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        dp.ffn_gate.as_ptr().cast_mut(),
                        b,
                        count_i32(sw13.n),
                        count_i32(sw13.k),
                        nv.alpha,
                        aux,
                    )
                };
            } else if local_b > 1 && !sw13.weight.is_empty() {
                // SAFETY: `aux_stream` writes disjoint `dp.ffn_gate`; both streams sync below.
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                        bs.h_norm.as_ptr(),
                        sw13.weight.as_ptr(),
                        sw13.scale_swizzled.as_ptr(),
                        dp.ffn_gate.as_ptr().cast_mut(),
                        b,
                        count_i32(sw13.n),
                        count_i32(sw13.k),
                        aux,
                    )
                };
            }
            if let Some(nv) = sw2.nvfp4_for_m(local_b) {
                // SAFETY: idle `dp.ffn_gate` warmup into `act_fp8_aux`/`act_sf_aux`.
                let _ = unsafe {
                    ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                        dp.ffn_gate.as_ptr(),
                        b,
                        count_i32(sw2.k),
                        ds41::SWIGLU_LIMIT,
                        aux,
                    )
                };
                // SAFETY: `aux_stream` writes disjoint `dp.sub_out`; both streams sync below.
                let _ = unsafe {
                    ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        dp.sub_out.as_ptr().cast_mut(),
                        b,
                        count_i32(sw2.n),
                        count_i32(sw2.k),
                        nv.alpha,
                        aux,
                    )
                };
            } else if local_b > 1 && !sw2.weight.is_empty() {
                // SAFETY: idle `dp.ffn_gate` warmup into `act_fp8_aux`/`act_sf_aux`.
                let _ = unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        dp.ffn_gate.as_ptr(),
                        b,
                        count_i32(sw2.k),
                        ds41::SWIGLU_LIMIT,
                        aux,
                    )
                };
                // SAFETY: `aux_stream` writes disjoint `dp.sub_out`; both streams sync below.
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        sw2.weight.as_ptr(),
                        sw2.scale_swizzled.as_ptr(),
                        dp.sub_out.as_ptr().cast_mut(),
                        b,
                        count_i32(sw2.n),
                        count_i32(sw2.k),
                        aux,
                    )
                };
            }
        }
        self.stream.sync()?;
        self.aux_stream.sync()?;
        if let Some(ref mut dsp_mut) = self.dspark {
            dsp_mut.warmed_dspark_local_b.insert(local_b);
        }
        Ok(())
    }

    /// Records the arbitrary-N DP-Attention multi-stream `nb_global x 5` greedy DSpark-5 draft graph.
    ///
    /// Each GPU runs Attention & local HC updates ONLY on its own `local_nb * 5` rows directly on
    /// idle main `ScratchBuffers` (up to `attn_strip_cap = 1,280` local tokens/GPU -> 1 pass for
    /// `C = 1,024, block = 5`!), then participates in zero-contention `PCIe` Gen 5 Ring All-Gather /
    /// `EP=N` `MoE` + sliced shared / Ring Reduce-Scatter across all `nb_global * 5` rows, followed by
    /// vocab-sharded LM head + Rank 0 Markov & confidence.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "one complete CUDA-graph-capturable DP-Attention multi-stream DSpark-5 draft pass"
    )]
    fn record_dspark_draft_batch_dp(
        &self,
        local_nb: usize,
        nb_global: usize,
        rank_counts: &[i32; 16],
        block: usize,
        k_steps: usize,
        is_prob: bool,
        has_top_p: bool,
        draft_stream_off: usize,
        saved_k_stride: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for DP DSpark batch draft")?;
        let local_b = local_nb * block;
        let b_global = nb_global * block;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        // Wave 58A: Zero-VRAM Main-Scratch DSpark Batch Drafting — all 3 MTP layers run while
        // `self.scratch` is 100% idle, lifting per-rank single-pass draft capacity from `448` -> `1,280`!
        let bs = &self.scratch;
        let init_pre_ptr = dsp.batch_scratch.d_init_pre.as_ptr();
        let h_a = bs.h_hc.as_ptr().cast_mut();
        let h_b = bs.h_hc_alt.as_ptr().cast_mut();
        let pm_a = bs.pre_mix.as_ptr().cast_mut();
        let pm_b = bs.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();
        let use_small_local = local_b <= 16;
        let single_owner_tp = if nb_global == 1 && self.can_use_dspark_single_owner_tp(b_global) {
            (0..self.ep_size.min(16)).find(|&r| rank_counts[r] > 0)
        } else {
            None
        };

        if let Some(owner_rank) = single_owner_tp {
            let bufs = DsparkTpBufs {
                h_a,
                h_b,
                pm_a,
                pm_b,
                init_pre: init_pre_ptr,
                h_norm: bs.h_norm.as_ptr().cast_mut(),
                qr: bs.qr.as_ptr().cast_mut(),
                q: bs.q.as_ptr().cast_mut(),
                o_lora: bs.o_lora.as_ptr().cast_mut(),
                sub_out: bs.sub_out.as_ptr().cast_mut(),
                post_mix: bs.post_mix.as_ptr().cast_mut(),
                comb_mix: bs.comb_mix.as_ptr().cast_mut(),
                draft_tids: dsp.d_batch_draft_tids.as_ptr(),
                draft_pos: dsp.d_batch_draft_pos.as_ptr(),
                draft_slots: dsp.d_batch_draft_slots.as_ptr(),
                start_pos: dsp.d_batch_start_pos.as_ptr(),
                is_batch_topk: true,
            };
            self.record_dspark_single_owner_tp_layers(owner_rank, b_global, &bufs, stream)?;
        } else {
            if local_b > 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            pm_a.cast(),
                            init_pre_ptr.cast(),
                            local_b * ds41::HC_MULT * 4,
                            s,
                        )
                    },
                    "dp_dspark_batch_init_pre_mix",
                )?;
                if let Some(ref embed) = self.embed_weight {
                    check_cuda(
                        unsafe {
                            ffi::ds_embed_expand_hc_bf16(
                                dsp.d_batch_draft_tids.as_ptr(),
                                embed.as_ptr(),
                                h_a,
                                count_i32(local_b),
                                d,
                                hc,
                                s,
                            )
                        },
                        "dp_dspark_batch_embed_expand",
                    )?;
                }
                check_cuda(
                    unsafe {
                        ffi::ds_build_dspark_topk_idxs_batch(
                            dsp.d_batch_start_pos.as_ptr(),
                            dsp.d_topk_idxs.as_ptr().cast_mut(),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(block),
                            count_i32(local_nb),
                            s,
                        )
                    },
                    "dp_dspark_batch_topk_idxs",
                )?;
                let l0_wq_a_kv_nv = dsp.layers[0].wq_a_kv.nvfp4_for_m(local_b);
                check_cuda(
                    unsafe {
                        if l0_wq_a_kv_nv.is_some() {
                            ffi::ds_hc_pre_rmsnorm_bf16(
                                h_a,
                                pm_a,
                                dsp.layers[0].attn_norm.as_ptr(),
                                bs.h_norm.as_ptr().cast_mut(),
                                count_i32(local_b),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        } else {
                            ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                h_a,
                                pm_a,
                                dsp.layers[0].attn_norm.as_ptr(),
                                bs.h_norm.as_ptr().cast_mut(),
                                count_i32(local_b),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        }
                    },
                    "dp_dspark_batch_l0_pre_attn_norm",
                )?;
            }

            for (m_lid, layer) in dsp.layers.iter().enumerate() {
                let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * WIN_KV_BYTES;
                let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

                if local_b > 0 {
                    check_cuda(
                        unsafe {
                            if let Some(nv) = layer.wq_a_kv.nvfp4_for_m(local_b) {
                                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                    bs.h_norm.as_ptr(),
                                    nv.weight.as_ptr(),
                                    nv.scale_swizzled.as_ptr(),
                                    bs.qr.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(layer.wq_a_kv.n),
                                    count_i32(layer.wq_a_kv.k),
                                    nv.alpha,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                    layer.wq_a_kv.weight.as_ptr(),
                                    layer.wq_a_kv.scale_swizzled.as_ptr(),
                                    bs.qr.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(layer.wq_a_kv.n),
                                    count_i32(layer.wq_a_kv.k),
                                    s,
                                )
                            }
                        },
                        "dp_dspark_batch_wq_a_kv",
                    )?;
                    self.ev_fork_attn.record(stream)?;
                    self.ev_fork_attn.wait_on(&self.aux_stream)?;
                    let qr_kv_ptr = unsafe { bs.qr.as_ptr().add(ds41::Q_LORA_RANK) };
                    check_cuda(
                        unsafe {
                            ffi::ds_kv_norm_rope_write_strided_fp4(
                                qr_kv_ptr,
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                dsp.d_batch_draft_pos.as_ptr(),
                                dsp.self_kv.as_ptr().cast_mut(),
                                count_i32(local_b),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                self.aux_stream.raw(),
                            )
                        },
                        "dp_dspark_batch_self_kv_aux",
                    )?;
                    self.ev_join_kv.record(&self.aux_stream)?;

                    check_cuda(
                        // SAFETY: live device buffers sized for `local_b`; Wave 67B dispatches
                        // WHT-16 NVFP4 when `local_b >= dense_wht16_nvfp4_min_m()`.
                        unsafe {
                            if let Some(nv) = layer.wq_b.nvfp4_for_m(local_b) {
                                ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                                    bs.qr.as_ptr(),
                                    qr_kv_stride,
                                    layer.q_norm.as_ptr(),
                                    nv.weight.as_ptr(),
                                    nv.scale_swizzled.as_ptr(),
                                    bs.q.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(layer.wq_b.n),
                                    count_i32(layer.wq_b.k),
                                    ds41::RMS_NORM_EPS,
                                    nv.alpha,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                    bs.qr.as_ptr(),
                                    qr_kv_stride,
                                    layer.q_norm.as_ptr(),
                                    layer.wq_b.weight.as_ptr(),
                                    layer.wq_b.scale_swizzled.as_ptr(),
                                    bs.q.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(layer.wq_b.n),
                                    count_i32(layer.wq_b.k),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            }
                        },
                        "dp_dspark_batch_q_norm_wq_b",
                    )?;

                    self.ev_join_kv.wait_on(stream)?;
                    self.ev_fork_shared.record(stream)?;
                    self.ev_fork_shared.wait_on(&self.aux_stream)?;
                    let window_kv_ptr = unsafe { dsp.window_kv.as_ptr().add(win_off) };
                    let dsp_wo_a_nv = layer.wo_a.nvfp4_for_m(local_b);
                    let dsp_wo_a_nv_fused = dsp_wo_a_nv.is_some() && local_b <= 2048;
                    check_cuda(
                        unsafe {
                            if dsp_wo_a_nv_fused {
                                ffi::ds_sparse_mla_attn_rope_dual_qkv_nvfp4(
                                    bs.q.as_ptr(),
                                    window_kv_ptr,
                                    dsp.self_kv.as_ptr(),
                                    dsp.d_batch_draft_slots.as_ptr(),
                                    layer.attn_sink.as_ptr(),
                                    dsp.d_topk_idxs.as_ptr(),
                                    rope_ptr,
                                    dsp.d_batch_draft_pos.as_ptr(),
                                    count_i32(local_b),
                                    count_i32(ds41::NUM_ATTENTION_HEADS),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(ds41::O_GROUPS),
                                    count_i32(WINDOW_RING_CAP),
                                    0,
                                    count_i32(ds41::SLIDING_WINDOW + block),
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            } else if dsp_wo_a_nv.is_some() {
                                ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16(
                                    bs.q.as_ptr(),
                                    window_kv_ptr,
                                    dsp.self_kv.as_ptr(),
                                    dsp.d_batch_draft_slots.as_ptr(),
                                    layer.attn_sink.as_ptr(),
                                    dsp.d_topk_idxs.as_ptr(),
                                    rope_ptr,
                                    dsp.d_batch_draft_pos.as_ptr(),
                                    bs.q.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(ds41::NUM_ATTENTION_HEADS),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(WINDOW_RING_CAP),
                                    0,
                                    count_i32(ds41::SLIDING_WINDOW + block),
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            } else {
                                ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                                    bs.q.as_ptr(),
                                    window_kv_ptr,
                                    dsp.self_kv.as_ptr(),
                                    dsp.d_batch_draft_slots.as_ptr(),
                                    layer.attn_sink.as_ptr(),
                                    dsp.d_topk_idxs.as_ptr(),
                                    rope_ptr,
                                    dsp.d_batch_draft_pos.as_ptr(),
                                    count_i32(local_b),
                                    count_i32(ds41::NUM_ATTENTION_HEADS),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(ds41::O_GROUPS),
                                    count_i32(WINDOW_RING_CAP),
                                    0,
                                    count_i32(ds41::SLIDING_WINDOW + block),
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            }
                        },
                        "dp_dspark_batch_mla",
                    )?;
                    let hc_attn_rc = if use_small_local {
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                h_a,
                                layer.hc_attn_fn.as_ptr(),
                                layer.hc_attn_scale.as_ptr(),
                                layer.hc_attn_base.as_ptr(),
                                pm_b,
                                bs.post_mix.as_ptr().cast_mut(),
                                bs.comb_mix.as_ptr().cast_mut(),
                                mega_lid,
                                count_i32(local_b),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                self.aux_stream.raw(),
                            )
                        }
                    } else {
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_a,
                                layer.hc_attn_fn.as_ptr(),
                                layer.hc_attn_scale.as_ptr(),
                                layer.hc_attn_base.as_ptr(),
                                pm_b,
                                bs.post_mix.as_ptr().cast_mut(),
                                bs.comb_mix.as_ptr().cast_mut(),
                                count_i32(local_b),
                                d,
                                hc,
                                count_i32(ds41::HC_SINKHORN_ITERS),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                self.aux_stream.raw(),
                            )
                        }
                    };
                    check_cuda(hc_attn_rc, "dp_dspark_batch_hc_attn_aux")?;
                    self.ev_join_attn.record(&self.aux_stream)?;

                    check_cuda(
                        unsafe {
                            if let Some(nv) = dsp_wo_a_nv {
                                if dsp_wo_a_nv_fused {
                                    ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
                                        nv.weight.as_ptr(),
                                        nv.scale_swizzled.as_ptr(),
                                        bs.o_lora.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        count_i32(ds41::O_GROUPS),
                                        count_i32(ds41::O_LORA_RANK),
                                        count_i32(
                                            ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM
                                                / ds41::O_GROUPS,
                                        ),
                                        nv.alpha,
                                        s,
                                    )
                                } else {
                                    ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                                        bs.q.as_ptr(),
                                        nv.weight.as_ptr(),
                                        nv.scale_swizzled.as_ptr(),
                                        bs.o_lora.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        count_i32(ds41::O_GROUPS),
                                        count_i32(ds41::O_LORA_RANK),
                                        count_i32(
                                            ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM
                                                / ds41::O_GROUPS,
                                        ),
                                        nv.alpha,
                                        s,
                                    )
                                }
                            } else {
                                ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                                    layer.wo_a.weight.as_ptr(),
                                    layer.wo_a.scale_swizzled.as_ptr(),
                                    bs.o_lora.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(ds41::O_GROUPS),
                                    count_i32(ds41::O_LORA_RANK),
                                    count_i32(
                                        ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS,
                                    ),
                                    s,
                                )
                            }
                        },
                        "dp_dspark_batch_wo_a",
                    )?;
                    check_cuda(
                        // SAFETY: live device buffers sized for `local_b`; Wave 67B dispatches
                        // WHT-16 NVFP4 when `local_b >= dense_wht16_nvfp4_min_m()`.
                        unsafe {
                            if let Some(nv) = layer.wo_b.nvfp4_for_m(local_b) {
                                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                    bs.o_lora.as_ptr(),
                                    nv.weight.as_ptr(),
                                    nv.scale_swizzled.as_ptr(),
                                    bs.sub_out.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(layer.wo_b.n),
                                    count_i32(layer.wo_b.k),
                                    nv.alpha,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                    bs.o_lora.as_ptr(),
                                    layer.wo_b.weight.as_ptr(),
                                    layer.wo_b.scale_swizzled.as_ptr(),
                                    bs.sub_out.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(layer.wo_b.n),
                                    count_i32(layer.wo_b.k),
                                    s,
                                )
                            }
                        },
                        "dp_dspark_batch_wo_b",
                    )?;
                    self.ev_join_attn.wait_on(stream)?;

                    check_cuda(
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                bs.sub_out.as_ptr(),
                                std::ptr::null_mut(),
                                h_a,
                                bs.post_mix.as_ptr(),
                                bs.comb_mix.as_ptr(),
                                h_b,
                                pm_b,
                                layer.ffn_norm.as_ptr(),
                                bs.h_norm.as_ptr().cast_mut(),
                                count_i32(local_b),
                                0,
                                0,
                                0,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "dp_dspark_batch_hc_post_attn_pre_ffn",
                    )?;
                }

                let use_packed_mxfp8 =
                    b_global >= 16 && ds41::HIDDEN_SIZE == 5120 && self.ep_size > 1;
                let use_dspark_outlier16 = use_packed_mxfp8
                    && dspark_outlier16_w4a4_enabled()
                    && b_global >= 96
                    && b_global >= super::dp_attn::moe_outlier16_min_b()
                    && self.expert_layout.local_inter.is_multiple_of(128)
                    && layer.uva_expert_slab.is_none();
                let mut rs_overlapped = false;
                let mut local_shared_overlap_ran = false;
                if use_packed_mxfp8 {
                    // High-concurrency DSpark-5 DP=N path (B_global >= 16):
                    // Local router (N x less compute) + compact packed Ring All-Gather:
                    // - MXFP8+routes: `5,312 B/tok` (1.93x smaller than BF16)
                    // - Wave 66A Outlier-16+routes (`topk=3`): `2,976 B/tok` (3.44x smaller than BF16,
                    //   1.785x smaller than MXFP8!) + `M_TILE=128` Outlier-16 W4A4 W13 & W2!
                    // - Wave 67B (`dspark_shared_full`): launch 0-SM CE-DMA AG on `swap_stream`
                    //   concurrently while `aux_stream` runs `local_b`-row (`4x` less FLOPs) local
                    //   replicated `SharedExpert` (WHT-16 NVFP4 or MXFP8 -> dead `bs.h_norm`) +
                    //   local `hc_ffn_mixes`, then fuse `bs.h_norm` directly into RS with
                    //   `work_bf16 = null` (`HAS_WORK = false`), eliminating `outlier16_prequant_to_bf16`
                    //   and `dp.sub_out` RS traffic!
                    const PACKED_MXFP8_ROW_BYTES: usize = ((ds41::HIDDEN_SIZE
                        + (ds41::HIDDEN_SIZE >> 5)
                        + ds41::DSPARK_NUM_EXPERTS_PER_TOK * 8)
                        + 15)
                        & !15;
                    const PACKED_OUTLIER16_ROW_BYTES: usize = (((ds41::HIDDEN_SIZE >> 1)
                        + (ds41::HIDDEN_SIZE >> 4)
                        + std::mem::size_of::<ffi::DsOutlier16Row>()
                        + ds41::DSPARK_NUM_EXPERTS_PER_TOK * 8)
                        + 15)
                        & !15;
                    let packed_row_bytes = if use_dspark_outlier16 {
                        PACKED_OUTLIER16_ROW_BYTES
                    } else {
                        PACKED_MXFP8_ROW_BYTES
                    };
                    let mut my_tok_off = 0usize;
                    for r in 0..self.ep_rank {
                        my_tok_off += crate::nums::idx_usize(rank_counts[r]);
                    }
                    if local_b > 0 {
                        check_cuda(
                            unsafe {
                                if local_b <= 8 {
                                    ffi::ds_bf16_gate_coop_f32(
                                        bs.h_norm.as_ptr(),
                                        layer.gate_weight.as_ptr(),
                                        bs.gate_logits.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                        d,
                                        s,
                                    )
                                } else {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        bs.h_norm.as_ptr(),
                                        layer.gate_weight.as_ptr(),
                                        bs.gate_logits.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                        d,
                                        s,
                                    )
                                }
                            },
                            "dp_dspark_batch_local_gate_proj",
                        )?;
                        check_cuda(
                            unsafe {
                                ffi::ds_moe_gate_topk(
                                    bs.gate_logits.as_ptr(),
                                    layer.gate_bias.as_ptr(),
                                    bs.moe_weights.as_ptr().cast_mut(),
                                    bs.moe_indices.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                    count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                    ds41::ROUTED_SCALING_FACTOR,
                                    s,
                                )
                            },
                            "dp_dspark_batch_local_gate_topk",
                        )?;
                        check_cuda(
                            unsafe {
                                let dst_u8 = dp
                                    .h_norm_global
                                    .as_ptr()
                                    .cast::<u8>()
                                    .cast_mut()
                                    .add(my_tok_off * packed_row_bytes);
                                if use_dspark_outlier16 {
                                    ffi::ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
                                        bs.h_norm.as_ptr(),
                                        bs.moe_indices.as_ptr(),
                                        bs.moe_weights.as_ptr(),
                                        dst_u8,
                                        count_i32(local_b),
                                        d,
                                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                        s,
                                    )
                                } else {
                                    ffi::ds_moe_pack_bf16_to_mxfp8_routes(
                                        bs.h_norm.as_ptr(),
                                        bs.moe_indices.as_ptr(),
                                        bs.moe_weights.as_ptr(),
                                        dst_u8,
                                        count_i32(local_b),
                                        d,
                                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                        s,
                                    )
                                }
                            },
                            if use_dspark_outlier16 {
                                "dp_dspark_batch_pack_outlier16_routes"
                            } else {
                                "dp_dspark_batch_pack_mxfp8_routes"
                            },
                        )?;
                    }
                    if let (Some(sw13_full), Some(sw2_full)) = (
                        layer.shared_w13_full.as_ref(),
                        layer.shared_w2_full.as_ref(),
                    ) {
                        let shared_inter = count_i32(sw2_full.k);
                        // Fork 0-SM Copy-Engine AG on `swap_stream` (strictly after `pack`),
                        // while `aux_stream` runs `local_b`-row local `SharedExpert` + `hc_ffn_mixes`!
                        dp.ev_dbo_pack_a.record(stream)?;
                        dp.ev_dbo_pack_a.wait_on(&self.swap_stream)?;
                        check_cuda(
                            // SAFETY: in-place Ring/CE AG (`local_src = null`) over `b_global * packed_row_bytes` inside `dp.h_norm_global`.
                            unsafe {
                                ffi::ds_p2p_allgather_var_bytes(
                                    count_i32(self.ep_rank),
                                    std::ptr::null(),
                                    dp.h_norm_global.as_ptr().cast::<u8>().cast_mut(),
                                    rank_counts.as_ptr(),
                                    count_i32(packed_row_bytes),
                                    self.swap_stream.raw(),
                                )
                            },
                            if use_dspark_outlier16 {
                                "dp_dspark_batch_allgather_outlier16_routes_ce_overlap"
                            } else {
                                "dp_dspark_batch_allgather_mxfp8_routes_ce_overlap"
                            },
                        )?;
                        dp.ev_dbo_ag_a.record(&self.swap_stream)?;

                        // Record `ev_fork_shared` AFTER `pack` on `stream` so `bs.h_norm` is no longer
                        // read by `stream` when `shared_w2_full` overwrites `bs.h_norm` on `aux_stream`.
                        self.ev_fork_shared.record(stream)?;
                        self.ev_fork_shared.wait_on(&self.aux_stream)?;
                        if local_b > 0 {
                            check_cuda(
                                // SAFETY: `bs.h_norm` is read-only after `ev_fork_shared`; `dp.ffn_gate`
                                // is sized for `dp_max_global_b * 4608 >= local_b * 4608`.
                                unsafe {
                                    if let Some(nv) = sw13_full.nvfp4_for_m(local_b) {
                                        ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                                            bs.h_norm.as_ptr(),
                                            nv.weight.as_ptr(),
                                            nv.scale_swizzled.as_ptr(),
                                            dp.ffn_gate.as_ptr().cast_mut(),
                                            count_i32(local_b),
                                            count_i32(sw13_full.n),
                                            count_i32(sw13_full.k),
                                            nv.alpha,
                                            self.aux_stream.raw(),
                                        )
                                    } else if local_b == 1 {
                                        ffi::ds_fp8_block32_gemm_bf16(
                                            bs.h_norm.as_ptr(),
                                            sw13_full.weight.as_ptr(),
                                            sw13_full.scale.as_ptr(),
                                            dp.ffn_gate.as_ptr().cast_mut(),
                                            1,
                                            count_i32(sw13_full.n),
                                            count_i32(sw13_full.k),
                                            self.aux_stream.raw(),
                                        )
                                    } else {
                                        ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                                            bs.h_norm.as_ptr(),
                                            sw13_full.weight.as_ptr(),
                                            sw13_full.scale_swizzled.as_ptr(),
                                            dp.ffn_gate.as_ptr().cast_mut(),
                                            count_i32(local_b),
                                            count_i32(sw13_full.n),
                                            count_i32(sw13_full.k),
                                            self.aux_stream.raw(),
                                        )
                                    }
                                },
                                "dp_dspark_batch_local_shared_w13_overlap",
                            )?;
                            let local_w2_nv = sw2_full.nvfp4_for_m(local_b);
                            check_cuda(
                                // SAFETY: live device buffers on `aux_stream`.
                                unsafe {
                                    if local_w2_nv.is_some() {
                                        ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                                            dp.ffn_gate.as_ptr(),
                                            count_i32(local_b),
                                            shared_inter,
                                            ds41::SWIGLU_LIMIT,
                                            self.aux_stream.raw(),
                                        )
                                    } else if local_b == 1 {
                                        ffi::ds_swiglu_stacked_bf16(
                                            dp.ffn_gate.as_ptr(),
                                            dp.ffn_act.as_ptr().cast_mut(),
                                            1,
                                            shared_inter,
                                            ds41::SWIGLU_LIMIT,
                                            self.aux_stream.raw(),
                                        )
                                    } else {
                                        ffi::ds_swiglu_stacked_mxfp8_aux(
                                            dp.ffn_gate.as_ptr(),
                                            count_i32(local_b),
                                            shared_inter,
                                            ds41::SWIGLU_LIMIT,
                                            self.aux_stream.raw(),
                                        )
                                    }
                                },
                                "dp_dspark_batch_local_shared_swiglu_overlap",
                            )?;
                            check_cuda(
                                // SAFETY: writes local `[local_b, 5120]` BF16 shared output into dead `bs.h_norm`,
                                // strictly ordered after `shared_w13_full` on `aux_stream` and after `pack` via `ev_fork_shared`.
                                unsafe {
                                    if let Some(nv) = local_w2_nv {
                                        ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                                            nv.weight.as_ptr(),
                                            nv.scale_swizzled.as_ptr(),
                                            bs.h_norm.as_ptr().cast_mut(),
                                            count_i32(local_b),
                                            count_i32(sw2_full.n),
                                            count_i32(sw2_full.k),
                                            nv.alpha,
                                            self.aux_stream.raw(),
                                        )
                                    } else if local_b == 1 {
                                        ffi::ds_fp8_block32_gemm_bf16(
                                            dp.ffn_act.as_ptr(),
                                            sw2_full.weight.as_ptr(),
                                            sw2_full.scale.as_ptr(),
                                            bs.h_norm.as_ptr().cast_mut(),
                                            1,
                                            count_i32(sw2_full.n),
                                            count_i32(sw2_full.k),
                                            self.aux_stream.raw(),
                                        )
                                    } else {
                                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                            sw2_full.weight.as_ptr(),
                                            sw2_full.scale_swizzled.as_ptr(),
                                            bs.h_norm.as_ptr().cast_mut(),
                                            count_i32(local_b),
                                            count_i32(sw2_full.n),
                                            count_i32(sw2_full.k),
                                            self.aux_stream.raw(),
                                        )
                                    }
                                },
                                "dp_dspark_batch_local_shared_w2_overlap",
                            )?;
                            let hc_ffn_rc = if use_small_local {
                                // SAFETY: `h_b` is live after `ev_fork_shared`; `pm_a`/`post_mix`/`comb_mix`
                                // are dead on `stream` until after `ev_join_ffn.wait_on(stream)`.
                                unsafe {
                                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                        h_b,
                                        layer.hc_ffn_fn.as_ptr(),
                                        layer.hc_ffn_scale.as_ptr(),
                                        layer.hc_ffn_base.as_ptr(),
                                        pm_a,
                                        bs.post_mix.as_ptr().cast_mut(),
                                        bs.comb_mix.as_ptr().cast_mut(),
                                        mega_lid,
                                        count_i32(local_b),
                                        ds41::RMS_NORM_EPS,
                                        ds41::HC_EPS,
                                        self.aux_stream.raw(),
                                    )
                                }
                            } else {
                                // SAFETY: `h_b` is live after `ev_fork_shared`; `pm_a`/`post_mix`/`comb_mix`
                                // are dead on `stream` until after `ev_join_ffn.wait_on(stream)`.
                                unsafe {
                                    ffi::ds_hc_mixes_sinkhorn_bf16(
                                        h_b,
                                        layer.hc_ffn_fn.as_ptr(),
                                        layer.hc_ffn_scale.as_ptr(),
                                        layer.hc_ffn_base.as_ptr(),
                                        pm_a,
                                        bs.post_mix.as_ptr().cast_mut(),
                                        bs.comb_mix.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        d,
                                        hc,
                                        count_i32(ds41::HC_SINKHORN_ITERS),
                                        ds41::RMS_NORM_EPS,
                                        ds41::HC_EPS,
                                        self.aux_stream.raw(),
                                    )
                                }
                            };
                            check_cuda(hc_ffn_rc, "dp_dspark_batch_hc_ffn_aux")?;
                        }
                        self.ev_join_ffn.record(&self.aux_stream)?;
                        dp.ev_dbo_ag_a.wait_on(stream)?;
                        local_shared_overlap_ran = true;
                    } else {
                        check_cuda(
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
                            if use_dspark_outlier16 {
                                "dp_dspark_batch_allgather_outlier16_routes"
                            } else {
                                "dp_dspark_batch_allgather_mxfp8_routes"
                            },
                        )?;
                    }
                    check_cuda(
                        unsafe {
                            if use_dspark_outlier16 {
                                ffi::ds_moe_unpack_nvfp4_outlier16_routes(
                                    dp.h_norm_global.as_ptr().cast::<u8>(),
                                    dp.moe_indices.as_ptr().cast_mut(),
                                    dp.moe_weights.as_ptr().cast_mut(),
                                    count_i32(b_global),
                                    d,
                                    count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                    s,
                                )
                            } else {
                                ffi::ds_moe_unpack_mxfp8_routes(
                                    dp.h_norm_global.as_ptr().cast::<u8>(),
                                    dp.moe_indices.as_ptr().cast_mut(),
                                    dp.moe_weights.as_ptr().cast_mut(),
                                    count_i32(b_global),
                                    d,
                                    count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                    s,
                                )
                            }
                        },
                        if use_dspark_outlier16 {
                            "dp_dspark_batch_unpack_outlier16_routes"
                        } else {
                            "dp_dspark_batch_unpack_mxfp8_routes"
                        },
                    )?;

                    if !local_shared_overlap_ran {
                        self.ev_fork_shared.record(stream)?;
                        self.ev_fork_shared.wait_on(&self.aux_stream)?;
                        if use_dspark_outlier16 {
                            // Wave 66A: Reconstruct `[b_global, 5120]` BF16 from unpacked Outlier-16 into
                            // dead `dp.sub_out` on `aux_stream` (overlapped behind routed W13 on `stream`),
                            // then run TP-sliced `shared_w13` on `dp.sub_out` before `shared_w2` overwrites it.
                            check_cuda(
                                unsafe {
                                    ffi::ds_moe_outlier16_prequant_to_bf16(
                                        dp.sub_out.as_ptr().cast_mut(),
                                        count_i32(b_global),
                                        d,
                                        self.aux_stream.raw(),
                                    )
                                },
                                "dp_dspark_batch_outlier16_to_bf16_aux",
                            )?;
                            // `lt_ctx().act_fp8_aux` holds `4096 * 5120` bytes (20 MiB), so chunk
                            // `shared_w13` at `<= 4096` rows when `b_global > 4096` (e.g. `C=1024, block=5 -> 5120`).
                            let mut sh_off = 0usize;
                            while sh_off < b_global {
                                let sh_m = (b_global - sh_off).min(4096);
                                // SAFETY: `sh_off + sh_m <= b_global`; `dp.sub_out` and `dp.ffn_gate` are sized for `max_global_b`.
                                let in_ptr =
                                    unsafe { dp.sub_out.as_ptr().add(sh_off * ds41::HIDDEN_SIZE) };
                                // SAFETY: `sh_off + sh_m <= b_global`; `dp.ffn_gate` stride is `layer.shared_w13.n`.
                                let out_ptr = unsafe {
                                    dp.ffn_gate
                                        .as_ptr()
                                        .cast_mut()
                                        .add(sh_off * layer.shared_w13.n)
                                };
                                check_cuda(
                                    // SAFETY: live device buffers sized for `[sh_m, K]` -> `[sh_m, N]`, `sh_m <= 4096`.
                                    unsafe {
                                        ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                                            in_ptr,
                                            layer.shared_w13.weight.as_ptr(),
                                            layer.shared_w13.scale_swizzled.as_ptr(),
                                            out_ptr,
                                            count_i32(sh_m),
                                            count_i32(layer.shared_w13.n),
                                            count_i32(layer.shared_w13.k),
                                            self.aux_stream.raw(),
                                        )
                                    },
                                    "dp_dspark_batch_shared_w13_outlier16_aux",
                                )?;
                                sh_off += sh_m;
                            }
                        } else {
                            check_cuda(
                                unsafe {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16_moe_prequant_aux(
                                        layer.shared_w13.weight.as_ptr(),
                                        layer.shared_w13.scale_swizzled.as_ptr(),
                                        dp.ffn_gate.as_ptr().cast_mut(),
                                        count_i32(b_global),
                                        count_i32(layer.shared_w13.n),
                                        count_i32(layer.shared_w13.k),
                                        self.aux_stream.raw(),
                                    )
                                },
                                "dp_dspark_batch_shared_w13_prequant_aux",
                            )?;
                        }
                        check_cuda(
                            unsafe {
                                ffi::ds_swiglu_stacked_mxfp8_aux(
                                    dp.ffn_gate.as_ptr(),
                                    count_i32(b_global),
                                    count_i32(layer.shared_w2.k),
                                    ds41::SWIGLU_LIMIT,
                                    self.aux_stream.raw(),
                                )
                            },
                            "dp_dspark_batch_shared_swiglu_aux",
                        )?;
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                    layer.shared_w2.weight.as_ptr(),
                                    layer.shared_w2.scale_swizzled.as_ptr(),
                                    dp.sub_out.as_ptr().cast_mut(),
                                    count_i32(b_global),
                                    count_i32(layer.shared_w2.n),
                                    count_i32(layer.shared_w2.k),
                                    self.aux_stream.raw(),
                                )
                            },
                            "dp_dspark_batch_shared_w2_aux",
                        )?;
                        if local_b > 0 {
                            let hc_ffn_rc = if use_small_local {
                                // SAFETY: `h_b` is live after `ev_fork_shared`; `pm_a`/`post_mix`/`comb_mix`
                                // are dead on `stream` until after `ev_join_ffn.wait_on(stream)`.
                                unsafe {
                                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                        h_b,
                                        layer.hc_ffn_fn.as_ptr(),
                                        layer.hc_ffn_scale.as_ptr(),
                                        layer.hc_ffn_base.as_ptr(),
                                        pm_a,
                                        bs.post_mix.as_ptr().cast_mut(),
                                        bs.comb_mix.as_ptr().cast_mut(),
                                        mega_lid,
                                        count_i32(local_b),
                                        ds41::RMS_NORM_EPS,
                                        ds41::HC_EPS,
                                        self.aux_stream.raw(),
                                    )
                                }
                            } else {
                                // SAFETY: `h_b` is live after `ev_fork_shared`; `pm_a`/`post_mix`/`comb_mix`
                                // are dead on `stream` until after `ev_join_ffn.wait_on(stream)`.
                                unsafe {
                                    ffi::ds_hc_mixes_sinkhorn_bf16(
                                        h_b,
                                        layer.hc_ffn_fn.as_ptr(),
                                        layer.hc_ffn_scale.as_ptr(),
                                        layer.hc_ffn_base.as_ptr(),
                                        pm_a,
                                        bs.post_mix.as_ptr().cast_mut(),
                                        bs.comb_mix.as_ptr().cast_mut(),
                                        count_i32(local_b),
                                        d,
                                        hc,
                                        count_i32(ds41::HC_SINKHORN_ITERS),
                                        ds41::RMS_NORM_EPS,
                                        ds41::HC_EPS,
                                        self.aux_stream.raw(),
                                    )
                                }
                            };
                            check_cuda(hc_ffn_rc, "dp_dspark_batch_hc_ffn_aux")?;
                        }
                        self.ev_join_ffn.record(&self.aux_stream)?;
                    }

                    if b_global >= 96 && ds41::HIDDEN_SIZE == 5120 {
                        // Wave 45D + Wave 66A + Wave 67B: Column-split W2 + Q8/CE-RS overlap on `swap_stream`
                        // (4-slice `10/10/10/10` at `b_global >= 1024`, matching backbone `dp_attn.rs`,
                        // for BOTH W4A8 and Outlier-16 W4A4; when `local_shared_overlap_ran`, fuses
                        // `bs.h_norm` directly into RS with `work_bf16 = null`!).
                        check_cuda(
                            unsafe {
                                if use_dspark_outlier16 {
                                    ffi::ds_moe_prefill_nvfp4_outlier16_w13_prequant(
                                        layer.expert_ptr_table.as_ptr(),
                                        dp.moe_indices.as_ptr(),
                                        dp.moe_weights.as_ptr(),
                                        dp.moe_act.as_ptr().cast_mut(),
                                        dp.sub_out_f32.as_ptr().cast_mut(),
                                        count_i32(b_global),
                                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                        d,
                                        count_i32(self.expert_layout.local_inter),
                                        ds41::SWIGLU_LIMIT,
                                        s,
                                    )
                                } else {
                                    ffi::ds_moe_prefill_mxfp4_w13_prequant(
                                        layer.expert_ptr_table.as_ptr(),
                                        dp.moe_indices.as_ptr(),
                                        dp.moe_weights.as_ptr(),
                                        dp.moe_act.as_ptr().cast_mut(),
                                        dp.sub_out_f32.as_ptr().cast_mut(),
                                        count_i32(b_global),
                                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                        d,
                                        count_i32(self.expert_layout.local_inter),
                                        ds41::SWIGLU_LIMIT,
                                        s,
                                    )
                                }
                            },
                            if use_dspark_outlier16 {
                                "dp_dspark_batch_moe_outlier16_w13_prequant"
                            } else {
                                "dp_dspark_batch_moe_w13_prequant"
                            },
                        )?;
                        self.ev_join_ffn.wait_on(stream)?;
                        let slice_4_even: [(i32, i32); 4] = [(0, 10), (10, 10), (20, 10), (30, 10)];
                        let slice_2_hi: [(i32, i32); 2] = [(0, 30), (30, 10)];
                        let slice_2_lo: [(i32, i32); 2] = [(0, 20), (20, 20)];
                        let slice_blks: &[(i32, i32)] = if b_global >= 1024 {
                            &slice_4_even
                        } else if b_global >= 256 {
                            &slice_2_hi
                        } else {
                            &slice_2_lo
                        };
                        let rs_work_ptr = if local_shared_overlap_ran {
                            std::ptr::null_mut()
                        } else {
                            dp.sub_out.as_ptr().cast_mut()
                        };
                        let rs_local_shared_ptr = if local_shared_overlap_ran && local_b > 0 {
                            bs.h_norm.as_ptr()
                        } else {
                            std::ptr::null()
                        };
                        for (sl, &(blk_off, n_blks)) in slice_blks.iter().enumerate() {
                            let col_off = blk_off * 128;
                            let cols_slice = n_blks * 128;
                            check_cuda(
                                unsafe {
                                    if use_dspark_outlier16 {
                                        ffi::ds_moe_prefill_nvfp4_outlier16_w2_colslice_prequant(
                                            layer.expert_ptr_table.as_ptr(),
                                            dp.moe_act.as_ptr().cast_mut(),
                                            dp.sub_out_f32.as_ptr().cast_mut(),
                                            count_i32(b_global),
                                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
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
                                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                            d,
                                            count_i32(self.expert_layout.local_inter),
                                            blk_off,
                                            n_blks,
                                            s,
                                        )
                                    }
                                },
                                if use_dspark_outlier16 {
                                    "dp_dspark_batch_moe_outlier16_w2_slice"
                                } else {
                                    "dp_dspark_batch_moe_w2_slice"
                                },
                            )?;
                            dp.ev_w2_slice[sl].record(stream)?;
                            dp.ev_w2_slice[sl].wait_on(&self.swap_stream)?;
                            check_cuda(
                                // SAFETY: `bs.h_norm` (when `local_shared_overlap_ran && local_b > 0`)
                                // is synchronized via `ev_join_ffn -> stream -> ev_w2_slice[0] -> swap_stream`
                                // and remains immutable while RS fuses it into `bs.sub_out`.
                                unsafe {
                                    ffi::ds_p2p_reducescatter_var_colslice_add_f32_shared_to_bf16_zero(
                                        count_i32(self.ep_rank),
                                        rs_work_ptr,
                                        dp.sub_out_f32.as_ptr().cast_mut(),
                                        rs_local_shared_ptr,
                                        bs.sub_out.as_ptr().cast_mut(),
                                        rank_counts.as_ptr(),
                                        d,
                                        col_off,
                                        cols_slice,
                                        0,
                                        self.swap_stream.raw(),
                                    )
                                },
                                "dp_dspark_batch_reducescatter_slice",
                            )?;
                        }
                        dp.ev_rs_done.record(&self.swap_stream)?;
                        dp.ev_rs_done.wait_on(stream)?;
                        rs_overlapped = true;
                    } else {
                        check_cuda(
                            unsafe {
                                ffi::ds_moe_prefill_mxfp4_forward_prequant(
                                    layer.expert_ptr_table.as_ptr(),
                                    dp.moe_indices.as_ptr(),
                                    dp.moe_weights.as_ptr(),
                                    dp.moe_act.as_ptr().cast_mut(),
                                    dp.sub_out_f32.as_ptr().cast_mut(),
                                    count_i32(b_global),
                                    count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                    count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                    d,
                                    count_i32(self.expert_layout.local_inter),
                                    ds41::SWIGLU_LIMIT,
                                    s,
                                )
                            },
                            "dp_dspark_batch_moe_prefill_prequant",
                        )?;
                        self.ev_join_ffn.wait_on(stream)?;
                    }
                } else {
                    // Ring All-Gather local [local_b, 5120] -> dp.h_norm_global[b_global, 5120]
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allgather_var_bf16(
                                count_i32(self.ep_rank),
                                bs.h_norm.as_ptr(),
                                dp.h_norm_global.as_ptr().cast_mut(),
                                rank_counts.as_ptr(),
                                d,
                                s,
                            )
                        },
                        "dp_dspark_batch_allgather_ffn",
                    )?;

                    self.ev_fork_shared.record(stream)?;
                    self.ev_fork_shared.wait_on(&self.aux_stream)?;
                    check_cuda(
                        unsafe {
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
                        },
                        "dp_dspark_batch_shared_w13_aux",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_swiglu_stacked_mxfp8_aux(
                                dp.ffn_gate.as_ptr(),
                                count_i32(b_global),
                                count_i32(layer.shared_w2.k),
                                ds41::SWIGLU_LIMIT,
                                self.aux_stream.raw(),
                            )
                        },
                        "dp_dspark_batch_shared_swiglu_aux",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                layer.shared_w2.weight.as_ptr(),
                                layer.shared_w2.scale_swizzled.as_ptr(),
                                dp.sub_out.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(layer.shared_w2.n),
                                count_i32(layer.shared_w2.k),
                                self.aux_stream.raw(),
                            )
                        },
                        "dp_dspark_batch_shared_w2_aux",
                    )?;
                    if local_b > 0 {
                        let hc_ffn_rc = if use_small_local {
                            unsafe {
                                ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                    h_b,
                                    layer.hc_ffn_fn.as_ptr(),
                                    layer.hc_ffn_scale.as_ptr(),
                                    layer.hc_ffn_base.as_ptr(),
                                    pm_a,
                                    bs.post_mix.as_ptr().cast_mut(),
                                    bs.comb_mix.as_ptr().cast_mut(),
                                    mega_lid,
                                    count_i32(local_b),
                                    ds41::RMS_NORM_EPS,
                                    ds41::HC_EPS,
                                    self.aux_stream.raw(),
                                )
                            }
                        } else {
                            unsafe {
                                ffi::ds_hc_mixes_sinkhorn_bf16(
                                    h_b,
                                    layer.hc_ffn_fn.as_ptr(),
                                    layer.hc_ffn_scale.as_ptr(),
                                    layer.hc_ffn_base.as_ptr(),
                                    pm_a,
                                    bs.post_mix.as_ptr().cast_mut(),
                                    bs.comb_mix.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    d,
                                    hc,
                                    count_i32(ds41::HC_SINKHORN_ITERS),
                                    ds41::RMS_NORM_EPS,
                                    ds41::HC_EPS,
                                    self.aux_stream.raw(),
                                )
                            }
                        };
                        check_cuda(hc_ffn_rc, "dp_dspark_batch_hc_ffn_aux")?;
                    }
                    self.ev_join_ffn.record(&self.aux_stream)?;

                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                dp.h_norm_global.as_ptr(),
                                layer.gate_weight.as_ptr(),
                                dp.gate_logits.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                d,
                                s,
                            )
                        },
                        "dp_dspark_batch_gate_proj",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_moe_gate_topk(
                                dp.gate_logits.as_ptr(),
                                layer.gate_bias.as_ptr(),
                                dp.moe_weights.as_ptr().cast_mut(),
                                dp.moe_indices.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                ds41::ROUTED_SCALING_FACTOR,
                                s,
                            )
                        },
                        "dp_dspark_batch_gate_topk",
                    )?;
                    check_cuda(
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
                                count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                d,
                                count_i32(self.expert_layout.local_inter),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "dp_dspark_batch_moe_forward",
                    )?;
                    self.ev_join_ffn.wait_on(stream)?;
                }

                if !rs_overlapped {
                    if local_shared_overlap_ran {
                        let rs_local_shared_ptr = if local_b > 0 {
                            bs.h_norm.as_ptr()
                        } else {
                            std::ptr::null()
                        };
                        check_cuda(
                            // SAFETY: `ev_join_ffn.wait_on(stream)` already synchronized `bs.h_norm`
                            // on `stream`; fuses local `SharedExpert` directly into RS (`HAS_WORK = false`).
                            unsafe {
                                ffi::ds_p2p_reducescatter_var_colslice_add_f32_shared_to_bf16_zero(
                                    count_i32(self.ep_rank),
                                    std::ptr::null_mut(),
                                    dp.sub_out_f32.as_ptr().cast_mut(),
                                    rs_local_shared_ptr,
                                    bs.sub_out.as_ptr().cast_mut(),
                                    rank_counts.as_ptr(),
                                    d,
                                    0,
                                    d,
                                    0,
                                    s,
                                )
                            },
                            "dp_dspark_batch_reducescatter_ffn_shared",
                        )?;
                    } else {
                        check_cuda(
                            unsafe {
                                ffi::ds_p2p_reducescatter_var_add_f32_to_bf16(
                                    count_i32(self.ep_rank),
                                    dp.sub_out.as_ptr().cast_mut(),
                                    dp.sub_out_f32.as_ptr(),
                                    bs.sub_out.as_ptr().cast_mut(),
                                    rank_counts.as_ptr(),
                                    d,
                                    s,
                                )
                            },
                            "dp_dspark_batch_reducescatter_ffn",
                        )?;
                    }
                }

                if local_b > 0 {
                    let is_last = m_lid + 1 == dsp.layers.len();
                    let norm_w = if is_last {
                        dsp.final_norm.as_ptr()
                    } else {
                        dsp.layers[m_lid + 1].attn_norm.as_ptr()
                    };
                    let out_extra = if is_last
                        || dsp.layers[m_lid + 1].wq_a_kv.nvfp4_for_m(local_b).is_some()
                    {
                        0
                    } else {
                        2
                    };
                    check_cuda(
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                bs.sub_out.as_ptr(),
                                std::ptr::null_mut(),
                                h_b,
                                bs.post_mix.as_ptr(),
                                bs.comb_mix.as_ptr(),
                                h_a,
                                pm_a,
                                norm_w,
                                bs.h_norm.as_ptr().cast_mut(),
                                count_i32(local_b),
                                0,
                                0,
                                out_extra,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "dp_dspark_batch_hc_post_ffn_pre_next",
                    )?;
                }
            }
        }

        if let Some(ref head) = self.head_weight {
            let vocab = ds41::VOCAB_SIZE;
            let n_steps = k_steps.min(block);
            let head_stride = dspark_dp_head_stride(block, k_steps);
            let h_norm_lm_base = if single_owner_tp.is_some() {
                bs.h_norm.as_ptr()
            } else {
                // Wave 66A: When `head_stride < block` (e.g. `K=3, block=5`), compact `bs.h_norm`
                // `[local_nb, block, 5120]` -> idle `bs.sub_out` `[local_nb, head_stride, 5120]`
                // (distinct `DeviceBuf<u16>`, dead after Layer 2 `hc_post_ffn_pre_next`, never
                // aliasing `bs.h_norm` or `dp.h_norm_global`), cutting Final-Norm PCIe AG, sharded
                // MXFP8 `lm_head`, and Markov steps by `head_stride / block` with 0% acceptance loss!
                let (ag_src_ptr, ag_rank_counts) = if head_stride < block {
                    if local_nb > 0 {
                        check_cuda(
                            // SAFETY: `bs.h_norm` and `bs.sub_out` are disjoint `DeviceBuf<u16>` sized for `local_step_cap * 5120 >= local_b * 5120`.
                            unsafe {
                                ffi::ds_compact_strided_rows_bf16(
                                    bs.h_norm.as_ptr(),
                                    bs.sub_out.as_ptr().cast_mut(),
                                    count_i32(local_nb),
                                    count_i32(block),
                                    count_i32(head_stride),
                                    d,
                                    s,
                                )
                            },
                            "dp_dspark_batch_compact_final_norm",
                        )?;
                    }
                    let mut compacted_counts = [0i32; 16];
                    for r in 0..self.ep_size.min(16) {
                        let r_streams = crate::nums::idx_usize(rank_counts[r]) / block;
                        compacted_counts[r] = count_i32(r_streams * head_stride);
                    }
                    (bs.sub_out.as_ptr(), compacted_counts)
                } else {
                    (bs.h_norm.as_ptr(), *rank_counts)
                };
                check_cuda(
                    // SAFETY: gathers local `[local_nb * head_stride, 5120]` final norm (`10,240 B/row`)
                    // into `dp.h_norm_global` via 0-SM Copy-Engine Direct AG (`ds_p2p_allgather_var_bytes`).
                    unsafe {
                        ffi::ds_p2p_allgather_var_bytes(
                            count_i32(self.ep_rank),
                            ag_src_ptr.cast::<u8>(),
                            dp.h_norm_global.as_ptr().cast::<u8>().cast_mut(),
                            ag_rank_counts.as_ptr(),
                            count_i32(ds41::HIDDEN_SIZE * 2),
                            s,
                        )
                    },
                    "dp_dspark_batch_allgather_final_norm",
                )?;
                dp.h_norm_global.as_ptr()
            };

            // Chunked sharded LM head + Markov + BAR1 P2P reduce across ALL ranks!
            // - Single-chunk stochastic (`use_direct_prob_buf`, `C = 1..=128`): MXFP8 `lm_head` ->
            //   `dp_prob_draft_local_logits` at offset 0 (zero verify recompute!) + BF16 `dp_prob_draft_h_final` save.
            // - High-C stochastic (`C = 129..=1024`) & greedy (`!is_prob`): MXFP8 `lm_head` -> `dp.local_logits`
            //   (`1,024` rows -> `256` streams/chunk at `head_stride = 3`, `204` at `head_stride = 5`), persisting
            //   `dp_prob_draft_h_final` when `is_prob` for bit-exact MXFP8 verify recompute.
            const MARKOV_TOPK: usize = super::DSPARK_MARKOV_TOPK;
            let draft_math = if is_prob {
                DsparkDraftMath::Probabilistic
            } else {
                DsparkDraftMath::Greedy
            };
            let (use_direct_prob_buf, chunk_streams) = self.dspark_dp_lm_head_chunk_plan(
                nb_global,
                head_stride,
                draft_math,
                draft_stream_off,
            );
            let row_stride = count_i32(head_stride * self.head_local_vocab);
            let tok_stride = count_i32(block + 1);
            let m_head_shard = dsp.markov_head_shard_ptr(self.head_vocab_offset);
            let markov_sharded = i32::from(dsp.markov_head_sharded);
            let use_topk_markov = !is_prob && dspark_use_topk_markov();
            let prob_draft_buf =
                if use_direct_prob_buf {
                    Some(dsp.dp_prob_draft_local_logits.as_ref().context(
                        "dp_prob_draft_local_logits not allocated for sharded prob draft",
                    )?)
                } else {
                    None
                };
            let prob_h_final_buf = if is_prob {
                Some(
                    dsp.dp_prob_draft_h_final
                        .as_ref()
                        .context("dp_prob_draft_h_final not allocated for sharded prob draft")?,
                )
            } else {
                None
            };
            let mut s_off = 0usize;
            while s_off < nb_global {
                let cur_s = (nb_global - s_off).min(chunk_streams);
                let cur_rows = cur_s * head_stride;
                // SAFETY: `(s_off + cur_s) * head_stride <= nb_global * block <= dp.max_global_b` (or `<= block` for TP).
                let h_chunk_ptr =
                    unsafe { h_norm_lm_base.add(s_off * head_stride * ds41::HIDDEN_SIZE) };
                if let Some(h_final_buf) = prob_h_final_buf {
                    // Wave 56A/57B/60A/66A: Persist compact BF16 final-norm hidden states at
                    // `(draft_stream_off + s_off) * save_stride * 5120` inside the fixed `7,168`-row
                    // slab (`70.0 MiB/GPU`, ZERO extra VRAM up to `C = 4,096`!) so high-C verify
                    // (`nb > 128`) can recompute bit-exact MXFP8 draft logits per chunk.
                    let save_stride = saved_k_stride.clamp(1, head_stride);
                    let h_final_cap_rows = h_final_buf.len() / ds41::HIDDEN_SIZE;
                    let end_row = (draft_stream_off + s_off + cur_s) * save_stride;
                    ensure!(
                        end_row <= h_final_cap_rows,
                        "dp_prob_draft_h_final overflow: end_row={end_row} > cap={h_final_cap_rows} \
                         (off={draft_stream_off}, s_off={s_off}, cur_s={cur_s}, save_stride={save_stride}, head_stride={head_stride}, block={block})"
                    );
                    if save_stride == head_stride {
                        // SAFETY: `end_row <= h_final_cap_rows`.
                        let dst_h = unsafe {
                            h_final_buf
                                .as_ptr()
                                .cast_mut()
                                .add((draft_stream_off + s_off) * save_stride * ds41::HIDDEN_SIZE)
                        };
                        let copy_bytes = cur_rows * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>();
                        check_cuda(
                            // SAFETY: disjoint GDDR7 `h_norm_lm_base` -> `dp_prob_draft_h_final` D2D copy.
                            unsafe {
                                ffi::ds_cuda_memcpy_d2d(
                                    dst_h.cast::<std::ffi::c_void>(),
                                    h_chunk_ptr.cast::<std::ffi::c_void>(),
                                    copy_bytes,
                                    s,
                                )
                            },
                            "dp_dspark_batch_save_prob_h_final",
                        )?;
                    } else {
                        // Strided save (`save_stride < head_stride`, e.g. `SAGE_DSPARK_COMPACT_HEAD=0` + `SAGE_DSPARK_TRUNC_BLOCK=0` at `C = 2048/4096`):
                        // persist ONLY the first `save_stride` rows per stream so the fixed `7,168`-row slab never overflows!
                        let stream_bytes =
                            save_stride * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>();
                        for si in 0..cur_s {
                            // SAFETY: `(draft_stream_off + s_off + si + 1) * save_stride <= h_final_cap_rows`.
                            let dst_h = unsafe {
                                h_final_buf.as_ptr().cast_mut().add(
                                    (draft_stream_off + s_off + si)
                                        * save_stride
                                        * ds41::HIDDEN_SIZE,
                                )
                            };
                            // SAFETY: `si * head_stride + save_stride <= cur_rows`.
                            let src_h =
                                unsafe { h_chunk_ptr.add(si * head_stride * ds41::HIDDEN_SIZE) };
                            check_cuda(
                                // SAFETY: disjoint GDDR7 `h_norm_lm_base` -> `dp_prob_draft_h_final` D2D copy.
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2d(
                                        dst_h.cast::<std::ffi::c_void>(),
                                        src_h.cast::<std::ffi::c_void>(),
                                        stream_bytes,
                                        s,
                                    )
                                },
                                "dp_dspark_batch_save_prob_h_final_strided",
                            )?;
                        }
                    }
                }
                let chunk_logits_ptr = if let Some(prob_buf) = prob_draft_buf {
                    // Wave 57B: Single-chunk `C <= 128` writes directly into `dp_prob_draft_local_logits`
                    // for zero-recompute verify.
                    prob_buf.as_ptr().cast_mut()
                } else {
                    // Wave 57B: High-C (`C = 129..=1024`) and greedy reuse `dp.local_logits` (`1,024` rows,
                    // 100% free during drafting) for `204`-stream `block = 5` chunks.
                    dp.local_logits.as_ptr().cast_mut()
                };
                let run_topk_chunk = use_topk_markov
                    && dsp
                        .dspark_markov_topk_pairs
                        .as_ref()
                        .is_some_and(|p| p.len() >= cur_rows * MARKOV_TOPK);
                let chunk_bf16_ptr = self.record_dspark_lm_head_gemm_ex(
                    h_chunk_ptr,
                    head.as_ptr(),
                    chunk_logits_ptr,
                    cur_rows,
                    self.head_local_vocab,
                    is_prob,
                    run_topk_chunk,
                    "dp_dspark_batch_lm_head_sharded",
                    stream,
                )?;
                if run_topk_chunk && let Some(ref topk_pairs) = dsp.dspark_markov_topk_pairs {
                    if let Some(bf16_ptr) = chunk_bf16_ptr {
                        check_cuda(
                            // SAFETY: vectorized 2-pass BF16 radix top-256 directly from `ws_coarse_bf16`
                            // (zero `ds_bf16_to_f32` cast, 4x fewer global reads than 4-pass F32).
                            unsafe {
                                ffi::ds_p2p_dspark_markov_extract_topk_bf16(
                                    bf16_ptr,
                                    topk_pairs.as_ptr().cast_mut(),
                                    count_i32(cur_rows),
                                    count_i32(self.head_local_vocab),
                                    count_i32(self.head_local_vocab),
                                    count_i32(MARKOV_TOPK),
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_extract_topk_bf16",
                        )?;
                    } else {
                        check_cuda(
                            // SAFETY: extracts Top-256 local logits ONCE for all `cur_rows <= 320` rows.
                            unsafe {
                                ffi::ds_p2p_dspark_markov_extract_topk_f32(
                                    chunk_logits_ptr.cast_const(),
                                    topk_pairs.as_ptr().cast_mut(),
                                    count_i32(cur_rows),
                                    count_i32(self.head_local_vocab),
                                    count_i32(self.head_local_vocab),
                                    count_i32(MARKOV_TOPK),
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_extract_topk",
                        )?;
                    }
                }
                for step in 0..n_steps {
                    // SAFETY: `step < block`, so `step * head_local_vocab` lies within row 0's block.
                    let logits_step = unsafe { chunk_logits_ptr.add(step * self.head_local_vocab) };
                    // SAFETY: `(s_off + cur_s) * (block + 1)` fits inside `d_batch_out_ids`.
                    let prev_toks =
                        unsafe { dsp.d_batch_out_ids.as_ptr().add(s_off * (block + 1) + step) };
                    // SAFETY: `step + 1 <= block`, fits inside `d_batch_out_ids`.
                    let out_toks = unsafe {
                        dsp.d_batch_out_ids
                            .as_ptr()
                            .cast_mut()
                            .add(s_off * (block + 1) + step + 1)
                    };
                    if is_prob {
                        // SAFETY: `s_off + cur_s <= nb_global <= DSPARK_MAX_DP_PROB_BATCH_STREAMS`.
                        let temps_ptr = unsafe { dsp.d_dp_prob_temps.as_ptr().add(s_off) };
                        let seed_off = step * super::DSPARK_MAX_DP_PROB_BATCH_STREAMS + s_off;
                        // SAFETY: `seed_off + cur_s <= DSPARK_MAX_K * DSPARK_MAX_DP_PROB_BATCH_STREAMS`.
                        let seeds_ptr = unsafe { dsp.d_dp_prob_seeds.as_ptr().add(seed_off) };
                        let q_probs_ptr = if self.ep_rank == 0 {
                            // SAFETY: `seed_off + cur_s <= DSPARK_MAX_K * DSPARK_MAX_DP_PROB_BATCH_STREAMS`.
                            unsafe { dsp.d_dp_prob_step_q.as_ptr().cast_mut().add(seed_off) }
                        } else {
                            std::ptr::null_mut()
                        };
                        let top_ps_ptr = if has_top_p {
                            unsafe { dsp.d_dp_prob_top_ps.as_ptr().add(s_off) }
                        } else {
                            std::ptr::null()
                        };
                        let q_meta_ptr = if has_top_p && self.ep_rank == 0 {
                            unsafe {
                                dsp.d_dp_prob_step_q_meta
                                    .as_ptr()
                                    .cast_mut()
                                    .add(seed_off * 3)
                            }
                        } else {
                            std::ptr::null_mut()
                        };
                        if cur_s >= 8 {
                            check_cuda(
                                // SAFETY: gathers `cur_s <= DSPARK_DP_CHUNK_MAX_STREAMS` (256) Markov embeddings into `markov_emb_tmp`.
                                unsafe {
                                    ffi::ds_dspark_gather_markov_embed_bf16(
                                        dsp.markov_embed.as_ptr(),
                                        prev_toks,
                                        dsp.markov_emb_tmp.as_ptr().cast_mut(),
                                        count_i32(cur_s),
                                        tok_stride,
                                        count_i32(vocab),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        s,
                                    )
                                },
                                "dp_dspark_batch_prob_markov_gather_emb",
                            )?;
                            check_cuda(
                                // SAFETY: Tensor-Core BF16->FP32 in-place Markov add (`beta=1.0`) into `logits_step`.
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                                        dsp.markov_emb_tmp.as_ptr(),
                                        m_head_shard,
                                        logits_step,
                                        count_i32(cur_s),
                                        count_i32(self.head_local_vocab),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        row_stride,
                                        s,
                                    )
                                },
                                "dp_dspark_batch_prob_markov_tc_gemm_add",
                            )?;
                            if has_top_p {
                                check_cuda(
                                    // SAFETY: Wave 36B zero-gather sharded nucleus (`top_p < 1.0`) sampler
                                    // (`m_embed/m_head/prev_toks = null` since Markov was already added in-place!).
                                    unsafe {
                                        ffi::ds_p2p_sharded_markov_sample_top_p_f32(
                                            count_i32(self.ep_rank),
                                            logits_step,
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            temps_ptr,
                                            top_ps_ptr,
                                            seeds_ptr,
                                            out_toks,
                                            q_probs_ptr,
                                            q_meta_ptr,
                                            3,
                                            count_i32(cur_s),
                                            row_stride,
                                            tok_stride,
                                            count_i32(self.head_vocab_offset),
                                            count_i32(self.head_local_vocab),
                                            count_i32(vocab),
                                            0,
                                            markov_sharded,
                                            s,
                                        )
                                    },
                                    "dp_dspark_batch_prob_sharded_top_p",
                                )?;
                            } else {
                                check_cuda(
                                    // SAFETY: zero-gather 24 B/stream BAR1 P2P exact Gumbel-Max / greedy sampler
                                    // (`m_embed/m_head/prev_toks = null` since Markov was already added in-place!).
                                    unsafe {
                                        ffi::ds_p2p_sharded_markov_sample_gumbel_f32(
                                            count_i32(self.ep_rank),
                                            logits_step,
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            temps_ptr,
                                            seeds_ptr,
                                            out_toks,
                                            q_probs_ptr,
                                            count_i32(cur_s),
                                            row_stride,
                                            tok_stride,
                                            count_i32(self.head_vocab_offset),
                                            count_i32(self.head_local_vocab),
                                            count_i32(vocab),
                                            0,
                                            markov_sharded,
                                            s,
                                        )
                                    },
                                    "dp_dspark_batch_prob_sharded_gumbel",
                                )?;
                            }
                        } else if has_top_p {
                            check_cuda(
                                // SAFETY: Wave 36B fused in-place Markov + exact nucleus (`top_p < 1.0`) P2P sampler.
                                unsafe {
                                    ffi::ds_p2p_sharded_markov_sample_top_p_f32(
                                        count_i32(self.ep_rank),
                                        logits_step,
                                        dsp.markov_embed.as_ptr(),
                                        dsp.markov_head.as_ptr(),
                                        prev_toks,
                                        temps_ptr,
                                        top_ps_ptr,
                                        seeds_ptr,
                                        out_toks,
                                        q_probs_ptr,
                                        q_meta_ptr,
                                        3,
                                        count_i32(cur_s),
                                        row_stride,
                                        tok_stride,
                                        count_i32(self.head_vocab_offset),
                                        count_i32(self.head_local_vocab),
                                        count_i32(vocab),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        markov_sharded,
                                        s,
                                    )
                                },
                                "dp_dspark_batch_prob_markov_sharded_top_p",
                            )?;
                        } else {
                            check_cuda(
                                // SAFETY: fused in-place Markov + exact Gumbel-Max / greedy + 24 B/stream P2P reduce.
                                unsafe {
                                    ffi::ds_p2p_sharded_markov_sample_gumbel_f32(
                                        count_i32(self.ep_rank),
                                        logits_step,
                                        dsp.markov_embed.as_ptr(),
                                        dsp.markov_head.as_ptr(),
                                        prev_toks,
                                        temps_ptr,
                                        seeds_ptr,
                                        out_toks,
                                        q_probs_ptr,
                                        count_i32(cur_s),
                                        row_stride,
                                        tok_stride,
                                        count_i32(self.head_vocab_offset),
                                        count_i32(self.head_local_vocab),
                                        count_i32(vocab),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        markov_sharded,
                                        s,
                                    )
                                },
                                "dp_dspark_batch_prob_markov_sharded_gumbel",
                            )?;
                        }
                    } else if run_topk_chunk
                        && let Some(ref topk_pairs) = dsp.dspark_markov_topk_pairs
                    {
                        // Wave 34C: Top-256 fused Markov for ALL `cur_s` (`1..=64 <= P2P_MAX_ARGMAX_M = 8192`),
                        // eliminating 5x full 32,320-vocab BF16 Markov GEMMs at `C = 8..1024`!
                        // SAFETY: stream `r` row `step` sits at `topk_pairs + (r * head_stride + step) * MARKOV_TOPK`.
                        let pairs_step = unsafe { topk_pairs.as_ptr().add(step * MARKOV_TOPK) };
                        let pair_row_stride = count_i32(head_stride * MARKOV_TOPK);
                        check_cuda(
                            // SAFETY: live device/UVA slabs; all `ep_size` ranks invoke in lockstep.
                            unsafe {
                                ffi::ds_p2p_dspark_markov_step_topk_argmax_f32(
                                    count_i32(self.ep_rank),
                                    pairs_step,
                                    dsp.markov_embed.as_ptr(),
                                    dsp.markov_head.as_ptr(),
                                    prev_toks,
                                    out_toks,
                                    count_i32(cur_s),
                                    pair_row_stride,
                                    tok_stride,
                                    count_i32(self.head_vocab_offset),
                                    count_i32(self.head_local_vocab),
                                    count_i32(vocab),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    count_i32(MARKOV_TOPK),
                                    markov_sharded,
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_step_topk",
                        )?;
                    } else if cur_s >= 8 {
                        check_cuda(
                            // SAFETY: gathers `cur_s <= DSPARK_DP_CHUNK_MAX_STREAMS` (256) Markov embeddings into `markov_emb_tmp`.
                            unsafe {
                                ffi::ds_dspark_gather_markov_embed_bf16(
                                    dsp.markov_embed.as_ptr(),
                                    prev_toks,
                                    dsp.markov_emb_tmp.as_ptr().cast_mut(),
                                    count_i32(cur_s),
                                    tok_stride,
                                    count_i32(vocab),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_gather_emb",
                        )?;
                        check_cuda(
                            // SAFETY: Tensor-Core BF16->FP32 in-place Markov add (`beta=1.0`).
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                                    dsp.markov_emb_tmp.as_ptr(),
                                    m_head_shard,
                                    logits_step,
                                    count_i32(cur_s),
                                    count_i32(self.head_local_vocab),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    row_stride,
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_tc_gemm_add",
                        )?;
                        check_cuda(
                            // SAFETY: strided 8-byte/stream P2P argmax across all ranks.
                            unsafe {
                                ffi::ds_p2p_sharded_argmax_strided_f32(
                                    count_i32(self.ep_rank),
                                    logits_step,
                                    out_toks,
                                    count_i32(cur_s),
                                    row_stride,
                                    tok_stride,
                                    count_i32(self.head_vocab_offset),
                                    count_i32(self.head_local_vocab),
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_sharded_argmax",
                        )?;
                    } else {
                        check_cuda(
                            // SAFETY: fused small-batch Markov + 8-byte/stream P2P argmax.
                            unsafe {
                                ffi::ds_p2p_dspark_markov_sharded_argmax_ex_f32(
                                    count_i32(self.ep_rank),
                                    logits_step,
                                    dsp.markov_embed.as_ptr(),
                                    dsp.markov_head.as_ptr(),
                                    prev_toks,
                                    out_toks,
                                    count_i32(cur_s),
                                    row_stride,
                                    tok_stride,
                                    count_i32(self.head_vocab_offset),
                                    count_i32(self.head_local_vocab),
                                    count_i32(vocab),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    markov_sharded,
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_sharded_step",
                        )?;
                    }
                }
                s_off += cur_s;
            }

            // Zero-AG Local Confidence Scoring:
            // Every rank scores its own `local_nb` streams directly on `(h_a, pm_a)` (`hc_mult = 4`,
            // no `ds_hc_pre_bf16` and no 6.55 MB BF16 Ring AG!), then gathers ONLY `4 B/token`
            // (`<= 640 B`/GPU at C=128 = 2,560x less PCIe traffic!) into Rank 0's `d_batch_confidence`.
            if let Some(ref conf_w) = dsp.confidence_weight {
                if single_owner_tp.is_some() {
                    // Single-owner TP DSpark replicated `(h_a, pm_a)` bit-identically on all ranks,
                    // so Rank 0 scores directly into `dsp.d_batch_confidence` with ZERO P2P gather!
                    if self.ep_rank == 0 {
                        check_cuda(
                            // SAFETY: Rank 0 holds live replicated `(h_a, pm_a)` and `d_batch_out_ids` for stream 0.
                            unsafe {
                                ffi::ds_dspark_confidence_hc_batch_f32(
                                    h_a,
                                    pm_a,
                                    dsp.markov_embed.as_ptr(),
                                    dsp.d_batch_out_ids.as_ptr(),
                                    conf_w.as_ptr(),
                                    dsp.d_batch_confidence.as_ptr().cast_mut(),
                                    1,
                                    count_i32(n_steps),
                                    count_i32(block),
                                    tok_stride,
                                    d,
                                    hc,
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    count_i32(vocab),
                                    1.0,
                                    s,
                                )
                            },
                            "tp_dspark_batch_confidence_hc_r0",
                        )?;
                    }
                } else {
                    let mut my_tok_off = 0usize;
                    for r in 0..self.ep_rank {
                        my_tok_off += crate::nums::idx_usize(rank_counts[r]);
                    }
                    let my_stream_off = my_tok_off / block;
                    if local_nb > 0 {
                        // SAFETY: `my_stream_off * (block + 1)` stays inside `d_batch_out_ids`.
                        let out_ids_my = unsafe {
                            dsp.d_batch_out_ids
                                .as_ptr()
                                .add(my_stream_off * (block + 1))
                        };
                        check_cuda(
                            // SAFETY: scores this rank's `local_nb` streams into `dp.sub_out_f32`.
                            unsafe {
                                ffi::ds_dspark_confidence_hc_batch_f32(
                                    h_a,
                                    pm_a,
                                    dsp.markov_embed.as_ptr(),
                                    out_ids_my,
                                    conf_w.as_ptr(),
                                    dp.sub_out_f32.as_ptr().cast_mut(),
                                    count_i32(local_nb),
                                    count_i32(n_steps),
                                    count_i32(block),
                                    tok_stride,
                                    d,
                                    hc,
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    count_i32(vocab),
                                    1.0,
                                    s,
                                )
                            },
                            "dp_dspark_batch_confidence_hc_local",
                        )?;
                    }
                    let conf_dst = if self.ep_rank == 0 {
                        dsp.d_batch_confidence.as_ptr().cast_mut()
                    } else {
                        std::ptr::null_mut()
                    };
                    check_cuda(
                        // SAFETY: all ranks call in lockstep to gather `rank_counts` floats to Rank 0.
                        unsafe {
                            ffi::ds_p2p_allgather_small_f32(
                                count_i32(self.ep_rank),
                                dp.sub_out_f32.as_ptr(),
                                conf_dst,
                                rank_counts.as_ptr(),
                                s,
                            )
                        },
                        "dp_dspark_batch_allgather_conf_f32",
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Coordinator-side DP-Attention multi-stream `DSpark` draft (`nb in 1..=1024` greedy when
    /// `dp_attn_enabled && ep_size > 1`, `1..=256` zero-gather sharded stochastic/mixed with
    /// `top_p <= 1.0`, `draft_k in 1..=7`).
    #[expect(
        clippy::too_many_lines,
        reason = "routes legacy full-vocab fallback vs chunked DP-Attention greedy/sharded-stochastic draft in one linear path"
    )]
    fn dspark_draft_batch_dp(
        &mut self,
        items: &mut [DsparkBatchItem],
        max_extra: &[usize],
        draft_k: usize,
    ) -> Result<DsparkBatchDraftOutput> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        let nb = items.len();
        let min_nb = if self.dp_attn_enabled && self.ep_size > 1 {
            1
        } else {
            2
        };
        ensure!(
            (min_nb..=DSPARK_MAX_BATCH_STREAMS).contains(&nb),
            "dspark_draft_batch_dp nb ({nb}) must be in {min_nb}..={DSPARK_MAX_BATCH_STREAMS}"
        );
        ensure!(max_extra.len() == nb, "max_extra length mismatch");
        for (s_idx, it) in items.iter().enumerate() {
            ensure!(
                id_usize(it.tok_cur) < ds41::VOCAB_SIZE,
                "dspark_draft_batch_dp items[{s_idx}].tok_cur ({:#x}) out of vocab bounds",
                it.tok_cur
            );
        }
        if let Some(ref mut dsp) = self.dspark {
            dsp.dp_prob_last_valid = false;
            dsp.dp_prob_logits_direct_valid = false;
        }
        let any_stochastic = items.iter().any(|it| it.temperature > 1e-4);
        let has_top_p = any_stochastic
            && items
                .iter()
                .any(|it| it.temperature > 1e-4 && it.top_p < 0.9999);
        // Wave 42 + 56A + 57B + 60A: `C = 1` (`nb == 1`) unlocks full `DSPARK_MAX_K = 11`,
        // while `C >= 2` batched DP stays capped at `DSPARK_MAX_DP_BATCH_K = 7` and high-C
        // (`nb > trunc_threshold`) truncates `block` to `3` (`K = 2..=3`) or `1` (`K = 1`),
        // reusing the fixed `7,168`-row `dp_prob_draft_h_final` slab up to `C = 4,096` with 0 extra VRAM!
        let dp_max_k = if nb >= 2 {
            crate::dspark_control::DSPARK_MAX_DP_BATCH_K
        } else {
            MAX_K
        };
        let ks = draft_k.clamp(1, dp_max_k);
        let block = crate::dspark_control::dspark_dp_block_for_k(nb, ks);
        let head_stride = dspark_dp_head_stride(block, ks);
        let h_final_cap_rows = self
            .dspark
            .as_ref()
            .and_then(|d| d.dp_prob_draft_h_final.as_ref())
            .map_or(0, |buf| buf.len() / ds41::HIDDEN_SIZE);
        // Wave 36B + 56A + 60A: Zero-gather sharded stochastic drafting handles BOTH `top_p == 1.0`
        // AND `top_p < 1.0` up to `C = 4,096` whenever `nb * ks <= h_final_cap_rows` (`7,168`).
        let use_dp_sharded_prob = any_stochastic
            && self.dp_prob_dspark_max_streams() >= nb
            && nb.saturating_mul(ks) <= h_final_cap_rows;
        let saved_k_stride =
            if !use_dp_sharded_prob || nb.saturating_mul(head_stride) <= h_final_cap_rows {
                head_stride
            } else {
                ks.min(head_stride)
            };
        if any_stochastic && !use_dp_sharded_prob {
            ensure!(
                nb <= super::DSPARK_MAX_PROB_BATCH_STREAMS,
                "dspark_draft_batch_dp stochastic nb ({nb}) must be <= {}",
                super::DSPARK_MAX_PROB_BATCH_STREAMS
            );
            let max_cap = max_extra.iter().copied().max().unwrap_or(ks).min(ks);
            let k_eff = self.dspark_controller.choose_batch_draft_k(max_cap);
            let mut all_drafts = vec![[0u32; MAX_K]; nb];
            let mut raw_confs = vec![[1.0f32; MAX_K]; nb];
            for s_idx in 0..nb {
                let it = &mut items[s_idx];
                let d = if it.temperature > 1e-4 {
                    self.dspark_draft_k_prob(
                        it.seq_slot,
                        count_i32(it.pos - 1),
                        it.tok_cur,
                        it.temperature,
                        it.top_p,
                        &mut it.rng_state,
                        k_eff,
                        Some(s_idx),
                    )?
                } else {
                    self.dspark_draft_k(it.seq_slot, count_i32(it.pos - 1), it.tok_cur, k_eff)?
                };
                all_drafts[s_idx] = d;
                raw_confs[s_idx] = self.dspark_last_confidences();
            }
            {
                let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                let dst = dsp.d_batch_draft_ids.as_mut_slice();
                for (s_idx, d) in all_drafts.iter().enumerate() {
                    let base = s_idx * MAX_K;
                    dst[base..base + MAX_K].copy_from_slice(d);
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            return Ok((all_drafts, raw_confs));
        }
        self.flush_pending_dspark_seed()?;

        let ep_n = self.ep_size;
        let mut per_rank_streams: Vec<Vec<usize>> = (0..ep_n).map(|_| Vec::new()).collect();
        for (s_idx, it) in items.iter().enumerate() {
            let gslot = usize::try_from(it.seq_slot).unwrap_or(0);
            let (owner, _) = self.dp_slot_owner(gslot);
            per_rank_streams[owner].push(s_idx);
        }
        // Wave 34C + 34.5 + 36B + 56A + 58A: Support up to `DSPARK_MAX_BATCH_STREAMS = 1024`
        // (greedy AND zero-gather sharded stochastic/mixed with `top_p <= 1.0`) directly on idle
        // main `ScratchBuffers` (`dspark_dp_max_local_tokens() = 1,280` -> 256 local streams x 5
        // = ALL 1,024 global streams in ONE single 100%-CUDA-graphed pass!).
        let max_local_streams = (self.dspark_dp_max_local_tokens() / block).max(1);
        let dp_max_streams = self
            .dp_scratch
            .as_ref()
            .map_or(max_local_streams, |d| (d.max_global_b / block).max(1));
        let mut all_drafts = vec![[0u32; MAX_K]; nb];
        let mut raw_confs = vec![[1.0f32; MAX_K]; nb];
        let mut draft_slots = if use_dp_sharded_prob {
            vec![0usize; nb]
        } else {
            Vec::new()
        };
        let mut q_probs = if use_dp_sharded_prob {
            vec![[1.0f32; MAX_K]; nb]
        } else {
            Vec::new()
        };
        let mut q_meta = if use_dp_sharded_prob && has_top_p {
            vec![[[0.0f32; 3]; MAX_K]; nb]
        } else {
            Vec::new()
        };
        let mut draft_stream_off = 0usize;
        let mut n_chunks = 0usize;
        let mut rank_cursors = vec![0usize; ep_n];
        loop {
            let mut chunk_per_rank: Vec<Vec<usize>> = (0..ep_n).map(|_| Vec::new()).collect();
            let mut chunk_total = 0usize;
            for r in 0..ep_n {
                let avail = per_rank_streams[r].len().saturating_sub(rank_cursors[r]);
                if avail == 0 {
                    continue;
                }
                let rem_global = dp_max_streams.saturating_sub(chunk_total);
                if rem_global == 0 {
                    break;
                }
                let take = avail.min(max_local_streams).min(rem_global);
                let start = rank_cursors[r];
                chunk_per_rank[r].extend_from_slice(&per_rank_streams[r][start..start + take]);
                rank_cursors[r] += take;
                chunk_total += take;
            }
            if chunk_total == 0 {
                break;
            }
            let exec_nb = self.dspark_draft_batch_dp_chunk(
                items,
                &chunk_per_rank,
                chunk_total,
                nb,
                block,
                ks,
                saved_k_stride,
                h_final_cap_rows,
                use_dp_sharded_prob,
                has_top_p,
                draft_stream_off,
                &mut all_drafts,
                &mut raw_confs,
                &mut draft_slots,
                &mut q_probs,
                &mut q_meta,
            )?;
            draft_stream_off += exec_nb;
            n_chunks += 1;
        }
        if use_dp_sharded_prob && let Some(ref mut dsp) = self.dspark {
            // Wave 56A/57B/58C/60A: Record exact Markov `prev_tok` per `(draft_slot, step)` on Rank 0
            // using `saved_k_stride` (matching `dp_prob_draft_h_final`!) so high-C (`nb > 128` or
            // bucket-padded `exec_nb > 128`) verify chunks recompute draft logits bit-accurately.
            let max_dslot_plus_1 = draft_slots
                .iter()
                .copied()
                .max()
                .map_or(0, |m| m + 1)
                .max(nb);
            let mut draft_prev_toks = vec![u32::MAX; max_dslot_plus_1 * saved_k_stride];
            for (orig_s, &dslot) in draft_slots.iter().enumerate() {
                let base = dslot * saved_k_stride;
                draft_prev_toks[base] = items[orig_s].tok_cur;
                for step in 1..ks.min(saved_k_stride) {
                    draft_prev_toks[base + step] = all_drafts[orig_s][step - 1];
                }
            }
            let prob_cap_streams = dsp.dp_prob_draft_local_logits.as_ref().map_or(0, |buf| {
                (buf.len() / self.head_local_vocab.max(1)) / head_stride.max(1)
            });
            dsp.dp_prob_last_draft_slots = draft_slots;
            dsp.dp_prob_last_q_probs = q_probs;
            dsp.dp_prob_last_q_meta = q_meta;
            dsp.dp_prob_draft_prev_toks = draft_prev_toks;
            dsp.dp_prob_last_block = head_stride;
            dsp.dp_prob_last_saved_k_stride = saved_k_stride;
            dsp.dp_prob_last_has_top_p = has_top_p;
            dsp.dp_prob_logits_direct_valid = n_chunks == 1
                && saved_k_stride == head_stride
                && draft_stream_off <= super::DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS
                && draft_stream_off <= prob_cap_streams;
            dsp.dp_prob_last_valid = true;
        }
        for d in &all_drafts {
            self.validate_output_tokens("dspark_draft_batch_dp", &d[..ks])?;
        }
        Ok((all_drafts, raw_confs))
    }

    /// Executes one lockstep DP-Attention DSpark draft chunk (`chunk_nb <= 256` on 4 GPUs,
    /// `per_rank[r].len() * block <= batch_scratch.max_tokens`), writing drafts & confidences into
    /// `all_drafts[orig_s]` and `raw_confs[orig_s]` (and exact `q_probs`, `q_meta`, `draft_slots` when `is_prob`).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "packs per-rank chunk inputs, dispatches workers, runs/captures graph, and unpacks outputs in one linear step"
    )]
    fn dspark_draft_batch_dp_chunk(
        &mut self,
        items: &mut [DsparkBatchItem],
        per_rank_streams: &[Vec<usize>],
        nb: usize,
        total_nb: usize,
        block: usize,
        ks: usize,
        saved_k_stride: usize,
        h_final_cap_rows: usize,
        is_prob: bool,
        has_top_p: bool,
        draft_stream_off: usize,
        all_drafts: &mut [[u32; crate::dspark_control::DSPARK_MAX_K]],
        raw_confs: &mut [[f32; crate::dspark_control::DSPARK_MAX_K]],
        draft_slots: &mut [usize],
        q_probs: &mut [[f32; crate::dspark_control::DSPARK_MAX_K]],
        q_meta: &mut [[[f32; 3]; crate::dspark_control::DSPARK_MAX_K]],
    ) -> Result<usize> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        let ep_n = self.ep_size;
        let max_pos_i32 = count_i32(self.scratch.max_seq_len.saturating_sub(1));
        let max_rank_streams = (0..ep_n)
            .map(|r| per_rank_streams[r].len())
            .max()
            .unwrap_or(0);
        let max_local_streams = (self.dspark_dp_max_local_tokens() / block).max(1);
        let dp_max_streams = self
            .dp_scratch
            .as_ref()
            .map_or(max_local_streams, |d| (d.max_global_b / block).max(1));
        let has_reserved_dummy_slot =
            self.scratch.max_batch > self.narrow_mirror_base + self.narrow_max_slots;
        let dummy_slot = count_i32(self.scratch.max_batch.saturating_sub(1));
        let padded_local_s = dp_pad_draft_streams(max_rank_streams, max_local_streams);
        let padded_global_nb = padded_local_s.saturating_mul(ep_n);
        let prob_stream_cap = self.dp_prob_dspark_max_streams();
        let pad_extra = padded_global_nb.saturating_sub(nb);
        // Wave 58C + Wave 60A: Symmetric coarse bucket-padded DP `DSpark` draft graphs (`nb >= 2`)!
        // Pads retiring tail ranks with `dummy_slot` (`pos=0, tid=0`) so the entire
        // `C = 4,096 -> 1` drain hits coarse cached CUDA graphs while guaranteeing multi-chunk
        // `is_prob` batches never overflow `prob_stream_cap` or the fixed `7,168`-row `h_final` slab!
        let use_draft_bucket_pad = nb >= 2
            && ep_n > 1
            && super::dp_attn::dp_graph_bucket_enabled()
            && has_reserved_dummy_slot
            && padded_global_nb <= DSPARK_MAX_BATCH_STREAMS
            && padded_global_nb <= dp_max_streams
            && (!is_prob
                || (draft_stream_off == 0
                    && total_nb.saturating_add(pad_extra) <= prob_stream_cap
                    && total_nb.saturating_add(pad_extra)
                        <= super::DSPARK_MAX_DP_PROB_BATCH_STREAMS
                    && total_nb
                        .saturating_add(pad_extra)
                        .saturating_mul(saved_k_stride)
                        <= h_final_cap_rows));
        let exec_nb = if use_draft_bucket_pad {
            padded_global_nb
        } else {
            nb
        };
        let mut rank_counts = [0i32; 16];
        let mut packed_orig_stream: Vec<Option<usize>> = Vec::with_capacity(exec_nb);
        for r in 0..ep_n {
            let r_real = per_rank_streams[r].len();
            let r_exec = if use_draft_bucket_pad {
                padded_local_s
            } else {
                r_real
            };
            rank_counts[r] = count_i32(r_exec * block);
            for &orig_s in &per_rank_streams[r] {
                packed_orig_stream.push(Some(orig_s));
            }
            for _ in r_real..r_exec {
                packed_orig_stream.push(None);
            }
        }

        // Wait pending prefix saves for Rank 0's owned local slots.
        let r0_local_slots: Vec<i32> = per_rank_streams[0]
            .iter()
            .map(|&orig_s| {
                let gslot = usize::try_from(items[orig_s].seq_slot).unwrap_or(0);
                count_i32(gslot / ep_n)
            })
            .collect();
        if !r0_local_slots.is_empty() {
            self.wait_pending_prefix_save_for_slots(&r0_local_slots)?;
        }

        let local_nb0 = if use_draft_bucket_pad {
            padded_local_s
        } else {
            per_rank_streams[0].len()
        };
        let mut out_ids_init = Vec::with_capacity(exec_nb);
        let mut chunk_temps = if is_prob {
            vec![0.0f32; exec_nb]
        } else {
            Vec::new()
        };
        let mut chunk_top_ps = if is_prob && has_top_p {
            vec![1.0f32; exec_nb]
        } else {
            Vec::new()
        };
        let mut chunk_seeds = if is_prob {
            vec![0u64; ks * exec_nb]
        } else {
            Vec::new()
        };
        if is_prob {
            for (packed_s, opt_orig) in packed_orig_stream.iter().enumerate() {
                let Some(orig_s) = *opt_orig else {
                    continue;
                };
                let t = items[orig_s].temperature;
                if t > 1e-4 {
                    chunk_temps[packed_s] = t;
                    if has_top_p {
                        chunk_top_ps[packed_s] = items[orig_s].top_p;
                    }
                    for step in 0..ks {
                        chunk_seeds[step * exec_nb + packed_s] =
                            super::dp_attn::dp_splitmix64_next(&mut items[orig_s].rng_state);
                    }
                }
            }
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_batch_draft_tids.as_mut_slice();
            let pos = dsp.d_batch_draft_pos.as_mut_slice();
            let slots = dsp.d_batch_draft_slots.as_mut_slice();
            let start_pos = dsp.d_batch_start_pos.as_mut_slice();
            let out_ids = dsp.d_batch_out_ids.as_mut_slice();
            for (li, &orig_s) in per_rank_streams[0].iter().enumerate() {
                let it = &items[orig_s];
                let sp = count_i32(it.pos - 1);
                let lslot = count_i32(usize::try_from(it.seq_slot).unwrap_or(0) / ep_n);
                let base = li * block;
                tids[base] = it.tok_cur;
                for j in 1..block {
                    tids[base + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                }
                for j in 0..block {
                    pos[base + j] = (sp + 1 + count_i32(j)).min(max_pos_i32);
                    slots[base + j] = lslot;
                }
                start_pos[li] = sp;
            }
            for li in per_rank_streams[0].len()..local_nb0 {
                let base = li * block;
                tids[base] = 0;
                for j in 1..block {
                    tids[base + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                }
                for j in 0..block {
                    pos[base + j] = count_i32(j + 1).min(max_pos_i32);
                    slots[base + j] = dummy_slot;
                }
                start_pos[li] = 0;
            }
            if exec_nb == 1 && per_rank_streams[0].is_empty() {
                // Single-owner TP DSpark (`owner != 0`): populate replicated `d_batch_draft_tids` on Rank 0!
                let orig0 = packed_orig_stream[0].expect("nb==1 has real stream");
                tids[0] = items[orig0].tok_cur;
                for tid in tids.iter_mut().take(block).skip(1) {
                    *tid = ds41::DSPARK_NOISE_TOKEN_ID;
                }
            }
            for (packed_s, opt_orig) in packed_orig_stream.iter().enumerate() {
                let tok = opt_orig.map_or(0, |orig_s| items[orig_s].tok_cur);
                out_ids[packed_s * (block + 1)] = tok;
                out_ids_init.push(tok);
            }
            if is_prob {
                dsp.d_dp_prob_temps.as_mut_slice()[..exec_nb].copy_from_slice(&chunk_temps);
                if has_top_p {
                    dsp.d_dp_prob_top_ps.as_mut_slice()[..exec_nb].copy_from_slice(&chunk_top_ps);
                }
                let seed_dst = dsp.d_dp_prob_seeds.as_mut_slice();
                for step in 0..ks {
                    let dst_off = step * super::DSPARK_MAX_DP_PROB_BATCH_STREAMS;
                    seed_dst[dst_off..dst_off + exec_nb]
                        .copy_from_slice(&chunk_seeds[step * exec_nb..(step + 1) * exec_nb]);
                }
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        if let Some(ref mut pool) = self.ep_pool {
            pool.dispatch(|wi| {
                let r = wi + 1;
                let r_real = per_rank_streams[r].len();
                let lnb = if use_draft_bucket_pad {
                    padded_local_s
                } else {
                    r_real
                };
                let mut wtids = vec![0u32; lnb * block];
                let mut wpos = vec![0i32; lnb * block];
                let mut wslots = vec![0i32; lnb * block];
                let mut wsp = vec![0i32; lnb];
                for (li, &orig_s) in per_rank_streams[r].iter().enumerate() {
                    let it = &items[orig_s];
                    let sp = count_i32(it.pos - 1);
                    let lslot = count_i32(usize::try_from(it.seq_slot).unwrap_or(0) / ep_n);
                    let base = li * block;
                    wtids[base] = it.tok_cur;
                    for j in 1..block {
                        wtids[base + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                    }
                    for j in 0..block {
                        wpos[base + j] = (sp + 1 + count_i32(j)).min(max_pos_i32);
                        wslots[base + j] = lslot;
                    }
                    wsp[li] = sp;
                }
                for li in r_real..lnb {
                    let base = li * block;
                    wtids[base] = 0;
                    for j in 1..block {
                        wtids[base + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                    }
                    for j in 0..block {
                        wpos[base + j] = count_i32(j + 1).min(max_pos_i32);
                        wslots[base + j] = dummy_slot;
                    }
                    wsp[li] = 0;
                }
                super::ep_mesh::EpCommand::DpDsparkDraftBatch(
                    super::dp_attn::DpDsparkDraftBatchCmd {
                        nb_global: exec_nb,
                        local_nb: lnb,
                        block_size: block,
                        k_steps: ks,
                        rank_counts,
                        tids: wtids,
                        pos: wpos,
                        slots: wslots,
                        start_pos: wsp,
                        out_ids_init: out_ids_init.clone(),
                        is_prob,
                        has_top_p,
                        draft_stream_off,
                        saved_k_stride,
                        temperatures: chunk_temps.clone(),
                        top_ps: chunk_top_ps.clone(),
                        rng_seeds: chunk_seeds.clone(),
                    },
                )
            });
        }

        let head_stride = dspark_dp_head_stride(block, ks);
        let gkey_tag = u8::try_from(ks & 0x0F).unwrap_or(5)
            | dspark_block_tag_bits(block)
            | if has_top_p { 0x40 } else { 0 }
            | if is_prob { 0x80 } else { 0 };
        let gkey = super::dp_attn::dp_graph_key(&rank_counts, ep_n, gkey_tag);
        let allow_graph = !is_prob || (draft_stream_off == 0 && saved_k_stride == head_stride);
        let graph_hit = allow_graph
            && self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.draft_batch_graphs.contains_key(&gkey));
        if graph_hit {
            self.dp_scratch
                .as_ref()
                .expect("checked Some")
                .draft_batch_graphs[&gkey]
                .launch(&self.stream)?;
            self.stream.sync()?;
        } else {
            self.warm_dp_cublaslt_plans(local_nb0 * block, exec_nb * block)?;
            self.warm_dspark_dp_dense_plans(local_nb0 * block)?;
            // Warm both sharded lm_head AND Tensor-Core Markov head (`beta=1.0`, `ldc=row_stride`)
            // ONCE per unique chunk `(cur_s, head_stride, use_direct_prob_buf)` on idle GPU before
            // `ep_barrier` so no rank triggers lazy cuBLASLt heuristic/CUBIN loading mid-P2P step
            // AND repeated chunks (`cur_s = 256`/`204`) never run redundant dummy warmup GEMMs!
            let draft_math = if is_prob {
                DsparkDraftMath::Probabilistic
            } else {
                DsparkDraftMath::Greedy
            };
            let (use_direct_prob_buf, chunk_streams) = self.dspark_dp_lm_head_chunk_plan(
                exec_nb,
                head_stride,
                draft_math,
                draft_stream_off,
            );
            let mut unique_cur_s = Vec::new();
            let mut s_scan = 0usize;
            while s_scan < exec_nb {
                let cur_s = (exec_nb - s_scan).min(chunk_streams);
                if !unique_cur_s.contains(&cur_s) {
                    unique_cur_s.push(cur_s);
                }
                s_scan += cur_s;
            }
            let uncached_cur_s: Vec<usize> = unique_cur_s
                .into_iter()
                .filter(|&cur_s| {
                    let wk = (cur_s, head_stride, use_direct_prob_buf);
                    self.dp_scratch
                        .as_ref()
                        .is_some_and(|d| !d.warmed_draft_lm_head.contains(&wk))
                })
                .collect();
            if !uncached_cur_s.is_empty()
                && let Some(ref head) = self.head_weight
            {
                let dp = self.dp_scratch.as_ref().expect("dp_scratch");
                let dsp = self.dspark.as_ref().expect("dspark");
                let warm_logits_ptr = if use_direct_prob_buf {
                    dsp.dp_prob_draft_local_logits
                        .as_ref()
                        .context("dp_prob_draft_local_logits not allocated")?
                        .as_ptr()
                        .cast_mut()
                } else {
                    dp.local_logits.as_ptr().cast_mut()
                };
                let m_head_shard = dsp.markov_head_shard_ptr(self.head_vocab_offset);
                let row_stride = count_i32(head_stride * self.head_local_vocab);
                for &cur_s in &uncached_cur_s {
                    let cur_rows = cur_s * head_stride;
                    let _ = unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            dp.h_norm_global.as_ptr(),
                            head.as_ptr(),
                            warm_logits_ptr,
                            count_i32(cur_rows),
                            count_i32(self.head_local_vocab),
                            count_i32(ds41::HIDDEN_SIZE),
                            self.stream.raw(),
                        )
                    };
                    if dspark_use_mxfp8_lm_head()
                        && cur_rows <= super::PROGRESSIVE_LM_HEAD_MAX_M
                        && self.head_local_vocab.is_multiple_of(8)
                        && let Some(ref prog) = self.progressive_lm_head
                        && prog.ws_coarse_bf16.len() >= cur_rows * self.head_local_vocab
                        && prog.w_mxfp8.len() >= self.head_local_vocab * ds41::HIDDEN_SIZE
                    {
                        // SAFETY: pre-warms MXFP8 `lm_head` plan on idle GPU before `ep_barrier`.
                        let _ = unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                dp.h_norm_global.as_ptr(),
                                prog.w_mxfp8.as_ptr(),
                                prog.w_scale_swizzled.as_ptr(),
                                prog.ws_coarse_bf16.as_ptr().cast_mut(),
                                count_i32(cur_rows),
                                count_i32(self.head_local_vocab),
                                count_i32(ds41::HIDDEN_SIZE),
                                self.stream.raw(),
                            )
                        };
                    }
                    if cur_s >= 8 {
                        let _ = unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                                dsp.markov_emb_tmp.as_ptr(),
                                m_head_shard,
                                warm_logits_ptr,
                                count_i32(cur_s),
                                count_i32(self.head_local_vocab),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                row_stride,
                                self.stream.raw(),
                            )
                        };
                    }
                }
                self.stream.sync()?;
                if let Some(ref mut dp_mut) = self.dp_scratch {
                    for cur_s in uncached_cur_s {
                        dp_mut.warmed_draft_lm_head.insert((
                            cur_s,
                            head_stride,
                            use_direct_prob_buf,
                        ));
                    }
                }
            }
            if let Some(ref bar) = self.ep_barrier {
                bar.wait();
            }
            self.record_dspark_draft_batch_dp(
                local_nb0,
                exec_nb,
                &rank_counts,
                block,
                ks,
                is_prob,
                has_top_p,
                draft_stream_off,
                saved_k_stride,
                &self.stream,
            )?;
            self.stream.sync()?;
            let should_capture = if allow_graph && let Some(ref mut dp) = self.dp_scratch {
                let hits = dp.draft_batch_hits.entry(gkey).or_insert(0);
                *hits = hits.saturating_add(1);
                dp.draft_batch_graphs.len() < 48
                    && (*hits >= 2 || super::dp_attn::is_symmetric_counts(&rank_counts, ep_n))
            } else {
                false
            };
            if should_capture {
                let g = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft_batch_dp(
                        local_nb0,
                        exec_nb,
                        &rank_counts,
                        block,
                        ks,
                        is_prob,
                        has_top_p,
                        draft_stream_off,
                        saved_k_stride,
                        st,
                    )
                })?;
                if let Some(ref mut dp) = self.dp_scratch {
                    dp.draft_batch_graphs.insert(gkey, g);
                }
            }
        }
        if let Some(ref pool) = self.ep_pool {
            pool.wait_all()?;
        }

        let has_conf = self.dspark().confidence_weight.is_some();
        {
            let dsp = self.dspark_mut();
            let out = dsp.d_batch_out_ids.as_slice();
            let conf_sl = dsp.d_batch_confidence.as_slice();
            let step_q_sl = dsp.d_dp_prob_step_q.as_slice();
            let step_meta_sl = dsp.d_dp_prob_step_q_meta.as_slice();
            for (packed_s, opt_orig) in packed_orig_stream.iter().enumerate() {
                let Some(orig_s) = *opt_orig else {
                    continue;
                };
                let o_base = packed_s * (block + 1) + 1;
                let mut d = [0u32; MAX_K];
                d[..ks].copy_from_slice(&out[o_base..o_base + ks]);
                all_drafts[orig_s] = d;
                if has_conf {
                    let c_base = packed_s * block;
                    let mut rc = [0.0f32; MAX_K];
                    rc[..ks].copy_from_slice(&conf_sl[c_base..c_base + ks]);
                    raw_confs[orig_s] = rc;
                }
                if is_prob {
                    draft_slots[orig_s] = draft_stream_off + packed_s;
                    let mut qp = [1.0f32; MAX_K];
                    for (step, slot) in qp.iter_mut().enumerate().take(ks) {
                        *slot =
                            step_q_sl[step * super::DSPARK_MAX_DP_PROB_BATCH_STREAMS + packed_s];
                    }
                    q_probs[orig_s] = qp;
                    if has_top_p {
                        let mut qm = [[0.0f32; 3]; MAX_K];
                        for (step, slot) in qm.iter_mut().enumerate().take(ks) {
                            let mo =
                                (step * super::DSPARK_MAX_DP_PROB_BATCH_STREAMS + packed_s) * 3;
                            *slot = [step_meta_sl[mo], step_meta_sl[mo + 1], step_meta_sl[mo + 2]];
                        }
                        q_meta[orig_s] = qm;
                    }
                }
            }
        }
        Ok(exec_nb)
    }

    /// Worker-side DP-Attention multi-stream DSpark draft (`ranks 1..ep_size`, greedy or sharded stochastic).
    #[expect(
        clippy::too_many_lines,
        reason = "stages worker UVA inputs, warms cuBLASLt plans, runs eager or cached draft CUDA Graph in one linear step"
    )]
    pub(super) fn worker_dp_dspark_draft_batch(
        &mut self,
        cmd: &super::dp_attn::DpDsparkDraftBatchCmd,
    ) -> Result<()> {
        self.flush_pending_dspark_seed()?;
        let block = cmd.block_size.max(1);
        let local_b = cmd.local_nb * block;
        if cmd.local_nb > 0 {
            let local_slots: Vec<i32> = (0..cmd.local_nb).map(|li| cmd.slots[li * block]).collect();
            self.wait_pending_prefix_save_for_slots(&local_slots)?;
            let dsp = self.dspark_mut();
            dsp.d_batch_draft_tids.as_mut_slice()[..local_b].copy_from_slice(&cmd.tids[..local_b]);
            dsp.d_batch_draft_pos.as_mut_slice()[..local_b].copy_from_slice(&cmd.pos[..local_b]);
            dsp.d_batch_draft_slots.as_mut_slice()[..local_b]
                .copy_from_slice(&cmd.slots[..local_b]);
            dsp.d_batch_start_pos.as_mut_slice()[..cmd.local_nb]
                .copy_from_slice(&cmd.start_pos[..cmd.local_nb]);
        } else if cmd.nb_global == 1 && !cmd.out_ids_init.is_empty() {
            // Single-owner TP DSpark (`peer rank`): populate replicated `d_batch_draft_tids`!
            let dsp = self.dspark_mut();
            let tids = dsp.d_batch_draft_tids.as_mut_slice();
            tids[0] = cmd.out_ids_init[0];
            for tid in tids.iter_mut().take(block).skip(1) {
                *tid = ds41::DSPARK_NOISE_TOKEN_ID;
            }
        }
        {
            let dsp = self.dspark_mut();
            let out_ids = dsp.d_batch_out_ids.as_mut_slice();
            for (packed_s, &tok) in cmd.out_ids_init.iter().enumerate() {
                out_ids[packed_s * (block + 1)] = tok;
            }
            if cmd.is_prob {
                let nb = cmd.nb_global;
                let ks = cmd.k_steps.min(block);
                dsp.d_dp_prob_temps.as_mut_slice()[..nb].copy_from_slice(&cmd.temperatures[..nb]);
                if cmd.has_top_p && !cmd.top_ps.is_empty() {
                    dsp.d_dp_prob_top_ps.as_mut_slice()[..nb].copy_from_slice(&cmd.top_ps[..nb]);
                }
                let seed_dst = dsp.d_dp_prob_seeds.as_mut_slice();
                for step in 0..ks {
                    let dst_off = step * super::DSPARK_MAX_DP_PROB_BATCH_STREAMS;
                    seed_dst[dst_off..dst_off + nb]
                        .copy_from_slice(&cmd.rng_seeds[step * nb..(step + 1) * nb]);
                }
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let head_stride = dspark_dp_head_stride(block, cmd.k_steps);
        let gkey_tag = u8::try_from(cmd.k_steps & 0x0F).unwrap_or(5)
            | dspark_block_tag_bits(block)
            | if cmd.has_top_p { 0x40 } else { 0 }
            | if cmd.is_prob { 0x80 } else { 0 };
        let gkey = super::dp_attn::dp_graph_key(&cmd.rank_counts, self.ep_size, gkey_tag);
        let allow_graph =
            !cmd.is_prob || (cmd.draft_stream_off == 0 && cmd.saved_k_stride == head_stride);
        let graph_hit = allow_graph
            && self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.draft_batch_graphs.contains_key(&gkey));
        if graph_hit {
            self.dp_scratch
                .as_ref()
                .expect("checked Some")
                .draft_batch_graphs[&gkey]
                .launch(&self.stream)?;
            self.stream.sync()?;
            return Ok(());
        }
        self.warm_dp_cublaslt_plans(local_b, cmd.nb_global * block)?;
        self.warm_dspark_dp_dense_plans(local_b)?;
        let draft_math = if cmd.is_prob {
            DsparkDraftMath::Probabilistic
        } else {
            DsparkDraftMath::Greedy
        };
        let (use_direct_prob_buf, chunk_streams) = self.dspark_dp_lm_head_chunk_plan(
            cmd.nb_global,
            head_stride,
            draft_math,
            cmd.draft_stream_off,
        );
        let mut unique_cur_s = Vec::new();
        let mut s_scan = 0usize;
        while s_scan < cmd.nb_global {
            let cur_s = (cmd.nb_global - s_scan).min(chunk_streams);
            if !unique_cur_s.contains(&cur_s) {
                unique_cur_s.push(cur_s);
            }
            s_scan += cur_s;
        }
        let uncached_cur_s: Vec<usize> = unique_cur_s
            .into_iter()
            .filter(|&cur_s| {
                let wk = (cur_s, head_stride, use_direct_prob_buf);
                self.dp_scratch
                    .as_ref()
                    .is_some_and(|d| !d.warmed_draft_lm_head.contains(&wk))
            })
            .collect();
        if !uncached_cur_s.is_empty()
            && let Some(ref head) = self.head_weight
        {
            let dp = self.dp_scratch.as_ref().expect("dp_scratch");
            let dsp = self.dspark.as_ref().expect("dspark");
            let warm_logits_ptr = if use_direct_prob_buf {
                dsp.dp_prob_draft_local_logits
                    .as_ref()
                    .context("dp_prob_draft_local_logits not allocated")?
                    .as_ptr()
                    .cast_mut()
            } else {
                dp.local_logits.as_ptr().cast_mut()
            };
            let m_head_shard = dsp.markov_head_shard_ptr(self.head_vocab_offset);
            let row_stride = count_i32(head_stride * self.head_local_vocab);
            for &cur_s in &uncached_cur_s {
                let cur_rows = cur_s * head_stride;
                let _ = unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        dp.h_norm_global.as_ptr(),
                        head.as_ptr(),
                        warm_logits_ptr,
                        count_i32(cur_rows),
                        count_i32(self.head_local_vocab),
                        count_i32(ds41::HIDDEN_SIZE),
                        self.stream.raw(),
                    )
                };
                if dspark_use_mxfp8_lm_head()
                    && cur_rows <= super::PROGRESSIVE_LM_HEAD_MAX_M
                    && self.head_local_vocab.is_multiple_of(8)
                    && let Some(ref prog) = self.progressive_lm_head
                    && prog.ws_coarse_bf16.len() >= cur_rows * self.head_local_vocab
                    && prog.w_mxfp8.len() >= self.head_local_vocab * ds41::HIDDEN_SIZE
                {
                    // SAFETY: pre-warms MXFP8 `lm_head` plan on idle GPU before `ep_barrier`.
                    let _ = unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            dp.h_norm_global.as_ptr(),
                            prog.w_mxfp8.as_ptr(),
                            prog.w_scale_swizzled.as_ptr(),
                            prog.ws_coarse_bf16.as_ptr().cast_mut(),
                            count_i32(cur_rows),
                            count_i32(self.head_local_vocab),
                            count_i32(ds41::HIDDEN_SIZE),
                            self.stream.raw(),
                        )
                    };
                }
                if cur_s >= 8 {
                    let _ = unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                            dsp.markov_emb_tmp.as_ptr(),
                            m_head_shard,
                            warm_logits_ptr,
                            count_i32(cur_s),
                            count_i32(self.head_local_vocab),
                            count_i32(ds41::DSPARK_MARKOV_RANK),
                            row_stride,
                            self.stream.raw(),
                        )
                    };
                }
            }
            self.stream.sync()?;
            if let Some(ref mut dp_mut) = self.dp_scratch {
                for cur_s in uncached_cur_s {
                    dp_mut
                        .warmed_draft_lm_head
                        .insert((cur_s, head_stride, use_direct_prob_buf));
                }
            }
        }
        if let Some(ref bar) = self.ep_barrier {
            bar.wait();
        }
        self.record_dspark_draft_batch_dp(
            cmd.local_nb,
            cmd.nb_global,
            &cmd.rank_counts,
            block,
            cmd.k_steps,
            cmd.is_prob,
            cmd.has_top_p,
            cmd.draft_stream_off,
            cmd.saved_k_stride,
            &self.stream,
        )?;
        self.stream.sync()?;
        let should_capture = if allow_graph && let Some(ref mut dp) = self.dp_scratch {
            let hits = dp.draft_batch_hits.entry(gkey).or_insert(0);
            *hits = hits.saturating_add(1);
            dp.draft_batch_graphs.len() < 48
                && (*hits >= 2
                    || super::dp_attn::is_symmetric_counts(&cmd.rank_counts, self.ep_size))
        } else {
            false
        };
        if should_capture {
            let g = CudaGraphExec::capture(&self.stream, |st| {
                self.record_dspark_draft_batch_dp(
                    cmd.local_nb,
                    cmd.nb_global,
                    &cmd.rank_counts,
                    block,
                    cmd.k_steps,
                    cmd.is_prob,
                    cmd.has_top_p,
                    cmd.draft_stream_off,
                    cmd.saved_k_stride,
                    st,
                )
            })?;
            if let Some(ref mut dp) = self.dp_scratch {
                dp.draft_batch_graphs.insert(gkey, g);
            }
        }
        Ok(())
    }

    /// Wave 58A: Super-Batch-aware DP-Attention batched `DSpark` + chained `SA-16` decode/verify.
    ///
    /// Delegates directly to [`Self::forward_real_dspark_decode_batch_with_chain`] whenever
    /// `!self.dp_attn_enabled || self.scratch.local_step_cap <= 1024`, and lifts `per_rank_cap`
    /// to `(dp.max_global_b / ep_size).min(self.scratch.local_step_cap)` (`2,048`) when Wave 58A
    /// DP superbatching (`dp_max_global_b = 8,192`) is active so `C = 1,024 x K = 5` (`local_b = 1,536`,
    /// `B_global = 6,144`) drafts in 1 single graphed pass and verifies in ONE 2-wave strip-attention
    /// + weight-stationary Super-Batch `MoE` pass!
    ///
    /// # Errors
    ///
    /// Propagates batch validation, CUDA launch/sync, or token validation errors from the draft
    /// and verify steps.
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors forward_real_dspark_decode_batch_with_chain with Wave 58A local_step_cap=2048 per-rank budget"
    )]
    pub fn forward_real_dspark_decode_batch_superbatch_with_chain<F>(
        &mut self,
        items: &mut [DsparkBatchItem],
        dspark_sync: crate::dspark_control::DsparkAvailability,
        sa_chain_probe: F,
    ) -> super::prefill::DsparkBatchDecodeReturn
    where
        F: Fn(usize, &[u32], usize, f32) -> Option<crate::suffix_draft::CopyDraftMatch>,
    {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        const MAX_CHAIN_K: usize = crate::dspark_control::MAX_CHAINED_VERIFY_K;
        if !self.dp_attn_enabled || self.scratch.local_step_cap <= 1024 {
            return self.forward_real_dspark_decode_batch_with_chain(
                items,
                dspark_sync,
                sa_chain_probe,
            );
        }
        let nb = items.len();
        ensure!(
            (2..=DSPARK_MAX_BATCH_STREAMS).contains(&nb),
            "dspark batch size {nb} must be in 2..={DSPARK_MAX_BATCH_STREAMS}"
        );
        let max_cap = self
            .dp_scratch
            .as_ref()
            .map_or(self.scratch.max_batch, |d| d.max_global_b);
        let per_rank_cap: usize = (max_cap / self.ep_size.max(1)).min(self.scratch.local_step_cap);
        let mut rank_stream_counts = [0usize; 16];
        let mut active_ranks = 0usize;
        for it in items.iter() {
            let (owner, _) = self.dp_slot_owner(idx_usize(it.seq_slot));
            if owner < 16 {
                if rank_stream_counts[owner] == 0 {
                    active_ranks += 1;
                }
                rank_stream_counts[owner] += 1;
            }
        }
        let max_rank_cnt = rank_stream_counts[..self.ep_size.min(16)]
            .iter()
            .copied()
            .max()
            .unwrap_or(nb);
        let total_budget: usize = (per_rank_cap * active_ranks.max(1)).min(nb * (MAX_K + 1));
        ensure!(total_budget <= max_cap);
        self.flush_async_prefill()?;
        self.last_decode_drafter = super::LastDecodeDrafter::PlainOrDspark;
        let flight = FlightGuard::enter(
            self.metrics.as_ref(),
            FlightPhase::DecodeDspark,
            total_budget,
        );

        let mut max_extra: Vec<usize> = Vec::with_capacity(nb);
        let mut max_extra_chained: Vec<usize> = Vec::with_capacity(nb);
        for it in items.iter() {
            ensure!(
                it.pos > 0 && it.pos < self.scratch.max_seq_len,
                "dspark batch item pos ({}) out of bounds 1..{}",
                it.pos,
                self.scratch.max_seq_len
            );
            let room = self.scratch.max_seq_len.saturating_sub(it.pos + 1);
            let emit_room = room.min(it.max_emit.saturating_sub(1));
            max_extra.push(emit_room.min(MAX_K));
            max_extra_chained.push(emit_room.min(MAX_CHAIN_K));
        }

        let all_greedy = items.iter().all(|it| it.temperature <= 1e-4);
        let is_stochastic = !all_greedy;
        let has_top_p = items
            .iter()
            .any(|it| it.temperature > 1e-4 && it.top_p < 0.9999);
        let avg_pos: usize = items.iter().map(|it| it.pos).sum::<usize>() / nb.max(1);
        let dp_ctx_b = crate::dspark_control::dp_ctx_bucket(avg_pos);
        let batch_mode = if all_greedy {
            crate::dspark_control::DsparkSamplingMode::Greedy
        } else {
            crate::dspark_control::DsparkSamplingMode::Stochastic
        };
        let dspark_avail = if self.has_dspark()
            && dspark_sync == crate::dspark_control::DsparkAvailability::Ready
        {
            crate::dspark_control::DsparkAvailability::Ready
        } else {
            crate::dspark_control::DsparkAvailability::Unavailable
        };
        let allow_stoch_sa16 = crate::suffix_draft::sa16_enabled()
            && self.ep_size > 1
            && self.head_weight.is_some()
            && self
                .dspark
                .as_ref()
                .is_some_and(|d| d.dp_prob_max_streams >= 1);
        let valid_pld_matches: Vec<Option<crate::suffix_draft::SuffixMatch>> = items
            .iter()
            .enumerate()
            .map(|(s_idx, it)| {
                let m = it.pld_match?;
                if m.len == 0 || max_extra[s_idx] == 0 {
                    return None;
                }
                if it.temperature > 1e-4
                    && (!allow_stoch_sa16
                        || m.ngram_len < crate::suffix_draft::sa16_min_match_len(it.temperature))
                {
                    return None;
                }
                Some(m)
            })
            .collect();
        let pld_hints: Vec<Option<crate::dspark_control::PldMatchHint>> = if nb <= 8 {
            valid_pld_matches
                .iter()
                .map(|opt| opt.map(crate::suffix_draft::SuffixMatch::hint))
                .collect()
        } else {
            vec![None; nb]
        };
        let batch_choice = self.dspark_controller.choose_batch_strategy(
            batch_mode,
            dspark_avail,
            &max_extra,
            &pld_hints,
            total_budget,
        );

        let mut dp_chosen_k: Option<usize> = None;
        let mut dspark_k_limits = vec![0usize; nb];
        let (all_drafts, raw_confs, mut verify_lens, draft_us, used_pld) = match batch_choice {
            crate::dspark_control::BatchDraftChoice::Pld { verify_lens } => {
                self.last_decode_drafter = super::LastDecodeDrafter::CpuPld;
                let drafts: Vec<[u32; MAX_CHAIN_K]> = items
                    .iter()
                    .map(|it| {
                        let mut out = [0u32; MAX_CHAIN_K];
                        if let Some(m) = it.pld_match {
                            out[..MAX_K].copy_from_slice(&m.draft);
                        }
                        out
                    })
                    .collect();
                (drafts, vec![[0.0f32; MAX_K]; nb], verify_lens, 0u64, true)
            }
            crate::dspark_control::BatchDraftChoice::Plain => {
                let mut drafts = vec![[0u32; MAX_CHAIN_K]; nb];
                let mut vl = vec![1usize; nb];
                let mut any_sa = false;
                if !all_greedy && allow_stoch_sa16 {
                    for s_idx in 0..nb {
                        if let Some(m) = valid_pld_matches[s_idx] {
                            let sa_k = m.len.min(max_extra[s_idx]).min(MAX_K);
                            if sa_k > 0 {
                                drafts[s_idx][..sa_k].copy_from_slice(&m.draft[..sa_k]);
                                vl[s_idx] = 1 + sa_k;
                                any_sa = true;
                            }
                        }
                    }
                    if any_sa {
                        self.last_decode_drafter = super::LastDecodeDrafter::CpuPld;
                    }
                }
                (drafts, vec![[0.0f32; MAX_K]; nb], vl, 0u64, any_sa)
            }
            crate::dspark_control::BatchDraftChoice::Dspark => {
                let max_extra_max = max_extra.iter().copied().max().unwrap_or(0);
                let k = self.dspark_controller.choose_dp_adaptive_dspark_k(
                    nb,
                    max_rank_cnt,
                    self.ep_size.max(1),
                    per_rank_cap,
                    max_cap,
                    dp_ctx_b,
                    is_stochastic,
                    has_top_p,
                    max_extra_max,
                );
                dp_chosen_k = Some(k);
                if k == 0 {
                    let mut drafts = vec![[0u32; MAX_CHAIN_K]; nb];
                    let mut vl = vec![1usize; nb];
                    let mut any_sa = false;
                    // Wave 60A polish: Never let a handful of stray CPU PLD matches at high C
                    // (`nb > 64`) bump the entire 256..4096-stream symmetric CUDA Graph bucket
                    // (e.g. pushing C=4096 from 1-wave 1024 -> 2-wave 1280 for +50 ms/step!).
                    if nb <= 64 {
                        for s_idx in 0..nb {
                            if let Some(m) = valid_pld_matches[s_idx] {
                                let sa_k = m.len.min(max_extra[s_idx]).min(MAX_K);
                                if sa_k > 0 {
                                    drafts[s_idx][..sa_k].copy_from_slice(&m.draft[..sa_k]);
                                    vl[s_idx] = 1 + sa_k;
                                    any_sa = true;
                                }
                            }
                        }
                    }
                    if any_sa {
                        self.last_decode_drafter = super::LastDecodeDrafter::CpuPld;
                    }
                    (drafts, vec![[0.0f32; MAX_K]; nb], vl, 0u64, any_sa)
                } else {
                    flight.set_subop(FlightSubop::DsparkDraft);
                    let t0 = Instant::now();
                    let (d, rc) = self.dspark_draft_batch_k(items, &max_extra, k)?;
                    let cal_confs: Vec<[f32; MAX_K]> = rc
                        .iter()
                        .map(|&c| self.dspark_controller.calibrate_confidences(c))
                        .collect();
                    let d_us = total_u64(t0.elapsed().as_micros());
                    let vl_raw: Vec<usize> = max_extra.iter().map(|&me| 1 + me.min(k)).collect();
                    let vl_base = self.maybe_prune_dspark_vl_by_cum_q(
                        items,
                        &vl_raw,
                        per_rank_cap,
                        dp_ctx_b,
                        d_us,
                    );

                    let dp_sharded_prob_ready = self.ep_size > 1
                        && self.head_weight.is_some()
                        && self.dspark.as_ref().is_some_and(|dsp| {
                            dsp.dp_prob_last_valid && dsp.dp_prob_max_streams >= nb
                        });
                    let can_chain_sa = super::prefill::chained_sa_env_enabled()
                        && (!is_stochastic || dp_sharded_prob_ready);
                    let mut sa_matches: Vec<Option<crate::suffix_draft::CopyDraftMatch>> =
                        vec![None; nb];
                    if can_chain_sa {
                        for s in 0..nb {
                            let dk_s = vl_base[s].saturating_sub(1);
                            let sa_room = max_extra_chained[s].saturating_sub(dk_s);
                            if dk_s > 0 && sa_room > 0 {
                                sa_matches[s] =
                                    sa_chain_probe(s, &d[s][..dk_s], sa_room, items[s].temperature);
                            }
                        }
                    }

                    let mut final_vl = if super::prefill::echo_waterfill_env_enabled() {
                        let mut echo_lanes = Vec::with_capacity(nb);
                        for s in 0..nb {
                            let (dp_rank, _) = self.dp_slot_owner(idx_usize(items[s].seq_slot));
                            let dk_s = vl_base[s].saturating_sub(1);
                            let sa_room = max_extra_chained[s].saturating_sub(dk_s);
                            let (sa_chain_k, sa_ngram_len) =
                                sa_matches[s].map_or((0, 0), |m| (m.len.min(sa_room), m.ngram_len));
                            echo_lanes.push(crate::dspark_control::EchoLaneSpec {
                                dp_rank,
                                max_extra: max_extra_chained[s],
                                dspark_k: dk_s,
                                sa_chain_k,
                                sa_ngram_len,
                                lane_accept_ewma: items[s].lane_accept_ewma,
                                dspark_confs: cal_confs[s],
                            });
                        }
                        crate::dspark_control::allocate_echo_waterfill_lens(
                            &echo_lanes,
                            self.ep_size.max(1),
                            per_rank_cap,
                            false,
                        )
                    } else if can_chain_sa {
                        (0..nb)
                            .map(|s| {
                                let dk_s = vl_base[s].saturating_sub(1);
                                let sa_room = max_extra_chained[s].saturating_sub(dk_s);
                                let sa_len = sa_matches[s].map_or(0, |m| m.len.min(sa_room));
                                1 + dk_s + sa_len
                            })
                            .collect()
                    } else {
                        vl_base.clone()
                    };

                    let mut drafts = vec![[0u32; MAX_CHAIN_K]; nb];
                    for s in 0..nb {
                        let dk_avail = vl_base[s].saturating_sub(1);
                        let k_s = final_vl[s].saturating_sub(1).min(max_extra_chained[s]);
                        let dk_used = k_s.min(dk_avail);
                        if dk_used > 0 {
                            drafts[s][..dk_used].copy_from_slice(&d[s][..dk_used]);
                        }
                        let sa_used = k_s.saturating_sub(dk_used);
                        if sa_used > 0
                            && let Some(cm) = sa_matches[s]
                        {
                            let copy_n = sa_used.min(cm.len);
                            drafts[s][dk_used..dk_used + copy_n]
                                .copy_from_slice(&cm.draft[..copy_n]);
                            final_vl[s] = 1 + dk_used + copy_n;
                        } else {
                            final_vl[s] = 1 + dk_used;
                        }
                        dspark_k_limits[s] = dk_used;
                    }
                    (drafts, rc, final_vl, d_us, false)
                }
            }
        };

        // Guarantee every DP rank verifies `<= per_rank_cap` (`2,048` in Wave 58A superbatch mode)
        // local tokens so 2-wave strip-attention + 2-strip overlapped Layer-39 `dspark_seed_kv`
        // keeps every slot's DSpark window 100% synced!
        for owner in 0..self.ep_size.min(16) {
            loop {
                let mut sum = 0usize;
                let mut max_idx = None;
                let mut max_vl = 1usize;
                for (s_idx, it) in items.iter().enumerate() {
                    let (r, _) = self.dp_slot_owner(idx_usize(it.seq_slot));
                    if r == owner {
                        sum += verify_lens[s_idx];
                        if verify_lens[s_idx] > max_vl {
                            max_vl = verify_lens[s_idx];
                            max_idx = Some(s_idx);
                        }
                    }
                }
                if sum <= per_rank_cap {
                    break;
                }
                if let Some(mi) = max_idx {
                    verify_lens[mi] -= 1;
                    dspark_k_limits[mi] =
                        dspark_k_limits[mi].min(verify_lens[mi].saturating_sub(1));
                } else {
                    break;
                }
            }
        }
        let total_toks: usize = verify_lens.iter().sum();

        flight.set_subop(FlightSubop::DsparkVerify);
        let dp_graphs_before = self.dp_scratch.as_ref().map_or(0, |d| d.graphs.len());
        let t1 = Instant::now();
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut verify_tids = Vec::with_capacity(total_toks);
        let mut verify_pos = Vec::with_capacity(total_toks);
        let mut verify_slots = Vec::with_capacity(total_toks);
        let mut hists = Vec::with_capacity(total_toks);
        let mut row_temps = Vec::with_capacity(total_toks);
        let mut row_top_ps = Vec::with_capacity(total_toks);
        let mut row_offsets = Vec::with_capacity(nb);
        let mut after_hists: Vec<Vec<[i64; 3]>> = Vec::with_capacity(nb);
        for (s_idx, it) in items.iter().enumerate() {
            let vlen = verify_lens[s_idx];
            row_offsets.push(verify_tids.len());
            let mut cur_h = it.init_hist;
            let mut seq_after = Vec::with_capacity(vlen);
            for j in 0..vlen {
                let tid = if j == 0 {
                    it.tok_cur
                } else {
                    all_drafts[s_idx][j - 1]
                };
                verify_tids.push(tid);
                verify_pos.push(count_i32(it.pos + j));
                verify_slots.push(it.seq_slot);
                hists.push(cur_h);
                if vlen == 1 && it.temperature > 1e-4 {
                    row_temps.push(it.temperature);
                    row_top_ps.push(it.top_p);
                } else {
                    row_temps.push(0.0);
                    row_top_ps.push(1.0);
                }
                let cid = self
                    .engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |h| h.compress_id(tid));
                cur_h = [cur_h[1], cur_h[2], cid];
                seq_after.push(cur_h);
            }
            after_hists.push(seq_after);
        }
        let any_stochastic_reject = items
            .iter()
            .enumerate()
            .any(|(s_idx, it)| it.temperature > 1e-4 && verify_lens[s_idx] > 1);
        let any_dspark_verify =
            (0..nb).any(|s_idx| verify_lens[s_idx] > 1 && dspark_k_limits[s_idx] > 0);
        let use_dp_sharded_prob_verify = any_stochastic_reject
            && self.ep_size > 1
            && self.head_weight.is_some()
            && self.dspark.as_ref().is_some_and(|d| {
                if any_dspark_verify {
                    d.dp_prob_last_valid
                        && d.dp_prob_max_streams >= nb
                        && d.dp_prob_last_draft_slots.len() == nb
                        && d.dp_prob_last_q_probs.len() == nb
                } else {
                    d.dp_prob_max_streams >= 1
                }
            });

        let (sharded_verify_out, target_preds) = if use_dp_sharded_prob_verify {
            let (draft_slots, draft_q_probs, draft_q_meta, draft_block_size, draft_has_top_p) = {
                let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                dsp.dp_prob_last_valid = false;
                if any_dspark_verify {
                    (
                        std::mem::take(&mut dsp.dp_prob_last_draft_slots),
                        std::mem::take(&mut dsp.dp_prob_last_q_probs),
                        std::mem::take(&mut dsp.dp_prob_last_q_meta),
                        dsp.dp_prob_last_block,
                        dsp.dp_prob_last_has_top_p,
                    )
                } else {
                    (Vec::new(), Vec::new(), Vec::new(), 0usize, false)
                }
            };
            let verify_has_top_p = draft_has_top_p || has_top_p;
            let mut verify_streams = Vec::with_capacity(nb);
            for (s_idx, it) in items.iter_mut().enumerate() {
                let k_s = verify_lens[s_idx] - 1;
                let dk_s = dspark_k_limits[s_idx].min(k_s);
                let (temp, tp, seed) = if it.temperature > 1e-4 {
                    (
                        it.temperature,
                        it.top_p,
                        super::dp_attn::dp_splitmix64_next(&mut it.rng_state),
                    )
                } else {
                    (0.0, 1.0, 0)
                };
                let (dslot, dq_probs, dq_meta) = if dk_s == 0 {
                    let q = if k_s > 0 {
                        [1.0f32; MAX_CHAIN_K]
                    } else {
                        [0.0f32; MAX_CHAIN_K]
                    };
                    (usize::MAX, q, [[0.0f32; 3]; MAX_K])
                } else {
                    let mut q = [1.0f32; MAX_CHAIN_K];
                    q[..dk_s].copy_from_slice(&draft_q_probs[s_idx][..dk_s]);
                    (
                        draft_slots[s_idx],
                        q,
                        draft_q_meta
                            .get(s_idx)
                            .copied()
                            .unwrap_or([[0.0f32; 3]; MAX_K]),
                    )
                };
                verify_streams.push(super::dp_attn::DpProbVerifyStream {
                    stream_idx: s_idx,
                    row_off: row_offsets[s_idx],
                    k_steps: k_s,
                    draft_slot: dslot,
                    dspark_k_limit: dk_s,
                    draft_ids: all_drafts[s_idx],
                    draft_q_probs: dq_probs,
                    draft_q_meta: dq_meta,
                    temperature: temp,
                    top_p: tp,
                    rng_seed: seed,
                });
            }
            let out = self.dp_forward_real_step_sharded_prob_verify(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                &verify_streams,
                draft_block_size,
                verify_has_top_p,
            )?;
            (Some(out), Vec::new())
        } else {
            if let Some(ref mut dsp) = self.dspark {
                dsp.dp_prob_last_valid = false;
            }
            let mut batch_reject_rows = Vec::new();
            if any_stochastic_reject {
                let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                let p = dsp.d_reject_params.as_mut_slice();
                for (s_idx, it) in items.iter_mut().enumerate() {
                    let k_s = verify_lens[s_idx] - 1;
                    if it.temperature > 1e-4 && k_s >= 1 {
                        let base = s_idx * super::DSPARK_REJECT_PARAMS_STRIDE;
                        p[base] = it.temperature;
                        p[base + 1] = it.top_p;
                        for i in 0..k_s {
                            p[base + 2 + i] = next_uniform_f32(&mut it.rng_state);
                        }
                        p[base + 2 + k_s] = next_uniform_f32(&mut it.rng_state);
                        batch_reject_rows.push(super::decode::BatchRejectRow {
                            stream_idx: s_idx,
                            row_off: row_offsets[s_idx],
                            k_steps: k_s,
                        });
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            }
            let mut step_rng = items.first().map_or(0u64, |it| it.rng_state);
            let preds = if any_stochastic_reject {
                self.forward_real_step_full_logits(
                    &verify_tids,
                    &verify_pos,
                    &verify_slots,
                    &hists,
                    &row_temps,
                    &row_top_ps,
                    &mut step_rng,
                    &batch_reject_rows,
                )?
            } else {
                self.forward_real_step(
                    &verify_tids,
                    &verify_pos,
                    &verify_slots,
                    &hists,
                    &row_temps,
                    &row_top_ps,
                    &mut step_rng,
                )?
            };
            let any_vlen1_stochastic = verify_lens
                .iter()
                .enumerate()
                .any(|(i, &vl)| vl == 1 && items[i].temperature > 1e-4);
            if any_vlen1_stochastic && let Some(first) = items.first_mut() {
                first.rng_state = step_rng;
            }
            (None, preds)
        };

        let any_pm_stream =
            (0..nb).any(|s_idx| verify_lens[s_idx] > 1 && dspark_k_limits[s_idx] == 0);
        let mut results = Vec::with_capacity(nb);
        let mut pld_outcomes: Vec<(usize, usize, usize)> = if used_pld || any_pm_stream {
            Vec::with_capacity(nb)
        } else {
            Vec::new()
        };
        let mut dp_accepted_batch: Vec<(usize, usize)> = if dp_chosen_k.is_some_and(|k| k > 0) {
            Vec::with_capacity(nb)
        } else {
            Vec::new()
        };
        for (s_idx, it) in items.iter_mut().enumerate() {
            let vlen = verify_lens[s_idx];
            let k_s = vlen - 1;
            let dk_s = dspark_k_limits[s_idx].min(k_s);
            let row_off = row_offsets[s_idx];
            let mut emitted = Vec::with_capacity(vlen);
            let mut n_accepted = 0usize;
            if let Some(ref sharded_out) = sharded_verify_out {
                let (raw_tokens, raw_count) = sharded_out[s_idx];
                let raw_count = raw_count.clamp(1, vlen);
                self.validate_output_tokens("dspark_dp_sharded_verify", &raw_tokens[..raw_count])?;
                for (k, &tok) in raw_tokens[..raw_count].iter().enumerate() {
                    emitted.push(tok);
                    let is_eos = !it.ignore_eos && tok == ds41::EOS_TOKEN_ID;
                    if is_eos || emitted.len() >= it.max_emit {
                        break;
                    }
                    if k + 1 < raw_count {
                        n_accepted += 1;
                    }
                }
            } else if it.temperature > 1e-4 && k_s >= 1 {
                let (raw_count, raw_tokens) = {
                    let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                    let cnt = id_usize(dsp.d_reject_count.as_slice()[s_idx]).clamp(1, vlen);
                    let mut toks = [0u32; MAX_K + 1];
                    toks.copy_from_slice(
                        &dsp.d_reject_tokens.as_slice()
                            [s_idx * (MAX_K + 1)..(s_idx + 1) * (MAX_K + 1)],
                    );
                    (cnt, toks)
                };
                self.validate_output_tokens("dspark_batch_reject", &raw_tokens[..raw_count])?;
                for (k, &tok) in raw_tokens[..raw_count].iter().enumerate() {
                    emitted.push(tok);
                    let is_eos = !it.ignore_eos && tok == ds41::EOS_TOKEN_ID;
                    if is_eos || emitted.len() >= it.max_emit {
                        break;
                    }
                    if k + 1 < raw_count {
                        n_accepted += 1;
                    }
                }
            } else {
                let pred_slice = &target_preds[row_off..row_off + vlen];
                let eos_policy = if it.ignore_eos {
                    crate::scheduler::EosPolicy::IgnoreEos
                } else {
                    crate::scheduler::EosPolicy::StopOnEos
                };
                let (greedy_emitted, greedy_acc) = crate::scheduler::verify_greedy_draft_tokens(
                    pred_slice,
                    &all_drafts[s_idx][..k_s],
                    it.max_emit,
                    eos_policy,
                );
                emitted = greedy_emitted;
                n_accepted = greedy_acc;
            }
            if k_s >= 1 {
                let rate = (size_f32(n_accepted.min(k_s)) / size_f32(k_s)).clamp(0.0, 1.0);
                it.lane_accept_ewma = (0.75 * it.lane_accept_ewma + 0.25 * rate).clamp(0.0, 1.0);
                if used_pld || dk_s == 0 {
                    let ng = it.pld_match.map_or(3, |m| m.ngram_len);
                    pld_outcomes.push((ng, k_s.min(MAX_K), n_accepted.min(MAX_K)));
                } else if dp_chosen_k.is_some() {
                    dp_accepted_batch.push((dk_s, n_accepted.min(dk_s)));
                } else {
                    self.dspark_controller.observe_batch_stream_mode(
                        dk_s,
                        n_accepted.min(dk_s),
                        raw_confs[s_idx],
                        it.temperature > 1e-4,
                    );
                }
            } else {
                it.lane_accept_ewma = (0.95 * it.lane_accept_ewma + 0.05 * 0.50).clamp(0.0, 1.0);
            }
            let consumed = emitted.len();
            results.push((
                emitted,
                after_hists[s_idx][consumed - 1],
                n_accepted,
                [draft_us, 0, 0],
            ));
        }
        let verify_us = total_u64(t1.elapsed().as_micros());
        if let Some(chosen_k) = dp_chosen_k {
            if chosen_k > 0 && !dp_accepted_batch.is_empty() {
                self.dspark_controller
                    .observe_dp_batch_acceptance_varlen_cb(
                        &dp_accepted_batch,
                        dp_ctx_b,
                        is_stochastic,
                    );
            }
            if draft_us > 0 && chosen_k > 0 {
                let draft_block = crate::dspark_control::dspark_dp_block_for_k(nb, chosen_k);
                self.dspark_controller.observe_dp_draft_bucket(
                    max_rank_cnt.saturating_mul(draft_block),
                    crate::nums::wide_f64(draft_us),
                );
            }
            let captured_verify_graph =
                self.dp_scratch.as_ref().map_or(0, |d| d.graphs.len()) > dp_graphs_before;
            if verify_us > 0 && !captured_verify_graph {
                let max_local_v = (0..self.ep_size.min(16))
                    .map(|owner| {
                        items
                            .iter()
                            .enumerate()
                            .filter(|&(_, it)| {
                                self.dp_slot_owner(idx_usize(it.seq_slot)).0 == owner
                            })
                            .map(|(si, _)| verify_lens[si])
                            .sum::<usize>()
                    })
                    .max()
                    .unwrap_or(1);
                let b_pad_v =
                    crate::dspark_control::dp_pad_local_b_shared(max_local_v, per_rank_cap);
                self.dspark_controller.observe_dp_step_bucket(
                    b_pad_v,
                    dp_ctx_b,
                    crate::nums::wide_f64(verify_us),
                );
            }
        }
        if used_pld || !pld_outcomes.is_empty() {
            self.dspark_controller
                .observe_pld_batch_step(nb, &pld_outcomes, verify_us);
        }
        if !used_pld && draft_us > 0 {
            self.dspark_controller
                .observe_dspark_batch_cost(nb, draft_us.saturating_add(verify_us));
        }
        for r in &mut results {
            r.3[1] = verify_us;
        }
        Ok(results)
    }
}
