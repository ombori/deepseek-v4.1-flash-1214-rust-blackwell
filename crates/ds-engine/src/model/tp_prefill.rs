//! Wave 36A: `TP=2 / TP=4` Head-Parallel & Token-Split-Indexer Cold Prefill (`C = 1..3`).
//!
//! Under DP-Attention on 100% GDDR7-resident `EP=2` / `EP=4` meshes (`loaded_uva_experts == 0`),
//! single-stream and low-concurrency (`C = 1..3`) cold prefill previously ran all 64 attention
//! heads and all 8 Lightning Indexer layers on a single owner GPU while peer GPUs idled in
//! `dp_prefill_large_moe_helper`.
//!
//! This module executes `forward_tp_prefill_large_body` in lockstep across all `ep_size` GPUs:
//! - Replicated hidden states (`h_hc`, `h_norm`) across all ranks -> ZERO `h_norm` broadcast
//!   before MoE or `lm_head`!
//! - Replicated KV compression into `kv_slot = dp_local_slot` on `owner_rank` and the reserved
//!   tail slot `kv_slot = scratch.max_batch - 1` on non-owner ranks (released on `is_final` with
//!   logical page `0` re-reserved for Wave 34C bucket-padded decode graphs).
//! - Wave 27A Dead-L20 Skip on non-terminal encoder-only chunks (`break` right after KV write).
//! - Token-split `TP=N` Lightning Indexer with in-place `ds_p2p_allgather_var_bytes` of
//!   `[sub_m, 640]` `i32` (`2560 B/row`) + trailing `dec_k` `cand_blocks` on Layer 20.
//! - Head-parallel `TP=N` Attention (`my_h_count = 64 / ep_size`, `my_g_count = 8 / ep_size`)
//!   with sliced `wq_b`, `ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged`, sliced `wo_a`,
//!   K-sliced `wo_b` (via `ds_extract_fp8_kslice_and_swizzle` into dead upper `prefill.q`), and
//!   `ds_p2p_allreduce_bf16` overlapped with `hc_attn_mixes` on `aux_stream`.
//! - Sliced Shared Expert (slicing `shared_w13`/`shared_w2` on-the-fly when `dp_shared_full`)
//!   + `EP=N` Routed MoE + single `ds_p2p_allreduce_add_f32_to_bf16` -> `ds_hc_post_bf16`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Coordinator-published dedicated Wave 38A mirror slot (`narrow_mirror_base + mirror_idx`)
/// for the single active lockstep `DpTpPrefillLarge` call (`usize::MAX` = legacy `tp_slot`).
static ACTIVE_TP_PREFILL_MIRROR_SLOT: AtomicUsize = AtomicUsize::new(usize::MAX);

#[inline]
pub(crate) fn set_active_tp_prefill_mirror_slot(slot: Option<usize>) {
    ACTIVE_TP_PREFILL_MIRROR_SLOT.store(slot.unwrap_or(usize::MAX), Ordering::Release);
}

#[inline]
fn active_tp_prefill_mirror_slot() -> Option<usize> {
    let raw = ACTIVE_TP_PREFILL_MIRROR_SLOT.load(Ordering::Acquire);
    (raw != usize::MAX).then_some(raw)
}

use anyhow::{Context, Result, bail, ensure};
use ds_config::ds41;
use ds_cuda::{CudaEvent, WIN_KV_BYTES, check_cuda, ffi};
use std::time::Instant;

use crate::nums::{addr_ptr, count_i32, ptr_usize, size_f32};

use super::{
    ENC_SWA_LAYERS, Gb300ModelRunner, KV_PAGE_MASK, KV_PAGE_SHIFT, MAX_MTP_BOUNCE_SLOTS,
    MAX_PREFIX_WIN_BLOCKS_PER_SNAP, MAX_WIN_BOUNCE_SLOTS, PREFILL_DSPARK_TAIL_M, PREFILL_WIN_RING,
    PREFIX_WIN_BLOCK, PendingWinBlock, WINDOW_RING_CAP, prefill_chunk_needs_dspark_seed,
    prefill_completed_window_blocks, prefill_indexer_compact_plan, prefill_yoco_decoder_window,
};

/// Returns `true` unless `SAGE_C1_TP_PREFILL` is explicitly disabled (`"0"` or `"false"`).
#[inline]
pub(crate) fn tp_prefill_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_C1_TP_PREFILL")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Returns `true` unless `SAGE_C1_CP_PREFILL` is explicitly disabled (`"0"` or `"false"`).
#[inline]
pub(crate) fn cp_prefill_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_C1_CP_PREFILL")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Returns `true` when `SAGE_PHASE_PROFILE` is `"1"` or `"true"` (zero overhead when OFF).
#[inline]
fn cp_phase_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("SAGE_PHASE_PROFILE").is_ok_and(|v| v == "1" || v == "true"))
}

/// Returns `true` unless `SAGE_IDX_SHORT_CTX_FAST` is explicitly disabled (`"0"` or `"false"`).
/// Must stay in lockstep with `idx_use_short_ctx_fast()` in `ds_norm_rope.cu`.
#[inline]
fn idx_short_ctx_fast_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_IDX_SHORT_CTX_FAST")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Transposes coalesced `[lid][bounce_slot]` `WindowBlock` staging into `[bounce_slot][lid]` primary layout.
fn transpose_coalesced_win_blocks(
    window_kv: &mut [u8],
    win_stage_off: usize,
    n_blks: usize,
    enc_layers: usize,
    blk_bytes: usize,
    win_blk_bytes: usize,
) {
    use rayon::prelude::*;
    let (primary, stage) = window_kv.split_at_mut(win_stage_off);
    let layer_stride = MAX_WIN_BOUNCE_SLOTS * blk_bytes;
    primary[..n_blks * win_blk_bytes]
        .par_chunks_exact_mut(win_blk_bytes)
        .enumerate()
        .for_each(|(bounce_slot, dst_blk)| {
            for lid in 0..enc_layers {
                let src_off = lid * layer_stride + bounce_slot * blk_bytes;
                let dst_off = lid * blk_bytes;
                dst_blk[dst_off..dst_off + blk_bytes]
                    .copy_from_slice(&stage[src_off..src_off + blk_bytes]);
            }
        });
}

/// Per-(layer, strip) GPU timing checkpoints for `SAGE_PHASE_PROFILE=1` in `CP4`.
struct CpProfSlice {
    ev: [CudaEvent; 13],
    has_comp: bool,
    is_dead: bool,
}

impl CpProfSlice {
    fn new(has_comp: bool, is_dead: bool) -> Result<Self> {
        Ok(Self {
            ev: [
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
            ],
            has_comp,
            is_dead,
        })
    }
}

/// One outer sequence-parallel strip `[strip_start .. strip_start + strip_k)` for Wave 38B `CP2`/`CP4`.
#[derive(Debug, Clone, Copy)]
struct CpStrip {
    strip_start: usize,
    strip_k: usize,
    bounds: [usize; 5],
    rank_counts: [i32; 16],
    my_off: usize,
    my_k: usize,
    my_compact_off: usize,
    last_r: usize,
}

/// Partitions `[0 .. k)` into ring-safe outer strips (`<= 8192.min(PREFILL_WIN_RING - 256)`) with
/// contiguous 16-aligned global boundaries (`start_pos + bounds[r]` always even so `compress_ratio == 2`
/// pairs are never split across ranks, and every rank's `my_k <= strip_m`).
fn build_cp_strips(
    start_pos: usize,
    k: usize,
    ep_n: usize,
    rank: usize,
    strip_m: usize,
) -> (Vec<CpStrip>, usize, usize) {
    let ring_safe = PREFILL_WIN_RING.saturating_sub(256);
    let max_per_rank = strip_m & !15;
    let cp_strip_m = (8192usize
        .min(ring_safe)
        .min(ep_n.saturating_mul(max_per_rank))
        & !15)
        .max(512usize.min(ep_n.saturating_mul(strip_m)));
    let mut strips = Vec::new();
    let mut per_rank_tot = [0usize; 4];
    let mut compact_cur = 0usize;
    let mut strip_start = 0usize;
    while strip_start < k {
        let strip_k = (k - strip_start).min(cp_strip_m);
        let strip_end = strip_start + strip_k;
        let mut bounds = [strip_end; 5];
        bounds[0] = strip_start;
        for r in 1..ep_n {
            let rem_ranks = ep_n - r;
            let g_target = (start_pos + strip_start + (strip_k * r) / ep_n + 8) & !15;
            let g_lo = (start_pos + bounds[r - 1])
                .max((start_pos + strip_end).saturating_sub(rem_ranks * strip_m));
            let g_hi = (start_pos + strip_end).min(start_pos + bounds[r - 1] + strip_m);
            let g_lo_16 = (g_lo + 15) & !15;
            let g_hi_16 = g_hi & !15;
            let g_b = if g_lo_16 <= g_hi_16 {
                g_target.clamp(g_lo_16, g_hi_16)
            } else {
                let g_lo_2 = (g_lo + 1) & !1;
                let g_hi_2 = g_hi & !1;
                if g_lo_2 <= g_hi_2 {
                    (g_target & !1).clamp(g_lo_2, g_hi_2)
                } else {
                    g_target.clamp(g_lo, g_hi)
                }
            };
            bounds[r] = g_b - start_pos;
        }
        bounds[ep_n] = strip_end;
        let mut rank_counts = [0i32; 16];
        let mut last_r = 0usize;
        for r in 0..ep_n {
            let c = bounds[r + 1] - bounds[r];
            rank_counts[r] = count_i32(c);
            per_rank_tot[r] += c;
            if c > 0 {
                last_r = r;
            }
        }
        let my_off = bounds[rank] - strip_start;
        let my_k = bounds[rank + 1] - bounds[rank];
        strips.push(CpStrip {
            strip_start,
            strip_k,
            bounds,
            rank_counts,
            my_off,
            my_k,
            my_compact_off: compact_cur,
            last_r,
        });
        compact_cur += my_k;
        strip_start = strip_end;
    }
    let max_rank_k = per_rank_tot[..ep_n].iter().copied().max().unwrap_or(0);
    (strips, compact_cur, max_rank_k)
}

/// Carves 256-byte-aligned `(w_dst, s_sw_dst)` staging slices from the dead tail of `prefill.q`,
/// verifying zero overlap with the currently live arena buffer (`o_lora` or `ffn_gate`).
#[inline]
fn carve_q_tail_fp8_slice(
    q_base: *mut u8,
    q_bytes: usize,
    live_ptr: *const u8,
    live_bytes: usize,
    w_bytes: usize,
    sf_bytes: usize,
    label: &str,
) -> Result<(*mut u8, *mut u8)> {
    let w_aligned = w_bytes.next_multiple_of(256);
    let sf_aligned = sf_bytes.next_multiple_of(256);
    let need = w_aligned
        .checked_add(sf_aligned)
        .ok_or_else(|| anyhow::anyhow!("{label}: FP8 slice byte size overflow"))?;
    ensure!(
        need <= q_bytes,
        "{label}: temporary FP8 slice ({need} B) exceeds prefill.q ({q_bytes} B)"
    );
    let q_lo = ptr_usize(q_base);
    let dst_lo = q_lo + (q_bytes - need);
    let dst_hi = q_lo + q_bytes;
    if live_bytes > 0 && !live_ptr.is_null() {
        let live_lo = ptr_usize(live_ptr);
        let live_hi = live_lo + live_bytes;
        ensure!(
            dst_hi <= live_lo || dst_lo >= live_hi,
            "{label}: temporary FP8 slice [{dst_lo:#x}..{dst_hi:#x}) overlaps live buffer [{live_lo:#x}..{live_hi:#x})"
        );
    }
    // SAFETY: `need <= q_bytes` and both offsets are multiples of 256 inside `prefill.q`.
    let w_dst = unsafe { q_base.add(q_bytes - need) };
    // SAFETY: `sf_aligned <= q_bytes` and 256-byte aligned inside `prefill.q`.
    let sf_dst = unsafe { q_base.add(q_bytes - sf_aligned) };
    Ok((w_dst, sf_dst))
}

impl Gb300ModelRunner {
    /// Returns `true` iff `(global_slot, start_pos)` is eligible for Wave 36A `TP=2 / TP=4`
    /// head-parallel & token-split-indexer cold prefill across all ranks.
    #[inline]
    #[must_use]
    pub(crate) fn can_use_tp_prefill(&self, global_slot: usize, start_pos: usize) -> bool {
        self.dp_attn_enabled
            && (self.ep_size == 2 || self.ep_size == 4)
            && self.loaded_uva_experts == 0
            && self.prefill_scratch.is_some()
            && self.scratch.max_batch > 1
            && !self.layers.is_empty()
            && tp_prefill_env_enabled()
            && (start_pos == 0
                || self.tp_replica_state == Some((global_slot, start_pos))
                || self
                    .narrow_mirrors
                    .get(global_slot)
                    .is_some_and(|e| e.synced_pos == start_pos))
    }

    /// Releases the non-owner TP prefill KV replica in `tp_slot = scratch.max_batch - 1` across
    /// all 4 `paged_kv` sources and re-reserves logical page `0` so Wave 34C bucket-padded decode
    /// graphs (`pos = 0`) never touch an unmapped page.
    ///
    /// # Errors
    ///
    /// Returns an error if logical page `0` of `tp_slot` cannot be re-reserved after eviction.
    pub(crate) fn release_tp_prefill_replica(&mut self) -> Result<()> {
        if let Some((global_slot, _)) = self.tp_replica_state.take() {
            let (owner_rank, _) = self.dp_slot_owner(global_slot);
            if self.ep_rank != owner_rank && !self.scratch.paged_kv.is_empty() {
                let tp_slot = self.scratch.max_batch - 1;
                for src in 0..self.scratch.paged_kv.len() {
                    self.scratch.paged_kv[src].release_slot(tp_slot);
                    while !self.scratch.paged_kv[src].ensure_writable_page(
                        tp_slot,
                        0,
                        0,
                        &self.stream,
                    )? {
                        if !self.evict_one_prefix_snapshot() {
                            bail!(
                                "release_tp_prefill_replica: failed to re-reserve dummy page 0 on rank={} src={src} tp_slot={tp_slot}",
                                self.ep_rank
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Ensures writable physical KV pages exist locally for `kv_slot` over `[start_pos..end_pos)`.
    fn ensure_local_tp_kv_pages_writable_range(
        &mut self,
        kv_slot: usize,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<()> {
        if self.scratch.paged_kv.is_empty() || start_pos >= end_pos {
            return Ok(());
        }
        for src in 0..self.scratch.paged_kv.len() {
            let ratio = if src < 3 { 2 } else { 1 };
            let max_clen = self.scratch.compress_max_lens[src];
            let comp_start = (start_pos / ratio).min(max_clen);
            let comp_end = (end_pos / ratio).min(max_clen);
            if comp_start >= comp_end {
                continue;
            }
            let first_lp = comp_start >> KV_PAGE_SHIFT;
            let last_lp = (comp_end - 1) >> KV_PAGE_SHIFT;
            for lp in first_lp..=last_lp {
                let copy_entries = if lp == first_lp {
                    comp_start & KV_PAGE_MASK
                } else {
                    0
                };
                while !self.scratch.paged_kv[src].ensure_writable_page(
                    kv_slot,
                    lp,
                    copy_entries,
                    &self.stream,
                )? {
                    if !self.evict_one_prefix_snapshot() {
                        bail!(
                            "tp_prefill paged KV pool exhausted on rank={} src={src} slot={kv_slot} logical_page={lp}",
                            self.ep_rank
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Pre-warms every TP-sliced and CP4 full-width cuBLASLt `(M, N, K)` GEMM heuristic used inside
    /// [`Self::forward_tp_prefill_large_body`] on this rank, then synchronizes all `ep_size` threads
    /// on `ep_barrier` so no rank can ever trigger `cuLibraryLoadData()` while a sibling GPU is
    /// spinning in P2P Ring.
    ///
    /// # Errors
    ///
    /// Propagates any stream sync error after completing the cross-rank `ep_barrier`.
    #[expect(
        clippy::too_many_lines,
        reason = "pre-warms both TP-sliced and CP4 full-width cuBLASLt heuristics before ep_barrier"
    )]
    pub(crate) fn warm_tp_prefill_cublaslt_and_sync(
        &mut self,
        tp_k: usize,
        tp_dec_k: usize,
        cp_my_ks: &[usize],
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
        for raw in [tp_k, tp_dec_k] {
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

        let ep_n = self.ep_size;
        let rank = self.ep_rank;
        let my_h_count = ds41::NUM_ATTENTION_HEADS / ep_n;
        let my_g_count = ds41::O_GROUPS / ep_n;
        let my_h_start = rank * my_h_count;
        let my_g_start = rank * my_g_count;
        let wq_b_n_start = my_h_start * ds41::HEAD_DIM;
        let wq_b_n_len = my_h_count * ds41::HEAD_DIM;
        let pad_k_q = ((ds41::Q_LORA_RANK >> 5) + 3) / 4 * 4;
        let wq_b_w_off = wq_b_n_start * ds41::Q_LORA_RANK;
        let wq_b_sf_off = (wq_b_n_start >> 7) * (pad_k_q >> 2) * 512;
        let pad_k16_q = ((ds41::Q_LORA_RANK >> 4) + 3) / 4 * 4;
        let wq_b_nv_w_off = wq_b_n_start * (ds41::Q_LORA_RANK / 2);
        let wq_b_nv_sf_off = (wq_b_n_start >> 7) * (pad_k16_q >> 2) * 512;
        let wq_b_slice_aligned_128 =
            wq_b_n_start.is_multiple_of(128) && wq_b_n_len.is_multiple_of(128);

        let group_in_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS;
        let pad_k_woa = ((group_in_dim >> 5) + 3) / 4 * 4;
        let wo_a_w_off = my_g_start * ds41::O_LORA_RANK * group_in_dim;
        let wo_a_sf_off = ((my_g_start * ds41::O_LORA_RANK) >> 7) * (pad_k_woa >> 2) * 512;
        let wo_a_nv_w_off = my_g_start * ds41::O_LORA_RANK * (group_in_dim / 2);
        let wo_a_nv_sf_off = my_g_start * ds41::O_LORA_RANK * (group_in_dim / 16);
        let wo_b_k_start = my_g_start * ds41::O_LORA_RANK;
        let wo_b_k_len = my_g_count * ds41::O_LORA_RANK;

        let q_base = ps.q.as_ptr().cast_mut().cast::<u8>();
        let q_bytes = ps.q.len() * std::mem::size_of::<u16>();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = self.stream.raw();
        let mut any_warmed = false;

        for &wm in &shapes[..n_shapes] {
            if self.warmed_tp_prefill_m.contains(&wm) {
                continue;
            }
            any_warmed = true;
            let sm = count_i32(wm);
            let l0 = &self.layers[0];

            // 1. wq_a_kv (replicated) + sliced wq_b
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
            if wq_b_slice_aligned_128 && let Some(nv) = l0.wq_b.nvfp4_for_m(wm) {
                let _ = unsafe {
                    ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                        ps.qr.as_ptr(),
                        qr_kv_stride,
                        l0.q_norm.as_ptr(),
                        nv.weight.as_ptr().add(wq_b_nv_w_off),
                        nv.scale_swizzled.as_ptr().add(wq_b_nv_sf_off),
                        ps.q_bf16_ptr(),
                        sm,
                        count_i32(wq_b_n_len),
                        count_i32(ds41::Q_LORA_RANK),
                        ds41::RMS_NORM_EPS,
                        nv.alpha,
                        s,
                    )
                };
            } else if !l0.wq_b.weight.is_empty() {
                let _ = unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        ps.qr.as_ptr(),
                        qr_kv_stride,
                        l0.q_norm.as_ptr(),
                        l0.wq_b.weight.as_ptr().add(wq_b_w_off),
                        l0.wq_b.scale_swizzled.as_ptr().add(wq_b_sf_off),
                        ps.q_bf16_ptr(),
                        sm,
                        count_i32(wq_b_n_len),
                        count_i32(ds41::Q_LORA_RANK),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                };
            }

            // 2. Sliced grouped wo_a + K-sliced wo_b (boot-time `wo_b_tp` when materialized).
            if let Some(nv) = l0.wo_a.nvfp4_for_m(wm) {
                let _ = unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                        ps.q_bf16_ptr(),
                        nv.weight.as_ptr().add(wo_a_nv_w_off),
                        nv.scale_swizzled.as_ptr().add(wo_a_nv_sf_off),
                        ps.o_lora.as_ptr().cast_mut(),
                        sm,
                        count_i32(my_g_count),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(group_in_dim),
                        nv.alpha,
                        s,
                    )
                };
            } else if !l0.wo_a.weight.is_empty() {
                let _ = unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        l0.wo_a.weight.as_ptr().add(wo_a_w_off),
                        l0.wo_a.scale_swizzled.as_ptr().add(wo_a_sf_off),
                        ps.o_lora.as_ptr().cast_mut(),
                        sm,
                        count_i32(my_g_count),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(group_in_dim),
                        s,
                    )
                };
            }
            if let Some(ref w_tp) = l0.wo_b_tp {
                // SAFETY: `w_tp` is a live boot-time K-sliced MXFP8 weight matching `[5120, wo_b_k_len]`.
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        ps.o_lora.as_ptr(),
                        w_tp.weight.as_ptr(),
                        w_tp.scale_swizzled.as_ptr(),
                        ps.sub_out.as_ptr().cast_mut(),
                        sm,
                        count_i32(w_tp.n),
                        count_i32(w_tp.k),
                        s,
                    )
                };
            } else if !l0.wo_b.weight.is_empty() {
                let wo_b_sf_bytes = unsafe {
                    ffi::ds_fp8_swizzled_scale_bytes(count_i32(l0.wo_b.n), count_i32(wo_b_k_len))
                };
                if let Ok((w_tmp, sf_tmp)) = carve_q_tail_fp8_slice(
                    q_base,
                    q_bytes,
                    ps.o_lora.as_ptr().cast(),
                    ps.o_lora.len() * std::mem::size_of::<u16>(),
                    l0.wo_b.n * wo_b_k_len,
                    wo_b_sf_bytes,
                    "warm_tp_wo_b",
                ) {
                    let _ = unsafe {
                        ffi::ds_extract_fp8_kslice_and_swizzle(
                            l0.wo_b.weight.as_ptr().cast(),
                            l0.wo_b.scale.as_ptr().cast(),
                            w_tmp.cast(),
                            sf_tmp.cast(),
                            count_i32(l0.wo_b.n),
                            count_i32(l0.wo_b.k),
                            count_i32(wo_b_k_start),
                            count_i32(wo_b_k_len),
                            s,
                        )
                    };
                    let _ = unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            ps.o_lora.as_ptr(),
                            w_tmp,
                            sf_tmp,
                            ps.sub_out.as_ptr().cast_mut(),
                            sm,
                            count_i32(l0.wo_b.n),
                            count_i32(wo_b_k_len),
                            s,
                        )
                    };
                }
            }

            // 3. Sliced shared expert (boot-time `shared_w{13,2}_tp` when available, else on-the-fly extract).
            if let (Some(w13_tp), Some(w2_tp)) =
                (l0.shared_w13_tp.as_ref(), l0.shared_w2_tp.as_ref())
            {
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        w13_tp.weight.as_ptr(),
                        w13_tp.scale_swizzled.as_ptr(),
                        ps.ffn_gate.as_ptr().cast_mut(),
                        sm,
                        count_i32(w13_tp.n),
                        count_i32(w13_tp.k),
                        s,
                    )
                };
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        w2_tp.weight.as_ptr(),
                        w2_tp.scale_swizzled.as_ptr(),
                        ps.sub_out.as_ptr().cast_mut(),
                        sm,
                        count_i32(w2_tp.n),
                        count_i32(w2_tp.k),
                        s,
                    )
                };
            } else if self.dp_shared_full {
                if !l0.shared_w13.weight.is_empty() && !l0.shared_w2.weight.is_empty() {
                    let inter_full = l0.shared_w2.k;
                    let inter_len = inter_full / ep_n;
                    let inter_start = rank * inter_len;
                    let n13 = inter_len * 2;
                    let sf13_bytes = unsafe {
                        ffi::ds_fp8_swizzled_scale_bytes(count_i32(n13), count_i32(l0.shared_w13.k))
                    };
                    if let Ok((w13_tmp, sf13_tmp)) = carve_q_tail_fp8_slice(
                        q_base,
                        q_bytes,
                        ps.ffn_gate.as_ptr().cast(),
                        ps.ffn_gate.len() * std::mem::size_of::<u16>(),
                        n13 * l0.shared_w13.k,
                        sf13_bytes,
                        "warm_tp_shared_w13",
                    ) {
                        let _ = unsafe {
                            ffi::ds_extract_fp8_w13_slice_and_swizzle(
                                l0.shared_w13.weight.as_ptr().cast(),
                                l0.shared_w13.scale.as_ptr().cast(),
                                w13_tmp.cast(),
                                sf13_tmp.cast(),
                                count_i32(inter_full),
                                count_i32(l0.shared_w13.k),
                                count_i32(inter_start),
                                count_i32(inter_len),
                                s,
                            )
                        };
                        let _ = unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                w13_tmp,
                                sf13_tmp,
                                ps.ffn_gate.as_ptr().cast_mut(),
                                sm,
                                count_i32(n13),
                                count_i32(l0.shared_w13.k),
                                s,
                            )
                        };
                    }
                    let sf2_bytes = unsafe {
                        ffi::ds_fp8_swizzled_scale_bytes(
                            count_i32(l0.shared_w2.n),
                            count_i32(inter_len),
                        )
                    };
                    if let Ok((w2_tmp, sf2_tmp)) = carve_q_tail_fp8_slice(
                        q_base,
                        q_bytes,
                        ps.ffn_gate.as_ptr().cast(),
                        ps.ffn_gate.len() * std::mem::size_of::<u16>(),
                        l0.shared_w2.n * inter_len,
                        sf2_bytes,
                        "warm_tp_shared_w2",
                    ) {
                        let _ = unsafe {
                            ffi::ds_extract_fp8_kslice_and_swizzle(
                                l0.shared_w2.weight.as_ptr().cast(),
                                l0.shared_w2.scale.as_ptr().cast(),
                                w2_tmp.cast(),
                                sf2_tmp.cast(),
                                count_i32(l0.shared_w2.n),
                                count_i32(inter_full),
                                count_i32(inter_start),
                                count_i32(inter_len),
                                s,
                            )
                        };
                        let _ = unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                w2_tmp,
                                sf2_tmp,
                                ps.sub_out.as_ptr().cast_mut(),
                                sm,
                                count_i32(l0.shared_w2.n),
                                count_i32(inter_len),
                                s,
                            )
                        };
                    }
                }
            } else {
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
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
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
            }

            // 4. Router gate + Engram + Compressor + Token-split Indexer GEMMs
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
            if let Some(eng) = self.layers.iter().find_map(|l| l.engram.as_ref()) {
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
                let my_t_cnt = ((wm * (rank + 1)) / ep_n) - ((wm * rank) / ep_n);
                if my_t_cnt > 0 {
                    let tm = count_i32(my_t_cnt);
                    let _ = unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            ps.h_norm.as_ptr(),
                            idx.weights_proj.as_ptr(),
                            ps.idx_w_f32.as_ptr().cast_mut(),
                            tm,
                            count_i32(ds41::INDEX_N_HEADS),
                            d,
                            s,
                        )
                    };
                    let _ = unsafe {
                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                            ps.qr.as_ptr(),
                            qr_kv_stride,
                            l0.q_norm.as_ptr(),
                            idx.wq_b.weight.as_ptr(),
                            idx.wq_b.scale_swizzled.as_ptr(),
                            ps.idx_q_bf16.as_ptr().cast_mut(),
                            tm,
                            count_i32(idx.wq_b.n),
                            count_i32(idx.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    };
                }
            }
            self.warmed_tp_prefill_m.insert(wm);
        }

        // Wave 38B: Pre-warm full-width CP4 cuBLASLt shapes for every distinct local `my_k` BEFORE `ep_barrier`!
        for &wm in cp_my_ks {
            if wm == 0 || wm > strip_cap || self.warmed_cp_prefill_m.contains(&wm) {
                continue;
            }
            any_warmed = true;
            let sm = count_i32(wm);
            let l0 = &self.layers[0];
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
            let cp_wq_b_nv = l0.wq_b.nvfp4_for_m(wm);
            if let Some(nv) = cp_wq_b_nv {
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
                        count_i32(ds41::Q_LORA_RANK),
                        ds41::RMS_NORM_EPS,
                        nv.alpha,
                        s,
                    )
                };
            } else if !l0.wq_b.weight.is_empty() {
                let _ = unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        ps.qr.as_ptr(),
                        qr_kv_stride,
                        l0.q_norm.as_ptr(),
                        l0.wq_b.weight.as_ptr(),
                        l0.wq_b.scale_swizzled.as_ptr(),
                        ps.q_bf16_ptr(),
                        sm,
                        count_i32(l0.wq_b.n),
                        count_i32(ds41::Q_LORA_RANK),
                        ds41::RMS_NORM_EPS,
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
                        count_i32(group_in_dim),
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
                        count_i32(group_in_dim),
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
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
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
            if let Some(eng) = self.layers.iter().find_map(|l| l.engram.as_ref()) {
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
                if cp_wq_b_nv.is_none() && idx.wq_b.k == ds41::Q_LORA_RANK {
                    // SAFETY: `l0.wq_b` warmup populated `act_fp8/act_sf`; pre-warms prequant `idx.wq_b` plan.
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
                } else {
                    // SAFETY: fallback warmup when `idx.wq_b.k != Q_LORA_RANK`.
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
                }
            }
            self.warmed_cp_prefill_m.insert(wm);
        }

        // Pre-warm owner-only DSpark tail seeding cuBLASLt plans (`main_proj` & `dlayer.wkv`)
        // on idle `s` BEFORE `ep_barrier` so owner_rank != 0 never triggers lazy CUBIN load
        // right after `tp_prefill_lm_head_p2p_gather` while peers are in P2P!
        if any_warmed && let Some(ref dsp) = self.dspark {
            let tail_m = super::PREFILL_DSPARK_TAIL_M.min(strip_cap);
            if tail_m > 0 {
                let tm = count_i32(tail_m);
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        ps.dspark_main_hidden_ptr(),
                        dsp.main_proj.weight.as_ptr(),
                        dsp.main_proj.scale_swizzled.as_ptr(),
                        ps.sub_out.as_ptr().cast_mut(),
                        tm,
                        count_i32(dsp.main_proj.n),
                        count_i32(dsp.main_proj.k),
                        s,
                    )
                };
                if let Some(dlayer) = dsp.layers.first() {
                    let _ = unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            ps.h_norm.as_ptr(),
                            dlayer.wkv.weight.as_ptr(),
                            dlayer.wkv.scale_swizzled.as_ptr(),
                            ps.comp_latent.as_ptr().cast_mut(),
                            tm,
                            count_i32(dlayer.wkv.n),
                            count_i32(dlayer.wkv.k),
                            s,
                        )
                    };
                }
            }
        }

        let sync_res = if any_warmed {
            self.stream.sync()
        } else {
            Ok(())
        };
        // Always synchronize all `ep_size` threads before returning (even on CUDA error) so no
        // sibling rank can ever deadlock on `ep_barrier`.
        if let Some(ref bar) = self.ep_barrier {
            bar.wait();
        }
        sync_res?;
        Ok(())
    }

    /// Lockstep `TP=2 / TP=4` cold prefill executor run identically on ALL ranks `0..ep_size`
    /// (whether `owner_rank == 0` OR `owner_rank > 0`).
    ///
    /// Returns `Ok(Some(in_bank_idx))` indicating which [`super::PrefillInputBank`] was consumed.
    ///
    /// # Errors
    ///
    /// Propagates any KV allocation, bounds, CUDA kernel, or stream synchronization error.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors EpCommand::DpTpPrefillLarge and forward_real_prefill_large parameters"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "linear stream-ordered CUDA sequence keeping cross-rank P2P lockstep explicit"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "single terminal-chunk flag mirroring forward_real_prefill_large"
    )]
    pub(crate) fn forward_tp_prefill_large_body(
        &mut self,
        owner_rank: usize,
        global_slot: usize,
        dp_local_slot: usize,
        start_pos: usize,
        tokens: &[u32],
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        engram_ptrs: [usize; 2],
        engram_ready_ptr: usize,
        enc_min_win_pos: usize,
        dec_min_win_pos: usize,
        encoded_images: &[crate::vision::EncodedImage],
        preset_in_bank_idx: Option<usize>,
    ) -> Result<Option<usize>> {
        let k = tokens.len();
        ensure!(k > 0, "forward_tp_prefill_large_body requires k > 0");
        ensure!(
            self.ep_size == 2 || self.ep_size == 4,
            "forward_tp_prefill_large_body requires ep_size in {{2, 4}} (got {})",
            self.ep_size
        );
        ensure!(
            self.scratch.max_batch > 1,
            "forward_tp_prefill_large_body requires reserved tail tp_slot (max_batch={})",
            self.scratch.max_batch
        );

        let ep_n = self.ep_size;
        let rank = self.ep_rank;
        let is_owner = rank == owner_rank;
        // Wave 38A/38B: When Rank 0 allocated a dedicated Narrow mirror slot
        // (`narrow_mirror_base + mirror_idx`, strictly distinct from `dummy_slot = max_batch - 1`),
        // write non-owner KV directly into that mirror slot and retain it across `is_final` for
        // `0.00 ms` Cold Prefill -> Narrow TP=2/4 Decode handoff!
        let narrow_mirror_slot = active_tp_prefill_mirror_slot().filter(|&ms| {
            self.narrow_max_slots > 0
                && ms >= self.narrow_mirror_base
                && ms < self.narrow_mirror_base + self.narrow_max_slots
        });
        let retain_narrow_mirror = narrow_mirror_slot.is_some() && super::narrow_tp_env_enabled();
        let kv_slot = if is_owner {
            dp_local_slot
        } else if let Some(ms) = narrow_mirror_slot {
            ms
        } else {
            self.scratch.max_batch - 1
        };
        let kv_slot_i32 = count_i32(kv_slot);

        // Capture any pre-barrier errors without returning early so every rank reaches
        // `warm_tp_prefill_cublaslt_and_sync`'s `ep_barrier` cleanly with zero deadlock.
        let mut pre_err: Result<()> = self.flush_pending_dspark_seed();
        if start_pos == 0
            && let Err(e) = self.release_tp_prefill_replica()
            && pre_err.is_ok()
        {
            pre_err = Err(e);
        }
        if !is_owner && pre_err.is_ok() {
            if let Err(e) =
                self.ensure_local_tp_kv_pages_writable_range(kv_slot, start_pos, start_pos + k)
            {
                pre_err = Err(e);
            }
        }
        if pre_err.is_ok() && !retain_narrow_mirror {
            self.tp_replica_state = Some((global_slot, start_pos + k));
        }

        let n_layers = self.layers.len();
        let enc_layers = n_layers.min(ENC_SWA_LAYERS);
        let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
        let win_blk_bytes = enc_layers * blk_bytes;
        let mtp_blk_bytes = ds41::NUM_MTP_LAYERS * blk_bytes;
        let strip_m = self
            .prefill_scratch
            .as_ref()
            .context("prefill_scratch required for forward_tp_prefill_large_body")?
            .strip_m;
        let yoco = prefill_yoco_decoder_window(
            start_pos,
            k,
            prompt_len,
            is_final,
            shared_target,
            n_layers,
        );
        let encoder_only_chunk = yoco.active_layers <= ENC_SWA_LAYERS && n_layers > ENC_SWA_LAYERS;
        let any_rank_needs_dspark_seed = self.dspark.is_some()
            && !encoder_only_chunk
            && (self.in_warmup
                || is_final
                || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target));
        let need_dspark_seed = is_owner && any_rank_needs_dspark_seed;
        let dspark_cap = if yoco.dec_k > 0 { yoco.dec_k } else { k };
        let dspark_tail_m = dspark_cap.min(PREFILL_DSPARK_TAIL_M.min(strip_m));
        let dspark_tail_off = k - dspark_tail_m;

        // Wave 38B: True `CP2`/`CP4` sequence-parallel cold prefill plan (identical decision on all ranks!).
        let (cp_strips, cp_total_my_k, cp_max_rank_k) = if cp_prefill_env_enabled()
            && self.dp_shared_full
            && (ep_n == 2 || ep_n == 4)
            && k >= 512
            && self.ep_size == ep_n
        {
            build_cp_strips(start_pos, k, ep_n, rank, strip_m)
        } else {
            (Vec::new(), 0, 0)
        };
        let use_cp_prefill = !cp_strips.is_empty()
            && (yoco.active_layers <= ENC_SWA_LAYERS
                || (yoco.dec_off == 0 && yoco.dec_k >= 512)
                || yoco.dec_off >= cp_max_rank_k);
        let cp_decoder = use_cp_prefill && yoco.dec_off == 0 && yoco.dec_k >= 512;

        // Owner-only incremental 128-token WindowBlock capture plan (layers 0..=20 + MTP tail).
        let (block_ids, block_mtp_slots, wb_bank_idx) =
            if is_owner && !self.is_probe_mode && !self.in_warmup {
                let existing_blocks = self.slot_total_win_blocks(dp_local_slot);
                let bids = prefill_completed_window_blocks(
                    existing_blocks,
                    start_pos,
                    k,
                    prompt_len,
                    MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
                );
                debug_assert!(
                    bids.len() <= MAX_WIN_BOUNCE_SLOTS,
                    "win_bounce staging capacity must hold completed window blocks"
                );
                let mut mtp_slots = Vec::with_capacity(bids.len());
                let mut next_mtp_slot = 0usize;
                for &b_idx in &bids {
                    let blk_start = b_idx * PREFIX_WIN_BLOCK;
                    if need_dspark_seed
                        && blk_start >= start_pos + dspark_tail_off
                        && next_mtp_slot < MAX_MTP_BOUNCE_SLOTS
                    {
                        mtp_slots.push(Some(next_mtp_slot));
                        next_mtp_slot += 1;
                    } else {
                        mtp_slots.push(None);
                    }
                }
                let bi = if bids.is_empty() {
                    None
                } else if let Some(ref mut pool) = self.win_bounce {
                    let b_idx = pool.next_bank;
                    if let Err(e) = pool.drain_bank(b_idx, &mut self.slot_win_blocks)
                        && pre_err.is_ok()
                    {
                        pre_err = Err(e);
                    }
                    pool.next_bank = b_idx ^ 1;
                    Some(b_idx)
                } else {
                    None
                };
                (bids, mtp_slots, bi)
            } else {
                (Vec::new(), Vec::new(), None)
            };

        // Prepare ping-pong PrefillInputBank with exact per-rank `kv_slot`.
        let in_bank_idx = {
            let prefill = self
                .prefill_scratch
                .as_mut()
                .expect("prefill_scratch checked Some");
            if k > prefill.max_m && pre_err.is_ok() {
                pre_err = Err(anyhow::anyhow!(
                    "tp_prefill k={k} exceeds PrefillScratch max_m={}",
                    prefill.max_m
                ));
            }
            let idx = match preset_in_bank_idx {
                Some(preset) => {
                    if pre_err.is_ok() {
                        // Rank 0 already wrote token_ids & pos_ids; ensure seq_slots matches `kv_slot`
                        // (important when Rank 0 is NOT the owner and uses `tp_slot = max_batch - 1`!).
                        prefill.input_banks[preset].d_seq_slots.as_mut_slice()[..k]
                            .fill(kv_slot_i32);
                    }
                    preset
                }
                None => {
                    let i = prefill.input_bank_idx;
                    prefill.input_bank_idx = i ^ 1;
                    let bank = &mut prefill.input_banks[i];
                    if bank.in_flight {
                        if let Err(e) = bank.done_ev.sync()
                            && pre_err.is_ok()
                        {
                            pre_err = Err(e);
                        }
                        bank.in_flight = false;
                    }
                    if pre_err.is_ok() {
                        bank.d_token_ids.as_mut_slice()[..k].copy_from_slice(tokens);
                        let pos_sl = bank.d_pos_ids.as_mut_slice();
                        let slot_sl = bank.d_seq_slots.as_mut_slice();
                        for j in 0..k {
                            pos_sl[j] = count_i32(start_pos + j);
                            slot_sl[j] = kv_slot_i32;
                        }
                    }
                    i
                }
            };
            idx
        };
        std::sync::atomic::fence(Ordering::Release);

        // Pre-warm every TP + CP4 GEMM shape & synchronize all ranks on `ep_barrier` BEFORE checking `pre_err`.
        let mut cp_warm_ks = Vec::new();
        if use_cp_prefill {
            for st in &cp_strips {
                if st.my_k > 0 && !cp_warm_ks.contains(&st.my_k) {
                    cp_warm_ks.push(st.my_k);
                }
            }
        }
        let (warm_tp_k, warm_tp_dec_k) = if use_cp_prefill {
            if cp_decoder || yoco.active_layers <= ENC_SWA_LAYERS {
                (0, 0)
            } else {
                (0, yoco.dec_k)
            }
        } else {
            (k, yoco.dec_k)
        };
        let warm_res =
            self.warm_tp_prefill_cublaslt_and_sync(warm_tp_k, warm_tp_dec_k, &cp_warm_ks);
        pre_err?;
        warm_res?;

        let wait_engram = |eng_idx: usize| {
            if engram_ready_ptr != 0 {
                // SAFETY: `engram_ready_ptr` points to Rank 0's live `[AtomicBool; 2]` until `wait_all()` finishes.
                let flags: &[AtomicBool; 2] =
                    unsafe { &*addr_ptr::<[AtomicBool; 2]>(engram_ready_ptr) };
                while !flags[eng_idx].load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            }
        };

        let prefill = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some");
        let in_bank = &prefill.input_banks[in_bank_idx];
        let (win_bounce_win_ptr, win_bounce_win_len): (*mut u8, usize) = wb_bank_idx
            .and_then(|bi| {
                self.win_bounce.as_ref().map(|p| {
                    (
                        p.banks[bi].window_kv.as_ptr().cast_mut(),
                        p.banks[bi].window_kv.as_slice().len(),
                    )
                })
            })
            .unwrap_or((std::ptr::null_mut(), 0));
        let win_bounce_mtp_ptr: *mut u8 = wb_bank_idx
            .and_then(|bi| {
                self.win_bounce
                    .as_ref()
                    .map(|p| p.banks[bi].mtp_window_kv.as_ptr().cast_mut())
            })
            .unwrap_or(std::ptr::null_mut());

        let s = self.stream.raw();
        let aux = self.aux_stream.raw();
        let d_u = ds41::HIDDEN_SIZE;
        let hc_u = ds41::HC_MULT;
        let d = count_i32(d_u);
        let hc = count_i32(hc_u);
        let m = count_i32(k);
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let h_a = prefill.h_hc.as_ptr().cast_mut();
        let h_b = prefill.h_hc_alt.as_ptr().cast_mut();
        let pm_a = prefill.pre_mix.as_ptr().cast_mut();
        let pm_b = prefill.next_pre_mix.as_ptr().cast_mut();
        let max_b = self.scratch.max_batch;
        let win_ring_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
        let topk_row = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK;
        let idx_q_row = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
        let eng_row = ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
        let q_base_u8 = prefill.q.as_ptr().cast_mut().cast::<u8>();
        let q_total_bytes = prefill.q.len() * std::mem::size_of::<u16>();

        // Precomputed TP=N attention head/group slice offsets (ep_size in {2, 4}).
        let my_h_count = ds41::NUM_ATTENTION_HEADS / ep_n;
        let my_g_count = ds41::O_GROUPS / ep_n;
        let my_h_start = rank * my_h_count;
        let my_g_start = rank * my_g_count;
        let wq_b_n_start = my_h_start * ds41::HEAD_DIM;
        let wq_b_n_len = my_h_count * ds41::HEAD_DIM;
        let pad_k_q = ((ds41::Q_LORA_RANK >> 5) + 3) / 4 * 4;
        let wq_b_w_off = wq_b_n_start * ds41::Q_LORA_RANK;
        let wq_b_sf_off = (wq_b_n_start >> 7) * (pad_k_q >> 2) * 512;
        let pad_k16_q = ((ds41::Q_LORA_RANK >> 4) + 3) / 4 * 4;
        let wq_b_nv_w_off = wq_b_n_start * (ds41::Q_LORA_RANK / 2);
        let wq_b_nv_sf_off = (wq_b_n_start >> 7) * (pad_k16_q >> 2) * 512;
        let wq_b_slice_aligned_128 =
            wq_b_n_start.is_multiple_of(128) && wq_b_n_len.is_multiple_of(128);

        let group_in_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS;
        let pad_k_woa = ((group_in_dim >> 5) + 3) / 4 * 4;
        let wo_a_w_off = my_g_start * ds41::O_LORA_RANK * group_in_dim;
        let wo_a_sf_off = ((my_g_start * ds41::O_LORA_RANK) >> 7) * (pad_k_woa >> 2) * 512;
        let wo_b_k_start = my_g_start * ds41::O_LORA_RANK;
        let wo_b_k_len = my_g_count * ds41::O_LORA_RANK;

        // Owner always commits trailing 256-tok window_kv (for decode/next chunk); non-owner also
        // commits when `!is_final` (multi-chunk prefill) OR when retaining a Wave 38A narrow replica!
        let need_win_commit = is_owner || !is_final || retain_narrow_mirror;
        let prefill_nvf4 = if self.expert_layout.local_inter.is_multiple_of(128) {
            // SAFETY: host-side cached env lookup returning `SAGE_PREFILL_NVFP4_ACT` mode in `0..=2`.
            unsafe { ffi::ds_moe_prefill_nvfp4_act_mode() }
        } else {
            0
        };
        let swap = self.swap_stream.raw();
        let h_hc_bytes = prefill.h_hc.len() * std::mem::size_of::<u16>();

        // =========================================================================
        // Wave 38B + 39C: True `CP2`/`CP4` Sequence-Parallel Cold Prefill (`k >= 512`)
        // =========================================================================
        let mut tp_layer_start = 0usize;
        let win_stage_off = MAX_WIN_BOUNCE_SLOTS * win_blk_bytes;
        let cp_used_coalesced_win_d2h = use_cp_prefill
            && !win_bounce_win_ptr.is_null()
            && !block_ids.is_empty()
            && win_bounce_win_len >= 2 * win_stage_off;
        let cp_prof_enabled =
            use_cp_prefill && cp_phase_profile_enabled() && rank == 0 && !self.in_warmup;
        let mut cp_prof_slices: Vec<CpProfSlice> = Vec::new();
        let mut cp_prof_engram_wait_ms = 0.0f64;
        let mut cp_prof_layers = 0usize;
        let cp_prof_chunk_evs = if cp_prof_enabled {
            Some((
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
                CudaEvent::new_timed()?,
            ))
        } else {
            None
        };
        let mut cp_win_d2h_done_ev: Option<CudaEvent> = None;
        if use_cp_prefill {
            let cp_layer_end = if cp_decoder {
                yoco.active_layers
            } else {
                yoco.active_layers.min(ENC_SWA_LAYERS)
            };
            cp_prof_layers = cp_layer_end;
            if let Some((ref ev_start, _, _, _)) = cp_prof_chunk_evs {
                cp_prof_slices.reserve(cp_layer_end * cp_strips.len());
                ev_start.record(&self.stream)?;
            }
            let live_h_a_bytes = cp_total_my_k * hc_u * d_u * std::mem::size_of::<u16>();
            let use_4slice_w2_rs = prefill_nvf4 == 0 && d_u == 5120 && self.dp_scratch.is_some();
            let mut cp_aux_kv_pending = false;

            for lid in 0..cp_layer_end {
                let layer = &self.layers[lid];
                let is_last = lid + 1 == n_layers;
                let is_dec = lid >= ENC_SWA_LAYERS;
                let l_min_win_pos = if is_dec {
                    dec_min_win_pos
                } else {
                    enc_min_win_pos
                };
                let rope_ptr = if layer.compress_ratio == 0 {
                    self.rope_cos_sin_sw.as_ptr()
                } else {
                    self.rope_cos_sin.as_ptr()
                };

                // DSpark tail extraction on L37..=L39 when CP4 stays through the decoder!
                if cp_decoder && any_rank_needs_dspark_seed && (37..=39).contains(&lid) {
                    debug_assert!(
                        layer.indexer.is_none(),
                        "L37..L39 must not read cand_blocks"
                    );
                    for st in &cp_strips {
                        let ov_s = st.strip_start.max(dspark_tail_off);
                        let ov_e = (st.strip_start + st.strip_k).min(k);
                        if ov_s >= ov_e {
                            continue;
                        }
                        let my_s = st.bounds[rank].max(ov_s);
                        let my_e = st.bounds[rank + 1].min(ov_e);
                        let my_cnt = my_e.saturating_sub(my_s);
                        if my_cnt > 0 {
                            let src_compact = st.my_compact_off + (my_s - st.bounds[rank]);
                            check_cuda(
                                unsafe {
                                    ffi::ds_extract_hc_mean_bf16(
                                        h_a.add(src_compact * hc_u * d_u),
                                        prefill
                                            .dspark_main_hidden_ptr()
                                            .add((my_s - dspark_tail_off) * 3 * d_u),
                                        count_i32(lid - 37),
                                        3,
                                        count_i32(my_cnt),
                                        d,
                                        hc,
                                        s,
                                    )
                                },
                                "cp_prefill_dspark_extract_hc_mean",
                            )?;
                        }
                        if lid == 39 {
                            let mut dsp_rc = [0i32; 16];
                            for r in 0..ep_n {
                                let rs = st.bounds[r].max(ov_s);
                                let re = st.bounds[r + 1].min(ov_e);
                                dsp_rc[r] = count_i32(re.saturating_sub(rs));
                            }
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_allgather_var_bytes(
                                        count_i32(rank),
                                        std::ptr::null(),
                                        prefill
                                            .dspark_main_hidden_ptr()
                                            .add((ov_s - dspark_tail_off) * 3 * d_u)
                                            .cast(),
                                        dsp_rc.as_ptr(),
                                        count_i32(3 * d_u * std::mem::size_of::<u16>()),
                                        s,
                                    )
                                },
                                "cp_prefill_dspark_tail_allgather",
                            )?;
                        }
                    }
                }

                // Wait any prior layer's `aux_stream` WindowBlock D2H / `win_kv_commit` before writing `prefill_win_kv`.
                if cp_aux_kv_pending {
                    self.ev_join_kv.wait_on(&self.stream)?;
                    cp_aux_kv_pending = false;
                }

                // Stage prior valid sliding window from `window_kv[lid][kv_slot]` into rolling `prefill_win_kv`.
                let win_slot_off = (lid * max_b + kv_slot) * win_ring_bytes;
                let win_slot_ptr =
                    unsafe { self.scratch.window_kv.as_ptr().cast_mut().add(win_slot_off) };
                let copy_prev = start_pos
                    .saturating_sub(l_min_win_pos)
                    .min(ds41::SLIDING_WINDOW);
                if copy_prev > 0 {
                    check_cuda(
                        unsafe {
                            ffi::ds_prefill_window_kv_prepare_mxfp8(
                                win_slot_ptr,
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(start_pos),
                                count_i32(copy_prev),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(PREFILL_WIN_RING),
                                s,
                            )
                        },
                        "cp_prefill_win_kv_prepare",
                    )?;
                }

                let is_dead_l20 = encoder_only_chunk && lid == ENC_SWA_LAYERS - 1;
                let is_dead_l39 = is_last && !is_final && layer.compressor.is_none();

                // Active KV source pointers for Sparse MLA (bound to `kv_slot` on every rank).
                let (comp_ptr, comp_pt_ptr, comp_max_pages, max_comp, topk_attn) =
                    if let Some(src) = layer.kv_src_idx {
                        let clen = self.scratch.compress_max_lens[src];
                        let pkv = &self.scratch.paged_kv[src];
                        (
                            pkv.compress_kv_pool.as_ptr(),
                            pkv.slot_page_table_ptr(kv_slot),
                            pkv.max_pages_i32(),
                            count_i32(clen),
                            count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                        )
                    } else {
                        (
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            0,
                            count_i32(ds41::SLIDING_WINDOW),
                        )
                    };

                let n_strips = cp_strips.len();
                for (st_idx, st) in cp_strips.iter().enumerate() {
                    if cp_aux_kv_pending {
                        self.ev_join_kv.wait_on(&self.stream)?;
                        cp_aux_kv_pending = false;
                    }
                    let my_k = st.my_k;
                    let sm = count_i32(my_k);
                    let strip_k = st.strip_k;
                    let g_strip_start = start_pos + st.strip_start;
                    let g_strip_end = g_strip_start + strip_k;
                    let is_last_strip = st_idx + 1 == n_strips;

                    let h_a_s = unsafe { h_a.add(st.my_compact_off * hc_u * d_u) };
                    let h_b_strip = unsafe { h_b.add(st.my_compact_off * hc_u * d_u) };
                    let pm_a_s = unsafe { pm_a.add(st.my_compact_off * hc_u) };
                    let pm_b_strip = unsafe { pm_b.add(st.my_compact_off * hc_u) };
                    let post_s = prefill.post_mix.as_ptr().cast_mut();
                    let comb_s = prefill.comb_mix.as_ptr().cast_mut();
                    let h_norm_local = prefill.h_norm.as_ptr().cast_mut();
                    let sub_out_local = prefill.sub_out.as_ptr().cast_mut();
                    let pos_s = unsafe { in_bank.d_pos_ids.as_ptr().add(st.bounds[rank]) };
                    let slot_s = unsafe { in_bank.d_seq_slots.as_ptr().add(st.bounds[rank]) };
                    let topk_s = unsafe {
                        prefill
                            .d_active_topk_idxs
                            .as_ptr()
                            .cast_mut()
                            .add(st.my_compact_off * topk_row)
                    };
                    let cand_s = unsafe {
                        prefill
                            .cand_blocks
                            .as_ptr()
                            .cast_mut()
                            .add(st.my_compact_off * ds41::CANDIDATE_TOPK_BLOCKS)
                    };

                    let has_comp = layer.indexer.is_some() && layer.compressor.is_some();
                    let is_dead = is_dead_l20 || is_dead_l39;
                    let prof_idx = if cp_prof_enabled {
                        let sl = CpProfSlice::new(has_comp, is_dead)?;
                        sl.ev[0].record(&self.stream)?;
                        cp_prof_slices.push(sl);
                        Some(cp_prof_slices.len() - 1)
                    } else {
                        None
                    };

                    // 1. L0: local embed + vision inject for `[bounds[rank] .. bounds[rank+1])`.
                    if lid == 0 && my_k > 0 {
                        check_cuda(
                            unsafe {
                                ffi::ds_cuda_memcpy_d2d(
                                    pm_a_s.cast(),
                                    prefill.d_init_pre.as_ptr().cast(),
                                    my_k * hc_u * 4,
                                    s,
                                )
                            },
                            "cp_prefill_init_pre_mix",
                        )?;
                        if let Some(ref embed) = self.embed_weight {
                            check_cuda(
                                unsafe {
                                    ffi::ds_embed_expand_hc_bf16(
                                        in_bank.d_token_ids.as_ptr().add(st.bounds[rank]),
                                        embed.as_ptr(),
                                        h_a_s,
                                        sm,
                                        d,
                                        hc,
                                        s,
                                    )
                                },
                                "cp_prefill_embed_expand_hc",
                            )?;
                        }
                        if !encoded_images.is_empty()
                            && let Some(ref vis) = self.vision
                        {
                            unsafe {
                                vis.inject_into_chunk(
                                    encoded_images,
                                    start_pos + st.bounds[rank],
                                    my_k,
                                    h_a_s,
                                    &self.stream,
                                )?;
                            }
                        }
                    }

                    // 2. L1, L14 Engram: read ONLY this rank's `my_k` rows (`4x` less PCIe & compute!).
                    if let Some(ref eng) = layer.engram {
                        if cp_prof_enabled {
                            let t0 = Instant::now();
                            wait_engram(eng.layer_hash_idx);
                            cp_prof_engram_wait_ms += t0.elapsed().as_secs_f64() * 1e3;
                        } else {
                            wait_engram(eng.layer_hash_idx);
                        }
                        if my_k > 0 {
                            let eng_base = addr_ptr::<u16>(engram_ptrs[eng.layer_hash_idx]);
                            check_cuda(
                                unsafe {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                        eng_base.add(st.bounds[rank] * eng_row),
                                        eng.wkv.weight.as_ptr(),
                                        eng.wkv.scale_swizzled.as_ptr(),
                                        prefill.engram_kv_proj.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(eng.wkv.n),
                                        count_i32(eng.wkv.k),
                                        s,
                                    )
                                },
                                "cp_prefill_engram_wkv",
                            )?;
                            check_cuda(
                                unsafe {
                                    ffi::ds_engram_gate_bf16(
                                        h_a_s,
                                        prefill.engram_kv_proj.as_ptr(),
                                        eng.q_weight.as_ptr(),
                                        eng.k_weight.as_ptr(),
                                        sm,
                                        d,
                                        hc,
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "cp_prefill_engram_gate",
                            )?;
                        }
                    }
                    if let Some(pi) = prof_idx {
                        cp_prof_slices[pi].ev[1].record(&self.stream)?;
                    }

                    // 3. Fork `hc_attn_mixes` onto `aux_stream` (overlapped behind the entire Attention block!).
                    //    Reads `h_a_s` (ready & immutable throughout attention); writes dedicated `pm_b_strip`,
                    //    `post_s`, `comb_s` (joined via `ev_join_attn` right before `hc_post_attn_pre_ffn_norm`).
                    let mut hc_attn_mixes_pending = false;
                    if !is_dead && my_k > 0 {
                        self.ev_fork_attn.record(&self.stream)?;
                        self.ev_fork_attn.wait_on(&self.aux_stream)?;
                        check_cuda(
                            unsafe {
                                ffi::ds_hc_mixes_sinkhorn_bf16(
                                    h_a_s,
                                    layer.hc_attn_fn.as_ptr(),
                                    layer.hc_attn_scale.as_ptr(),
                                    layer.hc_attn_base.as_ptr(),
                                    pm_b_strip,
                                    post_s,
                                    comb_s,
                                    sm,
                                    d,
                                    hc,
                                    count_i32(ds41::HC_SINKHORN_ITERS),
                                    ds41::RMS_NORM_EPS,
                                    ds41::HC_EPS,
                                    aux,
                                )
                            },
                            "cp_prefill_hc_attn_mixes_aux",
                        )?;
                        self.ev_join_attn.record(&self.aux_stream)?;
                        hc_attn_mixes_pending = true;
                    }

                    // 4. KV Projection & Overlapped Linear-to-Ring All-Gather (`528 B/tok`) on `swap_stream`.
                    //    Stage inside separate `DeviceBuf` `prefill.sub_out` (strictly disjoint from
                    //    `_transient_arena`: `qr`, `q`, `comp_*`, `idx_*`!).
                    let kv_stage = prefill.sub_out.as_ptr().cast_mut().cast::<u8>();
                    if my_k > 0 {
                        let cp_wq_a_kv_nv = layer.wq_a_kv.nvfp4_for_m(my_k);
                        check_cuda(
                            unsafe {
                                if cp_wq_a_kv_nv.is_some() {
                                    ffi::ds_hc_pre_rmsnorm_bf16(
                                        h_a_s,
                                        pm_a_s,
                                        layer.attn_norm.as_ptr(),
                                        h_norm_local,
                                        sm,
                                        d,
                                        hc,
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                } else {
                                    ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                        h_a_s,
                                        pm_a_s,
                                        layer.attn_norm.as_ptr(),
                                        h_norm_local,
                                        sm,
                                        d,
                                        hc,
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                }
                            },
                            "cp_prefill_hc_pre_attn_norm",
                        )?;
                        check_cuda(
                            unsafe {
                                if let Some(nv) = cp_wq_a_kv_nv {
                                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                        h_norm_local,
                                        nv.weight.as_ptr(),
                                        nv.scale_swizzled.as_ptr(),
                                        prefill.qr.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(layer.wq_a_kv.n),
                                        count_i32(layer.wq_a_kv.k),
                                        nv.alpha,
                                        s,
                                    )
                                } else {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                        layer.wq_a_kv.weight.as_ptr(),
                                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                                        prefill.qr.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(layer.wq_a_kv.n),
                                        count_i32(layer.wq_a_kv.k),
                                        s,
                                    )
                                }
                            },
                            "cp_prefill_wq_a_kv",
                        )?;
                        check_cuda(
                            unsafe {
                                ffi::ds_kv_norm_rope_linear_mxfp8(
                                    prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                    qr_kv_stride,
                                    layer.kv_norm.as_ptr(),
                                    rope_ptr,
                                    pos_s,
                                    kv_stage.add(st.my_off * WIN_KV_BYTES),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "cp_prefill_kv_norm_rope_linear",
                        )?;
                    }
                    // Fork `kv_allgather` + `win_kv_scatter` onto `swap_stream` so it overlaps behind
                    // `wq_b` (non-compressor layers) or `comp_wkv/wgate/pool/wk` (compressor layers)!
                    self.ev_fork_ffn.record(&self.stream)?;
                    self.ev_fork_ffn.wait_on(&self.swap_stream)?;
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allgather_var_bytes(
                                count_i32(rank),
                                std::ptr::null(),
                                kv_stage,
                                st.rank_counts.as_ptr(),
                                count_i32(WIN_KV_BYTES),
                                swap,
                            )
                        },
                        "cp_prefill_kv_allgather_swap",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_prefill_win_kv_scatter_linear_to_ring(
                                kv_stage,
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(g_strip_start),
                                count_i32(strip_k),
                                count_i32(PREFILL_WIN_RING),
                                swap,
                            )
                        },
                        "cp_prefill_win_kv_scatter_linear_to_ring_swap",
                    )?;
                    self.ev_fork_shared.record(&self.swap_stream)?;

                    // 5. Compressor (`L2, L8, L14, L20`) + `kv_allgather || wq_b` overlap + coalesced
                    //    WindowBlock D2H (`1-2` DMAs/layer instead of `32-64`!) on `aux_stream`.
                    let do_win_commit_now = is_last_strip && need_win_commit;
                    let launch_aux_win_d2h_and_commit = |cp_aux_flag: &mut bool| -> Result<()> {
                        let mut launched_aux_kv = false;
                        if !win_bounce_win_ptr.is_null() && lid < enc_layers {
                            if cp_used_coalesced_win_d2h {
                                let stage_layer_ptr = unsafe {
                                    win_bounce_win_ptr
                                        .add(win_stage_off + lid * MAX_WIN_BOUNCE_SLOTS * blk_bytes)
                                };
                                let mut span: Option<(usize, usize, usize)> = None;
                                for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                                    let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                                    if b_end > g_strip_start && b_end <= g_strip_end {
                                        let ring_blk_off = ((b_idx * PREFIX_WIN_BLOCK)
                                            % PREFILL_WIN_RING)
                                            * WIN_KV_BYTES;
                                        match span {
                                            Some((fs, fro, cnt))
                                                if bounce_slot == fs + cnt
                                                    && ring_blk_off == fro + cnt * blk_bytes =>
                                            {
                                                span = Some((fs, fro, cnt + 1));
                                            }
                                            Some((fs, fro, cnt)) => {
                                                if !launched_aux_kv {
                                                    self.ev_fork_attn.record(&self.stream)?;
                                                    self.ev_fork_attn.wait_on(&self.aux_stream)?;
                                                    launched_aux_kv = true;
                                                }
                                                check_cuda(
                                                    unsafe {
                                                        ffi::ds_cuda_memcpy_d2h(
                                                            stage_layer_ptr
                                                                .add(fs * blk_bytes)
                                                                .cast(),
                                                            prefill
                                                                .prefill_win_kv
                                                                .as_ptr()
                                                                .add(fro)
                                                                .cast(),
                                                            cnt * blk_bytes,
                                                            aux,
                                                        )
                                                    },
                                                    "cp_prefill_blk_save_win_kv_coalesced",
                                                )?;
                                                span = Some((bounce_slot, ring_blk_off, 1));
                                            }
                                            None => {
                                                span = Some((bounce_slot, ring_blk_off, 1));
                                            }
                                        }
                                    }
                                }
                                if let Some((fs, fro, cnt)) = span {
                                    if !launched_aux_kv {
                                        self.ev_fork_attn.record(&self.stream)?;
                                        self.ev_fork_attn.wait_on(&self.aux_stream)?;
                                        launched_aux_kv = true;
                                    }
                                    check_cuda(
                                        unsafe {
                                            ffi::ds_cuda_memcpy_d2h(
                                                stage_layer_ptr.add(fs * blk_bytes).cast(),
                                                prefill.prefill_win_kv.as_ptr().add(fro).cast(),
                                                cnt * blk_bytes,
                                                aux,
                                            )
                                        },
                                        "cp_prefill_blk_save_win_kv_coalesced",
                                    )?;
                                }
                            } else {
                                for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                                    let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                                    if b_end > g_strip_start && b_end <= g_strip_end {
                                        if !launched_aux_kv {
                                            self.ev_fork_attn.record(&self.stream)?;
                                            self.ev_fork_attn.wait_on(&self.aux_stream)?;
                                            launched_aux_kv = true;
                                        }
                                        let ring_blk_off = ((b_idx * PREFIX_WIN_BLOCK)
                                            % PREFILL_WIN_RING)
                                            * WIN_KV_BYTES;
                                        let dst_off = bounce_slot * win_blk_bytes + lid * blk_bytes;
                                        check_cuda(
                                            unsafe {
                                                ffi::ds_cuda_memcpy_d2h(
                                                    win_bounce_win_ptr.add(dst_off).cast(),
                                                    prefill
                                                        .prefill_win_kv
                                                        .as_ptr()
                                                        .add(ring_blk_off)
                                                        .cast(),
                                                    blk_bytes,
                                                    aux,
                                                )
                                            },
                                            "cp_prefill_blk_save_win_kv",
                                        )?;
                                    }
                                }
                            }
                        }
                        if do_win_commit_now {
                            if !launched_aux_kv {
                                self.ev_fork_attn.record(&self.stream)?;
                                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                                launched_aux_kv = true;
                            }
                            check_cuda(
                                unsafe {
                                    ffi::ds_prefill_window_kv_commit_mxfp8(
                                        prefill.prefill_win_kv.as_ptr(),
                                        win_slot_ptr,
                                        count_i32(start_pos),
                                        m,
                                        count_i32(PREFILL_WIN_RING),
                                        count_i32(WINDOW_RING_CAP),
                                        aux,
                                    )
                                },
                                "cp_prefill_win_kv_commit_aux",
                            )?;
                        }
                        if launched_aux_kv {
                            self.ev_join_kv.record(&self.aux_stream)?;
                            *cp_aux_flag = true;
                        }
                        Ok(())
                    };

                    if let (Some(idx), Some(comp)) =
                        (layer.indexer.as_ref(), layer.compressor.as_ref())
                    {
                        // Compressor local GEMMs overlap with `kv_allgather + win_kv_scatter` on `swap_stream`
                        // (`comp_kv_f32/comp_sc_f32/comp_latent/idx_k_raw_f32` are disjoint from `sub_out` & `prefill_win_kv`).
                        let base_comp_slot = g_strip_start / comp.ratio;
                        let mut rank_comp_counts = [0i32; 16];
                        let mut total_comp = 0usize;
                        for r in 0..ep_n {
                            let g0 = start_pos + st.bounds[r];
                            let g1 = start_pos + st.bounds[r + 1];
                            let c = (g1 / comp.ratio) - (g0 / comp.ratio);
                            rank_comp_counts[r] = count_i32(c);
                            total_comp += c;
                        }
                        if my_k > 0 {
                            check_cuda(
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        h_norm_local,
                                        comp.wkv.as_ptr(),
                                        prefill.comp_kv_f32.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::HEAD_DIM),
                                        d,
                                        s,
                                    )
                                },
                                "cp_prefill_comp_wkv",
                            )?;
                            let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                                check_cuda(
                                    unsafe {
                                        ffi::ds_cublaslt_bf16_gemm_f32(
                                            h_norm_local,
                                            wg.as_ptr(),
                                            prefill.comp_sc_f32.as_ptr().cast_mut(),
                                            sm,
                                            count_i32(ds41::HEAD_DIM),
                                            d,
                                            s,
                                        )
                                    },
                                    "cp_prefill_comp_wgate",
                                )?;
                                (
                                    prefill.comp_sc_f32.as_ptr(),
                                    self.scratch.comp_kv_state[comp.kv_src_idx]
                                        .as_ptr()
                                        .cast_mut(),
                                    self.scratch.comp_sc_state[comp.kv_src_idx]
                                        .as_ptr()
                                        .cast_mut(),
                                )
                            } else {
                                (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                            };
                            check_cuda(
                                unsafe {
                                    ffi::ds_compressor_pool_norm_bf16(
                                        prefill.comp_kv_f32.as_ptr(),
                                        sc_ptr,
                                        comp.norm.as_ptr(),
                                        kv_st_ptr,
                                        sc_st_ptr,
                                        pos_s,
                                        slot_s,
                                        prefill.comp_latent.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(comp.ratio),
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "cp_prefill_comp_pool_norm",
                            )?;
                            if total_comp > 0 {
                                let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                                check_cuda(
                                    unsafe {
                                        ffi::ds_cublaslt_bf16_gemm_f32(
                                            prefill.comp_latent.as_ptr(),
                                            wk.as_ptr(),
                                            prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                            sm,
                                            count_i32(ds41::INDEX_HEAD_DIM),
                                            count_i32(ds41::HEAD_DIM),
                                            s,
                                        )
                                    },
                                    "cp_prefill_indexer_wk",
                                )?;
                            }
                        }
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[2].record(&self.stream)?;
                        }
                        // Join `kv_allgather + win_kv_scatter` before touching `sub_out` / P2P ring or `prefill_win_kv`.
                        self.ev_fork_shared.wait_on(&self.stream)?;

                        // Dangling-even odd-end sync when `ratio == 2` and `g_strip_end` is odd!
                        if comp.ratio == 2 && (g_strip_end & 1) == 1 && comp.wgate.is_some() {
                            let pair_ring = count_i32(((g_strip_end - 1) >> 1) & 31);
                            let dangle_buf = prefill.sub_out.as_ptr().cast_mut().cast::<u8>();
                            let kv_st_ptr = self.scratch.comp_kv_state[comp.kv_src_idx]
                                .as_ptr()
                                .cast_mut();
                            let sc_st_ptr = self.scratch.comp_sc_state[comp.kv_src_idx]
                                .as_ptr()
                                .cast_mut();
                            if rank == st.last_r {
                                check_cuda(
                                    unsafe {
                                        ffi::ds_comp_state_pack_dangling_pair(
                                            kv_st_ptr,
                                            sc_st_ptr,
                                            dangle_buf,
                                            kv_slot_i32,
                                            pair_ring,
                                            count_i32(ds41::HEAD_DIM),
                                            s,
                                        )
                                    },
                                    "cp_prefill_comp_pack_dangling",
                                )?;
                            }
                            let mut dangle_rc = [0i32; 16];
                            dangle_rc[st.last_r] = 1;
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_allgather_var_bytes(
                                        count_i32(rank),
                                        std::ptr::null(),
                                        dangle_buf,
                                        dangle_rc.as_ptr(),
                                        4096,
                                        s,
                                    )
                                },
                                "cp_prefill_comp_allgather_dangling",
                            )?;
                            if rank != st.last_r {
                                check_cuda(
                                    unsafe {
                                        ffi::ds_comp_state_scatter_dangling_pair(
                                            dangle_buf,
                                            kv_st_ptr,
                                            sc_st_ptr,
                                            kv_slot_i32,
                                            pair_ring,
                                            count_i32(ds41::HEAD_DIM),
                                            s,
                                        )
                                    },
                                    "cp_prefill_comp_scatter_dangling",
                                )?;
                            }
                        }

                        let mut paged_kv_ag_pending = false;
                        if total_comp > 0 {
                            let comp_stage = prefill.sub_out.as_ptr().cast_mut().cast::<u8>();
                            if my_k > 0 {
                                let kn =
                                    idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                                check_cuda(
                                    unsafe {
                                        ffi::ds_indexer_append_k_and_rope_latent_fp4_pack_linear(
                                            prefill.idx_k_raw_f32.as_ptr(),
                                            kn.as_ptr(),
                                            prefill.comp_latent.as_ptr(),
                                            rope_ptr,
                                            pos_s,
                                            comp_stage,
                                            count_i32(base_comp_slot),
                                            sm,
                                            count_i32(comp.ratio),
                                            count_i32(ds41::HEAD_DIM),
                                            count_i32(ds41::INDEX_HEAD_DIM),
                                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                                            ds41::RMS_NORM_EPS,
                                            s,
                                        )
                                    },
                                    "cp_prefill_indexer_pack_linear",
                                )?;
                            }
                            if !is_dead {
                                // Overlap `paged_kv_allgather + scatter` on `swap_stream` behind `wq_b` + `indexer_wq_b`!
                                self.ev_fork_ffn.record(&self.stream)?;
                                self.ev_fork_ffn.wait_on(&self.swap_stream)?;
                                check_cuda(
                                    unsafe {
                                        ffi::ds_p2p_allgather_var_bytes(
                                            count_i32(rank),
                                            std::ptr::null(),
                                            comp_stage,
                                            rank_comp_counts.as_ptr(),
                                            368,
                                            swap,
                                        )
                                    },
                                    "cp_prefill_paged_kv_allgather_swap",
                                )?;
                                check_cuda(
                                    unsafe {
                                        let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                                        ffi::ds_paged_kv_scatter_packed_fp4(
                                            comp_stage,
                                            pkv.index_k_pool.as_ptr().cast_mut(),
                                            pkv.compress_kv_pool.as_ptr().cast_mut(),
                                            pkv.page_table.as_ptr(),
                                            pkv.max_pages_i32(),
                                            kv_slot_i32,
                                            count_i32(base_comp_slot),
                                            count_i32(total_comp),
                                            swap,
                                        )
                                    },
                                    "cp_prefill_paged_kv_scatter_swap",
                                )?;
                                self.ev_fork_shared.record(&self.swap_stream)?;
                                paged_kv_ag_pending = true;
                            } else {
                                check_cuda(
                                    unsafe {
                                        ffi::ds_p2p_allgather_var_bytes(
                                            count_i32(rank),
                                            std::ptr::null(),
                                            comp_stage,
                                            rank_comp_counts.as_ptr(),
                                            368,
                                            s,
                                        )
                                    },
                                    "cp_prefill_paged_kv_allgather",
                                )?;
                                check_cuda(
                                    unsafe {
                                        let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                                        ffi::ds_paged_kv_scatter_packed_fp4(
                                            comp_stage,
                                            pkv.index_k_pool.as_ptr().cast_mut(),
                                            pkv.compress_kv_pool.as_ptr().cast_mut(),
                                            pkv.page_table.as_ptr(),
                                            pkv.max_pages_i32(),
                                            kv_slot_i32,
                                            count_i32(base_comp_slot),
                                            count_i32(total_comp),
                                            s,
                                        )
                                    },
                                    "cp_prefill_paged_kv_scatter",
                                )?;
                            }
                        }
                        launch_aux_win_d2h_and_commit(&mut cp_aux_kv_pending)?;
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[3].record(&self.stream)?;
                        }
                        if is_dead {
                            continue;
                        }
                        let comp_idx_plan = if my_k > 0 {
                            let cand_mode = match lid {
                                ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                                layer_id if layer_id > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                                _ => 0,
                            };
                            let max_cand_blocks = self
                                .scratch
                                .max_seq_len
                                .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
                            let max_pos_in_slice =
                                start_pos + st.bounds[rank + 1].saturating_sub(1);
                            let (score_stride, cand_block_stride, idx_batch) =
                                prefill_indexer_compact_plan(
                                    max_pos_in_slice,
                                    my_k,
                                    idx.ratio,
                                    self.scratch.compress_max_lens[idx.kv_src_idx],
                                    cand_mode,
                                    prefill.idx_score_scratch.len(),
                                    prefill.cand_block_scores.len(),
                                );
                            Some((
                                cand_mode,
                                max_cand_blocks,
                                score_stride,
                                cand_block_stride,
                                idx_batch,
                            ))
                        } else {
                            None
                        };
                        if let Some((_, _, score_stride, _, _)) = comp_idx_plan {
                            let cp_wq_b_nv = layer.wq_b.nvfp4_for_m(my_k);
                            check_cuda(
                                unsafe {
                                    if let Some(nv) = cp_wq_b_nv {
                                        ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                                            prefill.qr.as_ptr(),
                                            qr_kv_stride,
                                            layer.q_norm.as_ptr(),
                                            nv.weight.as_ptr(),
                                            nv.scale_swizzled.as_ptr(),
                                            prefill.q_bf16_ptr(),
                                            sm,
                                            count_i32(layer.wq_b.n),
                                            count_i32(ds41::Q_LORA_RANK),
                                            ds41::RMS_NORM_EPS,
                                            nv.alpha,
                                            s,
                                        )
                                    } else {
                                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                            prefill.qr.as_ptr(),
                                            qr_kv_stride,
                                            layer.q_norm.as_ptr(),
                                            layer.wq_b.weight.as_ptr(),
                                            layer.wq_b.scale_swizzled.as_ptr(),
                                            prefill.q_bf16_ptr(),
                                            sm,
                                            count_i32(layer.wq_b.n),
                                            count_i32(ds41::Q_LORA_RANK),
                                            ds41::RMS_NORM_EPS,
                                            s,
                                        )
                                    }
                                },
                                "cp_prefill_wq_b_full",
                            )?;
                            // Wave 43C-2: Skip `idx.wq_b + weights_proj + idx_rope` when
                            // `score_stride <= INDEX_TOPK` (all compressed keys selected exact!).
                            let skip_idx_proj = idx_short_ctx_fast_env_enabled()
                                && score_stride <= ds41::INDEX_TOPK;
                            if !skip_idx_proj {
                                // Wave 43B-3: Reuse `rmsnorm(qr, q_norm)` MXFP8 activations left hot in
                                // `lt_ctx().act_fp8/act_sf` by `wq_b_full` when MXFP8 ran; when `wq_b` used
                                // WHT-16 NVFP4, run strided MXFP8 so indexer scores stay bit-identical!
                                if cp_wq_b_nv.is_none() && idx.wq_b.k == ds41::Q_LORA_RANK {
                                    check_cuda(
                                        // SAFETY: `wq_b_full` immediately above wrote exact MXFP8 `rmsnorm(qr, q_norm)`
                                        // for `sm` rows x `Q_LORA_RANK` into main `act_fp8/act_sf` on `s`.
                                        unsafe {
                                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                                idx.wq_b.weight.as_ptr(),
                                                idx.wq_b.scale_swizzled.as_ptr(),
                                                prefill.idx_q_bf16.as_ptr().cast_mut(),
                                                sm,
                                                count_i32(idx.wq_b.n),
                                                count_i32(idx.wq_b.k),
                                                s,
                                            )
                                        },
                                        "cp_prefill_indexer_wq_b_prequant",
                                    )?;
                                } else {
                                    check_cuda(
                                        // SAFETY: fallback when `idx.wq_b.k != Q_LORA_RANK`.
                                        unsafe {
                                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                                prefill.qr.as_ptr(),
                                                qr_kv_stride,
                                                layer.q_norm.as_ptr(),
                                                idx.wq_b.weight.as_ptr(),
                                                idx.wq_b.scale_swizzled.as_ptr(),
                                                prefill.idx_q_bf16.as_ptr().cast_mut(),
                                                sm,
                                                count_i32(idx.wq_b.n),
                                                count_i32(idx.wq_b.k),
                                                ds41::RMS_NORM_EPS,
                                                s,
                                            )
                                        },
                                        "cp_prefill_indexer_wq_b",
                                    )?;
                                }
                                check_cuda(
                                    unsafe {
                                        ffi::ds_cublaslt_bf16_gemm_f32(
                                            h_norm_local,
                                            idx.weights_proj.as_ptr(),
                                            prefill.idx_w_f32.as_ptr().cast_mut(),
                                            sm,
                                            count_i32(ds41::INDEX_N_HEADS),
                                            d,
                                            s,
                                        )
                                    },
                                    "cp_prefill_indexer_weights_proj",
                                )?;
                                check_cuda(
                                    unsafe {
                                        ffi::ds_rope_bf16(
                                            prefill.idx_q_bf16.as_ptr().cast_mut(),
                                            rope_ptr,
                                            pos_s,
                                            sm,
                                            count_i32(ds41::INDEX_N_HEADS),
                                            count_i32(ds41::INDEX_HEAD_DIM),
                                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                                            0,
                                            s,
                                        )
                                    },
                                    "cp_prefill_indexer_rope_q",
                                )?;
                            }
                        }
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[4].record(&self.stream)?;
                        }
                        if paged_kv_ag_pending {
                            self.ev_fork_shared.wait_on(&self.stream)?;
                        }
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[5].record(&self.stream)?;
                        }
                        if let Some((
                            cand_mode,
                            max_cand_blocks,
                            score_stride,
                            cand_block_stride,
                            idx_batch,
                        )) = comp_idx_plan
                        {
                            let mut off = 0usize;
                            while off < my_k {
                                let sub = (my_k - off).min(idx_batch);
                                check_cuda(
                                    unsafe {
                                        let pkv = &self.scratch.paged_kv[idx.kv_src_idx];
                                        ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
                                            prefill.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                            prefill
                                                .idx_w_f32
                                                .as_ptr()
                                                .add(off * ds41::INDEX_N_HEADS),
                                            pkv.index_k_pool.as_ptr(),
                                            pkv.page_table.as_ptr(),
                                            pkv.max_pages_i32(),
                                            pos_s.add(off),
                                            slot_s.add(off),
                                            prefill.idx_score_scratch.as_ptr().cast_mut(),
                                            prefill.cand_block_scores.as_ptr().cast_mut(),
                                            cand_s.add(off * ds41::CANDIDATE_TOPK_BLOCKS),
                                            topk_s.add(off * topk_row),
                                            count_i32(sub),
                                            count_i32(ds41::SLIDING_WINDOW),
                                            count_i32(PREFILL_WIN_RING),
                                            count_i32(ds41::INDEX_TOPK),
                                            count_i32(idx.ratio),
                                            count_i32(
                                                self.scratch.compress_max_lens[idx.kv_src_idx],
                                            ),
                                            count_i32(score_stride),
                                            count_i32(max_cand_blocks),
                                            count_i32(cand_block_stride),
                                            count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                            count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                            cand_mode,
                                            count_i32(ds41::INDEX_N_HEADS),
                                            count_i32(ds41::INDEX_HEAD_DIM),
                                            s,
                                        )
                                    },
                                    "cp_prefill_indexer_score_topk",
                                )?;
                                off += sub;
                            }
                            if l_min_win_pos > 0 {
                                check_cuda(
                                    unsafe {
                                        ffi::ds_mask_window_topk_before_pos(
                                            pos_s,
                                            topk_s,
                                            sm,
                                            count_i32(topk_row),
                                            count_i32(ds41::SLIDING_WINDOW),
                                            count_i32(l_min_win_pos),
                                            s,
                                        )
                                    },
                                    "cp_prefill_mask_window_topk_bounded",
                                )?;
                            }
                        }
                    } else {
                        // Non-compressor layer (36/40 layers!): overlap `wq_b_full` (+ indexer/window-topk)
                        // on `stream` COMPLETELY behind `kv_allgather + win_kv_scatter` on `swap_stream`!
                        // Zero buffer collision: `swap_stream` touches only `prefill.sub_out` + `prefill_win_kv`,
                        // while `stream` reads `qr`/`h_norm_local` and writes `q`/`idx_*`/`topk_s`.
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[2].record(&self.stream)?;
                        }
                        let cp_wq_b_nv = layer.wq_b.nvfp4_for_m(my_k);
                        if !is_dead && my_k > 0 {
                            check_cuda(
                                unsafe {
                                    if let Some(nv) = cp_wq_b_nv {
                                        ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                                            prefill.qr.as_ptr(),
                                            qr_kv_stride,
                                            layer.q_norm.as_ptr(),
                                            nv.weight.as_ptr(),
                                            nv.scale_swizzled.as_ptr(),
                                            prefill.q_bf16_ptr(),
                                            sm,
                                            count_i32(layer.wq_b.n),
                                            count_i32(ds41::Q_LORA_RANK),
                                            ds41::RMS_NORM_EPS,
                                            nv.alpha,
                                            s,
                                        )
                                    } else {
                                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                            prefill.qr.as_ptr(),
                                            qr_kv_stride,
                                            layer.q_norm.as_ptr(),
                                            layer.wq_b.weight.as_ptr(),
                                            layer.wq_b.scale_swizzled.as_ptr(),
                                            prefill.q_bf16_ptr(),
                                            sm,
                                            count_i32(layer.wq_b.n),
                                            count_i32(ds41::Q_LORA_RANK),
                                            ds41::RMS_NORM_EPS,
                                            s,
                                        )
                                    }
                                },
                                "cp_prefill_wq_b_full",
                            )?;
                        }
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[3].record(&self.stream)?;
                        }
                        if !is_dead && my_k > 0 {
                            if let Some(ref idx) = layer.indexer {
                                let cand_mode = match lid {
                                    ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                                    layer_id if layer_id > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                                    _ => 0,
                                };
                                let max_cand_blocks = self
                                    .scratch
                                    .max_seq_len
                                    .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
                                let max_pos_in_slice =
                                    start_pos + st.bounds[rank + 1].saturating_sub(1);
                                let (score_stride, cand_block_stride, idx_batch) =
                                    prefill_indexer_compact_plan(
                                        max_pos_in_slice,
                                        my_k,
                                        idx.ratio,
                                        self.scratch.compress_max_lens[idx.kv_src_idx],
                                        cand_mode,
                                        prefill.idx_score_scratch.len(),
                                        prefill.cand_block_scores.len(),
                                    );
                                let skip_idx_proj = idx_short_ctx_fast_env_enabled()
                                    && score_stride <= ds41::INDEX_TOPK;
                                if !skip_idx_proj {
                                    // Wave 43B-3: Reuse `rmsnorm(qr, q_norm)` MXFP8 activations left hot in
                                    // `lt_ctx().act_fp8/act_sf` by `wq_b_full` when MXFP8 ran; when `wq_b` used
                                    // WHT-16 NVFP4, run strided MXFP8 so indexer scores stay bit-identical!
                                    if cp_wq_b_nv.is_none() && idx.wq_b.k == ds41::Q_LORA_RANK {
                                        check_cuda(
                                            // SAFETY: `wq_b_full` immediately above wrote exact MXFP8 `rmsnorm(qr, q_norm)`
                                            // for `sm` rows x `Q_LORA_RANK` into main `act_fp8/act_sf` on `s`.
                                            unsafe {
                                                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                                    idx.wq_b.weight.as_ptr(),
                                                    idx.wq_b.scale_swizzled.as_ptr(),
                                                    prefill.idx_q_bf16.as_ptr().cast_mut(),
                                                    sm,
                                                    count_i32(idx.wq_b.n),
                                                    count_i32(idx.wq_b.k),
                                                    s,
                                                )
                                            },
                                            "cp_prefill_indexer_wq_b_prequant",
                                        )?;
                                    } else {
                                        check_cuda(
                                            // SAFETY: fallback when `idx.wq_b.k != Q_LORA_RANK`.
                                            unsafe {
                                                ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                                    prefill.qr.as_ptr(),
                                                    qr_kv_stride,
                                                    layer.q_norm.as_ptr(),
                                                    idx.wq_b.weight.as_ptr(),
                                                    idx.wq_b.scale_swizzled.as_ptr(),
                                                    prefill.idx_q_bf16.as_ptr().cast_mut(),
                                                    sm,
                                                    count_i32(idx.wq_b.n),
                                                    count_i32(idx.wq_b.k),
                                                    ds41::RMS_NORM_EPS,
                                                    s,
                                                )
                                            },
                                            "cp_prefill_indexer_wq_b",
                                        )?;
                                    }
                                    check_cuda(
                                        unsafe {
                                            ffi::ds_cublaslt_bf16_gemm_f32(
                                                h_norm_local,
                                                idx.weights_proj.as_ptr(),
                                                prefill.idx_w_f32.as_ptr().cast_mut(),
                                                sm,
                                                count_i32(ds41::INDEX_N_HEADS),
                                                d,
                                                s,
                                            )
                                        },
                                        "cp_prefill_indexer_weights_proj",
                                    )?;
                                    check_cuda(
                                        unsafe {
                                            ffi::ds_rope_bf16(
                                                prefill.idx_q_bf16.as_ptr().cast_mut(),
                                                rope_ptr,
                                                pos_s,
                                                sm,
                                                count_i32(ds41::INDEX_N_HEADS),
                                                count_i32(ds41::INDEX_HEAD_DIM),
                                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                                0,
                                                s,
                                            )
                                        },
                                        "cp_prefill_indexer_rope_q",
                                    )?;
                                }
                                let mut off = 0usize;
                                while off < my_k {
                                    let sub = (my_k - off).min(idx_batch);
                                    check_cuda(
                                        unsafe {
                                            let pkv = &self.scratch.paged_kv[idx.kv_src_idx];
                                            ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
                                                prefill.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                                prefill
                                                    .idx_w_f32
                                                    .as_ptr()
                                                    .add(off * ds41::INDEX_N_HEADS),
                                                pkv.index_k_pool.as_ptr(),
                                                pkv.page_table.as_ptr(),
                                                pkv.max_pages_i32(),
                                                pos_s.add(off),
                                                slot_s.add(off),
                                                prefill.idx_score_scratch.as_ptr().cast_mut(),
                                                prefill.cand_block_scores.as_ptr().cast_mut(),
                                                cand_s.add(off * ds41::CANDIDATE_TOPK_BLOCKS),
                                                topk_s.add(off * topk_row),
                                                count_i32(sub),
                                                count_i32(ds41::SLIDING_WINDOW),
                                                count_i32(PREFILL_WIN_RING),
                                                count_i32(ds41::INDEX_TOPK),
                                                count_i32(idx.ratio),
                                                count_i32(
                                                    self.scratch.compress_max_lens[idx.kv_src_idx],
                                                ),
                                                count_i32(score_stride),
                                                count_i32(max_cand_blocks),
                                                count_i32(cand_block_stride),
                                                count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                                count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                                cand_mode,
                                                count_i32(ds41::INDEX_N_HEADS),
                                                count_i32(ds41::INDEX_HEAD_DIM),
                                                s,
                                            )
                                        },
                                        "cp_prefill_indexer_score_topk",
                                    )?;
                                    off += sub;
                                }
                            } else if layer.compress_ratio == 0 {
                                check_cuda(
                                    unsafe {
                                        ffi::ds_build_window_topk_idxs_ring(
                                            pos_s,
                                            topk_s,
                                            sm,
                                            count_i32(ds41::SLIDING_WINDOW),
                                            count_i32(PREFILL_WIN_RING),
                                            s,
                                        )
                                    },
                                    "cp_prefill_build_window_topk_idxs",
                                )?;
                            }
                            if l_min_win_pos > 0 {
                                check_cuda(
                                    unsafe {
                                        ffi::ds_mask_window_topk_before_pos(
                                            pos_s,
                                            topk_s,
                                            sm,
                                            count_i32(topk_row),
                                            count_i32(ds41::SLIDING_WINDOW),
                                            count_i32(l_min_win_pos),
                                            s,
                                        )
                                    },
                                    "cp_prefill_mask_window_topk_bounded",
                                )?;
                            }
                        }
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[4].record(&self.stream)?;
                        }
                        // Join `kv_allgather + win_kv_scatter` before WindowBlock D2H / `sparse_mla_attn` / `wo_b`.
                        self.ev_fork_shared.wait_on(&self.stream)?;
                        launch_aux_win_d2h_and_commit(&mut cp_aux_kv_pending)?;
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[5].record(&self.stream)?;
                        }
                        if is_dead {
                            continue;
                        }
                    }

                    // 6. 100% Local Full 64-Head Sparse MLA -> `wo_a` -> `wo_b` -> join `hc_attn_mixes` -> `hc_post_attn`.
                    if my_k > 0 {
                        let cp_wo_a_nv = layer.wo_a.nvfp4_for_m(my_k);
                        let cp_wo_a_nv_fused = cp_wo_a_nv.is_some() && my_k <= 2048;
                        check_cuda(
                            unsafe {
                                if cp_wo_a_nv_fused {
                                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bounded_nvfp4_paged(
                                        prefill.q_bf16_ptr(),
                                        prefill.prefill_win_kv.as_ptr(),
                                        comp_ptr,
                                        comp_pt_ptr,
                                        comp_max_pages,
                                        prefill.d_zero_slots.as_ptr(),
                                        layer.attn_sink.as_ptr(),
                                        topk_s,
                                        rope_ptr,
                                        pos_s,
                                        sm,
                                        count_i32(ds41::NUM_ATTENTION_HEADS),
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                                        count_i32(ds41::O_GROUPS),
                                        count_i32(PREFILL_WIN_RING),
                                        max_comp,
                                        topk_attn,
                                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                        count_i32(l_min_win_pos),
                                        s,
                                    )
                                } else if cp_wo_a_nv.is_some() {
                                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bounded_bf16_paged(
                                        prefill.q_bf16_ptr(),
                                        prefill.prefill_win_kv.as_ptr(),
                                        comp_ptr,
                                        comp_pt_ptr,
                                        comp_max_pages,
                                        prefill.d_zero_slots.as_ptr(),
                                        layer.attn_sink.as_ptr(),
                                        topk_s,
                                        rope_ptr,
                                        pos_s,
                                        prefill.q_bf16_ptr(),
                                        sm,
                                        count_i32(ds41::NUM_ATTENTION_HEADS),
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                                        count_i32(PREFILL_WIN_RING),
                                        max_comp,
                                        topk_attn,
                                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                        count_i32(l_min_win_pos),
                                        s,
                                    )
                                } else {
                                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged(
                                        prefill.q_bf16_ptr(),
                                        prefill.prefill_win_kv.as_ptr(),
                                        comp_ptr,
                                        comp_pt_ptr,
                                        comp_max_pages,
                                        prefill.d_zero_slots.as_ptr(),
                                        layer.attn_sink.as_ptr(),
                                        topk_s,
                                        rope_ptr,
                                        pos_s,
                                        sm,
                                        count_i32(ds41::NUM_ATTENTION_HEADS),
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                                        count_i32(ds41::O_GROUPS),
                                        count_i32(PREFILL_WIN_RING),
                                        max_comp,
                                        topk_attn,
                                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                        count_i32(l_min_win_pos),
                                        s,
                                    )
                                }
                            },
                            "cp_prefill_sparse_mla_attn_full",
                        )?;
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[6].record(&self.stream)?;
                        }
                        check_cuda(
                            unsafe {
                                if let Some(nv) = cp_wo_a_nv {
                                    if cp_wo_a_nv_fused {
                                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
                                            nv.weight.as_ptr(),
                                            nv.scale_swizzled.as_ptr(),
                                            prefill.o_lora.as_ptr().cast_mut(),
                                            sm,
                                            count_i32(ds41::O_GROUPS),
                                            count_i32(ds41::O_LORA_RANK),
                                            count_i32(group_in_dim),
                                            nv.alpha,
                                            s,
                                        )
                                    } else {
                                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                                            prefill.q_bf16_ptr(),
                                            nv.weight.as_ptr(),
                                            nv.scale_swizzled.as_ptr(),
                                            prefill.o_lora.as_ptr().cast_mut(),
                                            sm,
                                            count_i32(ds41::O_GROUPS),
                                            count_i32(ds41::O_LORA_RANK),
                                            count_i32(group_in_dim),
                                            nv.alpha,
                                            s,
                                        )
                                    }
                                } else {
                                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                                        layer.wo_a.weight.as_ptr(),
                                        layer.wo_a.scale_swizzled.as_ptr(),
                                        prefill.o_lora.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::O_GROUPS),
                                        count_i32(ds41::O_LORA_RANK),
                                        count_i32(group_in_dim),
                                        s,
                                    )
                                }
                            },
                            "cp_prefill_grouped_wo_a_full",
                        )?;
                        check_cuda(
                            unsafe {
                                if let Some(nv) = layer.wo_b.nvfp4_for_m(my_k) {
                                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                        prefill.o_lora.as_ptr(),
                                        nv.weight.as_ptr(),
                                        nv.scale_swizzled.as_ptr(),
                                        sub_out_local,
                                        sm,
                                        count_i32(layer.wo_b.n),
                                        count_i32(layer.wo_b.k),
                                        nv.alpha,
                                        s,
                                    )
                                } else {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                        prefill.o_lora.as_ptr(),
                                        layer.wo_b.weight.as_ptr(),
                                        layer.wo_b.scale_swizzled.as_ptr(),
                                        sub_out_local,
                                        sm,
                                        count_i32(layer.wo_b.n),
                                        count_i32(layer.wo_b.k),
                                        s,
                                    )
                                }
                            },
                            "cp_prefill_wo_b_full",
                        )?;
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[7].record(&self.stream)?;
                        }
                        if hc_attn_mixes_pending {
                            self.ev_join_attn.wait_on(&self.stream)?;
                        }
                        let cp_out_extra_shared = if layer.shared_w13.nvfp4_for_m(my_k).is_some() {
                            0
                        } else {
                            4
                        };
                        check_cuda(
                            unsafe {
                                ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                    sub_out_local,
                                    std::ptr::null_mut(),
                                    h_a_s,
                                    post_s,
                                    comb_s,
                                    h_b_strip,
                                    pm_b_strip,
                                    layer.ffn_norm.as_ptr(),
                                    h_norm_local,
                                    sm,
                                    0,
                                    0,
                                    cp_out_extra_shared,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "cp_prefill_hc_post_attn_pre_ffn_norm",
                        )?;
                    } else if let Some(pi) = prof_idx {
                        cp_prof_slices[pi].ev[6].record(&self.stream)?;
                        cp_prof_slices[pi].ev[7].record(&self.stream)?;
                    }
                    if let Some(pi) = prof_idx {
                        cp_prof_slices[pi].ev[8].record(&self.stream)?;
                    }

                    // 7. EP4 Routed MoE Overlapped with Full Local SharedExpert + `hc_ffn_mixes` on `aux_stream`
                    //    + 4-Slice Overlapped `W2 || Q8-RS` (`work_bf16 = null`, zero `sub_out` memset!).
                    let (row_bytes, prequant_nvfp4) = if prefill_nvf4 == 2 {
                        (2928usize, 1i32)
                    } else {
                        (5328usize, 0i32)
                    };
                    let moe_ag_buf = prefill.sub_out.as_ptr().cast_mut().cast::<u8>();
                    if my_k > 0 {
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_local,
                                    layer.gate_weight.as_ptr(),
                                    prefill.gate_logits.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::N_ROUTED_EXPERTS),
                                    d,
                                    s,
                                )
                            },
                            "cp_prefill_moe_gate_proj",
                        )?;
                        check_cuda(
                            unsafe {
                                ffi::ds_moe_gate_topk(
                                    prefill.gate_logits.as_ptr(),
                                    layer.gate_bias.as_ptr(),
                                    prefill.moe_weights.as_ptr().cast_mut(),
                                    prefill.moe_indices.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::N_ROUTED_EXPERTS),
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    ds41::ROUTED_SCALING_FACTOR,
                                    s,
                                )
                            },
                            "cp_prefill_moe_gate_topk",
                        )?;
                        if prequant_nvfp4 != 0 {
                            check_cuda(
                                unsafe {
                                    ffi::ds_moe_pack_bf16_to_nvfp4_routes(
                                        h_norm_local,
                                        prefill.moe_indices.as_ptr(),
                                        prefill.moe_weights.as_ptr(),
                                        moe_ag_buf.add(st.my_off * row_bytes),
                                        sm,
                                        d,
                                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                        s,
                                    )
                                },
                                "cp_prefill_moe_pack_nvfp4_routes",
                            )?;
                        } else {
                            check_cuda(
                                unsafe {
                                    ffi::ds_moe_pack_bf16_to_mxfp8_routes(
                                        h_norm_local,
                                        prefill.moe_indices.as_ptr(),
                                        prefill.moe_weights.as_ptr(),
                                        moe_ag_buf.add(st.my_off * row_bytes),
                                        sm,
                                        d,
                                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                        s,
                                    )
                                },
                                "cp_prefill_moe_pack_mxfp8_routes",
                            )?;
                        }
                    }

                    // Fork 3-stream overlap:
                    //   - `swap_stream`: P2P All-Gather of packed MXFP8/NVFP4 + routes (`prefill.sub_out`)
                    //   - `aux_stream`: FULL local `SharedExpert` (`ffn_gate` -> `h_norm_local`) + `hc_ffn_mixes`!
                    self.ev_fork_ffn.record(&self.stream)?;
                    self.ev_fork_ffn.wait_on(&self.swap_stream)?;
                    self.ev_fork_ffn.wait_on(&self.aux_stream)?;

                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allgather_var_bytes(
                                count_i32(rank),
                                std::ptr::null(),
                                moe_ag_buf,
                                st.rank_counts.as_ptr(),
                                count_i32(row_bytes),
                                swap,
                            )
                        },
                        "cp_prefill_moe_allgather_routes",
                    )?;
                    self.ev_fork_shared.record(&self.swap_stream)?;

                    if my_k > 0 {
                        check_cuda(
                            unsafe {
                                if let Some(nv) = layer.shared_w13.nvfp4_for_m(my_k) {
                                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                                        h_norm_local,
                                        nv.weight.as_ptr(),
                                        nv.scale_swizzled.as_ptr(),
                                        prefill.ffn_gate.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(layer.shared_w13.n),
                                        count_i32(layer.shared_w13.k),
                                        nv.alpha,
                                        aux,
                                    )
                                } else {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                        layer.shared_w13.weight.as_ptr(),
                                        layer.shared_w13.scale_swizzled.as_ptr(),
                                        prefill.ffn_gate.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(layer.shared_w13.n),
                                        count_i32(layer.shared_w13.k),
                                        aux,
                                    )
                                }
                            },
                            "cp_prefill_shared_w13_aux",
                        )?;
                        let cp_shared_w2_nv = layer.shared_w2.nvfp4_for_m(my_k);
                        check_cuda(
                            unsafe {
                                if cp_shared_w2_nv.is_some() {
                                    ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                                        prefill.ffn_gate.as_ptr(),
                                        sm,
                                        count_i32(layer.shared_w2.k),
                                        ds41::SWIGLU_LIMIT,
                                        aux,
                                    )
                                } else {
                                    ffi::ds_swiglu_stacked_mxfp8_aux(
                                        prefill.ffn_gate.as_ptr(),
                                        sm,
                                        count_i32(layer.shared_w2.k),
                                        ds41::SWIGLU_LIMIT,
                                        aux,
                                    )
                                }
                            },
                            "cp_prefill_shared_swiglu_aux",
                        )?;
                        check_cuda(
                            unsafe {
                                if let Some(nv) = cp_shared_w2_nv {
                                    ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                                        nv.weight.as_ptr(),
                                        nv.scale_swizzled.as_ptr(),
                                        h_norm_local,
                                        sm,
                                        count_i32(layer.shared_w2.n),
                                        count_i32(layer.shared_w2.k),
                                        nv.alpha,
                                        aux,
                                    )
                                } else {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                        layer.shared_w2.weight.as_ptr(),
                                        layer.shared_w2.scale_swizzled.as_ptr(),
                                        h_norm_local,
                                        sm,
                                        count_i32(layer.shared_w2.n),
                                        count_i32(layer.shared_w2.k),
                                        aux,
                                    )
                                }
                            },
                            "cp_prefill_shared_w2_aux",
                        )?;
                    }
                    self.ev_join_ffn.record(&self.aux_stream)?;
                    let need_hc_ffn_mixes =
                        my_k > 0 && (!is_last || (is_final && is_last_strip && rank == st.last_r));
                    if use_4slice_w2_rs && need_hc_ffn_mixes {
                        // Overlap `hc_ffn_mixes` on `aux_stream` behind `W13 + 4-slice W2 || Q8-RS`!
                        // Reads `h_b_strip`, writes `pm_a_s/post_s/comb_s` (100% disjoint from MoE!).
                        check_cuda(
                            unsafe {
                                ffi::ds_hc_mixes_sinkhorn_bf16(
                                    h_b_strip,
                                    layer.hc_ffn_fn.as_ptr(),
                                    layer.hc_ffn_scale.as_ptr(),
                                    layer.hc_ffn_base.as_ptr(),
                                    pm_a_s,
                                    post_s,
                                    comb_s,
                                    sm,
                                    d,
                                    hc,
                                    count_i32(ds41::HC_SINKHORN_ITERS),
                                    ds41::RMS_NORM_EPS,
                                    ds41::HC_EPS,
                                    aux,
                                )
                            },
                            "cp_prefill_hc_ffn_mixes_aux",
                        )?;
                        self.ev_join_attn.record(&self.aux_stream)?;
                    }

                    // Unpack gathered routes on `stream` once AG completes, join `SharedExpert`
                    // (releases `_transient_arena`'s `ffn_gate` before W13 zeros `q_or_shared`).
                    self.ev_fork_shared.wait_on(&self.stream)?;
                    if prequant_nvfp4 != 0 {
                        check_cuda(
                            unsafe {
                                ffi::ds_moe_unpack_nvfp4_routes(
                                    moe_ag_buf,
                                    prefill.moe_indices.as_ptr().cast_mut(),
                                    prefill.moe_weights.as_ptr().cast_mut(),
                                    count_i32(strip_k),
                                    d,
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    s,
                                )
                            },
                            "cp_prefill_moe_unpack_nvfp4_routes",
                        )?;
                    } else {
                        check_cuda(
                            unsafe {
                                ffi::ds_moe_unpack_mxfp8_routes(
                                    moe_ag_buf,
                                    prefill.moe_indices.as_ptr().cast_mut(),
                                    prefill.moe_weights.as_ptr().cast_mut(),
                                    count_i32(strip_k),
                                    d,
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    s,
                                )
                            },
                            "cp_prefill_moe_unpack_mxfp8_routes",
                        )?;
                    }
                    self.ev_join_ffn.wait_on(&self.stream)?;
                    if let Some(pi) = prof_idx {
                        cp_prof_slices[pi].ev[9].record(&self.stream)?;
                    }

                    // Carve `moe_act_ptr` (and disjoint `nvf4_routed_dst` for Wave 43B-3 tiled-signal
                    // `NVFP4 W2 || Ring-Tiled Q8-RS`) from the unused upper tail of `prefill.h_hc`
                    // (strictly disjoint from live `h_a[0..cp_total_my_k)`!).
                    let moe_act_need_bytes = (strip_k
                        * ds41::NUM_EXPERTS_PER_TOK
                        * (self.expert_layout.local_inter + self.expert_layout.local_inter / 32))
                        .next_multiple_of(256);
                    let local_routed_need_bytes =
                        (my_k * d_u * std::mem::size_of::<u16>()).next_multiple_of(256);
                    // SAFETY: host-side static lookup returning device control pointer owned by P2P subsystem.
                    let nvf4_w2_ctrl = unsafe { ffi::ds_p2p_get_w2_ctrl_ptr(count_i32(rank)) };
                    let use_nvf4_tiled_w2_rs = !use_4slice_w2_rs
                        && prefill_nvf4 != 0
                        && d_u == 5120
                        && self.dp_scratch.is_some()
                        && !nvf4_w2_ctrl.is_null()
                        && live_h_a_bytes + moe_act_need_bytes + local_routed_need_bytes
                            <= h_hc_bytes;
                    let tail_need_bytes = if use_4slice_w2_rs {
                        moe_act_need_bytes
                    } else if use_nvf4_tiled_w2_rs {
                        moe_act_need_bytes + local_routed_need_bytes
                    } else {
                        moe_act_need_bytes.max(local_routed_need_bytes)
                    };
                    ensure!(
                        live_h_a_bytes + tail_need_bytes <= h_hc_bytes,
                        "cp_prefill h_hc tail carve overflow: live={live_h_a_bytes} + tail={tail_need_bytes} > {h_hc_bytes}"
                    );
                    let moe_act_off = (h_hc_bytes - tail_need_bytes) & !255;
                    let moe_act_ptr = unsafe {
                        prefill
                            .h_hc
                            .as_ptr()
                            .cast_mut()
                            .cast::<u8>()
                            .add(moe_act_off)
                            .cast::<u16>()
                    };
                    let nvf4_routed_dst = if use_nvf4_tiled_w2_rs {
                        // SAFETY: `moe_act_off + moe_act_need_bytes + local_routed_need_bytes <= h_hc_bytes`
                        // and `moe_act_need_bytes` is 256B-aligned, strictly disjoint from `moe_act_ptr` and `h_a`.
                        unsafe {
                            prefill
                                .h_hc
                                .as_ptr()
                                .cast_mut()
                                .cast::<u8>()
                                .add(moe_act_off + moe_act_need_bytes)
                                .cast::<u16>()
                        }
                    } else {
                        moe_act_ptr
                    };
                    let partials = prefill.q_or_shared.as_ptr().cast_mut();
                    let topk_e = count_i32(ds41::NUM_EXPERTS_PER_TOK);

                    let local_routed_dst = if use_4slice_w2_rs {
                        // Track 39C: `prefill.sub_out` is 100% dead after `moe_unpack_mxfp8_routes`
                        // and strictly disjoint from `moe_act_ptr` (read by W2 slices 1..3 while RS
                        // slice 0 writes `local_routed_dst`) -> ZERO 40-80 MB `sub_out` memset!
                        check_cuda(
                            unsafe {
                                ffi::ds_moe_prefill_mxfp4_w13_prequant_mode(
                                    layer.expert_ptr_table.as_ptr(),
                                    prefill.moe_indices.as_ptr(),
                                    prefill.moe_weights.as_ptr(),
                                    moe_act_ptr,
                                    partials,
                                    count_i32(strip_k),
                                    topk_e,
                                    count_i32(layer.n_routed_experts),
                                    d,
                                    count_i32(self.expert_layout.local_inter),
                                    ds41::SWIGLU_LIMIT,
                                    0,
                                    0,
                                    s,
                                )
                            },
                            "cp_prefill_moe_w13_prequant",
                        )?;
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[10].record(&self.stream)?;
                        }
                        let dst = prefill.sub_out.as_ptr().cast_mut();
                        let dp = self
                            .dp_scratch
                            .as_ref()
                            .expect("dp_scratch checked Some for 4-slice W2||RS");
                        let slice_4: [(i32, i32); 4] = [(0, 10), (10, 10), (20, 10), (30, 10)];
                        let slice_2: [(i32, i32); 2] = [(0, 18), (18, 22)];
                        let slice_blks: &[(i32, i32)] =
                            if strip_k >= 1024 { &slice_4 } else { &slice_2 };
                        for (sl, &(blk_off, n_blks)) in slice_blks.iter().enumerate() {
                            let col_off = blk_off * 128;
                            let cols_slice = n_blks * 128;
                            check_cuda(
                                unsafe {
                                    ffi::ds_moe_prefill_mxfp4_w2_colslice_prequant(
                                        layer.expert_ptr_table.as_ptr(),
                                        moe_act_ptr,
                                        partials,
                                        count_i32(strip_k),
                                        topk_e,
                                        count_i32(layer.n_routed_experts),
                                        d,
                                        count_i32(self.expert_layout.local_inter),
                                        blk_off,
                                        n_blks,
                                        s,
                                    )
                                },
                                "cp_prefill_moe_w2_colslice",
                            )?;
                            dp.ev_w2_slice[sl].record(&self.stream)?;
                            dp.ev_w2_slice[sl].wait_on(&self.swap_stream)?;
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_reducescatter_var_colslice_add_f32_to_bf16(
                                        count_i32(rank),
                                        std::ptr::null_mut(),
                                        partials,
                                        dst,
                                        st.rank_counts.as_ptr(),
                                        d,
                                        col_off,
                                        cols_slice,
                                        swap,
                                    )
                                },
                                "cp_prefill_moe_reducescatter_colslice",
                            )?;
                        }
                        dp.ev_rs_done.record(&self.swap_stream)?;
                        dp.ev_rs_done.wait_on(&self.stream)?;
                        dst
                    } else if use_nvf4_tiled_w2_rs {
                        // Wave 43B-3: Overlapped 4/2-slice Tiled-Signal `NVFP4 W2 || Ring-Tiled Q8-RS`!
                        // `aux_stream` zeros `prefill.sub_out` behind `W13` and runs `hc_ffn_mixes`;
                        // single slice-major `NVFP4 W2` launch signals `w2_ctrl[24..]` per slice while
                        // `swap_stream` concurrently runs Ring-Tiled Q8-RS into disjoint `nvf4_routed_dst`!
                        self.ev_fork_attn.record(&self.stream)?;
                        self.ev_fork_attn.wait_on(&self.aux_stream)?;
                        check_cuda(
                            // SAFETY: `prefill.sub_out` is sized for `>= strip_k * d_u` BF16 elements on `aux`.
                            unsafe {
                                ffi::ds_cuda_memset_async(
                                    prefill.sub_out.as_ptr().cast_mut().cast(),
                                    0,
                                    strip_k * d_u * std::mem::size_of::<u16>(),
                                    aux,
                                )
                            },
                            "cp_prefill_zero_rs_work_bf16",
                        )?;
                        self.ev_join_ffn.record(&self.aux_stream)?;
                        if need_hc_ffn_mixes {
                            check_cuda(
                                // SAFETY: reads `h_b_strip`, writes `pm_a_s/post_s/comb_s` (disjoint from MoE).
                                unsafe {
                                    ffi::ds_hc_mixes_sinkhorn_bf16(
                                        h_b_strip,
                                        layer.hc_ffn_fn.as_ptr(),
                                        layer.hc_ffn_scale.as_ptr(),
                                        layer.hc_ffn_base.as_ptr(),
                                        pm_a_s,
                                        post_s,
                                        comb_s,
                                        sm,
                                        d,
                                        hc,
                                        count_i32(ds41::HC_SINKHORN_ITERS),
                                        ds41::RMS_NORM_EPS,
                                        ds41::HC_EPS,
                                        aux,
                                    )
                                },
                                "cp_prefill_hc_ffn_mixes_aux",
                            )?;
                            self.ev_join_attn.record(&self.aux_stream)?;
                        }
                        check_cuda(
                            // SAFETY: `moe_act_ptr` and `partials` are disjoint device slices sized for `strip_k`.
                            unsafe {
                                ffi::ds_moe_prefill_mxfp4_w13_prequant_mode(
                                    layer.expert_ptr_table.as_ptr(),
                                    prefill.moe_indices.as_ptr(),
                                    prefill.moe_weights.as_ptr(),
                                    moe_act_ptr,
                                    partials,
                                    count_i32(strip_k),
                                    topk_e,
                                    count_i32(layer.n_routed_experts),
                                    d,
                                    count_i32(self.expert_layout.local_inter),
                                    ds41::SWIGLU_LIMIT,
                                    prefill_nvf4,
                                    prequant_nvfp4,
                                    s,
                                )
                            },
                            "cp_prefill_moe_w13_prequant",
                        )?;
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[10].record(&self.stream)?;
                        }
                        let dp = self
                            .dp_scratch
                            .as_ref()
                            .expect("dp_scratch checked Some for tiled NVFP4 W2||RS");
                        dp.ev_w2_slice[0].record(&self.stream)?;
                        dp.ev_w2_slice[0].wait_on(&self.swap_stream)?;
                        self.ev_join_ffn.wait_on(&self.swap_stream)?;
                        let n_slices: i32 = if strip_k >= 1024 { 4 } else { 2 };
                        // SAFETY: host-side static lookup returning device `group_ws` pointer owned by MoE subsystem.
                        let group_ws = unsafe { ffi::ds_moe_get_group_ws_ptr() };
                        // SAFETY: pure host-side arithmetic returning exact `gridDim.y` for `w2_tiled_signal_prequant_mode`.
                        let signals_per_tile = unsafe {
                            ffi::ds_moe_w2_tiled_signals_per_tile_mode(
                                count_i32(strip_k),
                                topk_e,
                                count_i32(layer.n_routed_experts),
                                d,
                                count_i32(self.expert_layout.local_inter),
                                n_slices,
                                prefill_nvf4,
                            )
                        };
                        check_cuda(
                            // SAFETY: `nvf4_w2_ctrl` is non-null `local_ctrl[rank]`; `n_slices in {2, 4}` divides 5120.
                            unsafe {
                                ffi::ds_moe_prefill_mxfp4_w2_tiled_signal_prequant_mode(
                                    layer.expert_ptr_table.as_ptr(),
                                    moe_act_ptr,
                                    partials,
                                    nvf4_w2_ctrl,
                                    count_i32(strip_k),
                                    topk_e,
                                    count_i32(layer.n_routed_experts),
                                    d,
                                    count_i32(self.expert_layout.local_inter),
                                    n_slices,
                                    prefill_nvf4,
                                    s,
                                )
                            },
                            "cp_prefill_moe_w2_tiled_signal_nvf4",
                        )?;
                        check_cuda(
                            // SAFETY: `signals_per_tile` matches `w2_tiled_signal_prequant_mode` 100%;
                            // `nvf4_routed_dst` is strictly disjoint from `moe_act_ptr` and `prefill.sub_out`;
                            // `blks <= 16` CTAs preserves >= 172 SMs for W2 (deadlock-free).
                            unsafe {
                                ffi::ds_p2p_reducescatter_var_ring_tiled_add_f32_to_bf16(
                                    count_i32(rank),
                                    prefill.sub_out.as_ptr().cast_mut(),
                                    partials,
                                    nvf4_routed_dst,
                                    st.rank_counts.as_ptr(),
                                    group_ws,
                                    d,
                                    n_slices,
                                    signals_per_tile,
                                    0,
                                    swap,
                                )
                            },
                            "cp_prefill_moe_reducescatter_ring_tiled_nvf4",
                        )?;
                        dp.ev_rs_done.record(&self.swap_stream)?;
                        dp.ev_rs_done.wait_on(&self.stream)?;
                        nvf4_routed_dst
                    } else {
                        // Fallback for `SAGE_PREFILL_NVFP4_ACT != 0` (or non-DP): overlap `memset(sub_out)`
                        // + `hc_ffn_mixes` on `aux_stream` behind `W13 + W2`, then run full Q8 RS!
                        self.ev_fork_attn.record(&self.stream)?;
                        self.ev_fork_attn.wait_on(&self.aux_stream)?;
                        check_cuda(
                            unsafe {
                                ffi::ds_cuda_memset_async(
                                    prefill.sub_out.as_ptr().cast_mut().cast(),
                                    0,
                                    strip_k * d_u * std::mem::size_of::<u16>(),
                                    aux,
                                )
                            },
                            "cp_prefill_zero_rs_work_bf16",
                        )?;
                        self.ev_join_ffn.record(&self.aux_stream)?;
                        if need_hc_ffn_mixes {
                            check_cuda(
                                unsafe {
                                    ffi::ds_hc_mixes_sinkhorn_bf16(
                                        h_b_strip,
                                        layer.hc_ffn_fn.as_ptr(),
                                        layer.hc_ffn_scale.as_ptr(),
                                        layer.hc_ffn_base.as_ptr(),
                                        pm_a_s,
                                        post_s,
                                        comb_s,
                                        sm,
                                        d,
                                        hc,
                                        count_i32(ds41::HC_SINKHORN_ITERS),
                                        ds41::RMS_NORM_EPS,
                                        ds41::HC_EPS,
                                        aux,
                                    )
                                },
                                "cp_prefill_hc_ffn_mixes_aux",
                            )?;
                            self.ev_join_attn.record(&self.aux_stream)?;
                        }
                        check_cuda(
                            unsafe {
                                ffi::ds_moe_prefill_mxfp4_w13_prequant_mode(
                                    layer.expert_ptr_table.as_ptr(),
                                    prefill.moe_indices.as_ptr(),
                                    prefill.moe_weights.as_ptr(),
                                    moe_act_ptr,
                                    partials,
                                    count_i32(strip_k),
                                    topk_e,
                                    count_i32(layer.n_routed_experts),
                                    d,
                                    count_i32(self.expert_layout.local_inter),
                                    ds41::SWIGLU_LIMIT,
                                    prefill_nvf4,
                                    prequant_nvfp4,
                                    s,
                                )
                            },
                            "cp_prefill_moe_w13_prequant",
                        )?;
                        if let Some(pi) = prof_idx {
                            cp_prof_slices[pi].ev[10].record(&self.stream)?;
                        }
                        check_cuda(
                            unsafe {
                                ffi::ds_moe_prefill_mxfp4_w2_tiled_signal_prequant_mode(
                                    layer.expert_ptr_table.as_ptr(),
                                    moe_act_ptr,
                                    partials,
                                    std::ptr::null_mut(),
                                    count_i32(strip_k),
                                    topk_e,
                                    count_i32(layer.n_routed_experts),
                                    d,
                                    count_i32(self.expert_layout.local_inter),
                                    1,
                                    prefill_nvf4,
                                    s,
                                )
                            },
                            "cp_prefill_moe_w2_prequant",
                        )?;
                        self.ev_join_ffn.wait_on(&self.stream)?;
                        let dst = moe_act_ptr;
                        check_cuda(
                            unsafe {
                                ffi::ds_p2p_reducescatter_var_q8_bf16_zero_f32(
                                    count_i32(rank),
                                    prefill.sub_out.as_ptr().cast_mut(),
                                    partials,
                                    dst,
                                    st.rank_counts.as_ptr(),
                                    d,
                                    0,
                                    s,
                                )
                            },
                            "cp_prefill_moe_reducescatter_q8",
                        )?;
                        dst
                    };
                    if let Some(pi) = prof_idx {
                        cp_prof_slices[pi].ev[11].record(&self.stream)?;
                    }

                    if my_k > 0 {
                        check_cuda(
                            unsafe {
                                ffi::ds_bf16_add_inplace(
                                    local_routed_dst,
                                    h_norm_local,
                                    count_i32(my_k * d_u),
                                    s,
                                )
                            },
                            "cp_prefill_add_local_shared",
                        )?;
                    }
                    if need_hc_ffn_mixes {
                        self.ev_join_attn.wait_on(&self.stream)?;
                    }

                    if is_last {
                        if is_final && is_last_strip {
                            if rank == st.last_r {
                                let last_local = my_k - 1;
                                check_cuda(
                                    unsafe {
                                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                            local_routed_dst.add(last_local * d_u),
                                            std::ptr::null_mut(),
                                            h_b_strip.add(last_local * hc_u * d_u),
                                            post_s.add(last_local * hc_u),
                                            comb_s.add(last_local * hc_u * hc_u),
                                            h_a_s.add(last_local * hc_u * d_u),
                                            pm_a_s.add(last_local * hc_u),
                                            self.final_norm.as_ptr(),
                                            prefill.h_norm.as_ptr().cast_mut(),
                                            1,
                                            0,
                                            0,
                                            0,
                                            ds41::RMS_NORM_EPS,
                                            s,
                                        )
                                    },
                                    "cp_prefill_hc_post_ffn_final_norm_last",
                                )?;
                            }
                            let mut bcast_rc = [0i32; 16];
                            bcast_rc[st.last_r] = 1;
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_allgather_var_bytes(
                                        count_i32(rank),
                                        std::ptr::null(),
                                        prefill.h_norm.as_ptr().cast_mut().cast(),
                                        bcast_rc.as_ptr(),
                                        count_i32(d_u * std::mem::size_of::<u16>()),
                                        s,
                                    )
                                },
                                "cp_prefill_final_norm_bcast",
                            )?;
                        }
                    } else if my_k > 0 {
                        check_cuda(
                            unsafe {
                                ffi::ds_hc_post_bf16(
                                    local_routed_dst,
                                    h_b_strip,
                                    post_s,
                                    comb_s,
                                    h_a_s,
                                    sm,
                                    d,
                                    hc,
                                    s,
                                )
                            },
                            "cp_prefill_hc_post_ffn",
                        )?;
                    }
                    if let Some(pi) = prof_idx {
                        cp_prof_slices[pi].ev[12].record(&self.stream)?;
                    }
                }

                if is_dead_l20 || is_dead_l39 {
                    break;
                }
            }

            if let Some((_, ref ev_loop_end, _, _)) = cp_prof_chunk_evs {
                ev_loop_end.record(&self.stream)?;
            }
            if cp_aux_kv_pending {
                self.ev_join_kv.wait_on(&self.stream)?;
            }
            if let Some((_, _, ref ev_dec_start, _)) = cp_prof_chunk_evs {
                ev_dec_start.record(&self.stream)?;
            }
            let will_run_tp_dec =
                !cp_decoder && yoco.active_layers > ENC_SWA_LAYERS && yoco.dec_k > 0;
            if cp_used_coalesced_win_d2h && will_run_tp_dec {
                // Wave 43C-2: All L0..L20 WindowBlock D2Hs into `stage` are already enqueued on `aux_stream`
                // and `window_kv` is never touched by GPU during L21..L39 + DSpark-5. Record an event so CPU
                // can run the rayon transpose concurrently while GPU executes L21..L39 + DSpark-5!
                let ev_d2h = CudaEvent::new()?;
                ev_d2h.record(&self.aux_stream)?;
                cp_win_d2h_done_ev = Some(ev_d2h);
            }

            // YOCO L20 -> L21 Handoff when `0 < yoco.dec_k < 512` (standard 144-token YOCO tail):
            // 4 tiny overlap-sliced All-Gathers into `[yoco.dec_off .. yoco.dec_off + yoco.dec_k)`,
            // then run L21..=39 through the existing replicated TP4 decoder path!
            if !cp_decoder && yoco.active_layers > ENC_SWA_LAYERS && yoco.dec_k > 0 {
                let dec_s = yoco.dec_off;
                let dec_e = yoco.dec_off + yoco.dec_k;
                for st in &cp_strips {
                    let ov_s = st.strip_start.max(dec_s);
                    let ov_e = (st.strip_start + st.strip_k).min(dec_e);
                    if ov_s >= ov_e {
                        continue;
                    }
                    let mut ov_rc = [0i32; 16];
                    let mut my_ov_cnt = 0usize;
                    let mut my_src_compact = 0usize;
                    for r in 0..ep_n {
                        let rs = st.bounds[r].max(ov_s);
                        let re = st.bounds[r + 1].min(ov_e);
                        let oc = re.saturating_sub(rs);
                        ov_rc[r] = count_i32(oc);
                        if r == rank {
                            my_ov_cnt = oc;
                            if oc > 0 {
                                my_src_compact = st.my_compact_off + (rs - st.bounds[rank]);
                            }
                        }
                    }
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allgather_var_bytes(
                                count_i32(rank),
                                if my_ov_cnt > 0 {
                                    h_a.add(my_src_compact * hc_u * d_u).cast()
                                } else {
                                    std::ptr::null()
                                },
                                h_a.add(ov_s * hc_u * d_u).cast(),
                                ov_rc.as_ptr(),
                                count_i32(hc_u * d_u * std::mem::size_of::<u16>()),
                                s,
                            )
                        },
                        "cp_prefill_yoco_ag_h_a",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allgather_var_bytes(
                                count_i32(rank),
                                if my_ov_cnt > 0 {
                                    pm_a.add(my_src_compact * hc_u).cast()
                                } else {
                                    std::ptr::null()
                                },
                                pm_a.add(ov_s * hc_u).cast(),
                                ov_rc.as_ptr(),
                                count_i32(hc_u * std::mem::size_of::<f32>()),
                                s,
                            )
                        },
                        "cp_prefill_yoco_ag_pm_a",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allgather_var_bytes(
                                count_i32(rank),
                                if my_ov_cnt > 0 {
                                    prefill
                                        .cand_blocks
                                        .as_ptr()
                                        .add(my_src_compact * ds41::CANDIDATE_TOPK_BLOCKS)
                                        .cast()
                                } else {
                                    std::ptr::null()
                                },
                                prefill
                                    .cand_blocks
                                    .as_ptr()
                                    .cast_mut()
                                    .add(ov_s * ds41::CANDIDATE_TOPK_BLOCKS)
                                    .cast(),
                                ov_rc.as_ptr(),
                                count_i32(ds41::CANDIDATE_TOPK_BLOCKS * std::mem::size_of::<i32>()),
                                s,
                            )
                        },
                        "cp_prefill_yoco_ag_cand_blocks",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allgather_var_bytes(
                                count_i32(rank),
                                if my_ov_cnt > 0 {
                                    prefill
                                        .d_active_topk_idxs
                                        .as_ptr()
                                        .add(my_src_compact * topk_row)
                                        .cast()
                                } else {
                                    std::ptr::null()
                                },
                                prefill
                                    .d_active_topk_idxs
                                    .as_ptr()
                                    .cast_mut()
                                    .add(ov_s * topk_row)
                                    .cast(),
                                ov_rc.as_ptr(),
                                count_i32(topk_row * std::mem::size_of::<i32>()),
                                s,
                            )
                        },
                        "cp_prefill_yoco_ag_topk",
                    )?;
                }
                tp_layer_start = ENC_SWA_LAYERS;
            } else {
                tp_layer_start = yoco.active_layers;
            }
        }

        for lid in tp_layer_start..yoco.active_layers {
            let layer = &self.layers[lid];
            let is_last = lid + 1 == n_layers;
            let is_dec = lid >= ENC_SWA_LAYERS;
            let l_off = if is_dec { yoco.dec_off } else { 0 };
            let l_k = if is_dec { yoco.dec_k } else { k };
            let l_m = count_i32(l_k);
            let l_start_pos = start_pos + l_off;
            let l_min_win_pos = if is_dec {
                if yoco.dec_off > 0 {
                    l_start_pos.max(dec_min_win_pos)
                } else {
                    dec_min_win_pos
                }
            } else {
                enc_min_win_pos
            };
            // SAFETY: `l_off <= k <= prefill.max_m` keeps every offset strictly inside allocated slabs.
            let h_a_l = unsafe { h_a.add(l_off * hc_u * d_u) };
            let h_alt_l = unsafe { h_b.add(l_off * hc_u * d_u) };
            let pm_a_l = unsafe { pm_a.add(l_off * hc_u) };
            let pm_alt_l = unsafe { pm_b.add(l_off * hc_u) };
            let pos_l = unsafe { in_bank.d_pos_ids.as_ptr().add(l_off) };
            let slot_l = unsafe { in_bank.d_seq_slots.as_ptr().add(l_off) };
            let cand_l = unsafe {
                prefill
                    .cand_blocks
                    .as_ptr()
                    .cast_mut()
                    .add(l_off * ds41::CANDIDATE_TOPK_BLOCKS)
            };
            let rope_ptr = if layer.compress_ratio == 0 {
                self.rope_cos_sin_sw.as_ptr()
            } else {
                self.rope_cos_sin.as_ptr()
            };

            // Layer 0: replicated embed + vision image injection + h_hc init across all ranks.
            if lid == 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            pm_a.cast(),
                            prefill.d_init_pre.as_ptr().cast(),
                            k * hc_u * 4,
                            s,
                        )
                    },
                    "tp_prefill_init_pre_mix",
                )?;
                if let Some(ref embed) = self.embed_weight {
                    check_cuda(
                        unsafe {
                            ffi::ds_embed_expand_hc_bf16(
                                in_bank.d_token_ids.as_ptr(),
                                embed.as_ptr(),
                                h_a,
                                m,
                                d,
                                hc,
                                s,
                            )
                        },
                        "tp_prefill_embed_expand_hc",
                    )?;
                }
                if !encoded_images.is_empty()
                    && let Some(ref vis) = self.vision
                {
                    unsafe {
                        vis.inject_into_chunk(encoded_images, start_pos, k, h_a, &self.stream)?;
                    }
                }
            }

            // Replicated Engram at Layers 1 & 14 reading Rank 0's portable pinned staging.
            if let Some(ref eng) = layer.engram {
                wait_engram(eng.layer_hash_idx);
                let eng_base = addr_ptr::<u16>(engram_ptrs[eng.layer_hash_idx]);
                let mut so = 0usize;
                while so < k {
                    let sub_m = (k - so).min(strip_m);
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                eng_base.add(so * eng_row),
                                eng.wkv.weight.as_ptr(),
                                eng.wkv.scale_swizzled.as_ptr(),
                                prefill.engram_kv_proj.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(eng.wkv.n),
                                count_i32(eng.wkv.k),
                                s,
                            )
                        },
                        "tp_prefill_engram_wkv",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_engram_gate_bf16(
                                h_a.add(so * hc_u * d_u),
                                prefill.engram_kv_proj.as_ptr(),
                                eng.q_weight.as_ptr(),
                                eng.k_weight.as_ptr(),
                                count_i32(sub_m),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_engram_gate",
                    )?;
                    so += sub_m;
                }
            }

            // Owner-only DSpark hidden extraction on L37..=L39 (`dspark_main_hidden` aliases dead `cand_blocks`).
            if need_dspark_seed && (37..=39).contains(&lid) {
                debug_assert!(
                    layer.indexer.is_none(),
                    "L37..L39 must not read cand_blocks"
                );
                let dsp_rel_off = l_k - dspark_tail_m;
                check_cuda(
                    unsafe {
                        ffi::ds_extract_hc_mean_bf16(
                            h_a_l.add(dsp_rel_off * hc_u * d_u),
                            prefill.dspark_main_hidden_ptr(),
                            count_i32(lid - 37),
                            3,
                            count_i32(dspark_tail_m),
                            d,
                            hc,
                            s,
                        )
                    },
                    "tp_prefill_dspark_extract_hc_mean",
                )?;
            }

            // Stage prior valid sliding window from `window_kv[lid][kv_slot]` into rolling `prefill_win_kv`.
            let win_slot_off = (lid * max_b + kv_slot) * win_ring_bytes;
            let win_slot_ptr =
                unsafe { self.scratch.window_kv.as_ptr().cast_mut().add(win_slot_off) };
            let copy_prev = l_start_pos
                .saturating_sub(l_min_win_pos)
                .min(ds41::SLIDING_WINDOW);
            if copy_prev > 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_prepare_mxfp8(
                            win_slot_ptr,
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(l_start_pos),
                            count_i32(copy_prev),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(PREFILL_WIN_RING),
                            s,
                        )
                    },
                    "tp_prefill_win_kv_prepare",
                )?;
            }

            // Wave 27A Dead-L20 Skip: on non-terminal encoder-only chunks, Layer 20 ONLY needs
            // `window_kv[20]` + `paged_kv[3]` (+ owner WindowBlock D2H), then `break` immediately!
            let is_dead_l20 = encoder_only_chunk && lid == ENC_SWA_LAYERS - 1;
            let is_dead_l39 = is_last && !is_final && layer.compressor.is_none();
            if is_dead_l20 || is_dead_l39 {
                let mut so = 0usize;
                while so < l_k {
                    let sub_m = (l_k - so).min(strip_m);
                    let sm = count_i32(sub_m);
                    let h_a_s = unsafe { h_a_l.add(so * hc_u * d_u) };
                    let pm_a_s = unsafe { pm_a_l.add(so * hc_u) };
                    let h_norm_s = unsafe { prefill.h_norm.as_ptr().cast_mut().add(so * d_u) };
                    let pos_strip = unsafe { pos_l.add(so) };
                    let slot_s = unsafe { slot_l.add(so) };

                    let tp_tail_wq_a_kv_nv = layer.wq_a_kv.nvfp4_for_m(sub_m);
                    check_cuda(
                        unsafe {
                            if tp_tail_wq_a_kv_nv.is_some() {
                                ffi::ds_hc_pre_rmsnorm_bf16(
                                    h_a_s,
                                    pm_a_s,
                                    layer.attn_norm.as_ptr(),
                                    h_norm_s,
                                    sm,
                                    d,
                                    hc,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            } else {
                                ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                    h_a_s,
                                    pm_a_s,
                                    layer.attn_norm.as_ptr(),
                                    h_norm_s,
                                    sm,
                                    d,
                                    hc,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            }
                        },
                        "tp_prefill_tail_pre_attn_norm",
                    )?;
                    check_cuda(
                        unsafe {
                            if let Some(nv) = tp_tail_wq_a_kv_nv {
                                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                    h_norm_s,
                                    nv.weight.as_ptr(),
                                    nv.scale_swizzled.as_ptr(),
                                    prefill.qr.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(layer.wq_a_kv.n),
                                    count_i32(layer.wq_a_kv.k),
                                    nv.alpha,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                    layer.wq_a_kv.weight.as_ptr(),
                                    layer.wq_a_kv.scale_swizzled.as_ptr(),
                                    prefill.qr.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(layer.wq_a_kv.n),
                                    count_i32(layer.wq_a_kv.k),
                                    s,
                                )
                            }
                        },
                        "tp_prefill_tail_wq_a_kv",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                                prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                pos_strip,
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(PREFILL_WIN_RING),
                                sm,
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_tail_kv_scatter",
                    )?;
                    if let (Some(idx), Some(comp)) =
                        (layer.indexer.as_ref(), layer.compressor.as_ref())
                    {
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s,
                                    comp.wkv.as_ptr(),
                                    prefill.comp_kv_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    d,
                                    s,
                                )
                            },
                            "tp_prefill_tail_comp_wkv",
                        )?;
                        let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                            check_cuda(
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        h_norm_s,
                                        wg.as_ptr(),
                                        prefill.comp_sc_f32.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::HEAD_DIM),
                                        d,
                                        s,
                                    )
                                },
                                "tp_prefill_tail_comp_wgate",
                            )?;
                            (
                                prefill.comp_sc_f32.as_ptr(),
                                self.scratch.comp_kv_state[comp.kv_src_idx]
                                    .as_ptr()
                                    .cast_mut(),
                                self.scratch.comp_sc_state[comp.kv_src_idx]
                                    .as_ptr()
                                    .cast_mut(),
                            )
                        } else {
                            (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        check_cuda(
                            unsafe {
                                ffi::ds_compressor_pool_norm_bf16(
                                    prefill.comp_kv_f32.as_ptr(),
                                    sc_ptr,
                                    comp.norm.as_ptr(),
                                    kv_st_ptr,
                                    sc_st_ptr,
                                    pos_strip,
                                    slot_s,
                                    prefill.comp_latent.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(comp.ratio),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "tp_prefill_tail_comp_pool_norm",
                        )?;
                        let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                        let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    prefill.comp_latent.as_ptr(),
                                    wk.as_ptr(),
                                    prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::HEAD_DIM),
                                    s,
                                )
                            },
                            "tp_prefill_tail_indexer_wk",
                        )?;
                        check_cuda(
                            unsafe {
                                let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                                ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                                    prefill.idx_k_raw_f32.as_ptr(),
                                    kn.as_ptr(),
                                    prefill.comp_latent.as_ptr(),
                                    rope_ptr,
                                    pos_strip,
                                    slot_s,
                                    pkv.index_k_pool.as_ptr().cast_mut(),
                                    pkv.compress_kv_pool.as_ptr().cast_mut(),
                                    pkv.page_table.as_ptr(),
                                    pkv.max_pages_i32(),
                                    count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                    sm,
                                    count_i32(comp.ratio),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "tp_prefill_tail_indexer_append_k",
                        )?;
                    }
                    // Owner-only WindowBlock D2H capture for Layer 20 (`lid < enc_layers`).
                    if !win_bounce_win_ptr.is_null() && lid < enc_layers {
                        let strip_start = l_start_pos + so;
                        let strip_end = strip_start + sub_m;
                        for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                            let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                            if b_end > strip_start && b_end <= strip_end {
                                let ring_blk_off =
                                    ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * WIN_KV_BYTES;
                                let dst_off = bounce_slot * win_blk_bytes + lid * blk_bytes;
                                check_cuda(
                                    unsafe {
                                        ffi::ds_cuda_memcpy_d2h(
                                            win_bounce_win_ptr.add(dst_off).cast(),
                                            prefill
                                                .prefill_win_kv
                                                .as_ptr()
                                                .add(ring_blk_off)
                                                .cast(),
                                            blk_bytes,
                                            s,
                                        )
                                    },
                                    "tp_prefill_tail_blk_save_win_kv",
                                )?;
                            }
                        }
                    }
                    so += sub_m;
                }
                if need_win_commit {
                    check_cuda(
                        unsafe {
                            ffi::ds_prefill_window_kv_commit_mxfp8(
                                prefill.prefill_win_kv.as_ptr(),
                                win_slot_ptr,
                                count_i32(l_start_pos),
                                l_m,
                                count_i32(PREFILL_WIN_RING),
                                count_i32(WINDOW_RING_CAP),
                                s,
                            )
                        },
                        "tp_prefill_tail_win_kv_commit",
                    )?;
                }
                break;
            }

            // Active KV source pointers for Sparse MLA (bound to `kv_slot` on every rank).
            let (comp_ptr, comp_pt_ptr, comp_max_pages, max_comp, topk) =
                if let Some(src) = layer.kv_src_idx {
                    let clen = self.scratch.compress_max_lens[src];
                    let pkv = &self.scratch.paged_kv[src];
                    (
                        pkv.compress_kv_pool.as_ptr(),
                        pkv.slot_page_table_ptr(kv_slot),
                        pkv.max_pages_i32(),
                        count_i32(clen),
                        count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                    )
                } else {
                    (
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        0,
                        count_i32(ds41::SLIDING_WINDOW),
                    )
                };

            let mut aux_d2h_pending = false;
            let mut so = 0usize;
            while so < l_k {
                let sub_m = (l_k - so).min(strip_m);
                let sm = count_i32(sub_m);
                let h_a_s = unsafe { h_a_l.add(so * hc_u * d_u) };
                let h_b_strip = unsafe { h_alt_l.add(so * hc_u * d_u) };
                let h_norm_s = unsafe { prefill.h_norm.as_ptr().cast_mut().add(so * d_u) };
                let sub_out_s = unsafe { prefill.sub_out.as_ptr().cast_mut().add(so * d_u) };
                if aux_d2h_pending {
                    self.ev_join_kv.wait_on(&self.stream)?;
                    aux_d2h_pending = false;
                }
                let pm_a_s = unsafe { pm_a_l.add(so * hc_u) };
                let pm_b_strip = unsafe { pm_alt_l.add(so * hc_u) };
                let post_s = unsafe { prefill.post_mix.as_ptr().cast_mut().add(so * hc_u) };
                let comb_s = unsafe { prefill.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u) };
                let pos_strip = unsafe { pos_l.add(so) };
                let slot_s = unsafe { slot_l.add(so) };
                let topk_s = unsafe {
                    prefill
                        .d_active_topk_idxs
                        .as_ptr()
                        .cast_mut()
                        .add((l_off + so) * topk_row)
                };
                let cand_s = unsafe { cand_l.add(so * ds41::CANDIDATE_TOPK_BLOCKS) };

                // 1. Pre-attn norm + wq_a_kv + kv_scatter + compressor + indexer_append_k (into `kv_slot`).
                let tp_wq_a_kv_nv = layer.wq_a_kv.nvfp4_for_m(sub_m);
                check_cuda(
                    unsafe {
                        if tp_wq_a_kv_nv.is_some() {
                            ffi::ds_hc_pre_rmsnorm_bf16(
                                h_a_s,
                                pm_a_s,
                                layer.attn_norm.as_ptr(),
                                h_norm_s,
                                sm,
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        } else {
                            ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                h_a_s,
                                pm_a_s,
                                layer.attn_norm.as_ptr(),
                                h_norm_s,
                                sm,
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        }
                    },
                    "tp_prefill_hc_pre_attn_norm",
                )?;
                check_cuda(
                    unsafe {
                        if let Some(nv) = tp_wq_a_kv_nv {
                            ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                h_norm_s,
                                nv.weight.as_ptr(),
                                nv.scale_swizzled.as_ptr(),
                                prefill.qr.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_a_kv.n),
                                count_i32(layer.wq_a_kv.k),
                                nv.alpha,
                                s,
                            )
                        } else {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                layer.wq_a_kv.weight.as_ptr(),
                                layer.wq_a_kv.scale_swizzled.as_ptr(),
                                prefill.qr.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_a_kv.n),
                                count_i32(layer.wq_a_kv.k),
                                s,
                            )
                        }
                    },
                    "tp_prefill_wq_a_kv",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                            prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                            qr_kv_stride,
                            layer.kv_norm.as_ptr(),
                            rope_ptr,
                            pos_strip,
                            prefill.d_zero_slots.as_ptr(),
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(PREFILL_WIN_RING),
                            sm,
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_prefill_kv_scatter",
                )?;
                if let (Some(idx), Some(comp)) = (layer.indexer.as_ref(), layer.compressor.as_ref())
                {
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_s,
                                comp.wkv.as_ptr(),
                                prefill.comp_kv_f32.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::HEAD_DIM),
                                d,
                                s,
                            )
                        },
                        "tp_prefill_comp_wkv",
                    )?;
                    let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s,
                                    wg.as_ptr(),
                                    prefill.comp_sc_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    d,
                                    s,
                                )
                            },
                            "tp_prefill_comp_wgate",
                        )?;
                        (
                            prefill.comp_sc_f32.as_ptr(),
                            self.scratch.comp_kv_state[comp.kv_src_idx]
                                .as_ptr()
                                .cast_mut(),
                            self.scratch.comp_sc_state[comp.kv_src_idx]
                                .as_ptr()
                                .cast_mut(),
                        )
                    } else {
                        (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    check_cuda(
                        unsafe {
                            ffi::ds_compressor_pool_norm_bf16(
                                prefill.comp_kv_f32.as_ptr(),
                                sc_ptr,
                                comp.norm.as_ptr(),
                                kv_st_ptr,
                                sc_st_ptr,
                                pos_strip,
                                slot_s,
                                prefill.comp_latent.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::HEAD_DIM),
                                count_i32(comp.ratio),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_comp_pool_norm",
                    )?;
                    let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                    let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                prefill.comp_latent.as_ptr(),
                                wk.as_ptr(),
                                prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::HEAD_DIM),
                                s,
                            )
                        },
                        "tp_prefill_indexer_wk",
                    )?;
                    check_cuda(
                        unsafe {
                            let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                            ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                                prefill.idx_k_raw_f32.as_ptr(),
                                kn.as_ptr(),
                                prefill.comp_latent.as_ptr(),
                                rope_ptr,
                                pos_strip,
                                slot_s,
                                pkv.index_k_pool.as_ptr().cast_mut(),
                                pkv.compress_kv_pool.as_ptr().cast_mut(),
                                pkv.page_table.as_ptr(),
                                pkv.max_pages_i32(),
                                count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                sm,
                                count_i32(comp.ratio),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_indexer_append_k",
                    )?;
                }

                // 2. Token-Split TP=N Lightning Indexer on indexer layers (2, 8, 14, 20, 24, 28, 32, 36).
                if let Some(ref idx) = layer.indexer {
                    let mut rank_tok_counts = [0i32; 16];
                    for r in 0..ep_n {
                        let r0 = (sub_m * r) / ep_n;
                        let r1 = (sub_m * (r + 1)) / ep_n;
                        rank_tok_counts[r] = count_i32(r1 - r0);
                    }
                    let my_t_start = (sub_m * rank) / ep_n;
                    let my_t_end = (sub_m * (rank + 1)) / ep_n;
                    let my_t_cnt = my_t_end - my_t_start;

                    if my_t_cnt > 0 {
                        let tm = count_i32(my_t_cnt);
                        let cand_mode = match lid {
                            ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                            layer_id if layer_id > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                            _ => 0,
                        };
                        let max_cand_blocks = self
                            .scratch
                            .max_seq_len
                            .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
                        let max_pos_in_slice = l_start_pos + so + my_t_end.saturating_sub(1);
                        let (score_stride, cand_block_stride, idx_batch) =
                            prefill_indexer_compact_plan(
                                max_pos_in_slice,
                                my_t_cnt,
                                idx.ratio,
                                self.scratch.compress_max_lens[idx.kv_src_idx],
                                cand_mode,
                                prefill.idx_score_scratch.len(),
                                prefill.cand_block_scores.len(),
                            );
                        let skip_idx_proj =
                            idx_short_ctx_fast_env_enabled() && score_stride <= ds41::INDEX_TOPK;
                        if !skip_idx_proj {
                            check_cuda(
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        h_norm_s.add(my_t_start * d_u),
                                        idx.weights_proj.as_ptr(),
                                        prefill.idx_w_f32.as_ptr().cast_mut(),
                                        tm,
                                        count_i32(ds41::INDEX_N_HEADS),
                                        d,
                                        s,
                                    )
                                },
                                "tp_prefill_indexer_weights_proj",
                            )?;
                            check_cuda(
                                unsafe {
                                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                        prefill
                                            .qr
                                            .as_ptr()
                                            .add(my_t_start * (ds41::Q_LORA_RANK + ds41::HEAD_DIM)),
                                        qr_kv_stride,
                                        layer.q_norm.as_ptr(),
                                        idx.wq_b.weight.as_ptr(),
                                        idx.wq_b.scale_swizzled.as_ptr(),
                                        prefill.idx_q_bf16.as_ptr().cast_mut(),
                                        tm,
                                        count_i32(idx.wq_b.n),
                                        count_i32(idx.wq_b.k),
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "tp_prefill_indexer_wq_b",
                            )?;
                            check_cuda(
                                unsafe {
                                    ffi::ds_rope_bf16(
                                        prefill.idx_q_bf16.as_ptr().cast_mut(),
                                        rope_ptr,
                                        pos_strip.add(my_t_start),
                                        tm,
                                        count_i32(ds41::INDEX_N_HEADS),
                                        count_i32(ds41::INDEX_HEAD_DIM),
                                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                                        0,
                                        s,
                                    )
                                },
                                "tp_prefill_indexer_rope_q",
                            )?;
                        }
                        let mut off = 0usize;
                        while off < my_t_cnt {
                            let sub = (my_t_cnt - off).min(idx_batch);
                            check_cuda(
                                unsafe {
                                    let pkv = &self.scratch.paged_kv[idx.kv_src_idx];
                                    ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
                                        prefill.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                        prefill.idx_w_f32.as_ptr().add(off * ds41::INDEX_N_HEADS),
                                        pkv.index_k_pool.as_ptr(),
                                        pkv.page_table.as_ptr(),
                                        pkv.max_pages_i32(),
                                        pos_strip.add(my_t_start + off),
                                        slot_s.add(my_t_start + off),
                                        prefill.idx_score_scratch.as_ptr().cast_mut(),
                                        prefill.cand_block_scores.as_ptr().cast_mut(),
                                        cand_s
                                            .add((my_t_start + off) * ds41::CANDIDATE_TOPK_BLOCKS),
                                        topk_s.add((my_t_start + off) * topk_row),
                                        count_i32(sub),
                                        count_i32(ds41::SLIDING_WINDOW),
                                        count_i32(PREFILL_WIN_RING),
                                        count_i32(ds41::INDEX_TOPK),
                                        count_i32(idx.ratio),
                                        count_i32(self.scratch.compress_max_lens[idx.kv_src_idx]),
                                        count_i32(score_stride),
                                        count_i32(max_cand_blocks),
                                        count_i32(cand_block_stride),
                                        count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                        count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                        cand_mode,
                                        count_i32(ds41::INDEX_N_HEADS),
                                        count_i32(ds41::INDEX_HEAD_DIM),
                                        s,
                                    )
                                },
                                "tp_prefill_indexer_score_topk",
                            )?;
                            off += sub;
                        }
                    }

                    // In-place P2P All-Gather of `[sub_m, 640]` `i32` (`2560 B/row`) across all ranks.
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allgather_var_bytes(
                                count_i32(rank),
                                if my_t_cnt > 0 {
                                    topk_s.add(my_t_start * topk_row).cast()
                                } else {
                                    std::ptr::null()
                                },
                                topk_s.cast(),
                                rank_tok_counts.as_ptr(),
                                count_i32(topk_row * std::mem::size_of::<i32>()),
                                s,
                            )
                        },
                        "tp_prefill_allgather_topk",
                    )?;

                    // On Layer 20 when decoder layers run (`!encoder_only_chunk`), gather only the
                    // trailing `[yoco.dec_off .. yoco.dec_off + yoco.dec_k)` rows of `cand_blocks`
                    // (chunked to <= 2048 rows/call so per-rank payload stays <= 8 MiB even at EP=2).
                    if lid == ds41::CANDIDATE_SOURCE_LAYER_ID
                        && !encoder_only_chunk
                        && yoco.dec_k > 0
                    {
                        let need_s = yoco.dec_off.saturating_sub(so).min(sub_m);
                        let need_e = (yoco.dec_off + yoco.dec_k).saturating_sub(so).min(sub_m);
                        let mut c_pos = need_s;
                        while c_pos < need_e {
                            let c_end = (c_pos + 2048).min(need_e);
                            let mut cand_rc = [0i32; 16];
                            let mut my_ov_s = 0usize;
                            let mut my_ov_cnt = 0usize;
                            for r in 0..ep_n {
                                let rs = (sub_m * r) / ep_n;
                                let re = (sub_m * (r + 1)) / ep_n;
                                let os = rs.max(c_pos);
                                let oe = re.min(c_end);
                                let oc = oe.saturating_sub(os);
                                cand_rc[r] = count_i32(oc);
                                if r == rank {
                                    my_ov_s = os;
                                    my_ov_cnt = oc;
                                }
                            }
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_allgather_var_bytes(
                                        count_i32(rank),
                                        if my_ov_cnt > 0 {
                                            cand_s.add(my_ov_s * ds41::CANDIDATE_TOPK_BLOCKS).cast()
                                        } else {
                                            std::ptr::null()
                                        },
                                        cand_s.add(c_pos * ds41::CANDIDATE_TOPK_BLOCKS).cast(),
                                        cand_rc.as_ptr(),
                                        count_i32(
                                            ds41::CANDIDATE_TOPK_BLOCKS
                                                * std::mem::size_of::<i32>(),
                                        ),
                                        s,
                                    )
                                },
                                "tp_prefill_allgather_cand_blocks",
                            )?;
                            c_pos = c_end;
                        }
                    }
                } else if layer.compress_ratio == 0 {
                    check_cuda(
                        unsafe {
                            ffi::ds_build_window_topk_idxs_ring(
                                pos_strip,
                                topk_s,
                                sm,
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(PREFILL_WIN_RING),
                                s,
                            )
                        },
                        "tp_prefill_build_window_topk_idxs",
                    )?;
                }

                // 3. Head-Parallel TP=N Attention: sliced `wq_b` -> MLA -> sliced `wo_a` -> K-sliced `wo_b`.
                check_cuda(
                    unsafe {
                        if wq_b_slice_aligned_128 && let Some(nv) = layer.wq_b.nvfp4_for_m(sub_m) {
                            ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                                prefill.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                nv.weight.as_ptr().add(wq_b_nv_w_off),
                                nv.scale_swizzled.as_ptr().add(wq_b_nv_sf_off),
                                prefill.q_bf16_ptr(),
                                sm,
                                count_i32(wq_b_n_len),
                                count_i32(ds41::Q_LORA_RANK),
                                ds41::RMS_NORM_EPS,
                                nv.alpha,
                                s,
                            )
                        } else {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                prefill.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr().add(wq_b_w_off),
                                layer.wq_b.scale_swizzled.as_ptr().add(wq_b_sf_off),
                                prefill.q_bf16_ptr(),
                                sm,
                                count_i32(wq_b_n_len),
                                count_i32(ds41::Q_LORA_RANK),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        }
                    },
                    "tp_prefill_q_norm_wq_b_slice",
                )?;
                if l_min_win_pos > 0 {
                    check_cuda(
                        unsafe {
                            ffi::ds_mask_window_topk_before_pos(
                                pos_strip,
                                topk_s,
                                sm,
                                count_i32(topk_row),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(l_min_win_pos),
                                s,
                            )
                        },
                        "tp_prefill_mask_window_topk_bounded",
                    )?;
                }
                let tp_wo_a_nv = layer.wo_a.nvfp4_for_m(sub_m);
                let tp_wo_a_nv_fused = tp_wo_a_nv.is_some() && sub_m <= 2048;
                check_cuda(
                    unsafe {
                        if tp_wo_a_nv_fused {
                            ffi::ds_sparse_mla_attn_rope_dual_qkv_bounded_nvfp4_paged(
                                prefill.q_bf16_ptr(),
                                prefill.prefill_win_kv.as_ptr(),
                                comp_ptr,
                                comp_pt_ptr,
                                comp_max_pages,
                                prefill.d_zero_slots.as_ptr(),
                                layer.attn_sink.as_ptr().add(my_h_start),
                                topk_s,
                                rope_ptr,
                                pos_strip,
                                sm,
                                count_i32(my_h_count),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                count_i32(my_g_count),
                                count_i32(PREFILL_WIN_RING),
                                max_comp,
                                topk,
                                size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                count_i32(l_min_win_pos),
                                s,
                            )
                        } else if tp_wo_a_nv.is_some() {
                            ffi::ds_sparse_mla_attn_rope_dual_qkv_bounded_bf16_paged(
                                prefill.q_bf16_ptr(),
                                prefill.prefill_win_kv.as_ptr(),
                                comp_ptr,
                                comp_pt_ptr,
                                comp_max_pages,
                                prefill.d_zero_slots.as_ptr(),
                                layer.attn_sink.as_ptr().add(my_h_start),
                                topk_s,
                                rope_ptr,
                                pos_strip,
                                prefill.q_bf16_ptr(),
                                sm,
                                count_i32(my_h_count),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                count_i32(PREFILL_WIN_RING),
                                max_comp,
                                topk,
                                size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                count_i32(l_min_win_pos),
                                s,
                            )
                        } else {
                            ffi::ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged(
                                prefill.q_bf16_ptr(),
                                prefill.prefill_win_kv.as_ptr(),
                                comp_ptr,
                                comp_pt_ptr,
                                comp_max_pages,
                                prefill.d_zero_slots.as_ptr(),
                                layer.attn_sink.as_ptr().add(my_h_start),
                                topk_s,
                                rope_ptr,
                                pos_strip,
                                sm,
                                count_i32(my_h_count),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                count_i32(my_g_count),
                                count_i32(PREFILL_WIN_RING),
                                max_comp,
                                topk,
                                size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                count_i32(l_min_win_pos),
                                s,
                            )
                        }
                    },
                    "tp_prefill_sparse_mla_attn_slice",
                )?;
                check_cuda(
                    unsafe {
                        if let Some(nv) = tp_wo_a_nv {
                            let wo_a_nv_w_off = my_g_start * ds41::O_LORA_RANK * (group_in_dim / 2);
                            let wo_a_nv_sf_off =
                                my_g_start * ds41::O_LORA_RANK * (group_in_dim / 16);
                            if tp_wo_a_nv_fused {
                                ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
                                    nv.weight.as_ptr().add(wo_a_nv_w_off),
                                    nv.scale_swizzled.as_ptr().add(wo_a_nv_sf_off),
                                    prefill.o_lora.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(my_g_count),
                                    count_i32(ds41::O_LORA_RANK),
                                    count_i32(group_in_dim),
                                    nv.alpha,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                                    prefill.q_bf16_ptr(),
                                    nv.weight.as_ptr().add(wo_a_nv_w_off),
                                    nv.scale_swizzled.as_ptr().add(wo_a_nv_sf_off),
                                    prefill.o_lora.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(my_g_count),
                                    count_i32(ds41::O_LORA_RANK),
                                    count_i32(group_in_dim),
                                    nv.alpha,
                                    s,
                                )
                            }
                        } else {
                            ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                                layer.wo_a.weight.as_ptr().add(wo_a_w_off),
                                layer.wo_a.scale_swizzled.as_ptr().add(wo_a_sf_off),
                                prefill.o_lora.as_ptr().cast_mut(),
                                sm,
                                count_i32(my_g_count),
                                count_i32(ds41::O_LORA_RANK),
                                count_i32(group_in_dim),
                                s,
                            )
                        }
                    },
                    "tp_prefill_grouped_wo_a_slice",
                )?;

                // Wave 43C-2: Use boot-time materialized K-sliced `wo_b_tp` directly when present
                // (eliminates 19x `ds_extract_fp8_kslice_and_swizzle` + 190 MiB HBM copies on YOCO L21..L39!).
                if let Some(ref w_tp) = layer.wo_b_tp {
                    check_cuda(
                        // SAFETY: `w_tp` is a live boot-time K-sliced MXFP8 weight matching `[5120, wo_b_k_len]`.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                prefill.o_lora.as_ptr(),
                                w_tp.weight.as_ptr(),
                                w_tp.scale_swizzled.as_ptr(),
                                sub_out_s,
                                sm,
                                count_i32(w_tp.n),
                                count_i32(w_tp.k),
                                s,
                            )
                        },
                        "tp_prefill_wo_b_tp",
                    )?;
                } else {
                    let wo_b_sf_bytes = unsafe {
                        ffi::ds_fp8_swizzled_scale_bytes(
                            count_i32(layer.wo_b.n),
                            count_i32(wo_b_k_len),
                        )
                    };
                    let (wo_b_w_tmp, wo_b_sf_tmp) = carve_q_tail_fp8_slice(
                        q_base_u8,
                        q_total_bytes,
                        prefill.o_lora.as_ptr().cast(),
                        prefill.o_lora.len() * std::mem::size_of::<u16>(),
                        layer.wo_b.n * wo_b_k_len,
                        wo_b_sf_bytes,
                        "tp_prefill_wo_b_kslice",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_extract_fp8_kslice_and_swizzle(
                                layer.wo_b.weight.as_ptr().cast(),
                                layer.wo_b.scale.as_ptr().cast(),
                                wo_b_w_tmp.cast(),
                                wo_b_sf_tmp.cast(),
                                count_i32(layer.wo_b.n),
                                count_i32(layer.wo_b.k),
                                count_i32(wo_b_k_start),
                                count_i32(wo_b_k_len),
                                s,
                            )
                        },
                        "tp_prefill_extract_wo_b_kslice",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                prefill.o_lora.as_ptr(),
                                wo_b_w_tmp,
                                wo_b_sf_tmp,
                                sub_out_s,
                                sm,
                                count_i32(layer.wo_b.n),
                                count_i32(wo_b_k_len),
                                s,
                            )
                        },
                        "tp_prefill_wo_b_slice",
                    )?;
                }

                // Overlap `hc_attn_mixes` on `aux_stream` behind `ds_p2p_allreduce_bf16` on `stream`!
                self.ev_fork_attn.record(&self.stream)?;
                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_a_s,
                            layer.hc_attn_fn.as_ptr(),
                            layer.hc_attn_scale.as_ptr(),
                            layer.hc_attn_base.as_ptr(),
                            pm_b_strip,
                            post_s,
                            comb_s,
                            sm,
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            aux,
                        )
                    },
                    "tp_prefill_hc_attn_mixes_aux",
                )?;
                self.ev_join_attn.record(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_allreduce_bf16(
                            count_i32(rank),
                            sub_out_s,
                            sub_out_s,
                            count_i32(sub_m * d_u),
                            s,
                        )
                    },
                    "tp_prefill_attn_allreduce_bf16",
                )?;
                self.ev_join_attn.wait_on(&self.stream)?;

                // 4. Fused `hc_post_attn` + `pre_ffn_norm` + MXFP8 aux prequant (`out_extra = 4`).
                let tp_sharded_w13_nv = if layer.shared_w13_tp.is_none() && !self.dp_shared_full {
                    layer.shared_w13.nvfp4_for_m(sub_m)
                } else {
                    None
                };
                let tp_out_extra_shared = if tp_sharded_w13_nv.is_some() { 0 } else { 4 };
                check_cuda(
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            sub_out_s,
                            std::ptr::null_mut(),
                            h_a_s,
                            post_s,
                            comb_s,
                            h_b_strip,
                            pm_b_strip,
                            layer.ffn_norm.as_ptr(),
                            h_norm_s,
                            sm,
                            0,
                            0,
                            tp_out_extra_shared,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_prefill_hc_post_attn_pre_ffn_norm",
                )?;

                // 5. Sliced Shared Expert (1/N per rank -> folded into final FFN AllReduce!).
                //    Wave 38A/B: Use boot-time materialized `shared_w{13,2}_tp` directly when present!
                if let (Some(w13_tp), Some(w2_tp)) =
                    (layer.shared_w13_tp.as_ref(), layer.shared_w2_tp.as_ref())
                {
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                w13_tp.weight.as_ptr(),
                                w13_tp.scale_swizzled.as_ptr(),
                                prefill.ffn_gate.as_ptr().cast_mut(),
                                sm,
                                count_i32(w13_tp.n),
                                count_i32(w13_tp.k),
                                s,
                            )
                        },
                        "tp_prefill_shared_w13_tp",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_swiglu_stacked_mxfp8_aux(
                                prefill.ffn_gate.as_ptr(),
                                sm,
                                count_i32(w2_tp.k),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "tp_prefill_shared_swiglu_tp",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                w2_tp.weight.as_ptr(),
                                w2_tp.scale_swizzled.as_ptr(),
                                sub_out_s,
                                sm,
                                count_i32(w2_tp.n),
                                count_i32(w2_tp.k),
                                s,
                            )
                        },
                        "tp_prefill_shared_w2_tp",
                    )?;
                } else if self.dp_shared_full {
                    let inter_full = layer.shared_w2.k;
                    let inter_len = inter_full / ep_n;
                    let inter_start = rank * inter_len;
                    let n13 = inter_len * 2;
                    let sf13_bytes = unsafe {
                        ffi::ds_fp8_swizzled_scale_bytes(
                            count_i32(n13),
                            count_i32(layer.shared_w13.k),
                        )
                    };
                    let (w13_tmp, sf13_tmp) = carve_q_tail_fp8_slice(
                        q_base_u8,
                        q_total_bytes,
                        prefill.ffn_gate.as_ptr().cast(),
                        prefill.ffn_gate.len() * std::mem::size_of::<u16>(),
                        n13 * layer.shared_w13.k,
                        sf13_bytes,
                        "tp_prefill_shared_w13_slice",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_extract_fp8_w13_slice_and_swizzle(
                                layer.shared_w13.weight.as_ptr().cast(),
                                layer.shared_w13.scale.as_ptr().cast(),
                                w13_tmp.cast(),
                                sf13_tmp.cast(),
                                count_i32(inter_full),
                                count_i32(layer.shared_w13.k),
                                count_i32(inter_start),
                                count_i32(inter_len),
                                s,
                            )
                        },
                        "tp_prefill_extract_shared_w13",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                w13_tmp,
                                sf13_tmp,
                                prefill.ffn_gate.as_ptr().cast_mut(),
                                sm,
                                count_i32(n13),
                                count_i32(layer.shared_w13.k),
                                s,
                            )
                        },
                        "tp_prefill_shared_w13",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_swiglu_stacked_mxfp8_aux(
                                prefill.ffn_gate.as_ptr(),
                                sm,
                                count_i32(inter_len),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "tp_prefill_shared_swiglu",
                    )?;
                    let sf2_bytes = unsafe {
                        ffi::ds_fp8_swizzled_scale_bytes(
                            count_i32(layer.shared_w2.n),
                            count_i32(inter_len),
                        )
                    };
                    let (w2_tmp, sf2_tmp) = carve_q_tail_fp8_slice(
                        q_base_u8,
                        q_total_bytes,
                        prefill.ffn_gate.as_ptr().cast(),
                        prefill.ffn_gate.len() * std::mem::size_of::<u16>(),
                        layer.shared_w2.n * inter_len,
                        sf2_bytes,
                        "tp_prefill_shared_w2_slice",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_extract_fp8_kslice_and_swizzle(
                                layer.shared_w2.weight.as_ptr().cast(),
                                layer.shared_w2.scale.as_ptr().cast(),
                                w2_tmp.cast(),
                                sf2_tmp.cast(),
                                count_i32(layer.shared_w2.n),
                                count_i32(inter_full),
                                count_i32(inter_start),
                                count_i32(inter_len),
                                s,
                            )
                        },
                        "tp_prefill_extract_shared_w2",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                w2_tmp,
                                sf2_tmp,
                                sub_out_s,
                                sm,
                                count_i32(layer.shared_w2.n),
                                count_i32(inter_len),
                                s,
                            )
                        },
                        "tp_prefill_shared_w2",
                    )?;
                } else {
                    check_cuda(
                        unsafe {
                            if let Some(nv) = tp_sharded_w13_nv {
                                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                                    h_norm_s,
                                    nv.weight.as_ptr(),
                                    nv.scale_swizzled.as_ptr(),
                                    prefill.ffn_gate.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(layer.shared_w13.n),
                                    count_i32(layer.shared_w13.k),
                                    nv.alpha,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                    layer.shared_w13.weight.as_ptr(),
                                    layer.shared_w13.scale_swizzled.as_ptr(),
                                    prefill.ffn_gate.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(layer.shared_w13.n),
                                    count_i32(layer.shared_w13.k),
                                    s,
                                )
                            }
                        },
                        "tp_prefill_shared_w13_sharded",
                    )?;
                    let tp_sharded_w2_nv = layer.shared_w2.nvfp4_for_m(sub_m);
                    check_cuda(
                        unsafe {
                            if tp_sharded_w2_nv.is_some() {
                                ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                                    prefill.ffn_gate.as_ptr(),
                                    sm,
                                    count_i32(layer.shared_w2.k),
                                    ds41::SWIGLU_LIMIT,
                                    s,
                                )
                            } else {
                                ffi::ds_swiglu_stacked_mxfp8_aux(
                                    prefill.ffn_gate.as_ptr(),
                                    sm,
                                    count_i32(layer.shared_w2.k),
                                    ds41::SWIGLU_LIMIT,
                                    s,
                                )
                            }
                        },
                        "tp_prefill_shared_swiglu_sharded",
                    )?;
                    check_cuda(
                        unsafe {
                            if let Some(nv) = tp_sharded_w2_nv {
                                ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                                    nv.weight.as_ptr(),
                                    nv.scale_swizzled.as_ptr(),
                                    sub_out_s,
                                    sm,
                                    count_i32(layer.shared_w2.n),
                                    count_i32(layer.shared_w2.k),
                                    nv.alpha,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                    layer.shared_w2.weight.as_ptr(),
                                    layer.shared_w2.scale_swizzled.as_ptr(),
                                    sub_out_s,
                                    sm,
                                    count_i32(layer.shared_w2.n),
                                    count_i32(layer.shared_w2.k),
                                    s,
                                )
                            }
                        },
                        "tp_prefill_shared_w2_sharded",
                    )?;
                }

                // Owner-only async 128-token WindowBlock D2H capture on `aux_stream`.
                if !win_bounce_win_ptr.is_null() && lid < enc_layers {
                    let strip_start = l_start_pos + so;
                    let strip_end = strip_start + sub_m;
                    let mut launched_any = false;
                    for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                        let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                        if b_end > strip_start && b_end <= strip_end {
                            if !launched_any {
                                self.ev_fork_attn.record(&self.stream)?;
                                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                                launched_any = true;
                            }
                            let ring_blk_off =
                                ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * WIN_KV_BYTES;
                            let dst_off = bounce_slot * win_blk_bytes + lid * blk_bytes;
                            check_cuda(
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        win_bounce_win_ptr.add(dst_off).cast(),
                                        prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                        blk_bytes,
                                        aux,
                                    )
                                },
                                "tp_prefill_blk_save_win_kv",
                            )?;
                        }
                    }
                    if launched_any {
                        self.ev_join_kv.record(&self.aux_stream)?;
                        aux_d2h_pending = true;
                    }
                }

                let defer_hc_ffn_mixes = l_k <= strip_m;
                if !defer_hc_ffn_mixes && (!is_last || is_final) {
                    check_cuda(
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_b_strip,
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a_s,
                                post_s,
                                comb_s,
                                sm,
                                d,
                                hc,
                                count_i32(ds41::HC_SINKHORN_ITERS),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                s,
                            )
                        },
                        "tp_prefill_hc_ffn_mixes",
                    )?;
                }

                so += sub_m;
            }

            // Wave 43C-2: Overlap trailing 256-token `window_kv` commit AND single-strip `hc_ffn_mixes`
            // (reads `h_alt_l`, writes `pm_a_l/post_mix/comb_mix` — 100% disjoint from `gate_proj/MoE`!)
            // on `aux_stream` behind full-chunk Routed MoE!
            let launch_aux_hc_ffn = l_k <= strip_m && (!is_last || is_final);
            if need_win_commit || launch_aux_hc_ffn {
                self.ev_fork_attn.record(&self.stream)?;
                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                if need_win_commit {
                    check_cuda(
                        // SAFETY: `prefill_win_kv` is fully written before `ev_fork_attn`; `win_slot_ptr` is disjoint from MoE.
                        unsafe {
                            ffi::ds_prefill_window_kv_commit_mxfp8(
                                prefill.prefill_win_kv.as_ptr(),
                                win_slot_ptr,
                                count_i32(l_start_pos),
                                l_m,
                                count_i32(PREFILL_WIN_RING),
                                count_i32(WINDOW_RING_CAP),
                                aux,
                            )
                        },
                        "tp_prefill_win_kv_commit_aux",
                    )?;
                }
                if launch_aux_hc_ffn {
                    check_cuda(
                        // SAFETY: `h_alt_l` (`h_hc_alt`) is ready before `ev_fork_attn` and untouched by MoE;
                        // `pm_a_l`/`post_mix`/`comb_mix` are disjoint from MoE and joined via `ev_join_kv`.
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_alt_l,
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a_l,
                                prefill.post_mix.as_ptr().cast_mut(),
                                prefill.comb_mix.as_ptr().cast_mut(),
                                l_m,
                                d,
                                hc,
                                count_i32(ds41::HC_SINKHORN_ITERS),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                aux,
                            )
                        },
                        "tp_prefill_hc_ffn_mixes_aux",
                    )?;
                }
                self.ev_join_kv.record(&self.aux_stream)?;
            }

            // 6. Full `l_k`-token EP=N Routed MoE + Single `ds_p2p_allreduce_add_f32_to_bf16`
            //    (ZERO `dp_prefill_broadcast_h_norm` since `prefill.h_norm` is already bit-identical!).
            let mut g_so = 0usize;
            while g_so < l_k {
                let sub_m = (l_k - g_so).min(strip_m);
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            prefill.h_norm.as_ptr().add(g_so * d_u),
                            layer.gate_weight.as_ptr(),
                            prefill.gate_logits.as_ptr().cast_mut(),
                            count_i32(sub_m),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "tp_prefill_moe_gate_proj",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            prefill.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            prefill
                                .moe_weights
                                .as_ptr()
                                .cast_mut()
                                .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                            prefill
                                .moe_indices
                                .as_ptr()
                                .cast_mut()
                                .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                            count_i32(sub_m),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "tp_prefill_moe_gate_topk",
                )?;
                g_so += sub_m;
            }

            let partials = prefill.q_or_shared.as_ptr().cast_mut();
            let topk_e = count_i32(ds41::NUM_EXPERTS_PER_TOK);
            check_cuda(
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_forward_mode(
                        prefill.h_norm.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        prefill.moe_indices.as_ptr(),
                        prefill.moe_weights.as_ptr(),
                        prefill.moe_a_f16_ptr(),
                        std::ptr::null_mut(),
                        prefill.moe_act_f16_ptr(),
                        partials,
                        prefill.moe_group_ws.as_ptr().cast_mut(),
                        l_m,
                        topk_e,
                        count_i32(layer.n_routed_experts),
                        d,
                        count_i32(self.expert_layout.local_inter),
                        ds41::SWIGLU_LIMIT,
                        prefill_nvf4,
                        s,
                    )
                },
                "tp_prefill_ep_moe_forward",
            )?;

            if need_win_commit || aux_d2h_pending || launch_aux_hc_ffn {
                self.ev_join_kv.wait_on(&self.stream)?;
            }

            // Fold 1/N shared BF16 (`prefill.sub_out`) + 1/N routed F32 (`partials`) across all ranks.
            check_cuda(
                unsafe {
                    ffi::ds_p2p_allreduce_add_f32_to_bf16(
                        count_i32(rank),
                        prefill.sub_out.as_ptr(),
                        partials,
                        prefill.sub_out.as_ptr().cast_mut(),
                        count_i32(l_k * d_u),
                        s,
                    )
                },
                "tp_prefill_ffn_allreduce",
            )?;

            if is_last {
                if is_final {
                    let last = l_k - 1;
                    check_cuda(
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                prefill.sub_out.as_ptr().add(last * d_u),
                                std::ptr::null_mut(),
                                h_alt_l.add(last * hc_u * d_u),
                                prefill.post_mix.as_ptr().add(last * hc_u),
                                prefill.comb_mix.as_ptr().add(last * hc_u * hc_u),
                                h_a_l.add(last * hc_u * d_u),
                                pm_a_l.add(last * hc_u),
                                self.final_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut(),
                                1,
                                0,
                                0,
                                0,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_hc_post_ffn_final_norm_last",
                    )?;
                }
            } else {
                check_cuda(
                    unsafe {
                        ffi::ds_hc_post_bf16(
                            prefill.sub_out.as_ptr(),
                            h_alt_l,
                            prefill.post_mix.as_ptr(),
                            prefill.comb_mix.as_ptr(),
                            h_a_l,
                            l_m,
                            d,
                            hc,
                            s,
                        )
                    },
                    "tp_prefill_hc_post_ffn",
                )?;
            }
        }

        // Final-token sharded `lm_head` + P2P gather onto Rank 0 (ZERO `h_norm` broadcast!).
        if is_final
            && let Some(ref head) = self.head_weight
            && let Some(ref local_logits) = self.head_local_logits
        {
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        prefill.h_norm.as_ptr(),
                        head.as_ptr(),
                        local_logits.as_ptr().cast_mut(),
                        1,
                        count_i32(self.head_local_vocab),
                        d,
                        s,
                    )
                },
                "tp_prefill_lm_head_sharded",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_p2p_gather_vocab_f32(
                        count_i32(rank),
                        0,
                        local_logits.as_ptr(),
                        1,
                        count_i32(self.head_vocab_offset),
                        count_i32(self.head_local_vocab),
                        count_i32(ds41::VOCAB_SIZE),
                        s,
                    )
                },
                "tp_prefill_lm_head_p2p_gather",
            )?;
            if rank == 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_argmax_f32(
                            self.scratch.logits.as_ptr(),
                            self.scratch.out_ids.as_ptr().cast_mut(),
                            1,
                            count_i32(ds41::VOCAB_SIZE),
                            s,
                        )
                    },
                    "tp_prefill_argmax_last_tok",
                )?;
            }
        }

        // Owner-only tail DSpark-5 MTP KV seeding + MTP WindowBlock D2H capture.
        if need_dspark_seed && let Some(ref dsp) = self.dspark {
            let mut so = 0usize;
            while so < dspark_tail_m {
                let sub_m = (dspark_tail_m - so).min(strip_m);
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            prefill.dspark_main_hidden_ptr().add(so * 3 * d_u),
                            dsp.main_proj.weight.as_ptr(),
                            dsp.main_proj.scale_swizzled.as_ptr(),
                            prefill.sub_out.as_ptr().cast_mut().add(so * d_u),
                            count_i32(sub_m),
                            count_i32(dsp.main_proj.n),
                            count_i32(dsp.main_proj.k),
                            s,
                        )
                    },
                    "tp_prefill_dspark_main_proj",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            prefill.sub_out.as_ptr().add(so * d_u),
                            dsp.main_norm.as_ptr(),
                            prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                            count_i32(sub_m),
                            d,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_prefill_dspark_main_norm",
                )?;
                so += sub_m;
            }
            for (m_lid, dlayer) in dsp.layers.iter().enumerate() {
                let mtp_slot_off = (m_lid * max_b + dp_local_slot) * win_ring_bytes;
                let mtp_slot_ptr = unsafe { dsp.window_kv.as_ptr().cast_mut().add(mtp_slot_off) };
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_prepare_mxfp8(
                            mtp_slot_ptr,
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(start_pos + dspark_tail_off),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(PREFILL_WIN_RING),
                            s,
                        )
                    },
                    "tp_prefill_dspark_win_prepare",
                )?;
                let mut so = 0usize;
                while so < dspark_tail_m {
                    let sub_m = (dspark_tail_m - so).min(strip_m);
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                prefill.h_norm.as_ptr().add(so * d_u),
                                dlayer.wkv.weight.as_ptr(),
                                dlayer.wkv.scale_swizzled.as_ptr(),
                                prefill.comp_latent.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(dlayer.wkv.n),
                                count_i32(dlayer.wkv.k),
                                s,
                            )
                        },
                        "tp_prefill_dspark_seed_wkv",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                                prefill.comp_latent.as_ptr(),
                                count_i32(ds41::HEAD_DIM),
                                dlayer.kv_norm.as_ptr(),
                                self.rope_cos_sin_sw.as_ptr(),
                                in_bank.d_pos_ids.as_ptr().add(dspark_tail_off + so),
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(sub_m),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_dspark_kv_scatter",
                    )?;
                    so += sub_m;
                }
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_mxfp8(
                            prefill.prefill_win_kv.as_ptr(),
                            mtp_slot_ptr,
                            count_i32(start_pos + dspark_tail_off),
                            count_i32(dspark_tail_m),
                            count_i32(PREFILL_WIN_RING),
                            count_i32(WINDOW_RING_CAP),
                            s,
                        )
                    },
                    "tp_prefill_dspark_win_commit",
                )?;
                if !win_bounce_mtp_ptr.is_null() {
                    for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                        if let Some(ms) = block_mtp_slots[bounce_slot] {
                            let ring_blk_off =
                                ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * WIN_KV_BYTES;
                            let dst_off = ms * mtp_blk_bytes + m_lid * blk_bytes;
                            check_cuda(
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        win_bounce_mtp_ptr.add(dst_off).cast(),
                                        prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                        blk_bytes,
                                        s,
                                    )
                                },
                                "tp_prefill_blk_save_mtp_win_kv",
                            )?;
                        }
                    }
                }
            }
        }

        // Record completion events, update owner/mirror bounded-replay / WindowBlock state, and sync.
        in_bank.done_ev.record(&self.stream)?;
        let chunk_end = start_pos + k;
        if is_owner {
            if let Some(p) = self.slot_enc_min_win_pos.get_mut(dp_local_slot)
                && *p > 0
                && chunk_end >= *p + ds41::SLIDING_WINDOW
            {
                *p = 0;
            }
            if !encoder_only_chunk
                && let Some(p) = self.slot_dec_min_win_pos.get_mut(dp_local_slot)
                && *p > 0
                && chunk_end >= *p + ds41::SLIDING_WINDOW
            {
                *p = 0;
            }
            if let (Some(bi), Some(pool)) = (wb_bank_idx, self.win_bounce.as_mut()) {
                let bank = &mut pool.banks[bi];
                bank.ready_ev.record(&self.stream)?;
                bank.dma_in_flight = true;
                for (bounce_slot, &block_idx) in block_ids.iter().enumerate() {
                    bank.pending.push(PendingWinBlock {
                        seq_slot: dp_local_slot,
                        block_idx,
                        bounce_slot,
                        mtp_bounce_slot: block_mtp_slots[bounce_slot],
                    });
                }
            }
        } else if retain_narrow_mirror {
            let eff_dec_min = if !encoder_only_chunk
                && dec_min_win_pos > 0
                && chunk_end >= dec_min_win_pos + ds41::SLIDING_WINDOW
            {
                0
            } else {
                dec_min_win_pos
            };
            self.set_local_slot_dec_min_win_pos(kv_slot, eff_dec_min);
        }

        if let Some((_, _, _, ref ev_end)) = cp_prof_chunk_evs {
            ev_end.record(&self.stream)?;
        }
        // Wave 43C-2: On final chunks where `L21..L39` ran after `L0..L20`, `L0..L20` WindowBlock D2Hs
        // finished at `cp_win_d2h_done_ev` while GPU is still busy executing `L21..L39 + lm_head + DSpark-5`.
        // Sync only `cp_win_d2h_done_ev` and run CPU rayon transpose CONCURRENTLY with GPU `L21..L39`!
        let mut transposed_overlapped = false;
        if let Some(ref ev_d2h) = cp_win_d2h_done_ev
            && cp_used_coalesced_win_d2h
            && let (Some(bi), Some(pool)) = (wb_bank_idx, self.win_bounce.as_mut())
        {
            ev_d2h.sync()?;
            transpose_coalesced_win_blocks(
                pool.banks[bi].window_kv.as_mut_slice(),
                win_stage_off,
                block_ids.len(),
                enc_layers,
                blk_bytes,
                win_blk_bytes,
            );
            transposed_overlapped = true;
        }
        self.stream.sync()?;
        let t_transpose = cp_prof_enabled.then(Instant::now);
        if !transposed_overlapped
            && cp_used_coalesced_win_d2h
            && let (Some(bi), Some(pool)) = (wb_bank_idx, self.win_bounce.as_mut())
        {
            transpose_coalesced_win_blocks(
                pool.banks[bi].window_kv.as_mut_slice(),
                win_stage_off,
                block_ids.len(),
                enc_layers,
                blk_bytes,
                win_blk_bytes,
            );
        }
        let win_transpose_ms = t_transpose.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        if let Some((ref ev_start, ref ev_loop_end, ref ev_dec_start, ref ev_end)) =
            cp_prof_chunk_evs
        {
            let (
                mut attn_gemms_us,
                mut kv_ag_us,
                mut mla_idx_us,
                mut moe_ag_us,
                mut w13_us,
                mut w2_rs_us,
                mut hc_other_us,
            ) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for sl in &cp_prof_slices {
                let ev = &sl.ev;
                hc_other_us += f64::from(ev[1].elapsed_us(&ev[0]).unwrap_or(0.0));
                attn_gemms_us += f64::from(ev[2].elapsed_us(&ev[1]).unwrap_or(0.0));
                if sl.has_comp {
                    kv_ag_us += f64::from(ev[3].elapsed_us(&ev[2]).unwrap_or(0.0));
                    if sl.is_dead {
                        continue;
                    }
                    attn_gemms_us += f64::from(ev[4].elapsed_us(&ev[3]).unwrap_or(0.0));
                    kv_ag_us += f64::from(ev[5].elapsed_us(&ev[4]).unwrap_or(0.0));
                    mla_idx_us += f64::from(ev[6].elapsed_us(&ev[5]).unwrap_or(0.0));
                } else {
                    attn_gemms_us += f64::from(ev[3].elapsed_us(&ev[2]).unwrap_or(0.0));
                    mla_idx_us += f64::from(ev[4].elapsed_us(&ev[3]).unwrap_or(0.0));
                    kv_ag_us += f64::from(ev[5].elapsed_us(&ev[4]).unwrap_or(0.0));
                    if sl.is_dead {
                        continue;
                    }
                    mla_idx_us += f64::from(ev[6].elapsed_us(&ev[5]).unwrap_or(0.0));
                }
                attn_gemms_us += f64::from(ev[7].elapsed_us(&ev[6]).unwrap_or(0.0));
                hc_other_us += f64::from(ev[8].elapsed_us(&ev[7]).unwrap_or(0.0));
                moe_ag_us += f64::from(ev[9].elapsed_us(&ev[8]).unwrap_or(0.0));
                w13_us += f64::from(ev[10].elapsed_us(&ev[9]).unwrap_or(0.0));
                w2_rs_us += f64::from(ev[11].elapsed_us(&ev[10]).unwrap_or(0.0));
                hc_other_us += f64::from(ev[12].elapsed_us(&ev[11]).unwrap_or(0.0));
            }
            let d2h_sync_ms = f64::from(ev_dec_start.elapsed_us(ev_loop_end).unwrap_or(0.0)) * 1e-3
                + win_transpose_ms;
            let yoco_dec_ms = f64::from(ev_end.elapsed_us(ev_dec_start).unwrap_or(0.0)) * 1e-3;
            let tot_ms = f64::from(ev_end.elapsed_us(ev_start).unwrap_or(0.0)) * 1e-3
                + win_transpose_ms
                + cp_prof_engram_wait_ms;
            tracing::info!(
                k,
                n_strips = cp_strips.len(),
                layers = cp_prof_layers,
                tot_ms = format_args!("{tot_ms:.2}"),
                engram_wait = format_args!("{cp_prof_engram_wait_ms:.2}"),
                attn_gemms = format_args!("{:.2}", attn_gemms_us * 1e-3),
                kv_ag = format_args!("{:.2}", kv_ag_us * 1e-3),
                mla_idx = format_args!("{:.2}", mla_idx_us * 1e-3),
                moe_ag = format_args!("{:.2}", moe_ag_us * 1e-3),
                w13 = format_args!("{:.2}", w13_us * 1e-3),
                w2_rs = format_args!("{:.2}", w2_rs_us * 1e-3),
                hc_other = format_args!("{:.2}", hc_other_us * 1e-3),
                yoco_dec = format_args!("{yoco_dec_ms:.2}"),
                d2h_sync = format_args!("{d2h_sync_ms:.2}"),
                "SAGE_PHASE_PROFILE CP4"
            );
        }
        if let Some(ref mut ps) = self.prefill_scratch {
            ps.input_banks[in_bank_idx].in_flight = false;
        }
        if is_final {
            if is_owner {
                self.flush_pending_win_blocks()?;
            }
            if !retain_narrow_mirror {
                self.release_tp_prefill_replica()?;
            }
        }
        if !is_owner && retain_narrow_mirror {
            self.publish_dp_free_kv_pages();
        }
        if rank > 0 {
            self.step_arena.reset();
        }
        Ok(Some(in_bank_idx))
    }
}
