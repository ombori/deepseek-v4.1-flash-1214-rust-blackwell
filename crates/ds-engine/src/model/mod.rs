//! DeepSeek-V4.1-Flash-1214 GPU model loader and SM103 forward executor on DGX Station GB300.
//!
//! Uses `ds_cuda::PinnedArena` (`std::alloc::Allocator` over coherent Grace NVLink-C2C UVA RAM)
//! for zero-churn per-step metadata staging, `HBM3e` for dense + hot experts, Grace UVA for cold
//! MXFP4 experts, and Grace CPU mmap for the 189 GiB Engram tables.

use std::collections::{HashMap, VecDeque};

use crate::alined::alined_slice;
use crate::nums::{
    addr_ptr_mut, count_i32, dim_i16, id_f32, id_usize, idx_usize, ptr_usize, ptr_usize_mut,
    size_f32, size_f64, token_u32, wide_f32, wide_f64,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use crate::metrics::{EngineMetrics, FlightPhase, FlightSubop};

struct FlightGuard {
    metrics: Option<Arc<EngineMetrics>>,
}

impl FlightGuard {
    #[inline]
    fn enter(metrics: Option<&Arc<EngineMetrics>>, phase: FlightPhase, batch: usize) -> Self {
        let cloned = metrics.cloned();
        if let Some(ref m) = cloned {
            m.enter_flight(phase, batch);
        }
        Self { metrics: cloned }
    }

    #[inline]
    fn set_layer(&self, layer: Option<u8>) {
        if let Some(ref m) = self.metrics {
            m.set_flight_layer(layer);
        }
    }

    #[inline]
    fn set_subop(&self, subop: FlightSubop) {
        if let Some(ref m) = self.metrics {
            m.set_flight_subop(subop);
        }
    }
}

impl Drop for FlightGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(ref m) = self.metrics {
            m.leave_flight();
        }
    }
}

#[inline]
unsafe fn uva_store_release(ptr: *mut u32, val: u32) {
    // SAFETY: the caller passes a live `u32` flag cell it owns, and this is one release
    // atomic store to it.
    unsafe {
        (&*ptr.cast::<AtomicU32>()).store(val, Ordering::Release);
    }
}

struct EngramFlagGuard {
    ready_ptr: *mut u32,
    epoch: u32,
    done0: bool,
    done1: bool,
}

impl Drop for EngramFlagGuard {
    fn drop(&mut self) {
        #[expect(
            clippy::multiple_unsafe_ops_per_block,
            reason = "the two engram flag words are signalled together for one step, and the second store offset belongs to the same release"
        )]
        // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
        unsafe {
            if !self.done0 {
                uva_store_release(self.ready_ptr, self.epoch);
            }
            if !self.done1 {
                uva_store_release(self.ready_ptr.add(1), self.epoch);
            }
        }
    }
}

use anyhow::{Context, Result, bail, ensure};
use ds_config::ds41;
use ds_cuda::{
    COMP_KV_BYTES, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, Gb300Device, INDEX_K_BYTES,
    PinnedArena, Sm120Mesh, StreamPriority, UvaPinnedBuf, WIN_KV_BYTES, check_cuda, ffi,
};
use ds_engram::EngramHasher;
use ds_weights::SafetensorsStore;
use half::bf16;
use rayon::prelude::*;
use tracing::info;

use self::arena_color::{
    ArenaPlan, ArenaSlice, decode_indexer_row_tile_plan, plan_prefill_arena_with_partials,
    plan_scratch_arena,
};

/// Global water-filling `HBM3e` routed-expert budget across all 40 hidden layers (`40 * 321 = 12,840`).
/// Sized for GB300 (`249.5 GiB` `HBM3e`) after the 438 MiB colored-arena reclaim so `128/128` HBM
/// `DSpark-5` experts, `M=8192` prefill scratch + `G=4` layer-major group slots (`>= 2.0 GiB` reserve),
/// and all post-boot CUDA Graphs fit with `~2.25 GiB` free headroom.
pub(crate) const HBM_HOT_EXPERTS_TARGET: usize =
    ds41::NUM_HIDDEN_LAYERS * ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER.saturating_sub(9);

/// Estimated `HBM3e` bytes for all 40 backbone layers' non-routed weights (`MLA`, shared `MLP`,
/// router, norms, indexer, compressor, `Engram`) loaded alongside routed experts.
const HBM_BACKBONE_DENSE_ESTIMATE_BYTES: usize = 7 * 1024 * 1024 * 1024;

/// Explicit `HBM3e` reserve kept free after the 40 backbone layers finish loading:
/// covers `128/128` `DSpark-5` `MTP` experts + dense (`~7.5 GiB`), dual 1M `RoPE` (`~0.1 GiB`),
/// 32k/slot hot `MLA` `KV` + decode scratch (`~3.1 GiB`), `M=8192` prefill scratch + staging
/// (`~1.5 GiB`), and CUDA graph capture + safety margin (`~0.8 GiB`).
#[cfg(test)]
const HBM_POST_BACKBONE_RESERVE_BYTES: usize = 13 * 1024 * 1024 * 1024;

/// Computes the safe routed-expert `HBM3e` budget from live `device.mem_info()` measured after
/// `embed`/`norm`/`head` weights are loaded, capped at [`HBM_HOT_EXPERTS_TARGET`].
#[cfg(test)]
pub(crate) fn compute_hbm_expert_budget(free_after_head_bytes: usize) -> usize {
    let reserved = HBM_BACKBONE_DENSE_ESTIMATE_BYTES + HBM_POST_BACKBONE_RESERVE_BYTES;
    let avail_for_experts = free_after_head_bytes.saturating_sub(reserved);
    (avail_for_experts / EXP_STRIDE).min(HBM_HOT_EXPERTS_TARGET)
}

/// Hard SM103 single-GPU kernel batch bound (`ARGMAX_MAX_M = 64` in `ds_moe.cu` and 64-entry
/// shared-memory grouping tables in `ds_moe.cu` / `ds_megakernel.cu` / `ds_cublaslt.cu`).
pub const MAX_RUNNER_TOKENS: usize = 64;

/// Maximum local per-GPU sequence slots under arbitrary-N DP-Attention (`2048 × 4 = 8192` on 4 GPUs!).
pub const DP_MAX_LOCAL_BATCH: usize = 2048;

/// Maximum tokens per large-chunk prefill step (`PrefillScratch` sized up to M=8192 with graceful
/// HBM-checked fallback to 4096/2048/512, keeping >= 384 MiB reserve & >= 2x4 cold-staging banks!).
pub const PREFILL_MAX_M: usize = 8192;

/// Sub-strip token width for attention, Engram, shared expert, and cuBLASLt GEMMs inside
/// `forward_real_prefill_large` (`2048` saturates Blackwell Tensor Cores at full MFU while cutting
/// the colored transient prefill arena from `960 MiB` -> `223 MiB` on multi-GPU `EP=N`!).
pub const PREFILL_ATTN_STRIP_M: usize = 2048;
/// Trailing token cap for `DSpark` KV seeding on large prefill chunks (covers `WINDOW_RING_CAP`).
const PREFILL_DSPARK_TAIL_M: usize = 512;

/// Compact rolling per-layer prefill sliding-window ring capacity: `8448` (`66 * 128`, `4.25 MiB/GPU`)
/// covers `SLIDING_WINDOW` (`128`) plus `PREFILL_MAX_M` (`8192`) for Wave 39B 8K / CP4 prefill,
/// and stays an exact multiple of `128` (`PREFIX_WIN_BLOCK`, 66 blocks) with zero wraparound!
const PREFILL_WIN_RING: usize = 8448;

/// Wave 38A: Dedicated non-owner mirror slots per GPU for Mirrored-KV Narrow `TP=2/4` decode.
pub(crate) const NARROW_MAX_SLOTS: usize = 32;

/// Wave 38A: Gate for Mirrored-KV Narrow `TP=2/4` decode (`SAGE_NARROW_TP`, default ON).
#[inline]
pub(crate) fn narrow_tp_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_NARROW_TP")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Wave 58A / 69A: Gate for decoupled DP Super-Batch (`local_step_cap = 2048`,
/// `attn_strip_cap = 2048` when `est_post_weight_free_gib >= 10.5` else `1536`,
/// `dp_max_global_b = 8192`) on 4x 96 GiB GPUs while keeping `window_kv` slots at `1024/GPU`
/// (`SAGE_DP_SUPERBATCH`, default ON; set `=0` to revert to legacy `dp_max_global_b = 4096`).
#[inline]
pub(crate) fn dp_superbatch_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DP_SUPERBATCH")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Wave 69A: Optional override for per-GPU transient attention & `DSpark` arena strip capacity
/// (`SAGE_ATTN_STRIP_CAP`, e.g. `1024`, `1280`, `1536`, `2048`, clamped to `slot_stride..=step_cap`).
#[inline]
pub(crate) fn dp_attn_strip_cap_env() -> Option<usize> {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("SAGE_ATTN_STRIP_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
    })
}

/// Wave 58A / 69A decoupled per-rank capacity breakdown for DP-Attention startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DpSuperbatchCaps {
    /// Canonical KV slots owned per GPU (`<= 1024` on 4x 96 GiB; `window_kv` & `comp_state` stride base).
    pub local_max_slots: usize,
    /// Local KV slot table stride (`local_max_slots + narrow_max_slots + 1` in DP mode).
    pub slot_stride: usize,
    /// Per-GPU step token capacity (`2048` in DP superbatch mode, else `slot_stride`).
    pub local_step_cap: usize,
    /// Per-GPU attention/DSpark transient arena strip capacity (`2048` when post-weight free
    /// VRAM `>= 10.5 GiB` or `1536` for `9.5..10.5 GiB` -> single-wave `C=1024 K=5` & `b=8192`).
    pub attn_strip_cap: usize,
    /// Global tokens across all GPUs in one `MoE` super-batch (`8192` in DP superbatch mode).
    pub dp_max_global_b: usize,
    /// Whether Wave 58A superbatch decoupling is active.
    pub enabled: bool,
}

/// Pure helper computing Wave 58A / 69A decoupled `(local_max_slots, slot_stride, local_step_cap,
/// attn_strip_cap, dp_max_global_b)` for arbitrary cluster VRAM & GPU count.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure sizing helper taking DP-Attention enable and Wave 58A env override booleans"
)]
#[must_use]
pub(crate) fn compute_dp_superbatch_caps(
    dp_attn_enabled: bool,
    ep_size: usize,
    lmb: usize,
    vram_lmb_cap: usize,
    narrow_max_slots: usize,
    est_post_weight_free_gib: f64,
    superbatch_env: bool,
) -> DpSuperbatchCaps {
    compute_dp_superbatch_caps_with_strip_override(
        dp_attn_enabled,
        ep_size,
        lmb,
        vram_lmb_cap,
        narrow_max_slots,
        est_post_weight_free_gib,
        superbatch_env,
        None,
    )
}

/// Pure helper computing Wave 58A / 69A decoupled DP super-batch capacities with an optional
/// `SAGE_ATTN_STRIP_CAP` override (clamped to `slot_stride..=step_cap`).
#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "pure sizing helper taking DP-Attention enable, Wave 58A superbatch gate, and optional strip override"
)]
#[must_use]
pub(crate) fn compute_dp_superbatch_caps_with_strip_override(
    dp_attn_enabled: bool,
    ep_size: usize,
    lmb: usize,
    vram_lmb_cap: usize,
    narrow_max_slots: usize,
    est_post_weight_free_gib: f64,
    superbatch_env: bool,
    strip_cap_override: Option<usize>,
) -> DpSuperbatchCaps {
    if !dp_attn_enabled {
        return DpSuperbatchCaps {
            local_max_slots: lmb,
            slot_stride: lmb,
            local_step_cap: lmb,
            attn_strip_cap: lmb,
            dp_max_global_b: lmb,
            enabled: false,
        };
    }
    let slot_stride = lmb + narrow_max_slots + 1;
    let enabled =
        superbatch_env && vram_lmb_cap >= 1024 && lmb >= 512 && est_post_weight_free_gib >= 9.5;
    if enabled {
        let step_cap = DP_MAX_LOCAL_BATCH
            .min(dp_attn::DP_MAX_GLOBAL_TOKENS / ep_size.max(1))
            .max(slot_stride);
        // Wave 69A: Raising `attn_strip_cap` from `1280 -> 2048` costs only `+54.09 MiB/GPU`
        // in the colored transient arena (`+0.63 MiB/GPU` in `DsparkState`; `+18.24 MiB/GPU`
        // for `1280 -> 1536`), unlocking single-wave `C=1024 K=5` (`1536`) and single-wave
        // `C=2048 K=3` / `C=4096 K=1` (`2048`) without touching KV cache capacity.
        let default_strip_cap = if est_post_weight_free_gib >= 10.5 {
            2048
        } else {
            1536
        };
        let strip_cap = strip_cap_override
            .unwrap_or(default_strip_cap)
            .clamp(slot_stride, step_cap);
        let dp_max_global_b = (step_cap * ep_size).min(dp_attn::DP_MAX_GLOBAL_TOKENS);
        DpSuperbatchCaps {
            local_max_slots: lmb,
            slot_stride,
            local_step_cap: step_cap,
            attn_strip_cap: strip_cap,
            dp_max_global_b,
            enabled: true,
        }
    } else {
        let dp_max_global_b = (lmb * ep_size).min(dp_attn::DP_MAX_GLOBAL_TOKENS);
        DpSuperbatchCaps {
            local_max_slots: lmb,
            slot_stride,
            local_step_cap: slot_stride,
            attn_strip_cap: slot_stride,
            dp_max_global_b,
            enabled: false,
        }
    }
}

/// Wave 38A / Wave 39B: Per-global-slot replica metadata for an active Mirrored-KV Narrow `TP=2/4` sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NarrowMirrorEntry {
    /// Offset in `0..narrow_max_slots`; actual local slot on non-owner ranks is `mirror_base + mirror_idx`.
    pub mirror_idx: usize,
    /// Exclusive next token position mirrored across all ranks (`[0..synced_pos)` is bit-identical).
    pub synced_pos: usize,
    /// Per-slot minimum valid decoder SWA position mirrored onto non-owner ranks.
    pub dec_min_win_pos: usize,
    /// Wave 39B: Inclusive..exclusive token range `[lo, hi)` whose `ratio = 2` (`paged_kv[0..3]`)
    /// compressed KV pages are guaranteed mapped & exclusively writable (`refcount == 1`) on ALL ranks.
    pub writable_r2: (usize, usize),
    /// Wave 39B: Inclusive..exclusive token range `[lo, hi)` whose `ratio = 1` (`paged_kv[3]`)
    /// compressed KV pages are guaranteed mapped & exclusively writable (`refcount == 1`) on ALL ranks.
    pub writable_r1: (usize, usize),
}

impl NarrowMirrorEntry {
    /// Resets cached per-rank writable KV page bounds (called on alloc/resync/reset).
    #[inline]
    pub(crate) fn reset_writable(&mut self) {
        self.writable_r2 = (0, 0);
        self.writable_r1 = (0, 0);
    }

    /// Exclusive upper bound across all 4 KV sources (`min(writable_r2.1, writable_r1.1)`).
    #[cfg(test)]
    #[inline]
    pub(crate) fn writable_until_pos(&self) -> usize {
        self.writable_r2.1.min(self.writable_r1.1)
    }

    /// Returns `true` iff every KV source that will write at `pos` already has an exclusively
    /// writable (`refcount == 1`) page mapped on ALL ranks.
    #[inline]
    pub(crate) fn covers_pos(&self, pos: usize, need_r2: bool, need_r1: bool) -> bool {
        let ok_r2 = !need_r2 || (pos >= self.writable_r2.0 && pos < self.writable_r2.1);
        let ok_r1 = !need_r1 || (pos >= self.writable_r1.0 && pos < self.writable_r1.1);
        ok_r2 && ok_r1
    }

    /// Records that the page(s) written at `pos` are now mapped & exclusively writable on ALL ranks.
    #[inline]
    pub(crate) fn mark_pos_writable(&mut self, pos: usize, wrote_r2: bool, wrote_r1: bool) {
        #[inline]
        fn extend_range(range: &mut (usize, usize), lo: usize, hi: usize) {
            if range.0 == range.1 {
                *range = (lo, hi);
            } else if lo <= range.1 && hi >= range.0 {
                range.0 = range.0.min(lo);
                range.1 = range.1.max(hi);
            } else {
                *range = (lo, hi);
            }
        }
        if wrote_r2 {
            let p2 = 2 * KV_PAGE_SIZE;
            let lo = (pos / p2) * p2;
            extend_range(&mut self.writable_r2, lo, lo + p2);
        }
        if wrote_r1 {
            let p1 = KV_PAGE_SIZE;
            let lo = (pos / p1) * p1;
            extend_range(&mut self.writable_r1, lo, lo + p1);
        }
    }
}

/// Wave 38A: Coordinator-owned mirror slot pool and `Wide -> Narrow` hysteresis tracker.
#[derive(Debug)]
pub(crate) struct NarrowMirrorPool {
    /// Indexed by `global_slot`.
    pub(crate) entries: Vec<Option<NarrowMirrorEntry>>,
    /// Free offsets in `0..narrow_max_slots` (popped from back -> lowest index first).
    pub(crate) free_list: Vec<usize>,
    /// Base local slot index (`= real_local_cap`) for non-owner mirrors on every rank.
    pub(crate) mirror_base: usize,
    /// Maximum concurrently mirrored slots (`NARROW_MAX_SLOTS` when DP+EP2/4, else `0`).
    pub(crate) max_slots: usize,
    /// Consecutive eligible steps before `Wide -> Narrow` P2P consolidation (`H = 4`).
    pub(crate) consolidate_streak: u8,
}

impl NarrowMirrorPool {
    pub(crate) fn new(max_global_slots: usize, mirror_base: usize, max_slots: usize) -> Self {
        let mut free_list = Vec::with_capacity(max_slots);
        for i in (0..max_slots).rev() {
            free_list.push(i);
        }
        Self {
            entries: vec![None; max_global_slots],
            free_list,
            mirror_base,
            max_slots,
            consolidate_streak: 0,
        }
    }

    /// Number of currently allocated mirror slots.
    #[inline]
    pub(crate) fn active_count(&self) -> usize {
        self.max_slots.saturating_sub(self.free_list.len())
    }

    /// True if at least one global slot currently holds a non-owner mirror slot.
    #[inline]
    pub(crate) fn has_active(&self) -> bool {
        self.active_count() > 0
    }

    /// Allocates (or returns existing) local mirror slot index (`mirror_base + mirror_idx`) for `global_slot`.
    pub(crate) fn alloc(&mut self, global_slot: usize) -> Option<usize> {
        if global_slot >= self.entries.len() {
            return None;
        }
        if let Some(e) = self.entries[global_slot] {
            return Some(self.mirror_base + e.mirror_idx);
        }
        let idx = self.free_list.pop()?;
        self.entries[global_slot] = Some(NarrowMirrorEntry {
            mirror_idx: idx,
            synced_pos: 0,
            dec_min_win_pos: 0,
            writable_r2: (0, 0),
            writable_r1: (0, 0),
        });
        Some(self.mirror_base + idx)
    }

    /// Reads the mirror entry for `global_slot`, if mirrored.
    #[inline]
    pub(crate) fn get(&self, global_slot: usize) -> Option<&NarrowMirrorEntry> {
        self.entries.get(global_slot)?.as_ref()
    }

    /// Mutably accesses the mirror entry for `global_slot`, if mirrored.
    #[inline]
    pub(crate) fn get_mut(&mut self, global_slot: usize) -> Option<&mut NarrowMirrorEntry> {
        self.entries.get_mut(global_slot)?.as_mut()
    }

    /// Releases `global_slot`'s mirror entry and returns its local mirror slot index (`mirror_base + mirror_idx`).
    pub(crate) fn release(&mut self, global_slot: usize) -> Option<usize> {
        let e = self.entries.get_mut(global_slot)?.take()?;
        self.free_list.push(e.mirror_idx);
        Some(self.mirror_base + e.mirror_idx)
    }

    /// Releases all active mirror entries and returns every freed local mirror slot index (`mirror_base + mirror_idx`).
    pub(crate) fn clear_all(&mut self) -> Vec<usize> {
        let mut released = Vec::with_capacity(self.active_count());
        for slot in &mut self.entries {
            if let Some(e) = slot.take() {
                released.push(self.mirror_base + e.mirror_idx);
            }
        }
        self.free_list.clear();
        for i in (0..self.max_slots).rev() {
            self.free_list.push(i);
        }
        released
    }

    /// Returns the local mirror slot index (`mirror_base + mirror_idx`) for `global_slot` on `my_rank`
    /// when `my_rank != owner_rank`, or `None` for the owner rank / unmirrored slot.
    #[inline]
    pub(crate) fn mirror_slot_for(
        &self,
        global_slot: usize,
        owner_rank: usize,
        my_rank: usize,
    ) -> Option<usize> {
        if my_rank == owner_rank {
            return None;
        }
        self.get(global_slot)
            .map(|e| self.mirror_base + e.mirror_idx)
    }

    /// Returns the local KV slot index to use on `my_rank` for `global_slot`:
    /// `owner_local_slot` on `owner_rank`, or the allocated mirror slot on non-owner ranks.
    #[inline]
    pub(crate) fn rank_local_slot(
        &self,
        global_slot: usize,
        owner_rank: usize,
        owner_local_slot: usize,
        my_rank: usize,
    ) -> Option<usize> {
        if my_rank == owner_rank {
            Some(owner_local_slot)
        } else {
            self.mirror_slot_for(global_slot, owner_rank, my_rank)
        }
    }

    /// Marks `global_slot`'s mirror entry as synchronized through `synced_pos` with `dec_min_win_pos`.
    #[inline]
    pub(crate) fn set_synced(
        &mut self,
        global_slot: usize,
        synced_pos: usize,
        dec_min_win_pos: usize,
    ) {
        if let Some(e) = self.get_mut(global_slot) {
            e.synced_pos = synced_pos;
            e.dec_min_win_pos = dec_min_win_pos;
            e.reset_writable();
        }
    }

    /// Evicts idle mirror entries NOT present in `keep_gslots` until at least `need_free` slots are available,
    /// returning the local mirror slot indices to release on all ranks.
    pub(crate) fn evict_idle_for(&mut self, keep_gslots: &[usize], need_free: usize) -> Vec<usize> {
        let mut released = Vec::new();
        if self.free_list.len() >= need_free {
            return released;
        }
        for (gslot, slot) in self.entries.iter_mut().enumerate() {
            if self.free_list.len() >= need_free {
                break;
            }
            if slot.is_some()
                && !keep_gslots.contains(&gslot)
                && let Some(e) = slot.take()
            {
                self.free_list.push(e.mirror_idx);
                released.push(self.mirror_base + e.mirror_idx);
            }
        }
        released
    }
}

/// Number of CED encoder layers (`0..=20`, covering all 4 MLA compressed KV sources `[2, 8, 14, 20]`).
/// Only these 21 layers are stored in per-128-token `WindowBlock` prefix snapshots (~1.42 MiB/block);
/// consumer SWA layers (`21..39`) are recovered via bounded replay.
pub(crate) const ENC_SWA_LAYERS: usize = 21;

/// DeepInfer-style YOCO decoder SWA bounded-replay suffix length (`>= 140` = 128-token SWA window
/// + 12-token backtracking/DSpark margin, rounded up to a 16-token Tensor Core tile multiple).
pub(crate) const YOCO_PREFILL_KEEP_TOKENS: usize = 144;

/// YOCO prefill execution plan for one chunk `[start_pos .. start_pos + k)` of a `prompt_len` request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct YocoPrefillPlan {
    /// Layers executed in this chunk (`21` for non-terminal encoder-only chunks, else `n_layers`).
    pub active_layers: usize,
    /// Token offset inside `[0..k)` where decoder layers (`21..39`) start executing (`0` or `k - dec_k`).
    pub dec_off: usize,
    /// Number of tokens processed by decoder layers (`21..39`), `0` when `active_layers <= ENC_SWA_LAYERS`.
    pub dec_k: usize,
}

/// Computes the exact YOCO CED prefill plan:
/// - Non-terminal chunks strictly before the trailing `WINDOW_RING_CAP` tokens skip decoder layers
///   `21..39` completely (`active_layers = 21`).
/// - Terminal / single chunks with `k > YOCO_PREFILL_KEEP_TOKENS` (and no full-40-layer snapshot target
///   requiring earlier decoder tokens) run encoder layers `0..=20` on all `k` tokens and compact
///   decoder layers `21..39` to the trailing `YOCO_PREFILL_KEEP_TOKENS` (`144`) tokens via SWA bounded replay.
#[must_use]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "single terminal-chunk flag mirroring the caller's `is_final` parameter"
)]
pub(crate) fn prefill_yoco_decoder_window(
    start_pos: usize,
    k: usize,
    prompt_len: usize,
    is_final: bool,
    shared_target: Option<usize>,
    n_layers: usize,
) -> YocoPrefillPlan {
    if n_layers <= ENC_SWA_LAYERS {
        return YocoPrefillPlan {
            active_layers: n_layers,
            dec_off: 0,
            dec_k: 0,
        };
    }
    let effective_end = shared_target.map_or(prompt_len, |t| t.min(prompt_len));
    let is_real_shared = shared_target.is_some_and(|t| t.saturating_add(1) < prompt_len);
    let encoder_only =
        !is_final && start_pos.saturating_add(k).saturating_add(WINDOW_RING_CAP) <= effective_end;
    if encoder_only {
        return YocoPrefillPlan {
            active_layers: ENC_SWA_LAYERS,
            dec_off: k,
            dec_k: 0,
        };
    }
    if !is_real_shared && k > YOCO_PREFILL_KEEP_TOKENS {
        let dec_k = YOCO_PREFILL_KEEP_TOKENS;
        YocoPrefillPlan {
            active_layers: n_layers,
            dec_off: k - dec_k,
            dec_k,
        }
    } else {
        YocoPrefillPlan {
            active_layers: n_layers,
            dec_off: 0,
            dec_k: k,
        }
    }
}

/// Maximum cold Grace-UVA experts staged per HBM ping-pong bank (`up to 3 ring banks x 16 experts`).
const PREFILL_STAGE_MAX_PER_BANK: usize = 16;
const PREFILL_STAGE_MAX_BANKS: usize = 3;
/// HBM safety headroom kept strictly free after `PrefillScratch` + cold staging for CUDA graphs/runtime.
const PREFILL_HBM_RESERVE_BYTES: usize = 384 * 1024 * 1024;
/// Maximum consecutive large prefill chunks coalesced into one layer-major prompt group.
pub const MAX_PREFILL_GROUP: usize = 4;
/// Minimum `HBM3e` headroom strictly preserved after allocating `PrefillGroupSlot`s.
pub const PREFILL_GROUP_HBM_RESERVE_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Maximum decode/draft batch size eligible for the Blackwell MXFP8 progressive `lm_head`
/// (`1024` rows covers `204`-stream `block=5` draft chunks (`1020` rows) AND `256`-stream `K=3`
/// verify recompute chunks (`768` rows) so both hit 2x-faster MXFP8 `lm_head`).
pub const PROGRESSIVE_LM_HEAD_MAX_M: usize = 1024;
/// Maximum candidate survivors per row before Pass 3 automatically falls back to exact full-vocab BF16.
pub const PROGRESSIVE_LM_HEAD_MAX_CANDS: usize = 1_024;
/// Minimum `HBM3e` headroom strictly preserved after allocating `ProgressiveLmHeadMxfp8` (legacy single-GPU helper).
pub const PROGRESSIVE_LM_HEAD_HBM_RESERVE_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Minimum post-KV GDDR7 headroom preserved when auto-enabling certified-exact MXFP8 `lm_head` (`SAGE_CERT_LM_HEAD`).
pub const CERT_LM_HEAD_HBM_RESERVE_BYTES: usize = 512 * 1024 * 1024;
/// Minimum post-KV GDDR7 headroom preserved when auto-enabling MXFP4 greedy DSpark draft `lm_head` (`SAGE_DSPARK_MXFP4_HEAD`).
pub const DSPARK_MXFP4_HEAD_HBM_RESERVE_BYTES: usize = 384 * 1024 * 1024;
/// Local Top-K candidate count per draft row for Wave 32C fused Top-K DSpark Markov argmax.
pub const DSPARK_MARKOV_TOPK: usize = 256;

/// Total GDDR7 bytes required for a packed MXFP4-E2M1 DSpark draft `lm_head` shard `[local_vocab, hidden / 2]`
/// plus its Blackwell 128x4 swizzled UE8M0 block-32 scale buffer.
#[must_use]
pub const fn dspark_mxfp4_head_hbm_bytes(local_vocab: usize, hidden: usize) -> usize {
    let w_bytes = local_vocab * (hidden / 2);
    let sf_bytes = ds_cuda::progressive_lm_head_mxfp8_scale_bytes(local_vocab, hidden);
    w_bytes + sf_bytes
}

/// Returns `true` iff `free_hbm_bytes` can allocate `needed_bytes` for the MXFP8 progressive
/// `lm_head` while keeping at least `PROGRESSIVE_LM_HEAD_HBM_RESERVE_BYTES` (2 GiB) free.
#[must_use]
pub const fn should_alloc_progressive_lm_head(free_hbm_bytes: usize, needed_bytes: usize) -> bool {
    match needed_bytes.checked_add(PROGRESSIVE_LM_HEAD_HBM_RESERVE_BYTES) {
        Some(required) => free_hbm_bytes >= required,
        None => false,
    }
}

/// Returns `true` iff a decode step can safely use the certified-exact MXFP8 progressive `lm_head`
/// without needing full-vocab `scratch.logits` (greedy, unmasked, `1 <= b <= 16`).
#[must_use]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure decode-step eligibility predicate mirroring the caller's greedy and mask booleans"
)]
pub const fn is_progressive_lm_head_eligible(
    b: usize,
    is_greedy: bool,
    has_logit_mask: bool,
) -> bool {
    b >= 1 && b <= PROGRESSIVE_LM_HEAD_MAX_M && is_greedy && !has_logit_mask
}

/// Returns `true` iff main-backbone certified-exact MXFP8 `lm_head` (`LmHeadMode::ProgressiveMxfp8Greedy`)
/// is explicitly enabled via `SAGE_CERT_LM_HEAD=1|true` (default OFF: on SM120 `b <= 16`, native sharded
/// BF16 `lm_head` is faster on the main backbone while `dspark.rs` reuses `self.progressive_lm_head`
/// independently for lossless 2x-cheaper MXFP8 draft `lm_head`).
#[must_use]
pub(super) fn cert_lm_head_backbone_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_CERT_LM_HEAD").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Returns `true` iff lossless DSpark MXFP8 draft `lm_head` (`SAGE_DSPARK_MXFP8_HEAD`, default ON,
/// `=0`/`false` disables) is enabled; matches `dspark::dspark_use_mxfp8_lm_head`.
#[must_use]
pub(super) fn dspark_mxfp8_head_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DSPARK_MXFP8_HEAD")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Output readout mode for Layer 39 `lm_head` in `record_layer_post_moe_opts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LmHeadMode {
    /// Full native BF16 `lm_head` -> `scratch.logits` + `ds_argmax_f32`.
    FullLogitsArgmax,
    /// Full native BF16 `lm_head` -> `scratch.logits` + fused `DSpark` rejection sampling (`k_drafts` in `1..=7`).
    DsparkRejectReuse { k_drafts: usize },
    /// Certified-exact Blackwell tcgen05 MXFP8 coarse + exact BF16 refine -> `scratch.out_ids`
    /// (greedy unmasked `M = 1..=16`; falls back to `FullLogitsArgmax` if not allocated).
    ProgressiveMxfp8Greedy,
    /// Arbitrary-N vocab-sharded greedy argmax with 8-byte/row P2P reduce -> `scratch.out_ids`
    /// (skips full-vocab PCIe gather for greedy unmasked `M = 1..=64` on `ep_size > 1`!).
    ShardedGreedyArgmax,
}

/// Persistent Blackwell SM103 MXFP8 coarse weight plane + reusable workspace for certified-exact
/// progressive `lm_head` selection (~656 MiB `HBM3e` for DeepSeek-V4.1 `129280 x 5120`).
#[derive(Debug)]
pub struct ProgressiveLmHeadMxfp8 {
    /// FP8-E4M3FN coarse weights `[vocab, hidden]`.
    pub w_mxfp8: DeviceBuf<u8>,
    /// Blackwell 128x4 swizzled UE8M0 block-32 scales `[pad_vocab * pad_k]`.
    pub w_scale_swizzled: DeviceBuf<u8>,
    /// Interleaved `(||w - w_hat||_2, ||w_hat||_2)` per vocab row `[vocab * 2]`.
    pub w_row_meta: DeviceBuf<f32>,
    /// Per-row exact activation L2 norms `[PROGRESSIVE_LM_HEAD_MAX_M]`.
    pub ws_x_norm: DeviceBuf<f32>,
    /// Per-row exact activation MXFP8 quantization error L2 norms `[PROGRESSIVE_LM_HEAD_MAX_M]`.
    pub ws_x_err: DeviceBuf<f32>,
    /// Per-row interleaved `(||x||_2, ||x - x_hat||_2)` (`float2[PROGRESSIVE_LM_HEAD_MAX_M]`) for P2P progressive `lm_head`.
    pub ws_x_meta: DeviceBuf<f32>,
    /// Per-row ordered-u32 certified lower-bound floor `[PROGRESSIVE_LM_HEAD_MAX_M]`.
    pub ws_floor_key: DeviceBuf<u32>,
    /// Coarse BF16 logits from cuBLASLt MXFP8 GEMM `[PROGRESSIVE_LM_HEAD_MAX_M, vocab]`.
    pub ws_coarse_bf16: DeviceBuf<u16>,
    /// Surviving candidate vocab IDs `[PROGRESSIVE_LM_HEAD_MAX_M, PROGRESSIVE_LM_HEAD_MAX_CANDS]`.
    pub ws_cand_ids: DeviceBuf<u32>,
    /// Per-row surviving candidate count `[PROGRESSIVE_LM_HEAD_MAX_M]`.
    pub ws_cand_count: DeviceBuf<u32>,
}

impl ProgressiveLmHeadMxfp8 {
    /// Total `HBM3e` bytes required for the persistent MXFP8 coarse plane + workspace.
    #[must_use]
    pub const fn hbm_bytes(vocab: usize, hidden: usize) -> usize {
        let scale_bytes = ds_cuda::progressive_lm_head_mxfp8_scale_bytes(vocab, hidden);
        let w_bytes = vocab * hidden;
        let meta_bytes = vocab * 2 * 4;
        let max_m = PROGRESSIVE_LM_HEAD_MAX_M;
        let workspace_bytes = max_m * (4 + 4 + 8 + 4 + 4)
            + max_m * vocab * 2
            + max_m * PROGRESSIVE_LM_HEAD_MAX_CANDS * 4;
        w_bytes + scale_bytes + meta_bytes + workspace_bytes
    }

    /// Allocate and pack the MXFP8 coarse plane from native BF16 `head_weight` on `stream`.
    ///
    /// # Errors
    ///
    /// Returns an error if any HBM allocation or CUDA pack kernel fails.
    pub fn pack_from_bf16(
        head_weight: &DeviceBuf<u16>,
        vocab: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let scale_bytes = ds_cuda::progressive_lm_head_mxfp8_scale_bytes(vocab, hidden);
        let mut w_mxfp8 = DeviceBuf::<u8>::alloc(vocab * hidden)?;
        let mut w_scale_swizzled = DeviceBuf::<u8>::alloc(scale_bytes)?;
        let mut w_row_meta = DeviceBuf::<f32>::alloc(vocab * 2)?;
        check_cuda(
            // SAFETY: all buffers are newly allocated with exact sizes for `[vocab, hidden]` and outlive `stream`.
            unsafe {
                ffi::ds_progressive_lm_head_pack_mxfp8_bf16(
                    head_weight.as_ptr(),
                    w_mxfp8.as_mut_ptr(),
                    w_scale_swizzled.as_mut_ptr(),
                    w_row_meta.as_mut_ptr(),
                    count_i32(vocab),
                    count_i32(hidden),
                    stream.raw(),
                )
            },
            "pack_progressive_lm_head_mxfp8",
        )?;
        let max_m = PROGRESSIVE_LM_HEAD_MAX_M;
        Ok(Self {
            w_mxfp8,
            w_scale_swizzled,
            w_row_meta,
            ws_x_norm: DeviceBuf::<f32>::alloc(max_m)?,
            ws_x_err: DeviceBuf::<f32>::alloc(max_m)?,
            ws_x_meta: DeviceBuf::<f32>::alloc(max_m * 2)?,
            ws_floor_key: DeviceBuf::<u32>::alloc(max_m)?,
            ws_coarse_bf16: DeviceBuf::<u16>::alloc(max_m * vocab)?,
            ws_cand_ids: DeviceBuf::<u32>::alloc(max_m * PROGRESSIVE_LM_HEAD_MAX_CANDS)?,
            ws_cand_count: DeviceBuf::<u32>::alloc(max_m)?,
        })
    }
}

/// Choose how many `PrefillGroupSlot`s (`0` or `2..=MAX_PREFILL_GROUP`) fit in `free_hbm_bytes`
/// while strictly keeping at least `PREFILL_GROUP_HBM_RESERVE_BYTES` free on NUMA Node 1.
#[must_use]
pub(crate) fn choose_prefill_group_capacity(
    free_hbm_bytes: usize,
    per_slot_hbm_bytes: usize,
) -> usize {
    if per_slot_hbm_bytes == 0 {
        return 0;
    }
    let avail = free_hbm_bytes.saturating_sub(PREFILL_GROUP_HBM_RESERVE_BYTES);
    let n = (avail / per_slot_hbm_bytes).min(MAX_PREFILL_GROUP);
    if n >= 2 { n } else { 0 }
}

/// One planned chunk inside a layer-major multi-chunk prefill group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillGroupChunkPlan {
    /// Starting token position of this chunk in the prompt.
    pub start_pos: usize,
    /// Number of tokens in this chunk (`64..=max_chunk` for multi-chunk groups).
    pub len: usize,
    /// Whether this chunk reaches the final prompt token (`start_pos + len >= plen`).
    pub is_final: bool,
    /// YOCO encoder/decoder layer span for this chunk.
    pub yoco: YocoPrefillPlan,
    /// Whether this chunk needs `DSpark` tail KV seeding.
    pub need_dspark_seed: bool,
}

/// Plan `1..=max_group` consecutive large prefill chunks for layer-major execution.
///
/// Invariants:
/// - Under decode contention (`has_decode_contention`), caps group size to `<= 2` so interactive
///   decode ITL stays bounded while still halving cold-expert NVLink-C2C DMA.
/// - Never mixes a small `< 64` CUDA-Graph tail chunk into a multi-chunk group.
/// - Allows at most one chunk needing `DSpark` tail KV seeding per group (so `dspark_main_hidden`
///   never collides).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "pure group-planning function taking the exact prompt, chunking, YOCO, and contention parameters"
)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "single contention flag mirroring scheduler `has_decode` boolean"
)]
pub(crate) fn plan_prefill_group(
    cur: usize,
    stop_at: usize,
    plen: usize,
    max_chunk: usize,
    max_group: usize,
    shared_target: Option<usize>,
    n_layers: usize,
    has_decode_contention: bool,
) -> Vec<PrefillGroupChunkPlan> {
    let rem0 = stop_at.saturating_sub(cur);
    if rem0 == 0 || max_chunk == 0 {
        return Vec::new();
    }
    let cap_group = if has_decode_contention {
        max_group.min(2)
    } else {
        max_group
    }
    .clamp(1, MAX_PREFILL_GROUP);

    let mut out = Vec::with_capacity(cap_group);
    let mut pos = cur;
    let mut has_dspark_chunk = false;

    while out.len() < cap_group {
        let rem = stop_at.saturating_sub(pos);
        if rem == 0 {
            break;
        }
        let k = if rem >= 64 && max_chunk >= 64 {
            rem.min(max_chunk)
        } else {
            // Small chunk (<64): only valid as a standalone G=1 fallback.
            if !out.is_empty() {
                break;
            }
            let cap = max_chunk.clamp(1, 16);
            let c = rem.min(cap);
            1usize << (usize::BITS - 1 - c.leading_zeros())
        };
        if !out.is_empty() && k < 64 {
            break;
        }
        let is_final = pos.saturating_add(k) >= plen;
        let yoco = prefill_yoco_decoder_window(pos, k, plen, is_final, shared_target, n_layers);
        let encoder_only = yoco.active_layers <= ENC_SWA_LAYERS && n_layers > ENC_SWA_LAYERS;
        let need_dspark_seed = !encoder_only
            && (is_final || prefill_chunk_needs_dspark_seed(pos, k, plen, shared_target));
        if !out.is_empty() && need_dspark_seed && has_dspark_chunk {
            break;
        }
        has_dspark_chunk |= need_dspark_seed;
        out.push(PrefillGroupChunkPlan {
            start_pos: pos,
            len: k,
            is_final,
            yoco,
            need_dspark_seed,
        });
        pos = pos.saturating_add(k);
        if is_final || k < 64 {
            break;
        }
    }
    out
}

/// One unique active cold Grace-UVA expert in the merged union across a layer-major chunk group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UnionColdExpert {
    /// Routed expert ID (`0..N_ROUTED_EXPERTS`).
    pub expert_id: i32,
    /// Per-chunk contiguous tile range `[tile_start, tile_end)` in that chunk's `moe_group_ws`
    /// (`(0, 0)` when that chunk did not route any tokens to this expert).
    pub tiles: [(i32, i32); MAX_PREFILL_GROUP],
}

/// Merge up to `MAX_PREFILL_GROUP` sorted `cold_meta_uva` buffers into a strictly ascending union
/// of unique active cold experts so each cold expert is DMA-ed over NVLink-C2C ONCE per layer.
#[must_use]
pub(crate) fn merge_cold_expert_routes(
    cold_metas: &[&[i32]],
    n_routed: usize,
) -> Vec<UnionColdExpert> {
    let g_count = cold_metas.len().min(MAX_PREFILL_GROUP);
    let mut curs = [0usize; MAX_PREFILL_GROUP];
    let mut lens = [0usize; MAX_PREFILL_GROUP];
    for g in 0..g_count {
        let meta = cold_metas[g];
        if meta.len() > 3 * n_routed {
            lens[g] = idx_usize(meta[0].max(0)).min(n_routed);
        }
    }
    let mut union = Vec::with_capacity(n_routed);
    loop {
        let mut min_e: Option<i32> = None;
        for g in 0..g_count {
            if curs[g] < lens[g] {
                let e = cold_metas[g][1 + curs[g]];
                min_e = Some(match min_e {
                    Some(cur) => cur.min(e),
                    None => e,
                });
            }
        }
        let Some(e_id) = min_e else {
            break;
        };
        let mut tiles = [(0i32, 0i32); MAX_PREFILL_GROUP];
        for g in 0..g_count {
            if curs[g] < lens[g] && cold_metas[g][1 + curs[g]] == e_id {
                let u = curs[g];
                let ts = cold_metas[g][1 + n_routed + u];
                let te = cold_metas[g][1 + 2 * n_routed + u];
                if te > ts {
                    tiles[g] = (ts, te);
                }
                curs[g] += 1;
            }
        }
        union.push(UnionColdExpert {
            expert_id: e_id,
            tiles,
        });
    }
    union
}

/// Compute the contiguous `[tile_start, tile_end)` range for `chunk_idx` across a staged batch of
/// `UnionColdExpert`s, or `None` if `chunk_idx` routed zero tokens to every expert in `batch`.
#[must_use]
pub(crate) fn batch_chunk_tile_range(
    batch: &[UnionColdExpert],
    chunk_idx: usize,
) -> Option<(i32, i32)> {
    if chunk_idx >= MAX_PREFILL_GROUP {
        return None;
    }
    let mut range: Option<(i32, i32)> = None;
    for entry in batch {
        let (ts, te) = entry.tiles[chunk_idx];
        if te > ts {
            range = Some(match range {
                None => (ts, te),
                Some((r_s, r_e)) => {
                    debug_assert_eq!(
                        r_e, ts,
                        "sorted cold_meta_uva must yield contiguous tile ranges per staged batch"
                    );
                    (r_s, te)
                }
            });
        }
    }
    range
}

/// Sliding-window KV ring capacity (`192 >= SLIDING_WINDOW (128) - 1 + MAX_RUNNER_TOKENS (64)`).
/// Prevents ring-slot overwrite collisions during causal multi-token prefill/verify chunks
/// (Sarathi `<= 64`, 2-Wave YOCO `half <= 64`, `Copy-Draft k = 31`, `DSpark K = 7`) while
/// saving `+1,387 MiB/GPU` vs `256` at `local_max_batch = 1024`!
pub const WINDOW_RING_CAP: usize = 192;

/// Even-pair compressor state ring capacity (`32` even pairs = `64` consecutive tokens).
/// Kept at `32` (power-of-2 bitmask matching `ds_norm_rope.cu`) so odd-start `Copy-Draft k = 31`
/// (`vlen = 32`, touching 17 distinct pairs in one launch) stays 100% race-free!
pub const COMP_STATE_RING: usize = 32;

/// Full native DeepSeek-V4.1-Flash-1214 per-request context window (`1,048,576` tokens = 1M).
/// Backed by demand-paged ATS-coherent Grace-C2C UVA native `BF16` compressed MLA KV + Indexer K
/// (4 KV source layers `[2, 8, 14, 20]`, ratios `[2, 2, 2, 1]` = 3.125 GiB per full 1M stream,
/// 50.0 GiB virtual across 16 concurrent slots, 0 `HBM3e` cost, zero extra quantization), full 1M
/// `YaRN` + SW `RoPE` tables, and exact Layer-20 two-level candidate block pre-filtering.
pub const GB300_ACTUAL_MAX_CONTEXT_TOKENS: usize = 1_048_576;

/// Parallel `YaRN` `RoPE` interleaved `(cos, sin)` builder directly into 1.8 TB/s GDDR7 `DeviceBuf<f32>`.
#[expect(
    clippy::too_many_arguments,
    reason = "the RoPE precompute needs the head dim, the token count, the slot base, the base and the stream in one call site"
)]
fn precompute_yarn_cos_sin_gddr7(
    rope_dim: usize,
    max_pos: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    stream: &CudaStream,
) -> Result<DeviceBuf<f32>> {
    let half = rope_dim / 2;
    let mut freqs = vec![0.0f32; half];
    for (i, freq) in freqs.iter_mut().enumerate() {
        *freq = 1.0 / base.powf(size_f32(2 * i) / size_f32(rope_dim));
    }
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            size_f32(rope_dim)
                * (size_f32(original_seq_len) / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min(size_f32(rope_dim - 1));
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((size_f32(i) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }

    let mut host = vec![0.0f32; max_pos * rope_dim];
    host.par_chunks_exact_mut(rope_dim)
        .enumerate()
        .for_each(|(pos, row)| {
            let p = size_f32(pos);
            for i in 0..half {
                let theta = p * freqs[i];
                row[i * 2] = theta.cos();
                row[i * 2 + 1] = theta.sin();
            }
        });
    let dev = DeviceBuf::from_slice(&host, stream)?;
    stream.sync()?;
    Ok(dev)
}

pub(crate) fn validate_forward_step_inputs(
    token_ids: &[u32],
    pos_ids: &[i32],
    max_batch: usize,
    max_pos_len: usize,
) -> Result<()> {
    let n_tokens = token_ids.len();
    ensure!(
        n_tokens > 0,
        "runner forward_step requires n_tokens > 0 (got 0)"
    );
    ensure!(
        n_tokens <= MAX_RUNNER_TOKENS,
        "runner forward_step n_tokens ({n_tokens}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
    );
    ensure!(
        n_tokens <= max_batch,
        "runner forward_step n_tokens ({n_tokens}) exceeds runner max_batch ({max_batch})"
    );
    ensure!(
        pos_ids.len() == n_tokens,
        "runner forward_step pos_ids.len() ({}) != token_ids.len() ({n_tokens})",
        pos_ids.len()
    );
    for (i, &tid) in token_ids.iter().enumerate() {
        ensure!(
            id_usize(tid) < ds41::VOCAB_SIZE,
            "runner forward_step token_ids[{i}] ({tid:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
    }
    for (i, &pos) in pos_ids.iter().enumerate() {
        ensure!(
            pos >= 0 && idx_usize(pos) < max_pos_len,
            "runner forward_step pos_ids[{i}] ({pos}) out of bounds [0, {max_pos_len})"
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the paged-KV step needs its row shape, positions, KV table and stream in one call site, and a struct would add a hot-path allocation"
)]
pub(crate) fn validate_forward_real_step_inputs(
    token_ids: &[u32],
    pos_ids: &[i32],
    seq_slots: &[i32],
    engram_histories: &[[i64; 3]],
    temperatures: &[f32],
    top_ps: &[f32],
    max_batch: usize,
    max_seq_len: usize,
) -> Result<()> {
    let n_tokens = token_ids.len();
    ensure!(
        n_tokens > 0,
        "runner forward_real_step requires n_tokens > 0 (got 0)"
    );
    ensure!(
        n_tokens <= MAX_RUNNER_TOKENS,
        "runner forward_real_step n_tokens ({n_tokens}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
    );
    ensure!(
        n_tokens <= max_batch,
        "runner forward_real_step n_tokens ({n_tokens}) exceeds runner max_batch ({max_batch})"
    );
    ensure!(
        pos_ids.len() == n_tokens,
        "runner forward_real_step pos_ids.len() ({}) != token_ids.len() ({n_tokens})",
        pos_ids.len()
    );
    ensure!(
        seq_slots.len() == n_tokens,
        "runner forward_real_step seq_slots.len() ({}) != token_ids.len() ({n_tokens})",
        seq_slots.len()
    );
    ensure!(
        engram_histories.len() == n_tokens,
        "runner forward_real_step engram_histories.len() ({}) != token_ids.len() ({n_tokens})",
        engram_histories.len()
    );
    ensure!(
        temperatures.len() == n_tokens,
        "runner forward_real_step temperatures.len() ({}) != token_ids.len() ({n_tokens})",
        temperatures.len()
    );
    ensure!(
        top_ps.len() == n_tokens,
        "runner forward_real_step top_ps.len() ({}) != token_ids.len() ({n_tokens})",
        top_ps.len()
    );
    for (i, &tid) in token_ids.iter().enumerate() {
        ensure!(
            id_usize(tid) < ds41::VOCAB_SIZE,
            "runner forward_real_step token_ids[{i}] ({tid:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
    }
    for (i, &slot) in seq_slots.iter().enumerate() {
        ensure!(
            slot >= 0 && idx_usize(slot) < max_batch,
            "runner forward_real_step seq_slots[{i}] ({slot}) out of bounds [0, {max_batch})"
        );
    }
    for (i, &pos) in pos_ids.iter().enumerate() {
        ensure!(
            pos >= 0 && idx_usize(pos) < max_seq_len,
            "runner forward_real_step pos_ids[{i}] ({pos}) out of bounds [0, {max_seq_len})"
        );
    }
    Ok(())
}

#[derive(Debug)]
/// Wave 61A (Moonshot B): WHT-16 rotated NVFP4 (`E2M1` + Blackwell 128x4 swizzled `VEC16_UE4M3`)
/// dense weight materialized from an `MXFP8` checkpoint tensor at boot time.
pub struct Nvfp4Wht16Weight {
    /// `[N, K/2]` packed `E2M1` WHT-16 rotated weights.
    pub weight: DeviceBuf<u8>,
    /// Blackwell 128x4 swizzled `VEC16_UE4M3` scale factors (`ds_nvfp4_swizzled_scale_bytes(n, k)`).
    pub scale_swizzled: DeviceBuf<u8>,
    /// Post-GEMM scalar multiplier (`1.0 / scale_mult = 0.0625`) undoing the UE4M3 prescale.
    pub alpha: f32,
}

/// Wave 61A / Wave 68 (`SAGE_DENSE_WHT16_NVFP4`): selects which backbone dense projections are
/// converted to WHT-16 rotated NVFP4 at boot time (default `Off` for safe A/B testing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseWht16Nvfp4Mode {
    /// Disabled (`0` / unset / `false`): 0 extra VRAM, 100% bit-identical MXFP8 baseline.
    Off,
    /// Convert only `shared_w13` + `shared_w2` on all 40 backbone layers (`shared`).
    Shared,
    /// Convert `shared_w13` + `shared_w2` + `wo_b` on all 40 backbone layers (`wo`).
    Wo,
    /// Convert `shared_w13` + `shared_w2` + `wo_b` + `wq_b` on all 40 backbone layers (`1` / `true` / `all`).
    All,
    /// Wave 68: Convert `shared_w13` + `shared_w2` + `wo_b` + `wq_b` + `wq_a_kv` + `wo_a` (`full`).
    Full,
}

impl DenseWht16Nvfp4Mode {
    /// Parses `SAGE_DENSE_WHT16_NVFP4` value (`0`/`false`/`off`, `shared`, `wo`, `1`/`true`/`all`, `full`).
    /// Default: `Off` (100% native checkpoint MXFP8 dense projections). Opt in via `shared`, `wo`,
    /// `all`/`1`, or `full` (`wq_a_kv` + `wq_b` + `wo_a` + `wo_b` + `shared_w13` + `shared_w2`
    /// backed by fused MLA-epilogue WHT-16 NVFP4, 1-call strided-batched `wo_a`, and SM120 custom
    /// `smallm` NVFP4 for `M <= 32`).
    #[must_use]
    fn parse(raw: Option<&str>) -> Self {
        let Some(s) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
            return Self::Off;
        };
        if s == "0"
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("off")
            || s.eq_ignore_ascii_case("no")
        {
            Self::Off
        } else if s.eq_ignore_ascii_case("shared") {
            Self::Shared
        } else if s.eq_ignore_ascii_case("wo") {
            Self::Wo
        } else if s == "1"
            || s.eq_ignore_ascii_case("true")
            || s.eq_ignore_ascii_case("on")
            || s.eq_ignore_ascii_case("all")
        {
            Self::All
        } else if s.eq_ignore_ascii_case("full") {
            Self::Full
        } else {
            tracing::warn!(
                raw = s,
                "Unrecognized SAGE_DENSE_WHT16_NVFP4 value; defaulting to off"
            );
            Self::Off
        }
    }

    /// Resolves `SAGE_DENSE_WHT16_NVFP4` from the process environment.
    #[must_use]
    fn from_env() -> Self {
        let raw = std::env::var("SAGE_DENSE_WHT16_NVFP4").ok();
        Self::parse(raw.as_deref())
    }

    #[must_use]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shared => "shared",
            Self::Wo => "wo",
            Self::All => "all",
            Self::Full => "full",
        }
    }

    #[must_use]
    const fn convert_shared(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[must_use]
    const fn convert_wo(self) -> bool {
        matches!(self, Self::Wo | Self::All | Self::Full)
    }

    #[must_use]
    const fn convert_wq(self) -> bool {
        matches!(self, Self::All | Self::Full)
    }

    #[must_use]
    const fn convert_wq_a_kv(self) -> bool {
        matches!(self, Self::Full)
    }

    #[must_use]
    const fn convert_wo_a(self) -> bool {
        matches!(self, Self::Full)
    }

    /// Conservative GDDR7 byte estimate across 40 backbone layers for routed-expert budgeting.
    #[must_use]
    const fn estimated_extra_vram_bytes(self, full_shared: bool, ep_size: usize) -> usize {
        let shared_div = if full_shared || ep_size <= 1 {
            1
        } else {
            ep_size
        };
        // Per-layer NVFP4 + swizzled UE4M3 scales (40 layers):
        // shared_w13 (12.66 MiB) + shared_w2 (6.33 MiB) = ~760 MiB full
        let shared_bytes = (760 * 1024 * 1024) / shared_div;
        // wo_b [5120, 8192]: 22.5 MiB/layer * 40 = 900 MiB
        let wo_bytes = 900 * 1024 * 1024;
        // wq_b [32768, 1280]: 22.5 MiB/layer * 40 = 900 MiB
        let wq_bytes = 900 * 1024 * 1024;
        // wq_a_kv [1792, 5120]: 4.92 MiB/layer * 40 = ~197 MiB
        let wq_a_kv_bytes = 197 * 1024 * 1024;
        // wo_a [8192, 4096]: 18.0 MiB/layer * 40 = 720 MiB
        let wo_a_bytes = 720 * 1024 * 1024;
        match self {
            Self::Off => 0,
            Self::Shared => shared_bytes,
            Self::Wo => shared_bytes + wo_bytes,
            Self::All => shared_bytes + wo_bytes + wq_bytes,
            Self::Full => shared_bytes + wo_bytes + wq_bytes + wq_a_kv_bytes + wo_a_bytes,
        }
    }

    /// Wave 64A / Wave 68: Conservative GDDR7 byte estimate reclaimed across 40 backbone layers when
    /// `SAGE_DENSE_WHT16_DROP_FP8=1` frees duplicate MXFP8 `weight`/`scale`/`scale_swizzled`
    /// buffers immediately after boot-converting them to WHT-16 NVFP4.
    /// `all` drops `~4.59 GiB/GPU` (net `-2.09 GiB/GPU`); `full` drops `~6.22 GiB/GPU` (net `-2.83 GiB/GPU`).
    #[must_use]
    const fn estimated_dropped_fp8_bytes(self, full_shared: bool, ep_size: usize) -> usize {
        let shared_div = if full_shared || ep_size <= 1 {
            1
        } else {
            ep_size
        };
        // Per-layer MXFP8 + 2D scale + swizzled scale (40 layers):
        // shared_w13 (23.22 MiB) + shared_w2 (11.61 MiB) = ~1,393 MiB full
        let shared_bytes = (1_393 * 1024 * 1024) / shared_div;
        // wo_b [5120, 8192]: 41.29 MiB/layer * 40 = ~1,651 MiB
        let wo_bytes = 1_651 * 1024 * 1024;
        // wq_b [32768, 1280]: 41.29 MiB/layer * 40 = ~1,651 MiB
        let wq_bytes = 1_651 * 1024 * 1024;
        // wq_a_kv [1792, 5120]: 9.03 MiB/layer * 40 = ~361 MiB
        let wq_a_kv_bytes = 361 * 1024 * 1024;
        // wo_a [8192, 4096]: 33.03 MiB/layer * 40 = ~1,321 MiB
        let wo_a_bytes = 1_321 * 1024 * 1024;
        match self {
            Self::Off => 0,
            Self::Shared => shared_bytes,
            Self::Wo => shared_bytes + wo_bytes,
            Self::All => shared_bytes + wo_bytes + wq_bytes,
            Self::Full => shared_bytes + wo_bytes + wq_bytes + wq_a_kv_bytes + wo_a_bytes,
        }
    }
}

/// Wave 64A: Opt-in (`SAGE_DENSE_WHT16_DROP_FP8=1|true`, default OFF) to reclaim duplicate
/// MXFP8 dense weight buffers (`weight`, `scale`, `scale_swizzled`) immediately after converting
/// them to WHT-16 NVFP4 under `SAGE_DENSE_WHT16_NVFP4`. Reclaims `~6.22 GiB/GPU` (net `-2.83
/// GiB/GPU`) under `SAGE_DENSE_WHT16_NVFP4=full` (`4.99M -> 10.94M` pure-GDDR7 KV tokens).
#[must_use]
pub(super) fn dense_wht16_drop_fp8_env() -> bool {
    static DROP_FP8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DROP_FP8.get_or_init(|| {
        std::env::var("SAGE_DENSE_WHT16_DROP_FP8").is_ok_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
        })
    })
}

/// Wave 61A: Minimum GEMM row count `M` for dispatching to SM120 WHT-16 NVFP4 cuBLASLt.
/// Below `64` rows (`C=1..8`), custom warp-specialized `smallm` MXFP8 / fused `wo_a->wo_b`
/// kernels stay strictly faster; for `M >= 64` (`C >= 16..4096`), SM120 NVFP4 delivers
/// 1.58x-1.91x e2e throughput (override via `SAGE_DENSE_WHT16_MIN_M`).
#[must_use]
pub(super) fn dense_wht16_nvfp4_min_m() -> usize {
    static MIN_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_M.get_or_init(|| {
        std::env::var("SAGE_DENSE_WHT16_MIN_M")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .max(2)
    })
}

/// Wave 70A: Target GPU buffer pinned into the GB202 persisting L2 cache window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum L2PersistTarget {
    /// Paged compressed KV pool for YOCO source 3 (`scratch.paged_kv[3].compress_kv_pool`, fallback to last).
    Kv3,
    /// Paged indexer K pool for YOCO source 3 (`scratch.paged_kv[3].index_k_pool`, fallback to last).
    Kv3Idx,
    /// Graph-colored transient activation arena (`scratch._transient_arena`).
    Arena,
    /// `DSpark` sliding-window KV ring (`dspark.window_kv`, if loaded).
    DsparkWin,
}

impl L2PersistTarget {
    #[must_use]
    pub(super) fn parse(raw: Option<&str>) -> Self {
        let Some(raw) = raw else {
            return Self::Kv3;
        };
        let s = raw.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("kv3") {
            Self::Kv3
        } else if s.eq_ignore_ascii_case("kv3_idx") {
            Self::Kv3Idx
        } else if s.eq_ignore_ascii_case("arena") {
            Self::Arena
        } else if s.eq_ignore_ascii_case("dspark_win") {
            Self::DsparkWin
        } else {
            tracing::warn!(
                raw = s,
                "Unrecognized SAGE_L2_PERSIST_TARGET value; defaulting to kv3"
            );
            Self::Kv3
        }
    }

    #[must_use]
    fn from_env() -> Self {
        let raw = std::env::var("SAGE_L2_PERSIST_TARGET").ok();
        Self::parse(raw.as_deref())
    }

    #[must_use]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Kv3 => "kv3",
            Self::Kv3Idx => "kv3_idx",
            Self::Arena => "arena",
            Self::DsparkWin => "dspark_win",
        }
    }
}

/// Wave 70A: Parses `SAGE_L2_PERSIST_MIB` (default `0` = off; opt-in e.g. `64` for 128K `C=1`
/// YOCO KV pinning `+12.6%`, trading off global L2 capacity for dense/high-C batches).
#[must_use]
pub(super) fn parse_l2_persist_mib(raw: Option<&str>) -> usize {
    let Some(raw) = raw else {
        return 0;
    };
    let s = raw.trim();
    if s.is_empty() {
        return 0;
    }
    s.parse::<usize>().unwrap_or(0)
}

#[must_use]
fn l2_persist_mib_from_env() -> usize {
    let raw = std::env::var("SAGE_L2_PERSIST_MIB").ok();
    parse_l2_persist_mib(raw.as_deref())
}

/// Wave 70A: Configures GB202 persisting L2 cache set-aside and stream access policy windows
/// on compute streams (`stream`, `aux_stream`, `gc_compute_stream`, `gc_aux_stream`), leaving
/// `swap_stream` and `gc_comm_stream` untouched. Must run before any warmup or CUDA Graph capture.
fn configure_persisting_l2(
    device: &Gb300Device,
    ep_rank: usize,
    scratch: &ScratchBuffers,
    dspark: Option<&DsparkState>,
    compute_streams: &[Option<&CudaStream>],
) -> Result<()> {
    let persist_mib = l2_persist_mib_from_env();
    if persist_mib == 0 {
        return Ok(());
    }
    let target = L2PersistTarget::from_env();
    let req_bytes = persist_mib.saturating_mul(1024 * 1024);
    let (set_b, max_persist, max_win) = device.set_persisting_l2_bytes(req_bytes)?;
    if set_b == 0 {
        if ep_rank == 0 {
            info!(
                persist_mib,
                target = target.as_str(),
                max_persist_mib = format_args!("{:.2}", size_f64(max_persist) / (1024.0 * 1024.0)),
                "Persisting L2 cache unavailable on device; skipping access policy window"
            );
        }
        return Ok(());
    }
    let target_buf: Option<(*mut std::ffi::c_void, usize)> = match target {
        L2PersistTarget::Kv3 => scratch
            .paged_kv
            .get(3)
            .or_else(|| scratch.paged_kv.last())
            .map(|pkv| {
                (
                    pkv.compress_kv_pool.as_ptr().cast_mut().cast(),
                    pkv.compress_kv_pool.len(),
                )
            }),
        L2PersistTarget::Kv3Idx => scratch
            .paged_kv
            .get(3)
            .or_else(|| scratch.paged_kv.last())
            .map(|pkv| {
                (
                    pkv.index_k_pool.as_ptr().cast_mut().cast(),
                    pkv.index_k_pool.len(),
                )
            }),
        L2PersistTarget::Arena => Some((
            scratch._transient_arena.as_ptr().cast_mut().cast(),
            scratch._transient_arena.len(),
        )),
        L2PersistTarget::DsparkWin => dspark.map(|dsp| {
            (
                dsp.window_kv.as_ptr().cast_mut().cast(),
                dsp.window_kv.len(),
            )
        }),
    };
    let Some((base_ptr, buf_bytes)) = target_buf else {
        if ep_rank == 0 {
            info!(
                target = target.as_str(),
                set_mib = format_args!("{:.2}", size_f64(set_b) / (1024.0 * 1024.0)),
                "Persisting L2 target buffer not present; skipping access policy window"
            );
        }
        return Ok(());
    };
    let win_bytes = buf_bytes.min(max_win);
    if win_bytes == 0 || base_ptr.is_null() {
        return Ok(());
    }
    let hit_ratio = (size_f32(set_b) / size_f32(win_bytes)).clamp(0.0, 1.0);
    for st in compute_streams.iter().flatten() {
        st.set_l2_access_policy_window(base_ptr, win_bytes, hit_ratio)?;
    }
    if ep_rank == 0 {
        info!(
            target = target.as_str(),
            req_mib = persist_mib,
            set_mib = format_args!("{:.2}", size_f64(set_b) / (1024.0 * 1024.0)),
            max_persist_mib = format_args!("{:.2}", size_f64(max_persist) / (1024.0 * 1024.0)),
            max_win_mib = format_args!("{:.2}", size_f64(max_win) / (1024.0 * 1024.0)),
            buf_mib = format_args!("{:.2}", size_f64(buf_bytes) / (1024.0 * 1024.0)),
            win_mib = format_args!("{:.2}", size_f64(win_bytes) / (1024.0 * 1024.0)),
            hit_ratio = format_args!("{hit_ratio:.4}"),
            "Configured GB202 persisting L2 cache window"
        );
    }
    Ok(())
}

#[derive(Debug)]
/// One FP8 (E4M3) block-scaled weight with its Blackwell-swizzled `UE8M0` scale view.
pub struct Fp8Weight {
    /// `[N, K]` `F8_E4M3`
    pub weight: DeviceBuf<u8>,
    /// `[N/32, K/32]` `F8_E8M0`
    pub scale: DeviceBuf<u8>,
    /// Blackwell 128x4 swizzled `VEC32_UE8M0` for cuBLASLt tcgen05!
    pub scale_swizzled: DeviceBuf<u8>,
    /// Wave 61A: Optional boot-converted WHT-16 rotated NVFP4 twin (`SAGE_DENSE_WHT16_NVFP4`).
    pub nvfp4_wht16: Option<Nvfp4Wht16Weight>,
    /// `N` rows of the `[N, K]` `FP8` weight.
    pub n: usize,
    /// `K` cols of the `[N, K]` `FP8` weight.
    pub k: usize,
}

impl Fp8Weight {
    /// Returns the WHT-16 NVFP4 twin when it should be dispatched for `m` rows:
    /// always (`m >= 1`) when the original MXFP8 weight was dropped (`SAGE_DENSE_WHT16_DROP_FP8=1`),
    /// or when `m >= dense_wht16_nvfp4_min_m()`.
    #[must_use]
    #[inline]
    pub(super) fn nvfp4_for_m(&self, m: usize) -> Option<&Nvfp4Wht16Weight> {
        if self.weight.is_empty() || m >= dense_wht16_nvfp4_min_m() {
            self.nvfp4_wht16.as_ref()
        } else {
            None
        }
    }
}

// Exact 256-byte-aligned contiguous layout for ONE MXFP4 routed expert (18,800,640 bytes, 0 padding!)
const EXP_W1_BYTES: usize = ds41::MOE_INTERMEDIATE_SIZE * (ds41::HIDDEN_SIZE / 2); // 5,898,240
const EXP_W1_SC_BYTES: usize = ds41::MOE_INTERMEDIATE_SIZE * (ds41::HIDDEN_SIZE / 32); // 368,640
const EXP_W2_BYTES: usize = ds41::HIDDEN_SIZE * (ds41::MOE_INTERMEDIATE_SIZE / 2); // 5,898,240
const EXP_W2_SC_BYTES: usize = ds41::HIDDEN_SIZE * (ds41::MOE_INTERMEDIATE_SIZE / 32); // 368,640
const EXP_W3_BYTES: usize = EXP_W1_BYTES;
const EXP_W3_SC_BYTES: usize = EXP_W1_SC_BYTES;

const EXP_W1_OFF: usize = 0;
const EXP_W1_SC_OFF: usize = EXP_W1_OFF + EXP_W1_BYTES;
const EXP_W2_OFF: usize = EXP_W1_SC_OFF + EXP_W1_SC_BYTES;
const EXP_W2_SC_OFF: usize = EXP_W2_OFF + EXP_W2_BYTES;
const EXP_W3_OFF: usize = EXP_W2_SC_OFF + EXP_W2_SC_BYTES;
const EXP_W3_SC_OFF: usize = EXP_W3_OFF + EXP_W3_BYTES;
const EXP_STRIDE: usize = EXP_W3_SC_OFF + EXP_W3_SC_BYTES; // 18,800,640 B

/// Exact 256-byte-aligned contiguous byte layout for one routed MXFP4 expert slot
/// (full `tp_size = 1`, or Wave 41B TP-sliced `tp_size in {2, 4}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ExpertLayout {
    /// Local expert-TP shard index in `0..tp_size`.
    pub tp_rank: usize,
    /// Expert-TP degree (`1`, `2`, or `4`).
    pub tp_size: usize,
    /// Local intermediate dimension (`2304 / tp_size`: `2304`, `1152`, or `576`).
    pub local_inter: usize,
    /// Byte size of packed `w1` (`[local_inter, 5120/2]`).
    pub w1_bytes: usize,
    /// Byte size of `w1` scales (`[local_inter, 5120/32]`).
    pub w1_sc_bytes: usize,
    /// Byte size of packed `w2` (`[5120, local_inter/2]`).
    pub w2_bytes: usize,
    /// Byte size of `w2` scales (`[5120, local_inter/32]`).
    pub w2_sc_bytes: usize,
    /// Byte size of packed `w3` (`[local_inter, 5120/2]`).
    pub w3_bytes: usize,
    /// Byte size of `w3` scales (`[local_inter, 5120/32]`).
    pub w3_sc_bytes: usize,
    /// Byte offset of `w1` within one expert slot.
    pub w1_off: usize,
    /// Byte offset of `w1` scales within one expert slot.
    pub w1_sc_off: usize,
    /// Byte offset of `w2` within one expert slot.
    pub w2_off: usize,
    /// Byte offset of `w2` scales within one expert slot.
    pub w2_sc_off: usize,
    /// Byte offset of `w3` within one expert slot.
    pub w3_off: usize,
    /// Byte offset of `w3` scales within one expert slot.
    pub w3_sc_off: usize,
    /// Total contiguous byte stride per expert slot.
    pub stride: usize,
}

impl ExpertLayout {
    /// Returns the legacy full un-sliced expert layout (`tp_rank = 0`, `tp_size = 1`).
    #[must_use]
    pub(super) const fn full() -> Self {
        Self::new(0, 1)
    }

    /// Builds the contiguous byte layout for routed-expert TP shard `(tp_rank, tp_size)`.
    ///
    /// # Panics
    ///
    /// Panics if `tp_size` is not in `{1, 2, 4}` or if `tp_rank >= tp_size`.
    #[must_use]
    pub(super) const fn new(tp_rank: usize, tp_size: usize) -> Self {
        assert!(
            tp_size == 1 || tp_size == 2 || tp_size == 4,
            "ExpertLayout::new requires tp_size to be 1, 2, or 4"
        );
        assert!(
            tp_rank < tp_size,
            "ExpertLayout::new requires tp_rank < tp_size"
        );
        let local_inter = ds41::MOE_INTERMEDIATE_SIZE / tp_size;
        let w1_bytes = local_inter * (ds41::HIDDEN_SIZE / 2);
        let w1_sc_bytes = local_inter * (ds41::HIDDEN_SIZE / 32);
        let w2_bytes = ds41::HIDDEN_SIZE * (local_inter / 2);
        let w2_sc_bytes = ds41::HIDDEN_SIZE * (local_inter / 32);
        let w3_bytes = w1_bytes;
        let w3_sc_bytes = w1_sc_bytes;
        let w1_off = 0;
        let w1_sc_off = w1_off + w1_bytes;
        let w2_off = w1_sc_off + w1_sc_bytes;
        let w2_sc_off = w2_off + w2_bytes;
        let w3_off = w2_sc_off + w2_sc_bytes;
        let w3_sc_off = w3_off + w3_bytes;
        let stride = w3_sc_off + w3_sc_bytes;
        Self {
            tp_rank,
            tp_size,
            local_inter,
            w1_bytes,
            w1_sc_bytes,
            w2_bytes,
            w2_sc_bytes,
            w3_bytes,
            w3_sc_bytes,
            w1_off,
            w1_sc_off,
            w2_off,
            w2_sc_off,
            w3_off,
            w3_sc_off,
            stride,
        }
    }
}

/// Parses `SAGE_EXPERT_TP` against `ep_size`, returning the routed-expert TP factor in `{1, 2, 4}`.
///
/// Default (`None` / `""` / `"auto"`): selects `TP=2 × EP=(N/2)` (`local_inter=1152`, 0 half-tile
/// padding waste) on `ep_size >= 4 && ep_size % 2 == 0` (proven fastest across `C=1`, `kvpark30k`,
/// and `C=4096` on 4× RTX PRO 6000 Max-Q), and `1` (`EP=N`) on `< 4` or odd GPU counts.
/// Explicit overrides: `"0"`/`"1"`/`"off"`/`"false"` -> `1` (`EP=N`), `"2"` -> `2`, `"4"` -> `4`,
/// `"true"`/`"on"` -> max legal TP (`4` if divisible by 4, else `2` if even, else `1`).
pub(super) fn parse_expert_tp(raw: Option<&str>, ep_size: usize) -> usize {
    let Some(s) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return if ep_size >= 4 && ep_size.is_multiple_of(2) {
            2
        } else {
            1
        };
    };
    if s.eq_ignore_ascii_case("auto") {
        return if ep_size >= 4 && ep_size.is_multiple_of(2) {
            2
        } else {
            1
        };
    }
    if s == "0"
        || s == "1"
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("no")
    {
        return 1;
    }
    if s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on") {
        return if ep_size >= 4 && ep_size.is_multiple_of(4) {
            4
        } else if ep_size >= 2 && ep_size.is_multiple_of(2) {
            2
        } else {
            1
        };
    }
    if let Ok(v) = s.parse::<usize>()
        && (v == 2 || v == 4)
    {
        if ep_size >= v && ep_size.is_multiple_of(v) {
            return v;
        }
        tracing::warn!(
            raw = s,
            ep_size,
            "SAGE_EXPERT_TP={v} requires ep_size >= {v} and ep_size divisible by {v}; falling back to expert_tp=1"
        );
        return 1;
    }
    tracing::warn!(
        raw = s,
        ep_size,
        "Unrecognized SAGE_EXPERT_TP value; falling back to expert_tp=1"
    );
    1
}

/// Resolves Wave 41B routed-expert TP degree (`1`, `2`, or `4`) from `SAGE_EXPERT_TP`.
pub(super) fn resolve_expert_tp(ep_size: usize) -> usize {
    let raw = std::env::var("SAGE_EXPERT_TP").ok();
    parse_expert_tp(raw.as_deref(), ep_size)
}

#[derive(Debug)]
/// The Engram tables of one source layer (layer 1 or layer 14) in Grace-CPU mmap form.
pub struct EngramLayerWeights {
    /// 0 for layer 1, 1 for layer 14
    pub layer_hash_idx: usize,
    /// `[25600, 6144]` `F8_E4M3`
    pub wkv: Fp8Weight,
    /// `[4, 5120]` `BF16`
    pub q_weight: DeviceBuf<u16>,
    /// `[4, 5120]` `BF16`
    pub k_weight: DeviceBuf<u16>,
}

#[derive(Debug)]
/// The compressed-MLA source projections of one of the four compressed layers (`2`, `8`, `14`, `20`).
pub struct CompressorWeights {
    /// 2 for layers 2,8,14; 1 for layer 20
    pub ratio: usize,
    /// 0..3
    pub kv_src_idx: usize,
    /// `[512, 5120]` `BF16`
    pub wkv: DeviceBuf<u16>,
    /// `[512, 5120]` `BF16` (when ratio == 2)
    pub wgate: Option<DeviceBuf<u16>>,
    /// `[512]` `BF16`
    pub norm: DeviceBuf<u16>,
}

#[derive(Debug)]
/// The Lightning-Indexer weights that pick the top-k KV blocks of one compressed layer.
pub struct IndexerWeights {
    /// `[4096, 1280]` `F8_E4M3`
    pub wq_b: Fp8Weight,
    /// `[32, 5120]` `BF16`
    pub weights_proj: DeviceBuf<u16>,
    /// `[128, 512]` `BF16` (`owns_k` layers 2,8,14,20)
    pub wk: Option<DeviceBuf<u16>>,
    /// `[128]` `BF16`
    pub k_norm: Option<DeviceBuf<u16>>,
    /// 0..3
    pub kv_src_idx: usize,
    /// Compress ratio of the owner layer (2 for layers 2/8/14, 1 for layer 20).
    pub ratio: usize,
}

#[derive(Debug)]
/// Every weight set of one backbone layer: attention, shared expert, `MoE` slabs and the optional/// Engram / compressor / indexer sub-weights.
pub struct LayerWeights {
    /// Model layer index (`0..40`).
    pub layer_id: usize,
    /// 0 for L0..1, 2 for L2..19, 1 for L20..39
    pub compress_ratio: usize,
    /// None for L0..1, Some(0..3) for L2..39
    pub kv_src_idx: Option<usize>,
    /// Engram tables of layers 1 and 14, absent on every other layer.
    pub engram: Option<EngramLayerWeights>,
    /// Compressed MLA source projections, absent on layers 0..1.
    pub compressor: Option<CompressorWeights>,
    /// Indexer weights, absent on layers 0..1.
    pub indexer: Option<IndexerWeights>,
    /// PRe-norm `BF16` weight `[5120]` of the attention branch.
    pub attn_norm: DeviceBuf<u16>,
    /// PRe-norm `BF16` weight `[5120]` of the routed-FFN branch.
    pub ffn_norm: DeviceBuf<u16>,
    /// Hyper-conection mix funtion `F32` of the attention branch.
    pub hc_attn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the attention branch.
    pub hc_attn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the attention branch.
    pub hc_attn_base: DeviceBuf<f32>,
    /// Hyper-conection mix funtion `F32` of the routed-FFN branch.
    pub hc_ffn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the routed-FFN branch.
    pub hc_ffn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the routed-FFN branch.
    pub hc_ffn_base: DeviceBuf<f32>,
    // Attention
    /// Stacked `[1792, 5120]` = [`wq_a`(1280); wkv(512)] for ONE contention-free `GEMM`!
    pub wq_a_kv: Fp8Weight,
    /// QKV `QK`-norm `BF16` weight `[5120]`.
    pub q_norm: DeviceBuf<u16>,
    /// Down projection of the QKV attention branch (`FP8`).
    pub wq_b: Fp8Weight,
    /// KV-norm `BF16` weight `[512]`.
    pub kv_norm: DeviceBuf<u16>,
    /// PRe-computed attention sink logits `F32` `[64]`.
    pub attn_sink: DeviceBuf<f32>,
    /// Up projection of the attention output branch (`FP8`).
    pub wo_a: Fp8Weight,
    /// Down projection of the attention output branch (`FP8`).
    pub wo_b: Fp8Weight,
    /// Wave 39B: Boot-time K-sliced `wo_b` (`[5120, 8192 / ep_size]`, `~413 MiB/GPU` at `EP=4`)
    /// materialized when `dp_attn_enabled && (ep_size == 2 || ep_size == 4) && loaded_uva_experts == 0`
    /// so Narrow TP calls `ds_cublaslt_mxfp8_gemm_bf16` directly with zero kslice stride overhead.
    pub(crate) wo_b_tp: Option<Fp8Weight>,
    // MoE
    /// `[384, 5120]` `BF16`
    pub gate_weight: DeviceBuf<u16>,
    /// `[384]` F32
    pub gate_bias: DeviceBuf<f32>,
    /// Down projection of the shared expert (`FP8`).
    pub shared_w2: Fp8Weight,
    /// Stacked `[4608, 5120]` for ONE cuBLASLt `MXFP8` call!
    pub shared_w13: Fp8Weight,
    /// Wave 38A: Boot-time TP-sliced shared expert down projection (`[5120, 2304 / ep_size]`)
    /// materialized when `dp_shared_full && (ep_size == 2 || ep_size == 4)`.
    pub shared_w2_tp: Option<Fp8Weight>,
    /// Wave 38A: Boot-time TP-sliced shared expert stacked gate+up (`[2 * (2304 / ep_size), 5120]`)
    /// materialized when `dp_shared_full && (ep_size == 2 || ep_size == 4)`.
    pub shared_w13_tp: Option<Fp8Weight>,
    // ONE contiguous HBM slab + ONE contiguous Grace-C2C UVA slab per layer (zero cudaMalloc fragmentation!)
    /// One contiguous `HBM3e` slab holding every hot routed expert of this layer.
    pub hbm_expert_slab: Option<DeviceBuf<u8>>,
    /// One contiguous Grace-`UVa` slab holding every cold routed expert of this layer.
    pub uva_expert_slab: Option<UvaPinnedBuf<u8>>,
    /// Routed expert count of this layer (384 backbone, 128 `DSpark`).
    pub n_routed_experts: usize,
    /// Expert pointer indirection patched per step by `ds_patch_expert_tables`.
    pub expert_ptr_table: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
    /// 6 x u64 = 48B (384-bit HBM residency mask!)
    pub expert_hbm_mask: DeviceBuf<u64>,
    // Zero-stall 2-phase async DMA hot-swap residency state (immutable Grace-UVA shadow backing!)
    /// Expert ids currently resident in `HBM3e`, in pointer-table order.
    pub hbm_ids: Vec<usize>,
    /// [`n_routed_experts`] >=0 if currently in HBM slot, -1 if in UVA
    pub hbm_slot_of: Vec<i16>,
    /// [`n_routed_experts`] immutable Grace-UVA slot for cold+shadow experts (-1 for unbacked hot)
    pub uva_backing_slot: Vec<i16>,
    /// next lazy spare UVA slot for on-demand evicted hot expert backing
    pub uva_next_spare_slot: usize,
    /// total slots allocated in `uva_expert_slab` (cold + spare)
    pub uva_total_slots: usize,
    /// Host-shadow hotness mask of the `HBM3e` experts, one bit per expert.
    pub hbm_mask_host: [u64; 6],
    /// Per-expert `UVa` miss counters driving the hot-swap policy.
    pub uva_miss_hits: Vec<u16>,
    /// Per-expert decayed activity counters driving the hot-swap policy.
    pub expert_activity: Vec<u16>,
    /// Per-expert step stamp of the last access, used for eviction order.
    pub expert_last_seen: Vec<u32>,
    /// `HBM3e` slot below which a resident expert is not candidated for a swap.
    pub swap_floor_slot: usize,
    /// Rotating cursor that keeps eviction fair across the resident experts.
    pub evict_cursor: usize,
}

/// Reusable GPU activation scratch buffers (allocated once at startup -> zero runtime `cudaMalloc`!).
///
/// Transient per-step activation buffers are packed into a single 256-byte-aligned
/// graph-colored `HBM3e` arena (`_transient_arena`) planned and verified by [`arena_color`].
#[derive(Debug)]
pub struct ScratchBuffers {
    /// Local KV slot stride (`local_max_slots + narrow_max_slots + 1` in DP mode; sizes
    /// `window_kv`, `paged_kv`, `comp_*_state`, `d_win_idxs`, and `d_slot_dec_min_win_pos`).
    pub max_batch: usize,
    /// Per-GPU step token capacity (`>= max_batch`; `2048` in Wave 58A DP superbatch mode, sizing
    /// per-token residual/state buffers `h_hc`, `h_norm`, `sub_out`, `cand_blocks`, `d_active_topk_idxs`).
    pub local_step_cap: usize,
    /// Per-GPU transient attention & `DSpark` arena strip capacity (`max_batch <= attn_strip_cap <= local_step_cap`;
    /// `1280` in Wave 58A DP superbatch mode so `C = 1024 x block = 5` drafts in 1 single graphed pass).
    pub attn_strip_cap: usize,
    /// Backing 256-byte-aligned `HBM3e` arena owning all colored transient [`ArenaSlice`]s.
    _transient_arena: DeviceBuf<u8>,
    /// Verified interference-graph coloring plan for `_transient_arena`.
    pub arena_plan: ArenaPlan,
    /// `[B, 4, 5120]`
    pub h_hc: DeviceBuf<u16>,
    /// `[B, 4, 5120]`
    pub h_hc_alt: DeviceBuf<u16>,
    /// `[B, 5120]` (colored transient)
    pub h_flat: ArenaSlice<u16>,
    /// `[B, 5120]`
    pub h_norm: DeviceBuf<u16>,
    /// `[B, 4]`
    pub pre_mix: DeviceBuf<f32>,
    /// `[B, 4]`
    pub post_mix: DeviceBuf<f32>,
    /// `[B, 16]`
    pub comb_mix: DeviceBuf<f32>,
    /// `[B, 4]`
    pub next_pre_mix: DeviceBuf<f32>,
    /// `[B, 1792]` (colored transient)
    pub qr: ArenaSlice<u16>,
    /// `[B, 64 * 512 = 32768]` (colored transient)
    pub q: ArenaSlice<u16>,
    /// `[B, 528]` (colored transient)
    pub kv_cur: ArenaSlice<u8>,
    /// `[B, 32768]` (colored transient)
    pub attn_out: ArenaSlice<u16>,
    /// `[B, 8192]` (colored transient)
    pub o_lora: ArenaSlice<u16>,
    /// `[B, 5120]`
    pub sub_out: DeviceBuf<u16>,
    /// `[B, 384]` (colored transient)
    pub gate_logits: ArenaSlice<f32>,
    /// `[B, 6]` `HBM3e` (zero NVLink-C2C round-trip!)
    pub moe_weights: DeviceBuf<f32>,
    /// `[B, 6]` `HBM3e` (zero NVLink-C2C round-trip!)
    pub moe_indices: DeviceBuf<i32>,
    /// `[B, 4608]` (holds stacked w13 output! colored transient)
    pub ffn_gate: ArenaSlice<u16>,
    /// `[B, 2304]` (colored transient)
    pub ffn_act: ArenaSlice<u16>,
    /// `[B, 6, 2304]` (colored transient)
    pub moe_act: ArenaSlice<u16>,
    /// `[B, 5120]` (colored transient)
    pub sub_out_f32: ArenaSlice<f32>,
    /// [`max_batch` * 6, 5120] deterministic zero-atomic W2 partials (colored transient)
    pub moe_w2_partial_f32: ArenaSlice<f32>,
    /// `[4096]`
    pub moe_group_ws: DeviceBuf<i32>,
    /// `[num_layers, max_batch, WINDOW_RING_CAP, 528]` `MXFP8`
    pub window_kv: DeviceBuf<u8>,
    /// `[B, vocab]` (colored transient; aliases dead indexer/attention buffers at Layer 39)
    pub logits: ArenaSlice<f32>,
    // ATS-coherent Grace-Blackwell NVLink-C2C UVA buffers (ZERO cudaMemcpyAsync per step!)
    /// `[B]`
    pub out_ids: UvaPinnedBuf<u32>,
    /// `[B]` on-GPU top-p/temperature sampler params (0 HBM)
    pub d_sample_temps: UvaPinnedBuf<f32>,
    /// `[B]`
    pub d_sample_top_ps: UvaPinnedBuf<f32>,
    /// `[B]`
    pub d_sample_rng_u: UvaPinnedBuf<f32>,
    /// `[B, ceil(VOCAB_SIZE / 32)]` optional structured-output allowed-token bitmask (Grace UVA, 0 HBM).
    pub d_logit_mask: UvaPinnedBuf<u32>,
    /// `[B]`
    pub d_token_ids: UvaPinnedBuf<u32>,
    /// `[B]`
    pub d_pos_ids: UvaPinnedBuf<i32>,
    /// `[B, 4]`
    pub d_init_pre: DeviceBuf<f32>,
    /// `[B, 8]`
    pub d_win_idxs: DeviceBuf<i32>,
    /// [`num_layers` * 8] ATS Grace-UVA cold miss telemetry
    pub d_layer_uva_miss: UvaPinnedBuf<i32>,
    /// [`num_layers` * 6] ATS 384-bit expert activity mask/layer
    pub d_layer_used_mask: UvaPinnedBuf<u64>,
    // Real full-model inference KV, Engram, Compressor & Indexer buffers
    /// Longest per-row token span the scratch buffers were sized for.
    pub max_seq_len: usize,
    /// `[B]`
    pub d_seq_slots: UvaPinnedBuf<i32>,
    /// `[max_batch]` per-slot minimum valid decoder SWA position (`0` = unmasked; CUDA Graph safe UVA).
    pub d_slot_dec_min_win_pos: UvaPinnedBuf<i32>,
    /// `[B, 128 + 512 = 640]`
    pub d_active_topk_idxs: DeviceBuf<i32>,
    /// `[B, 6144]` x 2 (layers 1 & 14, Grace UVA!)
    pub engram_emb_uva: [UvaPinnedBuf<u16>; 2],
    /// `[2]` ATS-coherent epoch flags for overlapped Engram
    pub d_engram_ready: UvaPinnedBuf<u32>,
    /// `[1]` ATS-coherent expected epoch
    pub d_engram_expected: UvaPinnedBuf<u32>,
    /// `[B, 25600]` (colored transient)
    pub engram_kv_proj: ArenaSlice<u16>,
    /// `[B, 1280]` (colored transient)
    pub qr_norm: ArenaSlice<u16>,
    /// `[B, 512]` (colored transient)
    pub comp_kv_f32: ArenaSlice<f32>,
    /// `[B, 512]` (colored transient)
    pub comp_sc_f32: ArenaSlice<f32>,
    /// `[B, 512]` (colored transient)
    pub comp_latent: ArenaSlice<u16>,
    /// `[B, 128]` (colored transient)
    pub idx_k_raw_f32: ArenaSlice<f32>,
    /// `[B, 4096]` (colored transient)
    pub idx_q_bf16: ArenaSlice<u16>,
    /// `[B, 32]` (colored transient)
    pub idx_w_f32: ArenaSlice<f32>,
    /// `[min(B, 4), max_seq_len]` row-tiled decode indexer scores (`16 MiB` vs `64 MiB`, colored transient)
    pub idx_score_scratch: ArenaSlice<f32>,
    /// `[min(B, 4), max_seq_len / 8]` row-tiled candidate block scores (`2 MiB` vs `8 MiB`, colored transient)
    pub cand_block_scores: ArenaSlice<f32>,
    /// `[B, 2048]` (128 KiB HBM for Layers 20..36, persistent across layers)
    pub cand_blocks: DeviceBuf<i32>,
    /// 4 KV sources in paged Grace ATS/UVA (`compress_kv` FP4-E4M3 + `index_k` MXFP4 + UVA page table).
    pub paged_kv: Vec<PagedKvSource>,
    /// `[524288, 524288, 524288, 1048576]`
    pub compress_max_lens: [usize; 4],
    /// 3 ratio=2 sources: `[B, 32, 512]`
    pub comp_kv_state: Vec<DeviceBuf<f32>>,
    /// 3 ratio=2 sources: `[B, 32, 512]`
    pub comp_sc_state: Vec<DeviceBuf<f32>>,
}

impl ScratchBuffers {
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Allocates the per-step scratch set: activations, paged KV scratch, staging buffers and the
    /// prefill stage banks, in one `HBM3e`/`Uva` budget.
    ///
    /// # Errors
    ///
    /// Fails when `max_batch` leaves `1..=MAX_RUNNER_TOKENS`, and propagates the `HBM3e`/`Uva`
    /// allocator error of any buffer that cannot be sized.
    pub fn alloc(num_layers: usize, max_batch: usize, vocab_size: usize) -> Result<Self> {
        Self::alloc_with_kv_pages(num_layers, max_batch, vocab_size, None)
    }

    /// Allocates per-step scratch buffers with explicit pure-GDDR7 paged KV `unit_pages`
    /// (sources 0..2 get `unit_pages`, source 3 gets `2 * unit_pages`, covering `unit_pages * 512` tokens).
    ///
    /// # Errors
    ///
    /// Fails when `max_batch` leaves `1..=MAX_RUNNER_TOKENS` or any GDDR7/UVA allocation fails.
    pub fn alloc_with_kv_pages(
        num_layers: usize,
        max_batch: usize,
        vocab_size: usize,
        kv_unit_pages: Option<usize>,
    ) -> Result<Self> {
        Self::alloc_with_kv_pages_and_engram_cap(
            num_layers,
            max_batch,
            vocab_size,
            kv_unit_pages,
            max_batch,
        )
    }

    /// Allocates per-step scratch buffers with explicit pure-GDDR7 paged KV `unit_pages` and
    /// portable pinned Engram staging capacity (`engram_cap >= max_batch` for DP-Attention).
    pub fn alloc_with_kv_pages_and_engram_cap(
        num_layers: usize,
        max_batch: usize,
        vocab_size: usize,
        kv_unit_pages: Option<usize>,
        engram_cap: usize,
    ) -> Result<Self> {
        Self::alloc_with_caps(
            num_layers,
            max_batch,
            max_batch,
            max_batch,
            vocab_size,
            kv_unit_pages,
            engram_cap,
        )
    }

    /// Wave 58A: Allocates per-step scratch buffers with decoupled KV slot stride (`max_batch`),
    /// per-GPU step token capacity (`local_step_cap >= max_batch`), and transient attention/DSpark
    /// arena strip capacity (`attn_strip_cap in max_batch..=local_step_cap`).
    ///
    /// # Errors
    ///
    /// Fails when `max_batch` or `local_step_cap` exceeds `DP_MAX_LOCAL_BATCH + 1` or any
    /// GDDR7/UVA allocation fails.
    #[expect(
        clippy::too_many_lines,
        reason = "single linear allocator keeping slot-indexed KV pools, transient arena, and per-token step buffers consistent"
    )]
    pub fn alloc_with_caps(
        num_layers: usize,
        max_batch: usize,
        local_step_cap: usize,
        attn_strip_cap: usize,
        vocab_size: usize,
        kv_unit_pages: Option<usize>,
        engram_cap: usize,
    ) -> Result<Self> {
        ensure!(
            max_batch > 0 && max_batch <= DP_MAX_LOCAL_BATCH + 1,
            "ScratchBuffers::alloc max_batch ({max_batch}) must be in 1..={}",
            DP_MAX_LOCAL_BATCH + 1
        );
        let local_step_max = local_step_cap.max(max_batch);
        let attn_strip_max = attn_strip_cap.clamp(max_batch, local_step_max);
        ensure!(
            local_step_max <= DP_MAX_LOCAL_BATCH + 1,
            "ScratchBuffers::alloc local_step_cap ({local_step_max}) must be in 1..={}",
            DP_MAX_LOCAL_BATCH + 1
        );
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
        let full = num_layers > 1;
        let max_seq_len = if full {
            GB300_ACTUAL_MAX_CONTEXT_TOKENS
        } else {
            128
        };
        let compress_max_lens = [
            max_seq_len / 2,
            max_seq_len / 2,
            max_seq_len / 2,
            max_seq_len,
        ];
        let mut paged_kv = Vec::new();
        let mut comp_kv_state = Vec::new();
        let mut comp_sc_state = Vec::new();
        if full {
            // Default to ~4M tokens (~3.5 GiB pure GDDR7) if caller didn't pass a live-free budget.
            let default_unit_pages = 8192usize;
            let unit_pages = kv_unit_pages.unwrap_or(default_unit_pages).max(128);
            for (src, &clen) in compress_max_lens.iter().enumerate() {
                let max_pages = clen.div_ceil(KV_PAGE_SIZE);
                let num_phys_pages = if src < 3 {
                    unit_pages.min((max_batch + 16) * max_pages)
                } else {
                    (unit_pages * 2).min((max_batch + 16) * max_pages)
                };
                paged_kv.push(PagedKvSource::alloc(
                    max_batch,
                    clen,
                    num_phys_pages,
                    num_phys_pages,
                )?);
                if src < 3 {
                    comp_kv_state.push(DeviceBuf::alloc(
                        max_batch * COMP_STATE_RING * ds41::HEAD_DIM,
                    )?);
                    comp_sc_state.push(DeviceBuf::alloc(
                        max_batch * COMP_STATE_RING * ds41::HEAD_DIM,
                    )?);
                }
            }
        }
        let (arena_plan, aidx) = plan_scratch_arena(attn_strip_max, vocab_size, max_seq_len, full)?;
        let transient_arena = DeviceBuf::<u8>::alloc(arena_plan.total_bytes)?;

        let h_flat = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.h_flat),
            attn_strip_max * d,
        )?;
        let qr = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.qr),
            attn_strip_max * (ds41::Q_LORA_RANK + ds41::HEAD_DIM),
        )?;
        let q = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.q),
            attn_strip_max * q_dim,
        )?;
        let kv_cur = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.kv_cur),
            attn_strip_max * WIN_KV_BYTES,
        )?;
        let attn_out = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.attn_out),
            attn_strip_max.min(1) * q_dim,
        )?;
        let o_lora = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.o_lora),
            attn_strip_max * o_dim,
        )?;
        let gate_logits = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.gate_logits),
            attn_strip_max * ds41::N_ROUTED_EXPERTS,
        )?;
        let ffn_gate = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.ffn_gate),
            attn_strip_max * inter * 2,
        )?;
        let ffn_act = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.ffn_act),
            attn_strip_max * inter,
        )?;
        let moe_act = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.moe_act),
            attn_strip_max * ds41::NUM_EXPERTS_PER_TOK * inter,
        )?;
        let sub_out_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.sub_out_f32),
            attn_strip_max * d,
        )?;
        let moe_w2_partial_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.moe_w2_partial_f32),
            attn_strip_max.min(16) * ds41::NUM_EXPERTS_PER_TOK * d,
        )?;
        let logits = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.logits),
            attn_strip_max.min(64) * vocab_size,
        )?;
        let engram_kv_proj = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.engram_kv_proj),
            aidx.engram_kv_proj_elems,
        )?;
        let qr_norm = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.qr_norm),
            attn_strip_max * ds41::Q_LORA_RANK,
        )?;
        let comp_kv_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.comp_kv_f32),
            attn_strip_max * ds41::HEAD_DIM,
        )?;
        let comp_sc_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.comp_sc_f32),
            attn_strip_max * ds41::HEAD_DIM,
        )?;
        let comp_latent = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.comp_latent),
            attn_strip_max * ds41::HEAD_DIM,
        )?;
        let idx_k_raw_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.idx_k_raw_f32),
            attn_strip_max * ds41::INDEX_HEAD_DIM,
        )?;
        let idx_q_bf16 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.idx_q_bf16),
            attn_strip_max * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM,
        )?;
        let idx_w_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.idx_w_f32),
            attn_strip_max * ds41::INDEX_N_HEADS,
        )?;
        let idx_score_scratch = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.idx_score_scratch),
            aidx.idx_score_elems,
        )?;
        let cand_block_scores = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.cand_block_scores),
            aidx.cand_block_scores_elems,
        )?;

        Ok(Self {
            max_batch,
            local_step_cap: local_step_max,
            attn_strip_cap: attn_strip_max,
            _transient_arena: transient_arena,
            arena_plan,
            h_hc: DeviceBuf::alloc(local_step_max * hc * d)?,
            h_hc_alt: DeviceBuf::alloc(local_step_max * hc * d)?,
            h_flat,
            h_norm: DeviceBuf::alloc(local_step_max * d)?,
            pre_mix: DeviceBuf::alloc(local_step_max * hc)?,
            post_mix: DeviceBuf::alloc(local_step_max * hc)?,
            comb_mix: DeviceBuf::alloc(local_step_max * hc * hc)?,
            next_pre_mix: DeviceBuf::alloc(local_step_max * hc)?,
            qr,
            q,
            kv_cur,
            attn_out,
            o_lora,
            sub_out: DeviceBuf::alloc(local_step_max * d)?,
            gate_logits,
            moe_weights: DeviceBuf::alloc(local_step_max * ds41::NUM_EXPERTS_PER_TOK)?,
            moe_indices: DeviceBuf::alloc(local_step_max * ds41::NUM_EXPERTS_PER_TOK)?,
            ffn_gate,
            ffn_act,
            moe_act,
            sub_out_f32,
            moe_w2_partial_f32,
            moe_group_ws: DeviceBuf::alloc(4096)?,
            window_kv: DeviceBuf::alloc(num_layers * max_batch * WINDOW_RING_CAP * WIN_KV_BYTES)?,
            logits,
            out_ids: UvaPinnedBuf::alloc(local_step_max)?,
            d_sample_temps: UvaPinnedBuf::alloc(local_step_max)?,
            d_sample_top_ps: UvaPinnedBuf::alloc(local_step_max)?,
            d_sample_rng_u: UvaPinnedBuf::alloc(local_step_max)?,
            d_logit_mask: UvaPinnedBuf::alloc(
                max_batch.max(16) * crate::structured::LOGIT_MASK_WORDS,
            )?,
            d_token_ids: UvaPinnedBuf::alloc(local_step_max)?,
            d_pos_ids: UvaPinnedBuf::alloc(local_step_max)?,
            d_init_pre: DeviceBuf::alloc(local_step_max * hc)?,
            d_win_idxs: DeviceBuf::alloc(max_batch * 8)?,
            d_layer_uva_miss: {
                let mut m = UvaPinnedBuf::alloc(num_layers.max(1) * 8)?;
                m.as_mut_slice().fill(-1);
                m
            },
            d_layer_used_mask: {
                let mut u = UvaPinnedBuf::alloc(num_layers.max(1) * 6)?;
                u.as_mut_slice().fill(0);
                u
            },
            max_seq_len,
            d_seq_slots: UvaPinnedBuf::alloc(local_step_max)?,
            d_slot_dec_min_win_pos: {
                let mut d = UvaPinnedBuf::alloc(max_batch)?;
                d.as_mut_slice().fill(0);
                std::sync::atomic::fence(Ordering::Release);
                d
            },
            d_active_topk_idxs: DeviceBuf::alloc(
                local_step_max * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
            )?,
            engram_emb_uva: [
                UvaPinnedBuf::alloc(if full {
                    engram_cap.max(local_step_max) * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM
                } else {
                    1
                })?,
                UvaPinnedBuf::alloc(if full {
                    engram_cap.max(local_step_max) * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM
                } else {
                    1
                })?,
            ],
            d_engram_ready: {
                let mut f = UvaPinnedBuf::alloc(2)?;
                f.as_mut_slice().fill(0);
                f
            },
            d_engram_expected: {
                let mut f = UvaPinnedBuf::alloc(1)?;
                f.as_mut_slice().fill(0);
                f
            },
            engram_kv_proj,
            qr_norm,
            comp_kv_f32,
            comp_sc_f32,
            comp_latent,
            idx_k_raw_f32,
            idx_q_bf16,
            idx_w_f32,
            idx_score_scratch,
            cand_block_scores,
            cand_blocks: DeviceBuf::alloc(if full {
                local_step_max * ds41::CANDIDATE_TOPK_BLOCKS
            } else {
                1
            })?,
            paged_kv,
            compress_max_lens,
            comp_kv_state,
            comp_sc_state,
        })
    }
}

/// Double-buffered Grace UVA pinned input bank for zero-bubble pipelined large-chunk prefill (0 HBM).
#[derive(Debug)]
pub struct PrefillInputBank {
    /// [`max_m`]
    pub d_token_ids: UvaPinnedBuf<u32>,
    /// [`max_m`]
    pub d_pos_ids: UvaPinnedBuf<i32>,
    /// [`max_m`]
    pub d_seq_slots: UvaPinnedBuf<i32>,
    /// [`max_m` * 6144] x 2
    pub engram_emb_uva: [UvaPinnedBuf<u16>; 2],
    /// Event signalled once this bank's staged input has been consumed.
    pub done_ev: CudaEvent,
    /// Reports whether this bank currently holds an in-flight prefill.
    pub in_flight: bool,
}

impl PrefillInputBank {
    fn alloc(max_m: usize) -> Result<Self> {
        Ok(Self {
            d_token_ids: UvaPinnedBuf::alloc(max_m)?,
            d_pos_ids: UvaPinnedBuf::alloc(max_m)?,
            d_seq_slots: UvaPinnedBuf::alloc(max_m)?,
            engram_emb_uva: [
                UvaPinnedBuf::alloc(max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM)?,
                UvaPinnedBuf::alloc(max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM)?,
            ],
            done_ev: CudaEvent::new()?,
            in_flight: false,
        })
    }
}

/// Dedicated reusable large-chunk prefill scratch (`PREFILL_MAX_M = 8192`).
///
/// Packs all per-layer transient activations (attention Q/QR/`o_lora`, Engram projection,
/// compressor/indexer intermediates + 64 MiB/8 MiB indexer score scratch, shared FFN gate,
/// router logits, and routed W2 partials) into a single 256-byte-aligned graph-colored `HBM3e`
/// arena (`_transient_arena`), reclaiming `~369 MiB` at `M = 8192` vs separate allocations.
#[derive(Debug)]
pub struct PrefillScratch {
    /// Largest `M` (prefill strip rows) the prefill scratch was sized for.
    pub max_m: usize,
    /// Strip row count (`M`) the current prefill runs.
    pub strip_m: usize,
    /// Backing 256-byte-aligned `HBM3e` arena owning all colored transient [`ArenaSlice`]s.
    _transient_arena: DeviceBuf<u8>,
    /// Verified interference-graph coloring plan for `_transient_arena`.
    pub arena_plan: ArenaPlan,
    /// `[max_m, 4, 5120]` `BF16` (320 MiB at M=8192). Also aliases `moe_a_f16` `[0..max_m*5120)` and
    /// `moe_act_f16` `[max_m*5120..max_m*(5120+6*2304))` during routed `MoE` when `h_a` is dead!
    pub h_hc: DeviceBuf<u16>,
    /// `[max_m, 4, 5120]`
    pub h_hc_alt: DeviceBuf<u16>,
    /// `[max_m, 5120]`
    pub h_norm: DeviceBuf<u16>,
    /// `[max_m, 4]`
    pub pre_mix: DeviceBuf<f32>,
    /// `[max_m, 4]`
    pub post_mix: DeviceBuf<f32>,
    /// `[max_m, 16]`
    pub comb_mix: DeviceBuf<f32>,
    /// `[max_m, 4]`
    pub next_pre_mix: DeviceBuf<f32>,
    /// `[max_m, 4]`
    pub d_init_pre: DeviceBuf<f32>,
    // Graph-colored transient activation views inside `_transient_arena`:
    /// `[strip_m, 5, 5120]` Engram KV projection (Phase 0).
    pub engram_kv_proj: ArenaSlice<u16>,
    /// `[strip_m, 1792]` (Phase 1..3)
    pub qr: ArenaSlice<u16>,
    /// `[strip_m, 32768]` Attention Q (Phase 3..4).
    pub q: ArenaSlice<u16>,
    /// `[max_m, 6, 5120]` FP32 routed W2 partials (Phase 8).
    pub q_or_shared: ArenaSlice<f32>,
    /// `[strip_m, 8192]` (Phase 5)
    pub o_lora: ArenaSlice<u16>,
    /// `[strip_m, 4608]` (Phase 6)
    pub ffn_gate: ArenaSlice<u16>,
    /// `[strip_m, 512]` (Phase 2)
    pub comp_kv_f32: ArenaSlice<f32>,
    /// `[strip_m, 512]` (Phase 2)
    pub comp_sc_f32: ArenaSlice<f32>,
    /// `[strip_m, 512]` (Phase 2 & Phase 9 `DSpark` seeding)
    pub comp_latent: ArenaSlice<u16>,
    /// `[strip_m, 128]` (Phase 2)
    pub idx_k_raw_f32: ArenaSlice<f32>,
    /// `[strip_m, 4096]` (Phase 3)
    pub idx_q_bf16: ArenaSlice<u16>,
    /// `[strip_m, 32]` (Phase 2..3)
    pub idx_w_f32: ArenaSlice<f32>,
    /// Full-width prefill indexer score scratch (64 MiB at `M >= 4096`, Phase 3 — 0 extra HBM!).
    pub idx_score_scratch: ArenaSlice<f32>,
    /// Full-width prefill candidate block scores (8 MiB at `M >= 4096`, Phase 3 — 0 extra HBM!).
    pub cand_block_scores: ArenaSlice<f32>,
    /// Shared expert BF16 output retained through post-FFN reduction for the whole chunk.
    pub sub_out: DeviceBuf<u16>,
    /// `[strip_m, 384]` (Phase 7)
    pub gate_logits: ArenaSlice<f32>,
    /// `[max_m, 6]`
    pub moe_weights: DeviceBuf<f32>,
    /// `[max_m, 6]`
    pub moe_indices: DeviceBuf<i32>,
    /// `[65536]`
    pub moe_group_ws: DeviceBuf<i32>,
    /// `[PREFILL_WIN_RING, 528]` `MXFP8` rolling ring (read by `aux_stream` — kept persistent).
    pub prefill_win_kv: DeviceBuf<u8>,
    /// `[max_m, 640]` (persistent across non-indexer layers)
    pub d_active_topk_idxs: DeviceBuf<i32>,
    /// `[max_m, 2048]` i32 (live L20..L36). Also aliases `dspark_main_hidden` at layers 37..39.
    pub cand_blocks: DeviceBuf<i32>,
    // Adaptive multi-bank HBM cold-expert Copy-Engine staging ring (`cold_stage_banks * cold_stage_per_bank * EXP_STRIDE`)
    /// Grace slab holding cold-expert weights DMA-ed ahead of the strip.
    pub cold_stage_slab: Option<DeviceBuf<u8>>,
    /// Number of `DMA` stage banks inside `cold_stage_slab`.
    pub cold_stage_banks: usize,
    /// Byties each `DMA` stage bank holds.
    pub cold_stage_per_bank: usize,
    /// Event signalled once the per-strip expert routes are avaiable on the devic.
    pub ev_routes_ready: CudaEvent,
    /// One event per stage bank, signalled when its `H2D` `DMA` completes.
    pub ev_stage_dma_done: Vec<CudaEvent>,
    /// One event per stage bank, signalled when its compute finished.
    pub ev_stage_comp_done: Vec<CudaEvent>,
    /// Monotonic cross-layer & cross-chunk cold-stage ring cursor + per-bank armed flags
    /// (verified by `specs/Gb300Engine.tla`: prevents L+1 `swap_stream` overwriting L's bank).
    pub stage_bank_cursor: AtomicUsize,
    /// Per-bank flags marking a stage bank as in use by an in-flight strip.
    pub stage_bank_used: Vec<AtomicBool>,
    // Grace UVA pinned staging (0 HBM! 2-bank ping-pong removes inter-chunk stream.sync stalls!)
    /// `[1 + 3 * 384]` ATS cold-expert tile metadata
    pub d_cold_meta_uva: UvaPinnedBuf<i32>,
    /// `[512]` (all zeros)
    pub d_zero_slots: UvaPinnedBuf<i32>,
    /// Double-buffered Grace UVA pinned input bank for zero-bubble pipelined large-chunk prefill (0 HBM).
    pub input_banks: [PrefillInputBank; 2],
    /// Index of the input bank the next prefill writes.
    pub input_bank_idx: usize,
    /// Engram gathers prefetched ahead of the strip.
    pub prefetched_engram: Option<PrefetchedEngram>,
    /// Per-chunk HBM + Grace-UVA state slots for layer-major multi-chunk prefill groups (`0` or `2..=4`).
    pub group_slots: Vec<PrefillGroupSlot>,
    /// Wave 33C `<4`-GPU Layer `l+1` router lookahead ping-pong state + Zen 5 AVX-512 CPU-GPU `q*`
    /// co-execution bounce buffers & shared executor (`None` whenever `has_cold_experts == false`,
    /// guaranteeing 0 extra GDDR7, 0 extra host RAM, and 0 extra CPU threads on 4x RTX PRO 6000!).
    pub cold_lookahead: Option<ColdLookaheadState>,
    /// `HBM3e` bytys the prefill scratch occupies.
    pub approx_hbm_bytes: usize,
}

/// Number of Layer `l+1` cold experts prefetched per ping-pong lookahead bank (`2 * 4 = 8` tail slots).
pub const COLD_LOOKAHEAD_K: usize = 4;

/// Maximum batch size eligible for Wave 33C Zen 5 AVX-512 CPU-GPU `q*` split and router lookahead.
pub const MAX_CPU_SPLIT_B: usize = 16;

/// Returns `true` when Layer `l+1` router lookahead prefetch is enabled (`SAGE_COLD_LOOKAHEAD`).
///
/// Defaults ON for single-GPU (`ep_size == 1`, where 75%–90% of experts spill to host DDR5)
/// and opt-in OFF for multi-GPU (`ep_size > 1`, where parallel PCIe 5.0 Copy Engines already
/// saturate host DDR5 without per-layer lookahead sync overhead).
#[inline]
pub(super) fn cold_lookahead_enabled(ep_size: usize) -> bool {
    static ENV_OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let ov = *ENV_OVERRIDE.get_or_init(|| {
        std::env::var("SAGE_COLD_LOOKAHEAD")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
    });
    ov.unwrap_or(ep_size <= 1)
}

/// Returns `true` when Zen 5 AVX-512 CPU-GPU `q*` co-execution is enabled (`SAGE_COLD_CPU_SPLIT`).
///
/// Defaults ON for single-GPU (`ep_size == 1`, where 100% of host DDR5 bandwidth serves 1 GPU)
/// and opt-in OFF for multi-GPU (`ep_size > 1`, where `N` GPUs share one DDR5 controller).
#[inline]
pub(super) fn cold_cpu_split_enabled(ep_size: usize) -> bool {
    static ENV_OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let ov = *ENV_OVERRIDE.get_or_init(|| {
        std::env::var("SAGE_COLD_CPU_SPLIT")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
    });
    ov.unwrap_or(ep_size <= 1)
}

/// Calibrated per-expert CPU and PCIe Gen 5 Copy-Engine DMA timing estimates `(t_cpu_us, t_dma_us)`
/// for `cpu_mxfp4::choose_cpu_split_k`, scaled by `ep_size` when multiple ranks share the CPU.
#[inline]
pub(super) fn cold_cpu_split_timings_us(ep_size: usize) -> (f64, f64) {
    static ENV_TIMINGS: std::sync::OnceLock<(Option<f64>, Option<f64>)> =
        std::sync::OnceLock::new();
    let &(env_cpu, env_dma) = ENV_TIMINGS.get_or_init(|| {
        let c = std::env::var("SAGE_COLD_T_CPU_US")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let d = std::env::var("SAGE_COLD_T_DMA_US")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        (c, d)
    });
    let t_cpu = env_cpu.unwrap_or_else(|| 950.0 * size_f64(ep_size.max(1)));
    let t_dma = env_dma.unwrap_or(420.0);
    (t_cpu, t_dma)
}

static SHARED_COLD_CPU_EXECUTOR: std::sync::OnceLock<Option<Arc<cpu_mxfp4::ColdCpuExecutor>>> =
    std::sync::OnceLock::new();

/// Returns the process-shared Zen 5 AVX-512 [`cpu_mxfp4::ColdCpuExecutor`].
///
/// Strictly called ONLY when `has_cold_experts == true` so 4x RTX PRO 6000 (`has_cold == false`)
/// never initializes the pool and spawns ZERO extra CPU threads!
pub(super) fn shared_cold_cpu_executor() -> Option<Arc<cpu_mxfp4::ColdCpuExecutor>> {
    SHARED_COLD_CPU_EXECUTOR
        .get_or_init(|| {
            let threads = std::env::var("SAGE_COLD_CPU_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            match cpu_mxfp4::ColdCpuExecutor::new(threads) {
                Ok(exec) => {
                    info!(
                        threads = exec.num_threads(),
                        avx512 = cpu_mxfp4::has_avx512_mxfp4(),
                        "Initialized shared Zen 5 MXFP4 ColdCpuExecutor for <4-GPU cold co-execution"
                    );
                    Some(Arc::new(exec))
                }
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "COLD_CPU_EXECUTOR_INIT_FAILED; continuing with GPU-only cold staging"
                    );
                    None
                }
            }
        })
        .as_ref()
        .map(Arc::clone)
}

/// Carves 2 ping-pong lookahead banks (`2 * COLD_LOOKAHEAD_K = 8` slots) cleanly from the tail of
/// `cold_stage_slab` when `raw_banks * raw_per_bank >= 16` with ZERO extra GDDR7 and ZERO aliasing.
///
/// Returns `(normal_banks, normal_per_bank, lookahead_base_slot, lookahead_per_bank)`.
#[must_use]
pub(crate) fn carve_cold_stage_lookahead_slots(
    raw_banks: usize,
    raw_per_bank: usize,
) -> (usize, usize, usize, usize) {
    let raw_total = raw_banks.saturating_mul(raw_per_bank);
    let la_total = 2 * COLD_LOOKAHEAD_K;
    if raw_total < 16 || raw_total <= la_total {
        return (raw_banks, raw_per_bank, 0, 0);
    }
    let normal_slots = raw_total - la_total;
    let mut best_nb = 0usize;
    let mut best_pb = 0usize;
    for pb in (1..=PREFILL_STAGE_MAX_PER_BANK).rev() {
        if normal_slots.is_multiple_of(pb) {
            let nb = normal_slots / pb;
            if (2..=12).contains(&nb) {
                best_nb = nb;
                best_pb = pb;
                break;
            }
        }
    }
    if best_nb == 0 {
        best_nb = normal_slots
            .div_ceil(PREFILL_STAGE_MAX_PER_BANK)
            .clamp(2, 12);
        best_pb = normal_slots / best_nb;
    }
    (best_nb, best_pb, normal_slots, COLD_LOOKAHEAD_K)
}

/// Occupancy metadata for one ping-pong lookahead bank (`bank = target_layer & 1`).
#[derive(Debug, Clone, Copy)]
pub(super) struct LookaheadBankState {
    /// Target layer `lid` currently prefetched into this bank (`usize::MAX` = empty/invalid).
    pub layer_id: usize,
    /// Number of valid cold experts staged in slots `0..count` of this bank (`0..=COLD_LOOKAHEAD_K`).
    pub count: usize,
    /// Cold expert IDs resident at slots `0..count` of this bank.
    pub expert_ids: [i32; COLD_LOOKAHEAD_K],
    /// Whether `ev_lookahead_dma_done[bank]` was recorded on `swap_stream` and must be awaited on `stream`.
    pub dma_armed: bool,
    /// Whether `ev_lookahead_comp_done[bank]` was recorded on `stream` and must be awaited on `swap_stream`.
    pub comp_armed: bool,
}

impl LookaheadBankState {
    const EMPTY: Self = Self {
        layer_id: usize::MAX,
        count: 0,
        expert_ids: [-1; COLD_LOOKAHEAD_K],
        dma_armed: false,
        comp_armed: false,
    };
}

/// Pinned UVA bounce buffers (`< 500 KiB` total) for Zen 5 AVX-512 CPU-GPU `q*` co-execution.
#[derive(Debug)]
pub(super) struct ColdCpuBounceBufs {
    /// `[MAX_CPU_SPLIT_B * HIDDEN_SIZE]` pinned BF16 activations (`160 KiB`).
    pub h_norm_uva: UvaPinnedBuf<u16>,
    /// `[MAX_CPU_SPLIT_B * 8]` pinned routed expert indices (`512 B`).
    pub indices_uva: UvaPinnedBuf<i32>,
    /// `[MAX_CPU_SPLIT_B * 8]` pinned routed expert weights (`512 B`).
    pub weights_uva: UvaPinnedBuf<f32>,
    /// `[MAX_CPU_SPLIT_B * HIDDEN_SIZE]` pinned FP32 CPU expert partial accumulator (`320 KiB`).
    pub cpu_out_uva: UvaPinnedBuf<f32>,
}

/// Per-rank Wave 33C state for Layer `l+1` Router Lookahead Prefetch + Zen 5 AVX-512 CPU-GPU `q*`
/// Co-Execution. Allocated strictly when `has_cold_experts && cold_stage_slab.is_some()`.
#[derive(Debug)]
pub struct ColdLookaheadState {
    /// Starting slot offset inside `PrefillScratch::cold_stage_slab` for the 2 ping-pong lookahead banks.
    pub lookahead_base_slot: usize,
    /// Slots per ping-pong lookahead bank (`COLD_LOOKAHEAD_K = 4` when `raw_total_slots >= 16`, else `0`).
    pub lookahead_per_bank: usize,
    /// Dedicated `[MAX_CPU_SPLIT_B, N_ROUTED_EXPERTS]` (`24 KiB`) GPU logits buffer for Layer `l+1` lookahead.
    pub d_lookahead_logits: DeviceBuf<f32>,
    /// `[1 + 8]` pinned UVA metadata populated by `ds_moe_lookahead_select_cold_topk`: `[n_pred, e_0..e_7]`.
    pub d_lookahead_meta_uva: UvaPinnedBuf<i32>,
    /// Event recorded on `stream` after `ds_moe_lookahead_select_cold_topk` writes `d_lookahead_meta_uva`.
    pub ev_lookahead_ready: CudaEvent,
    /// Per-bank events recorded on `swap_stream` when lookahead H2D DMA completes.
    pub ev_lookahead_dma_done: [CudaEvent; 2],
    /// Per-bank events recorded on `stream` when GPU compute finishes reading a lookahead bank.
    pub ev_lookahead_comp_done: [CudaEvent; 2],
    /// Interior-mutable ping-pong bank occupancy table for `&self` layer recording methods.
    pub(super) banks: parking_lot::Mutex<[LookaheadBankState; 2]>,
    /// Event recorded on `swap_stream` after async D2H of `(h_norm, indices, weights)` completes.
    pub ev_cpu_inputs_ready: CudaEvent,
    /// Interior-mutable pinned UVA bounce buffers for `&self` CPU-GPU `q*` split dispatch.
    pub(super) cpu_bounce: parking_lot::Mutex<ColdCpuBounceBufs>,
    /// Process-shared Zen 5 AVX-512 MXFP4 executor (shared across all EP ranks).
    pub cpu_executor: Option<Arc<cpu_mxfp4::ColdCpuExecutor>>,
}

impl ColdLookaheadState {
    fn alloc(lookahead_base_slot: usize, lookahead_per_bank: usize) -> Result<Self> {
        let mut d_lookahead_meta_uva = UvaPinnedBuf::<i32>::alloc(1 + 8)?;
        d_lookahead_meta_uva.as_mut_slice().fill(0);
        let mut h_norm_uva = UvaPinnedBuf::<u16>::alloc(MAX_CPU_SPLIT_B * ds41::HIDDEN_SIZE)?;
        h_norm_uva.as_mut_slice().fill(0);
        let mut indices_uva = UvaPinnedBuf::<i32>::alloc(MAX_CPU_SPLIT_B * 8)?;
        indices_uva.as_mut_slice().fill(0);
        let mut weights_uva = UvaPinnedBuf::<f32>::alloc(MAX_CPU_SPLIT_B * 8)?;
        weights_uva.as_mut_slice().fill(0.0);
        let mut cpu_out_uva = UvaPinnedBuf::<f32>::alloc(MAX_CPU_SPLIT_B * ds41::HIDDEN_SIZE)?;
        cpu_out_uva.as_mut_slice().fill(0.0);

        Ok(Self {
            lookahead_base_slot,
            lookahead_per_bank,
            d_lookahead_logits: DeviceBuf::alloc(MAX_CPU_SPLIT_B * ds41::N_ROUTED_EXPERTS)?,
            d_lookahead_meta_uva,
            ev_lookahead_ready: CudaEvent::new()?,
            ev_lookahead_dma_done: [CudaEvent::new()?, CudaEvent::new()?],
            ev_lookahead_comp_done: [CudaEvent::new()?, CudaEvent::new()?],
            banks: parking_lot::Mutex::new([LookaheadBankState::EMPTY; 2]),
            ev_cpu_inputs_ready: CudaEvent::new()?,
            cpu_bounce: parking_lot::Mutex::new(ColdCpuBounceBufs {
                h_norm_uva,
                indices_uva,
                weights_uva,
                cpu_out_uva,
            }),
            cpu_executor: shared_cold_cpu_executor(),
        })
    }
}

/// Per-chunk activation + routing state for one member of a layer-major multi-chunk prefill group.
///
/// Uses `~522 MiB` `HBM3e` at `max_m = 8192` (`hc_buf` 320 MiB + `ffn_acc` 160 MiB + `moe_a_fp8`
/// 41.25 MiB + `1.2 MiB` `mixes/routes/group_ws`) so inter-chunk activation C2C traffic is ZERO,
/// while cold-expert metadata, token/Engram inputs, and multi-decoder-chunk `cand_blocks` live in
/// Grace RAM (0 HBM).
#[derive(Debug)]
pub struct PrefillGroupSlot {
    /// `[max_m, 4, 5120]` BF16 inter-layer `h_a` (and intra-layer post-attn residual `h_b`).
    pub hc_buf: DeviceBuf<u16>,
    /// `[max_m, 5120]` FP32 FFN accumulator (`shared_out + hot_MoE + cold_MoE`, 6x smaller than `[M, 6, D]`).
    pub ffn_acc: DeviceBuf<f32>,
    /// `[max_m * (5120 + 160) / 2]` U16 view of quantized MXFP8 `h_norm` + scale factors for cold W13.
    pub moe_a_fp8: DeviceBuf<u16>,
    /// `[max_m, 6]` FP32 router weights for cold W13.
    pub moe_weights: DeviceBuf<f32>,
    /// `[65536]` I32 tile schedule for cold W13/W2.
    pub moe_group_ws: DeviceBuf<i32>,
    /// `[max_m, 4]` FP32 `pre_mix` carried across layers.
    pub pre_mix: DeviceBuf<f32>,
    /// `[max_m, 4]` FP32 `post_mix` for post-FFN HC combine.
    pub post_mix: DeviceBuf<f32>,
    /// `[max_m, 16]` FP32 `comb_mix` for post-FFN HC combine.
    pub comb_mix: DeviceBuf<f32>,
    /// `[max_m, SLIDING_WINDOW + INDEX_TOPK]` I32 active sparse attention `topk_idxs` carried across
    /// non-indexer compressed layers (`3..7`, `9..13`, `15..19`, `21..23`, `25..27`, `29..31`, `33..35`, `37..39`).
    pub d_active_topk_idxs: DeviceBuf<i32>,
    /// `[1 + 3 * 384]` ATS-pinned cold-expert tile metadata (Grace RAM, 0 HBM).
    pub cold_meta_uva: UvaPinnedBuf<i32>,
    /// Token/pos/slot + Engram gather bank (Grace RAM, 0 HBM).
    pub input_bank: PrefillInputBank,
    /// Pure GDDR7 `cand_blocks` for multi-decoder-chunk group prefill.
    pub cand_blocks_uva: DeviceBuf<i32>,
}

impl PrefillGroupSlot {
    fn per_slot_hbm_bytes(max_m: usize) -> usize {
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let hc_bytes = max_m * hc * d * 2;
        let ffn_acc_bytes = max_m * d * 4;
        let moe_a_bytes = max_m * (d + (d >> 5));
        let weights_bytes = max_m * ds41::NUM_EXPERTS_PER_TOK * 4;
        let group_ws_bytes = 65_536 * 4;
        let mixes_bytes = max_m * (hc + hc + hc * hc) * 4;
        let topk_bytes = max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) * 4;
        let cand_bytes = max_m * ds41::CANDIDATE_TOPK_BLOCKS * 4;
        hc_bytes
            + ffn_acc_bytes
            + moe_a_bytes
            + weights_bytes
            + group_ws_bytes
            + mixes_bytes
            + topk_bytes
            + cand_bytes
    }

    fn alloc(max_m: usize) -> Result<Self> {
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let mut cold_meta_uva = UvaPinnedBuf::<i32>::alloc(1 + 3 * ds41::N_ROUTED_EXPERTS)?;
        cold_meta_uva.as_mut_slice().fill(0);
        let cand_elems = max_m * ds41::CANDIDATE_TOPK_BLOCKS;
        let cand_blocks_uva = DeviceBuf::<i32>::alloc(cand_elems)?;
        Ok(Self {
            hc_buf: DeviceBuf::alloc(max_m * hc * d)?,
            ffn_acc: DeviceBuf::alloc(max_m * d)?,
            moe_a_fp8: DeviceBuf::alloc((max_m * (d + (d >> 5))).div_ceil(2))?,
            moe_weights: DeviceBuf::alloc(max_m * ds41::NUM_EXPERTS_PER_TOK)?,
            moe_group_ws: DeviceBuf::alloc(65_536)?,
            pre_mix: DeviceBuf::alloc(max_m * hc)?,
            post_mix: DeviceBuf::alloc(max_m * hc)?,
            comb_mix: DeviceBuf::alloc(max_m * hc * hc)?,
            d_active_topk_idxs: DeviceBuf::alloc(
                max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
            )?,
            cold_meta_uva,
            input_bank: PrefillInputBank::alloc(max_m)?,
            cand_blocks_uva,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Engram gathers prefetched for one input bank ahead of the prefill strip.
pub struct PrefetchedEngram {
    /// Index of the input bank the prefetch ran for.
    pub bank_idx: usize,
    /// Sequence slot the prefetched tokens belong to.
    pub seq_slot: i32,
    /// Promt position the prefetched token range starts at.
    pub start_pos: usize,
    /// Number of tokens in the prefetched range.
    pub len: usize,
    /// Engram history the prefetch was computed against.
    pub init_hist: [i64; 3],
    /// Hash of the prefetched token range, used to validate the reuse.
    pub tokens_hash: u64,
}

#[inline]
fn hash_prefill_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        h ^= u64::from(t);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl PrefillScratch {
    /// BF16 attention Q view inside the colored transient arena.
    fn q_bf16_ptr(&self) -> *mut u16 {
        self.q.as_ptr().cast_mut()
    }

    /// Allocates the prefill scratch: strip activations, the double-buffered input staging, the
    /// cold-expert `DMA` stage banks and their event pairs.
    ///
    /// # Errors
    ///
    /// Fails when `max_m` leaves `1..=PREFILL_MAX_M`, and propagates the `HBM3e` allocator error of
    /// any buffer that cannot be sized.
    pub fn alloc(max_m: usize, stream: &CudaStream) -> Result<Self> {
        Self::alloc_with_ep(max_m, true, 1, EXP_STRIDE, stream)
    }

    /// Allocates prefill scratch; when `has_cold_experts == false` (100% GDDR7 EP=N), skips
    /// `cold_stage_slab` and `group_slots` completely so 100% of remaining GDDR7 feeds KV cache!
    ///
    /// # Errors
    ///
    /// Fails when `max_m` leaves `1..=PREFILL_MAX_M` or on CUDA allocation failure.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "boolean flag selects whether cold-expert DMA staging slabs are allocated"
    )]
    pub fn alloc_with_cold(
        max_m: usize,
        has_cold_experts: bool,
        stream: &CudaStream,
    ) -> Result<Self> {
        Self::alloc_with_ep(max_m, has_cold_experts, 1, EXP_STRIDE, stream)
    }

    /// Allocates prefill scratch sized for `ep_size`:
    /// - On multi-GPU `ep_size > 1`, `ds_moe_prefill_mxfp4_forward` accumulates W2 directly into
    ///   `[max_m, 5120]` F32 (`per_expert_partials = false`), shrinking the colored transient arena
    ///   from `960 MiB` -> `223.25 MiB` (`+737 MiB/GPU`) at `PREFILL_ATTN_STRIP_M = 2048`!
    /// - On single-GPU `ep_size == 1`, `ds_moe_prefill_mxfp4_prepare_and_hbm_partials` writes
    ///   `[max_m, 6, 5120]` F32 (`per_expert_partials = true`).
    ///
    /// # Errors
    ///
    /// Fails when `max_m` leaves `1..=PREFILL_MAX_M` or on CUDA allocation failure.
    #[expect(
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        reason = "single linear allocator sequence keeping stream order and sizing invariants together"
    )]
    pub fn alloc_with_ep(
        max_m: usize,
        has_cold_experts: bool,
        ep_size: usize,
        exp_stride: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        ensure!(
            max_m > 0 && max_m <= PREFILL_MAX_M,
            "PrefillScratch::alloc max_m ({max_m}) must be in 1..={PREFILL_MAX_M}"
        );
        let strip_m = max_m.min(PREFILL_ATTN_STRIP_M);
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
        let per_expert_partials = ep_size <= 1;

        let (arena_plan, pidx) = plan_prefill_arena_with_partials(
            max_m,
            strip_m,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            per_expert_partials,
        )?;

        // Verify non-overlapping alias capacities at allocation time.
        let hc_elems = max_m * hc * d;
        let moe_alias_elems = max_m * d + max_m * ds41::NUM_EXPERTS_PER_TOK * inter;
        ensure!(
            moe_alias_elems <= hc_elems,
            "h_hc alias overflow: moe_alias_elems={moe_alias_elems} > hc_elems={hc_elems}"
        );
        let cand_bytes = max_m * ds41::CANDIDATE_TOPK_BLOCKS * std::mem::size_of::<i32>();
        let dspark_hidden_bytes =
            PREFILL_DSPARK_TAIL_M.min(max_m) * 3 * d * std::mem::size_of::<u16>();
        let cand_elems = cand_bytes
            .max(dspark_hidden_bytes)
            .div_ceil(std::mem::size_of::<i32>());
        let group_ws_elems = 65_536usize;

        let est_act_bytes = (hc_elems * 2) * 2
            + max_m * d * 2       // h_norm
            + max_m * d * 2       // sub_out
            + max_m * (4 + 4 + 16 + 4 + 4) * 4
            + arena_plan.total_bytes
            + max_m * ds41::NUM_EXPERTS_PER_TOK * 8
            + group_ws_elems * 4
            + PREFILL_WIN_RING * WIN_KV_BYTES
            + max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) * 4
            + cand_elems * 4;

        // Pre-check free HBM before allocating large M (> 4096) so we strictly preserve
        // >= PREFILL_HBM_RESERVE_BYTES (384 MiB) + cold-staging banks when needed.
        if max_m > 4096 {
            let mut free_pre = 0usize;
            let mut total_pre = 0usize;
            // SAFETY: querying CUDA memory info into stack locals.
            let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_pre, &raw mut total_pre) };
            let min_stage = if has_cold_experts {
                2 * PREFILL_STAGE_MAX_PER_BANK * exp_stride
            } else {
                0
            };
            let need = est_act_bytes + min_stage + PREFILL_HBM_RESERVE_BYTES;
            ensure!(
                free_pre >= need,
                "PrefillScratch max_m={max_m} requires {:.1} MiB (act={:.1} + 2x4 stage={:.1} + reserve=384) > free {:.1} MiB",
                size_f64(need) / (1024.0 * 1024.0),
                size_f64(est_act_bytes) / (1024.0 * 1024.0),
                size_f64(min_stage) / (1024.0 * 1024.0),
                size_f64(free_pre) / (1024.0 * 1024.0),
            );
        }

        let mut d_init_pre = DeviceBuf::<f32>::alloc(max_m * hc)?;
        let mut init_pre = Vec::with_capacity(max_m * hc);
        for _ in 0..max_m {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
        }
        d_init_pre.copy_from_host(&init_pre, stream)?;

        let mut d_zero_slots = UvaPinnedBuf::<i32>::alloc(strip_m)?;
        d_zero_slots.as_mut_slice().fill(0);
        let mut d_cold_meta_uva = UvaPinnedBuf::<i32>::alloc(1 + 3 * ds41::N_ROUTED_EXPERTS)?;
        d_cold_meta_uva.as_mut_slice().fill(0);

        let transient_arena = DeviceBuf::<u8>::alloc(arena_plan.total_bytes)?;
        let engram_kv_proj = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.engram_kv_proj),
            strip_m * (hc + 1) * d,
        )?;
        let qr = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.qr),
            strip_m * (ds41::Q_LORA_RANK + ds41::HEAD_DIM),
        )?;
        let q = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.q),
            pidx.q_bf16_elems,
        )?;
        let q_or_shared = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.moe_w2_partials),
            pidx.moe_w2_partials_elems,
        )?;
        let o_lora = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.o_lora),
            strip_m * o_dim,
        )?;
        let ffn_gate = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.ffn_gate),
            strip_m * inter * 2,
        )?;
        let comp_kv_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.comp_kv_f32),
            strip_m * ds41::HEAD_DIM,
        )?;
        let comp_sc_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.comp_sc_f32),
            strip_m * ds41::HEAD_DIM,
        )?;
        let comp_latent = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.comp_latent),
            strip_m * ds41::HEAD_DIM,
        )?;
        let idx_k_raw_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.idx_k_raw_f32),
            strip_m * ds41::INDEX_HEAD_DIM,
        )?;
        let idx_q_bf16 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.idx_q_bf16),
            strip_m * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM,
        )?;
        let idx_w_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.idx_w_f32),
            strip_m * ds41::INDEX_N_HEADS,
        )?;
        let idx_score_scratch = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.idx_score_scratch),
            pidx.idx_score_elems,
        )?;
        let cand_block_scores = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.cand_block_scores),
            pidx.cand_block_scores_elems,
        )?;
        let gate_logits = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.gate_logits),
            strip_m * ds41::N_ROUTED_EXPERTS,
        )?;

        let h_hc = DeviceBuf::alloc(hc_elems)?;
        let h_hc_alt = DeviceBuf::alloc(hc_elems)?;
        let h_norm = DeviceBuf::alloc(max_m * d)?;
        let pre_mix = DeviceBuf::alloc(max_m * hc)?;
        let post_mix = DeviceBuf::alloc(max_m * hc)?;
        let comb_mix = DeviceBuf::alloc(max_m * hc * hc)?;
        let next_pre_mix = DeviceBuf::alloc(max_m * hc)?;
        let sub_out = DeviceBuf::alloc(max_m * d)?;
        let moe_weights = DeviceBuf::alloc(max_m * ds41::NUM_EXPERTS_PER_TOK)?;
        let moe_indices = DeviceBuf::alloc(max_m * ds41::NUM_EXPERTS_PER_TOK)?;
        let moe_group_ws = DeviceBuf::alloc(group_ws_elems)?;
        let prefill_win_kv = DeviceBuf::alloc(PREFILL_WIN_RING * WIN_KV_BYTES)?;
        let d_active_topk_idxs =
            DeviceBuf::alloc(max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?;
        let cand_blocks = DeviceBuf::alloc(cand_elems)?;

        // Adaptive multi-bank HBM cold-expert Copy-Engine staging ring (skipped when 100% GDDR7 EP=N!).
        let mut cold_stage_slab = None;
        let mut cold_stage_banks = 0usize;
        let mut cold_stage_per_bank = 0usize;
        if has_cold_experts {
            let mut free_b = 0usize;
            let mut total_b = 0usize;
            // SAFETY: querying CUDA memory info into stack locals.
            let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
            let avail_stage = free_b.saturating_sub(PREFILL_HBM_RESERVE_BYTES);

            let bank8_bytes = PREFILL_STAGE_MAX_PER_BANK * exp_stride;
            let target_banks8 = (avail_stage / bank8_bytes).min(PREFILL_STAGE_MAX_BANKS);
            if target_banks8 >= 2 {
                for nb in (2..=target_banks8).rev() {
                    if let Ok(buf) = DeviceBuf::<u8>::alloc(nb * bank8_bytes) {
                        cold_stage_slab = Some(buf);
                        cold_stage_banks = nb;
                        cold_stage_per_bank = PREFILL_STAGE_MAX_PER_BANK;
                        break;
                    }
                }
            }
            if cold_stage_slab.is_none() {
                for &per_bank in &[8usize, 4usize, 2usize, 1usize] {
                    let bytes = 2 * per_bank * exp_stride;
                    if bytes <= avail_stage
                        && let Ok(buf) = DeviceBuf::<u8>::alloc(bytes)
                    {
                        cold_stage_slab = Some(buf);
                        cold_stage_banks = 2;
                        cold_stage_per_bank = per_bank;
                        break;
                    }
                }
            }
        }

        let raw_stage_slots = cold_stage_banks * cold_stage_per_bank;
        let cold_lookahead = if has_cold_experts && cold_stage_slab.is_some() {
            let (norm_banks, norm_per_bank, la_base_slot, la_per_bank) =
                carve_cold_stage_lookahead_slots(cold_stage_banks, cold_stage_per_bank);
            cold_stage_banks = norm_banks;
            cold_stage_per_bank = norm_per_bank;
            Some(ColdLookaheadState::alloc(la_base_slot, la_per_bank)?)
        } else {
            None
        };

        let stage_ev_cnt = if cold_stage_slab.is_some() {
            cold_stage_banks.max(12)
        } else {
            cold_stage_banks
        };
        let mut ev_stage_dma_done = Vec::with_capacity(stage_ev_cnt);
        let mut ev_stage_comp_done = Vec::with_capacity(stage_ev_cnt);
        for _ in 0..stage_ev_cnt {
            ev_stage_dma_done.push(CudaEvent::new()?);
            ev_stage_comp_done.push(CudaEvent::new()?);
        }

        // HBM-headroom-aware allocation of layer-major multi-chunk group slots (only needed when cold experts exist).
        let per_group_slot_bytes = PrefillGroupSlot::per_slot_hbm_bytes(max_m);
        let mut group_slots = Vec::new();
        if has_cold_experts {
            let mut free_g = 0usize;
            let mut total_g = 0usize;
            // SAFETY: querying CUDA memory info into stack locals.
            let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_g, &raw mut total_g) };
            let target_group_slots = choose_prefill_group_capacity(free_g, per_group_slot_bytes);
            if target_group_slots >= 2 {
                for _ in 0..target_group_slots {
                    match PrefillGroupSlot::alloc(max_m) {
                        Ok(slot) => group_slots.push(slot),
                        Err(_) => break,
                    }
                }
                if group_slots.len() < 2 {
                    group_slots.clear();
                }
            }
        }

        let lookahead_logits_bytes = if cold_lookahead.is_some() {
            MAX_CPU_SPLIT_B * ds41::N_ROUTED_EXPERTS * std::mem::size_of::<f32>()
        } else {
            0
        };
        let approx_hbm_bytes = est_act_bytes
            + raw_stage_slots * exp_stride
            + lookahead_logits_bytes
            + group_slots.len() * per_group_slot_bytes;

        Ok(Self {
            max_m,
            strip_m,
            _transient_arena: transient_arena,
            arena_plan,
            h_hc,
            h_hc_alt,
            h_norm,
            pre_mix,
            post_mix,
            comb_mix,
            next_pre_mix,
            d_init_pre,
            engram_kv_proj,
            qr,
            q,
            q_or_shared,
            o_lora,
            ffn_gate,
            comp_kv_f32,
            comp_sc_f32,
            comp_latent,
            idx_k_raw_f32,
            idx_q_bf16,
            idx_w_f32,
            idx_score_scratch,
            cand_block_scores,
            sub_out,
            gate_logits,
            moe_weights,
            moe_indices,
            moe_group_ws,
            prefill_win_kv,
            d_active_topk_idxs,
            cand_blocks,
            cold_stage_slab,
            cold_stage_banks,
            cold_stage_per_bank,
            ev_routes_ready: CudaEvent::new()?,
            ev_stage_dma_done,
            ev_stage_comp_done,
            stage_bank_cursor: AtomicUsize::new(0),
            stage_bank_used: (0..stage_ev_cnt).map(|_| AtomicBool::new(false)).collect(),
            d_cold_meta_uva,
            d_zero_slots,
            input_banks: [
                PrefillInputBank::alloc(max_m)?,
                PrefillInputBank::alloc(max_m)?,
            ],
            input_bank_idx: 0,
            prefetched_engram: None,
            group_slots,
            cold_lookahead,
            approx_hbm_bytes,
        })
    }

    #[inline]
    /// Borrows the `[M, 5120]` `f16` view of `h_hc` that the `MoE` up projection reads.
    pub fn moe_a_f16_ptr(&self) -> *mut u16 {
        self.h_hc.as_ptr().cast_mut()
    }

    #[inline]
    /// Borrows the `[M, 5120]` `f16` activation view that fits behind `h_hc` in the same slab.
    pub fn moe_act_f16_ptr(&self) -> *mut u16 {
        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
        unsafe {
            self.h_hc
                .as_ptr()
                .cast_mut()
                .add(self.max_m * ds41::HIDDEN_SIZE)
        }
    }

    #[inline]
    /// Borrows the `[512, 3, 5120]` BF16 `DSpark` main-hidden view that aliases `cand_blocks`.
    pub fn dspark_main_hidden_ptr(&self) -> *mut u16 {
        self.cand_blocks.as_ptr().cast::<u16>().cast_mut()
    }
}

/// Compute compact `(score_stride, cand_block_stride, batch_tokens)` so large-chunk prefill strips
/// pack up to full `sub_m` (512) tokens into the existing `idx_score_scratch` (64 MiB) and
/// `cand_block_scores` (8 MiB) with zero extra `HBM3e`, while scaling down cleanly to 16 at 1M context.
pub(crate) fn prefill_indexer_compact_plan(
    max_pos_in_strip: usize,
    sub_m: usize,
    compress_ratio: usize,
    max_comp_len: usize,
    cand_mode: i32,
    score_scratch_elems: usize,
    cand_block_scores_elems: usize,
) -> (usize, usize, usize) {
    let comp_needed = ((max_pos_in_strip + 1) / compress_ratio.max(1))
        .min(max_comp_len)
        .max(1);
    let cand_span = ds41::CANDIDATE_TOPK_BLOCKS * ds41::CANDIDATE_BLOCK_SIZE;
    // Up to 40k compressed len, keep score_stride = comp_needed even in cand_mode == 2 so
    // native Blackwell tcgen05 M=128xN=256 shared-K scoring (3.85x faster than scattered
    // per-token candidate reads!) runs across 8 tokens/CTA while Stage 2 filters exact
    // candidate blocks; above 40k (incl. 64k..1M), cap to cand_span for O(1) scaling.
    let raw_score_stride = if cand_mode == 2 && comp_needed > 40_960 {
        cand_span
    } else {
        comp_needed
    };
    let score_stride = raw_score_stride
        .next_multiple_of(16)
        .min(max_comp_len.max(16));
    let raw_cand_stride = comp_needed.div_ceil(ds41::CANDIDATE_BLOCK_SIZE).max(1);
    let max_cand_blocks = max_comp_len.div_ceil(ds41::CANDIDATE_BLOCK_SIZE).max(1);
    let cand_block_stride = raw_cand_stride
        .next_multiple_of(16)
        .min(max_cand_blocks.max(16));

    let cap_scores = (score_scratch_elems / score_stride).max(1);
    let cap_cands = if cand_mode == 1 {
        (cand_block_scores_elems / cand_block_stride).max(1)
    } else {
        usize::MAX
    };
    let raw_batch = sub_m.min(cap_scores).min(cap_cands).max(1);
    let batch = if raw_batch == sub_m || raw_batch < 16 {
        raw_batch
    } else {
        raw_batch & !15
    };
    (score_stride, cand_block_stride, batch)
}

/// Decompose a count `rem` into power-of-2 strips capped at `cap` (matching pre-warmed cuBLASLt sizes).
#[cfg(test)]
#[inline]
pub(crate) fn prefill_strip_pow2(rem: usize, cap: usize) -> usize {
    let c = rem.min(cap);
    if c == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - c.leading_zeros())
}

/// Compute which 128-token `WindowBlock` indices complete during a prefill chunk `[start_pos .. start_pos + k)`
/// strictly before `prompt_len` (matching `capture_prefill_window_block` semantics).
pub(crate) fn prefill_completed_window_blocks(
    existing_blocks: usize,
    start_pos: usize,
    k: usize,
    prompt_len: usize,
    max_blocks: usize,
) -> Vec<usize> {
    let end_pos = start_pos.saturating_add(k);
    let mut blocks = Vec::new();
    let mut b_idx = existing_blocks;
    while b_idx < max_blocks {
        let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
        let b_start = b_idx * PREFIX_WIN_BLOCK;
        if b_end > end_pos || b_end >= prompt_len {
            break;
        }
        // Only capture if all tokens in `[b_start .. b_end)` are available in `prefill_win_kv`
        // (either copied from the prior 128-token sliding window or computed in this chunk).
        if b_start < start_pos.saturating_sub(ds41::SLIDING_WINDOW) {
            break;
        }
        blocks.push(b_idx);
        b_idx += 1;
    }
    blocks
}

/// Determine whether a large-chunk prefill step `[start_pos .. start_pos + k)` needs `DSpark` KV seeding.
/// Needed when capturing 128-token prefix blocks (`mtp_window_kv`), when approaching `prompt_len`
/// (within `WINDOW_RING_CAP = 256` tokens), when approaching a shared-prefix `target`, or on final chunk.
#[cfg(test)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "the two flags are consumed as one seed-reuse condition at the call site; an enum would add a conversion at every caller without removing the branch"
)]
pub(crate) fn prefill_needs_dspark_seed(
    start_pos: usize,
    k: usize,
    prompt_len: usize,
    target: Option<usize>,
    is_final: bool,
    has_pending_blocks: bool,
) -> bool {
    if is_final || has_pending_blocks {
        return true;
    }
    let end_pos = start_pos.saturating_add(k);
    if end_pos.saturating_add(WINDOW_RING_CAP) >= prompt_len {
        return true;
    }
    if let Some(t) = target
        && end_pos.saturating_add(WINDOW_RING_CAP) >= t
    {
        return true;
    }
    false
}

/// One `DSpark`-5 MTP draft transformer layer (`mtp.{0,1,2}`: dense weights + top-80 hot `MXFP4` experts in `HBM3e`, 48 cold in Grace UVA).
#[derive(Debug)]
pub struct DsparkLayerWeights {
    /// PRe-norm `BF16` weight `[5120]` of the attention branch.
    pub attn_norm: DeviceBuf<u16>,
    /// PRe-norm `BF16` weight `[5120]` of the routed-FFN branch.
    pub ffn_norm: DeviceBuf<u16>,
    /// Hyper-conection mix funtion `F32` of the attention branch.
    pub hc_attn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the attention branch.
    pub hc_attn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the attention branch.
    pub hc_attn_base: DeviceBuf<f32>,
    /// Hyper-conection mix funtion `F32` of the routed-FFN branch.
    pub hc_ffn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the routed-FFN branch.
    pub hc_ffn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the routed-FFN branch.
    pub hc_ffn_base: DeviceBuf<f32>,
    /// Up projection of the QKV attention branch (`FP8`).
    pub wq_a_kv: Fp8Weight,
    /// Key/value projection of the attention branch (`FP8`).
    pub wkv: Fp8Weight,
    /// QKV `QK`-norm `BF16` weight `[5120]`.
    pub q_norm: DeviceBuf<u16>,
    /// Down projection of the QKV attention branch (`FP8`).
    pub wq_b: Fp8Weight,
    /// KV-norm `BF16` weight `[512]`.
    pub kv_norm: DeviceBuf<u16>,
    /// PRe-computed attention sink logits `F32` `[64]`.
    pub attn_sink: DeviceBuf<f32>,
    /// Up projection of the attention output branch (`FP8`).
    pub wo_a: Fp8Weight,
    /// Down projection of the attention output branch (`FP8`).
    pub wo_b: Fp8Weight,
    /// Routor gate `BF16` weight `[128, 5120]`.
    pub gate_weight: DeviceBuf<u16>,
    /// Routor gate `F32` bias `[128]`.
    pub gate_bias: DeviceBuf<f32>,
    /// Fused gate/up projection of the shared expert (`FP8`).
    pub shared_w13: Fp8Weight,
    /// Down projection of the shared expert (`FP8`).
    pub shared_w2: Fp8Weight,
    /// Wave 67B: Optional full un-sliced gate/up projection of the shared expert (`[4608, 5120]`)
    /// for DP-Attention local `SharedExpert || CE-DMA AG` overlap (`dspark_shared_full`).
    pub shared_w13_full: Option<Fp8Weight>,
    /// Wave 67B: Optional full un-sliced down projection of the shared expert (`[5120, 2304]`)
    /// for DP-Attention local `SharedExpert || CE-DMA AG` overlap (`dspark_shared_full`).
    pub shared_w2_full: Option<Fp8Weight>,
    /// One contiguous `HBM3e` slab holding the hot routed MTP experts of this layer.
    pub hbm_expert_slab: Option<DeviceBuf<u8>>,
    /// One contiguous Grace-`UVa` slab holding the cold routed MTP experts of this layer.
    pub uva_expert_slab: Option<UvaPinnedBuf<u8>>,
    /// Expert pointer indirection patched per step by `ds_patch_expert_tables`.
    pub expert_ptr_table: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
}

/// Drafter used by the most recent speculative decode step (for trace telemetry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LastDecodeDrafter {
    PlainOrDspark,
    CpuPld,
}

/// Returns `true` when Layer 39 overlaps `DSpark`-5 sliding-window KV seeding on `aux_stream`
/// behind `lm_head` for a decode/verify/packed-prefill step of `b` local tokens (`1..=1024`).
#[inline]
#[must_use]
pub const fn batch_size_overlaps_dspark_seed(b: usize) -> bool {
    b >= 1 && b <= 1024
}

/// Computes the post-step `slot_dspark_synced` invariant after a decode or verify step of
/// `step_batch_tokens` total tokens.
///
/// - A previously synced slot (`DsparkAvailability::Ready`) stays synced iff Layer 39 overlapped
///   `dspark_seed_kv` for `step_batch_tokens` (`1..=16`), keeping `DSpark`'s 3-layer sliding-window
///   KV exact across PLD -> `DSpark` and plain -> `DSpark` transitions.
/// - An unsynced slot (`DsparkAvailability::Unavailable`) NEVER flips to `true` from a single
///   decode/PLD step (the full 128-token sliding window must be seeded during prefill/restore).
#[inline]
#[must_use]
pub const fn update_dspark_sync_after_step(
    prev: crate::dspark_control::DsparkAvailability,
    step_batch_tokens: usize,
) -> bool {
    matches!(prev, crate::dspark_control::DsparkAvailability::Ready)
        && batch_size_overlaps_dspark_seed(step_batch_tokens)
}

/// Exact per-slot contiguous trailing `DSpark` sliding-window KV coverage (`0..=WINDOW_RING_CAP`).
///
/// Tracks how many contiguous trailing positions `[pos - seeded_len .. pos)` are currently valid
/// in `dsp.window_kv[slot]`, so partial-prefix resumptions, dynamic `shared_target` changes,
/// `WindowBlock` captures (`PREFIX_WIN_BLOCK = 128`), tail-ring snapshots (`WINDOW_RING_CAP = 256`),
/// and `k = 0` plain-fallback decode steps never save or read unseeded drafter KV rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DsparkSlotWindowState {
    seeded_len: usize,
}

impl DsparkSlotWindowState {
    /// Creates an empty (unseeded) window tracker.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { seeded_len: 0 }
    }

    /// Number of contiguous trailing positions currently valid in `dsp.window_kv[slot]`.
    #[inline]
    #[must_use]
    pub const fn seeded_len(self) -> usize {
        self.seeded_len
    }

    /// Resets the slot's drafter window state when admitting a fresh request.
    #[inline]
    pub fn reset(&mut self) {
        self.seeded_len = 0;
    }

    /// Sets contiguous trailing coverage after `restore_prefix_snapshot`.
    #[inline]
    pub fn on_prefix_restore(&mut self, restored_seeded_len: usize) {
        self.seeded_len = if restored_seeded_len > WINDOW_RING_CAP {
            WINDOW_RING_CAP
        } else {
            restored_seeded_len
        };
    }

    /// Advances contiguous trailing coverage after a prefill chunk of `chunk_len` tokens where the
    /// trailing `seeded_tail_len` tokens (`0..=chunk_len`) were seeded into `dsp.window_kv`.
    #[inline]
    pub fn on_prefill_chunk(&mut self, chunk_len: usize, seeded_tail_len: usize) {
        if seeded_tail_len == 0 {
            self.seeded_len = 0;
        } else if seeded_tail_len >= chunk_len {
            let next = self.seeded_len.saturating_add(chunk_len);
            self.seeded_len = if next > WINDOW_RING_CAP {
                WINDOW_RING_CAP
            } else {
                next
            };
        } else {
            self.seeded_len = if seeded_tail_len > WINDOW_RING_CAP {
                WINDOW_RING_CAP
            } else {
                seeded_tail_len
            };
        }
    }

    /// Updates contiguous trailing coverage after a decode/verify step of `step_batch_tokens`
    /// total tokens that committed `committed_tokens` tokens for this slot.
    ///
    /// When `dspark_loaded == DsparkAvailability::Ready` and
    /// `batch_size_overlaps_dspark_seed(step_batch_tokens)` (`1..=16`), Layer 39 overlapped
    /// `dspark_seed_kv` on `aux_stream` behind `lm_head`, priming every committed token even
    /// across `k = 0` plain fallback and CPU PLD rounds. When `step_batch_tokens > 16` or
    /// `DSpark` is absent, a gap opens at the tail and coverage resets to `0`.
    #[inline]
    pub fn on_decode_step(
        &mut self,
        step_batch_tokens: usize,
        committed_tokens: usize,
        dspark_loaded: crate::dspark_control::DsparkAvailability,
    ) {
        if matches!(
            dspark_loaded,
            crate::dspark_control::DsparkAvailability::Ready
        ) && batch_size_overlaps_dspark_seed(step_batch_tokens)
        {
            let next = self.seeded_len.saturating_add(committed_tokens);
            self.seeded_len = if next > WINDOW_RING_CAP {
                WINDOW_RING_CAP
            } else {
                next
            };
        } else {
            self.seeded_len = 0;
        }
    }

    /// Returns `true` when `dsp.window_kv[slot]` holds the full `SLIDING_WINDOW` (or full prompt
    /// when `pos < SLIDING_WINDOW`) required for `DSpark` speculative decode at `pos`.
    #[inline]
    #[must_use]
    pub const fn is_decode_ready(self, pos: usize) -> bool {
        let need = if pos < ds41::SLIDING_WINDOW {
            pos
        } else {
            ds41::SLIDING_WINDOW
        };
        pos > 0 && self.seeded_len >= need
    }

    /// Returns `true` when the trailing 128-token `WindowBlock` ending at `end_pos` is completely
    /// seeded in `dsp.window_kv[slot]`.
    #[inline]
    #[must_use]
    pub const fn can_capture_window_block(self, end_pos: usize) -> bool {
        end_pos >= PREFIX_WIN_BLOCK && self.seeded_len >= PREFIX_WIN_BLOCK
    }

    /// Returns `true` when the full 256-slot tail ring (or full prefix when `snap_len < 256`)
    /// is completely seeded in `dsp.window_kv[slot]` for `save_prefix_snapshot`.
    #[inline]
    #[must_use]
    pub const fn can_save_tail_snapshot(self, snap_len: usize) -> bool {
        let need = if snap_len < WINDOW_RING_CAP {
            snap_len
        } else {
            WINDOW_RING_CAP
        };
        snap_len > 0 && self.seeded_len >= need
    }
}

/// Computes how many trailing tokens of a prefill chunk `[start_pos .. start_pos + k)` are
/// seeded into `dsp.window_kv` (single source of truth shared by small/large/group prefill and
/// the scheduler's `DsparkSlotWindowState` tracker).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the prefill chunk planner inputs so runner and scheduler never drift"
)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "boolean flags mirror the prefill chunk dispatch conditions (is_final, has_dspark, is_large_path, in_warmup)"
)]
pub fn prefill_chunk_dspark_seeded_tail(
    start_pos: usize,
    k: usize,
    prompt_len: usize,
    is_final: bool,
    shared_target: Option<usize>,
    n_layers: usize,
    has_dspark: bool,
    is_large_path: bool,
    strip_m: usize,
    in_warmup: bool,
) -> usize {
    if !has_dspark || k == 0 {
        return 0;
    }
    if !is_large_path {
        let seed_dspark =
            is_final || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target);
        return if seed_dspark { k } else { 0 };
    }
    let yoco =
        prefill_yoco_decoder_window(start_pos, k, prompt_len, is_final, shared_target, n_layers);
    let encoder_only = yoco.active_layers <= ENC_SWA_LAYERS && n_layers > ENC_SWA_LAYERS;
    let need_dspark = !encoder_only
        && (in_warmup
            || is_final
            || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target));
    if !need_dspark {
        return 0;
    }
    let dspark_cap = if yoco.dec_k > 0 { yoco.dec_k } else { k };
    dspark_cap.min(PREFILL_DSPARK_TAIL_M.min(strip_m))
}

/// Input descriptor for one sequence participating in `DSpark` or CPU PLD decode (`B = 1..=8`).
#[derive(Debug)]
pub struct DsparkBatchItem {
    /// Sequence slot the row decodes for.
    pub seq_slot: i32,
    /// Absolute prompt position of the row's current token.
    pub pos: usize,
    /// Current token of the row.
    pub tok_cur: u32,
    /// Engram history snapshot the row's draft runs against.
    pub init_hist: [i64; 3],
    /// Output tokens the row may still emit.
    pub max_emit: usize,
    /// Keeps the row decoding past the end-of-sequence token.
    pub ignore_eos: bool,
    /// Temperature of the row's exact rejection sampling.
    pub temperature: f32,
    /// Top-p cutoff of the row's exact rejection sampling.
    pub top_p: f32,
    /// Per-row random state of the draft sampling.
    pub rng_state: u64,
    /// Optional zero-GPU-cost CPU suffix / prompt-lookup match (greedy streams only).
    pub pld_match: Option<crate::suffix_draft::SuffixMatch>,
    /// Online per-stream `DSpark` acceptance EWMA (`0.0..=1.0`, default `0.72` in callers).
    pub lane_accept_ewma: f32,
}

/// Confidence-scheduled variable-length verification allocator matching `DeepInfer`'s
/// `schedule_mtp_varlen.py::compute_seqlens_q_by_confidence_rates_ref`:
/// - Computes cumulative acceptance probability `cum[s][j] = prod_{t=0..=j} conf_rates[s][t]`
///   for each sequence `s` and draft slot `j in 0..5`.
/// - Assigns up to `total_q - num_seqs` extra verification tokens to the globally highest
///   cumulative probabilities (ties broken by flat index `s * 5 + j` ascending), respecting
///   each sequence's `max_extra_per_seq[s]` cap.
/// - Returns `verify_lens[s] = 1 + extra[s]` (`1..=6`), summing to `<= total_q`.
#[must_use]
pub(crate) fn schedule_dspark_varlen_by_confidence<const K: usize>(
    total_q: usize,
    conf_rates: &[[f32; K]],
    max_extra_per_seq: &[usize],
) -> Vec<usize> {
    let nb = conf_rates.len();
    let mut lens = vec![1usize; nb];
    let extra_budget = total_q.saturating_sub(nb);
    if nb == 0 || extra_budget == 0 {
        return lens;
    }
    let mut cands: Vec<(f32, usize, usize)> = Vec::with_capacity(nb * K);
    for (s, rates) in conf_rates.iter().enumerate() {
        let cap = max_extra_per_seq.get(s).copied().unwrap_or(K).min(K);
        let mut cum = 1.0f32;
        for (j, &raw_p) in rates.iter().enumerate().take(cap) {
            let p = if raw_p.is_finite() {
                raw_p.clamp(0.0, 1.0)
            } else {
                0.0
            };
            cum *= p;
            cands.push((cum, s * K + j, s));
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &(_, _, s) in cands.iter().take(extra_budget) {
        lens[s] += 1;
    }
    lens
}

/// Maximum concurrent streams drafted together in one batched `DSpark` decode step (`DP=N`).
pub const DSPARK_MAX_BATCH_STREAMS: usize = 4096;
/// Maximum parallel draft tokens across `DSPARK_MAX_BATCH_STREAMS` (`4096 * 11 = 45056`, host UVA only).
pub const DSPARK_MAX_BATCH_TOKENS: usize =
    DSPARK_MAX_BATCH_STREAMS * crate::dspark_control::DSPARK_MAX_K;
/// Maximum concurrent streams for legacy full-vocab stochastic (`temp > 0`) `draft_logits_batch` staging (`8 * 11 = 88`).
pub const DSPARK_MAX_PROB_BATCH_STREAMS: usize = 8;
/// Maximum concurrent streams for zero-gather DP-Attention sharded stochastic batched `DSpark`
/// (`C = 1..=1024` at `K <= 7`, `C = 2048` at `K = 3`, `C = 4096` at `K = 1` — all reusing the
/// fixed `7,168`-row `dp_prob_draft_h_final` slab with ZERO extra VRAM!).
pub const DSPARK_MAX_DP_PROB_BATCH_STREAMS: usize = 4096;
/// Fixed BF16 hidden-state slab row budget for `dp_prob_draft_h_final` (`1,024 * 7 = 7,168` rows
/// = `70.00 MiB/GPU`, ZERO extra VRAM when scaling `DSPARK_MAX_DP_PROB_BATCH_STREAMS` to `4,096`:
/// `1024 * 7 = 7,168`, `2048 * 3 = 6,144 <= 7,168`, `4096 * 1 = 4,096 <= 7,168`).
pub const DSPARK_DP_PROB_H_FINAL_MAX_ROWS: usize =
    1024 * crate::dspark_control::DSPARK_MAX_DP_BATCH_K;
/// Reusable chunk width for per-rank vocab-sharded F32 draft logits (`128 * 7 * 32,384 * 4 B = 110.7 MiB/GPU`).
/// Batches with `nb <= 128` (single chunk) read `dp_prob_draft_local_logits` directly with zero recompute;
/// high-concurrency batches (`nb = 129..=4096`) persist compact BF16 hidden states (`dp_prob_draft_h_final`,
/// fixed `7,168` rows = `70.0 MiB/GPU`) and recompute draft logits per chunk into this `896`-row scratch.
pub const DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS: usize = 128;
/// Maximum streams per sharded DP draft or verify-recompute chunk (`256`, covering `204`-stream
/// `block = 5` drafts in `dp.local_logits` and `256`-stream `K = 3` verify recompute chunks;
/// strictly `<= P2P_VERIFY_CHUNK_MAX = 512` in `ds_p2p.cu`).
pub const DSPARK_DP_CHUNK_MAX_STREAMS: usize = 256;
/// Maximum per-rank local draft tokens in `DsparkBatchScratch` under `DP=N` (`64 * 7 = 448` -> ~102 MiB).
/// `C = 1` single-stream `K <= 11` uses at most `11 <= 448` tokens, while `C >= 2` batched DP stays `<= 7`.
pub const DSPARK_MAX_LOCAL_BATCH_TOKENS: usize = 64 * crate::dspark_control::DSPARK_MAX_DP_BATCH_K;
/// Per-stream float stride in `d_reject_params`: `[temp, top_p, u_acc[0..DSPARK_MAX_K], u_tail]`.
pub const DSPARK_REJECT_PARAMS_STRIDE: usize = crate::dspark_control::DSPARK_MAX_K + 3;
/// Base slot in `g_mb_ws->meta` for stashed batched draft `DsDistMeta` (disjoint from `[0..12)` target
/// verify rows and `[12..24)` single-stream draft rows; `24 + 8 * 11 = 112 <= MB_MAX_ROWS = 128`).
pub const DSPARK_BATCH_META_BASE: usize = 24;

/// Env toggle for Wave 34.5 zero-gather DP-Attention sharded stochastic batched `DSpark`-5 (`SAGE_DP_PROB_DSPARK`, default ON).
#[inline]
pub(super) fn dp_prob_dspark_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DP_PROB_DSPARK")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Compact `HBM3e` activation scratch for batched multi-stream `DSpark`-5 drafting.
#[derive(Debug)]
pub struct DsparkBatchScratch {
    /// Maximum local draft tokens allocated in this scratch (`40` single-GPU, `320` DP=N).
    pub max_tokens: usize,
    /// `[40, 4, 5120]` `BF16`
    pub h_hc: DeviceBuf<u16>,
    /// `[40, 4, 5120]` `BF16`
    pub h_hc_alt: DeviceBuf<u16>,
    /// `[40, 5120]` `BF16`
    pub h_norm: DeviceBuf<u16>,
    /// `[40, 4]` `F32`
    pub pre_mix: DeviceBuf<f32>,
    /// `[40, 4]` `F32`
    pub post_mix: DeviceBuf<f32>,
    /// `[40, 16]` `F32`
    pub comb_mix: DeviceBuf<f32>,
    /// `[40, 4]` `F32`
    pub next_pre_mix: DeviceBuf<f32>,
    /// `[40, 4]` `F32` initialized to `0.25`
    pub d_init_pre: DeviceBuf<f32>,
    /// `[40, 1280]` `BF16`
    pub qr: DeviceBuf<u16>,
    /// `[40, 64 * 512]` `BF16`
    pub q: DeviceBuf<u16>,
    /// `[40, 8192]` `BF16`
    pub o_lora: DeviceBuf<u16>,
    /// `[40, 5120]` `BF16`
    pub sub_out: DeviceBuf<u16>,
    /// `[40, 5120]` `F32` (for `b > 16` `MoE` Tensor-Core path)
    pub sub_out_f32: DeviceBuf<f32>,
    /// `[40, 128]` `F32`
    pub gate_logits: DeviceBuf<f32>,
    /// `[40, 3]` `F32`
    pub moe_weights: DeviceBuf<f32>,
    /// `[40, 3]` `I32`
    pub moe_indices: DeviceBuf<i32>,
    /// `[40, 4608]` `BF16`
    pub ffn_gate: DeviceBuf<u16>,
    /// `[40, 3, 2304]` `BF16`
    pub moe_act: DeviceBuf<u16>,
}

impl DsparkBatchScratch {
    fn alloc(stream: &CudaStream, max_tokens: usize, init_pre_tokens: usize) -> Result<Self> {
        let m = max_tokens;
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let topk = ds41::DSPARK_NUM_EXPERTS_PER_TOK;
        let init_pre = vec![0.25f32; init_pre_tokens.max(m) * hc];
        let d_init_pre = DeviceBuf::from_slice(&init_pre, stream)?;
        Ok(Self {
            max_tokens: m,
            h_hc: DeviceBuf::alloc(m * hc * d)?,
            h_hc_alt: DeviceBuf::alloc(m * hc * d)?,
            h_norm: DeviceBuf::alloc(m * d)?,
            pre_mix: DeviceBuf::alloc(m * hc)?,
            post_mix: DeviceBuf::alloc(m * hc)?,
            comb_mix: DeviceBuf::alloc(m * hc * hc)?,
            next_pre_mix: DeviceBuf::alloc(m * hc)?,
            d_init_pre,
            qr: DeviceBuf::alloc(m * (ds41::Q_LORA_RANK + ds41::HEAD_DIM))?,
            q: DeviceBuf::alloc(m * q_dim)?,
            o_lora: DeviceBuf::alloc(m * o_dim)?,
            sub_out: DeviceBuf::alloc(m * d)?,
            sub_out_f32: DeviceBuf::alloc(m * d)?,
            gate_logits: DeviceBuf::alloc(m * ds41::DSPARK_N_ROUTED_EXPERTS)?,
            moe_weights: DeviceBuf::alloc(m * topk)?,
            moe_indices: DeviceBuf::alloc(m * topk)?,
            ffn_gate: DeviceBuf::alloc(m * inter * 2)?,
            moe_act: DeviceBuf::alloc(m * topk * inter)?,
        })
    }
}

/// Complete DeepSeek-V4.1 `DSpark`-5 (3-layer MTP) native draft engine on GB300 SM103.
#[derive(Debug)]
pub struct DsparkState {
    /// `[5120, 15360]` `FP8`
    pub main_proj: Fp8Weight,
    /// `[5120]` `BF16`
    pub main_norm: DeviceBuf<u16>,
    /// Stacked `[1536, 5120]` `FP8` = `[mtp.0.attn.wkv; mtp.1.attn.wkv; mtp.2.attn.wkv]` for
    /// 1-GEMM `DSpark` main-KV seeding (inspired by `DeepSeek DeepInfer` `di_dflash.py`).
    pub main_kv_proj: Fp8Weight,
    /// Stacked `[3, 512]` `BF16` = `[mtp.0.attn.kv_norm; mtp.1.attn.kv_norm; mtp.2.attn.kv_norm]`.
    pub main_kv_norm: DeviceBuf<u16>,
    /// `[5120]` `BF16`
    pub final_norm: DeviceBuf<u16>,
    /// `[129280, 256]` `BF16` (replicated on all ranks for arbitrary global `prev_tok` lookups).
    pub markov_embed: DeviceBuf<u16>,
    /// `[local_vocab, 256]` `BF16` when `markov_head_sharded` (`ep_size > 1`), or `[129280, 256]` when unsharded.
    pub markov_head: DeviceBuf<u16>,
    /// Whether `markov_head` is vocab-sharded across ranks (`true` when `ep_size > 1`).
    pub markov_head_sharded: bool,
    /// Full `[129280, 256]` `BF16` Markov head in portable pinned host UVA on Rank 0 when sharded (0 VRAM),
    /// used solely by full-vocab Rank-0 probabilistic rejection-sampling kernels.
    pub markov_head_full_uva: Option<UvaPinnedBuf<u16>>,
    /// Optional packed MXFP4-E2M1 draft `lm_head` shard `[local_vocab, hidden / 2]` for greedy DSpark drafting.
    pub dspark_lm_head_mxfp4: Option<DeviceBuf<u8>>,
    /// Blackwell 128x4 swizzled UE8M0 block-32 scale buffer for `dspark_lm_head_mxfp4`.
    pub dspark_lm_head_sf: Option<DeviceBuf<u8>>,
    /// Workspace `[DSPARK_MAX_LOCAL_BATCH_TOKENS.max(1024), DSPARK_MARKOV_TOPK]` (`u64`, `2.0 MiB` = 1 `lm_head` chunk) for Wave 32C Top-256 fused Markov extraction.
    pub dspark_markov_topk_pairs: Option<DeviceBuf<u64>>,
    /// `[1024, 256]` `BF16` (512 KiB) gathered Markov embeddings for Tensor-Core Markov head (`<= 1024` rows, incl. Wave 62B Pass 2).
    pub markov_emb_tmp: DeviceBuf<u16>,
    /// Optional `mtp.2.confidence_head.proj.weight` (`[5376]` `BF16`) for varlen verification.
    pub confidence_weight: Option<DeviceBuf<u16>>,
    /// Number of `DSpark` routed experts pinned in GB300 `HBM3e` per MTP layer (target `128`).
    pub hbm_experts_per_layer: usize,
    /// Total `DSpark` routed experts per MTP layer (`128`).
    pub total_experts_per_layer: usize,
    /// Per-draft-token acceptance probabilities `[5]` written inside the captured draft graph.
    pub d_confidence: UvaPinnedBuf<f32>,
    /// Batched per-stream acceptance probabilities `[8 * 5]` written inside batched draft graphs.
    pub d_batch_confidence: UvaPinnedBuf<f32>,
    /// 3 MTP layers
    pub layers: Vec<DsparkLayerWeights>,
    /// Compact `HBM3e` activation scratch for batched multi-stream drafting (`nb in 2..=8`, `M <= 40`).
    pub batch_scratch: DsparkBatchScratch,
    /// [`max_batch`, 3 * 5120] `BF16`
    pub main_hidden: DeviceBuf<u16>,
    /// [`max_batch`, 5120] `BF16`
    pub main_x_raw: DeviceBuf<u16>,
    /// [`max_batch`, 5120] `BF16`
    pub main_x: DeviceBuf<u16>,
    /// [`max_batch`, 3 * 512] `BF16` (holds stacked 3-layer `main_kv_proj` output; legacy callers use `[0..b*512]`)
    pub main_kv_raw: DeviceBuf<u16>,
    /// [3, `max_batch`, 256, 528] `MXFP8`
    pub window_kv: DeviceBuf<u8>,
    /// `[40, 288]` `FP4-E4M3` (shared: B=1 uses `[0..5]`, batched uses `[0..nb*5]`)
    pub self_kv: DeviceBuf<u8>,
    /// [`max_batch`]
    pub d_seed_pos: UvaPinnedBuf<i32>,
    /// [`max_batch`]
    pub d_seed_slots: UvaPinnedBuf<i32>,
    /// `[5]`
    pub d_draft_tids: UvaPinnedBuf<u32>,
    /// `[5]`
    pub d_draft_pos: UvaPinnedBuf<i32>,
    /// `[5]`
    pub d_draft_slots: UvaPinnedBuf<i32>,
    /// `[1]`
    pub d_start_pos: UvaPinnedBuf<i32>,
    /// `[40, 128 + 5]` (shared: B=1 uses `[0..5]`, batched uses `[0..nb*5]`)
    pub d_topk_idxs: DeviceBuf<i32>,
    /// `[6]`: `[0]`=`first_tok`, `[1..6]`=draft`[0..5]`
    pub d_out_ids: UvaPinnedBuf<u32>,
    /// `[40]` batched draft input token IDs (Grace UVA, 0 HBM).
    pub d_batch_draft_tids: UvaPinnedBuf<u32>,
    /// `[40]` batched draft position IDs (Grace UVA, 0 HBM).
    pub d_batch_draft_pos: UvaPinnedBuf<i32>,
    /// `[40]` batched draft KV slot IDs (Grace UVA, 0 HBM).
    pub d_batch_draft_slots: UvaPinnedBuf<i32>,
    /// `[8]` per-stream `start_pos` for batched top-k index construction (Grace UVA, 0 HBM).
    pub d_batch_start_pos: UvaPinnedBuf<i32>,
    /// `[8 * 6]` per-stream Markov chain tokens (`[s*6 + 0]` = `first_tok`, `[s*6 + 1..6]` = drafts).
    pub d_batch_out_ids: UvaPinnedBuf<u32>,
    /// `[8]` per-stream temperature for batched probabilistic/mixed drafting (Grace UVA, 0 HBM).
    pub d_batch_prob_temp: UvaPinnedBuf<f32>,
    /// `[8]` per-stream `top_p` for batched probabilistic/mixed drafting (Grace UVA, 0 HBM).
    pub d_batch_prob_top_p: UvaPinnedBuf<f32>,
    /// `[8 * 5]` per-stream uniform RNG draws for batched probabilistic drafting (Grace UVA, 0 HBM).
    pub d_batch_prob_rng_u: UvaPinnedBuf<f32>,
    /// Persistent Markov-augmented draft logits `[5, vocab]` (2.47 MiB HBM) for B=1 rejection sampling.
    pub draft_logits: DeviceBuf<f32>,
    /// Multi-stream batched draft logits `[8 * 5, vocab]` (20.68 MiB HBM) for `B=2..=8`.
    pub draft_logits_batch: DeviceBuf<f32>,
    /// `[8 * 5]`
    pub d_batch_draft_ids: UvaPinnedBuf<u32>,
    /// `[1]`
    pub d_prob_temp: UvaPinnedBuf<f32>,
    /// `[1]`
    pub d_prob_top_p: UvaPinnedBuf<f32>,
    /// `[5]`
    pub d_prob_rng_u: UvaPinnedBuf<f32>,
    /// `[8 * 8]`: per-stream temp, `top_p`, `u_acc[0..5]`, `u_tail`
    pub d_reject_params: UvaPinnedBuf<f32>,
    /// `[8 * 6]`
    pub d_reject_tokens: UvaPinnedBuf<u32>,
    /// `[8]`
    pub d_reject_count: UvaPinnedBuf<u32>,
    /// Wave 34.5/56A/60A: Maximum concurrent streams supported for zero-gather DP-Attention sharded stochastic `DSpark` (`0`, `64`, `128`, `256`, `512`, `1024`, or up to `4096`).
    pub dp_prob_max_streams: usize,
    /// Wave 34.5/36B/56A/57B: Per-rank vocab-sharded Markov-augmented draft logits scratch
    /// `[min(dp_prob_max_streams, DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS) * DSPARK_MAX_DP_BATCH_K, head_local_vocab]` (`f32`, `110.7 MiB/GPU` at `128`).
    pub dp_prob_draft_local_logits: Option<DeviceBuf<f32>>,
    /// Wave 56A/57B/60A: Compact BF16 final-norm draft hidden states (`<= DSPARK_DP_PROB_H_FINAL_MAX_ROWS = 7,168` rows
    /// = `70.0 MiB/GPU`, ZERO extra VRAM for `C = 2048/4096`), used for on-demand draft-logit recompute during verify when `nb > 128`.
    pub dp_prob_draft_h_final: Option<DeviceBuf<u16>>,
    /// Wave 34.5: Per-stream temperatures `[DSPARK_MAX_DP_PROB_BATCH_STREAMS]` (host UVA, 0 VRAM).
    pub d_dp_prob_temps: UvaPinnedBuf<f32>,
    /// Wave 36B: Per-stream nucleus `top_p` cutoffs `[DSPARK_MAX_DP_PROB_BATCH_STREAMS]` (host UVA, 0 VRAM).
    pub d_dp_prob_top_ps: UvaPinnedBuf<f32>,
    /// Wave 34.5: Per-(step, stream) SplitMix64 RNG seeds `[DSPARK_MAX_DP_PROB_BATCH_STREAMS * DSPARK_MAX_K]` (host UVA, 0 VRAM).
    pub d_dp_prob_seeds: UvaPinnedBuf<u64>,
    /// Wave 34.5: Per-(step, stream) exact draft probabilities `q(d_j)` written by draft on Rank 0 (host UVA, 0 VRAM).
    pub d_dp_prob_step_q: UvaPinnedBuf<f32>,
    /// Wave 36B: Per-(step, stream) exact draft nucleus metadata `(q_max, q_tau, q_z_nuc)` written by draft on Rank 0 (host UVA, 0 VRAM).
    pub d_dp_prob_step_q_meta: UvaPinnedBuf<f32>,
    /// Wave 34.5/40A: Stream-major `[n_streams, MAX_CHAINED_VERIFY_K]` draft token IDs for sharded reject-verify (host UVA, 0 VRAM).
    pub d_dp_prob_verify_draft_ids: UvaPinnedBuf<u32>,
    /// Wave 34.5/40A: Stream-major `[n_streams, MAX_CHAINED_VERIFY_K]` exact `q(d_j)` probs for sharded reject-verify (host UVA, 0 VRAM).
    pub d_dp_prob_verify_q_probs: UvaPinnedBuf<f32>,
    /// Wave 36B: Stream-major `[n_streams, k_steps, 3]` exact `(q_max, q_tau, q_z_nuc)` for sharded top-p reject-verify (host UVA, 0 VRAM).
    pub d_dp_prob_verify_q_meta: UvaPinnedBuf<f32>,
    /// Wave 56A/57B: Stream-major `[DSPARK_DP_CHUNK_MAX_STREAMS, DSPARK_MAX_K]` exact Markov `prev_tok` IDs
    /// staged for on-demand draft-logit recompute in `run_dp_sharded_reject_verify_chunk` (host UVA, 0 VRAM).
    pub d_dp_prob_verify_prev_toks: UvaPinnedBuf<u32>,
    /// Wave 34.5/40A: Stream-major `[n_streams, MAX_CHAINED_VERIFY_K + 1]` verified output tokens written on Rank 0 (host UVA, 0 VRAM).
    pub d_dp_prob_out_toks: UvaPinnedBuf<u32>,
    /// Wave 34.5: Per-stream verified token counts `[n_streams]` written on Rank 0 (host UVA, 0 VRAM).
    pub d_dp_prob_out_counts: UvaPinnedBuf<u32>,
    /// Wave 40A: Per-stream `DSpark` draft-depth limits `[DSPARK_MAX_DP_PROB_BATCH_STREAMS]` for chained verify (host UVA, 0 VRAM).
    pub(crate) d_dp_prob_dspark_k_limits: UvaPinnedBuf<u32>,
    /// Wave 62B: Compacted rejected-row indices `[1024]` into `dp_prob_draft_h_final` for Pass 2 gather (host UVA, 0 VRAM).
    pub(crate) d_dp_prob_rej_h_rows: UvaPinnedBuf<u32>,
    /// Wave 62B: Original rejected step `j*` per compacted row `[1024]` for bit-exact Pass 2 RNG (host UVA, 0 VRAM).
    pub(crate) d_dp_prob_rej_steps: UvaPinnedBuf<u32>,
    /// Wave 62B: Output residual token IDs `[1024]` written by Pass 2 on Rank 0 (host UVA, 0 VRAM).
    pub(crate) d_dp_prob_rej_out_toks: UvaPinnedBuf<u32>,
    /// Wave 34.5: Rank-0 map `orig_stream_idx -> draft_slot` inside `dp_prob_draft_h_final` / `dp_prob_draft_local_logits` from the most recent sharded stochastic draft.
    pub dp_prob_last_draft_slots: Vec<usize>,
    /// Wave 34.5/36C: Rank-0 exact `q(d_j)` probabilities `[orig_stream_idx][0..DSPARK_MAX_K]` from the most recent sharded stochastic draft.
    pub dp_prob_last_q_probs: Vec<[f32; crate::dspark_control::DSPARK_MAX_K]>,
    /// Wave 36B: Rank-0 exact `(q_max, q_tau, q_z_nuc)` per-step metadata `[orig_stream_idx][0..DSPARK_MAX_K]` when `dp_prob_last_has_top_p`.
    pub dp_prob_last_q_meta: Vec<[[f32; 3]; crate::dspark_control::DSPARK_MAX_K]>,
    /// Wave 56A/60A: Rank-0 exact Markov `prev_tok` table `[draft_slot * dp_prob_last_saved_k_stride + step]` from the most recent sharded stochastic draft.
    pub dp_prob_draft_prev_toks: Vec<u32>,
    /// Wave 36C/60A: Draft block stride (`1`, `3`, `5`, `7`, `9`, or `11`) used on the most recent sharded draft.
    pub dp_prob_last_block: usize,
    /// Wave 60A: Row stride per stream stored inside `dp_prob_draft_h_final` and `dp_prob_draft_prev_toks`
    /// (`== dp_prob_last_block` whenever `total_slots * block <= h_final_cap_rows`, else `k_steps`).
    pub dp_prob_last_saved_k_stride: usize,
    /// Wave 36B: True iff the most recent sharded stochastic draft included any `top_p < 0.9999` stream.
    pub dp_prob_last_has_top_p: bool,
    /// Wave 56A/57B: True iff `dp_prob_draft_local_logits` holds ALL drafted streams' live Markov-augmented logits
    /// directly (`nb <= DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS` in a single chunk at `draft_stream_off == 0`),
    /// enabling the zero-copy, zero-recompute verify fast path for `C = 1..=128`.
    pub dp_prob_logits_direct_valid: bool,
    /// Wave 34.5: True iff the most recent sharded stochastic draft state is live for the current decode batch.
    pub dp_prob_last_valid: bool,
    /// Single-stream greedy draft graphs keyed by `draft_k` (`5` or `7`).
    pub draft_graphs: HashMap<usize, CudaGraphExec>,
    /// Single-stream exact probabilistic draft graphs keyed by `k_steps` (`1`, `2`, `3`, `5`, `7`).
    pub draft_prob_graphs: HashMap<usize, CudaGraphExec>,
    /// Batched greedy multi-stream draft graphs keyed by `nb` (`2..=8`).
    pub draft_batch_greedy_graphs: HashMap<usize, CudaGraphExec>,
    /// Batched probabilistic/mixed multi-stream draft graphs keyed by `(nb, k_steps)`.
    pub draft_batch_prob_graphs: HashMap<(usize, usize), CudaGraphExec>,
    /// Dedicated stochastic verify CUDA Graphs keyed by `b = k_steps + 1` (`2..=8`):
    /// L0..L39 + `lm_head` + fused `ds_dspark_reject_sample_reuse_k_f32` overlapped with `aux_stream` `DSpark` KV seeding.
    pub verify_prob_graphs: HashMap<usize, CudaGraphExec>,
    /// Per-batch-size seed graph that resets the step state before each lauch.
    pub seed_graphs: HashMap<usize, CudaGraphExec>,
    /// Wave 67B: Local draft token counts `local_b` whose DSpark dense (`wq_b`, `wo_b`,
    /// `shared_w13_full`, `shared_w2_full`, `gate_weight`) cuBLASLt plans have been pre-warmed.
    pub(super) warmed_dspark_local_b: std::collections::HashSet<usize>,
}

/// One 128-token block of sliding-window KV (40 backbone + 3 MTP layers) stored in plain Grace RAM.
/// `Arc`-shared across derived `PrefixSnapshot`s so multi-turn conversations never duplicate history,
/// and populated from a pre-allocated 2-bank pinned bounce pool (ZERO per-block `cudaHostAlloc`!).
const PREFIX_WIN_BLOCK: usize = 128; // matches SLIDING_WINDOW (<= WINDOW_RING_CAP = 192)
const MAX_PREFIX_WIN_BLOCKS_PER_SNAP: usize = 1024; // up to 131,072 tokens of partial-prefix reuse (0 HBM, Grace LRU cap)
const MAX_WIN_BOUNCE_SLOTS: usize = PREFILL_MAX_M / PREFIX_WIN_BLOCK; // 64 blocks per M<=8192 chunk
const MAX_MTP_BOUNCE_SLOTS: usize = PREFILL_DSPARK_TAIL_M / PREFIX_WIN_BLOCK; // 4 blocks in trailing 512

#[derive(Debug)]
struct WindowBlock {
    window_kv: Vec<u8>, // [40, 128, 528] = 2.70 MiB plain Grace RAM (0 cudaHostAlloc!)
    mtp_window_kv: Option<Vec<u8>>, // [3, 128, 528] = 0.20 MiB plain Grace RAM
    approx_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingWinBlock {
    seq_slot: usize,
    block_idx: usize,
    bounce_slot: usize,
    mtp_bounce_slot: Option<usize>,
}

/// One ping-pong bank of pre-allocated pinned Grace UVA bounce buffers for async D2H `WindowBlock` capture.
#[derive(Debug)]
struct WinBlockBounceBank {
    window_kv: UvaPinnedBuf<u8>, // [MAX_WIN_BOUNCE_SLOTS, n_layers, 128, 528] (~87 MiB Grace RAM)
    mtp_window_kv: UvaPinnedBuf<u8>, // [MAX_MTP_BOUNCE_SLOTS, 3, 128, 528] (~0.8 MiB Grace RAM)
    ready_ev: CudaEvent,
    dma_in_flight: bool,
    pending: Vec<PendingWinBlock>,
}

/// Reusable 2-bank pinned bounce pool allocated ONCE at model load (0 HBM, ~175 MiB Grace RAM).
#[derive(Debug)]
struct WinBlockBouncePool {
    banks: [WinBlockBounceBank; 2],
    next_bank: usize,
    n_layers: usize,
    blk_bytes: usize,
    /// Recycled already-faulted hugepage `window_kv` buffers (capped at 256 blocks ~690 MiB Grace RAM).
    free_win_bufs: Vec<Vec<u8>>,
}

const MAX_RECYCLED_WIN_BUFS: usize = 256;

impl WinBlockBouncePool {
    fn alloc(n_layers: usize) -> Result<Self> {
        let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
        let max_slots = MAX_PREFILL_GROUP * MAX_WIN_BOUNCE_SLOTS;
        let win_total = max_slots * n_layers * blk_bytes;
        let mtp_total = MAX_MTP_BOUNCE_SLOTS * ds41::NUM_MTP_LAYERS * blk_bytes;
        let make_bank = || -> Result<WinBlockBounceBank> {
            Ok(WinBlockBounceBank {
                window_kv: UvaPinnedBuf::alloc(win_total)?,
                mtp_window_kv: UvaPinnedBuf::alloc(mtp_total)?,
                ready_ev: CudaEvent::new()?,
                dma_in_flight: false,
                pending: Vec::with_capacity(max_slots),
            })
        };
        Ok(Self {
            banks: [make_bank()?, make_bank()?],
            next_bank: 0,
            n_layers,
            blk_bytes,
            free_win_bufs: Vec::with_capacity(MAX_RECYCLED_WIN_BUFS),
        })
    }

    #[inline]
    fn recycle_blocks(&mut self, blocks: impl IntoIterator<Item = Arc<WindowBlock>>) {
        let want_bytes = self.n_layers * self.blk_bytes;
        for blk in blocks {
            if self.free_win_bufs.len() >= MAX_RECYCLED_WIN_BUFS {
                break;
            }
            if let Ok(wb) = Arc::try_unwrap(blk)
                && wb.window_kv.len() == want_bytes
            {
                self.free_win_bufs.push(wb.window_kv);
            }
        }
    }

    fn drain_bank(
        &mut self,
        bank_idx: usize,
        slot_win_blocks: &mut [Vec<Arc<WindowBlock>>],
    ) -> Result<()> {
        let bank = &mut self.banks[bank_idx];
        if bank.dma_in_flight {
            bank.ready_ev.sync()?;
            bank.dma_in_flight = false;
        }
        if bank.pending.is_empty() {
            return Ok(());
        }
        let win_blk_bytes = self.n_layers * self.blk_bytes;
        let mtp_blk_bytes = ds41::NUM_MTP_LAYERS * self.blk_bytes;

        // Track per-slot expected block_idx and allocate/pop destination buffers sequentially on
        // the calling thread (zero mmap_lock contention across threads, 2 MiB THP, zero zero-fill).
        let mut expected_len = vec![0usize; slot_win_blocks.len()];
        for (i, v) in slot_win_blocks.iter().enumerate() {
            expected_len[i] = v.len();
        }
        let mut jobs: Vec<(PendingWinBlock, Vec<u8>, Option<Vec<u8>>)> =
            Vec::with_capacity(bank.pending.len());
        for p in bank.pending.drain(..) {
            if p.seq_slot >= slot_win_blocks.len() {
                continue;
            }
            let cur_len = expected_len[p.seq_slot];
            if p.block_idx != cur_len {
                continue;
            }
            expected_len[p.seq_slot] = cur_len + 1;
            let window_kv = self
                .free_win_bufs
                .pop()
                .unwrap_or_else(|| alloc_u8_uninit_cap_thp(win_blk_bytes));
            let mtp_window_kv = p
                .mtp_bounce_slot
                .map(|_| alloc_u8_uninit_cap_thp(mtp_blk_bytes));
            jobs.push((p, window_kv, mtp_window_kv));
        }

        // Copy all pending WindowBlocks in parallel across all 72 Grace Neoverse-V2 cores!
        let win_sl = bank.window_kv.as_slice();
        let mtp_sl = bank.mtp_window_kv.as_slice();
        if jobs.len() >= 2 {
            jobs.par_iter_mut()
                .for_each(|(p, window_kv, mtp_window_kv)| {
                    let w_off = p.bounce_slot * win_blk_bytes;
                    fill_u8_vec(window_kv, &win_sl[w_off..w_off + win_blk_bytes]);
                    if let (Some(ms), Some(buf)) = (p.mtp_bounce_slot, mtp_window_kv.as_mut()) {
                        let m_off = ms * mtp_blk_bytes;
                        fill_u8_vec(buf, &mtp_sl[m_off..m_off + mtp_blk_bytes]);
                    }
                });
        } else if let Some((p, window_kv, mtp_window_kv)) = jobs.first_mut() {
            let w_off = p.bounce_slot * win_blk_bytes;
            fill_u8_vec(window_kv, &win_sl[w_off..w_off + win_blk_bytes]);
            if let (Some(ms), Some(buf)) = (p.mtp_bounce_slot, mtp_window_kv.as_mut()) {
                let m_off = ms * mtp_blk_bytes;
                fill_u8_vec(buf, &mtp_sl[m_off..m_off + mtp_blk_bytes]);
            }
        }

        for (p, window_kv, mtp_window_kv) in jobs {
            let approx_bytes = win_blk_bytes
                + if mtp_window_kv.is_some() {
                    mtp_blk_bytes
                } else {
                    0
                };
            slot_win_blocks[p.seq_slot].push(Arc::new(WindowBlock {
                window_kv,
                mtp_window_kv,
                approx_bytes,
            }));
        }
        Ok(())
    }

    /// Drain both banks in strict chronological order (oldest `next_bank` first, newest `next_bank ^ 1` second).
    fn drain_all(&mut self, slot_win_blocks: &mut [Vec<Arc<WindowBlock>>]) -> Result<()> {
        let oldest = self.next_bank;
        let newest = oldest ^ 1;
        self.drain_bank(oldest, slot_win_blocks)?;
        self.drain_bank(newest, slot_win_blocks)?;
        Ok(())
    }

    fn count_pending_for_slot(&self, seq_slot: usize) -> usize {
        self.banks
            .iter()
            .flat_map(|b| b.pending.iter())
            .filter(|p| p.seq_slot == seq_slot)
            .count()
    }

    fn discard_slot(&mut self, seq_slot: usize) {
        for bank in &mut self.banks {
            bank.pending.retain(|p| p.seq_slot != seq_slot);
        }
    }
}

/// Allocates a `u8` buffer whose `len` bytes are *uninitialised* capacity, backed by 2 MiB
/// transparent hugepages (`MADV_HUGEPAGE`) for buffers >= 2 MiB, eliminating the single-threaded
/// zero-fill and 4 KiB page-fault churn before a full-buffer parallel memcpy.
#[inline]
fn alloc_u8_uninit_cap_thp(len: usize) -> Vec<u8> {
    let v = Vec::with_capacity(len);
    if len >= 2 * 1024 * 1024 {
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        let ptr = ptr_usize(v.as_ptr());
        let page_aligned = ptr & !4095usize;
        let adj_len = len + (ptr - page_aligned);
        // SAFETY: the range handed to `madvise` starts page-aligned inside the buffer just
        // allocated and cannot alias other live host state.
        unsafe {
            let _ = madvise(
                addr_ptr_mut::<core::ffi::c_void>(page_aligned),
                adj_len,
                MADV_HUGEPAGE,
            );
        }
    }
    v
}

#[inline]
fn fill_u8_vec(dst: &mut Vec<u8>, src: &[u8]) {
    if dst.is_empty() {
        const PAR_THRESHOLD: usize = 1024 * 1024; // 1 MiB
        const CHUNK: usize = 256 * 1024; // 256 KiB per rayon task
        let spare = &mut dst.spare_capacity_mut()[..src.len()];
        if src.len() < PAR_THRESHOLD {
            spare.write_copy_of_slice(src);
        } else {
            spare
                .par_chunks_mut(CHUNK)
                .zip(src.par_chunks(CHUNK))
                .for_each(|(d, s)| {
                    d.write_copy_of_slice(s);
                });
        }
        // SAFETY: the copy above initialised exactly `src.len()` bytes of the former spare
        // capacity, so `set_len` promotes only initialised bytes.
        unsafe {
            dst.set_len(src.len());
        }
    } else {
        debug_assert_eq!(
            dst.len(),
            src.len(),
            "the buffer lengths and strides must agree"
        );
        par_copy_u8(dst.as_mut_slice(), src);
    }
}

/// Allocates a hugepage-backed `u8` snapshot buffer and fills it from `src` in one step.
#[inline]
fn u8_copy_alloc_thp(src: &[u8]) -> Vec<u8> {
    let mut v = alloc_u8_uninit_cap_thp(src.len());
    fill_u8_vec(&mut v, src);
    v
}

/// 72-core parallel Grace memcpy for large ATS KV buffers (`>= 1 MiB` -> ~400 GB/s, zero CUDA calls).
#[inline]
fn par_copy_u8(dst: &mut [u8], src: &[u8]) {
    const PAR_THRESHOLD: usize = 1024 * 1024; // 1 MiB
    debug_assert_eq!(
        dst.len(),
        src.len(),
        "the buffer lengths and strides must agree"
    );
    if dst.len() < PAR_THRESHOLD {
        dst.copy_from_slice(src);
    } else {
        const CHUNK: usize = 256 * 1024; // 256 KiB per rayon task
        dst.par_chunks_mut(CHUNK)
            .zip(src.par_chunks(CHUNK))
            .for_each(|(d, s)| d.copy_from_slice(s));
    }
}

/// Zero-copy paged Grace-UVA prefix snapshot!
/// `compress_kv` & `index_k` are retained by physical page ID (`kv_pages`) in `ScratchBuffers::paged_kv`
/// with **0 bytes copied** on save/restore and single-page fork-on-write on partial-tail append.
/// `window_kv`, `mtp_window_kv`, and `comp_*_state` transfer through one pre-allocated pinned bounce buffer.
#[derive(Debug)]
struct PrefixSnapshot {
    prefix_tokens: Vec<u32>,
    prefix_images: Vec<crate::image_prefix::ImageSpan>,
    engram_hist: [i64; 3],
    window_kv: Vec<u8>,             // [40, 256, 528] MXFP8
    mtp_window_kv: Option<Vec<u8>>, // [3, 256, 528] MXFP8
    /// 128-token block history covering `[0 .. window_blocks.len() * 128)` for arbitrary partial-prefix reuse!
    window_blocks: Vec<Arc<WindowBlock>>,
    /// Refcounted physical page IDs per KV source (`0..4`) covering `[0 .. ceil(comp_len / 256))`.
    kv_pages: [Vec<u32>; 4],
    comp_kv_state: Vec<Vec<f32>>, // 3 x [32, 512]
    comp_sc_state: Vec<Vec<f32>>, // 3 x [32, 512]
    approx_bytes: usize,
    last_used: u64,
    hit_count: u64,
    kind: crate::prefix_policy::PrefixSnapshotKind,
    cache_salt: Option<String>,
    /// `0` for normal unshifted snapshots; `1` for snapshots created from a `CacheSlide`-jumped
    /// sequence (prevents compounding `FP4` RoPE re-quantization across multiple shift generations).
    shift_generation: u8,
}

/// In-flight asynchronous `save_prefix_snapshot` whose `~6.2 MiB` D2H bounce copies
/// (`window_kv` + `mtp_window_kv` + `comp_{kv,sc}_state`) execute on `swap_stream`
/// off the prefill → token-1 critical path.
///
/// Race-freedom & cache-hit invariants:
/// 1. Physical `paged_kv` pages for `[0..comp_len)` are retained (refcount incremented) at
///    launch time so any subsequent write to `seq_slot` triggers fork-on-write on shared pages.
/// 2. Before `self.stream` executes any kernel writing `seq_slot`'s `window_kv` /
///    `mtp_window_kv` / `comp_{kv,sc}_state`, `wait_pending_prefix_save_for_slot` issues a
///    GPU-side `ev_prefix_d2h_done.wait_on(&self.stream)` (zero CPU sync stall!).
/// 3. Before `restore_prefix_snapshot`, before another `save_prefix_snapshot`, and before
///    `reset_slot_prefix_blocks` / `release_idle_slot_kv_if_held`, `flush_pending_prefix_save`
///    deterministically syncs `ev_prefix_d2h_done`, unpacks `prefix_bounce_u8` into Grace RAM,
///    and inserts the `PrefixSnapshot` into `self.prefix_cache` (preserving
///    `PrefixCacheThinking.tla` `NeverMissPriorPromptOnNextTurn`).
#[derive(Debug)]
struct PendingPrefixSave {
    seq_slot: usize,
    prefix_tokens: Vec<u32>,
    prefix_images: Vec<crate::image_prefix::ImageSpan>,
    engram_hist: [i64; 3],
    has_mtp: bool,
    cache_salt: Option<String>,
    kind: crate::prefix_policy::PrefixSnapshotKind,
    win_total: usize,
    mtp_total: usize,
    st_elems: usize,
    base_approx_bytes: usize,
    want_blocks: usize,
    kv_pages: [Vec<u32>; 4],
    /// TRUE once `self.stream` has already issued `ev_prefix_d2h_done.wait_on(&self.stream)`.
    stream_waited: bool,
    /// `0` for normal snapshots, `1` for snapshots saved from a `CacheSlide`-jumped sequence.
    shift_generation: u8,
}

const MAX_PREFIX_SNAPSHOTS: usize = 64;
const MAX_PREFIX_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB Grace UVA LRU cap

/// Whether a prefill chunk `[cur .. cur + k)` must seed `DSpark`'s 128-token sliding-window KV cache.
///
/// `DSpark` attends only to the trailing `SLIDING_WINDOW` (128) tokens at decode time, while
/// tail-ring partial-prefix snapshots (`WINDOW_RING_CAP = 256`) can restore any strict prefix
/// within the trailing 256 tokens of `plen - 1`. Seeding chunks that overlap
/// `[plen - 257 .. plen)` (or `[target - 256 .. target)` for an explicit shared-prefix snapshot)
/// keeps decode and tail-ring partial-prefix snapshots 100% bit-exact while skipping >98% of
/// redundant `dspark_seed_kv` calls on long prompts.
pub(crate) fn prefill_chunk_needs_dspark_seed(
    cur: usize,
    k: usize,
    plen: usize,
    shared_target: Option<usize>,
) -> bool {
    let end = cur.saturating_add(k);
    if end > plen.saturating_sub(WINDOW_RING_CAP + 1) {
        return true;
    }
    if let Some(t) = shared_target
        && cur < t
        && end > t.saturating_sub(WINDOW_RING_CAP)
    {
        return true;
    }
    false
}

/// Whether the entire 128-token `WindowBlock` `[end_pos - 128 .. end_pos)` has valid `DSpark` KV
/// seeded in `dsp.window_kv` (so `capture_prefill_window_block` never copies unseeded state and
/// skips wasted `cudaHostAlloc` + D2H traffic on unseeded blocks).
#[cfg(test)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
)]
pub(crate) fn prefill_block_has_dspark_seed(
    end_pos: usize,
    plen: usize,
    shared_target: Option<usize>,
    cached_tokens: usize,
    slot_dspark_synced: bool,
) -> bool {
    if end_pos < PREFIX_WIN_BLOCK {
        return false;
    }
    let blk_start = end_pos - PREFIX_WIN_BLOCK;
    if blk_start < cached_tokens && !slot_dspark_synced {
        return false;
    }
    if blk_start >= plen.saturating_sub(WINDOW_RING_CAP + 1) {
        return true;
    }
    if let Some(t) = shared_target
        && end_pos <= t
        && blk_start >= t.saturating_sub(WINDOW_RING_CAP)
    {
        return true;
    }
    false
}

#[derive(Debug, Clone, Copy)]
enum IdleWarmupTask {
    DsparkSeed(usize),
    DecodeGraph(usize),
    PrefillSmallGraph(usize),
    PrefillLargeStrip(usize),
}

/// Whether an asynchronous `dspark_seed_kv` graph launch is currently in flight on `self.stream`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AsyncDsparkSeedState {
    Idle,
    InFlight,
}

/// Real DeepSeek-V4.1-Flash-1214 runner on NVIDIA GB300 SM103.
#[derive(Debug)]
pub struct Gb300ModelRunner {
    /// Fixed GB300 `ATS` devic handle the runner owns.
    pub device: Gb300Device,
    /// Main `HBM3e`/`UVa` compute stream.
    pub stream: CudaStream,
    /// Auxiliary stream for overlapped work (idle warmup, prefetch).
    pub aux_stream: CudaStream,
    /// Low-priority DMA Copy-Engine stream for zero-stall 2-phase async HBM<->UVA hot-swap promotion.
    pub swap_stream: CudaStream,
    /// SM-partitioned CUDA Green Context compute stream (`172 SMs` on RTX PRO 6000) for Dual-Batch Overlap (DBO).
    pub gc_compute_stream: CudaStream,
    /// SM-partitioned CUDA Green Context aux stream (shares compute SM partition) for DBO overlapped shared/HC/KV ops.
    pub gc_aux_stream: CudaStream,
    /// SM-partitioned CUDA Green Context communication stream (`16 SMs` reserved, zero SM starvation) for PCIe 5.0 Ring AG/RS.
    pub gc_comm_stream: CudaStream,
    /// Pending Phase-1 async H2D copies: (`layer_id`, `expert_id`, `dest_hbm_slot`, `swap_event_idx`).
    pub pending_swaps: VecDeque<(usize, usize, usize, usize)>,
    /// Per-swap completion events on `swap_stream` for zero-blocking immediate pre-verify commits.
    swap_events: Vec<CudaEvent>,
    swap_ev_cursor: usize,
    /// Pinned 2-bank commit + 1-bank evict patch staging for 1-launch Compute-Engine patching (0 H2D CE blocking!).
    commit_ptr_stage: [UvaPinnedBuf<ffi::DsExpertPtrPatch>; 2],
    commit_mask_stage: [UvaPinnedBuf<ffi::DsMaskPatch>; 2],
    commit_stage_bank: usize,
    evict_ptr_stage: UvaPinnedBuf<ffi::DsExpertPtrPatch>,
    evict_mask_stage: UvaPinnedBuf<ffi::DsMaskPatch>,
    /// Round-robin starting layer for fair cross-layer hot-swap promotion.
    pub swap_layer_cursor: usize,
    /// Deterministic `P(e_{L+1} | e_L)` cross-layer expert transition predictor (Grace RAM, 0 HBM).
    pub(super) expert_predictor: expert_interest::CrossLayerExpertPredictor,
    /// Event that forks the attention branch off `stream`.
    pub ev_fork_attn: CudaEvent,
    /// Event signalled once the attention branch wrote its KV.
    pub ev_join_kv: CudaEvent,
    /// Event signalled once the attention branch re-joined `stream`.
    pub ev_join_attn: CudaEvent,
    /// Event that forks the routed-FFN branch off `stream`.
    pub ev_fork_ffn: CudaEvent,
    /// Event that forks the shared-expert path.
    pub ev_fork_shared: CudaEvent,
    /// Event signalled once the routed-FFN branch re-joined `stream`.
    pub ev_join_ffn: CudaEvent,
    /// Per-step pinned Grace arena for metadata, KV tables and request formatting.
    pub step_arena: PinnedArena,
    /// Embedding table in portable pinned host DDR5 (zero VRAM, shared across all N GPUs!).
    pub embed_weight: Option<Arc<UvaPinnedBuf<u16>>>,
    /// Final RMS-norm `BF16` weight `[5120]`.
    pub final_norm: DeviceBuf<u16>,
    /// Output head `BF16` weight (`[local_vocab, 5120]` sharded across all `ep_size` GPUs).
    pub head_weight: Option<DeviceBuf<u16>>,
    /// Global starting vocab row owned by this rank (`0` when `ep_size == 1`).
    pub head_vocab_offset: usize,
    /// Number of vocab rows owned by this rank (`VOCAB_SIZE` when `ep_size == 1`).
    pub head_local_vocab: usize,
    /// Per-rank `[max_batch.max(40), head_local_vocab]` F32 staging buffer for vocab-sharded LM head.
    pub head_local_logits: Option<DeviceBuf<f32>>,
    /// Optional certified-exact Blackwell MXFP8 progressive `lm_head` (allocated only when live
    /// HBM headroom preserves `>= 2 GiB` reserve).
    pub progressive_lm_head: Option<ProgressiveLmHeadMxfp8>,
    /// Full 1M Compressed `YaRN` `RoPE` (`160k` theta, layers `2..39`) in 1.8 TB/s GDDR7!
    pub rope_cos_sin: DeviceBuf<f32>,
    /// Full 1M Sliding-window base `RoPE` (10k theta, layers 0..1 & `DSpark`) in 1.8 TB/s GDDR7!
    pub rope_cos_sin_sw: DeviceBuf<f32>,
    /// All 40 backbone layer weight sets.
    pub layers: Vec<LayerWeights>,
    /// Per-step activations, KV scratch and staging buffers.
    pub scratch: ScratchBuffers,
    /// Dedicated large-chunk (M<=512) reusable prefill scratch (~180 MiB `HBM3e`).
    pub prefill_scratch: Option<PrefillScratch>,
    /// Whole-step captured CUDA Graph per batch size (benchmark path).
    pub graphs: HashMap<usize, CudaGraphExec>,
    /// Whole-step captured CUDA Graph per batch size (full real-KV + Engram + Indexer path!).
    pub real_graphs: HashMap<usize, CudaGraphExec>,
    /// Whole-step captured CUDA Graph per batch size (`1..=16`) using certified-exact MXFP8
    /// progressive `lm_head` for greedy unmasked decode steps (preserves `real_graphs` for
    /// stochastic / masked steps that require full-vocab `scratch.logits`).
    pub real_graphs_prog: HashMap<usize, CudaGraphExec>,
    /// Intermediate-prefill CUDA Graph per chunk size (skips dead Layer 39 post-KV + LM head + argmax).
    pub real_prefill_graphs: HashMap<usize, CudaGraphExec>,
    /// Counter for throttling hot-swap scans during intermediate prefill chunks.
    prefill_swap_tick: u32,
    /// Grace-CPU mmap store + Engram hasher (0 HBM for 189.1 GiB n-gram tables!).
    pub store: Option<Arc<SafetensorsStore>>,
    /// Grace-CPU Engram gather/dequant engine over the 189 GiB mmapped tables.
    pub engram_hasher: Option<Arc<EngramHasher>>,
    /// Cached raw mmap byte views for layers.{1,14}.engram.embed.{weight,scale} (kept alive by `store`).
    engram_table_ptrs: Option<[(usize, usize, usize, usize); 2]>,
    engram_epoch: u32,
    /// Native DeepSeek-V4.1 `DSpark`-5 (3-layer MTP) speculative draft state.
    pub dspark: Option<DsparkState>,
    /// Online monotonic confidence calibrator and cost-aware adaptive `DSpark` / PLD controller.
    dspark_controller: crate::dspark_control::DsparkController,
    /// Drafter used by the most recent `forward_real_dspark_decode_{b1,batch}` step.
    last_decode_drafter: LastDecodeDrafter,
    /// `ViT` + Aligner encoder weights (`Arc`-shared across all N GPUs, 0 VRAM), absent for text-only checkpoints.
    pub vision: Option<Arc<crate::vision::VisionState>>,
    /// Bounded LRU Grace-UVA shared-prefix KV cache (0 HBM, ~35us NVLink-C2C restore!).
    prefix_cache: Vec<PrefixSnapshot>,
    prefix_cache_clock: u64,
    /// Per-slot incremental 128-token encoder-only (`0..=20`) window blocks captured during prefill.
    slot_win_blocks: Vec<Vec<Arc<WindowBlock>>>,
    /// Per-slot minimum valid SWA position for encoder layers (`0..=20`, non-zero during Encoder SWA bounded replay).
    slot_enc_min_win_pos: Vec<usize>,
    /// Per-slot minimum valid SWA position for decoder layers (`21..39`, non-zero after encoder-only `WindowBlock` restore).
    slot_dec_min_win_pos: Vec<usize>,
    /// Pre-allocated 2-bank pinned bounce pool for zero-cudaHostAlloc async `WindowBlock` capture (0 HBM).
    win_bounce: Option<WinBlockBouncePool>,
    /// Pre-allocated ~6.2 MiB pinned bounce buffer for zero-cudaHostAlloc `save/restore_prefix_snapshot`
    /// (`window_kv` 5.16 MiB MXFP8 + `mtp_window_kv` 0.39 MiB MXFP8 + `6 x comp_state` 0.38 MiB; 0 HBM).
    prefix_bounce_u8: Option<UvaPinnedBuf<u8>>,
    /// Cross-stream fence: `self.stream` records when `window_kv`/`comp_*_state` are ready for
    /// async `save_prefix_snapshot` D2H on `self.swap_stream`.
    ev_prefix_src_ready: CudaEvent,
    /// Cross-stream fence: `self.swap_stream` records when `prefix_bounce_u8` D2H copies finish.
    ev_prefix_d2h_done: CudaEvent,
    /// In-flight async `save_prefix_snapshot` waiting for CPU `Vec<u8>` finalization off the
    /// prefill → token-1 critical path.
    pending_prefix_save: Option<PendingPrefixSave>,
    /// TRUE when an intermediate (`!is_final`) `forward_real_prefill_large` chunk is still executing
    /// asynchronously on `main_stream`/`swap_stream`; must be flushed before switching lanes to
    /// decode, hot-swap, or prefix snapshot (verified by `specs/Gb300Engine.tla`).
    prefill_async_in_flight: bool,
    /// Tracks whether an asynchronous `dspark_seed_kv` graph launch (from a non-final small
    /// prefill chunk or warmup) has not yet been synchronized on `self.stream`.
    dspark_seed_state: AsyncDsparkSeedState,
    /// Optional lock-free telemetry metrics handle for live flight-recorder & stall watchdog.
    metrics: Option<Arc<EngineMetrics>>,
    /// Loads and runs without touching the hot-expert traffic cache.
    pub is_probe_mode: bool,
    /// Marks the deferred idle graph warmup as in progress.
    pub in_warmup: bool,
    /// Monotonic step clock the hot-swap policy stamps evictions with.
    pub swap_step_clock: u32,
    /// Non-zero when at least one row in `scratch.d_logit_mask` is armed for the next decode step.
    logit_mask_rows: usize,
    /// Deferred post-boot CUDA Graph / cuBLASLt warmup queue drained incrementally on idle ticks.
    idle_warmup_queue: VecDeque<IdleWarmupTask>,
    /// Cumulative observed GPU expert hits `[num_layers][384]` persisted to
    /// `$HOME/.cache/deepseek-scratch/hot-experts-v1.bin` to seed warm-boot residency (Card AR6).
    cumulative_expert_hits: Vec<Vec<u64>>,
    /// Routed experts resident in `HBM3e` after the load-time tiering.
    pub loaded_hbm_experts: usize,
    /// Routed experts resident in Grace `UVa` after the load-time tiering.
    pub loaded_uva_experts: usize,
    /// Arbitrary-N SM120 Expert-Parallel rank (`0..ep_size`).
    pub ep_rank: usize,
    /// Arbitrary-N SM120 Expert-Parallel world size (`1..=16`, e.g. 4, 7, 9).
    pub ep_size: usize,
    /// Wave 41B routed-expert TP slice layout (`tp_size in {1, 2, 4}`).
    pub(super) expert_layout: ExpertLayout,
    /// On worker ranks (`ep_rank > 0`): raw pointers to Rank 0's portable pinned Engram staging & flags.
    pub(super) shared_engram: Option<ep_mesh::SharedEngramPtrs>,
    /// True arbitrary-N DP-Attention (`DP=N` attention + `EP=N` MoE) mode flag.
    pub dp_attn_enabled: bool,
    /// Wave 34C: When `true`, every DP rank holds the full un-sliced `shared_w13`/`shared_w2`
    /// (`[4608, 5120]` / `[5120, 2304]`) so local Shared Expert overlaps concurrently with 0-SM `CE_AG`!
    pub dp_shared_full: bool,
    /// Per-GPU compact MoE & LM-head scratch buffers for `DP=N` (`B_global <= 512`).
    pub(super) dp_scratch: Option<dp_attn::DpScratch>,
    /// Persistent L3 Gen-5 NVMe `kvpark` prefix cache + shared DDR5 L2 mirror (`/var/lib/kvpark-sage`).
    pub(super) kvpark_l3: Option<Arc<kvpark_l3::KvParkL3>>,
    /// Shared cross-rank L1 GDDR7 prefix ownership & free KV page index for soft session pinning.
    pub(super) dp_l1_index: Option<Arc<prefix_cache::DpL1PrefixIndex>>,
    /// Wave 35C: Cross-rank lock-free mirror of logical page 0 (`[max_batch * ep_size]`) for O(1)
    /// zero-IPC `slot_prefix_group_id` across all DP ranks.
    dp_slot_prefix_group: Option<Arc<[AtomicU64]>>,
    /// Wave 35C: Per-global-slot trailing 3-token compressed Engram history for `forward_dp_step_skip_lm_head_and_sample_rows`.
    pub(super) dp_slot_engram_hist: Vec<[i64; 3]>,
    /// Shared CPU barrier across all `ep_size` ranks (`None` when `ep_size == 1`), used after
    /// one-time cuBLASLt plan warmups so no rank enters a P2P Ring while another is inside `cuLibraryLoadData`.
    pub(super) ep_barrier: Option<Arc<std::sync::Barrier>>,
    /// Set of `(is_owner, strip_m)` shapes already warmed in cuBLASLt for `forward_real_prefill_large`.
    pub(super) warmed_prefill_m: std::collections::HashSet<(bool, usize)>,
    /// Wave 36A: Active `(global_slot, next_pos)` of the non-owner TP prefill KV replica (`tp_slot = max_batch - 1`).
    pub(super) tp_replica_state: Option<(usize, usize)>,
    /// Wave 36A: Set of `strip_m` shapes already warmed in cuBLASLt for `forward_tp_prefill_large_body`.
    pub(super) warmed_tp_prefill_m: std::collections::HashSet<usize>,
    /// Wave 38B: Set of `strip_m` shapes already warmed in cuBLASLt for CP4 prefill.
    pub(crate) warmed_cp_prefill_m: std::collections::HashSet<usize>,
    /// Wave 38A: Base local slot index (`= real_local_cap`) of the dedicated non-owner mirror pool.
    pub(crate) narrow_mirror_base: usize,
    /// Wave 38A: Number of reserved non-owner mirror slots (`NARROW_MAX_SLOTS` on DP+EP2/4, else `0`).
    pub(crate) narrow_max_slots: usize,
    /// Wave 38A: Coordinator-owned Mirrored-KV Narrow `TP=2/4` slot allocator & hysteresis state.
    pub(crate) narrow_mirrors: NarrowMirrorPool,
    /// Wave 38A: Static per-rank GDDR7 KV base pointers & device ordinals for direct PCIe 5.0 P2P mirror sync.
    pub(crate) peer_kv_ptrs: [ep_mesh::RankKvPeerPtrs; 16],
    /// Tracks whether the most recent DP-Attention step actually overlapped `dspark_seed_kv` on `aux_stream`
    /// (never `true` if DBO or `encoder_only` skipped seeding!).
    pub(super) last_dp_step_seeded_dspark: bool,
    /// On Rank 0 when `ep_size > 1`: lockstep pool of `N - 1` dedicated SM120 GPU worker threads.
    pub(super) ep_pool: Option<ep_mesh::EpWorkerPool>,
}

const HOT_EXPERT_CACHE_MAGIC: &[u8; 8] = b"DSHOTEX1";

fn hot_expert_cache_path() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(
        std::path::PathBuf::from(home)
            .join(".cache")
            .join("deepseek-scratch")
            .join("hot-experts-v1.bin"),
    )
}

fn load_hot_expert_cache(n_layers: usize, n_experts: usize) -> Option<Vec<Vec<u64>>> {
    let path = hot_expert_cache_path()?;
    let bytes = std::fs::read(&path).ok()?;
    let expected_len = 16 + n_layers * n_experts * 8;
    if bytes.len() != expected_len || &bytes[0..8] != HOT_EXPERT_CACHE_MAGIC {
        return None;
    }
    let layers = id_usize(u32::from_le_bytes(bytes[8..12].try_into().ok()?));
    let experts = id_usize(u32::from_le_bytes(bytes[12..16].try_into().ok()?));
    if layers != n_layers || experts != n_experts {
        return None;
    }
    let mut out = vec![vec![0u64; n_experts]; n_layers];
    let mut off = 16usize;
    for row in &mut out {
        for v in row.iter_mut() {
            *v = u64::from_le_bytes(bytes[off..off + 8].try_into().ok()?);
            off += 8;
        }
    }
    Some(out)
}

fn save_hot_expert_cache(counts: &[Vec<u64>]) {
    let Some(path) = hot_expert_cache_path() else {
        return;
    };
    if counts.is_empty() || counts[0].is_empty() {
        return;
    }
    let n_layers = counts.len();
    let n_experts = counts[0].len();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut buf = Vec::with_capacity(16 + n_layers * n_experts * 8);
    buf.extend_from_slice(HOT_EXPERT_CACHE_MAGIC);
    buf.extend_from_slice(&token_u32(n_layers).to_le_bytes());
    buf.extend_from_slice(&token_u32(n_experts).to_le_bytes());
    for row in counts {
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let tmp = path.with_extension(format!("bin.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &buf).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

impl Drop for Gb300ModelRunner {
    fn drop(&mut self) {
        if !self.is_probe_mode
            && self
                .cumulative_expert_hits
                .iter()
                .any(|r| r.iter().any(|&v| v > 0))
        {
            save_hot_expert_cache(&self.cumulative_expert_hits);
        }
    }
}

fn load_u16_hbm(
    store: &SafetensorsStore,
    name: &str,
    stream: &CudaStream,
) -> Result<DeviceBuf<u16>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[u16] = alined_slice(bytes).with_context(|| format!("BF16 tensor {name}"))?;
    DeviceBuf::from_slice(slice, stream)
}

fn load_u16_uva(store: &SafetensorsStore, name: &str) -> Result<UvaPinnedBuf<u16>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[u16] = alined_slice(bytes).with_context(|| format!("BF16 tensor {name}"))?;
    UvaPinnedBuf::from_slice(slice)
}

fn load_f32_hbm(
    store: &SafetensorsStore,
    name: &str,
    stream: &CudaStream,
) -> Result<DeviceBuf<f32>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[f32] = alined_slice(bytes).with_context(|| format!("f32 tensor {name}"))?;
    DeviceBuf::from_slice(slice, stream)
}

fn load_fp8_hbm(store: &SafetensorsStore, prefix: &str, stream: &CudaStream) -> Result<Fp8Weight> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let w_meta = store
        .get_meta(&w_name)
        .with_context(|| format!("missing {w_name}"))?;
    let n = w_meta.shape[0];
    let k = w_meta.shape[1];
    let weight = DeviceBuf::from_slice(store.tensor_bytes(&w_name)?, stream)?;
    let scale = DeviceBuf::from_slice(store.tensor_bytes(&s_name)?, stream)?;
    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(count_i32(n), count_i32(k)) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                count_i32(n),
                count_i32(k),
                stream.raw(),
            )
        },
        "swizzle_fp8_scales",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        nvfp4_wht16: None,
        n,
        k,
    })
}

/// Wave 61A: Converts an already-loaded `MXFP8` [`Fp8Weight`] into a WHT-16 rotated `NVFP4` twin
/// (`scale_mult = 16.0`, `alpha = 0.0625`) on `stream`.
///
/// Automatically detects DeepSeek-V4.1's 2D `[N/32, K/32]` block-32x32 scales (`row_blk32 = 1`) vs
/// 1D `[N, K/32]` scales (`row_blk32 = 0`) from `w.scale.len()`. When `drop_fp8` is `false`, keeps
/// the original `MXFP8` buffers intact so prefill, prefix-cache, Narrow-TP, and `M < 64` paths
/// remain 100% valid.
fn populate_nvfp4_wht16_with_drop(
    w: &mut Fp8Weight,
    drop_fp8: bool,
    stream: &CudaStream,
) -> Result<()> {
    const SCALE_MULT: f32 = 16.0;
    const ALPHA: f32 = 0.0625; // 1.0 / 16.0
    ensure!(
        w.n.is_multiple_of(32) && w.k.is_multiple_of(32),
        "WHT-16 NVFP4 conversion requires 32-aligned (n, k), got ({}, {})",
        w.n,
        w.k
    );
    let k_blks32 = w.k / 32;
    let row_blk32 = if w.scale.len() == (w.n / 32) * k_blks32 {
        1i32
    } else if w.scale.len() == w.n * k_blks32 {
        0i32
    } else {
        bail!(
            "unexpected FP8 scale buffer length {} for shape ({}, {})",
            w.scale.len(),
            w.n,
            w.k
        );
    };
    let mut nv_weight = DeviceBuf::<u8>::alloc(w.n * (w.k / 2))?;
    // SAFETY: pure size calculation helper.
    let sw_bytes = unsafe { ffi::ds_nvfp4_swizzled_scale_bytes(count_i32(w.n), count_i32(w.k)) };
    let mut nv_scale = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        // SAFETY: live device buffers sized for `(w.n, w.k)` on `stream`.
        unsafe {
            ffi::ds_mxfp8_to_wht16_nvfp4_swizzled_sm120(
                w.weight.as_ptr(),
                w.scale.as_ptr(),
                nv_weight.as_mut_ptr(),
                nv_scale.as_mut_ptr(),
                count_i32(w.n),
                count_i32(w.k),
                row_blk32,
                SCALE_MULT,
                stream.raw(),
            )
        },
        "mxfp8_to_wht16_nvfp4_swizzled",
    )?;
    w.nvfp4_wht16 = Some(Nvfp4Wht16Weight {
        weight: nv_weight,
        scale_swizzled: nv_scale,
        alpha: ALPHA,
    });
    if drop_fp8 {
        stream.sync()?;
        w.weight = DeviceBuf::alloc(0)?;
        w.scale = DeviceBuf::alloc(0)?;
        w.scale_swizzled = DeviceBuf::alloc(0)?;
    }
    Ok(())
}

/// Converts an `MXFP8` [`Fp8Weight`] into a WHT-16 rotated `NVFP4` twin, respecting
/// `SAGE_DENSE_WHT16_DROP_FP8` for backbone layers.
fn populate_nvfp4_wht16(w: &mut Fp8Weight, stream: &CudaStream) -> Result<()> {
    populate_nvfp4_wht16_with_drop(w, dense_wht16_drop_fp8_env(), stream)
}

pub(super) fn pack_expert_into_slot_with_layout(
    store: &SafetensorsStore,
    ep: &str,
    dst: &mut [u8],
    layout: ExpertLayout,
) -> Result<()> {
    let w1 = store.tensor_bytes(&format!("{ep}.w1.weight"))?;
    let s1 = store.tensor_bytes(&format!("{ep}.w1.scale"))?;
    let w2 = store.tensor_bytes(&format!("{ep}.w2.weight"))?;
    let s2 = store.tensor_bytes(&format!("{ep}.w2.scale"))?;
    let w3 = store.tensor_bytes(&format!("{ep}.w3.weight"))?;
    let s3 = store.tensor_bytes(&format!("{ep}.w3.scale"))?;
    if layout.tp_size == 1 {
        dst[EXP_W1_OFF..EXP_W1_OFF + EXP_W1_BYTES].copy_from_slice(w1);
        dst[EXP_W1_SC_OFF..EXP_W1_SC_OFF + EXP_W1_SC_BYTES].copy_from_slice(s1);
        dst[EXP_W2_OFF..EXP_W2_OFF + EXP_W2_BYTES].copy_from_slice(w2);
        dst[EXP_W2_SC_OFF..EXP_W2_SC_OFF + EXP_W2_SC_BYTES].copy_from_slice(s2);
        dst[EXP_W3_OFF..EXP_W3_OFF + EXP_W3_BYTES].copy_from_slice(w3);
        dst[EXP_W3_SC_OFF..EXP_W3_SC_OFF + EXP_W3_SC_BYTES].copy_from_slice(s3);
        return Ok(());
    }
    let hidden_half = ds41::HIDDEN_SIZE / 2;
    let hidden_sc = ds41::HIDDEN_SIZE / 32;
    let r0 = layout.tp_rank * layout.local_inter;
    let r1 = r0 + layout.local_inter;
    dst[layout.w1_off..layout.w1_off + layout.w1_bytes]
        .copy_from_slice(&w1[r0 * hidden_half..r1 * hidden_half]);
    dst[layout.w1_sc_off..layout.w1_sc_off + layout.w1_sc_bytes]
        .copy_from_slice(&s1[r0 * hidden_sc..r1 * hidden_sc]);

    let w2_full_row = ds41::MOE_INTERMEDIATE_SIZE / 2;
    let w2_local_row = layout.local_inter / 2;
    let w2_col_start = layout.tp_rank * w2_local_row;
    for row in 0..ds41::HIDDEN_SIZE {
        let src_off = row * w2_full_row + w2_col_start;
        let dst_off = layout.w2_off + row * w2_local_row;
        dst[dst_off..dst_off + w2_local_row].copy_from_slice(&w2[src_off..src_off + w2_local_row]);
    }

    let s2_full_row = ds41::MOE_INTERMEDIATE_SIZE / 32;
    let s2_local_row = layout.local_inter / 32;
    let s2_blk_start = layout.tp_rank * s2_local_row;
    for row in 0..ds41::HIDDEN_SIZE {
        let src_off = row * s2_full_row + s2_blk_start;
        let dst_off = layout.w2_sc_off + row * s2_local_row;
        dst[dst_off..dst_off + s2_local_row].copy_from_slice(&s2[src_off..src_off + s2_local_row]);
    }

    dst[layout.w3_off..layout.w3_off + layout.w3_bytes]
        .copy_from_slice(&w3[r0 * hidden_half..r1 * hidden_half]);
    dst[layout.w3_sc_off..layout.w3_sc_off + layout.w3_sc_bytes]
        .copy_from_slice(&s3[r0 * hidden_sc..r1 * hidden_sc]);
    Ok(())
}

/// Loads and concatenates 3 FP8 block-32 weights `[N0, K]`, `[N1, K]`, `[N2, K]` along rows into
/// one `[N0 + N1 + N2, K]` [`Fp8Weight`] with one Blackwell 128x4 swizzled scale buffer
/// (used for 1-GEMM `DSpark` `main_kv_proj` `[1536, 5120]`, inspired by `DeepSeek DeepInfer` `di_dflash.py`).
fn load_stacked3_fp8_hbm(
    store: &SafetensorsStore,
    p0: &str,
    p1: &str,
    p2: &str,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    let w0_b = store.tensor_bytes(&format!("{p0}.weight"))?;
    let s0_b = store.tensor_bytes(&format!("{p0}.scale"))?;
    let w1_b = store.tensor_bytes(&format!("{p1}.weight"))?;
    let s1_b = store.tensor_bytes(&format!("{p1}.scale"))?;
    let w2_b = store.tensor_bytes(&format!("{p2}.weight"))?;
    let s2_b = store.tensor_bytes(&format!("{p2}.scale"))?;
    let m0 = store
        .get_meta(&format!("{p0}.weight"))
        .context("stacked3 fp8 p0")?;
    let m1 = store
        .get_meta(&format!("{p1}.weight"))
        .context("stacked3 fp8 p1")?;
    let m2 = store
        .get_meta(&format!("{p2}.weight"))
        .context("stacked3 fp8 p2")?;
    ensure!(
        m0.shape[1] == m1.shape[1] && m0.shape[1] == m2.shape[1],
        "stacked3 fp8 K mismatch: {}, {}, {}",
        m0.shape[1],
        m1.shape[1],
        m2.shape[1]
    );
    ensure!(
        m0.shape[0].is_multiple_of(32)
            && m1.shape[0].is_multiple_of(32)
            && m2.shape[0].is_multiple_of(32),
        "stacked3 fp8 N must be block-32 aligned: {}, {}, {}",
        m0.shape[0],
        m1.shape[0],
        m2.shape[0]
    );
    let n = m0.shape[0] + m1.shape[0] + m2.shape[0];
    let k = m0.shape[1];
    let mut w_all = Vec::with_capacity(w0_b.len() + w1_b.len() + w2_b.len());
    w_all.extend_from_slice(w0_b);
    w_all.extend_from_slice(w1_b);
    w_all.extend_from_slice(w2_b);
    let mut s_all = Vec::with_capacity(s0_b.len() + s1_b.len() + s2_b.len());
    s_all.extend_from_slice(s0_b);
    s_all.extend_from_slice(s1_b);
    s_all.extend_from_slice(s2_b);

    let weight = DeviceBuf::from_slice(&w_all, stream)?;
    let scale = DeviceBuf::from_slice(&s_all, stream)?;
    // SAFETY: live device buffers sized for `(n, k)` on `stream`.
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(count_i32(n), count_i32(k)) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        // SAFETY: live device buffers sized for `(n, k)` on `stream`.
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                count_i32(n),
                count_i32(k),
                stream.raw(),
            )
        },
        "swizzle_stacked3_fp8_scales",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        nvfp4_wht16: None,
        n,
        k,
    })
}

fn load_stacked_fp8_w13_hbm(
    store: &SafetensorsStore,
    p1: &str,
    p3: &str,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    let w1_b = store.tensor_bytes(&format!("{p1}.weight"))?;
    let s1_b = store.tensor_bytes(&format!("{p1}.scale"))?;
    let w3_b = store.tensor_bytes(&format!("{p3}.weight"))?;
    let s3_b = store.tensor_bytes(&format!("{p3}.scale"))?;
    let m1 = store
        .get_meta(&format!("{p1}.weight"))
        .context("stacked fp8 p1")?;
    let m3 = store
        .get_meta(&format!("{p3}.weight"))
        .context("stacked fp8 p2")?;
    let n = m1.shape[0] + m3.shape[0];
    let k = m1.shape[1];
    let mut w_all = Vec::with_capacity(w1_b.len() + w3_b.len());
    w_all.extend_from_slice(w1_b);
    w_all.extend_from_slice(w3_b);
    let mut s_all = Vec::with_capacity(s1_b.len() + s3_b.len());
    s_all.extend_from_slice(s1_b);
    s_all.extend_from_slice(s3_b);

    let weight = DeviceBuf::from_slice(&w_all, stream)?;
    let scale = DeviceBuf::from_slice(&s_all, stream)?;
    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(count_i32(n), count_i32(k)) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                count_i32(n),
                count_i32(k),
                stream.raw(),
            )
        },
        "swizzle_shared_w13",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        nvfp4_wht16: None,
        n,
        k,
    })
}

/// Loads a column-sliced `[N, local_K]` FP8 weight (K sharded in 32-element MXFP8 blocks across `ep_size`).
fn load_fp8_hbm_k_sliced(
    store: &SafetensorsStore,
    prefix: &str,
    ep_rank: usize,
    ep_size: usize,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    if ep_size <= 1 {
        return load_fp8_hbm(store, prefix, stream);
    }
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let w_meta = store
        .get_meta(&w_name)
        .with_context(|| format!("missing {w_name}"))?;
    let n = w_meta.shape[0];
    let full_k = w_meta.shape[1];
    let full_k_blks = full_k / 32;
    let b0 = (full_k_blks * ep_rank) / ep_size;
    let b1 = (full_k_blks * (ep_rank + 1)) / ep_size;
    let c0 = b0 * 32;
    let c1 = b1 * 32;
    let local_k = c1 - c0;
    let local_k_blks = b1 - b0;

    let w_src = store.tensor_bytes(&w_name)?;
    let s_src = store.tensor_bytes(&s_name)?;
    let mut w_dst = Vec::with_capacity(n * local_k);
    for row in 0..n {
        let base = row * full_k;
        w_dst.extend_from_slice(&w_src[base + c0..base + c1]);
    }
    let n_blks = n / 32;
    let mut s_dst = Vec::with_capacity(n_blks * local_k_blks);
    for srow in 0..n_blks {
        let base = srow * full_k_blks;
        s_dst.extend_from_slice(&s_src[base + b0..base + b1]);
    }

    let weight = DeviceBuf::from_slice(&w_dst, stream)?;
    let scale = DeviceBuf::from_slice(&s_dst, stream)?;
    // SAFETY: live device buffers sized for `(n, local_k)` on `stream`.
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(count_i32(n), count_i32(local_k)) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        // SAFETY: live device buffers sized for `(n, local_k)` on `stream`.
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                count_i32(n),
                count_i32(local_k),
                stream.raw(),
            )
        },
        "swizzle_fp8_k_sliced_scales",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        nvfp4_wht16: None,
        n,
        k: local_k,
    })
}

/// Loads a row-sliced stacked `[2 * local_N, K]` FP8 W13 weight (N sharded in 32-element MXFP8 blocks across `ep_size`).
fn load_stacked_fp8_w13_hbm_sliced(
    store: &SafetensorsStore,
    p1: &str,
    p3: &str,
    ep_rank: usize,
    ep_size: usize,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    if ep_size <= 1 {
        return load_stacked_fp8_w13_hbm(store, p1, p3, stream);
    }
    let w1_b = store.tensor_bytes(&format!("{p1}.weight"))?;
    let s1_b = store.tensor_bytes(&format!("{p1}.scale"))?;
    let w3_b = store.tensor_bytes(&format!("{p3}.weight"))?;
    let s3_b = store.tensor_bytes(&format!("{p3}.scale"))?;
    let m1 = store
        .get_meta(&format!("{p1}.weight"))
        .context("stacked fp8 p1")?;
    let full_n = m1.shape[0];
    let k = m1.shape[1];
    let full_n_blks = full_n / 32;
    let k_blks = k / 32;
    let b0 = (full_n_blks * ep_rank) / ep_size;
    let b1 = (full_n_blks * (ep_rank + 1)) / ep_size;
    let r0 = b0 * 32;
    let r1 = b1 * 32;
    let local_n = r1 - r0;
    let stacked_n = local_n * 2;

    let mut w_all = Vec::with_capacity(stacked_n * k);
    w_all.extend_from_slice(&w1_b[r0 * k..r1 * k]);
    w_all.extend_from_slice(&w3_b[r0 * k..r1 * k]);
    let mut s_all = Vec::with_capacity((b1 - b0) * 2 * k_blks);
    s_all.extend_from_slice(&s1_b[b0 * k_blks..b1 * k_blks]);
    s_all.extend_from_slice(&s3_b[b0 * k_blks..b1 * k_blks]);

    let weight = DeviceBuf::from_slice(&w_all, stream)?;
    let scale = DeviceBuf::from_slice(&s_all, stream)?;
    // SAFETY: live device buffers sized for `(stacked_n, k)` on `stream`.
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(count_i32(stacked_n), count_i32(k)) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        // SAFETY: live device buffers sized for `(stacked_n, k)` on `stream`.
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                count_i32(stacked_n),
                count_i32(k),
                stream.raw(),
            )
        },
        "swizzle_shared_w13_sliced",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        nvfp4_wht16: None,
        n: stacked_n,
        k,
    })
}

/// Returns `true` when Wave 34C un-sliced DP Shared Expert + `CE_AG` overlap is enabled
/// (`SAGE_DP_SHARED_OVERLAP`, default ON when `ep_size > 1` and `est_post_weight_free_gib >= 16 GiB`).
#[inline]
pub(super) fn dp_shared_overlap_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DP_SHARED_OVERLAP")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Wave 67B: Replicate full un-sliced `shared_w13` / `shared_w2` on all 3 `DSpark-5` MTP layers
/// when `dp_shared_full` is active on `ep_size > 1` (`SAGE_DSPARK_SHARED_FULL=0|false` to opt out,
/// default ON when `dp_shared_full` is true).
#[inline]
fn dspark_shared_full_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DSPARK_SHARED_FULL").map_or(true, |v| {
            let s = v.trim();
            s != "0" && !s.eq_ignore_ascii_case("false")
        })
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the slab packer needs the layer id, the EP shard rank/size, the HBM/UVA expert split, the stager, the stream and the phase callback in one call site"
)]
fn load_layer_slabs(
    store: &SafetensorsStore,
    layer_id: usize,
    max_experts: usize,
    hot_hbm_experts: usize,
    ep_rank: usize,
    ep_size: usize,
    expert_ep_rank: usize,
    expert_ep_size: usize,
    layout: ExpertLayout,
    replicas_per_layer: usize,
    full_shared: bool,
    dense_nvfp4_mode: DenseWht16Nvfp4Mode,
    seed_hits: Option<&[u64]>,
    staging: &mut UvaPinnedBuf<u8>,
    stream: &CudaStream,
    on_phase: &mut dyn FnMut(&str),
) -> Result<(LayerWeights, usize, usize)> {
    let p = format!("layers.{layer_id}");

    on_phase("Ranking experts for HBM / Grace placement");
    // Cov-EPLB (arXiv:2611.11402) + Wave 23C skew-weighted D'Hondt hot-expert replication:
    // rank experts by hotness and partition across `expert_ep_size` groups via tier-by-tier weight-space
    // cosine-similarity graph coloring, optionally replicating top hot experts into spare VRAM.
    let local_placements: Vec<cov_eplb::LocalExpertPlacement> = if max_experts
        == ds41::N_ROUTED_EXPERTS
        && let (Ok(bias_bytes), Ok(w_bytes)) = (
            store.tensor_bytes(&format!("{p}.ffn.gate.bias")),
            store.tensor_bytes(&format!("{p}.ffn.gate.weight")),
        ) {
        let biases: &[f32] =
            alined_slice(bias_bytes).with_context(|| format!("{p}.ffn.gate.bias"))?;
        let w_u16: &[u16] =
            alined_slice(w_bytes).with_context(|| format!("{p}.ffn.gate.weight"))?;
        cov_eplb::rank_and_partition_experts_with_replicas(
            w_u16,
            biases,
            seed_hits,
            max_experts,
            ds41::HIDDEN_SIZE,
            expert_ep_size,
            expert_ep_rank,
            replicas_per_layer,
        )
    } else if expert_ep_size > 1 {
        (0..max_experts)
            .filter(|&pos| pos % expert_ep_size == expert_ep_rank)
            .map(|orig_e| cov_eplb::LocalExpertPlacement {
                orig_e,
                replica_cnt: 1,
                replica_idx: 0,
            })
            .collect()
    } else {
        (0..max_experts)
            .map(|orig_e| cov_eplb::LocalExpertPlacement {
                orig_e,
                replica_cnt: 1,
                replica_idx: 0,
            })
            .collect()
    };
    let hbm_exp = hot_hbm_experts.min(local_placements.len());
    let uva_exp = local_placements.len().saturating_sub(hbm_exp);
    let hbm_entries = &local_placements[..hbm_exp];
    let uva_entries = &local_placements[hbm_exp..];
    let hbm_ids: Vec<usize> = hbm_entries.iter().map(|e| e.orig_e).collect();
    let uva_ids: Vec<usize> = uva_entries.iter().map(|e| e.orig_e).collect();

    // 1. Pack hot HBM experts in sequential NVMe disk order `(shard_idx, file_offset)` across 72 Grace cores
    //    into their target `slot_idx` inside pinned staging, then ONE NVLink-C2C H2D copy!
    let hbm_expert_slab = if hbm_exp > 0 {
        let hbm_bytes = hbm_exp * layout.stride;
        on_phase("Reading / packing hot checkpoint weights (Grace staging)");
        let mut hbm_work: Vec<(usize, usize, (usize, usize))> = hbm_ids
            .iter()
            .enumerate()
            .map(|(slot_idx, &orig_e)| {
                let ord = store.tensor_disk_order(&format!("{p}.ffn.experts.{orig_e}.w1.weight"));
                (slot_idx, orig_e, ord)
            })
            .collect();
        hbm_work.sort_unstable_by_key(|&(_, _, ord)| ord);
        let stage_base = ptr_usize_mut(staging.as_mut_ptr());
        hbm_work.into_par_iter().try_for_each(|(slot_idx, orig_e, _)| {
            let ep = format!("{p}.ffn.experts.{orig_e}");
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
            let slot = unsafe {
                std::slice::from_raw_parts_mut(
                    addr_ptr_mut::<u8>(stage_base).add(slot_idx * layout.stride),
                    layout.stride,
                )
            };
            pack_expert_into_slot_with_layout(store, &ep, slot, layout)
        })?;
        // This measures allocation/enqueue on the host, not isolated GPU copy latency:
        // the H2D transfer still overlaps cold packing, and we keep the existing sync below.
        on_phase("Allocating HBM / enqueueing hot-weight transfers");
        let mut dev_slab = DeviceBuf::<u8>::alloc(hbm_bytes)?;
        check_cuda(
            // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    dev_slab.as_mut_ptr().cast(),
                    staging.as_ptr().cast(),
                    hbm_bytes,
                    stream.raw(),
                )
            },
            "hbm_expert_slab_h2d",
        )?;
        Some(dev_slab)
    } else {
        None
    };

    // 2. Pack ONLY the 54 cold Grace-C2C UVA experts in sequential disk order, plus reserve 16 lazy
    //    spare slots/layer for on-demand evicted hot experts (saves ~60 GiB cudaHostAlloc + ~72 GiB
    //    boot memcpy while keeping full LFU hot-swap headroom across the bottom 96 HBM experts!).
    let shadow_floor_span = if max_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        96usize.min(hbm_exp)
    } else {
        0
    };
    let spare_uva_cnt = if max_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        if ep_size > 1 { 8usize } else { 16usize }
    } else {
        0
    };
    let swap_floor_slot = hbm_exp.saturating_sub(shadow_floor_span);
    let mut uva_backing_slot = vec![-1i16; max_experts];
    let mut hbm_slot_of = vec![-1i16; max_experts];
    for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
        hbm_slot_of[orig_e] = dim_i16(slot_idx);
    }
    let uva_total_slots = if uva_exp > 0 {
        uva_exp + spare_uva_cnt
    } else {
        0
    };
    let uva_next_spare_slot = uva_exp;
    let uva_expert_slab = if uva_exp > 0 {
        on_phase("Allocating Grace cold weight slabs");
        let mut uva_slab = UvaPinnedBuf::<u8>::alloc(uva_total_slots * layout.stride)?;
        on_phase("Reading / packing cold checkpoint weights (Grace UVA)");
        let mut uva_work: Vec<(usize, usize, (usize, usize))> = uva_ids
            .iter()
            .enumerate()
            .map(|(slot_idx, &orig_e)| {
                let ord = store.tensor_disk_order(&format!("{p}.ffn.experts.{orig_e}.w1.weight"));
                (slot_idx, orig_e, ord)
            })
            .collect();
        uva_work.sort_unstable_by_key(|&(_, _, ord)| ord);
        let uva_base = ptr_usize_mut(uva_slab.as_mut_ptr());
        uva_work.into_par_iter().try_for_each(|(slot_idx, orig_e, _)| {
            let ep = format!("{p}.ffn.experts.{orig_e}");
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
            let slot = unsafe {
                std::slice::from_raw_parts_mut(
                    addr_ptr_mut::<u8>(uva_base).add(slot_idx * layout.stride),
                    layout.stride,
                )
            };
            pack_expert_into_slot_with_layout(store, &ep, slot, layout)
        })?;
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            uva_backing_slot[orig_e] = dim_i16(slot_idx);
        }
        Some(uva_slab)
    } else {
        None
    };

    on_phase("Building HBM / Grace expert pointer tables");
    // 3. Build device expert pointer table indexed by ORIGINAL expert id `orig_e`!
    let mut ptrs = vec![
        ffi::DsMxfp4ExpertPtrs {
            w1: std::ptr::null(),
            w1_scale: std::ptr::null(),
            w2: std::ptr::null(),
            w2_scale: std::ptr::null(),
            w3: std::ptr::null(),
            w3_scale: std::ptr::null(),
            is_hbm: 0,
        };
        max_experts
    ];
    if let Some(ref hbm_slab) = hbm_expert_slab {
        let base = hbm_slab.as_ptr();
        for (slot_idx, entry) in hbm_entries.iter().enumerate() {
            let orig_e = entry.orig_e;
            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
            let base_ptr = unsafe { base.add(slot_idx * layout.stride) };
            let meta_is_hbm = if entry.replica_cnt > 1 {
                1 | (i32::from(entry.replica_cnt) << 8) | (i32::from(entry.replica_idx) << 16)
            } else {
                1
            };
            ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1: unsafe { base_ptr.add(layout.w1_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1_scale: unsafe { base_ptr.add(layout.w1_sc_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2: unsafe { base_ptr.add(layout.w2_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2_scale: unsafe { base_ptr.add(layout.w2_sc_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3: unsafe { base_ptr.add(layout.w3_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3_scale: unsafe { base_ptr.add(layout.w3_sc_off) },
                is_hbm: meta_is_hbm,
            };
        }
    }
    if let Some(ref uva_slab) = uva_expert_slab {
        let base = uva_slab.as_ptr();
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
            let base_ptr = unsafe { base.add(slot_idx * layout.stride) };
            ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1: unsafe { base_ptr.add(layout.w1_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1_scale: unsafe { base_ptr.add(layout.w1_sc_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2: unsafe { base_ptr.add(layout.w2_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2_scale: unsafe { base_ptr.add(layout.w2_sc_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3: unsafe { base_ptr.add(layout.w3_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3_scale: unsafe { base_ptr.add(layout.w3_sc_off) },
                is_hbm: 0,
            };
        }
    }
    let expert_ptr_table = DeviceBuf::from_slice(&ptrs, stream)?;
    let mut hbm_mask_host = [0u64; 6];
    for (e, p) in ptrs.iter().enumerate() {
        if (p.is_hbm & 1) != 0 && e < 384 {
            hbm_mask_host[e >> 6] |= 1u64 << (e & 63);
        }
    }
    let expert_hbm_mask = DeviceBuf::from_slice(&hbm_mask_host, stream)?;

    let compress_ratio = if layer_id < 2 {
        0
    } else if layer_id < 20 {
        2
    } else {
        1
    };
    let kv_src_idx = if layer_id < 2 {
        None
    } else if layer_id < 8 {
        Some(0)
    } else if layer_id < 14 {
        Some(1)
    } else if layer_id < 20 {
        Some(2)
    } else {
        Some(3)
    };

    on_phase("Loading dense checkpoint weights & FP8 scale layouts");
    let engram = if max_experts == ds41::N_ROUTED_EXPERTS && (layer_id == 1 || layer_id == 14) {
        Some(EngramLayerWeights {
            layer_hash_idx: usize::from(layer_id != 1),
            wkv: load_fp8_hbm(store, &format!("{p}.engram.wkv"), stream)?,
            q_weight: load_u16_hbm(store, &format!("{p}.engram.q_weight"), stream)?,
            k_weight: load_u16_hbm(store, &format!("{p}.engram.k_weight"), stream)?,
        })
    } else {
        None
    };

    let compressor = if max_experts == ds41::N_ROUTED_EXPERTS && matches!(layer_id, 2 | 8 | 14 | 20)
    {
        let src_i = kv_src_idx.expect("compressor layers carry a KV source index");
        Some(CompressorWeights {
            ratio: compress_ratio,
            kv_src_idx: src_i,
            wkv: load_u16_hbm(store, &format!("{p}.attn.compressor.wkv.weight"), stream)?,
            wgate: if compress_ratio > 1 {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.compressor.wgate.weight"),
                    stream,
                )?)
            } else {
                None
            },
            norm: load_u16_hbm(store, &format!("{p}.attn.compressor.norm.weight"), stream)?,
        })
    } else {
        None
    };

    let indexer = if max_experts == ds41::N_ROUTED_EXPERTS
        && matches!(layer_id, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36)
    {
        let owns_k = matches!(layer_id, 2 | 8 | 14 | 20);
        Some(IndexerWeights {
            wq_b: load_fp8_hbm(store, &format!("{p}.attn.indexer.wq_b"), stream)?,
            weights_proj: load_u16_hbm(
                store,
                &format!("{p}.attn.indexer.weights_proj.weight"),
                stream,
            )?,
            wk: if owns_k {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.indexer.wk.weight"),
                    stream,
                )?)
            } else {
                None
            },
            k_norm: if owns_k {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.indexer.k_norm.weight"),
                    stream,
                )?)
            } else {
                None
            },
            kv_src_idx: kv_src_idx.expect("compressor layers carry a KV source index"),
            ratio: compress_ratio,
        })
    } else {
        None
    };

    let lw = LayerWeights {
        layer_id,
        compress_ratio,
        kv_src_idx,
        engram,
        compressor,
        indexer,
        attn_norm: load_u16_hbm(store, &format!("{p}.attn_norm.weight"), stream)?,
        ffn_norm: load_u16_hbm(store, &format!("{p}.ffn_norm.weight"), stream)?,
        hc_attn_fn: load_f32_hbm(store, &format!("{p}.hc_attn_fn"), stream)?,
        hc_attn_scale: load_f32_hbm(store, &format!("{p}.hc_attn_scale"), stream)?,
        hc_attn_base: load_f32_hbm(store, &format!("{p}.hc_attn_base"), stream)?,
        hc_ffn_fn: load_f32_hbm(store, &format!("{p}.hc_ffn_fn"), stream)?,
        hc_ffn_scale: load_f32_hbm(store, &format!("{p}.hc_ffn_scale"), stream)?,
        hc_ffn_base: load_f32_hbm(store, &format!("{p}.hc_ffn_base"), stream)?,
        wq_a_kv: {
            let mut w = load_stacked_fp8_w13_hbm(
                store,
                &format!("{p}.attn.wq_a"),
                &format!("{p}.attn.wkv"),
                stream,
            )?;
            if max_experts == ds41::N_ROUTED_EXPERTS && dense_nvfp4_mode.convert_wq_a_kv() {
                populate_nvfp4_wht16(&mut w, stream)?;
            }
            w
        },
        q_norm: load_u16_hbm(store, &format!("{p}.attn.q_norm.weight"), stream)?,
        wq_b: {
            let mut w = load_fp8_hbm(store, &format!("{p}.attn.wq_b"), stream)?;
            if max_experts == ds41::N_ROUTED_EXPERTS && dense_nvfp4_mode.convert_wq() {
                populate_nvfp4_wht16(&mut w, stream)?;
            }
            w
        },
        kv_norm: load_u16_hbm(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
        attn_sink: load_f32_hbm(store, &format!("{p}.attn.attn_sink"), stream)?,
        wo_a: {
            let mut w = load_fp8_hbm(store, &format!("{p}.attn.wo_a"), stream)?;
            if max_experts == ds41::N_ROUTED_EXPERTS && dense_nvfp4_mode.convert_wo_a() {
                populate_nvfp4_wht16(&mut w, stream)?;
            }
            w
        },
        wo_b: {
            let mut w = load_fp8_hbm(store, &format!("{p}.attn.wo_b"), stream)?;
            if max_experts == ds41::N_ROUTED_EXPERTS && dense_nvfp4_mode.convert_wo() {
                populate_nvfp4_wht16(&mut w, stream)?;
            }
            w
        },
        wo_b_tp: None,
        gate_weight: load_u16_hbm(store, &format!("{p}.ffn.gate.weight"), stream)?,
        gate_bias: load_f32_hbm(store, &format!("{p}.ffn.gate.bias"), stream)?,
        shared_w2: {
            let mut w = if full_shared {
                load_fp8_hbm(store, &format!("{p}.ffn.shared_experts.w2"), stream)?
            } else {
                load_fp8_hbm_k_sliced(
                    store,
                    &format!("{p}.ffn.shared_experts.w2"),
                    ep_rank,
                    ep_size,
                    stream,
                )?
            };
            if max_experts == ds41::N_ROUTED_EXPERTS && dense_nvfp4_mode.convert_shared() {
                populate_nvfp4_wht16(&mut w, stream)?;
            }
            w
        },
        shared_w13: {
            let mut w = if full_shared {
                load_stacked_fp8_w13_hbm(
                    store,
                    &format!("{p}.ffn.shared_experts.w1"),
                    &format!("{p}.ffn.shared_experts.w3"),
                    stream,
                )?
            } else {
                load_stacked_fp8_w13_hbm_sliced(
                    store,
                    &format!("{p}.ffn.shared_experts.w1"),
                    &format!("{p}.ffn.shared_experts.w3"),
                    ep_rank,
                    ep_size,
                    stream,
                )?
            };
            if max_experts == ds41::N_ROUTED_EXPERTS && dense_nvfp4_mode.convert_shared() {
                populate_nvfp4_wht16(&mut w, stream)?;
            }
            w
        },
        shared_w2_tp: if full_shared && (ep_size == 2 || ep_size == 4) {
            Some(load_fp8_hbm_k_sliced(
                store,
                &format!("{p}.ffn.shared_experts.w2"),
                ep_rank,
                ep_size,
                stream,
            )?)
        } else {
            None
        },
        shared_w13_tp: if full_shared && (ep_size == 2 || ep_size == 4) {
            Some(load_stacked_fp8_w13_hbm_sliced(
                store,
                &format!("{p}.ffn.shared_experts.w1"),
                &format!("{p}.ffn.shared_experts.w3"),
                ep_rank,
                ep_size,
                stream,
            )?)
        } else {
            None
        },
        hbm_expert_slab,
        uva_expert_slab,
        n_routed_experts: max_experts,
        expert_ptr_table,
        expert_hbm_mask,
        hbm_ids: hbm_ids.to_vec(),
        hbm_slot_of,
        uva_backing_slot,
        uva_next_spare_slot,
        uva_total_slots,
        hbm_mask_host,
        uva_miss_hits: vec![0u16; max_experts],
        expert_activity: vec![0u16; max_experts],
        expert_last_seen: vec![0u32; max_experts],
        swap_floor_slot,
        evict_cursor: hbm_exp.saturating_sub(1),
    };
    on_phase("Finishing layer transfers & layout kernels (GPU wait)");
    stream.sync()?;

    Ok((lw, hbm_exp, uva_exp))
}

impl DsparkState {
    /// Returns a pointer to the full `[VOCAB_SIZE, 256]` BF16 Markov head on Rank 0
    /// (falling back to host-pinned UVA when `markov_head` is vocab-sharded in GDDR7).
    #[inline]
    #[must_use]
    pub fn markov_head_full_ptr(&self) -> *const u16 {
        if let Some(ref uva) = self.markov_head_full_uva {
            uva.as_ptr()
        } else {
            self.markov_head.as_ptr()
        }
    }

    /// Returns a pointer to this rank's `[local_vocab, 256]` BF16 Markov head shard in GDDR7.
    #[inline]
    #[must_use]
    pub fn markov_head_shard_ptr(&self, vocab_offset: usize) -> *const u16 {
        if self.markov_head_sharded {
            self.markov_head.as_ptr()
        } else {
            // SAFETY: unsharded `markov_head` holds all `VOCAB_SIZE` rows.
            unsafe {
                self.markov_head
                    .as_ptr()
                    .add(vocab_offset * ds41::DSPARK_MARKOV_RANK)
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    fn load(
        store: &SafetensorsStore,
        max_batch: usize,
        local_step_max: usize,
        attn_strip_max: usize,
        ep_rank: usize,
        ep_size: usize,
        expert_ep_rank: usize,
        expert_ep_size: usize,
        layout: ExpertLayout,
        dp_shared_full: bool,
        dense_nvfp4_mode: DenseWht16Nvfp4Mode,
        head_vocab_offset: usize,
        head_local_vocab: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let main_proj = load_fp8_hbm(store, "mtp.0.main_proj", stream)?;
        let main_norm = load_u16_hbm(store, "mtp.0.main_norm.weight", stream)?;
        // Stacked [1536, 5120] main-KV projection + [3, 512] BF16 kv_norm for fused 1-GEMM
        // DSpark KV seeding (inspired by DeepSeek DeepInfer `di_dflash.py`).
        let main_kv_proj = load_stacked3_fp8_hbm(
            store,
            "mtp.0.attn.wkv",
            "mtp.1.attn.wkv",
            "mtp.2.attn.wkv",
            stream,
        )?;
        let mut main_kv_norm_host = Vec::with_capacity(ds41::NUM_MTP_LAYERS * ds41::HEAD_DIM);
        for m_lid in 0..ds41::NUM_MTP_LAYERS {
            let name = format!("mtp.{m_lid}.attn.kv_norm.weight");
            let bytes = store.tensor_bytes(&name)?;
            let sl: &[u16] = alined_slice(bytes).with_context(|| format!("BF16 tensor {name}"))?;
            main_kv_norm_host.extend_from_slice(sl);
        }
        let main_kv_norm = DeviceBuf::from_slice(&main_kv_norm_host, stream)?;
        let final_norm = load_u16_hbm(store, "mtp.2.norm.weight", stream)?;
        let markov_embed = load_u16_hbm(store, "mtp.2.markov_head.embed.weight", stream)?;
        // Keep full `markov_head` [129280, 256] in GDDR7 on Rank 0 so stochastic (temp > 0)
        // rejection-sampling kernels stay at 1,792 GB/s GDDR7 (~1.5 ms draft) instead of reading
        // host UVA over PCIe (~7.5 ms draft), while sharding worker ranks 1..N (-49.6 MiB/GPU).
        let markov_head_sharded = ep_size > 1 && ep_rank > 0;
        let (markov_head, markov_head_full_uva) = if markov_head_sharded {
            let raw = store.tensor_bytes("mtp.2.markov_head.head.weight")?;
            let row_bytes = ds41::DSPARK_MARKOV_RANK * 2;
            let slice_bytes = &raw
                [head_vocab_offset * row_bytes..(head_vocab_offset + head_local_vocab) * row_bytes];
            let slice_u16: &[u16] =
                alined_slice(slice_bytes).context("sharded markov_head u16 alignment")?;
            let shard = DeviceBuf::from_slice(slice_u16, stream)?;
            (shard, None)
        } else {
            (
                load_u16_hbm(store, "mtp.2.markov_head.head.weight", stream)?,
                None,
            )
        };
        let markov_emb_tmp_init =
            vec![0u16; DSPARK_DP_CHUNK_MAX_STREAMS.max(1024) * ds41::DSPARK_MARKOV_RANK];
        let markov_emb_tmp = DeviceBuf::from_slice(&markov_emb_tmp_init, stream)?;
        let confidence_weight = if store
            .tensor_bytes("mtp.2.confidence_head.proj.weight")
            .is_ok()
        {
            Some(load_u16_hbm(
                store,
                "mtp.2.confidence_head.proj.weight",
                stream,
            )?)
        } else {
            None
        };
        let mut d_confidence = UvaPinnedBuf::<f32>::alloc(crate::dspark_control::DSPARK_MAX_K)?;
        d_confidence.as_mut_slice().fill(1.0);
        let mut d_batch_confidence = UvaPinnedBuf::<f32>::alloc(DSPARK_MAX_BATCH_TOKENS)?;
        d_batch_confidence.as_mut_slice().fill(1.0);

        let n_exp = ds41::DSPARK_N_ROUTED_EXPERTS; // 128
        let local_n_exp = if expert_ep_size > 1 {
            (0..n_exp)
                .filter(|pos| pos % expert_ep_size == expert_ep_rank)
                .count()
        } else {
            n_exp
        };
        let load_shared_full = dp_shared_full && ep_size > 1 && dspark_shared_full_env_enabled();
        let mut extra_dspark_dense_b = 0usize;
        if load_shared_full {
            extra_dspark_dense_b += 112 * 1024 * 1024;
            if dense_nvfp4_mode.convert_shared() {
                extra_dspark_dense_b += 64 * 1024 * 1024;
            }
        }
        if dense_nvfp4_mode.convert_wo() {
            extra_dspark_dense_b += 72 * 1024 * 1024;
        }
        if dense_nvfp4_mode.convert_wq() {
            extra_dspark_dense_b += 72 * 1024 * 1024;
        }
        if dense_nvfp4_mode.convert_wq_a_kv() {
            extra_dspark_dense_b += 16 * 1024 * 1024;
        }
        if dense_nvfp4_mode.convert_wo_a() {
            extra_dspark_dense_b += 56 * 1024 * 1024;
        }
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: querying live device memory into stack locals.
        let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        let reserve_b: usize = 4 * 1024 * 1024 * 1024 + extra_dspark_dense_b; // 4 GiB headroom + DSpark dense extras
        let avail_for_exp = free_b.saturating_sub(reserve_b);
        let hbm_exp = (avail_for_exp / (ds41::NUM_MTP_LAYERS * layout.stride)).min(local_n_exp);
        let uva_exp = local_n_exp.saturating_sub(hbm_exp);
        info!(
            ep_rank,
            ep_size,
            expert_ep_rank,
            expert_ep_size,
            expert_tp = layout.tp_size,
            free_gib = size_f64(free_b) / (1024.0 * 1024.0 * 1024.0),
            hbm_exp,
            local_n_exp,
            n_exp,
            uva_exp,
            dspark_shared_full = load_shared_full,
            dense_wht16_nvfp4 = dense_nvfp4_mode.as_str(),
            "DSPARK_EXPERT_PLAN"
        );
        let mut hbm_staging = UvaPinnedBuf::<u8>::alloc(hbm_exp.max(1) * layout.stride)?;
        let mut layers = Vec::with_capacity(ds41::NUM_MTP_LAYERS);
        for m_lid in 0..ds41::NUM_MTP_LAYERS {
            let p = format!("mtp.{m_lid}");
            let local_ranked: Vec<usize> = if let (Ok(bias_bytes), Ok(w_bytes)) = (
                store.tensor_bytes(&format!("{p}.ffn.gate.bias")),
                store.tensor_bytes(&format!("{p}.ffn.gate.weight")),
            ) {
                let biases: &[f32] =
                    alined_slice(bias_bytes).with_context(|| format!("{p}.ffn.gate.bias"))?;
                let w_u16: &[u16] =
                    alined_slice(w_bytes).with_context(|| format!("{p}.ffn.gate.weight"))?;
                cov_eplb::rank_and_partition_experts(
                    w_u16,
                    biases,
                    None,
                    n_exp,
                    ds41::HIDDEN_SIZE,
                    expert_ep_size,
                    expert_ep_rank,
                )
            } else if expert_ep_size > 1 {
                (0..n_exp)
                    .filter(|&pos| pos % expert_ep_size == expert_ep_rank)
                    .collect()
            } else {
                (0..n_exp).collect()
            };
            let hbm_ids = &local_ranked[..hbm_exp.min(local_ranked.len())];
            let uva_ids = &local_ranked[hbm_ids.len()..];

            let hbm_slab = if hbm_exp > 0 {
                let hbm_bytes = hbm_exp * layout.stride;
                hbm_staging.as_mut_slice()[..hbm_bytes]
                    .par_chunks_exact_mut(layout.stride)
                    .enumerate()
                    .try_for_each(|(slot_idx, slot)| {
                        let orig_e = hbm_ids[slot_idx];
                        let ep = format!("{p}.ffn.experts.{orig_e}");
                        pack_expert_into_slot_with_layout(store, &ep, slot, layout)
                    })?;
                let mut dev = DeviceBuf::<u8>::alloc(hbm_bytes)?;
                check_cuda(
                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dev.as_mut_ptr().cast(),
                            hbm_staging.as_ptr().cast(),
                            hbm_bytes,
                            stream.raw(),
                        )
                    },
                    "dspark_hbm_expert_slab_h2d",
                )?;
                stream.sync()?;
                Some(dev)
            } else {
                None
            };

            let uva_slab = if uva_exp > 0 {
                let mut slab = UvaPinnedBuf::<u8>::alloc(uva_exp * layout.stride)?;
                slab.as_mut_slice()
                    .par_chunks_exact_mut(layout.stride)
                    .enumerate()
                    .try_for_each(|(slot_idx, slot)| {
                        let orig_e = uva_ids[slot_idx];
                        let ep = format!("{p}.ffn.experts.{orig_e}");
                        pack_expert_into_slot_with_layout(store, &ep, slot, layout)
                    })?;
                Some(slab)
            } else {
                None
            };

            let mut ptrs = vec![
                ffi::DsMxfp4ExpertPtrs {
                    w1: std::ptr::null(),
                    w1_scale: std::ptr::null(),
                    w2: std::ptr::null(),
                    w2_scale: std::ptr::null(),
                    w3: std::ptr::null(),
                    w3_scale: std::ptr::null(),
                    is_hbm: 0,
                };
                n_exp
            ];
            if let Some(ref dev) = hbm_slab {
                let base = dev.as_ptr();
                for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    let bp = unsafe { base.add(slot_idx * layout.stride) };
                    ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1: unsafe { bp.add(layout.w1_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1_scale: unsafe { bp.add(layout.w1_sc_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2: unsafe { bp.add(layout.w2_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2_scale: unsafe { bp.add(layout.w2_sc_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3: unsafe { bp.add(layout.w3_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3_scale: unsafe { bp.add(layout.w3_sc_off) },
                        is_hbm: 1,
                    };
                }
            }
            if let Some(ref slab) = uva_slab {
                let base = slab.as_ptr();
                for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    let bp = unsafe { base.add(slot_idx * layout.stride) };
                    ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1: unsafe { bp.add(layout.w1_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1_scale: unsafe { bp.add(layout.w1_sc_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2: unsafe { bp.add(layout.w2_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2_scale: unsafe { bp.add(layout.w2_sc_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3: unsafe { bp.add(layout.w3_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3_scale: unsafe { bp.add(layout.w3_sc_off) },
                        is_hbm: 0,
                    };
                }
            }
            let expert_ptr_table = DeviceBuf::from_slice(&ptrs, stream)?;

            layers.push(DsparkLayerWeights {
                attn_norm: load_u16_hbm(store, &format!("{p}.attn_norm.weight"), stream)?,
                ffn_norm: load_u16_hbm(store, &format!("{p}.ffn_norm.weight"), stream)?,
                hc_attn_fn: load_f32_hbm(store, &format!("{p}.hc_attn_fn"), stream)?,
                hc_attn_scale: load_f32_hbm(store, &format!("{p}.hc_attn_scale"), stream)?,
                hc_attn_base: load_f32_hbm(store, &format!("{p}.hc_attn_base"), stream)?,
                hc_ffn_fn: load_f32_hbm(store, &format!("{p}.hc_ffn_fn"), stream)?,
                hc_ffn_scale: load_f32_hbm(store, &format!("{p}.hc_ffn_scale"), stream)?,
                hc_ffn_base: load_f32_hbm(store, &format!("{p}.hc_ffn_base"), stream)?,
                wq_a_kv: {
                    let mut w = load_stacked_fp8_w13_hbm(
                        store,
                        &format!("{p}.attn.wq_a"),
                        &format!("{p}.attn.wkv"),
                        stream,
                    )?;
                    if dense_nvfp4_mode.convert_wq_a_kv() {
                        populate_nvfp4_wht16_with_drop(&mut w, false, stream)?;
                    }
                    w
                },
                wkv: load_fp8_hbm(store, &format!("{p}.attn.wkv"), stream)?,
                q_norm: load_u16_hbm(store, &format!("{p}.attn.q_norm.weight"), stream)?,
                wq_b: {
                    let mut w = load_fp8_hbm(store, &format!("{p}.attn.wq_b"), stream)?;
                    if dense_nvfp4_mode.convert_wq() {
                        // Wave 67B: Keep 3-layer DSpark MXFP8 copies intact for `M < 64` / `C=1` TP speed.
                        populate_nvfp4_wht16_with_drop(&mut w, false, stream)?;
                    }
                    w
                },
                kv_norm: load_u16_hbm(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
                attn_sink: load_f32_hbm(store, &format!("{p}.attn.attn_sink"), stream)?,
                wo_a: {
                    let mut w = load_fp8_hbm(store, &format!("{p}.attn.wo_a"), stream)?;
                    if dense_nvfp4_mode.convert_wo_a() {
                        populate_nvfp4_wht16_with_drop(&mut w, false, stream)?;
                    }
                    w
                },
                wo_b: {
                    let mut w = load_fp8_hbm(store, &format!("{p}.attn.wo_b"), stream)?;
                    if dense_nvfp4_mode.convert_wo() {
                        populate_nvfp4_wht16_with_drop(&mut w, false, stream)?;
                    }
                    w
                },
                gate_weight: load_u16_hbm(store, &format!("{p}.ffn.gate.weight"), stream)?,
                gate_bias: load_f32_hbm(store, &format!("{p}.ffn.gate.bias"), stream)?,
                shared_w13: load_stacked_fp8_w13_hbm_sliced(
                    store,
                    &format!("{p}.ffn.shared_experts.w1"),
                    &format!("{p}.ffn.shared_experts.w3"),
                    ep_rank,
                    ep_size,
                    stream,
                )?,
                shared_w2: load_fp8_hbm_k_sliced(
                    store,
                    &format!("{p}.ffn.shared_experts.w2"),
                    ep_rank,
                    ep_size,
                    stream,
                )?,
                shared_w13_full: if load_shared_full {
                    let mut w = load_stacked_fp8_w13_hbm(
                        store,
                        &format!("{p}.ffn.shared_experts.w1"),
                        &format!("{p}.ffn.shared_experts.w3"),
                        stream,
                    )?;
                    if dense_nvfp4_mode.convert_shared() {
                        populate_nvfp4_wht16_with_drop(&mut w, false, stream)?;
                    }
                    Some(w)
                } else {
                    None
                },
                shared_w2_full: if load_shared_full {
                    let mut w = load_fp8_hbm(store, &format!("{p}.ffn.shared_experts.w2"), stream)?;
                    if dense_nvfp4_mode.convert_shared() {
                        populate_nvfp4_wht16_with_drop(&mut w, false, stream)?;
                    }
                    Some(w)
                } else {
                    None
                },
                hbm_expert_slab: hbm_slab,
                uva_expert_slab: uva_slab,
                expert_ptr_table,
            });
        }

        let mut window_kv =
            DeviceBuf::alloc(ds41::NUM_MTP_LAYERS * max_batch * WINDOW_RING_CAP * WIN_KV_BYTES)?;
        window_kv.zero_async(stream)?;

        let max_k = crate::dspark_control::DSPARK_MAX_K;
        let max_chained_k = crate::dspark_control::MAX_CHAINED_VERIFY_K;
        // Wave 58A: DP-Attention multi-stream drafting reuses idle main `ScratchBuffers`
        // (up to `attn_strip_max = 1280` local tokens/GPU -> 1 single graphed pass at C=1024, block=5!),
        // shrinking `DsparkBatchScratch` from `448` -> `88` tokens (-80.1 MiB/GPU) while keeping
        // lightweight `d_init_pre` (`20 KiB`), `self_kv` (`360 KiB`), and `d_topk_idxs` (`695 KiB`)
        // sized for the full `dspark_dp_tokens` strip.
        let batch_scratch_tokens = DSPARK_MAX_PROB_BATCH_STREAMS * max_k;
        let dspark_dp_tokens = if ep_size > 1 {
            attn_strip_max.max(batch_scratch_tokens)
        } else {
            batch_scratch_tokens
        };
        let mut d_dp_prob_dspark_k_limits =
            UvaPinnedBuf::<u32>::alloc(DSPARK_MAX_DP_PROB_BATCH_STREAMS)?;
        d_dp_prob_dspark_k_limits.as_mut_slice().fill(0);
        let batch_scratch =
            DsparkBatchScratch::alloc(stream, batch_scratch_tokens, dspark_dp_tokens)?;
        Ok(Self {
            main_proj,
            main_norm,
            main_kv_proj,
            main_kv_norm,
            final_norm,
            markov_embed,
            markov_head,
            markov_head_sharded,
            markov_head_full_uva,
            dspark_lm_head_mxfp4: None,
            dspark_lm_head_sf: None,
            dspark_markov_topk_pairs: None,
            markov_emb_tmp,
            confidence_weight,
            hbm_experts_per_layer: hbm_exp,
            total_experts_per_layer: n_exp,
            d_confidence,
            d_batch_confidence,
            layers,
            batch_scratch,
            main_hidden: DeviceBuf::alloc(local_step_max.max(max_batch) * 3 * ds41::HIDDEN_SIZE)?,
            main_x_raw: DeviceBuf::alloc(max_batch * ds41::HIDDEN_SIZE)?,
            main_x: DeviceBuf::alloc(max_batch * ds41::HIDDEN_SIZE)?,
            main_kv_raw: DeviceBuf::alloc(max_batch * ds41::NUM_MTP_LAYERS * ds41::HEAD_DIM)?,
            window_kv,
            self_kv: DeviceBuf::alloc(dspark_dp_tokens * COMP_KV_BYTES)?,
            d_seed_pos: UvaPinnedBuf::alloc(max_batch)?,
            d_seed_slots: UvaPinnedBuf::alloc(max_batch)?,
            d_draft_tids: UvaPinnedBuf::alloc(max_k)?,
            d_draft_pos: UvaPinnedBuf::alloc(max_k)?,
            d_draft_slots: UvaPinnedBuf::alloc(max_k)?,
            d_start_pos: UvaPinnedBuf::alloc(1)?,
            d_topk_idxs: DeviceBuf::alloc(dspark_dp_tokens * (ds41::SLIDING_WINDOW + max_k))?,
            d_out_ids: UvaPinnedBuf::alloc(max_k + 1)?,
            d_batch_draft_tids: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_TOKENS)?,
            d_batch_draft_pos: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_TOKENS)?,
            d_batch_draft_slots: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_TOKENS)?,
            d_batch_start_pos: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS)?,
            d_batch_out_ids: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS * (max_k + 1))?,
            d_batch_prob_temp: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS)?,
            d_batch_prob_top_p: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS)?,
            d_batch_prob_rng_u: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_TOKENS)?,
            draft_logits: DeviceBuf::alloc(max_k * ds41::VOCAB_SIZE)?,
            draft_logits_batch: DeviceBuf::alloc(
                DSPARK_MAX_PROB_BATCH_STREAMS * max_k * ds41::VOCAB_SIZE,
            )?,
            d_batch_draft_ids: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_TOKENS)?,
            d_prob_temp: UvaPinnedBuf::alloc(1)?,
            d_prob_top_p: UvaPinnedBuf::alloc(1)?,
            d_prob_rng_u: UvaPinnedBuf::alloc(max_k)?,
            d_reject_params: UvaPinnedBuf::alloc(
                DSPARK_MAX_BATCH_STREAMS * DSPARK_REJECT_PARAMS_STRIDE,
            )?,
            d_reject_tokens: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS * (max_k + 1))?,
            d_reject_count: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS)?,
            dp_prob_max_streams: 0,
            dp_prob_draft_local_logits: None,
            dp_prob_draft_h_final: None,
            d_dp_prob_temps: UvaPinnedBuf::alloc(DSPARK_MAX_DP_PROB_BATCH_STREAMS)?,
            d_dp_prob_top_ps: UvaPinnedBuf::alloc(DSPARK_MAX_DP_PROB_BATCH_STREAMS)?,
            d_dp_prob_seeds: UvaPinnedBuf::alloc(DSPARK_MAX_DP_PROB_BATCH_STREAMS * max_k)?,
            d_dp_prob_step_q: UvaPinnedBuf::alloc(DSPARK_MAX_DP_PROB_BATCH_STREAMS * max_k)?,
            d_dp_prob_step_q_meta: UvaPinnedBuf::alloc(
                DSPARK_MAX_DP_PROB_BATCH_STREAMS * max_k * 3,
            )?,
            d_dp_prob_verify_draft_ids: UvaPinnedBuf::alloc(
                DSPARK_MAX_DP_PROB_BATCH_STREAMS * max_chained_k,
            )?,
            d_dp_prob_verify_q_probs: UvaPinnedBuf::alloc(
                DSPARK_MAX_DP_PROB_BATCH_STREAMS * max_chained_k,
            )?,
            d_dp_prob_verify_q_meta: UvaPinnedBuf::alloc(
                DSPARK_MAX_DP_PROB_BATCH_STREAMS * max_k * 3,
            )?,
            d_dp_prob_verify_prev_toks: UvaPinnedBuf::alloc(DSPARK_DP_CHUNK_MAX_STREAMS * max_k)?,
            d_dp_prob_out_toks: UvaPinnedBuf::alloc(
                DSPARK_MAX_DP_PROB_BATCH_STREAMS * (max_chained_k + 1),
            )?,
            d_dp_prob_out_counts: UvaPinnedBuf::alloc(DSPARK_MAX_DP_PROB_BATCH_STREAMS)?,
            d_dp_prob_dspark_k_limits,
            d_dp_prob_rej_h_rows: UvaPinnedBuf::alloc(1024)?,
            d_dp_prob_rej_steps: UvaPinnedBuf::alloc(1024)?,
            d_dp_prob_rej_out_toks: UvaPinnedBuf::alloc(1024)?,
            dp_prob_last_draft_slots: Vec::new(),
            dp_prob_last_q_probs: Vec::new(),
            dp_prob_last_q_meta: Vec::new(),
            dp_prob_draft_prev_toks: Vec::new(),
            dp_prob_last_block: ds41::DSPARK_BLOCK_SIZE,
            dp_prob_last_saved_k_stride: ds41::DSPARK_BLOCK_SIZE,
            dp_prob_last_has_top_p: false,
            dp_prob_logits_direct_valid: false,
            dp_prob_last_valid: false,
            draft_graphs: HashMap::new(),
            draft_prob_graphs: HashMap::new(),
            draft_batch_greedy_graphs: HashMap::new(),
            draft_batch_prob_graphs: HashMap::new(),
            verify_prob_graphs: HashMap::new(),
            seed_graphs: HashMap::new(),
            warmed_dspark_local_b: std::collections::HashSet::new(),
        })
    }
}

impl Gb300ModelRunner {
    /// Load a single real DeepSeek-V4.1-Flash-1214 layer (Layer 0, full attention + shared expert +
    /// 16 real `MXFP4` experts: 12 in `HBM3e` + 4 in Grace `LPDDR5x` C2C UVA = 75%/25%) using <1.5 GiB HBM!
    /// That 12/4 split is a fixed probe fixture, not a mirror of production residency: production is
    /// `hw::DEFAULT_HOT_EXPERTS_PER_LAYER` = 330/384 (85.9%) and is dynamic at runtime.
    /// Safe to run alongside live `vllm-current.service` (~5.8 GiB free HBM).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub fn load_single_layer_probe(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
        let device = Gb300Device::init()?;
        let _ = device.calibrate_sm_l2_order()?;
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let stream = device.create_stream_with_priority(StreamPriority::High)?;
        let aux_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let swap_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let (gc_compute_stream, gc_aux_stream, gc_comm_stream, _, _) =
            CudaStream::new_green_ctx_triple(0)?;
        let step_arena = PinnedArena::new(16 * 1024 * 1024)?;

        let mut staging = UvaPinnedBuf::<u8>::alloc(12 * EXP_STRIDE)?;
        let (l0, hbm_exp, uva_exp) = load_layer_slabs(
            store,
            0,
            16,
            12,
            0,
            1,
            0,
            1,
            ExpertLayout::full(),
            0,
            false,
            DenseWht16Nvfp4Mode::Off,
            None,
            &mut staging,
            &stream,
            &mut |_| {},
        )?;
        ensure!(hbm_exp == 12, "probe must have 12 HBM3e experts (75%)");
        ensure!(
            uva_exp == 4,
            "probe must have 4 Grace-C2C UVA experts (25%)"
        );
        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let rope_cos_sin = precompute_yarn_cos_sin_gddr7(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        let rope_cos_sin_sw = precompute_yarn_cos_sin_gddr7(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        let mut scratch = ScratchBuffers::alloc(1, max_batch, 1024)?;
        // Pre-seed h_hc & identity pre_mix & window indices once on GPU (CUDA Graph friendly!)
        let seed_h: Vec<u16> = (0..max_batch * ds41::HC_MULT * ds41::HIDDEN_SIZE)
            .map(|i| bf16::from_f32((size_f32(i % 31) - 15.0) * 0.05).to_bits())
            .collect();
        scratch.h_hc.copy_from_host(&seed_h, &stream)?;
        let mut init_pre = Vec::with_capacity(max_batch * ds41::HC_MULT);
        let mut win_idxs = Vec::with_capacity(max_batch * 8);
        for _ in 0..max_batch {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
            for t in 0..8i32 {
                win_idxs.push(t);
            }
        }
        scratch.d_init_pre.copy_from_host(&init_pre, &stream)?;
        scratch.d_win_idxs.copy_from_host(&win_idxs, &stream)?;
        scratch.window_kv.zero_async(&stream)?;
        scratch.sub_out_f32.zero_async(&stream)?;
        stream.sync()?;

        configure_persisting_l2(
            &device,
            0,
            &scratch,
            None,
            &[
                Some(&stream),
                Some(&aux_stream),
                Some(&gc_compute_stream),
                Some(&gc_aux_stream),
            ],
        )?;

        info!(
            elapsed_ms = t0.elapsed().as_millis(),
            hbm_experts = hbm_exp,
            uva_experts = uva_exp,
            "Loaded real DeepSeek-V4.1 Layer-0 probe on GB300 SM103"
        );

        Ok(Self {
            device,
            aux_stream,
            swap_stream,
            gc_compute_stream,
            gc_aux_stream,
            gc_comm_stream,
            pending_swaps: VecDeque::new(),
            swap_events: Vec::new(),
            swap_ev_cursor: 0,
            commit_ptr_stage: [UvaPinnedBuf::alloc(1)?, UvaPinnedBuf::alloc(1)?],
            commit_mask_stage: [UvaPinnedBuf::alloc(1)?, UvaPinnedBuf::alloc(1)?],
            commit_stage_bank: 0,
            evict_ptr_stage: UvaPinnedBuf::alloc(1)?,
            evict_mask_stage: UvaPinnedBuf::alloc(1)?,
            swap_layer_cursor: 0,
            expert_predictor: expert_interest::CrossLayerExpertPredictor::for_ds41(),
            ev_fork_attn: CudaEvent::new()?,
            ev_join_kv: CudaEvent::new()?,
            ev_join_attn: CudaEvent::new()?,
            ev_fork_ffn: CudaEvent::new()?,
            ev_fork_shared: CudaEvent::new()?,
            ev_join_ffn: CudaEvent::new()?,
            stream,
            step_arena,
            embed_weight: None,
            final_norm,
            head_weight: None,
            head_vocab_offset: 0,
            head_local_vocab: ds41::VOCAB_SIZE,
            head_local_logits: None,
            progressive_lm_head: None,
            rope_cos_sin,
            rope_cos_sin_sw,
            layers: vec![l0],
            scratch,
            prefill_scratch: None,
            graphs: HashMap::new(),
            real_graphs: HashMap::new(),
            real_graphs_prog: HashMap::new(),
            real_prefill_graphs: HashMap::new(),
            prefill_swap_tick: 0,
            store: None,
            engram_hasher: None,
            engram_table_ptrs: None,
            engram_epoch: 0,
            dspark: None,
            dspark_controller: crate::dspark_control::DsparkController::new(),
            last_decode_drafter: LastDecodeDrafter::PlainOrDspark,
            vision: None,
            prefix_cache: Vec::new(),
            prefix_cache_clock: 0,
            slot_win_blocks: vec![Vec::new(); max_batch],
            slot_enc_min_win_pos: vec![0; max_batch],
            slot_dec_min_win_pos: vec![0; max_batch],
            win_bounce: None,
            prefix_bounce_u8: None,
            ev_prefix_src_ready: CudaEvent::new()?,
            ev_prefix_d2h_done: CudaEvent::new()?,
            pending_prefix_save: None,
            prefill_async_in_flight: false,
            dspark_seed_state: AsyncDsparkSeedState::Idle,
            metrics: None,
            is_probe_mode: true,
            in_warmup: false,
            swap_step_clock: 0,
            logit_mask_rows: 0,
            idle_warmup_queue: VecDeque::new(),
            cumulative_expert_hits: Vec::new(),
            loaded_hbm_experts: hbm_exp,
            loaded_uva_experts: uva_exp,
            ep_rank: 0,
            ep_size: 1,
            expert_layout: ExpertLayout::full(),
            shared_engram: None,
            dp_attn_enabled: false,
            dp_shared_full: false,
            dp_scratch: None,
            kvpark_l3: None,
            dp_l1_index: None,
            dp_slot_prefix_group: None,
            dp_slot_engram_hist: Vec::new(),
            ep_barrier: None,
            warmed_prefill_m: std::collections::HashSet::new(),
            tp_replica_state: None,
            warmed_tp_prefill_m: std::collections::HashSet::new(),
            warmed_cp_prefill_m: std::collections::HashSet::new(),
            narrow_mirror_base: max_batch,
            narrow_max_slots: 0,
            narrow_mirrors: NarrowMirrorPool::new(0, max_batch, 0),
            peer_kv_ptrs: [ep_mesh::RankKvPeerPtrs::default(); 16],
            last_dp_step_seeded_dspark: false,
            ep_pool: None,
        })
    }

    /// Load the full 40-layer DeepSeek-V4.1-Flash-1214 checkpoint onto GB300 `HBM3e` + Grace C2C UVA.
    /// Requires >= 220 GiB free `HBM3e` (stop `vllm-current.service` first).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn load_full(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        Self::load_full_inner(store, None, None, max_batch, &mut |_| {})
    }

    /// Load the full 40-layer model WITH Engram Grace-CPU tables + live startup phase callbacks.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn load_full_with_engram<F: FnMut(&str)>(
        store: &Arc<SafetensorsStore>,
        engram_hasher: Option<Arc<EngramHasher>>,
        max_batch: usize,
        mut on_phase: F,
    ) -> Result<Self> {
        let store_ref: &SafetensorsStore = store;
        Self::load_full_inner(
            store_ref,
            Some(Arc::clone(store)),
            engram_hasher,
            max_batch,
            &mut on_phase,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "parallel arbitrary-N SM120 mesh loader keeping weight/RoPE/prefill/KV budgets synchronized across all N GPUs"
    )]
    fn load_full_inner(
        store: &SafetensorsStore,
        owned_store: Option<Arc<SafetensorsStore>>,
        engram_hasher: Option<Arc<EngramHasher>>,
        max_batch: usize,
        on_phase: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let t0 = Instant::now();
        let req_gpus: Option<usize> = std::env::var("SAGE_NUM_GPUS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1);
        on_phase("Discovering NVIDIA Blackwell SM120 GPUs & enabling PCIe 5.0 P2P mesh");
        // Auto-size per-peer P2P staging: 10 MiB/peer fits local_b <= 1024 BF16 (80 MiB/GPU at N=4,
        // 180 MiB at N=9), scaling to 16 MiB/peer under Wave 58A/69A Super-Batch when
        // `est_local_batch >= 512` (so local_b = 1536 K=5 BF16 final_norm AG = 15.00 MiB and
        // local_b = 2048 MXFP8 AG = 10.41 MiB stay on 0-SM hardware DMA Direct CE-AG!), and
        // 20 MiB/peer when `est_local_batch >= 1024` (keeping local_b = 2048 BF16 final_norm AG
        // = 20.00 MiB on Direct CE-AG for only +32 MiB/GPU at N=4). Override via `SAGE_P2P_STAGING_MIB`.
        let est_local_batch = max_batch
            .min(dp_attn::DP_MAX_GLOBAL_TOKENS)
            .div_ceil(req_gpus.unwrap_or(4))
            .min(DP_MAX_LOCAL_BATCH);
        let min_staging_mib = if dp_superbatch_env_enabled() && est_local_batch >= 1024 {
            20
        } else if dp_superbatch_env_enabled() && est_local_batch >= 512 {
            16
        } else {
            10
        };
        let p2p_staging_mib = std::env::var("SAGE_P2P_STAGING_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 1)
            .unwrap_or_else(|| {
                (est_local_batch * (ds41::HIDDEN_SIZE * 2))
                    .div_ceil(1024 * 1024)
                    .max(min_staging_mib)
            });
        let p2p_staging_bytes_per_peer = p2p_staging_mib * 1024 * 1024;
        let mesh = Sm120Mesh::init(req_gpus, p2p_staging_bytes_per_peer)?;
        let ep_size = mesh.world_size();
        let total_free_gib: f64 = mesh
            .initial_free_bytes
            .iter()
            .map(|&b| size_f64(b) / (1024.0 * 1024.0 * 1024.0))
            .sum();
        let total_vram_gib: f64 = mesh
            .total_bytes
            .iter()
            .map(|&b| size_f64(b) / (1024.0 * 1024.0 * 1024.0))
            .sum();
        info!(
            ep_size,
            gpu_ids = ?mesh.gpu_ids,
            total_free_gib = format_args!("{total_free_gib:.2}"),
            total_vram_gib = format_args!("{total_vram_gib:.2}"),
            "Initialized SM120 arbitrary-N P2P mesh"
        );
        if total_free_gib < 24.0 {
            bail!(
                "DeepSeek-V4.1-Flash-1214 requires >=24 GiB total free VRAM across SM120 GPUs, but only {:.2}/{:.2} GiB is free across {} GPU(s).",
                total_free_gib,
                total_vram_gib,
                ep_size
            );
        }

        // Load shared host-resident tables ONCE (0 VRAM, 1x DDR5 regardless of N = 4, 7, 9!):
        on_phase("Loading shared embeddings & vision encoder (portable pinned DDR5, 0 VRAM)");
        mesh.set_rank_device(0)?;
        let embed_weight = Some(Arc::new(load_u16_uva(store, "embed.weight")?));
        let vision = match crate::vision::VisionState::load(store) {
            Ok(Some(v)) => {
                info!(
                    "Loaded native DeepSeek-V4.1 ViT + 3x3 Aligner vision encoder (portable pinned DDR5, 0 VRAM)"
                );
                Some(Arc::new(v))
            }
            Ok(None) => None,
            Err(e) => {
                tracing::warn!(error = %e, "Vision encoder load skipped; running text-only");
                None
            }
        };

        store.advise_engram_random();
        let seed_cache = load_hot_expert_cache(ds41::NUM_HIDDEN_LAYERS, ds41::N_ROUTED_EXPERTS);
        let dp_attn_enabled =
            ep_size > 1 && std::env::var("SAGE_DP_ATTN").ok().as_deref() != Some("0");
        let narrow_max_slots = if dp_attn_enabled && (ep_size == 2 || ep_size == 4) {
            NARROW_MAX_SLOTS
        } else {
            0
        };
        let (caps, dp_shared_full) = if dp_attn_enabled {
            let min_gpu_free_gib = mesh
                .initial_free_bytes
                .iter()
                .copied()
                .min()
                .map_or(0.0, |b| size_f64(b) / (1024.0 * 1024.0 * 1024.0));
            let est_local_expert_gib = size_f64(
                ds41::NUM_HIDDEN_LAYERS * ds41::N_ROUTED_EXPERTS.div_ceil(ep_size) * EXP_STRIDE,
            ) / (1024.0 * 1024.0 * 1024.0);
            let est_post_weight_free_gib = min_gpu_free_gib - (10.5 + est_local_expert_gib);
            let vram_lmb_cap = if total_free_gib < 240.0 {
                256
            } else if total_free_gib < 320.0 {
                512
            } else if total_free_gib < 360.0 || est_post_weight_free_gib < 15.0 {
                1024
            } else {
                DP_MAX_LOCAL_BATCH
            };
            let lmb = max_batch
                .min(dp_attn::DP_MAX_GLOBAL_TOKENS)
                .div_ceil(ep_size)
                .clamp(16, vram_lmb_cap);
            let caps = compute_dp_superbatch_caps_with_strip_override(
                true,
                ep_size,
                lmb,
                vram_lmb_cap,
                narrow_max_slots,
                est_post_weight_free_gib,
                dp_superbatch_env_enabled(),
                dp_attn_strip_cap_env(),
            );
            let full_shared = dp_shared_overlap_env_enabled() && est_post_weight_free_gib >= 11.0;
            (caps, full_shared)
        } else {
            let lmb = max_batch.clamp(16, MAX_RUNNER_TOKENS);
            let caps = compute_dp_superbatch_caps(false, ep_size, lmb, lmb, 0, 0.0, false);
            (caps, false)
        };
        let local_max_batch = caps.local_max_slots;
        let dp_max_global_b = caps.dp_max_global_b;
        let local_step_cap = caps.local_step_cap;
        let attn_strip_cap = caps.attn_strip_cap;
        if dp_attn_enabled {
            let single_wave_limit = dp_attn::dp_single_wave_strip_limit(attn_strip_cap);
            info!(
                ep_size,
                local_max_slots = local_max_batch,
                local_step_cap,
                attn_strip_cap,
                single_wave_limit,
                p2p_staging_mib,
                dp_max_global_b,
                dp_superbatch = caps.enabled,
                dp_shared_full,
                "Enabling True Arbitrary-N DP-Attention (DP=N Attention + EP=N MoE)"
            );
        }
        // Local slot layout under DP-Attention:
        // - `[0 .. local_max_batch)`: canonical Wide slots owned by this rank (`gslot / ep_size`)
        // - `[local_max_batch .. local_max_batch + narrow_max_slots)`: Wave 38A non-owner mirror slots
        // - `max_batch - 1`: reserved dummy KV sink for bucket-padded CUDA Graph rows (`pos = 0`)
        // Scheduler caps global canonical slots at `local_max_batch * ep_size`, while step token
        // capacity decouples up to `dp_max_global_b = local_step_cap * ep_size` (`8,192`) via
        // 2-wave strip-attention (`<= 1,024` tokens/wave), keeping canonical slots, mirror slots,
        // and `dummy_slot` strictly pairwise disjoint with zero extra KV-slot VRAM.
        let narrow_mirror_base = local_max_batch;
        let max_batch = caps.slot_stride;
        let local_step_max = local_step_cap.max(max_batch);
        let attn_strip_max = attn_strip_cap.clamp(max_batch, local_step_max);
        let shared_kvpark_l3 = kvpark_l3::KvParkL3::open_default().map(Arc::new);
        let shared_dp_l1_index =
            dp_attn_enabled.then(|| Arc::new(prefix_cache::DpL1PrefixIndex::new()));
        let shared_dp_slot_prefix_group: Option<Arc<[AtomicU64]>> = dp_attn_enabled.then(|| {
            let v: Vec<AtomicU64> = (0..max_batch * ep_size)
                .map(|_| AtomicU64::new(0))
                .collect();
            Arc::from(v)
        });
        let shared_ep_barrier = (ep_size > 1).then(|| Arc::new(std::sync::Barrier::new(ep_size)));

        // Precompute YaRN + SW 1M RoPE tables ONCE on Zen 5 CPU cores, then H2D to every GPU in parallel!
        on_phase("Precomputing dual 1M YaRN & SW RoPE tables on CPU");
        let build_rope_host = |original_seq_len: usize, base: f32| -> Vec<f32> {
            let rope_dim = ds41::QK_ROPE_HEAD_DIM;
            let max_pos = GB300_ACTUAL_MAX_CONTEXT_TOKENS;
            let half = rope_dim / 2;
            let mut freqs = vec![0.0f32; half];
            for (i, freq) in freqs.iter_mut().enumerate() {
                *freq = 1.0 / base.powf(size_f32(2 * i) / size_f32(rope_dim));
            }
            if original_seq_len > 0 {
                let corrected_dim = |rotations: f32| -> f32 {
                    size_f32(rope_dim)
                        * (size_f32(original_seq_len) / (rotations * 2.0 * std::f32::consts::PI))
                            .ln()
                        / (2.0 * base.ln())
                };
                let low = corrected_dim(32.0).floor().max(0.0);
                let high = corrected_dim(1.0).ceil().min(size_f32(rope_dim - 1));
                let span = (high - low).max(1e-3);
                for (i, f) in freqs.iter_mut().enumerate() {
                    let ramp = ((size_f32(i) - low) / span).clamp(0.0, 1.0);
                    let smooth = 1.0 - ramp;
                    *f = (*f / 16.0) * (1.0 - smooth) + (*f) * smooth;
                }
            }
            let mut host = vec![0.0f32; max_pos * rope_dim];
            host.par_chunks_exact_mut(rope_dim)
                .enumerate()
                .for_each(|(pos, row)| {
                    let p = size_f32(pos);
                    for i in 0..half {
                        let theta = p * freqs[i];
                        row[i * 2] = theta.cos();
                        row[i * 2 + 1] = theta.sin();
                    }
                });
            host
        };
        let rope_yarn_host = build_rope_host(65_536, 160_000.0);
        let rope_sw_host = build_rope_host(0, 10_000.0);

        let engram_table_ptrs = if let Some(ref st) = owned_store {
            let w0 = st.tensor_bytes("layers.1.engram.embed.weight")?;
            let s0 = st.tensor_bytes("layers.1.engram.embed.scale")?;
            let w1 = st.tensor_bytes("layers.14.engram.embed.weight")?;
            let s1 = st.tensor_bytes("layers.14.engram.embed.scale")?;
            Some([
                (
                    ptr_usize(w0.as_ptr()),
                    w0.len(),
                    ptr_usize(s0.as_ptr()),
                    s0.len(),
                ),
                (
                    ptr_usize(w1.as_ptr()),
                    w1.len(),
                    ptr_usize(s1.as_ptr()),
                    s1.len(),
                ),
            ])
        } else {
            None
        };

        on_phase("Loading 40 backbone layers + DSpark-5 in parallel across all SM120 GPUs");

        // Synchronize live free GDDR7 across all N ranks after weights + RoPE + PrefillScratch so
        // EVERY GPU allocates the exact same maximum pure-GDDR7 paged KV capacity!
        let kv_barrier = std::sync::Barrier::new(ep_size);
        let min_free_for_kv = AtomicUsize::new(usize::MAX);
        let replica_barrier = std::sync::Barrier::new(ep_size);
        let min_replicas_per_gpu = AtomicUsize::new(usize::MAX);
        let shared_engram_slot: parking_lot::Mutex<Option<ep_mesh::SharedEngramPtrs>> =
            parking_lot::Mutex::new(None);
        let shared_peer_kv_slots: parking_lot::Mutex<[ep_mesh::RankKvPeerPtrs; 16]> =
            parking_lot::Mutex::new([ep_mesh::RankKvPeerPtrs::default(); 16]);
        let engram_barrier = std::sync::Barrier::new(ep_size);
        let min_free_post_kv = AtomicUsize::new(usize::MAX);
        let max_prog_needed_cluster = AtomicUsize::new(0);
        let max_mxfp4_needed_cluster = AtomicUsize::new(0);

        let mut rank_results: Vec<Option<Result<Box<Self>>>> = (0..ep_size).map(|_| None).collect();

        std::thread::scope(|scope| {
            let gpu_ids = &mesh.gpu_ids;
            let seed_ref = seed_cache.as_ref();
            let embed_ref = &embed_weight;
            let vision_ref = &vision;
            let kvpark_ref = &shared_kvpark_l3;
            let dp_l1_ref = &shared_dp_l1_index;
            let dp_prefix_grp_ref = &shared_dp_slot_prefix_group;
            let ep_bar_ref = &shared_ep_barrier;
            let yarn_ref = &rope_yarn_host;
            let sw_ref = &rope_sw_host;
            let owned_store_ref = &owned_store;
            let engram_hasher_ref = &engram_hasher;
            let kv_bar = &kv_barrier;
            let min_kv_ref = &min_free_for_kv;
            let rep_bar = &replica_barrier;
            let min_rep_ref = &min_replicas_per_gpu;
            let se_slot = &shared_engram_slot;
            let pkv_slots = &shared_peer_kv_slots;
            let eng_bar = &engram_barrier;
            let min_post_kv_ref = &min_free_post_kv;
            let max_prog_ref = &max_prog_needed_cluster;
            let max_mxfp4_ref = &max_mxfp4_needed_cluster;

            for (ep_rank, out_slot) in rank_results.iter_mut().enumerate() {
                let dev_id = gpu_ids[ep_rank];
                scope.spawn(move || {
                    let res: Result<Box<Self>> = (|| {
                        let device = Gb300Device::init_on(dev_id)?;
                        let (sm_count, l2_min_cycles, l2_max_cycles) =
                            device.calibrate_sm_l2_order()?;
                        if ep_rank == 0 {
                            info!(
                                sm_count,
                                l2_min_cycles,
                                l2_max_cycles,
                                "Calibrated GB202 %smid L2-fabric latency order for inner-spine placement"
                            );
                        }
                        // SAFETY: per-device cuBLASLt handle + workspace initialization on `dev_id`.
                        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
                        let stream = device.create_stream_with_priority(StreamPriority::High)?;
                        let aux_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
                        let swap_stream = device.create_stream_with_priority(StreamPriority::Highest)?;
                        let gc_comm_req: i32 = if ep_size > 1 {
                            std::env::var("SAGE_GC_COMM_SMS")
                                .ok()
                                .and_then(|v| v.parse::<i32>().ok())
                                .unwrap_or(16)
                        } else {
                            0
                        };
                        let (gc_compute_stream, gc_aux_stream, gc_comm_stream, gc_comp_sms, gc_comm_sms) =
                            CudaStream::new_green_ctx_triple(gc_comm_req)?;
                        if ep_rank == 0 && ep_size > 1 {
                            info!(
                                gc_comp_sms,
                                gc_comm_sms,
                                "Initialized SM120 CUDA Green Contexts for Dual-Batch Overlap (DBO)"
                            );
                        }
                        let step_arena = PinnedArena::new(if ep_rank == 0 {
                            64 * 1024 * 1024
                        } else {
                            4 * 1024 * 1024
                        })?;

                        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
                        // Arbitrary-N Vocab-Sharded LM Head (`129,280 / N` rows/GPU aligned to 128):
                        // Cuts LM head latency by N× (1.13ms -> ~290us at N=4, ~140us at N=8/9) AND
                        // frees ~947 MiB on Rank 0 (+1.1M more pure-GDDR7 KV tokens)!
                        let (head_vocab_offset, head_local_vocab) = if ep_size > 1 {
                            let vocab_blocks = ds41::VOCAB_SIZE / 128; // 1010 blocks of 128
                            let b0 = (vocab_blocks * ep_rank) / ep_size;
                            let b1 = (vocab_blocks * (ep_rank + 1)) / ep_size;
                            (b0 * 128, (b1 - b0) * 128)
                        } else {
                            (0, ds41::VOCAB_SIZE)
                        };
                        let head_weight = if ep_size > 1 {
                            let raw = store.tensor_bytes("head.weight")?;
                            let row_bytes = ds41::HIDDEN_SIZE * 2;
                            let slice_bytes = &raw[head_vocab_offset * row_bytes
                                ..(head_vocab_offset + head_local_vocab) * row_bytes];
                            let slice_u16: &[u16] = alined_slice(slice_bytes)
                                .context("sharded head.weight u16 alignment")?;
                            Some(DeviceBuf::from_slice(slice_u16, &stream)?)
                        } else {
                            Some(load_u16_hbm(store, "head.weight", &stream)?)
                        };
                        let head_local_logits = if ep_size > 1 {
                            let rows = max_batch
                                .min(64)
                                .max(
                                    DSPARK_MAX_PROB_BATCH_STREAMS
                                        * crate::dspark_control::DSPARK_MAX_K,
                                );
                            Some(DeviceBuf::<f32>::alloc(rows * head_local_vocab)?)
                        } else {
                            None
                        };

                        // Compute per-rank GDDR7 expert budget dynamically:
                        // - On low-VRAM GPUs (< 40 GiB, e.g. consumer RTX 5090 32 GiB), auto-disable
                        //   DSpark-5 unless explicitly forced with `SAGE_ENABLE_DSPARK=1`, freeing
                        //   ~7 GiB/GPU for additional hot GDDR7 MXFP4 experts and KV cache.
                        // - In high-batch KV mode (`local_max_batch > 1024` on `< 110 GiB` GPUs, e.g.
                        //   `--max-num-seqs 8192` on 4x 96 GiB), auto-disable DSpark-5 unless
                        //   `SAGE_ENABLE_DSPARK=1` is set, giving ~7.17 GiB/GPU (`8.65M` tok/GPU)
                        //   pure-GDDR7 paged KV pool out of the box.
                        let (free_after_head_b, total_gpu_b) = device.mem_info()?;
                        let disable_dspark_env =
                            std::env::var("SAGE_DISABLE_DSPARK").is_ok_and(|v| v == "1" || v == "true");
                        let force_dspark_env =
                            std::env::var("SAGE_ENABLE_DSPARK").is_ok_and(|v| v == "1" || v == "true");
                        let per_gpu_total_gib =
                            size_f64(total_gpu_b) / (1024.0 * 1024.0 * 1024.0);
                        let low_vram_gpu = total_gpu_b < 40 * 1024 * 1024 * 1024;
                        let high_batch_kv_mode =
                            local_max_batch > 1024 && per_gpu_total_gib < 110.0;
                        let load_dspark = !disable_dspark_env
                            && (!(low_vram_gpu || high_batch_kv_mode) || force_dspark_env);
                        let expert_tp = resolve_expert_tp(ep_size);
                        let expert_ep_size = ep_size / expert_tp;
                        let expert_ep_rank = ep_rank / expert_tp;
                        let expert_layout = ExpertLayout::new(ep_rank % expert_tp, expert_tp);
                        if ep_rank == 0 && expert_tp > 1 {
                            info!(
                                ep_size,
                                expert_tp,
                                expert_ep_size,
                                local_inter = expert_layout.local_inter,
                                stride_bytes = expert_layout.stride,
                                "MOE_EXPERT_TP_CONFIG"
                            );
                        }
                        let local_per_layer_max = (0..ds41::N_ROUTED_EXPERTS)
                            .filter(|pos| pos % expert_ep_size == expert_ep_rank)
                            .count();
                        let total_local_experts = ds41::NUM_HIDDEN_LAYERS * local_per_layer_max;
                        let extra_high_batch_reserve =
                            local_max_batch.saturating_sub(1024) * (6 * 1024 * 1024);
                        let full_shared_extra_bytes = if dp_shared_full {
                            let tp_shared_extra = if ep_size == 2 || ep_size == 4 {
                                360 * 1024 * 1024usize
                            } else {
                                0
                            };
                            1_100 * 1024 * 1024usize + tp_shared_extra
                        } else {
                            0
                        };
                        let post_reserve = if !load_dspark {
                            8 * 1024 * 1024 * 1024usize + extra_high_batch_reserve
                        } else if ep_size >= 4 {
                            11 * 1024 * 1024 * 1024usize + extra_high_batch_reserve
                        } else {
                            15 * 1024 * 1024 * 1024usize + extra_high_batch_reserve
                        };
                        let dense_nvfp4_mode = DenseWht16Nvfp4Mode::from_env();
                        let dense_wht16_drop_fp8 = dense_wht16_drop_fp8_env()
                            && !matches!(dense_nvfp4_mode, DenseWht16Nvfp4Mode::Off);
                        let dense_nvfp4_extra_bytes =
                            dense_nvfp4_mode.estimated_extra_vram_bytes(dp_shared_full, ep_size);
                        let dense_nvfp4_reclaim_bytes = if dense_wht16_drop_fp8 {
                            dense_nvfp4_mode.estimated_dropped_fp8_bytes(dp_shared_full, ep_size)
                        } else {
                            0
                        };
                        let backbone_and_dense_bytes = (HBM_BACKBONE_DENSE_ESTIMATE_BYTES
                            + full_shared_extra_bytes
                            + dense_nvfp4_extra_bytes)
                            .saturating_sub(dense_nvfp4_reclaim_bytes);
                        let avail_for_experts = free_after_head_b
                            .saturating_sub(backbone_and_dense_bytes + post_reserve);
                        let raw_hbm_slots = avail_for_experts / expert_layout.stride;
                        let req_replicas_total = std::env::var("SAGE_EPLB_REPLICA_EXPERTS")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap_or(0);
                        let local_extra_cap = if ep_size > 1
                            && expert_tp == 1
                            && req_replicas_total > 0
                            && raw_hbm_slots >= total_local_experts
                        {
                            let spare_per_layer =
                                (raw_hbm_slots - total_local_experts) / ds41::NUM_HIDDEN_LAYERS;
                            (req_replicas_total / ep_size)
                                .min(spare_per_layer)
                                .min(ds41::N_ROUTED_EXPERTS.saturating_sub(local_per_layer_max))
                        } else {
                            0
                        };
                        min_rep_ref.fetch_min(local_extra_cap, Ordering::Relaxed);
                        rep_bar.wait();
                        let replicas_per_gpu = min_rep_ref.load(Ordering::Relaxed);
                        let replicas_per_layer = replicas_per_gpu * ep_size;
                        let max_local_per_layer = local_per_layer_max + replicas_per_gpu;
                        if ep_rank == 0 && replicas_per_layer > 0 {
                            info!(
                                ep_size,
                                replicas_per_layer,
                                replicas_per_gpu,
                                max_local_per_layer,
                                "Wave 23C: Enabling skew-weighted D'Hondt hot-expert replication"
                            );
                        }

                        let per_layer_hot = if replicas_per_gpu > 0 {
                            [max_local_per_layer; ds41::NUM_HIDDEN_LAYERS]
                        } else {
                            let rank_hbm_budget = raw_hbm_slots.min(total_local_experts);
                            let base_hot =
                                (rank_hbm_budget / ds41::NUM_HIDDEN_LAYERS).min(local_per_layer_max);
                            let rem_hot = rank_hbm_budget % ds41::NUM_HIDDEN_LAYERS;
                            let mut arr = [base_hot; ds41::NUM_HIDDEN_LAYERS];
                            for slot in arr.iter_mut().take(rem_hot) {
                                *slot = (*slot + 1).min(local_per_layer_max);
                            }
                            arr
                        };

                        let planned_hot_total: usize = per_layer_hot.iter().sum();
                        let planned_cold_total = total_local_experts.saturating_sub(planned_hot_total);
                        if ep_rank == 0 && planned_cold_total > 0 {
                            let cluster_cold_bytes = u64::try_from(
                                planned_cold_total
                                    .saturating_mul(expert_layout.stride)
                                    .saturating_mul(ep_size),
                            )
                            .unwrap_or(u64::MAX);
                            let min_host_headroom: u64 = 32 * 1024 * 1024 * 1024;
                            if let Some(mem_total) = ds_weights::host_mem_total_bytes()
                                && cluster_cold_bytes.saturating_add(min_host_headroom) > mem_total
                            {
                                let cold_gib = wide_f64(cluster_cold_bytes) / (1024.0 * 1024.0 * 1024.0);
                                let total_gib = wide_f64(mem_total) / (1024.0 * 1024.0 * 1024.0);
                                bail!(
                                    "refusing to pin {cold_gib:.1} GiB of cold UVA routed experts on a {total_gib:.1} GiB host \
                                     (ep_size={ep_size}, cold_experts_per_rank={planned_cold_total}); \
                                     requires >= {:.1} GiB host RAM (with 32 GiB OS/Engram headroom) or >= 2 GPUs",
                                    cold_gib + 32.0
                                );
                            }
                        }

                        let mut staging = UvaPinnedBuf::<u8>::alloc(
                            max_local_per_layer.max(1) * expert_layout.stride,
                        )?;
                        let mut layers = Vec::with_capacity(ds41::NUM_HIDDEN_LAYERS);
                        let mut hbm_total = 0usize;
                        let mut uva_total = 0usize;
                        for lid in 0..ds41::NUM_HIDDEN_LAYERS {
                            if ep_rank == 0 && lid + 2 < ds41::NUM_HIDDEN_LAYERS {
                                store.prefetch_layer(lid + 2);
                            }
                            let (lw, h, u) = load_layer_slabs(
                                store,
                                lid,
                                ds41::N_ROUTED_EXPERTS,
                                per_layer_hot[lid],
                                ep_rank,
                                ep_size,
                                expert_ep_rank,
                                expert_ep_size,
                                expert_layout,
                                replicas_per_layer,
                                dp_shared_full,
                                dense_nvfp4_mode,
                                seed_ref.map(|c| c[lid].as_slice()),
                                &mut staging,
                                &stream,
                                &mut |_| {},
                            )?;
                            hbm_total += h;
                            uva_total += u;
                            layers.push(lw);
                            if ep_rank == 0 && (lid % 10 == 0 || lid == ds41::NUM_HIDDEN_LAYERS - 1) {
                                info!(
                                    ep_rank,
                                    ep_size,
                                    layer = lid,
                                    gddr7_experts = hbm_total,
                                    cold_experts = uva_total,
                                    "loaded layer"
                                );
                            }
                        }
                        drop(staging);
                        // SAFETY: sets per-device tile-cap ceiling for `sm120_ep_max_tiles` on active CUDA device.
                        unsafe {
                            ffi::ds_moe_set_ep_max_local_experts(count_i32(max_local_per_layer));
                        }

                        // Wave 39B: Boot-time K-sliced `wo_b_tp` (`[5120, 8192 / ep_size]`, ~413 MiB/GPU
                        // at EP=4) allocated BEFORE KV pool sizing so the pure-GDDR7 KV pool trims cleanly.
                        if dp_attn_enabled
                            && (ep_size == 2 || ep_size == 4)
                            && (uva_total == 0
                                || (dense_wht16_drop_fp8 && dense_nvfp4_mode.convert_wo()))
                        {
                            for (lid, layer) in layers.iter_mut().enumerate() {
                                layer.wo_b_tp = Some(load_fp8_hbm_k_sliced(
                                    store,
                                    &format!("layers.{lid}.attn.wo_b"),
                                    ep_rank,
                                    ep_size,
                                    &stream,
                                )?);
                            }
                            stream.sync()?;
                            if ep_rank == 0 {
                                let local_k = layers[0].wo_b_tp.as_ref().map_or(0, |w| w.k);
                                info!(
                                    ep_size,
                                    n = ds41::HIDDEN_SIZE,
                                    k = local_k,
                                    "Materialized boot-time K-sliced wo_b_tp for Narrow TP attention"
                                );
                            }
                        }

                        let mut dspark = if !load_dspark {
                            if ep_rank == 0 {
                                if high_batch_kv_mode && !disable_dspark_env && !low_vram_gpu {
                                    info!(
                                        ep_size,
                                        local_max_batch,
                                        total_gpu_gib = format_args!("{per_gpu_total_gib:.1}"),
                                        "Auto-disabling DSpark-5 MTP for high-batch KV mode (local_max_batch > 1024 on < 110 GiB GPU; set SAGE_ENABLE_DSPARK=1 to override); continuing with AR=1"
                                    );
                                } else {
                                    info!(
                                        ep_size,
                                        low_vram_gpu,
                                        high_batch_kv_mode,
                                        local_max_batch,
                                        total_gpu_gib = format_args!("{per_gpu_total_gib:.1}"),
                                        "Skipping DSpark-5 MTP load (low-VRAM GPU or SAGE_DISABLE_DSPARK=1); continuing with AR=1"
                                    );
                                }
                            }
                            None
                        } else {
                            match DsparkState::load(
                                store,
                                max_batch,
                                local_step_max,
                                attn_strip_max,
                                ep_rank,
                                ep_size,
                                expert_ep_rank,
                                expert_ep_size,
                                expert_layout,
                                dp_shared_full,
                                dense_nvfp4_mode,
                                head_vocab_offset,
                                head_local_vocab,
                                &stream,
                            ) {
                                Ok(ds) => {
                                    if ep_rank == 0 {
                                        info!(
                                            ep_size,
                                            markov_head_sharded = ds.markov_head_sharded,
                                            "Loaded native DSpark-5 (3-layer MTP) sharded across all GPUs"
                                        );
                                    }
                                    Some(ds)
                                }
                                Err(e) => {
                                    tracing::warn!(ep_rank, error = %e, "DSPARK_LOAD_FAILED; continuing with AR=1");
                                    None
                                }
                            }
                        };
                        stream.sync()?;

                        // Upload dual 1M RoPE tables into pure 1.8 TB/s GDDR7!
                        let rope_cos_sin = DeviceBuf::from_slice(yarn_ref, &stream)?;
                        let rope_cos_sin_sw = DeviceBuf::from_slice(sw_ref, &stream)?;
                        stream.sync()?;

                        // Allocate PrefillScratch FIRST so live free GDDR7 cleanly sizes pure-GDDR7 KV!
                        // Wave 39B: On 100%-GDDR7 multi-GPU (`has_cold == false`, `strip_m = 2048`),
                        // `max_m = 8192` uses only `1,113.1 MiB/GPU` (`+444.8 MiB` vs `4096`), leaving
                        // `> 7.5 GiB/GPU` for pure-GDDR7 KV. Keep `4096` on cold-UVA / low-VRAM /
                        // high-batch-KV (`local_max_batch > 1024`) rigs; override via `SAGE_PREFILL_MAX_M`.
                        let has_cold = uva_total > 0;
                        let env_prefill_max_m = std::env::var("SAGE_PREFILL_MAX_M")
                            .ok()
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .filter(|&m| m >= 512)
                            .map(|m| m.min(PREFILL_MAX_M));
                        let target_prefill_m = env_prefill_max_m.unwrap_or_else(|| {
                            if has_cold
                                || low_vram_gpu
                                || high_batch_kv_mode
                                || (ep_size <= 1 && per_gpu_total_gib < 110.0)
                            {
                                4096
                            } else {
                                PREFILL_MAX_M
                            }
                        });
                        let prefill_scratch = {
                            let mut chosen = None;
                            let mut candidates = Vec::with_capacity(5);
                            if !matches!(target_prefill_m, PREFILL_MAX_M | 4096 | 2048 | 512) {
                                candidates.push(target_prefill_m);
                            }
                            for &c in &[PREFILL_MAX_M, 4096usize, 2048usize, 512usize] {
                                if c <= target_prefill_m {
                                    candidates.push(c);
                                }
                            }
                            if candidates.is_empty() {
                                candidates.push(512);
                            }
                            for try_m in candidates {
                                match PrefillScratch::alloc_with_ep(
                                    try_m,
                                    has_cold,
                                    ep_size,
                                    expert_layout.stride,
                                    &stream,
                                ) {
                                    Ok(ps) => {
                                        if ep_rank == 0 {
                                            info!(
                                                max_m = ps.max_m,
                                                strip_m = ps.strip_m,
                                                has_cold,
                                                approx_mib = size_f64(ps.approx_hbm_bytes) / (1024.0 * 1024.0),
                                                "Allocated large-chunk prefill scratch in GDDR7"
                                            );
                                        }
                                        chosen = Some(ps);
                                        break;
                                    }
                                    Err(e) => {
                                        tracing::warn!(ep_rank, try_m, error = %e, "PREFILL_SCRATCH_ALLOC_FAILED; trying smaller M");
                                    }
                                }
                            }
                            chosen
                        };
                        stream.sync()?;

                        // Barrier 1: compute minimum free GDDR7 across all N GPUs so every rank gets the
                        // EXACT same pure-GDDR7 paged KV capacity while keeping CUDA Graph / cuBLASLt headroom!
                        let (free_pre_kv, _) = device.mem_info()?;
                        min_kv_ref.fetch_min(free_pre_kv, Ordering::AcqRel);
                        kv_bar.wait();

                        let cluster_min_free = min_kv_ref.load(Ordering::Acquire);
                        // Size reserve dynamically for exact `ScratchBuffers` + `DpScratch` + fixed
                        // CUDA Graph / cuBLASLt pad (`1536 MiB` default, overrideable via `SAGE_VRAM_RESERVE_MIB`)
                        // so `c1..c64`, `ctx32k..128k`, and `C=256..4096` never exhaust graph VRAM headroom.
                        let vram_reserve_pad_mib = std::env::var("SAGE_VRAM_RESERVE_MIB")
                            .ok()
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(1536);
                        let win_kv_bytes = ds41::NUM_HIDDEN_LAYERS * max_batch * WINDOW_RING_CAP * WIN_KV_BYTES;
                        let comp_st_bytes = 6 * max_batch * COMP_STATE_RING * ds41::HEAD_DIM * 4;
                        let local_step_extra_bytes =
                            local_step_max.saturating_sub(max_batch) * (116 * 1024)
                                + attn_strip_max.saturating_sub(max_batch) * (92 * 1024);
                        let local_misc_bytes =
                            max_batch * (208 * 1024) + local_step_extra_bytes + 144 * 1024 * 1024;
                        let dp_bytes = if dp_attn_enabled {
                            let shared_extra = if dp_shared_full {
                                dp_max_global_b * (ds41::MOE_INTERMEDIATE_SIZE * 6)
                            } else {
                                0
                            };
                            dp_max_global_b * (64 * 1024)
                                + dp_max_global_b.min(2048) * head_local_vocab * 4
                                + shared_extra
                                + 16 * 1024 * 1024
                        } else {
                            0
                        };
                        let scratch_and_graph_reserve: usize = win_kv_bytes
                            + comp_st_bytes
                            + local_misc_bytes
                            + dp_bytes
                            + vram_reserve_pad_mib * 1024 * 1024;
                        let kv_budget = cluster_min_free.saturating_sub(scratch_and_graph_reserve);
                        let bytes_per_unit_page = 5 * (paged_kv::COMP_KV_PAGE_BYTES + paged_kv::INDEX_K_PAGE_BYTES);
                        let kv_unit_pages = (kv_budget / bytes_per_unit_page).max(256);
                        if ep_rank == 0 {
                            info!(
                                cluster_min_free_gib = format_args!("{:.2}", size_f64(cluster_min_free) / (1024.0 * 1024.0 * 1024.0)),
                                kv_budget_gib = format_args!("{:.2}", size_f64(kv_budget) / (1024.0 * 1024.0 * 1024.0)),
                                kv_unit_pages,
                                kv_token_capacity = kv_unit_pages * 512,
                                "Sizing pure-GDDR7 paged KV pools identically across all GPUs"
                            );
                        }

                        let engram_cap = if dp_attn_enabled && ep_rank == 0 {
                            dp_max_global_b
                        } else {
                            max_batch
                        };
                        let mut scratch = ScratchBuffers::alloc_with_caps(
                            ds41::NUM_HIDDEN_LAYERS,
                            max_batch,
                            local_step_max,
                            attn_strip_max,
                            ds41::VOCAB_SIZE,
                            Some(kv_unit_pages),
                            engram_cap,
                        )?;
                        let dp_scratch = if dp_attn_enabled {
                            let shared_local_inter = layers.first().map_or(
                                ds41::MOE_INTERMEDIATE_SIZE,
                                |l| l.shared_w2.k,
                            );
                            Some(dp_attn::DpScratch::alloc(
                                dp_max_global_b,
                                shared_local_inter,
                                head_local_vocab,
                            )?)
                        } else {
                            None
                        };
                        let mut init_pre = Vec::with_capacity(local_step_max * ds41::HC_MULT);
                        for _ in 0..local_step_max {
                            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
                        }
                        let mut win_idxs = Vec::with_capacity(max_batch * 8);
                        for _ in 0..max_batch {
                            for t in 0..8i32 {
                                win_idxs.push(t);
                            }
                        }
                        scratch.d_init_pre.copy_from_host(&init_pre, &stream)?;
                        scratch.d_win_idxs.copy_from_host(&win_idxs, &stream)?;
                        scratch.window_kv.zero_async(&stream)?;
                        scratch.sub_out_f32.zero_async(&stream)?;
                        for src in &mut scratch.paged_kv {
                            let _ = src.prefault_hbm_and_bind_grace(&stream)?;
                        }
                        if dp_attn_enabled {
                            // Pre-map logical page 0 for the reserved dummy tail local slot
                            // (`max_batch - 1 == local_max_batch`) across all 4 paged KV sources
                            // so Wave 34C bucket-padded CUDA Graph dummy rows (`pos = 0`) never
                            // touch unmapped pages or any real sequence's KV cache.
                            let dummy_slot = max_batch - 1;
                            for src in &mut scratch.paged_kv {
                                let ok = src.ensure_writable_page(dummy_slot, 0, 0, &stream)?;
                                ensure!(
                                    ok,
                                    "failed to reserve dummy KV page 0 for slot {dummy_slot}"
                                );
                            }
                            if let Some(ref tbl) = *dp_prefix_grp_ref
                                && let Some(pkv0) = scratch.paged_kv.first_mut()
                            {
                                pkv0.attach_shared_slot_phys0(Arc::clone(tbl), ep_rank, ep_size);
                            }
                        }
                        for buf in &mut scratch.comp_kv_state {
                            buf.zero_async(&stream)?;
                        }
                        for buf in &mut scratch.comp_sc_state {
                            buf.zero_async(&stream)?;
                        }
                        stream.sync()?;

                        configure_persisting_l2(
                            &device,
                            ep_rank,
                            &scratch,
                            dspark.as_ref(),
                            &[
                                Some(&stream),
                                Some(&aux_stream),
                                Some(&gc_compute_stream),
                                Some(&gc_aux_stream),
                            ],
                        )?;

                        // Barrier 2: Rank 0 publishes its portable pinned Engram pointers for Ranks 1..N-1,
                        // and all ranks agree on post-KV free GDDR7 so P2P certified MXFP8 `lm_head` &
                        // MXFP4 greedy DSpark draft `lm_head` decisions are 100% identical across all ranks!
                        let (free_post_kv, _) = device.mem_info()?;
                        let local_prog_needed =
                            ProgressiveLmHeadMxfp8::hbm_bytes(head_local_vocab, ds41::HIDDEN_SIZE);
                        let local_mxfp4_needed =
                            dspark_mxfp4_head_hbm_bytes(head_local_vocab, ds41::HIDDEN_SIZE);
                        min_post_kv_ref.fetch_min(free_post_kv, Ordering::AcqRel);
                        max_prog_ref.fetch_max(local_prog_needed, Ordering::AcqRel);
                        max_mxfp4_ref.fetch_max(local_mxfp4_needed, Ordering::AcqRel);
                        if ep_rank == 0 {
                            *se_slot.lock() = Some(ep_mesh::SharedEngramPtrs {
                                emb: [
                                    ptr_usize(scratch.engram_emb_uva[0].as_ptr()),
                                    ptr_usize(scratch.engram_emb_uva[1].as_ptr()),
                                ],
                                ready: ptr_usize(scratch.d_engram_ready.as_ptr()),
                                expected: ptr_usize(scratch.d_engram_expected.as_ptr()),
                            });
                        }
                        {
                            let mut comp_kv_ptrs = [0usize; 3];
                            let mut comp_sc_ptrs = [0usize; 3];
                            for src in 0..3 {
                                comp_kv_ptrs[src] = ptr_usize(scratch.comp_kv_state[src].as_ptr());
                                comp_sc_ptrs[src] = ptr_usize(scratch.comp_sc_state[src].as_ptr());
                            }
                            let mut paged_comp_ptrs = [0usize; 4];
                            let mut paged_idx_ptrs = [0usize; 4];
                            let mut paged_max_pages = [0usize; 4];
                            for (src, pkv) in scratch.paged_kv.iter().enumerate().take(4) {
                                paged_comp_ptrs[src] = ptr_usize(pkv.compress_kv_pool.as_ptr());
                                paged_idx_ptrs[src] = ptr_usize(pkv.index_k_pool.as_ptr());
                                paged_max_pages[src] = pkv.max_pages();
                            }
                            pkv_slots.lock()[ep_rank] = ep_mesh::RankKvPeerPtrs {
                                dev_id,
                                win_kv_ptr: ptr_usize(scratch.window_kv.as_ptr()),
                                comp_kv_state_ptrs: comp_kv_ptrs,
                                comp_sc_state_ptrs: comp_sc_ptrs,
                                paged_comp_ptrs,
                                paged_idx_ptrs,
                                paged_max_pages,
                            };
                        }
                        eng_bar.wait();
                        let shared_engram = if ep_rank > 0 {
                            *se_slot.lock()
                        } else {
                            None
                        };
                        let peer_kv_ptrs = *pkv_slots.lock();

                        let cluster_post_kv_free = min_post_kv_ref.load(Ordering::Acquire);
                        let cluster_max_prog_needed = max_prog_ref.load(Ordering::Acquire);
                        let cluster_max_mxfp4_needed = max_mxfp4_ref.load(Ordering::Acquire);
                        let mut remaining_cluster_free = cluster_post_kv_free;
                        let mut need_pack_sync = false;

                        let cert_lm_head_env = cert_lm_head_backbone_enabled();
                        let dspark_mxfp8_env = dspark.is_some() && dspark_mxfp8_head_enabled();
                        let progressive_lm_head = if (cert_lm_head_env || dspark_mxfp8_env)
                            && head_local_vocab.is_multiple_of(32)
                            && ds41::HIDDEN_SIZE.is_multiple_of(32)
                            && remaining_cluster_free
                                >= cluster_max_prog_needed
                                    .saturating_add(CERT_LM_HEAD_HBM_RESERVE_BYTES)
                            && let Some(ref head) = head_weight
                        {
                            let prog = ProgressiveLmHeadMxfp8::pack_from_bf16(
                                head,
                                head_local_vocab,
                                ds41::HIDDEN_SIZE,
                                &stream,
                            )?;
                            remaining_cluster_free =
                                remaining_cluster_free.saturating_sub(cluster_max_prog_needed);
                            need_pack_sync = true;
                            Some(prog)
                        } else {
                            None
                        };

                        // Opt-in MXFP4 DSpark draft lm_head (default OFF): on 129,280-way vocab,
                        // 4-bit quantization noise cuts DSpark-5 acceptance ~2x for only ~0.13 ms
                        // savings vs sharded BF16 + Wave 32C Top-256 fused Markov (1.09 ms draft).
                        let dspark_mxfp4_env = std::env::var("SAGE_DSPARK_MXFP4_HEAD")
                            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                        if let (Some(dsp), Some(head)) = (&mut dspark, &head_weight) {
                            if dspark_mxfp4_env
                                && head_local_vocab.is_multiple_of(32)
                                && ds41::HIDDEN_SIZE.is_multiple_of(128)
                                && remaining_cluster_free
                                    >= cluster_max_mxfp4_needed
                                        .saturating_add(DSPARK_MXFP4_HEAD_HBM_RESERVE_BYTES)
                            {
                                let w_bytes = head_local_vocab * (ds41::HIDDEN_SIZE / 2);
                                let sf_bytes = ds_cuda::progressive_lm_head_mxfp8_scale_bytes(
                                    head_local_vocab,
                                    ds41::HIDDEN_SIZE,
                                );
                                let mut w_mxfp4 = DeviceBuf::<u8>::alloc(w_bytes)?;
                                let mut w_sf = DeviceBuf::<u8>::alloc(sf_bytes)?;
                                check_cuda(
                                    // SAFETY: `head`, `w_mxfp4`, and `w_sf` are freshly allocated with exact
                                    // sizes for `[head_local_vocab, HIDDEN_SIZE]` and outlive `stream`.
                                    unsafe {
                                        ffi::ds_pack_bf16_to_mxfp4_swizzled(
                                            head.as_ptr(),
                                            w_mxfp4.as_mut_ptr(),
                                            w_sf.as_mut_ptr(),
                                            count_i32(head_local_vocab),
                                            count_i32(ds41::HIDDEN_SIZE),
                                            stream.raw(),
                                        )
                                    },
                                    "pack_dspark_lm_head_mxfp4",
                                )?;
                                dsp.dspark_lm_head_mxfp4 = Some(w_mxfp4);
                                dsp.dspark_lm_head_sf = Some(w_sf);
                                remaining_cluster_free =
                                    remaining_cluster_free.saturating_sub(cluster_max_mxfp4_needed);
                                need_pack_sync = true;
                            }
                            let topk_rows = DSPARK_MAX_LOCAL_BATCH_TOKENS.max(1024);
                            let topk_elems = topk_rows * DSPARK_MARKOV_TOPK;
                            let topk_bytes = topk_elems * std::mem::size_of::<u64>();
                            if remaining_cluster_free
                                >= topk_bytes.saturating_add(128 * 1024 * 1024)
                            {
                                dsp.dspark_markov_topk_pairs =
                                    Some(DeviceBuf::<u64>::alloc(topk_elems)?);
                                remaining_cluster_free =
                                    remaining_cluster_free.saturating_sub(topk_bytes);
                            }
                            // Wave 34.5 + 56A + 57B + 60A: Allocate fixed compact BF16 draft
                            // hidden-state cache (`<= DSPARK_DP_PROB_H_FINAL_MAX_ROWS = 7,168` rows
                            // = `70.0 MiB/GPU`, ZERO extra VRAM!) + reusable 128-stream F32 draft-logit
                            // scratch (`110.7 MiB/GPU`) for zero-gather DP-Attention stochastic batched
                            // DSpark up to `C = 4,096` (`1024 * 7 = 7168`, `2048 * 3 = 6144 <= 7168`,
                            // `4096 * 1 = 4096 <= 7168`). Every rank computes the exact same tier from
                            // cluster-uniform `remaining_cluster_free` and `max_local_vocab` post-KV so
                            // KV cache is never shrunk.
                            if dp_attn_enabled && ep_size > 1 && dp_prob_dspark_enabled() {
                                let max_local_vocab =
                                    (ds41::VOCAB_SIZE / 128).div_ceil(ep_size) * 128;
                                let cap_streams =
                                    dp_max_global_b.min(DSPARK_MAX_DP_PROB_BATCH_STREAMS);
                                // `(max_streams_cap, h_final_row_streams, reserve_bytes)`
                                let tiers: &[(usize, usize, usize)] = &[
                                    (DSPARK_MAX_DP_PROB_BATCH_STREAMS, 1024, 512 * 1024 * 1024),
                                    (512, 512, 384 * 1024 * 1024),
                                    (256, 256, 384 * 1024 * 1024),
                                    (128, 128, 256 * 1024 * 1024),
                                    (64, 64, 256 * 1024 * 1024),
                                ];
                                for &(tier_max_s, tier_h_s, reserve_b) in tiers {
                                    let streams = tier_max_s.min(cap_streams);
                                    if streams < 2 {
                                        continue;
                                    }
                                    let h_rows = tier_h_s
                                        .min(streams)
                                        * crate::dspark_control::DSPARK_MAX_DP_BATCH_K;
                                    let logits_streams =
                                        streams.min(DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS);
                                    let h_final_bytes = h_rows
                                        * ds41::HIDDEN_SIZE
                                        * std::mem::size_of::<u16>();
                                    let logits_cluster_bytes = logits_streams
                                        * crate::dspark_control::DSPARK_MAX_DP_BATCH_K
                                        * max_local_vocab
                                        * std::mem::size_of::<f32>();
                                    let cluster_needed =
                                        h_final_bytes.saturating_add(logits_cluster_bytes);
                                    if remaining_cluster_free
                                        >= cluster_needed.saturating_add(reserve_b)
                                    {
                                        let h_elems = h_rows * ds41::HIDDEN_SIZE;
                                        let logits_elems = logits_streams
                                            * crate::dspark_control::DSPARK_MAX_DP_BATCH_K
                                            * head_local_vocab;
                                        dsp.dp_prob_draft_h_final =
                                            Some(DeviceBuf::<u16>::alloc(h_elems)?);
                                        dsp.dp_prob_draft_local_logits =
                                            Some(DeviceBuf::<f32>::alloc(logits_elems)?);
                                        dsp.dp_prob_max_streams = streams;
                                        break;
                                    }
                                }
                            }
                        }
                        if need_pack_sync {
                            stream.sync()?;
                        }

                        let win_bounce = if ep_rank == 0 || dp_attn_enabled {
                            Some(WinBlockBouncePool::alloc(layers.len().min(ENC_SWA_LAYERS))?)
                        } else {
                            None
                        };
                        let prefix_bounce_u8 = if ep_rank == 0 || dp_attn_enabled {
                            let prefix_bounce_bytes = (layers.len() + ds41::NUM_MTP_LAYERS)
                                * WINDOW_RING_CAP
                                * WIN_KV_BYTES
                                + 6 * COMP_STATE_RING * ds41::HEAD_DIM * 4;
                            Some(UvaPinnedBuf::<u8>::alloc(prefix_bounce_bytes)?)
                        } else {
                            None
                        };

                        let mut swap_events = Vec::with_capacity(32);
                        for _ in 0..32 {
                            swap_events.push(CudaEvent::new()?);
                        }

                        if let Ok((free_b, total_b)) = device.mem_info() {
                            info!(
                                ep_rank,
                                dev_id,
                                free_gib = format_args!("{:.2}", size_f64(free_b) / (1024.0 * 1024.0 * 1024.0)),
                                total_gib = format_args!("{:.2}", size_f64(total_b) / (1024.0 * 1024.0 * 1024.0)),
                                gddr7_experts = hbm_total,
                                cold_experts = uva_total,
                                dspark = dspark.is_some(),
                                cert_lm_head_mxfp8 = cert_lm_head_env && progressive_lm_head.is_some(),
                                dspark_mxfp8_head = dspark_mxfp8_env && progressive_lm_head.is_some(),
                                dspark_mxfp4_head = dspark
                                    .as_ref()
                                    .is_some_and(|d| d.dspark_lm_head_mxfp4.is_some()),
                                markov_head_sharded = dspark
                                    .as_ref()
                                    .is_some_and(|d| d.markov_head_sharded),
                                dspark_topk_markov = dspark
                                    .as_ref()
                                    .is_some_and(|d| d.dspark_markov_topk_pairs.is_some()),
                                dp_prob_dspark_streams = dspark
                                    .as_ref()
                                    .map_or(0, |d| d.dp_prob_max_streams),
                                dp_shared_full,
                                dense_wht16_nvfp4 = dense_nvfp4_mode.as_str(),
                                dense_wht16_drop_fp8,
                                moe_outlier16_w4a4 = dp_attn::moe_outlier16_w4a4_enabled(),
                                moe_outlier16_hybrid_w2 = dp_attn::moe_outlier16_hybrid_w2_enabled(),
                                prefill_max_m = prefill_scratch.as_ref().map_or(16, |p| p.max_m),
                                "GDDR7_AFTER_LOAD"
                            );
                        }

                        let mut dspark_controller = crate::dspark_control::DsparkController::new();
                        if dp_attn_enabled {
                            dspark_controller.set_dp_single_wave_limit(
                                dp_attn::dp_single_wave_strip_limit(scratch.attn_strip_cap),
                            );
                        }

                        Ok(Box::new(Self {
                            device,
                            aux_stream,
                            swap_stream,
                            gc_compute_stream,
                            gc_aux_stream,
                            gc_comm_stream,
                            pending_swaps: VecDeque::with_capacity(32),
                            swap_events,
                            swap_ev_cursor: 0,
                            commit_ptr_stage: [UvaPinnedBuf::alloc(32)?, UvaPinnedBuf::alloc(32)?],
                            commit_mask_stage: [
                                UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
                                UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
                            ],
                            commit_stage_bank: 0,
                            evict_ptr_stage: UvaPinnedBuf::alloc(32)?,
                            evict_mask_stage: UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
                            swap_layer_cursor: 0,
                            expert_predictor: expert_interest::CrossLayerExpertPredictor::for_ds41(),
                            ev_fork_attn: CudaEvent::new()?,
                            ev_join_kv: CudaEvent::new()?,
                            ev_join_attn: CudaEvent::new()?,
                            ev_fork_ffn: CudaEvent::new()?,
                            ev_fork_shared: CudaEvent::new()?,
                            ev_join_ffn: CudaEvent::new()?,
                            stream,
                            step_arena,
                            embed_weight: embed_ref.clone(),
                            final_norm,
                            head_weight,
                            head_vocab_offset,
                            head_local_vocab,
                            head_local_logits,
                            progressive_lm_head,
                            rope_cos_sin,
                            rope_cos_sin_sw,
                            layers,
                            scratch,
                            prefill_scratch,
                            graphs: HashMap::new(),
                            real_graphs: HashMap::new(),
                            real_graphs_prog: HashMap::new(),
                            real_prefill_graphs: HashMap::new(),
                            prefill_swap_tick: 0,
                            store: owned_store_ref.clone(),
                            engram_hasher: if ep_rank == 0 { engram_hasher_ref.clone() } else { None },
                            engram_table_ptrs: if ep_rank == 0 { engram_table_ptrs } else { None },
                            engram_epoch: 0,
                            dspark,
                            vision: vision_ref.clone(),
                            dspark_controller,
                            last_decode_drafter: LastDecodeDrafter::PlainOrDspark,
                            prefix_cache: Vec::new(),
                            prefix_cache_clock: 0,
                            slot_win_blocks: vec![Vec::new(); max_batch],
                            slot_enc_min_win_pos: vec![0; max_batch],
                            slot_dec_min_win_pos: vec![0; max_batch],
                            win_bounce,
                            prefix_bounce_u8,
                            ev_prefix_src_ready: CudaEvent::new()?,
                            ev_prefix_d2h_done: CudaEvent::new()?,
                            pending_prefix_save: None,
                            prefill_async_in_flight: false,
                            dspark_seed_state: AsyncDsparkSeedState::Idle,
                            metrics: None,
                            is_probe_mode: false,
                            in_warmup: false,
                            swap_step_clock: 0,
                            logit_mask_rows: 0,
                            idle_warmup_queue: VecDeque::new(),
                            cumulative_expert_hits: if ep_rank == 0 {
                                seed_ref.cloned().unwrap_or_else(|| {
                                    vec![vec![0u64; ds41::N_ROUTED_EXPERTS]; ds41::NUM_HIDDEN_LAYERS]
                                })
                            } else {
                                Vec::new()
                            },
                            loaded_hbm_experts: hbm_total,
                            loaded_uva_experts: uva_total,
                            ep_rank,
                            ep_size,
                            expert_layout,
                            shared_engram,
                            dp_attn_enabled,
                            dp_shared_full,
                            dp_scratch,
                            kvpark_l3: if ep_rank == 0 || dp_attn_enabled {
                                kvpark_ref.clone()
                            } else {
                                None
                            },
                            dp_l1_index: dp_l1_ref.clone(),
                            dp_slot_prefix_group: dp_prefix_grp_ref.clone(),
                            dp_slot_engram_hist: if dp_attn_enabled && ep_rank == 0 {
                                let pad_cid = engram_hasher_ref
                                    .as_deref()
                                    .map_or(2i64, |h| h.pad_compressed_id());
                                vec![[pad_cid; 3]; dp_max_global_b]
                            } else {
                                Vec::new()
                            },
                            ep_barrier: ep_bar_ref.clone(),
                            warmed_prefill_m: std::collections::HashSet::new(),
                            tp_replica_state: None,
                            warmed_tp_prefill_m: std::collections::HashSet::new(),
                            warmed_cp_prefill_m: std::collections::HashSet::new(),
                            narrow_mirror_base,
                            narrow_max_slots,
                            narrow_mirrors: NarrowMirrorPool::new(
                                if ep_rank == 0 && narrow_max_slots > 0 {
                                    dp_max_global_b
                                } else {
                                    0
                                },
                                narrow_mirror_base,
                                narrow_max_slots,
                            ),
                            peer_kv_ptrs,
                            last_dp_step_seeded_dspark: false,
                            ep_pool: None,
                        }))
                    })();
                    *out_slot = Some(res);
                });
            }
        });

        let mut runners = Vec::with_capacity(ep_size);
        for (r, slot) in rank_results.into_iter().enumerate() {
            let runner = slot
                .expect("every rank thread populated its slot")
                .with_context(|| format!("failed to load EP rank {r} (GPU {})", mesh.gpu_ids[r]))?;
            runner.publish_dp_free_kv_pages();
            runners.push(runner);
        }
        let all_gddr7_resident = runners.iter().all(|r| r.loaded_uva_experts == 0);

        let mut rank0 = *runners.remove(0);
        // Ensure calling thread is bound to Rank 0's CUDA device!
        mesh.set_rank_device(0)?;
        if ep_size > 1 {
            // Register Rank 0's 3 full-vocab logits buffers for direct PCIe Gen 5 P2P vocab gather!
            // slot 0 = scratch.logits, slot 1 = dsp.draft_logits, slot 2 = dsp.draft_logits_batch
            // SAFETY: Rank 0 owns these live GDDR7 buffers for the full lifetime of the engine.
            check_cuda(
                unsafe {
                    ffi::ds_p2p_register_rank0_logits(0, rank0.scratch.logits.as_ptr().cast_mut())
                },
                "p2p_reg_logits_0",
            )?;
            if let Some(ref dsp) = rank0.dspark {
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_register_rank0_logits(1, dsp.draft_logits.as_ptr().cast_mut())
                    },
                    "p2p_reg_logits_1",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_register_rank0_logits(
                            2,
                            dsp.draft_logits_batch.as_ptr().cast_mut(),
                        )
                    },
                    "p2p_reg_logits_2",
                )?;
            }
        }
        if !runners.is_empty() {
            let worker_pairs: Vec<(i32, Box<Self>)> = runners
                .into_iter()
                .enumerate()
                .map(|(i, r)| (mesh.gpu_ids[i + 1], r))
                .collect();
            rank0.ep_pool = Some(ep_mesh::EpWorkerPool::spawn(worker_pairs));
        }

        info!(
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f32()),
            ep_size,
            rank0_gddr7_experts = rank0.loaded_hbm_experts,
            rank0_cold_experts = rank0.loaded_uva_experts,
            dspark_enabled = rank0.dspark.is_some(),
            "Loaded full 40-layer DeepSeek-V4.1-Flash-1214 across SM120 P2P mesh"
        );

        if all_gddr7_resident {
            let (evicted_shards, evicted_bytes) = store.evict_non_engram_page_cache();
            let evicted_gib = wide_f64(evicted_bytes) / (1024.0 * 1024.0 * 1024.0);
            let engram_paths = store.engram_embed_shard_paths();
            let engram_bytes = engram_paths
                .iter()
                .map(|(_, sz)| *sz)
                .fold(0u64, u64::saturating_add);
            let engram_gib = wide_f64(engram_bytes) / (1024.0 * 1024.0 * 1024.0);
            match ds_weights::engram_ram_warm_mode() {
                ds_weights::EngramRamWarmMode::Disabled => {
                    info!(
                        evicted_shards,
                        evicted_gib = format_args!("{evicted_gib:.2}"),
                        engram_shards = engram_paths.len(),
                        engram_gib = format_args!("{engram_gib:.2}"),
                        mode = "disabled",
                        "Evicted dead non-Engram shards from Linux page cache; DDR5 Engram warming disabled (SAGE_PIN_ENGRAM_RAM=0)"
                    );
                }
                ds_weights::EngramRamWarmMode::Sync => {
                    let (warmed_bytes, elapsed_s) =
                        ds_weights::warm_engram_shards_into_ram(&engram_paths);
                    let residency_pct = ds_weights::engram_residency_pct(&engram_paths);
                    let warmed_gib = wide_f64(warmed_bytes) / (1024.0 * 1024.0 * 1024.0);
                    let bw_gbs = if elapsed_s > 0.0 {
                        (wide_f64(warmed_bytes) / 1e9) / elapsed_s
                    } else {
                        0.0
                    };
                    info!(
                        evicted_shards,
                        evicted_gib = format_args!("{evicted_gib:.2}"),
                        engram_shards = engram_paths.len(),
                        warmed_gib = format_args!("{warmed_gib:.2}"),
                        elapsed_s = format_args!("{elapsed_s:.2}"),
                        bw_gbs = format_args!("{bw_gbs:.2}"),
                        residency_pct = format_args!("{residency_pct:.1}"),
                        mode = "sync",
                        "Evicted dead non-Engram shards & warmed DDR5-resident Engram tables"
                    );
                }
                ds_weights::EngramRamWarmMode::Async => {
                    info!(
                        evicted_shards,
                        evicted_gib = format_args!("{evicted_gib:.2}"),
                        engram_shards = engram_paths.len(),
                        engram_gib = format_args!("{engram_gib:.2}"),
                        mode = "async",
                        "Evicted dead non-Engram shards from Linux page cache; warming DDR5-resident Engram tables in background"
                    );
                    if !engram_paths.is_empty() {
                        let _ = std::thread::Builder::new()
                            .name("engram-ddr5-warmer".to_string())
                            .spawn(move || {
                                // Wave 42: Let `warmup_real_b1()` and OS page-cache reclamation after
                                // `evict_non_engram_page_cache()` fully settle before warming DDR5 Engram
                                // shards so residency reaches 100.0% cleanly on boot.
                                std::thread::sleep(std::time::Duration::from_secs(5));
                                let (warmed_bytes, elapsed_s) =
                                    ds_weights::warm_engram_shards_into_ram(&engram_paths);
                                let residency_pct = ds_weights::engram_residency_pct(&engram_paths);
                                let warmed_gib =
                                    wide_f64(warmed_bytes) / (1024.0 * 1024.0 * 1024.0);
                                let bw_gbs = if elapsed_s > 0.0 {
                                    (wide_f64(warmed_bytes) / 1e9) / elapsed_s
                                } else {
                                    0.0
                                };
                                info!(
                                    warmed_gib = format_args!("{warmed_gib:.2}"),
                                    elapsed_s = format_args!("{elapsed_s:.2}"),
                                    bw_gbs = format_args!("{bw_gbs:.2}"),
                                    residency_pct = format_args!("{residency_pct:.1}"),
                                    "Background DDR5-resident Engram warming finished"
                                );
                            });
                    }
                }
            }
        } else {
            store.drop_non_engram_page_cache();
            store.warm_engram_page_cache_bg();
        }
        Ok(rank0)
    }

    /// Attach shared lock-free `EngineMetrics` for live flight-recorder & stall watchdog telemetry.
    pub fn set_metrics(&mut self, metrics: Arc<EngineMetrics>) {
        self.metrics = Some(metrics);
    }

    /// Number of cold routed experts spilled to host pinned UVA on Rank 0 (`0` on 4+ RTX PRO 6000).
    #[inline]
    #[must_use]
    pub const fn loaded_uva_experts(&self) -> usize {
        self.loaded_uva_experts
    }

    /// Fraction of routed experts stored in cold host UVA (`0.0` when 100% GDDR7 resident).
    #[inline]
    #[must_use]
    pub fn uva_cold_frac(&self) -> f32 {
        let total = self
            .loaded_hbm_experts
            .saturating_add(self.loaded_uva_experts);
        if total == 0 {
            0.0
        } else {
            (size_f64(self.loaded_uva_experts) / size_f64(total)) as f32
        }
    }

    /// Synchronize any in-flight asynchronous `dspark_seed_kv` graph launch on `self.stream`
    /// before overwriting `d_seed_{pos,slots}`, resuming prefill, drafting, or saving/restoring
    /// a prefix snapshot. No-op when `dspark_seed_kv` was not left in flight (including all
    /// decode/verify paths that overlap seeding on `aux_stream` behind Layer 39 `lm_head`).
    ///
    /// # Errors
    ///
    /// Propagates the CUDA stream synchronization error if syncing fails.
    pub fn flush_pending_dspark_seed(&mut self) -> Result<()> {
        if self.dspark_seed_state == AsyncDsparkSeedState::Idle {
            return Ok(());
        }
        self.stream.sync()?;
        self.dspark_seed_state = AsyncDsparkSeedState::Idle;
        if let Some(ref mut pool) = self.ep_pool {
            pool.run_sync(|_| ep_mesh::EpCommand::FlushAsync)?;
        }
        Ok(())
    }

    /// Returns whether large-chunk `PrefillScratch` is allocated on this runner.
    #[inline]
    #[must_use]
    pub fn has_prefill_scratch(&self) -> bool {
        self.prefill_scratch.is_some()
    }

    /// Returns the attention/DSpark strip size (`strip_m`) for large-chunk prefill (`0` if unallocated).
    #[inline]
    #[must_use]
    pub fn prefill_strip_m(&self) -> usize {
        self.prefill_scratch.as_ref().map_or(0, |ps| ps.strip_m)
    }

    /// Synchronize any in-flight asynchronous intermediate prefill chunk (`!is_final`) and any
    /// pending trailing `dspark_seed_kv` launch before switching lanes to batched decode,
    /// `DSpark`-5, async hot-swap, or prefix snapshot operations.
    /// No-op when consecutive large prefill chunks pipeline back-to-back or when already synced.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn flush_async_prefill(&mut self) -> Result<()> {
        if !self.prefill_async_in_flight {
            return self.flush_pending_dspark_seed();
        }
        let fg = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::FlushAsyncPrefill, 0);
        fg.set_subop(FlightSubop::StreamSync);
        self.stream.sync()?;
        self.dspark_seed_state = AsyncDsparkSeedState::Idle;
        if let Some(ref mut ps) = self.prefill_scratch {
            for bank in &mut ps.input_banks {
                bank.in_flight = false;
            }
            for slot in &mut ps.group_slots {
                slot.input_bank.in_flight = false;
            }
        }
        fg.set_subop(FlightSubop::WinBounceDrain);
        self.flush_pending_win_blocks()?;
        self.prefill_async_in_flight = false;
        if let Some(ref mut pool) = self.ep_pool {
            pool.run_sync(|_| ep_mesh::EpCommand::FlushAsync)?;
        }
        Ok(())
    }

    /// Maximum global batch size supported by DP-Attention (`0` when DP-Attention is disabled).
    #[inline]
    #[must_use]
    pub fn dp_max_global_b(&self) -> usize {
        self.dp_scratch.as_ref().map_or(0, |d| d.max_global_b)
    }

    /// Wave 58A: Per-GPU step token capacity (`2048` in DP superbatch mode, else `scratch.max_batch`).
    #[inline]
    #[must_use]
    pub const fn local_step_cap(&self) -> usize {
        self.scratch.local_step_cap
    }

    /// Wave 58A: Per-GPU attention/DSpark transient arena strip capacity (`1280` in DP superbatch mode).
    #[inline]
    #[must_use]
    pub const fn attn_strip_cap(&self) -> usize {
        self.scratch.attn_strip_cap
    }

    /// Wave 58A: Canonical per-GPU KV sequence slot capacity (`1024` on 4x 96 GiB; strictly disjoint
    /// from Narrow mirror slots `[local_max_slots .. local_max_slots + narrow_max_slots)` and `dummy_slot`).
    #[inline]
    #[must_use]
    pub const fn local_max_slots(&self) -> usize {
        self.narrow_mirror_base
    }

    /// Wave 58A: Global canonical KV sequence slot capacity (`local_max_slots * ep_size` in DP mode,
    /// e.g. `4096` on 4x 96 GiB even when `dp_max_global_b = 8192`).
    #[inline]
    #[must_use]
    pub const fn max_global_slots(&self) -> usize {
        if self.dp_attn_enabled {
            self.narrow_mirror_base * self.ep_size
        } else {
            self.scratch.max_batch
        }
    }

    /// O(1), zero-IPC prefix-sharing group identifier for `global_slot` (`0` if logical page 0 is
    /// unmapped). Slots sharing the same physical page 0 on the same rank return the exact same
    /// non-zero ID, enabling prefix-aware micro-batch grouping in the scheduler without worker IPC.
    #[inline]
    #[must_use]
    pub fn slot_prefix_group_id(&self, global_slot: usize) -> u64 {
        if let Some(ref table) = self.dp_slot_prefix_group {
            return table
                .get(global_slot)
                .map_or(0, |cell| cell.load(Ordering::Acquire));
        }
        self.scratch
            .paged_kv
            .first()
            .and_then(|pkv| pkv.slot_first_phys_page(global_slot))
            .map_or(0, |p| u64::from(p) + 1)
    }

    /// Updates both host `slot_dec_min_win_pos` and GPU-readable UVA `d_slot_dec_min_win_pos`
    /// for a local sequence slot on THIS rank (zero GPU sync, single Release fence).
    #[inline]
    pub(super) fn set_local_slot_dec_min_win_pos(&mut self, local_slot: usize, pos: usize) {
        if let Some(p) = self.slot_dec_min_win_pos.get_mut(local_slot) {
            *p = pos;
        }
        if let Some(dst) = self
            .scratch
            .d_slot_dec_min_win_pos
            .as_mut_slice()
            .get_mut(local_slot)
        {
            *dst = count_i32(pos);
            std::sync::atomic::fence(Ordering::Release);
        }
    }

    /// Mirrors host `slot_dec_min_win_pos` into GPU-readable UVA `d_slot_dec_min_win_pos` for
    /// all active `local_slots` before a GPU step (O(b_local), zero GPU sync, single Release fence
    /// only when any entry changed).
    #[inline]
    pub(super) fn sync_d_slot_dec_min_win_pos_for_slots(&mut self, local_slots: &[i32]) {
        let d_buf = self.scratch.d_slot_dec_min_win_pos.as_mut_slice();
        let mut dirty = false;
        for &slot_i in local_slots {
            if let Ok(su) = usize::try_from(slot_i)
                && let Some(&host_v) = self.slot_dec_min_win_pos.get(su)
                && let Some(dst) = d_buf.get_mut(su)
            {
                let v = count_i32(host_v);
                if *dst != v {
                    *dst = v;
                    dirty = true;
                }
            }
        }
        if dirty {
            std::sync::atomic::fence(Ordering::Release);
        }
    }
}

#[cfg(test)]
fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> Result<u32> {
    use crate::nums::wide_f64;

    let top_p = if top_p.is_finite() {
        top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if top_p <= 0.0 {
        return argmax_logits(logits);
    }

    let inv_t = 1.0 / temperature.max(1e-5);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    if !max_l.is_finite() {
        let nan = logits.iter().filter(|v| v.is_nan()).count();
        let inf = logits.iter().filter(|v| v.is_infinite()).count();
        bail!(
            "no finite logits for top_p sampling (vocab={}, nan={nan}, inf={inf})",
            logits.len()
        );
    }

    let mut sum = 0.0f64;
    let mut probs: Vec<(f32, u32)> = Vec::new();
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            let p = ((v - max_l) * inv_t).exp();
            if p > 0.0 {
                sum += f64::from(p);
                probs.push((p, token_u32(idx)));
            }
        }
    }
    if probs.is_empty() || sum <= 0.0 {
        return argmax_logits(logits);
    }

    let (keep, norm_sum) = if top_p >= 1.0 {
        (probs.len(), sum)
    } else {
        probs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let p_lim = f64::from(top_p) * sum;
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(p, _) in &probs {
            cum += f64::from(p);
            keep += 1;
            if cum >= p_lim {
                break;
            }
        }
        (keep.max(1), cum)
    };

    // SplitMix64 PRNG
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = (wide_f64(z >> 40) / f64::from(1u32 << 24)) * norm_sum;
    let mut acc = 0.0f64;
    for &(p, idx) in &probs[..keep] {
        acc += f64::from(p);
        if acc >= u {
            return Ok(idx);
        }
    }
    Ok(probs[keep - 1].1)
}

/// Initialize an independent per-sequence `SplitMix64` RNG state from an optional explicit `seed`
/// (deterministic across runs and batch orders) or advance `fallback_rng` when unseeded.
#[inline]
pub fn init_rng_state(seed: Option<u64>, fallback_rng: &mut u64) -> u64 {
    let raw = if let Some(s) = seed {
        s.wrapping_add(0x9E37_79B9_7F4A_7C15)
    } else {
        *fallback_rng = fallback_rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        *fallback_rng
    };
    let mut z = raw;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_uniform_f32(rng_state: &mut u64) -> f32 {
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    wide_f32(z >> 40) / id_f32(1u32 << 24)
}

#[cfg(test)]
fn argmax_logits(logits: &[f32]) -> Result<u32> {
    let mut best_idx: Option<u32> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && (best_idx.is_none() || v > best_val) {
            best_val = v;
            best_idx = Some(token_u32(i));
        }
    }
    if let Some(idx) = best_idx {
        Ok(idx)
    } else {
        let nan = logits.iter().filter(|v| v.is_nan()).count();
        let inf = logits.iter().filter(|v| v.is_infinite()).count();
        bail!(
            "no finite logits for argmax (vocab={}, nan={nan}, inf={inf})",
            logits.len()
        )
    }
}

#[cfg(test)]
pub(crate) fn sample_batch_logits(
    logits: &[f32],
    vocab: usize,
    temperatures: &[f32],
    top_ps: &[f32],
    rng_state: &mut u64,
) -> Result<Vec<u32>> {
    let b = temperatures.len();
    ensure!(top_ps.len() == b, "top_ps must cover every packed row");
    ensure!(
        logits.len() == b * vocab,
        "logits must cover every packed row"
    );
    let mut out = Vec::with_capacity(b);
    for i in 0..b {
        let row = &logits[i * vocab..(i + 1) * vocab];
        let tok = if temperatures[i] <= 1e-4 {
            argmax_logits(row).with_context(|| format!("sample_batch_logits row={i}"))?
        } else {
            sample_top_p(row, temperatures[i], top_ps[i], rng_state)
                .with_context(|| format!("sample_batch_logits row={i}"))?
        };
        out.push(tok);
    }
    Ok(out)
}

pub mod arena_color;
pub mod cacheslide;
mod cov_eplb;
pub mod cpu_mxfp4;
mod decode;
mod dp_attn;
mod dspark;
mod ep_mesh;
mod expert_interest;
mod kvpark_l3;
mod layers;
mod paged_kv;
mod prefill;
mod prefix_cache;
#[cfg(test)]
mod tests;
pub(crate) mod tp_prefill;

pub use cacheslide::{CacheSlidePendingJump, CacheSlideWindowTail, cacheslide_enabled};
pub use paged_kv::{KV_PAGE_MASK, KV_PAGE_SHIFT, KV_PAGE_SIZE, PagedKvSource};
