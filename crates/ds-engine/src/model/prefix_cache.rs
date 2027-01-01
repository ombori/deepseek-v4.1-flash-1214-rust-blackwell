use crate::alined::{alined_slice, alined_slice_mut};
use crate::nums::count_i32;
use crate::prefix_policy::PrefixView;

use super::{
    Arc, COMP_KV_BYTES, COMP_STATE_RING, Context, ENC_SWA_LAYERS, FlightGuard, FlightPhase,
    Gb300ModelRunner, INDEX_K_BYTES, IdleWarmupTask, Instant, KV_PAGE_MASK, KV_PAGE_SHIFT,
    KV_PAGE_SIZE, MAX_PREFIX_SNAPSHOT_BYTES, MAX_PREFIX_SNAPSHOTS, MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
    PREFIX_WIN_BLOCK, PendingPrefixSave, PendingWinBlock, PrefixSnapshot, Result, WIN_KV_BYTES,
    WINDOW_RING_CAP, WindowBlock, check_cuda, ds41, ffi, par_copy_u8, size_f32, size_f64,
    u8_copy_alloc_thp,
};

/// Lightweight cross-rank L1 GDDR7 prefix ownership + free KV page index shared across all
/// `ep_size` DP-Attention ranks so Rank 0's scheduler can perform `< 5 us` soft session pinning
/// and automatic KvPark rebalancing with ZERO worker-IPC roundtrips.
const L1_HASH_BLK: usize = 64;
const L1_FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const L1_FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn l1_hash_block(mut h: u64, blk: &[u32]) -> u64 {
    for &t in blk {
        h ^= u64::from(t);
        h = h.wrapping_mul(L1_FNV_PRIME);
    }
    h
}

fn l1_compute_block_hashes(tokens: &[u32]) -> Vec<u64> {
    let n_blks = tokens.len() / L1_HASH_BLK;
    let mut out = Vec::with_capacity(n_blks);
    let mut h = L1_FNV_OFFSET;
    for chunk in tokens.chunks_exact(L1_HASH_BLK) {
        h = l1_hash_block(h, chunk);
        out.push(h);
    }
    out
}

#[derive(Debug)]
struct DpL1Entry {
    rank: usize,
    salt: Option<String>,
    slot: usize,
    block_hashes: Vec<u64>,
}

#[derive(Debug)]
pub(crate) struct DpL1PrefixIndex {
    entries: parking_lot::RwLock<Vec<DpL1Entry>>,
    rank_free_pages: [std::sync::atomic::AtomicUsize; 16],
    rank_total_pages: [std::sync::atomic::AtomicUsize; 16],
}

impl DpL1PrefixIndex {
    pub(crate) fn new() -> Self {
        Self {
            entries: parking_lot::RwLock::new(Vec::new()),
            rank_free_pages: std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(0)),
            rank_total_pages: std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    pub(crate) fn register(&self, rank: usize, slot: usize, tokens: &[u32], salt: Option<&str>) {
        if rank >= 16 {
            return;
        }
        // Keep one entry per live snapshot. Different tails or images can
        // produce the same complete token blocks.
        let entry = DpL1Entry {
            rank,
            salt: salt.map(str::to_owned),
            slot,
            block_hashes: l1_compute_block_hashes(tokens),
        };
        self.entries.write().push(entry);
    }

    pub(crate) fn unregister(&self, rank: usize, victim: usize, last: usize) {
        let mut entries = self.entries.write();
        if let Some(pos) = entries.iter().position(|e| e.rank == rank && e.slot == victim) {
            entries.swap_remove(pos);
        }
        // Mirror the rank-local swap_remove, independently of the global
        // index's own storage order. Both changes share the write lock.
        if victim != last
            && let Some(moved) = entries.iter_mut().find(|e| e.rank == rank && e.slot == last)
        {
            moved.slot = victim;
        }
    }

    #[inline]
    pub(crate) fn update_free_pages(&self, rank: usize, free_pages: usize, total_pages: usize) {
        if rank < 16 {
            self.rank_free_pages[rank].store(free_pages, std::sync::atomic::Ordering::Relaxed);
            if total_pages > 0 {
                self.rank_total_pages[rank]
                    .store(total_pages, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub(crate) fn snapshot_free_pages(&self) -> ([usize; 16], [usize; 16]) {
        let mut free = [0usize; 16];
        let mut total = [0usize; 16];
        for r in 0..16 {
            free[r] = self.rank_free_pages[r].load(std::sync::atomic::Ordering::Relaxed);
            total[r] = self.rank_total_pages[r].load(std::sync::atomic::Ordering::Relaxed);
        }
        (free, total)
    }

    pub(crate) fn query_owners(&self, tokens: &[u32], salt: Option<&str>) -> [usize; 16] {
        let mut out = [0usize; 16];
        if tokens.len() <= L1_HASH_BLK {
            return out;
        }
        let first_h = l1_hash_block(L1_FNV_OFFSET, &tokens[..L1_HASH_BLK]);
        let entries = self.entries.read();
        if !entries
            .iter()
            .any(|e| e.salt.as_deref() == salt && e.block_hashes.first() == Some(&first_h))
        {
            return out;
        }
        let max_strict = tokens.len() - 1;
        let prompt_blks = l1_compute_block_hashes(&tokens[..max_strict]);
        for e in entries.iter() {
            if e.salt.as_deref() != salt || e.block_hashes.first() != Some(&first_h) {
                continue;
            }
            let max_b = prompt_blks.len().min(e.block_hashes.len());
            let mut m = 0usize;
            while m < max_b && prompt_blks[m] == e.block_hashes[m] {
                m += 1;
            }
            let matched = (m * L1_HASH_BLK).min(max_strict);
            if matched > out[e.rank] {
                out[e.rank] = matched;
            }
        }
        out
    }
}

impl PrefixSnapshot {
    fn view(&self) -> PrefixView<'_> {
        PrefixView {
            tokens: &self.prefix_tokens,
            images: &self.prefix_images,
            salt: self.cache_salt.as_deref(),
        }
    }
}

/// Selected L1 prefix snapshot metadata kept across L2/L3 promotion checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct L1PrefixSelection {
    idx: Option<usize>,
    len: usize,
    exact: bool,
    enc_replay: bool,
}

impl L1PrefixSelection {
    const fn clear(&mut self) {
        self.idx = None;
        self.len = 0;
        self.exact = false;
        self.enc_replay = false;
    }
}

/// Evicts L1 snapshots until every paged KV source has `need_pages[src]` free pages.
///
/// Clears `selection` on the first successful eviction because `evict_one_prefix_snapshot`
/// mutates `prefix_cache` with `swap_remove`, which can remove or relocate the saved index.
fn make_promotion_room<C>(
    ctx: &mut C,
    need_pages: &[usize],
    selection: &mut L1PrefixSelection,
    free_pages: impl Fn(&C, usize) -> usize,
    mut evict_one: impl FnMut(&mut C) -> bool,
) -> bool {
    for (src, &need) in need_pages.iter().enumerate() {
        while free_pages(ctx, src) < need {
            if !evict_one(ctx) {
                return false;
            }
            selection.clear();
        }
    }
    true
}

/// Return the original L1 slot, restore length, exact hit and encoder replay flags.
fn select_l1_prefix(
    snapshots: &[PrefixSnapshot],
    prompt: PrefixView<'_>,
) -> (Option<usize>, usize, bool, bool) {
    let max_strict = prompt.tokens.len().saturating_sub(1);
    let mut best_idx: Option<usize> = None;
    let mut best_len = 0usize;
    let mut best_exact = false;
    let mut best_enc_replay = false;

    let mut remaining = snapshots.iter();
    while let Some(snap) = remaining.next() {
        let slen = snap.prefix_tokens.len();
        let lcp = snap.view().shared(prompt).min(max_strict);
        if lcp < 64 {
            continue;
        }
        let (cand_len, is_exact, enc_replay) = if lcp == slen {
            (slen, true, false)
        } else {
            // Arbitrary partial prefix must stop on an EVEN position so ratio-2 compressor
            // pairs `[0 .. cand_len)` are complete and `comp_{kv,sc}_state` has zero live state.
            let even_lcp = lcp & !1;
            if even_lcp < 64 {
                continue;
            }
            let in_tail_ring =
                even_lcp.saturating_sub(PREFIX_WIN_BLOCK) >= slen.saturating_sub(WINDOW_RING_CAP);
            let blk_cov = snap.window_blocks.len() * PREFIX_WIN_BLOCK;
            if in_tail_ring || even_lcp <= blk_cov {
                (even_lcp, false, false)
            } else {
                // DeepInfer Encoder SWA bounded replay: block KV (compress_kv/index_k) covers
                // `even_lcp`, but SWA WindowBlocks ended at `blk_cov`. Back off by 128 tokens
                // (one SWA window, even-aligned) and replay those 128 tokens instead of missing!
                let replay_pos = even_lcp.saturating_sub(ds41::SLIDING_WINDOW) & !1;
                if replay_pos > blk_cov && replay_pos >= 64 {
                    (replay_pos, false, true)
                } else if blk_cov >= 64 {
                    (blk_cov, false, false)
                } else {
                    continue;
                }
            }
        };
        if cand_len > best_len || (cand_len == best_len && is_exact && !best_exact) {
            best_len = cand_len;
            best_idx = Some(snapshots.len() - remaining.len() - 1);
            best_exact = is_exact;
            best_enc_replay = enc_replay;

            // A snapshot can restore at most its own length. An exact tie
            // can still displace a partial hit, but never another exact hit.
            let min_len = cand_len + usize::from(is_exact);
            while remaining
                .as_slice()
                .first()
                .is_some_and(|s| s.prefix_tokens.len() < min_len)
            {
                let _ = remaining.next();
            }
        }
    }
    (best_idx, best_len, best_exact, best_enc_replay)
}

/// Owned Grace RAM buffers unpacked from `prefix_bounce_u8`.
struct UnpackedPrefixBounce {
    window_kv: Vec<u8>,
    mtp_window_kv: Option<Vec<u8>>,
    comp_kv_state: Vec<Vec<f32>>,
    comp_sc_state: Vec<Vec<f32>>,
}

/// Unpacks `window_kv`, optional `mtp_window_kv` (when `mtp_total` is `Some`), and
/// `3 x {comp_kv_state, comp_sc_state}` from the pinned `prefix_bounce_u8` staging buffer.
fn unpack_prefix_bounce_snapshot(
    bounce_sl: &[u8],
    win_total: usize,
    mtp_slot_bytes: usize,
    mtp_total: Option<usize>,
    st_elems: usize,
) -> Result<UnpackedPrefixBounce> {
    let st_bytes = st_elems * 4;
    let st_base = win_total + mtp_slot_bytes;
    let window_kv = u8_copy_alloc_thp(&bounce_sl[..win_total]);
    let mtp_window_kv =
        mtp_total.map(|len| u8_copy_alloc_thp(&bounce_sl[win_total..win_total + len]));
    let mut comp_kv_state = Vec::with_capacity(3);
    let mut comp_sc_state = Vec::with_capacity(3);
    for src in 0..3 {
        let kv_u8 = &bounce_sl[st_base + (2 * src) * st_bytes..st_base + (2 * src + 1) * st_bytes];
        let sc_u8 =
            &bounce_sl[st_base + (2 * src + 1) * st_bytes..st_base + (2 * src + 2) * st_bytes];
        let mut kvs = vec![0.0f32; st_elems];
        let mut scs = vec![0.0f32; st_elems];
        kvs.copy_from_slice(
            alined_slice(kv_u8).with_context(|| format!("comp_kv_state slot {src}"))?,
        );
        scs.copy_from_slice(
            alined_slice(sc_u8).with_context(|| format!("comp_sc_state slot {src}"))?,
        );
        comp_kv_state.push(kvs);
        comp_sc_state.push(scs);
    }
    Ok(UnpackedPrefixBounce {
        window_kv,
        mtp_window_kv,
        comp_kv_state,
        comp_sc_state,
    })
}

const RESTORE_BOUNCE_BANKS: usize = 4;
const RESTORE_BOUNCE_EXTRA_BANKS: usize = RESTORE_BOUNCE_BANKS - 1;
const MAX_DP_RANKS: usize = 16;

const RESTORE_FLAG_TAIL_RING: u8 = 1 << 0;
const RESTORE_FLAG_DSPARK: u8 = 1 << 1;
const RESTORE_FLAG_COMP_STATE: u8 = 1 << 2;

/// Byte layout inside a pinned prefix bounce buffer (`window_kv` + `mtp_window_kv` + `6 x comp_state`).
#[derive(Clone, Copy)]
struct BounceLayout {
    win_total: usize,
    mtp_total: usize,
    st_bytes: usize,
    st_base: usize,
}

/// Stages a snapshot's tail ring (`window_kv`, optional `mtp_window_kv`) and/or exact compressor
/// state (`3 x {comp_kv_state, comp_sc_state}`) into a pinned bounce buffer slice.
fn stage_snap_into_bounce(
    bounce_sl: &mut [u8],
    snap: &PrefixSnapshot,
    layout: BounceLayout,
    copy_tail_ring: bool,
    copy_comp_state: bool,
) -> Result<()> {
    if copy_tail_ring {
        par_copy_u8(&mut bounce_sl[..layout.win_total], &snap.window_kv);
        if let Some(ref mtp_buf) = snap.mtp_window_kv {
            bounce_sl[layout.win_total..layout.win_total + layout.mtp_total]
                .copy_from_slice(mtp_buf);
        }
    }
    if copy_comp_state {
        for src in 0..3 {
            let kv_dst = alined_slice_mut(
                &mut bounce_sl[layout.st_base + (2 * src) * layout.st_bytes
                    ..layout.st_base + (2 * src + 1) * layout.st_bytes],
            )
            .with_context(|| format!("bounce comp_kv_state slot {src}"))?;
            kv_dst.copy_from_slice(&snap.comp_kv_state[src]);
            let sc_dst = alined_slice_mut(
                &mut bounce_sl[layout.st_base + (2 * src + 1) * layout.st_bytes
                    ..layout.st_base + (2 * src + 2) * layout.st_bytes],
            )
            .with_context(|| format!("bounce comp_sc_state slot {src}"))?;
            sc_dst.copy_from_slice(&snap.comp_sc_state[src]);
        }
    }
    Ok(())
}

/// Per-rank lazily allocated extra pinned bounce banks + completion events for pipelined
/// multi-snapshot batch restores (bank 0 reuses `self.prefix_bounce_u8`; banks 1..3 live here).
struct RestoreBounceRing {
    bank_bytes: usize,
    extra_banks: [ds_cuda::UvaPinnedBuf<u8>; RESTORE_BOUNCE_EXTRA_BANKS],
    events: [ds_cuda::CudaEvent; RESTORE_BOUNCE_BANKS],
}

impl RestoreBounceRing {
    fn alloc(bank_bytes: usize) -> Result<Self> {
        let mut extra_vec = Vec::with_capacity(RESTORE_BOUNCE_EXTRA_BANKS);
        for _ in 0..RESTORE_BOUNCE_EXTRA_BANKS {
            extra_vec.push(ds_cuda::UvaPinnedBuf::<u8>::alloc(bank_bytes)?);
        }
        let extra_banks: [ds_cuda::UvaPinnedBuf<u8>; RESTORE_BOUNCE_EXTRA_BANKS] = extra_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("restore bounce extra_banks length mismatch"))?;
        let mut ev_vec = Vec::with_capacity(RESTORE_BOUNCE_BANKS);
        for _ in 0..RESTORE_BOUNCE_BANKS {
            ev_vec.push(ds_cuda::CudaEvent::new()?);
        }
        let events: [ds_cuda::CudaEvent; RESTORE_BOUNCE_BANKS] = ev_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("restore bounce events length mismatch"))?;
        Ok(Self {
            bank_bytes,
            extra_banks,
            events,
        })
    }
}

fn restore_bounce_ring_slot(
    rank: usize,
) -> Option<&'static parking_lot::Mutex<Option<RestoreBounceRing>>> {
    static RINGS: std::sync::OnceLock<
        [parking_lot::Mutex<Option<RestoreBounceRing>>; MAX_DP_RANKS],
    > = std::sync::OnceLock::new();
    RINGS
        .get_or_init(|| std::array::from_fn(|_| parking_lot::Mutex::new(None)))
        .get(rank)
}

/// Records one snapshot already restored onto GDDR7 during the current batch so subsequent
/// slots matching the same snapshot can copy via async GDDR7 D2D instead of re-staging.
#[derive(Clone, Copy)]
struct RestoredSnapSlot {
    snap_idx: usize,
    gpu_slot: usize,
    flags: u8,
}

/// Per-batch state hoisting redundant per-sequence `stream.sync()` calls into a single
/// end-of-batch sync (plus per-bank event syncs only when >4 distinct snapshots wrap).
struct BatchRestoreCtx<'a> {
    ring_slot: Option<&'a mut Option<RestoreBounceRing>>,
    ring_alloc_failed: bool,
    next_bank: usize,
    bank_in_flight: [bool; RESTORE_BOUNCE_BANKS],
    bank_has_event: [bool; RESTORE_BOUNCE_BANKS],
    stream_dirty: bool,
    restored_snaps: Vec<RestoredSnapSlot>,
}

impl BatchRestoreCtx<'_> {
    #[inline]
    fn reset_after_sync(&mut self) {
        self.stream_dirty = false;
        self.bank_in_flight = [false; RESTORE_BOUNCE_BANKS];
        self.bank_has_event = [false; RESTORE_BOUNCE_BANKS];
        self.next_bank = 0;
    }

    fn ensure_ring_ready(&mut self, need_bytes: usize) -> bool {
        if self.ring_alloc_failed {
            return false;
        }
        let Some(slot) = self.ring_slot.as_deref_mut() else {
            return false;
        };
        let needs_alloc = slot.as_ref().is_none_or(|r| r.bank_bytes < need_bytes);
        if needs_alloc {
            if self.bank_in_flight[1..].iter().any(|&f| f) {
                return false;
            }
            match RestoreBounceRing::alloc(need_bytes) {
                Ok(ring) => *slot = Some(ring),
                Err(_) => {
                    self.ring_alloc_failed = true;
                    return false;
                }
            }
        }
        slot.is_some()
    }
}

/// Copies `n_tokens` chronological MXFP8 window-KV rows `[old_start .. old_start + n_tokens)`
/// out of a `[n_layers, WINDOW_RING_CAP, WIN_KV_BYTES]` ring buffer into a contiguous
/// `[n_layers, n_tokens, WIN_KV_BYTES]` host buffer.
fn copy_ring_tail_chronological(
    ring_src: &[u8],
    n_layers: usize,
    old_start: usize,
    n_tokens: usize,
) -> Vec<u8> {
    let ring_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
    let dst_layer_bytes = n_tokens * WIN_KV_BYTES;
    let ring0 = old_start % WINDOW_RING_CAP;
    let n1 = (WINDOW_RING_CAP - ring0).min(n_tokens);
    let b1 = n1 * WIN_KV_BYTES;
    let b2 = (n_tokens - n1) * WIN_KV_BYTES;
    let r0_off = ring0 * WIN_KV_BYTES;
    let mut out = vec![0u8; n_layers * dst_layer_bytes];
    for lid in 0..n_layers {
        let src_base = lid * ring_bytes;
        let dst_base = lid * dst_layer_bytes;
        out[dst_base..dst_base + b1]
            .copy_from_slice(&ring_src[src_base + r0_off..src_base + r0_off + b1]);
        if b2 > 0 {
            out[dst_base + b1..dst_base + b1 + b2]
                .copy_from_slice(&ring_src[src_base..src_base + b2]);
        }
    }
    out
}

/// Eagerly extracts the chronological sliding-window KV tail `[old_suffix_end - n .. old_suffix_end)`
/// from a resident `PrefixSnapshot` before any eviction loop can touch `self.prefix_cache`.
fn extract_cacheslide_window_tail(
    snap: &PrefixSnapshot,
    old_seam_end: usize,
    old_suffix_end: usize,
    n_layers: usize,
    num_mtp_layers: usize,
) -> (super::cacheslide::CacheSlideWindowTail, usize) {
    let slen = snap.prefix_tokens.len();
    let ring_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
    let ring_start = slen.saturating_sub(WINDOW_RING_CAP);
    if old_suffix_end.saturating_sub(PREFIX_WIN_BLOCK) >= ring_start
        && snap.window_kv.len() == n_layers * ring_bytes
    {
        let tail_n = old_suffix_end
            .saturating_sub(ring_start)
            .min(WINDOW_RING_CAP)
            .min(old_suffix_end.saturating_sub(old_seam_end));
        let old_start = old_suffix_end - tail_n;
        let win_buf = copy_ring_tail_chronological(&snap.window_kv, n_layers, old_start, tail_n);
        let mtp_expected = num_mtp_layers * ring_bytes;
        let (mtp_window_kv, dspark_seeded_len) = if num_mtp_layers > 0
            && let Some(ref src_mtp) = snap.mtp_window_kv
            && src_mtp.len() == mtp_expected
        {
            (
                Some(copy_ring_tail_chronological(
                    src_mtp,
                    num_mtp_layers,
                    old_start,
                    tail_n,
                )),
                tail_n,
            )
        } else {
            (None, 0)
        };
        return (
            super::cacheslide::CacheSlideWindowTail::FullTailRing {
                n_tokens: tail_n,
                window_kv: win_buf,
                mtp_window_kv,
            },
            dspark_seeded_len,
        );
    }

    let enc_layers = n_layers.min(ENC_SWA_LAYERS);
    let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
    let blk_cov = snap.window_blocks.len() * PREFIX_WIN_BLOCK;
    if old_suffix_end >= PREFIX_WIN_BLOCK && old_suffix_end <= blk_cov {
        let tail_n = PREFIX_WIN_BLOCK;
        let dst_layer_bytes = tail_n * WIN_KV_BYTES;
        let mut win_buf = vec![0u8; enc_layers * dst_layer_bytes];
        let mut mtp_ok = num_mtp_layers > 0;
        let mut mtp_buf_opt =
            (num_mtp_layers > 0).then(|| vec![0u8; num_mtp_layers * dst_layer_bytes]);
        let mut cur_p = old_suffix_end - tail_n;
        let mut dst_tok = 0usize;
        while cur_p < old_suffix_end {
            let b_idx = cur_p / PREFIX_WIN_BLOCK;
            let b_end = ((b_idx + 1) * PREFIX_WIN_BLOCK).min(old_suffix_end);
            let n_tok = b_end - cur_p;
            let src_tok_off = cur_p % PREFIX_WIN_BLOCK;
            let copy_bytes = n_tok * WIN_KV_BYTES;
            let blk = &snap.window_blocks[b_idx];
            for lid in 0..enc_layers {
                let src_off = lid * blk_bytes + src_tok_off * WIN_KV_BYTES;
                let dst_off = lid * dst_layer_bytes + dst_tok * WIN_KV_BYTES;
                win_buf[dst_off..dst_off + copy_bytes]
                    .copy_from_slice(&blk.window_kv[src_off..src_off + copy_bytes]);
            }
            if mtp_ok {
                if let (Some(out_mtp), Some(src_mtp)) =
                    (mtp_buf_opt.as_mut(), blk.mtp_window_kv.as_ref())
                {
                    for m_lid in 0..num_mtp_layers {
                        let src_off = m_lid * blk_bytes + src_tok_off * WIN_KV_BYTES;
                        let dst_off = m_lid * dst_layer_bytes + dst_tok * WIN_KV_BYTES;
                        out_mtp[dst_off..dst_off + copy_bytes]
                            .copy_from_slice(&src_mtp[src_off..src_off + copy_bytes]);
                    }
                } else {
                    mtp_ok = false;
                    mtp_buf_opt = None;
                }
            }
            cur_p = b_end;
            dst_tok += n_tok;
        }
        return (
            super::cacheslide::CacheSlideWindowTail::EncoderBlocks {
                n_tokens: tail_n,
                window_kv: win_buf,
                mtp_window_kv: mtp_buf_opt,
            },
            if mtp_ok { tail_n } else { 0 },
        );
    }

    (
        super::cacheslide::CacheSlideWindowTail::BoundedReplayOnly,
        0,
    )
}

/// Uploads a chronologically packed `[n_layers, n_tokens, WIN_KV_BYTES]` host buffer into
/// `dst`'s per-layer/per-slot `WINDOW_RING_CAP` ring at positions `[start_pos .. start_pos + n_tokens)`.
///
/// Caller must keep `src` alive until the stream finishes synchronizing.
fn upload_cacheslide_window_ring_h2d(
    dst: &mut ds_cuda::DeviceBuf<u8>,
    src: &[u8],
    dims: (usize, usize, usize),
    span: (usize, usize),
    stream: ffi::DsStream,
    label: &'static str,
) -> Result<()> {
    let (n_layers, max_b, seq_slot) = dims;
    let (start_pos, n_tokens) = span;
    if n_layers == 0 || n_tokens == 0 {
        return Ok(());
    }
    let win_ring_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
    let src_layer_bytes = n_tokens * WIN_KV_BYTES;
    anyhow::ensure!(
        seq_slot < max_b
            && n_tokens <= WINDOW_RING_CAP
            && dst.len() >= n_layers * max_b * win_ring_bytes
            && src.len() >= n_layers * src_layer_bytes,
        "{label}: invalid ring upload dimensions (layers={n_layers}, max_b={max_b}, slot={seq_slot}, n_tokens={n_tokens})"
    );
    let ring0 = start_pos % WINDOW_RING_CAP;
    let n1 = (WINDOW_RING_CAP - ring0).min(n_tokens);
    let b1 = n1 * WIN_KV_BYTES;
    let b2 = (n_tokens - n1) * WIN_KV_BYTES;
    let r0_off = ring0 * WIN_KV_BYTES;
    for lid in 0..n_layers {
        let dst_slot_base = (lid * max_b + seq_slot) * win_ring_bytes;
        let src_base = lid * src_layer_bytes;
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "device and host byte offsets are computed in-place for one stream-ordered H2D copy"
            )]
            // SAFETY: bounds checked by `ensure!` above; `dst` and `src` cover `[0..b1)` cleanly.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    dst.as_mut_ptr().add(dst_slot_base + r0_off).cast(),
                    src.as_ptr().add(src_base).cast(),
                    b1,
                    stream,
                )
            },
            label,
        )?;
        if b2 > 0 {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "device and host byte offsets are computed in-place for one stream-ordered H2D copy"
                )]
                // SAFETY: wrapped ring span `[0..b2)` is strictly within `dst_slot_base + win_ring_bytes`
                // and `src_base + b1 + b2 <= src.len()`.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        dst.as_mut_ptr().add(dst_slot_base).cast(),
                        src.as_ptr().add(src_base + b1).cast(),
                        b2,
                        stream,
                    )
                },
                label,
            )?;
        }
    }
    Ok(())
}

impl Gb300ModelRunner {
    /// Reports whether this runner carries `DSpark-5` speculative-decoding weights.
    /// Captures boot-time placement, accelerator, and HBM/NUMA diagnostics for this runner.
    #[must_use]
    pub fn boot_diagnostics(&self, engine_mode: &str) -> crate::metrics::BootDiagnostics {
        let total_routed = self.layers.len() * ds41::N_ROUTED_EXPERTS;
        let uva_experts = (self.loaded_uva_experts * self.ep_size).min(total_routed);
        let hbm_experts = total_routed.saturating_sub(uva_experts);
        let hbm_experts_target = super::HBM_HOT_EXPERTS_TARGET;
        let (dspark_enabled, dspark_hbm_experts, dspark_total_experts, dspark_confidence_head) =
            match self.dspark.as_ref() {
                Some(ds) => {
                    let total_ds = ds.total_experts_per_layer;
                    let hbm_ds = (ds.hbm_experts_per_layer * self.ep_size).min(total_ds);
                    (true, hbm_ds, total_ds, ds.confidence_weight.is_some())
                }
                None => (false, 0, ds41::DSPARK_N_ROUTED_EXPERTS, false),
            };
        let prefill_max_m = self.prefill_scratch.as_ref().map_or(16, |p| p.max_m);
        let (hbm_free_after_load_bytes, hbm_total_bytes) =
            self.device.mem_info().map_or((0, 0), |(f, t)| {
                (
                    u64::try_from(f).unwrap_or(u64::MAX),
                    u64::try_from(t).unwrap_or(u64::MAX),
                )
            });
        let prefill_max_m_target = std::env::var("SAGE_PREFILL_MAX_M")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&m| m >= 512)
            .map_or_else(
                || {
                    if hbm_total_bytes > 0 && hbm_total_bytes < 110 * 1024 * 1024 * 1024 {
                        4096
                    } else {
                        super::PREFILL_MAX_M
                    }
                },
                |m| m.min(super::PREFILL_MAX_M),
            );
        let node1_cpu_spill_after_load_bytes =
            ds_cuda::read_numa_node_meminfo(1).map_or(0, |n| n.cpu_spill_bytes());
        crate::metrics::BootDiagnostics {
            engine_mode: engine_mode.to_string(),
            hbm_experts,
            hbm_experts_target,
            uva_experts,
            dspark_enabled,
            dspark_hbm_experts,
            dspark_total_experts,
            dspark_confidence_head,
            prefill_max_m,
            prefill_max_m_target,
            vision_enabled: self.vision.is_some(),
            grammar_compiler_enabled: false,
            hbm_free_after_load_bytes,
            hbm_total_bytes,
            node1_cpu_spill_after_load_bytes,
        }
    }

    /// Returns whether the native `DSpark-5` MTP draft engine is loaded and enabled.
    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    /// Returns whether the most recent speculative decode step used zero-GPU-cost CPU PLD.
    #[inline]
    #[must_use]
    pub const fn last_step_used_pld(&self) -> bool {
        matches!(self.last_decode_drafter, super::LastDecodeDrafter::CpuPld)
    }

    /// Returns the GPU runner's allocated decode/verify batch capacity (`>= 16` on `Gb300Full`).
    #[must_use]
    pub fn scratch_max_batch(&self) -> usize {
        if self.dp_attn_enabled {
            self.dp_scratch
                .as_ref()
                .map_or(self.scratch.max_batch, |d| d.max_global_b)
        } else {
            self.scratch.max_batch
        }
    }

    /// Returns per-GPU local batch token capacity (`scratch.max_batch`).
    #[inline]
    #[must_use]
    pub const fn local_max_batch(&self) -> usize {
        self.scratch.max_batch
    }

    /// Returns DP-Attention world size (`ep_size` when DP=N is enabled, else `1`).
    #[inline]
    #[must_use]
    pub const fn dp_world_size(&self) -> usize {
        if self.dp_attn_enabled {
            self.ep_size
        } else {
            1
        }
    }

    /// Queries all DP-Attention ranks' live L1 GDDR7 prefix caches in `< 5 us` (lock-free/RwLock,
    /// zero worker IPC), returning `[matched_tokens; 16]` per rank.
    #[inline]
    #[must_use]
    pub fn query_dp_l1_owners(&self, tokens: &[u32], salt: Option<&str>) -> [usize; 16] {
        self.dp_l1_index
            .as_ref()
            .map_or([0; 16], |idx| idx.query_owners(tokens, salt))
    }

    /// Returns per-rank `(free_kv_pages, total_kv_pages)` across all DP-Attention GPUs.
    #[inline]
    #[must_use]
    pub fn dp_rank_free_kv_pages(&self) -> ([usize; 16], [usize; 16]) {
        self.dp_l1_index
            .as_deref()
            .map_or(([0; 16], [0; 16]), DpL1PrefixIndex::snapshot_free_pages)
    }

    /// Publishes this rank's minimum free paged-KV headroom into `dp_l1_index`.
    #[inline]
    pub(super) fn publish_dp_free_kv_pages(&self) {
        if let Some(ref idx) = self.dp_l1_index
            && !self.scratch.paged_kv.is_empty()
        {
            let free = self
                .scratch
                .paged_kv
                .iter()
                .map(|p| p.core.free_pages())
                .min()
                .unwrap_or(0);
            let total = self
                .scratch
                .paged_kv
                .iter()
                .map(|p| p.core.num_phys_pages)
                .min()
                .unwrap_or(0);
            idx.update_free_pages(self.ep_rank, free, total);
        }
    }

    /// Save a complete, bit-exact KV + `DSpark` + Engram snapshot for `prefix_tokens` into Grace UVA LRU cache.
    #[inline]
    pub fn prefix_cache_len(&self) -> usize {
        self.prefix_cache.len() + usize::from(self.pending_prefix_save.is_some())
    }

    /// Reports whether an asynchronous `save_prefix_snapshot` D2H bounce is currently in flight.
    #[inline]
    #[must_use]
    pub const fn has_pending_prefix_save(&self) -> bool {
        self.pending_prefix_save.is_some()
    }

    /// Inserts a GPU-side `ev_prefix_d2h_done.wait_on(&self.stream)` (zero CPU sync stall!) when
    /// `self.stream` is about to overwrite `seq_slot`'s `window_kv` / `mtp_window_kv` /
    /// `comp_{kv,sc}_state` while `self.swap_stream` is still reading that slot for an async
    /// `save_prefix_snapshot`.
    #[inline]
    pub(super) fn wait_pending_prefix_save_for_slot(&mut self, seq_slot: usize) -> Result<()> {
        if let Some(ref mut pending) = self.pending_prefix_save
            && pending.seq_slot == seq_slot
            && !pending.stream_waited
        {
            self.ev_prefix_d2h_done.wait_on(&self.stream)?;
            pending.stream_waited = true;
        }
        Ok(())
    }

    /// Multi-slot variant of [`Self::wait_pending_prefix_save_for_slot`] for batched decode steps.
    #[inline]
    pub(super) fn wait_pending_prefix_save_for_slots(&mut self, seq_slots: &[i32]) -> Result<()> {
        if let Some(ref mut pending) = self.pending_prefix_save
            && !pending.stream_waited
            && seq_slots
                .iter()
                .any(|&s| usize::try_from(s).ok() == Some(pending.seq_slot))
        {
            self.ev_prefix_d2h_done.wait_on(&self.stream)?;
            pending.stream_waited = true;
        }
        Ok(())
    }

    /// Non-blocking poll: finalizes an in-flight async `save_prefix_snapshot` into
    /// `self.prefix_cache` iff its `swap_stream` D2H event has already completed.
    ///
    /// # Errors
    ///
    /// Propagates CUDA event query or finalization errors.
    pub fn poll_pending_prefix_save(&mut self) -> Result<bool> {
        if self.pending_prefix_save.is_none() {
            return Ok(false);
        }
        if !self.ev_prefix_d2h_done.is_complete()? {
            return Ok(false);
        }
        self.flush_pending_prefix_save()
    }

    /// Releases retained snapshot page IDs across all 4 `paged_kv` sources on this rank,
    /// and on all worker ranks when operating in non-DP `EP=N` lockstep mode.
    fn release_kv_pages_all_ranks(&mut self, kv_pages: &[Vec<u32>; 4]) {
        self.release_kv_pages(kv_pages);
        if !self.dp_attn_enabled
            && let Some(ref mut pool) = self.ep_pool
        {
            let _ = pool.run_sync(|_| super::ep_mesh::EpCommand::KvReleaseSnapshotPages {
                kv_pages: kv_pages.clone(),
            });
        }
    }

    /// Releases retained snapshot page IDs across all 4 `paged_kv` sources.
    #[inline]
    fn release_kv_pages(&mut self, kv_pages: &[Vec<u32>; 4]) {
        for (src, pages) in kv_pages.iter().enumerate() {
            if let Some(pkv) = self.scratch.paged_kv.get_mut(src) {
                pkv.release_snapshot_pages(pages);
            }
        }
    }

    /// Synchronously finalizes any in-flight async `save_prefix_snapshot`: waits for
    /// `ev_prefix_d2h_done`, unpacks `prefix_bounce_u8` into Grace RAM, and inserts the
    /// `PrefixSnapshot` into `self.prefix_cache`.
    ///
    /// Must run before `restore_prefix_snapshot` (preserving `PrefixCacheThinking.tla`
    /// `NeverMissPriorPromptOnNextTurn`), before a second `save_prefix_snapshot`, and before
    /// `reset_slot_prefix_blocks` / `release_idle_slot_kv_if_held` for the pending slot.
    ///
    /// # Errors
    ///
    /// Propagates CUDA sync or bounce-unpack errors while releasing retained `paged_kv` pages.
    ///
    /// # Panics
    ///
    /// Panics if `prefix_bounce_u8` was not allocated for this runner while a save is pending.
    pub fn flush_pending_prefix_save(&mut self) -> Result<bool> {
        let Some(p) = self.pending_prefix_save.take() else {
            return Ok(false);
        };
        let _flight = FlightGuard::enter(
            self.metrics.as_ref(),
            FlightPhase::PrefixSave,
            p.prefix_tokens.len(),
        );
        let unpacked = (|| -> Result<UnpackedPrefixBounce> {
            self.ev_prefix_d2h_done.sync()?;
            self.flush_pending_win_blocks()?;
            let bounce_sl = self
                .prefix_bounce_u8
                .as_ref()
                .expect("prefix_bounce_u8 allocated for full runner")
                .as_slice();
            unpack_prefix_bounce_snapshot(
                bounce_sl,
                p.win_total,
                p.mtp_total,
                p.has_mtp.then_some(p.mtp_total),
                p.st_elems,
            )
        })();
        let UnpackedPrefixBounce {
            window_kv,
            mtp_window_kv,
            comp_kv_state,
            comp_sc_state,
        } = match unpacked {
            Ok(v) => v,
            Err(err) => {
                self.release_kv_pages_all_ranks(&p.kv_pages);
                return Err(err);
            }
        };
        let window_blocks: Vec<Arc<WindowBlock>> =
            self.slot_win_blocks.get(p.seq_slot).map_or_default(|v| {
                if v.len() >= p.want_blocks {
                    v[..p.want_blocks].to_vec()
                } else {
                    v.clone()
                }
            });
        let approx_bytes = window_blocks.iter().fold(p.base_approx_bytes, |acc, blk| {
            acc.saturating_add(blk.approx_bytes)
        });
        self.prefix_cache_clock += 1;
        while !self.prefix_cache.is_empty()
            && (self.prefix_cache.len() >= MAX_PREFIX_SNAPSHOTS
                || self
                    .prefix_cache
                    .iter()
                    .map(|sn| sn.approx_bytes)
                    .sum::<usize>()
                    .saturating_add(approx_bytes)
                    > MAX_PREFIX_SNAPSHOT_BYTES)
        {
            if !self.evict_one_prefix_snapshot() {
                break;
            }
        }
        if approx_bytes <= MAX_PREFIX_SNAPSHOT_BYTES {
            // Asynchronous non-blocking L3 Gen-5 NVMe `kvpark` + shared DDR5 L2 persistence for long
            // pristine (`shift_generation == 0`) text prefixes (>= 256 tokens).
            if (self.ep_rank == 0 || self.dp_attn_enabled)
                && p.shift_generation == 0
                && p.prefix_tokens.len() >= 256
                && p.prefix_images.is_empty()
                && self
                    .kvpark_l3
                    .as_ref()
                    .is_some_and(|l3| !l3.contains(&p.prefix_tokens, p.cache_salt.as_deref()))
            {
                let mut comp_lens = [0usize; 4];
                let mut kv_page_data: [(Vec<u8>, Vec<u8>); 4] =
                    std::array::from_fn(|_| (Vec::new(), Vec::new()));
                let mut export_ok = true;
                for src in 0..self.scratch.paged_kv.len().min(4) {
                    let ratio = if src < 3 { 2 } else { 1 };
                    let clen =
                        (p.prefix_tokens.len() / ratio).min(self.scratch.compress_max_lens[src]);
                    comp_lens[src] = clen;
                    if clen > 0 {
                        match self.scratch.paged_kv[src]
                            .export_pages_d2h(&p.kv_pages[src], &self.swap_stream)
                        {
                            Ok(pair) => kv_page_data[src] = pair,
                            Err(_) => {
                                export_ok = false;
                                break;
                            }
                        }
                    }
                }
                if export_ok && let Some(ref l3) = self.kvpark_l3 {
                    l3.enqueue_save(super::kvpark_l3::KvParkPayload {
                        prefix_tokens: p.prefix_tokens.clone(),
                        cache_salt: p.cache_salt.clone(),
                        engram_hist: p.engram_hist,
                        window_kv: window_kv.clone(),
                        mtp_window_kv: mtp_window_kv.clone(),
                        comp_kv_state: comp_kv_state.clone(),
                        comp_sc_state: comp_sc_state.clone(),
                        comp_lens,
                        kv_page_data,
                    });
                }
            }
            if let Some(ref idx) = self.dp_l1_index {
                idx.register(
                    self.ep_rank,
                    self.prefix_cache.len(),
                    &p.prefix_tokens,
                    p.cache_salt.as_deref(),
                );
            }
            self.prefix_cache.push(PrefixSnapshot {
                prefix_tokens: p.prefix_tokens,
                prefix_images: p.prefix_images,
                engram_hist: p.engram_hist,
                window_kv,
                mtp_window_kv,
                window_blocks,
                kv_pages: p.kv_pages,
                comp_kv_state,
                comp_sc_state,
                approx_bytes,
                last_used: self.prefix_cache_clock,
                hit_count: 0,
                kind: p.kind,
                cache_salt: p.cache_salt,
                shift_generation: p.shift_generation,
            });
        } else {
            self.release_kv_pages_all_ranks(&p.kv_pages);
        }
        Ok(true)
    }

    /// Total 128-token `WindowBlock`s already captured or queued in bounce DMA for `seq_slot`.
    #[inline]
    pub(super) fn slot_total_win_blocks(&self, seq_slot: usize) -> usize {
        let committed = self
            .slot_win_blocks
            .get(seq_slot)
            .map_or(0, std::vec::Vec::len);
        let pending = self
            .win_bounce
            .as_ref()
            .map_or(0, |p| p.count_pending_for_slot(seq_slot));
        committed + pending
    }

    /// Drain all in-flight pinned bounce banks into plain Grace RAM `WindowBlock`s in strict order.
    pub(super) fn flush_pending_win_blocks(&mut self) -> Result<()> {
        if let Some(ref mut pool) = self.win_bounce {
            pool.drain_all(&mut self.slot_win_blocks)?;
        }
        Ok(())
    }

    /// Evicts one lowest-value `PrefixSnapshot` according to `select_prefix_eviction_victim`,
    /// recycling its `WindowBlock`s and releasing all of its refcounted physical KV pages.
    pub(super) fn evict_one_prefix_snapshot(&mut self) -> bool {
        if self.prefix_cache.is_empty() {
            return false;
        }
        let views: Vec<_> = self.prefix_cache.iter().map(PrefixSnapshot::view).collect();
        let ancestors = crate::prefix_policy::compute_shorter_ancestors(&views);
        let metas: Vec<crate::prefix_policy::SnapshotMeta> = self
            .prefix_cache
            .iter()
            .zip(ancestors)
            .map(|(sn, anc)| crate::prefix_policy::SnapshotMeta {
                len: sn.prefix_tokens.len(),
                approx_bytes: sn.approx_bytes,
                hit_count: sn.hit_count,
                last_used: sn.last_used,
                kind: sn.kind,
                shorter_ancestor_len: anc,
            })
            .collect();
        let Some(victim_idx) = crate::prefix_policy::select_prefix_eviction_victim(&metas) else {
            return false;
        };
        let evicted = self.prefix_cache.swap_remove(victim_idx);
        if let Some(ref idx) = self.dp_l1_index {
            idx.unregister(self.ep_rank, victim_idx, self.prefix_cache.len());
        }
        if let Some(ref mut pool) = self.win_bounce {
            pool.recycle_blocks(evicted.window_blocks);
        }
        for (src, pages) in evicted.kv_pages.iter().enumerate() {
            if let Some(pkv) = self.scratch.paged_kv.get_mut(src) {
                pkv.release_snapshot_pages(pages);
            }
        }
        if !self.dp_attn_enabled
            && let Some(ref mut pool) = self.ep_pool
        {
            let pages_clone = evicted.kv_pages;
            let _ = pool.run_sync(|_| super::ep_mesh::EpCommand::KvReleaseSnapshotPages {
                kv_pages: pages_clone.clone(),
            });
        }
        self.publish_dp_free_kv_pages();
        true
    }

    /// Ensures every logical KV page written by `(pos_ids[i], seq_slots[i])` is mapped and
    /// exclusively owned (`refcount == 1`), performing single-page fork-on-write (`<= 89 KiB`)
    /// when appending into a partially filled shared page. Evicts cached snapshots if the pool
    /// runs out of free pages.
    pub(super) fn ensure_kv_pages_writable_batch(
        &mut self,
        pos_ids: &[i32],
        seq_slots: &[i32],
    ) -> Result<()> {
        self.wait_pending_prefix_save_for_slots(seq_slots)?;
        if self.scratch.paged_kv.is_empty() {
            return Ok(());
        }
        if self.dp_attn_enabled && self.ep_rank == 0 {
            let ep_n = self.ep_size;
            let mut per_rank_pos: Vec<Vec<i32>> = (0..ep_n).map(|_| Vec::new()).collect();
            let mut per_rank_slots: Vec<Vec<i32>> = (0..ep_n).map(|_| Vec::new()).collect();
            for (&pos_i, &slot_i) in pos_ids.iter().zip(seq_slots.iter()) {
                if pos_i < 0 || slot_i < 0 {
                    continue;
                }
                let gslot = usize::try_from(slot_i).expect("checked non-negative");
                let (owner, lslot) = self.dp_slot_owner(gslot);
                per_rank_pos[owner].push(pos_i);
                per_rank_slots[owner].push(count_i32(lslot));
            }
            let mut dispatched = [false; 16];
            if let Some(ref mut pool) = self.ep_pool {
                for r in 1..ep_n {
                    if !per_rank_pos[r].is_empty() {
                        dispatched[r] = true;
                        pool.dispatch_one(
                            r - 1,
                            super::ep_mesh::EpCommand::KvEnsureWritableBatch {
                                pos_ids: std::mem::take(&mut per_rank_pos[r]),
                                seq_slots: std::mem::take(&mut per_rank_slots[r]),
                            },
                        );
                    }
                }
            }
            let mut result =
                self.ensure_local_kv_pages_writable_batch(&per_rank_pos[0], &per_rank_slots[0]);
            // Join every dispatched worker even if a local or earlier worker copy failed.
            if let Some(ref pool) = self.ep_pool {
                for r in 1..ep_n {
                    if dispatched[r] {
                        result = result.and(pool.wait_one(r - 1));
                    }
                }
            }
            return result;
        }
        self.ensure_local_kv_pages_writable_batch(pos_ids, seq_slots)?;
        if let Some(ref mut pool) = self.ep_pool {
            let pos_vec = pos_ids.to_vec();
            let slot_vec = seq_slots.to_vec();
            pool.run_sync(|_| super::ep_mesh::EpCommand::KvEnsureWritableBatch {
                pos_ids: pos_vec.clone(),
                seq_slots: slot_vec.clone(),
            })?;
        }
        Ok(())
    }

    /// Ensures writable KV pages on THIS rank's local slot indices (`local_slots`) without
    /// remapping through `dp_slot_owner` or dispatching to `ep_pool`.
    pub(super) fn ensure_local_kv_pages_writable_batch(
        &mut self,
        pos_ids: &[i32],
        local_slots: &[i32],
    ) -> Result<()> {
        if self.scratch.paged_kv.is_empty() {
            return Ok(());
        }
        for (&pos_i, &slot_i) in pos_ids.iter().zip(local_slots.iter()) {
            if pos_i < 0 || slot_i < 0 {
                continue;
            }
            let pos = usize::try_from(pos_i).expect("checked non-negative");
            let slot = usize::try_from(slot_i).expect("checked non-negative");
            for src in 0..self.scratch.paged_kv.len() {
                let ratio = if src < 3 { 2 } else { 1 };
                if !(pos + 1).is_multiple_of(ratio) {
                    continue;
                }
                let comp_slot = pos / ratio;
                if comp_slot >= self.scratch.compress_max_lens[src] {
                    continue;
                }
                let lp = comp_slot >> KV_PAGE_SHIFT;
                let copy_entries = if (comp_slot & KV_PAGE_MASK) == 0 {
                    0
                } else {
                    KV_PAGE_SIZE
                };
                while !self.scratch.paged_kv[src].ensure_writable_page(
                    slot,
                    lp,
                    copy_entries,
                    &self.stream,
                )? {
                    if !self.evict_one_prefix_snapshot() {
                        anyhow::bail!(
                            "paged KV pool exhausted for src={src} slot={slot} logical_page={lp}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Ensures every logical KV page written by `seq_slot` across token positions
    /// `[start_pos .. end_pos)` is mapped and exclusively owned (`refcount == 1`).
    pub(super) fn ensure_kv_pages_writable_range(
        &mut self,
        seq_slot: usize,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<()> {
        self.wait_pending_prefix_save_for_slot(seq_slot)?;
        if self.scratch.paged_kv.is_empty() || start_pos >= end_pos {
            return Ok(());
        }
        if self.dp_attn_enabled && self.ep_rank == 0 {
            let (owner, local_slot) = self.dp_slot_owner(seq_slot);
            if owner > 0 {
                if let Some(ref mut pool) = self.ep_pool {
                    pool.run_one_sync(
                        owner - 1,
                        super::ep_mesh::EpCommand::KvEnsureWritableRange {
                            seq_slot: local_slot,
                            start_pos,
                            end_pos,
                        },
                    )?;
                }
                return Ok(());
            }
            let seq_slot = local_slot;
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
                        seq_slot,
                        lp,
                        copy_entries,
                        &self.stream,
                    )? {
                        if !self.evict_one_prefix_snapshot() {
                            anyhow::bail!(
                                "paged KV pool exhausted for src={src} slot={seq_slot} logical_page={lp}"
                            );
                        }
                    }
                }
            }
            return Ok(());
        }
        for src in 0..self.scratch.paged_kv.len() {
            let ratio = if src < 3 { 2 } else { 1 };
            let max_clen = self.scratch.compress_max_lens[src];
            // Token `p` writes `comp_slot = p / ratio` iff `(p + 1) % ratio == 0`.
            // First written comp_slot for `p >= start_pos` is `start_pos / ratio`;
            // exclusive end comp_slot for `p < end_pos` is `end_pos / ratio`.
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
                    seq_slot,
                    lp,
                    copy_entries,
                    &self.stream,
                )? {
                    if !self.evict_one_prefix_snapshot() {
                        anyhow::bail!(
                            "paged KV pool exhausted for src={src} slot={seq_slot} logical_page={lp}"
                        );
                    }
                }
            }
        }
        if let Some(ref mut pool) = self.ep_pool {
            pool.run_sync(|_| super::ep_mesh::EpCommand::KvEnsureWritableRange {
                seq_slot,
                start_pos,
                end_pos,
            })?;
        }
        Ok(())
    }

    /// Releases all paged KV physical blocks and window history for an idle `seq_slot` if held.
    /// O(1) no-op when `seq_slot` is already clean.
    #[inline]
    pub fn release_idle_slot_kv_if_held(&mut self, seq_slot: usize) {
        if self.dp_attn_enabled && self.ep_rank == 0 {
            self.release_narrow_mirror_for_slot(seq_slot);
            let (owner, _) = self.dp_slot_owner(seq_slot);
            if owner > 0 {
                self.reset_slot_prefix_blocks(seq_slot);
                return;
            }
            let (_, local_slot) = self.dp_slot_owner(seq_slot);
            let has_kv = self
                .scratch
                .paged_kv
                .iter()
                .any(|pkv| pkv.core.slot_has_pages(local_slot));
            let has_win = self
                .slot_win_blocks
                .get(local_slot)
                .is_some_and(|v| !v.is_empty());
            let has_pending = self
                .pending_prefix_save
                .as_ref()
                .is_some_and(|p| p.seq_slot == local_slot);
            if has_kv || has_win || has_pending {
                self.reset_slot_prefix_blocks(seq_slot);
            }
            return;
        }
        let has_kv = self
            .scratch
            .paged_kv
            .iter()
            .any(|pkv| pkv.core.slot_has_pages(seq_slot));
        let has_win = self
            .slot_win_blocks
            .get(seq_slot)
            .is_some_and(|v| !v.is_empty());
        let has_pending = self
            .pending_prefix_save
            .as_ref()
            .is_some_and(|p| p.seq_slot == seq_slot);
        if has_kv || has_win || has_pending {
            self.reset_slot_prefix_blocks(seq_slot);
        }
    }

    /// Sets `slot_dec_min_win_pos` on the owning DP rank before handing a YOCO encoder-only
    /// prefilled sequence to the final 40-layer tail chunk (`forward_real_prefill_large`).
    ///
    /// # Errors
    ///
    /// Propagates worker-rank dispatch errors in `DP=N` mode.
    pub fn set_slot_dec_min_win_pos(&mut self, seq_slot: usize, pos: usize) -> Result<()> {
        if self.dp_attn_enabled && self.ep_rank == 0 {
            self.release_narrow_mirror_for_slot(seq_slot);
            let (owner, local_slot) = self.dp_slot_owner(seq_slot);
            if owner > 0 {
                if let Some(ref mut pool) = self.ep_pool {
                    pool.run_one_sync(
                        owner - 1,
                        super::ep_mesh::EpCommand::DpSetSlotDecMinWinPos {
                            seq_slot: local_slot,
                            pos,
                        },
                    )?;
                }
                return Ok(());
            }
            if let Some(p) = self.slot_dec_min_win_pos.get_mut(local_slot) {
                *p = pos;
            }
            return Ok(());
        }
        if let Some(p) = self.slot_dec_min_win_pos.get_mut(seq_slot) {
            *p = pos;
        }
        Ok(())
    }

    /// Releases all physical KV pages and window blocks on THIS rank's local slot index (`local_slot`)
    /// without remapping through `dp_slot_owner`.
    #[inline]
    fn reset_local_slot_prefix_blocks(&mut self, local_slot: usize) {
        if self
            .pending_prefix_save
            .as_ref()
            .is_some_and(|p| p.seq_slot == local_slot)
        {
            let _ = self.flush_pending_prefix_save();
        }
        if !self.is_probe_mode {
            let _ = self.flush_async_prefill();
        }
        for pkv in &mut self.scratch.paged_kv {
            pkv.release_slot(local_slot);
        }
        self.publish_dp_free_kv_pages();
        if let Some(p) = self.slot_enc_min_win_pos.get_mut(local_slot) {
            *p = 0;
        }
        if let Some(p) = self.slot_dec_min_win_pos.get_mut(local_slot) {
            *p = 0;
        }
        if let Some(ref mut pool) = self.win_bounce {
            pool.discard_slot(local_slot);
            if let Some(v) = self.slot_win_blocks.get_mut(local_slot) {
                pool.recycle_blocks(v.drain(..));
            }
        } else if let Some(v) = self.slot_win_blocks.get_mut(local_slot) {
            v.clear();
        }
    }

    /// Clear per-slot incremental 128-token sliding-window history and release all paged KV
    /// physical blocks held by `seq_slot`.
    #[inline]
    pub fn reset_slot_prefix_blocks(&mut self, seq_slot: usize) {
        if self.dp_attn_enabled && self.ep_rank == 0 {
            self.release_narrow_mirror_for_slot(seq_slot);
            let (owner, local_slot) = self.dp_slot_owner(seq_slot);
            if owner > 0 {
                if let Some(ref mut pool) = self.ep_pool {
                    let _ = pool.run_one_sync(
                        owner - 1,
                        super::ep_mesh::EpCommand::KvReleaseSlot {
                            seq_slot: local_slot,
                        },
                    );
                }
                return;
            }
            self.reset_local_slot_prefix_blocks(local_slot);
            return;
        }
        self.reset_local_slot_prefix_blocks(seq_slot);
        if !self.dp_attn_enabled
            && let Some(ref mut pool) = self.ep_pool
        {
            let _ = pool.run_sync(|_| super::ep_mesh::EpCommand::KvReleaseSlot { seq_slot });
        }
    }

    /// Capture one contiguous 128-token half of the 256-slot sliding-window ring buffer in Grace RAM
    /// right when prefill crosses `end_pos = 128 * m`, using the pre-allocated 2-bank pinned bounce
    /// pool (ZERO per-block `cudaHostAlloc`, ZERO `self.stream.sync()` GPU pipeline drain!).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the 2-bank bounce pool was not
    /// allocated for this runner.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    pub fn capture_prefill_window_block(
        &mut self,
        seq_slot: usize,
        end_pos: usize,
        capture_mtp: bool,
    ) -> Result<()> {
        if self.is_probe_mode || end_pos == 0 || !end_pos.is_multiple_of(PREFIX_WIN_BLOCK) {
            return Ok(());
        }
        let seq_slot = if self.dp_attn_enabled && self.ep_rank == 0 {
            let (owner, local_slot) = self.dp_slot_owner(seq_slot);
            if owner > 0 {
                if let Some(ref mut pool) = self.ep_pool {
                    pool.run_one_sync(
                        owner - 1,
                        super::ep_mesh::EpCommand::DpCaptureWindowBlock {
                            seq_slot: local_slot,
                            end_pos,
                            capture_mtp,
                        },
                    )?;
                }
                return Ok(());
            }
            local_slot
        } else {
            seq_slot
        };
        if seq_slot >= self.slot_win_blocks.len() {
            return Ok(());
        }
        let block_idx = end_pos / PREFIX_WIN_BLOCK - 1;
        if block_idx != self.slot_total_win_blocks(seq_slot)
            || block_idx >= MAX_PREFIX_WIN_BLOCKS_PER_SNAP
        {
            return Ok(());
        }
        let Some(ref mut pool) = self.win_bounce else {
            return Ok(());
        };
        let bank_idx = pool.next_bank;
        pool.drain_bank(bank_idx, &mut self.slot_win_blocks)?;
        pool.next_bank = bank_idx ^ 1;

        let n_layers = self.layers.len().min(ENC_SWA_LAYERS);
        let max_b = self.scratch.max_batch;
        let ring_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
        let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
        // Split across ring wraparound so any `WINDOW_RING_CAP >= PREFIX_WIN_BLOCK` (e.g. 160 or 256)
        // copies the exact 128 chronological rows in 1 or 2 D2H calls without reading past `seq_slot`.
        let ring_start = (block_idx * PREFIX_WIN_BLOCK) % WINDOW_RING_CAP;
        let n1 = (WINDOW_RING_CAP - ring_start).min(PREFIX_WIN_BLOCK);
        let b1 = n1 * WIN_KV_BYTES;
        let b2 = (PREFIX_WIN_BLOCK - n1) * WIN_KV_BYTES;
        let r0_off = ring_start * WIN_KV_BYTES;
        let s = self.stream.raw();
        let win_dst = self
            .win_bounce
            .as_ref()
            .expect("win_bounce checked Some")
            .banks[bank_idx]
            .window_kv
            .as_ptr()
            .cast_mut();
        for lid in 0..n_layers {
            let slot_base = (lid * max_b + seq_slot) * ring_bytes;
            let dst_off = lid * blk_bytes;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                )]
                // SAFETY: `r0_off + b1 <= ring_bytes` and `dst_off + b1 <= win_dst.len()`.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        win_dst.add(dst_off).cast(),
                        self.scratch
                            .window_kv
                            .as_ptr()
                            .add(slot_base + r0_off)
                            .cast(),
                        b1,
                        s,
                    )
                },
                "prefix_blk_save_win_kv",
            )?;
            if b2 > 0 {
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: wrapped tail `[0..b2)` stays strictly inside `seq_slot`'s ring.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            win_dst.add(dst_off + b1).cast(),
                            self.scratch.window_kv.as_ptr().add(slot_base).cast(),
                            b2,
                            s,
                        )
                    },
                    "prefix_blk_save_win_kv_wrap",
                )?;
            }
        }
        let has_mtp = capture_mtp && self.dspark.is_some();
        if has_mtp {
            let dsp = self.dspark.as_ref().expect("dspark checked Some");
            let mtp_dst = self
                .win_bounce
                .as_ref()
                .expect("win_bounce checked Some")
                .banks[bank_idx]
                .mtp_window_kv
                .as_ptr()
                .cast_mut();
            for m_lid in 0..ds41::NUM_MTP_LAYERS {
                let slot_base = (m_lid * max_b + seq_slot) * ring_bytes;
                let dst_off = m_lid * blk_bytes;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: `r0_off + b1 <= ring_bytes` and `dst_off + b1 <= mtp_dst.len()`.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            mtp_dst.add(dst_off).cast(),
                            dsp.window_kv.as_ptr().add(slot_base + r0_off).cast(),
                            b1,
                            s,
                        )
                    },
                    "prefix_blk_save_mtp_win_kv",
                )?;
                if b2 > 0 {
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                        )]
                        // SAFETY: wrapped tail `[0..b2)` stays strictly inside `seq_slot`'s ring.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2h(
                                mtp_dst.add(dst_off + b1).cast(),
                                dsp.window_kv.as_ptr().add(slot_base).cast(),
                                b2,
                                s,
                            )
                        },
                        "prefix_blk_save_mtp_win_kv_wrap",
                    )?;
                }
            }
        }
        let bank = &mut self
            .win_bounce
            .as_mut()
            .expect("win_bounce checked Some")
            .banks[bank_idx];
        bank.ready_ev.record(&self.stream)?;
        bank.dma_in_flight = true;
        bank.pending.push(PendingWinBlock {
            seq_slot,
            block_idx,
            bounce_slot: 0,
            mtp_bounce_slot: if has_mtp { Some(0) } else { None },
        });
        Ok(())
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    /// Saves a complete, bit-exact KV + `DSpark` + Engram snapshot for `prefix_tokens` into the
    /// Grace-`Uva` LRU prefix cache, with 72-core parallel copies and zero `cudaHostAlloc`.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of the bounce `D2H` copies and the stream syncronisation, and
    /// fials when the bounce buffer was not allocated for this runner.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the bounce buffer was not allocated
    /// for this runner.
    pub fn save_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        prefix: PrefixView<'_>,
        engram_hist: [i64; 3],
        save_mtp: bool,
        kind: crate::prefix_policy::PrefixSnapshotKind,
    ) -> Result<()> {
        self.save_prefix_snapshot_with_shift_gen(seq_slot, prefix, engram_hist, save_mtp, kind, 0)
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Variant of [`Self::save_prefix_snapshot`] tagging the snapshot's `CacheSlide`
    /// `shift_generation` (`0` for normal snapshots, `1` for snapshots created from a
    /// `CacheSlide`-jumped sequence so shifted KV is never re-shifted a second time).
    ///
    /// # Errors
    ///
    /// Propagates the device error of the bounce `D2H` copies and stream synchronization, and
    /// fails when the bounce buffer was not allocated for this runner.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the bounce buffer was not allocated
    /// for this runner.
    pub fn save_prefix_snapshot_with_shift_gen(
        &mut self,
        seq_slot: usize,
        prefix: PrefixView<'_>,
        engram_hist: [i64; 3],
        save_mtp: bool,
        kind: crate::prefix_policy::PrefixSnapshotKind,
        shift_generation: u8,
    ) -> Result<()> {
        let len = prefix.tokens.len();
        if len < 64 || self.is_probe_mode {
            return Ok(());
        }
        let seq_slot = if self.dp_attn_enabled && self.ep_rank == 0 {
            let (owner, local_slot) = self.dp_slot_owner(seq_slot);
            if owner > 0 {
                if let Some(ref mut pool) = self.ep_pool {
                    pool.run_one_sync(
                        owner - 1,
                        super::ep_mesh::EpCommand::DpSavePrefixSnapshot {
                            seq_slot: local_slot,
                            prefix_tokens: prefix.tokens.to_vec(),
                            prefix_images: prefix.images.to_vec(),
                            cache_salt: prefix.salt.map(str::to_owned),
                            engram_hist,
                            save_mtp,
                            kind,
                            shift_generation,
                        },
                    )?;
                }
                return Ok(());
            }
            local_slot
        } else {
            seq_slot
        };
        // Finalize any prior async save before reusing the single `prefix_bounce_u8` buffer
        // and before checking for an already-cached identical prefix.
        self.flush_pending_prefix_save()?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefixSave, len);
        if let Some(existing) = self.prefix_cache.iter_mut().find(|s| s.view() == prefix) {
            if kind == crate::prefix_policy::PrefixSnapshotKind::UserBranch {
                existing.kind = crate::prefix_policy::PrefixSnapshotKind::UserBranch;
            }
            self.prefix_cache_clock += 1;
            existing.last_used = self.prefix_cache_clock;
            return Ok(());
        }

        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let win_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
        let win_total = n_layers * win_bytes;
        let mtp_total = ds41::NUM_MTP_LAYERS * win_bytes;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let st_bytes = st_elems * 4;
        let has_mtp = save_mtp && self.dspark.is_some();

        // Compute base logical byte footprint and retain physical `paged_kv` pages synchronously
        // (pure CPU refcount increment, zero GPU sync) so any subsequent write to `seq_slot`
        // triggers fork-on-write on shared partial pages while the async D2H is in flight.
        let mut base_approx_bytes = win_total + 6 * st_bytes + std::mem::size_of_val(prefix.images);
        if has_mtp {
            base_approx_bytes += mtp_total;
        }
        let mut comp_lens = [0usize; 4];
        for (src, comp_len_slot) in comp_lens.iter_mut().enumerate() {
            let ratio = if src < 3 { 2 } else { 1 };
            let comp_len = (len / ratio).min(self.scratch.compress_max_lens[src]);
            *comp_len_slot = comp_len;
            base_approx_bytes += comp_len * (COMP_KV_BYTES + INDEX_K_BYTES);
        }
        if base_approx_bytes > MAX_PREFIX_SNAPSHOT_BYTES {
            return Ok(());
        }

        let mut kv_pages: [Vec<u32>; 4] = std::array::from_fn(|_| Vec::new());
        for (src, &comp_len) in comp_lens.iter().enumerate() {
            if comp_len > 0 {
                match self.scratch.paged_kv[src].save_snapshot_pages(seq_slot, comp_len) {
                    Ok(pages) => kv_pages[src] = pages,
                    Err(err) => {
                        for (r_src, r_pages) in kv_pages.iter().enumerate() {
                            if let Some(pkv) = self.scratch.paged_kv.get_mut(r_src) {
                                pkv.release_snapshot_pages(r_pages);
                            }
                        }
                        return Err(err);
                    }
                }
            }
        }
        if !self.dp_attn_enabled
            && let Some(ref mut pool) = self.ep_pool
            && let Err(err) = pool.run_sync(|_| super::ep_mesh::EpCommand::KvSaveSnapshotPages {
                seq_slot,
                comp_lens,
            })
        {
            self.release_kv_pages(&kv_pages);
            return Err(err);
        }

        // Order `self.swap_stream` behind `self.stream` on GPU without blocking CPU!
        let launch_res: Result<()> = (|| {
            self.ev_prefix_src_ready.record(&self.stream)?;
            self.ev_prefix_src_ready.wait_on(&self.swap_stream)?;
            let swap_s = self.swap_stream.raw();
            let bounce_ptr = self
                .prefix_bounce_u8
                .as_mut()
                .expect("prefix_bounce_u8 allocated for full runner")
                .as_mut_ptr();

            for lid in 0..n_layers {
                let src_off = (lid * max_b + seq_slot) * win_bytes;
                let dst_off = lid * win_bytes;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            bounce_ptr.add(dst_off).cast(),
                            self.scratch.window_kv.as_ptr().add(src_off).cast(),
                            win_bytes,
                            swap_s,
                        )
                    },
                    "prefix_save_win_kv",
                )?;
            }
            if has_mtp {
                let dsp = self
                    .dspark
                    .as_ref()
                    .expect("dspark loaded for the snapshot path");
                for m_lid in 0..ds41::NUM_MTP_LAYERS {
                    let src_off = (m_lid * max_b + seq_slot) * win_bytes;
                    let dst_off = win_total + m_lid * win_bytes;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2h(
                                bounce_ptr.add(dst_off).cast(),
                                dsp.window_kv.as_ptr().add(src_off).cast(),
                                win_bytes,
                                swap_s,
                            )
                        },
                        "prefix_save_mtp_win_kv",
                    )?;
                }
            }
            let st_base = win_total + mtp_total;
            for src in 0..3 {
                let st_off = seq_slot * st_elems;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            bounce_ptr.add(st_base + (2 * src) * st_bytes).cast(),
                            self.scratch.comp_kv_state[src].as_ptr().add(st_off).cast(),
                            st_bytes,
                            swap_s,
                        )
                    },
                    "prefix_save_comp_kv_st",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            bounce_ptr.add(st_base + (2 * src + 1) * st_bytes).cast(),
                            self.scratch.comp_sc_state[src].as_ptr().add(st_off).cast(),
                            st_bytes,
                            swap_s,
                        )
                    },
                    "prefix_save_comp_sc_st",
                )?;
            }
            self.ev_prefix_d2h_done.record(&self.swap_stream)?;
            Ok(())
        })();
        if let Err(err) = launch_res {
            self.release_kv_pages_all_ranks(&kv_pages);
            return Err(err);
        }

        self.pending_prefix_save = Some(PendingPrefixSave {
            seq_slot,
            prefix_tokens: prefix.tokens.to_vec(),
            prefix_images: prefix.images.to_vec(),
            engram_hist,
            has_mtp,
            cache_salt: prefix.salt.map(str::to_owned),
            kind,
            win_total,
            mtp_total,
            st_elems,
            base_approx_bytes,
            want_blocks: len / PREFIX_WIN_BLOCK,
            kv_pages,
            stream_waited: false,
            shift_generation,
        });
        Ok(())
    }

    /// Restores a batch of newly admitted sequences across all DP-Attention ranks in parallel,
    /// eliminating serial cross-GPU stalls and hoisting redundant per-sequence `stream.sync()`
    /// calls into a single end-of-batch sync per rank.
    ///
    /// # Errors
    ///
    /// Propagates device or worker-rank errors from `restore_prefix_snapshot`.
    pub fn restore_prefix_snapshots_batch(
        &mut self,
        items: &[(usize, PrefixView<'_>, usize)],
    ) -> Result<Vec<Option<(usize, [i64; 3], usize)>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if self.is_probe_mode {
            return Ok(vec![None; items.len()]);
        }
        if items.iter().all(|(_, prompt, _)| prompt.tokens.len() <= 64) {
            return Ok(vec![None; items.len()]);
        }
        if items.len() == 1 {
            let (seq_slot, prompt, current_pos) = items[0];
            return Ok(vec![self.restore_prefix_snapshot(
                seq_slot,
                prompt,
                current_pos,
            )?]);
        }
        if !self.dp_attn_enabled {
            if self.ep_pool.is_none() {
                return self.restore_prefix_snapshots_local_batch(items);
            }
            let mut out = Vec::with_capacity(items.len());
            for &(seq_slot, prompt, current_pos) in items {
                out.push(self.restore_prefix_snapshot(seq_slot, prompt, current_pos)?);
            }
            return Ok(out);
        }
        if self.ep_rank != 0 {
            return self.restore_prefix_snapshots_local_batch(items);
        }
        let mut to_release = Vec::new();
        for &(seq_slot, _, _) in items {
            if let Some(ms) = self.narrow_mirrors.release(seq_slot) {
                to_release.push(ms);
            }
        }
        if !to_release.is_empty() {
            self.release_narrow_mirrors_all_ranks(&to_release);
        }
        // Flush any Rank-0 pending prefix save once so `hot_l2` is immediately visible to all ranks.
        if !self.is_probe_mode {
            let _ = self.flush_pending_prefix_save()?;
        }
        let ep_n = self.ep_size.max(1);
        let mut per_rank_indices: Vec<Vec<usize>> = (0..ep_n).map(|_| Vec::new()).collect();
        let mut rank0_items: Vec<(usize, PrefixView<'_>, usize)> = Vec::new();
        let mut worker_reqs: Vec<Vec<super::ep_mesh::DpRestoreReq>> =
            (0..ep_n).map(|_| Vec::new()).collect();
        // Wave 34.5: Deduplicate identical `prompt.tokens` slices within a batch into a single
        // shared `Arc<[u32]>` (e.g., `128 x 71k` shared repo -> 1 allocation instead of 96 clones!).
        let mut shared_toks_by_fp: std::collections::HashMap<(usize, u64), Vec<Arc<[u32]>>> =
            std::collections::HashMap::new();
        for (idx, &(gslot, prompt, current_pos)) in items.iter().enumerate() {
            // `max_strict = tokens.len() - 1 < 64` can never match any L1/L2/L3 prefix (`lcp >= 64`).
            if prompt.tokens.len() <= 64 {
                continue;
            }
            let (owner, local_slot) = self.dp_slot_owner(gslot);
            per_rank_indices[owner].push(idx);
            if owner == 0 {
                rank0_items.push((local_slot, prompt, current_pos));
            } else {
                let toks = prompt.tokens;
                let n = toks.len();
                let mut fp = L1_FNV_OFFSET ^ u64::try_from(n).unwrap_or(u64::MAX);
                let step = (n / 16).max(1);
                let mut pos = 0usize;
                for _ in 0..16 {
                    if pos >= n {
                        break;
                    }
                    fp ^= u64::from(toks[pos]);
                    fp = fp.wrapping_mul(L1_FNV_PRIME);
                    pos = pos.saturating_add(step);
                }
                fp ^= u64::from(toks[n - 1]);
                fp = fp.wrapping_mul(L1_FNV_PRIME);
                let bucket = shared_toks_by_fp.entry((n, fp)).or_default();
                let shared_arc = if let Some(existing) = bucket.iter().find(|a| {
                    (std::ptr::eq(a.as_ptr(), toks.as_ptr()) && a.len() == n) || &***a == toks
                }) {
                    Arc::clone(existing)
                } else {
                    let created: Arc<[u32]> = Arc::from(toks);
                    bucket.push(Arc::clone(&created));
                    created
                };
                worker_reqs[owner].push(super::ep_mesh::DpRestoreReq {
                    seq_slot: local_slot,
                    prompt_tokens: shared_arc,
                    prompt_images: prompt.images.to_vec(),
                    cache_salt: prompt.salt.map(str::to_owned),
                    current_pos,
                });
            }
        }
        let mut worker_replies: Vec<
            Option<Arc<parking_lot::Mutex<Vec<Option<(usize, [i64; 3], usize)>>>>>,
        > = (0..ep_n).map(|_| None).collect();
        if let Some(ref mut pool) = self.ep_pool {
            for r in 1..ep_n {
                if !worker_reqs[r].is_empty() {
                    let reqs = std::mem::take(&mut worker_reqs[r]);
                    let replies = Arc::new(parking_lot::Mutex::new(Vec::new()));
                    worker_replies[r] = Some(Arc::clone(&replies));
                    pool.dispatch_one(
                        r - 1,
                        super::ep_mesh::EpCommand::DpRestorePrefixSnapshotsBatch { reqs, replies },
                    );
                }
            }
        }
        let mut results: Vec<Option<(usize, [i64; 3], usize)>> = vec![None; items.len()];
        let mut first_err: Option<anyhow::Error> = None;
        if !rank0_items.is_empty() {
            match self.restore_prefix_snapshots_local_batch(&rank0_items) {
                Ok(rank0_reps) => {
                    for (&idx, rep) in per_rank_indices[0].iter().zip(rank0_reps) {
                        results[idx] = rep;
                    }
                }
                Err(e) => {
                    first_err = Some(e);
                }
            }
        }
        for r in 1..ep_n {
            if let Some(replies_arc) = worker_replies[r].take() {
                if let Some(ref pool) = self.ep_pool
                    && let Err(e) = pool.wait_one(r - 1)
                    && first_err.is_none()
                {
                    first_err = Some(e);
                }
                let reps = std::mem::take(&mut *replies_arc.lock());
                for (&idx, rep) in per_rank_indices[r].iter().zip(reps.into_iter()) {
                    results[idx] = rep;
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(results)
    }

    /// Restores a batch of local slots on THIS rank with a single trailing `self.stream.sync()`,
    /// reusing GDDR7 D2D for repeated snapshots and a 4-bank pinned bounce ring for diverse ones.
    ///
    /// # Errors
    ///
    /// Propagates device or staging errors while guaranteeing all in-flight stream DMA is synced
    /// before returning.
    pub(super) fn restore_prefix_snapshots_local_batch(
        &mut self,
        items: &[(usize, PrefixView<'_>, usize)],
    ) -> Result<Vec<Option<(usize, [i64; 3], usize)>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if !self.is_probe_mode {
            // Finalize any in-flight async save ONCE before the batch so an immediate next turn or
            // coalesced peer NEVER misses the just-saved prefix (`PrefixCacheThinking.tla`
            // `NeverMissPriorPromptOnNextTurn`) and never races on `prefix_bounce_u8`.
            self.flush_pending_prefix_save()?;
            self.flush_async_prefill()?;
        }
        let ep_need_payload = !self.dp_attn_enabled && self.ep_pool.is_some();
        if items.len() == 1 || ep_need_payload {
            let mut out = Vec::with_capacity(items.len());
            for &(seq_slot, prompt, current_pos) in items {
                out.push(self.restore_prefix_snapshot_local_inner(
                    seq_slot,
                    prompt,
                    current_pos,
                    None,
                )?);
            }
            return Ok(out);
        }
        let mut ring_guard = restore_bounce_ring_slot(self.ep_rank).map(parking_lot::Mutex::lock);
        let mut bctx = BatchRestoreCtx {
            ring_slot: ring_guard.as_deref_mut(),
            ring_alloc_failed: false,
            next_bank: 0,
            bank_in_flight: [false; RESTORE_BOUNCE_BANKS],
            bank_has_event: [false; RESTORE_BOUNCE_BANKS],
            stream_dirty: false,
            restored_snaps: Vec::new(),
        };
        let mut out = Vec::with_capacity(items.len());
        let batch_res: Result<()> = (|| {
            for &(seq_slot, prompt, current_pos) in items {
                let res = self.restore_prefix_snapshot_local_inner(
                    seq_slot,
                    prompt,
                    current_pos,
                    Some(&mut bctx),
                )?;
                out.push(res);
            }
            Ok(())
        })();
        if bctx.stream_dirty {
            let sync_res = self.stream.sync();
            if batch_res.is_ok() {
                sync_res?;
            }
        }
        batch_res?;
        Ok(out)
    }

    /// Restores the longest matching prefix snapshot into `seq_slot`: the tail ring or the 128-token
    /// `Arc` block chain, the compressed `KV`/`index_k` sources, and the `DSpark` window state.
    /// Returns `(restored_len, engram_hist, dspark_seeded_len)` where `dspark_seeded_len` is the
    /// exact number of contiguous trailing positions (`0..=WINDOW_RING_CAP`) restored in `dsp.window_kv`.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of the bounce `H2D` copies and of the `DSpark` restore launchers.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the bounce buffer was not allocated for
    /// this runner.
    pub fn restore_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        prompt: PrefixView<'_>,
        current_pos: usize,
    ) -> Result<Option<(usize, [i64; 3], usize)>> {
        if self.is_probe_mode || prompt.tokens.len() <= 64 {
            return Ok(None);
        }
        if self.dp_attn_enabled && self.ep_rank == 0 {
            self.release_narrow_mirror_for_slot(seq_slot);
            // Flush any Rank-0 pending prefix save first so `hot_l2` is immediately visible to workers!
            if !self.is_probe_mode {
                let _ = self.flush_pending_prefix_save()?;
            }
            let (owner, local_slot) = self.dp_slot_owner(seq_slot);
            if owner > 0 {
                let reply = Arc::new(parking_lot::Mutex::new(None));
                if let Some(ref mut pool) = self.ep_pool {
                    pool.run_one_sync(
                        owner - 1,
                        super::ep_mesh::EpCommand::DpRestorePrefixSnapshot {
                            seq_slot: local_slot,
                            prompt_tokens: prompt.tokens.to_vec(),
                            prompt_images: prompt.images.to_vec(),
                            cache_salt: prompt.salt.map(str::to_owned),
                            current_pos,
                            reply: Arc::clone(&reply),
                        },
                    )?;
                }
                return Ok(reply.lock().take());
            }
        }
        let seq_slot = if self.dp_attn_enabled && self.ep_rank == 0 {
            self.dp_slot_owner(seq_slot).1
        } else {
            seq_slot
        };
        if !self.is_probe_mode {
            // Finalize any in-flight async save BEFORE lookup so an immediate next turn or
            // coalesced peer NEVER misses the just-saved prefix (`PrefixCacheThinking.tla`
            // `NeverMissPriorPromptOnNextTurn`) and never races on `prefix_bounce_u8`.
            self.flush_pending_prefix_save()?;
            self.flush_async_prefill()?;
        }
        self.restore_prefix_snapshot_local_inner(seq_slot, prompt, current_pos, None)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    fn restore_prefix_snapshot_local_inner(
        &mut self,
        seq_slot: usize,
        prompt: PrefixView<'_>,
        current_pos: usize,
        mut batch: Option<&mut BatchRestoreCtx<'_>>,
    ) -> Result<Option<(usize, [i64; 3], usize)>> {
        let prompt_tokens = prompt.tokens;
        if self.is_probe_mode
            || (self.prefix_cache.is_empty() && self.kvpark_l3.is_none())
            || prompt_tokens.len() <= 1
        {
            return Ok(None);
        }
        let _flight = FlightGuard::enter(
            self.metrics.as_ref(),
            FlightPhase::PrefixRestore,
            prompt_tokens.len(),
        );
        let (mut best_idx, mut best_len, mut best_exact, mut best_enc_replay) =
            select_l1_prefix(&self.prefix_cache, prompt);
        // Check shared DDR5 L2 mirror + persistent L3 Gen-5 NVMe `kvpark` if meaningfully deeper than L1
        // (require >= 256 extra tokens over an existing L1 hit so a 4-token longer turn tail never
        // triggers a 67 MiB H2D DMA + VRAM duplication just to skip 4 tokens of prefill!).
        let l3_min_len = if best_len >= 64 {
            best_len.saturating_add(256)
        } else {
            best_len
        }
        .max(current_pos);
        if prompt.images.is_empty()
            && let Some((payload, l3_cand_len, l3_is_exact, l3_enc_replay, l3_src)) = self
                .kvpark_l3
                .as_ref()
                .and_then(|l3| l3.load_best_prefix(prompt_tokens, prompt.salt, l3_min_len))
        {
            let t_l3 = Instant::now();
            {
                let n_layers = self.layers.len();
                let win_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
                let win_total = n_layers * win_bytes;
                let mtp_total = ds41::NUM_MTP_LAYERS * win_bytes;
                let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
                let valid_shapes = payload.window_kv.len() == win_total
                    && payload
                        .mtp_window_kv
                        .as_ref()
                        .is_none_or(|m| m.len() == mtp_total)
                    && payload.comp_kv_state.len() == 3
                    && payload.comp_sc_state.len() == 3
                    && payload.comp_kv_state.iter().all(|v| v.len() == st_elems)
                    && payload.comp_sc_state.iter().all(|v| v.len() == st_elems);
                if valid_shapes {
                    let mut need_pages = [0usize; 4];
                    let mut pages_valid = true;
                    for src in 0..self.scratch.paged_kv.len().min(4) {
                        let np = payload.comp_lens[src].div_ceil(KV_PAGE_SIZE);
                        let exp_ck = np * super::paged_kv::COMP_KV_PAGE_BYTES;
                        let exp_ik = np * super::paged_kv::INDEX_K_PAGE_BYTES;
                        if payload.kv_page_data[src].0.len() != exp_ck
                            || payload.kv_page_data[src].1.len() != exp_ik
                        {
                            pages_valid = false;
                            break;
                        }
                        need_pages[src] = np;
                    }
                    if pages_valid {
                        // Sync any deferred batch H2D DMA and invalidate cached `prefix_cache`
                        // indices before L2/L3 promotion can evict or reorder `self.prefix_cache`.
                        if let Some(bctx) = batch.as_deref_mut() {
                            if bctx.stream_dirty {
                                self.stream.sync()?;
                                bctx.reset_after_sync();
                            }
                            bctx.restored_snaps.clear();
                        }
                        // Ensure every paged KV source has enough free pages (evicting L1/L2 snapshots in lockstep).
                        // Any eviction uses `swap_remove` and may remove or relocate `best_idx`, so
                        // invalidate the saved L1 selection immediately; successful promotion overwrites
                        // it below, while a failed promotion misses cleanly instead of reading a stale slot.
                        let mut l1_sel = L1PrefixSelection {
                            idx: best_idx,
                            len: best_len,
                            exact: best_exact,
                            enc_replay: best_enc_replay,
                        };
                        let n_kv = self.scratch.paged_kv.len().min(4);
                        let has_room = make_promotion_room(
                            self,
                            &need_pages[..n_kv],
                            &mut l1_sel,
                            |runner, src| runner.scratch.paged_kv[src].core.free_pages(),
                            Self::evict_one_prefix_snapshot,
                        );
                        best_idx = l1_sel.idx;
                        best_len = l1_sel.len;
                        best_exact = l1_sel.exact;
                        best_enc_replay = l1_sel.enc_replay;
                        if has_room {
                            let mut kv_pages: [Vec<u32>; 4] = std::array::from_fn(|_| Vec::new());
                            let mut comp_ptrs = [0usize; 4];
                            let mut idx_ptrs = [0usize; 4];
                            let mut upload_ok = true;
                            for src in 0..self.scratch.paged_kv.len().min(4) {
                                let np = need_pages[src];
                                if np > 0 {
                                    let cp = payload.kv_page_data[src].0.as_ptr();
                                    let ip = payload.kv_page_data[src].1.as_ptr();
                                    comp_ptrs[src] = crate::nums::ptr_usize(cp);
                                    idx_ptrs[src] = crate::nums::ptr_usize(ip);
                                    match self.scratch.paged_kv[src].alloc_and_upload_pages_h2d(
                                        cp,
                                        ip,
                                        np,
                                        &self.stream,
                                    ) {
                                        Ok(Some(pgs)) => kv_pages[src] = pgs,
                                        _ => {
                                            upload_ok = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            let mut workers_uploaded = false;
                            if upload_ok {
                                if !self.dp_attn_enabled
                                    && let Some(ref mut pool) = self.ep_pool
                                {
                                    if pool
                                        .run_sync(|_| {
                                            super::ep_mesh::EpCommand::KvParkUploadPages {
                                                comp_ptrs,
                                                idx_ptrs,
                                                n_pages: need_pages,
                                            }
                                        })
                                        .is_ok()
                                    {
                                        workers_uploaded = true;
                                    } else {
                                        upload_ok = false;
                                    }
                                }
                            }
                            let any_local = kv_pages.iter().any(|v| !v.is_empty());
                            let local_synced = !any_local || self.stream.sync().is_ok();
                            if upload_ok && local_synced {
                                let mut approx_bytes = win_total
                                    + 6 * st_elems * 4
                                    + payload.mtp_window_kv.as_ref().map_or(0, Vec::len);
                                for &cl in &payload.comp_lens {
                                    approx_bytes += cl * (COMP_KV_BYTES + INDEX_K_BYTES);
                                }
                                self.prefix_cache_clock += 1;
                                while !self.prefix_cache.is_empty()
                                    && (self.prefix_cache.len() >= MAX_PREFIX_SNAPSHOTS
                                        || self
                                            .prefix_cache
                                            .iter()
                                            .map(|sn| sn.approx_bytes)
                                            .sum::<usize>()
                                            .saturating_add(approx_bytes)
                                            > MAX_PREFIX_SNAPSHOT_BYTES)
                                {
                                    if !self.evict_one_prefix_snapshot() {
                                        break;
                                    }
                                }
                                if let Some(ref idx) = self.dp_l1_index {
                                    idx.register(
                                        self.ep_rank,
                                        self.prefix_cache.len(),
                                        &payload.prefix_tokens,
                                        payload.cache_salt.as_deref(),
                                    );
                                }
                                self.prefix_cache.push(PrefixSnapshot {
                                    prefix_tokens: payload.prefix_tokens.clone(),
                                    prefix_images: Vec::new(),
                                    engram_hist: payload.engram_hist,
                                    window_kv: payload.window_kv.clone(),
                                    mtp_window_kv: payload.mtp_window_kv.clone(),
                                    window_blocks: Vec::new(),
                                    kv_pages,
                                    comp_kv_state: payload.comp_kv_state.clone(),
                                    comp_sc_state: payload.comp_sc_state.clone(),
                                    approx_bytes,
                                    last_used: self.prefix_cache_clock,
                                    hit_count: 0,
                                    kind: crate::prefix_policy::PrefixSnapshotKind::TurnTail,
                                    cache_salt: payload.cache_salt.clone(),
                                    shift_generation: 0,
                                });
                                best_idx = Some(self.prefix_cache.len() - 1);
                                best_len = l3_cand_len;
                                best_exact = l3_is_exact;
                                best_enc_replay = l3_enc_replay;
                                tracing::info!(
                                    ep_rank = self.ep_rank,
                                    prefix_len = best_len,
                                    exact = best_exact,
                                    enc_replay = best_enc_replay,
                                    load_ms = format_args!("{:.2}", t_l3.elapsed().as_secs_f64() * 1e3),
                                    source = %l3_src,
                                    "kvpark L2/L3 prefix cache HIT -> promoted to GDDR7"
                                );
                            } else {
                                // Only free local pages if in-flight H2D transfers drained cleanly;
                                // if worker ranks uploaded pages before local sync failed, release
                                // them on workers too (their own streams already synced).
                                if local_synced {
                                    self.release_kv_pages(&kv_pages);
                                }
                                if workers_uploaded && let Some(ref mut pool) = self.ep_pool {
                                    let _ = pool.run_sync(|_| {
                                        super::ep_mesh::EpCommand::KvReleaseSnapshotPages {
                                            kv_pages: kv_pages.clone(),
                                        }
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        let Some(idx) = best_idx else {
            return Ok(None);
        };

        if best_len <= current_pos {
            return Ok(None);
        }
        // Reset the slot ONLY once a usable snapshot (`best_len > current_pos`) is selected,
        // so a prefix-cache miss never wipes already-materialized KV pages (e.g. CacheSlide).
        if let Some(bctx) = batch.as_deref_mut() {
            bctx.restored_snaps.retain(|e| e.gpu_slot != seq_slot);
        }
        if self.dp_attn_enabled {
            self.reset_local_slot_prefix_blocks(seq_slot);
        } else {
            self.reset_slot_prefix_blocks(seq_slot);
        }
        self.prefix_cache_clock += 1;
        let clock = self.prefix_cache_clock;
        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let win_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
        let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
        let s = self.stream.raw();
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let engram_hasher = self.engram_hasher.clone();

        let snap = &mut self.prefix_cache[idx];
        snap.last_used = clock;
        snap.hit_count = snap.hit_count.saturating_add(1);
        let slen = snap.prefix_tokens.len();

        let hist = if best_exact {
            snap.engram_hist
        } else {
            let mut h = [pad_cid; 3];
            let h_start = best_len.saturating_sub(3);
            for &tid in &snap.prefix_tokens[h_start..best_len] {
                let cid = engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |eh| eh.compress_id(tid));
                h = [h[1], h[2], cid];
            }
            h
        };

        let use_tail_ring = !best_enc_replay
            && (best_exact
                || best_len.saturating_sub(PREFIX_WIN_BLOCK)
                    >= slen.saturating_sub(WINDOW_RING_CAP));
        let mut dspark_restored = self.dspark.is_some() && !best_enc_replay;
        if use_tail_ring && snap.mtp_window_kv.is_none() {
            dspark_restored = false;
        }
        let enc_layers = n_layers.min(ENC_SWA_LAYERS);
        let win_total = n_layers * win_bytes;
        let mtp_total = ds41::NUM_MTP_LAYERS * win_bytes;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let st_bytes = st_elems * 4;
        let st_base = win_total + mtp_total;
        let bounce_layout = BounceLayout {
            win_total,
            mtp_total,
            st_bytes,
            st_base,
        };
        let mut ep_block_copies: Vec<super::ep_mesh::EpBlockCopyDesc> = Vec::new();
        let mut ep_mtp_block_copies: Vec<super::ep_mesh::EpBlockCopyDesc> = Vec::new();
        let ep_need_payload = !self.dp_attn_enabled && self.ep_pool.is_some();
        let needed_flags = (u8::from(use_tail_ring) * RESTORE_FLAG_TAIL_RING)
            | (u8::from(use_tail_ring && dspark_restored) * RESTORE_FLAG_DSPARK)
            | (u8::from(best_exact) * RESTORE_FLAG_COMP_STATE);
        let d2d_src_slot = if !ep_need_payload && needed_flags != 0 {
            batch.as_deref().and_then(|bctx| {
                bctx.restored_snaps
                    .iter()
                    .find(|e| {
                        e.snap_idx == idx
                            && e.gpu_slot != seq_slot
                            && (e.flags & needed_flags) == needed_flags
                    })
                    .map(|e| e.gpu_slot)
            })
        } else {
            None
        };

        let bounce_ptr: *const u8 = if let Some(src_slot) = d2d_src_slot {
            // Fast-path: identical snapshot already restored into `src_slot` earlier in this batch!
            // Copy asynchronously GDDR7 -> GDDR7 on `self.stream` (zero host memcpy, zero PCIe H2D,
            // zero `prefix_bounce_u8` write, zero mid-batch `stream.sync()`!).
            if use_tail_ring {
                let win_base = self.scratch.window_kv.as_mut_ptr();
                for lid in 0..n_layers {
                    let dst_off = (lid * max_b + seq_slot) * win_bytes;
                    let src_off = (lid * max_b + src_slot) * win_bytes;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the memcpy computes its device offsets in the argument list, and the arithmetic and the copy are one device step on the same stream"
                        )]
                        // SAFETY: `src_slot != seq_slot`, both slots are in-bounds in `window_kv`,
                        // and `self.stream` executes FIFO behind `src_slot`'s earlier restore.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                win_base.add(dst_off).cast(),
                                win_base.add(src_off).cast_const().cast(),
                                win_bytes,
                                s,
                            )
                        },
                        "prefix_restore_win_kv_d2d",
                    )?;
                }
                if dspark_restored && let Some(ref mut dsp) = self.dspark {
                    let mtp_base = dsp.window_kv.as_mut_ptr();
                    for m_lid in 0..ds41::NUM_MTP_LAYERS {
                        let dst_off = (m_lid * max_b + seq_slot) * win_bytes;
                        let src_off = (m_lid * max_b + src_slot) * win_bytes;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the memcpy computes its device offsets in the argument list, and the arithmetic and the copy are one device step on the same stream"
                            )]
                            // SAFETY: `src_slot != seq_slot`, both slots are in-bounds in `dsp.window_kv`,
                            // and `self.stream` executes FIFO behind `src_slot`'s earlier restore.
                            unsafe {
                                ffi::ds_cuda_memcpy_d2d(
                                    mtp_base.add(dst_off).cast(),
                                    mtp_base.add(src_off).cast_const().cast(),
                                    win_bytes,
                                    s,
                                )
                            },
                            "prefix_restore_mtp_win_kv_d2d",
                        )?;
                    }
                }
            }
            if best_exact {
                let dst_st_off = seq_slot * st_elems;
                let src_st_off = src_slot * st_elems;
                for src in 0..3 {
                    let kv_base = self.scratch.comp_kv_state[src].as_mut_ptr();
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the memcpy computes its device offsets in the argument list, and the arithmetic and the copy are one device step on the same stream"
                        )]
                        // SAFETY: `src_slot != seq_slot`, both slots are in-bounds in `comp_kv_state[src]`.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                kv_base.add(dst_st_off).cast(),
                                kv_base.add(src_st_off).cast_const().cast(),
                                st_bytes,
                                s,
                            )
                        },
                        "prefix_restore_comp_kv_st_d2d",
                    )?;
                    let sc_base = self.scratch.comp_sc_state[src].as_mut_ptr();
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the memcpy computes its device offsets in the argument list, and the arithmetic and the copy are one device step on the same stream"
                        )]
                        // SAFETY: `src_slot != seq_slot`, both slots are in-bounds in `comp_sc_state[src]`.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                sc_base.add(dst_st_off).cast(),
                                sc_base.add(src_st_off).cast_const().cast(),
                                st_bytes,
                                s,
                            )
                        },
                        "prefix_restore_comp_sc_st_d2d",
                    )?;
                }
            }
            if let Some(bctx) = batch.as_deref_mut() {
                bctx.stream_dirty = true;
            }
            std::ptr::null()
        } else if needed_flags != 0 {
            // Stage `window_kv` + `mtp_window_kv` + `comp_state` into a free pinned bounce bank
            // (4-bank pipelined ring during multi-snapshot batches; bank 0 = `self.prefix_bounce_u8`).
            let bounce_bytes = self
                .prefix_bounce_u8
                .as_ref()
                .expect("prefix_bounce_u8 allocated for full runner")
                .len();
            let bank_idx = if let Some(bctx) = batch.as_deref_mut() {
                if bctx.next_bank == 0 && !bctx.bank_in_flight[0] {
                    0
                } else if bctx.ensure_ring_ready(bounce_bytes) {
                    let b = bctx.next_bank;
                    if bctx.bank_in_flight[b] {
                        if bctx.bank_has_event[b] {
                            let ring = bctx
                                .ring_slot
                                .as_deref_mut()
                                .and_then(Option::as_mut)
                                .expect("restore bounce ring ready");
                            ring.events[b].sync()?;
                            bctx.bank_in_flight[b] = false;
                            bctx.bank_has_event[b] = false;
                        } else {
                            self.stream.sync()?;
                            bctx.reset_after_sync();
                        }
                    }
                    b
                } else {
                    if bctx.bank_in_flight[0] {
                        self.stream.sync()?;
                        bctx.reset_after_sync();
                    }
                    0
                }
            } else {
                0
            };
            let ptr: *const u8 = if bank_idx == 0 {
                let bounce_sl = self
                    .prefix_bounce_u8
                    .as_mut()
                    .expect("prefix_bounce_u8 allocated for full runner")
                    .as_mut_slice();
                stage_snap_into_bounce(bounce_sl, snap, bounce_layout, use_tail_ring, best_exact)?;
                bounce_sl.as_ptr()
            } else {
                let bctx = batch
                    .as_deref_mut()
                    .expect("extra restore bounce bank requires batch context");
                let ring = bctx
                    .ring_slot
                    .as_deref_mut()
                    .and_then(Option::as_mut)
                    .expect("extra restore bounce ring allocated");
                let extra_sl = ring.extra_banks[bank_idx - 1].as_mut_slice();
                stage_snap_into_bounce(extra_sl, snap, bounce_layout, use_tail_ring, best_exact)?;
                extra_sl.as_ptr()
            };
            if use_tail_ring {
                for lid in 0..n_layers {
                    let dst_off = (lid * max_b + seq_slot) * win_bytes;
                    let src_off = lid * win_bytes;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(
                                self.scratch.window_kv.as_mut_ptr().add(dst_off).cast(),
                                ptr.add(src_off).cast(),
                                win_bytes,
                                s,
                            )
                        },
                        "prefix_restore_win_kv",
                    )?;
                }
                if dspark_restored && let Some(ref mut dsp) = self.dspark {
                    for m_lid in 0..ds41::NUM_MTP_LAYERS {
                        let dst_off = (m_lid * max_b + seq_slot) * win_bytes;
                        let src_off = win_total + m_lid * win_bytes;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    dsp.window_kv.as_mut_ptr().add(dst_off).cast(),
                                    ptr.add(src_off).cast(),
                                    win_bytes,
                                    s,
                                )
                            },
                            "prefix_restore_mtp_win_kv",
                        )?;
                    }
                }
            }
            if best_exact {
                for src in 0..3 {
                    let st_off = seq_slot * st_elems;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(
                                self.scratch.comp_kv_state[src]
                                    .as_mut_ptr()
                                    .add(st_off)
                                    .cast(),
                                ptr.add(st_base + (2 * src) * st_bytes).cast(),
                                st_bytes,
                                s,
                            )
                        },
                        "prefix_restore_comp_kv_st",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(
                                self.scratch.comp_sc_state[src]
                                    .as_mut_ptr()
                                    .add(st_off)
                                    .cast(),
                                ptr.add(st_base + (2 * src + 1) * st_bytes).cast(),
                                st_bytes,
                                s,
                            )
                        },
                        "prefix_restore_comp_sc_st",
                    )?;
                }
            }
            if let Some(bctx) = batch.as_deref_mut() {
                if let Some(ring) = bctx.ring_slot.as_deref_mut().and_then(Option::as_mut) {
                    ring.events[bank_idx].record(&self.stream)?;
                    bctx.bank_has_event[bank_idx] = true;
                    bctx.bank_in_flight[bank_idx] = true;
                    bctx.next_bank = (bank_idx + 1) % RESTORE_BOUNCE_BANKS;
                } else {
                    bctx.bank_in_flight[0] = true;
                    bctx.bank_has_event[0] = false;
                    bctx.next_bank = usize::from(!bctx.ring_alloc_failed);
                }
                bctx.stream_dirty = true;
                bctx.restored_snaps.push(RestoredSnapSlot {
                    snap_idx: idx,
                    gpu_slot: seq_slot,
                    flags: needed_flags,
                });
            }
            ptr
        } else {
            let ptr = self
                .prefix_bounce_u8
                .as_ref()
                .expect("prefix_bounce_u8 allocated for full runner")
                .as_ptr();
            if !best_enc_replay {
                // Reconstruct the exact 128-token encoder SWA sliding window `[win_start .. best_len)`
                // across at most two contiguous 128-token encoder-only (`0..=20`) `WindowBlock`s.
                // Decoder SWA layers `21..39` are rebuilt via bounded replay from `best_len`.
                let win_start = best_len.saturating_sub(PREFIX_WIN_BLOCK);
                let mut cur_p = win_start;
                while cur_p < best_len {
                    let b_idx = cur_p / PREFIX_WIN_BLOCK;
                    let b_end = ((b_idx + 1) * PREFIX_WIN_BLOCK).min(best_len);
                    let src_tok_off = cur_p % PREFIX_WIN_BLOCK;
                    let dst_ring_off = cur_p % WINDOW_RING_CAP;
                    // Split at both block boundary AND `WINDOW_RING_CAP` wrap boundary so non-multiple
                    // rings (e.g. `WINDOW_RING_CAP = 160` with `PREFIX_WIN_BLOCK = 128`) never overflow!
                    let n_tok = (b_end - cur_p).min(WINDOW_RING_CAP - dst_ring_off);
                    let copy_bytes = n_tok * WIN_KV_BYTES;
                    let blk = &snap.window_blocks[b_idx];

                    for lid in 0..enc_layers {
                        let dst_off =
                            (lid * max_b + seq_slot) * win_bytes + dst_ring_off * WIN_KV_BYTES;
                        let src_off = lid * blk_bytes + src_tok_off * WIN_KV_BYTES;
                        if ep_need_payload {
                            // SAFETY: `blk` is kept alive inside `self.prefix_cache[idx]` until after `wait_all()`.
                            let src_addr = crate::nums::ptr_usize(unsafe {
                                blk.window_kv.as_ptr().add(src_off)
                            });
                            ep_block_copies.push(super::ep_mesh::EpBlockCopyDesc {
                                layer_id: lid,
                                ring_byte_off: dst_ring_off * WIN_KV_BYTES,
                                len_bytes: copy_bytes,
                                src_addr,
                            });
                        }
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    self.scratch.window_kv.as_mut_ptr().add(dst_off).cast(),
                                    blk.window_kv.as_ptr().add(src_off).cast(),
                                    copy_bytes,
                                    s,
                                )
                            },
                            "prefix_restore_blk_win_kv",
                        )?;
                    }
                    if let (Some(dsp), Some(mtp_buf)) = (&mut self.dspark, &blk.mtp_window_kv) {
                        for m_lid in 0..ds41::NUM_MTP_LAYERS {
                            let dst_off = (m_lid * max_b + seq_slot) * win_bytes
                                + dst_ring_off * WIN_KV_BYTES;
                            let src_off = m_lid * blk_bytes + src_tok_off * WIN_KV_BYTES;
                            if ep_need_payload {
                                // SAFETY: `mtp_buf` lives inside `self.prefix_cache[idx]` until after `wait_all()`.
                                let src_addr = crate::nums::ptr_usize(unsafe {
                                    mtp_buf.as_ptr().add(src_off)
                                });
                                ep_mtp_block_copies.push(super::ep_mesh::EpBlockCopyDesc {
                                    layer_id: m_lid,
                                    ring_byte_off: dst_ring_off * WIN_KV_BYTES,
                                    len_bytes: copy_bytes,
                                    src_addr,
                                });
                            }
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                                )]
                                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                unsafe {
                                    ffi::ds_cuda_memcpy_h2d(
                                        dsp.window_kv.as_mut_ptr().add(dst_off).cast(),
                                        mtp_buf.as_ptr().add(src_off).cast(),
                                        copy_bytes,
                                        s,
                                    )
                                },
                                "prefix_restore_blk_mtp_win_kv",
                            )?;
                        }
                    } else {
                        dspark_restored = false;
                    }
                    cur_p += n_tok;
                }
                if let Some(bctx) = batch.as_deref_mut() {
                    bctx.stream_dirty = true;
                }
            }
            ptr
        };

        // Zero-copy bind `seq_slot`'s UVA page tables directly to the snapshot's physical KV pages!
        // (0 bytes copied for all shared pages; single-page fork-on-write happens lazily on append.)
        let mut comp_lens = [0usize; 4];
        for src in 0..4 {
            let ratio = if src < 3 { 2 } else { 1 };
            let comp_len = (best_len / ratio).min(self.scratch.compress_max_lens[src]);
            comp_lens[src] = comp_len;
            if comp_len > 0 {
                self.scratch.paged_kv[src].restore_snapshot_pages(
                    seq_slot,
                    &snap.kv_pages[src],
                    comp_len,
                )?;
            }
        }
        let ep_kv_pages_opt = if ep_need_payload {
            Some(snap.kv_pages.clone())
        } else {
            None
        };

        // Inherit the restored snapshot's `Arc<WindowBlock>` prefix (zero copy!) so any further
        // prefill on this slot seamlessly extends the 128-token block chain.
        let keep_blocks = (best_len / PREFIX_WIN_BLOCK).min(snap.window_blocks.len());
        let inherited: Vec<Arc<WindowBlock>> = snap.window_blocks[..keep_blocks].to_vec();
        if let Some(slot_v) = self.slot_win_blocks.get_mut(seq_slot) {
            *slot_v = inherited;
        }
        // Record bounded-replay SWA guards:
        // - Exact/tail-ring restore: full 40-layer SWA restored -> (0, 0).
        // - Encoder-only WindowBlock restore: layers 0..=20 restored, layers 21..39 replay from best_len.
        // - Encoder SWA bounded replay: both encoder and decoder SWA replay cleanly from best_len.
        if let Some(p) = self.slot_enc_min_win_pos.get_mut(seq_slot) {
            *p = if best_enc_replay { best_len } else { 0 };
        }
        if let Some(p) = self.slot_dec_min_win_pos.get_mut(seq_slot) {
            *p = if use_tail_ring { 0 } else { best_len };
        }

        let dspark_seeded_len = if !dspark_restored {
            0
        } else if use_tail_ring {
            best_len
                .saturating_sub(slen.saturating_sub(WINDOW_RING_CAP))
                .min(WINDOW_RING_CAP)
        } else {
            best_len.min(PREFIX_WIN_BLOCK)
        };

        if let Some(kv_pages) = ep_kv_pages_opt {
            let payload = super::ep_mesh::EpPrefixRestorePayload {
                seq_slot,
                best_len,
                best_exact,
                best_enc_replay,
                use_tail_ring,
                dspark_restored,
                bounce_ptr: crate::nums::ptr_usize(bounce_ptr),
                win_total,
                st_elems,
                st_base,
                kv_pages,
                comp_lens,
                block_copies: ep_block_copies,
                mtp_block_copies: ep_mtp_block_copies,
            };
            if let Some(ref mut pool) = self.ep_pool {
                pool.dispatch(|_| super::ep_mesh::EpCommand::KvRestoreFromBounce(payload.clone()));
            }
        }

        if batch.is_none() {
            let mut sync_res: Result<()> = self.stream.sync().map_err(Into::into);
            // Always join dispatched workers reading Rank 0's bounce buffer even if local sync failed.
            if !self.dp_attn_enabled
                && let Some(ref pool) = self.ep_pool
            {
                sync_res = sync_res.and(pool.wait_all());
            }
            sync_res?;
        }
        Ok(Some((best_len, hist, dspark_seeded_len)))
    }

    /// Wave 25: Attempts to prepare a RoPE-decoupled `CacheSlide` shifted-suffix jump for
    /// `seq_slot` against an in-memory `shift_generation == 0` `PrefixSnapshot` on the owning
    /// rank.
    ///
    /// Returns `Ok(Some((jump, saved_suffix_tokens)))` when `SAGE_CACHESLIDE=1`, the prompt is
    /// text-only, and a resident snapshot matches a shifted suffix of at least
    /// `CACHESLIDE_MIN_SUFFIX_TOKENS` tokens. On `DP=N`, Rank 0 routes to the owning rank via
    /// `EpCommand::DpTryPrepareCacheSlideJump` (or runs locally when `owner == 0`).
    ///
    /// # Errors
    ///
    /// Propagates CUDA copy/shift errors or DP worker-rank dispatch errors.
    pub fn try_prepare_cacheslide_jump(
        &mut self,
        seq_slot: usize,
        prefix: PrefixView<'_>,
        restored_len: usize,
    ) -> Result<Option<(super::cacheslide::CacheSlidePendingJump, usize)>> {
        if !super::cacheslide::cacheslide_enabled()
            || self.is_probe_mode
            || !prefix.images.is_empty()
        {
            return Ok(None);
        }
        let max_strict = prefix.tokens.len().saturating_sub(1);
        if max_strict.saturating_sub(restored_len) < super::cacheslide::CACHESLIDE_MIN_SUFFIX_TOKENS
        {
            return Ok(None);
        }
        if !self.dp_attn_enabled && self.ep_pool.is_some() {
            return Ok(None);
        }
        if self.dp_attn_enabled && self.ep_rank == 0 {
            let (owner, local_slot) = self.dp_slot_owner(seq_slot);
            if owner > 0 {
                let reply = Arc::new(parking_lot::Mutex::new(None));
                if let Some(ref mut pool) = self.ep_pool {
                    pool.run_one_sync(
                        owner - 1,
                        super::ep_mesh::EpCommand::DpTryPrepareCacheSlideJump {
                            seq_slot: local_slot,
                            prompt_tokens: prefix.tokens.to_vec(),
                            cache_salt: prefix.salt.map(str::to_owned),
                            restored_len,
                            reply: Arc::clone(&reply),
                        },
                    )?;
                }
                return Ok(reply.lock().take());
            }
            return self.try_prepare_cacheslide_jump_local(local_slot, prefix, restored_len);
        }
        self.try_prepare_cacheslide_jump_local(seq_slot, prefix, restored_len)
    }

    /// Evaluates one `PrefixSnapshot` candidate for Wave 25 `CacheSlide`, enforcing
    /// `shift_generation == 0`, salt isolation, RoPE / `compress_max_lens` bounds, and SWA tail
    /// coverage (backing off non-tail-ring matches so `>= 128` tail tokens remain for replay).
    fn eval_cacheslide_candidate(
        &self,
        snap: &PrefixSnapshot,
        prefix: PrefixView<'_>,
        restored_len: usize,
        max_rope_pos: usize,
    ) -> Option<(super::cacheslide::CacheSlideMatch, u8)> {
        if snap.shift_generation != 0
            || !snap.prefix_images.is_empty()
            || snap.cache_salt.as_deref() != prefix.salt
        {
            return None;
        }
        let max_strict = prefix.tokens.len().saturating_sub(1);
        let min_saved = super::cacheslide::CACHESLIDE_MIN_SUFFIX_TOKENS
            - super::cacheslide::CACHESLIDE_SEAM_REPLAY;
        let mut m = super::cacheslide::find_cacheslide_match(
            &snap.prefix_tokens,
            prefix.tokens,
            max_strict,
        )?;
        if m.seam_end < restored_len {
            let aligned_restored = (restored_len + 1) & !1;
            let adv = aligned_restored - m.seam_end;
            m.seam_end = aligned_restored;
            m.old_seam_end = m.old_seam_end.saturating_add(adv);
            if m.suffix_end <= m.seam_end || m.saved_suffix_tokens() < min_saved {
                return None;
            }
        }
        let abs_delta = m.delta.unsigned_abs();
        if abs_delta == 0 || abs_delta >= max_rope_pos {
            return None;
        }
        for src in 0..4 {
            let ratio = if src < 3 { 2 } else { 1 };
            if m.suffix_end / ratio > self.scratch.compress_max_lens[src]
                || (m.old_suffix_end / ratio).div_ceil(KV_PAGE_SIZE) > snap.kv_pages[src].len()
            {
                return None;
            }
        }

        let slen = snap.prefix_tokens.len();
        let expected_win_total = self.layers.len() * WINDOW_RING_CAP * WIN_KV_BYTES;
        let in_tail_ring = m.old_suffix_end.saturating_sub(PREFIX_WIN_BLOCK)
            >= slen.saturating_sub(WINDOW_RING_CAP)
            && snap.window_kv.len() == expected_win_total;
        let blk_cov = snap.window_blocks.len() * PREFIX_WIN_BLOCK;
        let mut mode_rank: u8 = if in_tail_ring {
            2
        } else if m.old_suffix_end >= PREFIX_WIN_BLOCK && m.old_suffix_end <= blk_cov {
            1
        } else {
            0
        };
        if !in_tail_ring {
            let rem_tail = prefix.tokens.len().saturating_sub(m.suffix_end);
            if rem_tail < ds41::SLIDING_WINDOW {
                let need_backoff = (ds41::SLIDING_WINDOW - rem_tail + 1) & !1;
                if m.suffix_end.saturating_sub(m.seam_end) < need_backoff.saturating_add(min_saved)
                {
                    return None;
                }
                m.suffix_end -= need_backoff;
                m.old_suffix_end -= need_backoff;
                mode_rank =
                    u8::from(m.old_suffix_end >= PREFIX_WIN_BLOCK && m.old_suffix_end <= blk_cov);
            }
        }
        Some((m, mode_rank))
    }

    /// Local-rank implementation of [`Self::try_prepare_cacheslide_jump`] operating directly on
    /// `local_slot` and this rank's `prefix_cache` / `paged_kv`.
    pub(super) fn try_prepare_cacheslide_jump_local(
        &mut self,
        seq_slot: usize,
        prefix: PrefixView<'_>,
        restored_len: usize,
    ) -> Result<Option<(super::cacheslide::CacheSlidePendingJump, usize)>> {
        if self.is_probe_mode || !prefix.images.is_empty() {
            return Ok(None);
        }
        self.flush_pending_prefix_save()?;
        self.flush_async_prefill()?;
        if self.prefix_cache.is_empty() || self.scratch.paged_kv.len() < 4 {
            return Ok(None);
        }
        let max_strict = prefix.tokens.len().saturating_sub(1);
        if max_strict.saturating_sub(restored_len) < super::cacheslide::CACHESLIDE_MIN_SUFFIX_TOKENS
        {
            return Ok(None);
        }
        let max_rope_pos = (self.rope_cos_sin.len() / ds41::QK_ROPE_HEAD_DIM)
            .min(self.rope_cos_sin_sw.len() / ds41::QK_ROPE_HEAD_DIM);

        let mut best: Option<(usize, super::cacheslide::CacheSlideMatch, u8)> = None;
        for (i, snap) in self.prefix_cache.iter().enumerate() {
            let Some((m, mode_rank)) =
                self.eval_cacheslide_candidate(snap, prefix, restored_len, max_rope_pos)
            else {
                continue;
            };
            let cand_saved = m.saved_suffix_tokens();
            let is_better = match best {
                None => true,
                Some((_, best_m, best_rank)) => {
                    let best_saved = best_m.saved_suffix_tokens();
                    cand_saved > best_saved || (cand_saved == best_saved && mode_rank > best_rank)
                }
            };
            if is_better {
                best = Some((i, m, mode_rank));
            }
        }
        let Some((snap_idx, m, _)) = best else {
            return Ok(None);
        };
        self.materialize_cacheslide_suffix_local(seq_slot, snap_idx, m, prefix.tokens)
    }

    /// Allocates/CoW-forks exclusively-owned local `paged_kv` pages for `[start_pos .. end_pos)`
    /// across all 4 sources, evicting cached snapshots as needed; returns `Ok(false)` if the pool
    /// stays exhausted.
    fn ensure_local_kv_pages_for_cacheslide(
        &mut self,
        seq_slot: usize,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<bool> {
        self.wait_pending_prefix_save_for_slot(seq_slot)?;
        for src in 0..4 {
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
                    seq_slot,
                    lp,
                    copy_entries,
                    &self.stream,
                )? {
                    if !self.evict_one_prefix_snapshot() {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Materializes a matched `CacheSlide` shifted suffix into `seq_slot`'s paged KV pools across
    /// all 4 compressed KV sources, pinning source snapshot physical pages across any eviction
    /// loop and eagerly extracting `CacheSlideWindowTail` + `suffix_engram_hist`.
    fn materialize_cacheslide_suffix_local(
        &mut self,
        seq_slot: usize,
        snap_idx: usize,
        m: super::cacheslide::CacheSlideMatch,
        prompt_tokens: &[u32],
    ) -> Result<Option<(super::cacheslide::CacheSlidePendingJump, usize)>> {
        self.prefix_cache_clock += 1;
        let clock = self.prefix_cache_clock;
        let n_layers = self.layers.len();
        let num_mtp_layers = if self.dspark.is_some() {
            ds41::NUM_MTP_LAYERS
        } else {
            0
        };

        let (src_kv_pages, window_tail, dspark_seeded_len) = {
            let snap = &mut self.prefix_cache[snap_idx];
            snap.last_used = clock;
            snap.hit_count = snap.hit_count.saturating_add(1);
            let (tail, dspark_len) = extract_cacheslide_window_tail(
                snap,
                m.old_seam_end,
                m.old_suffix_end,
                n_layers,
                num_mtp_layers,
            );
            (snap.kv_pages.clone(), tail, dspark_len)
        };

        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut suffix_engram_hist = [pad_cid; 3];
        let h_start = m.suffix_end.saturating_sub(3);
        for &tid in &prompt_tokens[h_start..m.suffix_end] {
            let cid = self
                .engram_hasher
                .as_deref()
                .map_or(pad_cid, |eh| eh.compress_id(tid));
            suffix_engram_hist = [suffix_engram_hist[1], suffix_engram_hist[2], cid];
        }

        // Pin all source snapshot physical pages across the eviction/allocation loop below so even
        // if `snap_idx` is evicted to free pages for `seq_slot`, its physical pages stay alive
        // until `ds_kv_copy_and_rope_shift_paged_fp4` finishes and syncs.
        for (src, pages) in src_kv_pages.iter().enumerate() {
            if let Some(pkv) = self.scratch.paged_kv.get_mut(src) {
                pkv.retain_snapshot_pages(pages);
            }
        }

        // Hoist `src_page_bufs` outside `mat_res` so device page-ID buffers remain live across
        // error-path `stream.sync()` instead of being `cudaFree`d while earlier kernels run.
        let mut src_page_bufs: Vec<ds_cuda::DeviceBuf<i32>> = Vec::with_capacity(4);
        let mat_res: Result<bool> = (|| {
            if !self.ensure_local_kv_pages_for_cacheslide(seq_slot, m.seam_end, m.suffix_end)? {
                return Ok(false);
            }
            let abs_delta = count_i32(m.delta.unsigned_abs());
            let sign: i32 = if m.delta < 0 { -1 } else { 1 };
            let s = self.stream.raw();
            for src in 0..4 {
                let ratio = if src < 3 { 2 } else { 1 };
                let src_start_comp = m.old_seam_end / ratio;
                let dst_start_comp = m.seam_end / ratio;
                let n_comp = (m.suffix_end - m.seam_end) / ratio;
                if n_comp == 0 {
                    continue;
                }
                let mut src_pages_i32 = Vec::with_capacity(src_kv_pages[src].len());
                for &p in &src_kv_pages[src] {
                    src_pages_i32.push(i32::try_from(p).context("physical KV page fits i32")?);
                }
                let src_pages_dev = ds_cuda::DeviceBuf::from_slice(&src_pages_i32, &self.stream)?;
                let pkv = &mut self.scratch.paged_kv[src];
                check_cuda(
                    // SAFETY: `src_pages_dev` stays alive in `src_page_bufs` until `stream.sync()`
                    // below; every physical page in `src_pages_dev` is pinned via `retain_page_pub`;
                    // destination pages for `seq_slot` over `[dst_start_comp .. dst_start_comp + n_comp)`
                    // are exclusively owned (`refcount == 1`); `abs_delta` is within `rope_cos_sin`.
                    unsafe {
                        ffi::ds_kv_copy_and_rope_shift_paged_fp4(
                            pkv.compress_kv_pool.as_mut_ptr(),
                            pkv.index_k_pool.as_mut_ptr(),
                            src_pages_dev.as_ptr(),
                            count_i32(src_start_comp),
                            pkv.page_table.as_ptr(),
                            pkv.max_pages_i32(),
                            count_i32(seq_slot),
                            count_i32(dst_start_comp),
                            count_i32(n_comp),
                            self.rope_cos_sin.as_ptr(),
                            abs_delta,
                            sign,
                            s,
                        )
                    },
                    "cacheslide_kv_copy_and_rope_shift_paged_fp4",
                )?;
                src_page_bufs.push(src_pages_dev);
            }
            self.stream.sync()?;
            Ok(true)
        })();

        let drained_ok = if mat_res.is_err() {
            src_page_bufs.is_empty() || self.stream.sync().is_ok()
        } else {
            true
        };
        if drained_ok {
            drop(src_page_bufs);
            self.release_kv_pages(&src_kv_pages);
        } else {
            // Drain failed while shift kernels may still read `src_page_bufs` / `src_kv_pages`:
            // leak both handles intentionally rather than risking GPU UAF.
            std::mem::forget(src_page_bufs);
        }
        self.publish_dp_free_kv_pages();
        if !mat_res? {
            return Ok(None);
        }

        let saved = m.saved_suffix_tokens();
        let jump = super::cacheslide::CacheSlidePendingJump {
            seam_end: m.seam_end,
            suffix_end: m.suffix_end,
            delta: m.delta,
            suffix_engram_hist,
            window_tail,
            dspark_seeded_len,
        };
        tracing::info!(
            ep_rank = self.ep_rank,
            seq_slot,
            seam_end = jump.seam_end,
            suffix_end = jump.suffix_end,
            delta = jump.delta,
            saved_tokens = saved,
            dspark_seeded_len = jump.dspark_seeded_len,
            "Wave 25 CacheSlide prepared shifted-suffix jump"
        );
        Ok(Some((jump, saved)))
    }

    /// Wave 25: Completes a prepared `CacheSlide` jump once seam prefill reaches `jump.seam_end`:
    /// uploads `jump.window_tail` into `scratch.window_kv` (and optional `dsp.window_kv`) at the
    /// shifted ring positions, runs `ds_rope_shift_window_mxfp8` (`rope_cos_sin_sw` on layers
    /// `0..2`, `rope_cos_sin` on layers `2..target_layers`, and `rope_cos_sin_sw` on `DSpark`),
    /// updates `slot_enc_min_win_pos` / `slot_dec_min_win_pos`, and syncs the stream.
    ///
    /// # Errors
    ///
    /// Propagates CUDA H2D/kernel/sync errors or DP worker-rank dispatch errors.
    pub fn complete_cacheslide_jump(
        &mut self,
        seq_slot: usize,
        jump: super::cacheslide::CacheSlidePendingJump,
    ) -> Result<()> {
        if self.dp_attn_enabled && self.ep_rank == 0 {
            self.release_narrow_mirror_for_slot(seq_slot);
            let (owner, local_slot) = self.dp_slot_owner(seq_slot);
            if owner > 0 {
                if let Some(ref mut pool) = self.ep_pool {
                    pool.run_one_sync(
                        owner - 1,
                        super::ep_mesh::EpCommand::DpCompleteCacheSlideJump {
                            seq_slot: local_slot,
                            jump,
                        },
                    )?;
                }
                return Ok(());
            }
            return self.complete_cacheslide_jump_local(local_slot, jump);
        }
        self.complete_cacheslide_jump_local(seq_slot, jump)
    }

    /// Applies `ds_rope_shift_window_mxfp8` to `target_layers` of `scratch.window_kv` (`rope_cos_sin_sw`
    /// on layers `0..2`, `rope_cos_sin` on layers `2..target_layers`).
    fn rope_shift_backbone_window_local(
        &mut self,
        target_layers: usize,
        seq_slot: usize,
        start_pos: usize,
        n_tokens: usize,
        delta: isize,
    ) -> Result<()> {
        let max_b = self.scratch.max_batch;
        let win_ring_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
        let abs_delta = count_i32(delta.unsigned_abs());
        let sign: i32 = if delta < 0 { -1 } else { 1 };
        let s = self.stream.raw();
        let sw_layers = target_layers.min(2);
        if sw_layers > 0 {
            check_cuda(
                // SAFETY: `window_kv` has `n_layers >= target_layers >= sw_layers` layers and `seq_slot < max_b`.
                unsafe {
                    ffi::ds_rope_shift_window_mxfp8(
                        self.scratch.window_kv.as_mut_ptr(),
                        count_i32(max_b),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(sw_layers),
                        count_i32(seq_slot),
                        count_i32(start_pos),
                        count_i32(n_tokens),
                        self.rope_cos_sin_sw.as_ptr(),
                        abs_delta,
                        sign,
                        s,
                    )
                },
                "cacheslide_rope_shift_win_sw",
            )?;
        }
        let yarn_layers = target_layers.saturating_sub(2);
        if yarn_layers > 0 {
            let layer2_off = 2 * max_b * win_ring_bytes;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "layer-2 base offset and stream-ordered RoPE-shift launch are one device op"
                )]
                // SAFETY: `layer2_off` points to layer 2 inside `window_kv`, leaving
                // `n_layers - 2 >= yarn_layers` valid layers for `[0..yarn_layers)`.
                unsafe {
                    ffi::ds_rope_shift_window_mxfp8(
                        self.scratch.window_kv.as_mut_ptr().add(layer2_off),
                        count_i32(max_b),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(yarn_layers),
                        count_i32(seq_slot),
                        count_i32(start_pos),
                        count_i32(n_tokens),
                        self.rope_cos_sin.as_ptr(),
                        abs_delta,
                        sign,
                        s,
                    )
                },
                "cacheslide_rope_shift_win_yarn",
            )?;
        }
        Ok(())
    }

    /// Defensive page-table check verifying every logical page covering `[0..suffix_end)` is
    /// mapped (`>= 0`) across all 4 `paged_kv` sources before exposing a `CacheSlide` jump.
    fn verify_cacheslide_page_table_local(&self, seq_slot: usize, suffix_end: usize) -> Result<()> {
        for src in 0..self.scratch.paged_kv.len().min(4) {
            let ratio = if src < 3 { 2 } else { 1 };
            let max_clen = self.scratch.compress_max_lens[src];
            let comp_len = (suffix_end / ratio).min(max_clen);
            let n_pages = comp_len.div_ceil(KV_PAGE_SIZE);
            let pkv = &self.scratch.paged_kv[src];
            let max_pages = pkv.core.max_pages;
            anyhow::ensure!(
                seq_slot < pkv.core.max_batch && n_pages <= max_pages,
                "complete_cacheslide_jump_local: out-of-range page table bounds (src={src}, seq_slot={seq_slot}, max_batch={}, n_pages={n_pages}, max_pages={max_pages}, suffix_end={suffix_end})",
                pkv.core.max_batch
            );
            let row_start = seq_slot * max_pages;
            let row = &pkv.page_table.as_slice()[row_start..row_start + n_pages];
            for (lp, &phys) in row.iter().enumerate() {
                anyhow::ensure!(
                    phys >= 0,
                    "complete_cacheslide_jump_local: unmapped paged_kv page (src={src}, seq_slot={seq_slot}, lp={lp}/{n_pages}, phys={phys}, suffix_end={suffix_end})"
                );
            }
        }
        Ok(())
    }

    /// Local-rank implementation of [`Self::complete_cacheslide_jump`].
    pub(super) fn complete_cacheslide_jump_local(
        &mut self,
        seq_slot: usize,
        jump: super::cacheslide::CacheSlidePendingJump,
    ) -> Result<()> {
        self.wait_pending_prefix_save_for_slot(seq_slot)?;
        if !self.is_probe_mode {
            self.flush_async_prefill()?;
            self.flush_pending_win_blocks()?;
        }
        self.verify_cacheslide_page_table_local(seq_slot, jump.suffix_end)?;

        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let abs_delta = count_i32(jump.delta.unsigned_abs());
        let sign: i32 = if jump.delta < 0 { -1 } else { 1 };
        let s = self.stream.raw();

        let tail_plan = match jump.window_tail {
            super::cacheslide::CacheSlideWindowTail::FullTailRing {
                n_tokens,
                window_kv,
                mtp_window_kv,
            } => Some((n_layers, n_tokens, window_kv, mtp_window_kv, 0usize)),
            super::cacheslide::CacheSlideWindowTail::EncoderBlocks {
                n_tokens,
                window_kv,
                mtp_window_kv,
            } => Some((
                n_layers.min(ENC_SWA_LAYERS),
                n_tokens,
                window_kv,
                mtp_window_kv,
                jump.suffix_end,
            )),
            super::cacheslide::CacheSlideWindowTail::BoundedReplayOnly => None,
        };

        let Some((target_layers, n_tokens, window_kv, mtp_window_kv, dec_min_win_pos)) = tail_plan
        else {
            if let Some(p) = self.slot_enc_min_win_pos.get_mut(seq_slot) {
                *p = jump.suffix_end;
            }
            if let Some(p) = self.slot_dec_min_win_pos.get_mut(seq_slot) {
                *p = jump.suffix_end;
            }
            self.stream.sync()?;
            return Ok(());
        };

        if n_tokens > 0 {
            let new_start = jump.suffix_end - n_tokens;
            upload_cacheslide_window_ring_h2d(
                &mut self.scratch.window_kv,
                &window_kv,
                (target_layers, max_b, seq_slot),
                (new_start, n_tokens),
                s,
                "cacheslide_win_h2d",
            )?;
            self.rope_shift_backbone_window_local(
                target_layers,
                seq_slot,
                new_start,
                n_tokens,
                jump.delta,
            )?;
            if let (Some(dsp), Some(mtp_buf)) = (self.dspark.as_mut(), mtp_window_kv.as_ref()) {
                upload_cacheslide_window_ring_h2d(
                    &mut dsp.window_kv,
                    mtp_buf,
                    (ds41::NUM_MTP_LAYERS, max_b, seq_slot),
                    (new_start, n_tokens),
                    s,
                    "cacheslide_mtp_h2d",
                )?;
                check_cuda(
                    // SAFETY: `dsp.window_kv` has `NUM_MTP_LAYERS` layers and `seq_slot < max_b`.
                    unsafe {
                        ffi::ds_rope_shift_window_mxfp8(
                            dsp.window_kv.as_mut_ptr(),
                            count_i32(max_b),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(ds41::NUM_MTP_LAYERS),
                            count_i32(seq_slot),
                            count_i32(new_start),
                            count_i32(n_tokens),
                            self.rope_cos_sin_sw.as_ptr(),
                            abs_delta,
                            sign,
                            s,
                        )
                    },
                    "cacheslide_rope_shift_mtp_sw",
                )?;
            }
        }
        if let Some(p) = self.slot_enc_min_win_pos.get_mut(seq_slot) {
            *p = 0;
        }
        if let Some(p) = self.slot_dec_min_win_pos.get_mut(seq_slot) {
            *p = dec_min_win_pos;
        }
        self.stream.sync()?;
        drop(window_kv);
        drop(mtp_window_kv);
        Ok(())
    }

    /// Notifies the adaptive `DSpark` controller that a fresh single-stream (`B=1`) request has
    /// been admitted so a low-acceptance tail from a prior request does not carry over.
    pub fn on_new_b1_request(&mut self) {
        self.dspark_controller.on_new_b1_request();
    }

    /// Fast boot warmup: capture ONLY the critical-path `B=1` + `DSpark` `draft`/`B=6` graphs
    /// (~0.3s with disk-cached cuBLASLt!), and enqueue all remaining batch/prefill graphs to warm
    /// incrementally on idle scheduler ticks *after* the HTTP server is already serving traffic!
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn warmup_real_b1(&mut self) -> Result<()> {
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let max_b = self.scratch.max_batch.min(16);
        let dspark_max_k = crate::dspark_control::dspark_max_k_env();
        self.in_warmup = true;
        let warmup_res: Result<()> = (|| {
            if self.dp_attn_enabled {
                // Pre-capture B=1, DSpark draft (greedy + prob), and B={2,3,4,5,6} (+ B=8 when K=7)
                // verify CUDA graphs across EVERY DP rank (`slot = 0..ep_size`) so the first C=1
                // requests never pay a ~350 ms cold capture or poison `DsparkController::costs_us`!
                for owner in 0..self.ep_size {
                    let slot = count_i32(owner);
                    let _ = self.forward_real_step(
                        &[ds41::BOS_TOKEN_ID],
                        &[0],
                        &[slot],
                        &[[pad, pad, pad]],
                        &[0.0],
                        &[1.0],
                        &mut rng,
                    )?;
                    if self.dspark.is_some() && max_b >= 6 {
                        let _ = self.dspark_draft_5(slot, 0, ds41::BOS_TOKEN_ID)?;
                        let _ = self.dspark_draft_5_prob(
                            slot,
                            0,
                            ds41::BOS_TOKEN_ID,
                            0.6,
                            0.95,
                            &mut rng,
                        )?;
                        let _ = self.forward_real_verify_prob_b6(
                            &[ds41::BOS_TOKEN_ID; 6],
                            &[1, 2, 3, 4, 5, 6],
                            &[slot; 6],
                            &[[pad, pad, pad]; 6],
                            1.0,
                            1.0,
                            &mut rng,
                        )?;
                        // Pre-capture ALL legal greedy DSpark verify widths (`B in {2, 3, 4, 5, 6}`)
                        // across every DP rank so C=1 never hits a cold CUDA Graph capture on width narrowing!
                        for b_w in [2usize, 3, 4, 5, 6] {
                            let tids = [ds41::BOS_TOKEN_ID; 6];
                            let pos = [1i32, 2, 3, 4, 5, 6];
                            let slots = [slot; 6];
                            let hists = [[pad, pad, pad]; 6];
                            let temps = [0.0f32; 6];
                            let top_ps = [1.0f32; 6];
                            let _ = self.forward_real_step(
                                &tids[..b_w],
                                &pos[..b_w],
                                &slots[..b_w],
                                &hists[..b_w],
                                &temps[..b_w],
                                &top_ps[..b_w],
                                &mut rng,
                            )?;
                        }
                        for k_w in [7usize, 9, 11] {
                            let b_w = k_w + 1;
                            if dspark_max_k >= k_w && max_b >= b_w {
                                let tids = vec![ds41::BOS_TOKEN_ID; b_w];
                                let pos: Vec<i32> = (1..=b_w).map(count_i32).collect();
                                let slots = vec![slot; b_w];
                                let hists = vec![[pad, pad, pad]; b_w];
                                let temps = vec![0.0f32; b_w];
                                let top_ps = vec![1.0f32; b_w];
                                let _ = self.dspark_draft_k(slot, 0, ds41::BOS_TOKEN_ID, k_w)?;
                                let _ = self.dspark_draft_k_prob(
                                    slot,
                                    0,
                                    ds41::BOS_TOKEN_ID,
                                    0.6,
                                    0.95,
                                    &mut rng,
                                    k_w,
                                    None,
                                )?;
                                let _ = self.forward_real_verify_prob_k(
                                    k_w, &tids, &pos, &slots, &hists, 1.0, 1.0, &mut rng,
                                )?;
                                let _ = self.forward_real_step(
                                    &tids, &pos, &slots, &hists, &temps, &top_ps, &mut rng,
                                )?;
                            }
                        }
                    }
                }
                // Warm ONE short `skip_lm_head = true` DP prefill step (`local_b = 16 > 8` per rank,
                // `b_global = 16 * ep_size >= 16`) so `warm_dp_cublaslt_plans_on` / `cuLibraryLoadData`
                // for packed-MXFP8 short prefill runs during boot warmup instead of stalling Request #0!
                let dp_max = self.dp_scratch.as_ref().map_or(0, |d| d.max_global_b);
                let ep_n = self.ep_size.max(1);
                let pb_per_rank = self.scratch.max_batch.min(dp_max / ep_n).min(16);
                if pb_per_rank >= 2 {
                    let total = pb_per_rank * ep_n;
                    let tids = vec![ds41::BOS_TOKEN_ID; total];
                    let mut pos = Vec::with_capacity(total);
                    let mut slots = Vec::with_capacity(total);
                    for owner in 0..ep_n {
                        let slot = count_i32(owner);
                        for p in 0..pb_per_rank {
                            pos.push(count_i32(p));
                            slots.push(slot);
                        }
                    }
                    let hists = vec![[pad, pad, pad]; total];
                    self.forward_real_prefill_step(&tids, &pos, &slots, &hists)?;
                }
            } else {
                let _ = self.forward_real_step(
                    &[ds41::BOS_TOKEN_ID],
                    &[0],
                    &[0],
                    &[[pad, pad, pad]],
                    &[0.0],
                    &[1.0],
                    &mut rng,
                )?;
                if self.dspark.is_some() && max_b >= 6 {
                    self.dspark_seed_kv(0, 0, 1)?;
                    self.dspark_seed_kv(0, 0, 6)?;
                    let _ = self.dspark_draft_5(0, 0, ds41::BOS_TOKEN_ID)?;
                    let _ =
                        self.dspark_draft_5_prob(0, 0, ds41::BOS_TOKEN_ID, 0.6, 0.95, &mut rng)?;
                    let _ = self.forward_real_verify_prob_b6(
                        &[ds41::BOS_TOKEN_ID; 6],
                        &[1, 2, 3, 4, 5, 6],
                        &[0; 6],
                        &[[pad, pad, pad]; 6],
                        1.0,
                        1.0,
                        &mut rng,
                    )?;
                    let _ = self.forward_real_step(
                        &[ds41::BOS_TOKEN_ID; 6],
                        &[1, 2, 3, 4, 5, 6],
                        &[0; 6],
                        &[[pad, pad, pad]; 6],
                        &[0.0; 6],
                        &[1.0; 6],
                        &mut rng,
                    )?;
                    for k_w in [7usize, 9, 11] {
                        let b_w = k_w + 1;
                        if dspark_max_k >= k_w && max_b >= b_w {
                            let tids = vec![ds41::BOS_TOKEN_ID; b_w];
                            let pos: Vec<i32> = (1..=b_w).map(count_i32).collect();
                            let slots = vec![0i32; b_w];
                            let hists = vec![[pad, pad, pad]; b_w];
                            let temps = vec![0.0f32; b_w];
                            let top_ps = vec![1.0f32; b_w];
                            self.dspark_seed_kv(0, 0, b_w)?;
                            let _ = self.dspark_draft_k(0, 0, ds41::BOS_TOKEN_ID, k_w)?;
                            let _ = self.dspark_draft_k_prob(
                                0,
                                0,
                                ds41::BOS_TOKEN_ID,
                                0.6,
                                0.95,
                                &mut rng,
                                k_w,
                                None,
                            )?;
                            let _ = self.forward_real_verify_prob_k(
                                k_w, &tids, &pos, &slots, &hists, 1.0, 1.0, &mut rng,
                            )?;
                            let _ = self.forward_real_step(
                                &tids, &pos, &slots, &hists, &temps, &top_ps, &mut rng,
                            )?;
                        }
                    }
                }
            }
            Ok(())
        })();
        self.in_warmup = false;
        warmup_res?;
        if self.dp_attn_enabled {
            for owner in 0..self.ep_size {
                self.reset_slot_prefix_blocks(owner);
            }
        } else {
            self.reset_slot_prefix_blocks(0);
        }

        // Queue remaining CUDA graphs & prefill strip cuBLASLt shapes for post-boot idle warming!
        self.idle_warmup_queue.clear();
        if self.dp_attn_enabled {
            self.flush_pending_dspark_seed()?;
            self.stream.sync()?;
            self.reset_slot_prefix_blocks(0);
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
            return Ok(());
        }
        if let Some(ref dsp) = self.dspark {
            for &sb in &[2usize, 3, 4, 5, 8, 16] {
                if sb <= max_b && !dsp.seed_graphs.contains_key(&sb) {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::DsparkSeed(sb));
                }
            }
        }
        for &wb in &[12usize, 15, 16, 8, 2, 3, 4, 5, 7, 9, 10, 11, 13, 14] {
            if wb <= max_b && !self.real_graphs.contains_key(&wb) {
                self.idle_warmup_queue
                    .push_back(IdleWarmupTask::DecodeGraph(wb));
            }
        }
        for &pb in &[1usize, 2, 4, 8, 16] {
            if pb <= max_b {
                self.idle_warmup_queue
                    .push_back(IdleWarmupTask::PrefillSmallGraph(pb));
            }
        }
        if let Some(max_pm) = self.prefill_scratch.as_ref().map(|p| p.max_m) {
            for &pm in &[8192usize, 4096, 2048, 1024, 512, 256, 128, 64] {
                if pm <= max_pm {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::PrefillLargeStrip(pm));
                }
            }
        }

        self.stream.sync()?;
        if let Some(ref mut ps) = self.prefill_scratch {
            for bank in &mut ps.input_banks {
                bank.in_flight = false;
            }
            for slot in &mut ps.group_slots {
                slot.input_bank.in_flight = false;
            }
            ps.input_bank_idx = 0;
            ps.prefetched_engram = None;
        }
        self.flush_pending_win_blocks()?;
        self.prefill_swap_tick = 0;
        self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        self.scratch.d_layer_used_mask.as_mut_slice().fill(0);
        for layer in &mut self.layers {
            layer.uva_miss_hits.fill(0);
            layer.expert_activity.fill(0);
            layer.expert_last_seen.fill(0);
        }
        if let Some(ref mut dsp) = self.dspark {
            dsp.window_kv.zero_async(&self.stream)?;
        }
        self.scratch.window_kv.zero_async(&self.stream)?;
        // Demand-paged ATS compress_kv / index_k are strictly write-before-read from pos=0.
        for buf in &mut self.scratch.comp_kv_state {
            buf.zero_async(&self.stream)?;
        }
        for buf in &mut self.scratch.comp_sc_state {
            buf.zero_async(&self.stream)?;
        }
        self.stream.sync()?;
        Ok(())
    }

    #[inline]
    /// Reports whether a deferred post-boot graph warmup item is still queued.
    pub fn has_pending_idle_warmup(&self) -> bool {
        !self.idle_warmup_queue.is_empty()
    }

    /// Execute ONE deferred post-boot warmup item (~25-40 ms) while the scheduler is idle.
    /// Immediately preemptible between items when any HTTP request arrives.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn warmup_next_idle_task(&mut self) -> Result<bool> {
        let Some(task) = self.idle_warmup_queue.pop_front() else {
            return Ok(false);
        };
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        self.in_warmup = true;
        let res: Result<()> = match task {
            IdleWarmupTask::DsparkSeed(sb) => self.dspark_seed_kv(0, 0, sb),
            IdleWarmupTask::DecodeGraph(wb) => {
                if self.real_graphs.contains_key(&wb) {
                    Ok(())
                } else {
                    let tids = vec![ds41::BOS_TOKEN_ID; wb];
                    let pos: Vec<i32> = (0..count_i32(wb)).collect();
                    let slots = vec![0i32; wb];
                    let hists = vec![[pad, pad, pad]; wb];
                    let temps = vec![0.0f32; wb];
                    let top_ps = vec![1.0f32; wb];
                    self.forward_real_step(&tids, &pos, &slots, &hists, &temps, &top_ps, &mut rng)
                        .map(|_| ())
                }
            }
            IdleWarmupTask::PrefillSmallGraph(pb) => {
                if self.real_prefill_graphs.contains_key(&pb) {
                    Ok(())
                } else {
                    let tids = vec![ds41::BOS_TOKEN_ID; pb];
                    let pos: Vec<i32> = (0..count_i32(pb)).collect();
                    let slots = vec![0i32; pb];
                    let hists = vec![[pad, pad, pad]; pb];
                    self.forward_real_prefill_step(&tids, &pos, &slots, &hists)
                }
            }
            IdleWarmupTask::PrefillLargeStrip(pm) => {
                let tids = vec![ds41::BOS_TOKEN_ID; pm];
                self.forward_real_prefill_large(
                    0,
                    0,
                    &tids,
                    None,
                    [pad, pad, pad],
                    0.0,
                    1.0,
                    true,
                    pm,
                    None,
                    None,
                    &mut rng,
                )
                .map(|_| ())
            }
        };
        self.in_warmup = false;
        self.flush_async_prefill()?;
        self.reset_slot_prefix_blocks(0);
        self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        self.scratch.d_layer_used_mask.as_mut_slice().fill(0);
        res?;
        Ok(true)
    }

    /// Per-op microsecond breakdown of Layer 0 for exact bottleneck localization.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Profiles the Layer-0 launcher sequence at batch `b` and returns the per-step microsecund
    /// timings.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of the timed launchers and of the stream syncronisation.
    ///
    /// # Panics
    ///
    /// Panics when `b` leaves `1..=max_batch`, or when the runner was not fully loaded.
    pub fn profile_layer0(&mut self, b: usize) -> Result<Vec<(&'static str, f64)>> {
        let tids = vec![100u32; b];
        let pos = vec![64i32; b];
        // Warmup once
        let _ = self.forward_step(&tids, &pos)?;

        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = self.stream.raw();
        let layer = &self.layers[0];
        let iters = 20usize;

        let mut out = Vec::new();
        let pos_uva = self.step_arena.alloc_slice_copy(&pos).expect("arena");
        let mut win_idxs = self.step_arena.new_vec_with_capacity::<i32>(b * 8);
        for _ in 0..b {
            for t in 0..8 {
                win_idxs.push(t);
            }
        }

        macro_rules! time_op {
            ($label:expr, $body:expr) => {{
                self.stream.sync()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    // SAFETY: each timed kernel receives the live buffers of its bench case, which outlive the timing loop, and runs on the stream they were created on.
                    check_cuda(unsafe { $body }, $label)?;
                }
                self.stream.sync()?;
                out.push(($label, t0.elapsed().as_secs_f64() * 1e6 / size_f64(iters)));
            }};
        }

        time_op!(
            "hc_attn_sinkhorn",
            ffi::ds_hc_mixes_sinkhorn_bf16(
                self.scratch.h_hc.as_ptr(),
                layer.hc_attn_fn.as_ptr(),
                layer.hc_attn_scale.as_ptr(),
                layer.hc_attn_base.as_ptr(),
                self.scratch.next_pre_mix.as_mut_ptr(),
                self.scratch.post_mix.as_mut_ptr(),
                self.scratch.comb_mix.as_mut_ptr(),
                count_i32(b),
                d,
                hc,
                count_i32(ds41::HC_SINKHORN_ITERS),
                ds41::RMS_NORM_EPS,
                ds41::HC_EPS,
                s,
            )
        );
        time_op!(
            "hc_pre",
            ffi::ds_hc_pre_bf16(
                self.scratch.h_hc.as_ptr(),
                self.scratch.pre_mix.as_ptr(),
                self.scratch.h_flat.as_mut_ptr(),
                count_i32(b),
                d,
                hc,
                s,
            )
        );
        time_op!(
            "rmsnorm",
            ffi::ds_rmsnorm_bf16(
                self.scratch.h_flat.as_ptr(),
                layer.attn_norm.as_ptr(),
                self.scratch.h_norm.as_mut_ptr(),
                count_i32(b),
                d,
                ds41::RMS_NORM_EPS,
                s,
            )
        );
        time_op!(
            "wq_a_kv_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.h_norm.as_ptr(),
                layer.wq_a_kv.weight.as_ptr(),
                layer.wq_a_kv.scale_swizzled.as_ptr(),
                self.scratch.qr.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.wq_a_kv.n),
                count_i32(layer.wq_a_kv.k),
                s,
            )
        );
        if let Some(nv) = layer.wq_b.nvfp4_for_m(b) {
            time_op!(
                "wq_b_lt",
                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                    self.scratch.qr.as_ptr(),
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    self.scratch.q.as_mut_ptr(),
                    count_i32(b),
                    count_i32(layer.wq_b.n),
                    count_i32(layer.wq_b.k),
                    nv.alpha,
                    s,
                )
            );
        } else {
            time_op!(
                "wq_b_lt",
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    self.scratch.qr.as_ptr(),
                    layer.wq_b.weight.as_ptr(),
                    layer.wq_b.scale_swizzled.as_ptr(),
                    self.scratch.q.as_mut_ptr(),
                    count_i32(b),
                    count_i32(layer.wq_b.n),
                    count_i32(layer.wq_b.k),
                    s,
                )
            );
        }
        time_op!(
            "sparse_mla_8",
            ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16(
                self.scratch.q.as_ptr(),
                self.scratch.window_kv.as_ptr(),
                std::ptr::null(),
                self.scratch.d_seq_slots.as_ptr(),
                layer.attn_sink.as_ptr(),
                win_idxs.as_ptr(),
                self.rope_cos_sin_sw.as_ptr(),
                self.scratch.d_pos_ids.as_ptr(),
                self.scratch.attn_out.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::NUM_ATTENTION_HEADS),
                count_i32(ds41::HEAD_DIM),
                count_i32(ds41::QK_ROPE_HEAD_DIM),
                count_i32(WINDOW_RING_CAP),
                0,
                8,
                size_f32(ds41::HEAD_DIM).sqrt().recip(),
                s,
            )
        );
        time_op!(
            "grouped_wo_a_lt",
            ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                self.scratch.attn_out.as_ptr(),
                layer.wo_a.weight.as_ptr(),
                layer.wo_a.scale_swizzled.as_ptr(),
                self.scratch.o_lora.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::O_GROUPS),
                count_i32(ds41::O_LORA_RANK),
                count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                s,
            )
        );
        if let Some(nv) = layer.wo_b.nvfp4_for_m(b) {
            time_op!(
                "wo_b_lt",
                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                    self.scratch.o_lora.as_ptr(),
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    self.scratch.sub_out.as_mut_ptr(),
                    count_i32(b),
                    count_i32(layer.wo_b.n),
                    count_i32(layer.wo_b.k),
                    nv.alpha,
                    s,
                )
            );
        } else {
            time_op!(
                "wo_b_lt",
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    self.scratch.o_lora.as_ptr(),
                    layer.wo_b.weight.as_ptr(),
                    layer.wo_b.scale_swizzled.as_ptr(),
                    self.scratch.sub_out.as_mut_ptr(),
                    count_i32(b),
                    count_i32(layer.wo_b.n),
                    count_i32(layer.wo_b.k),
                    s,
                )
            );
        }
        time_op!(
            "hc_post",
            ffi::ds_hc_post_bf16(
                self.scratch.sub_out.as_ptr(),
                self.scratch.h_hc.as_ptr(),
                self.scratch.post_mix.as_ptr(),
                self.scratch.comb_mix.as_ptr(),
                self.scratch.h_hc_alt.as_mut_ptr(),
                count_i32(b),
                d,
                hc,
                s,
            )
        );
        time_op!(
            "moe_gate_lt",
            ffi::ds_cublaslt_bf16_gemm_f32(
                self.scratch.h_norm.as_ptr(),
                layer.gate_weight.as_ptr(),
                self.scratch.gate_logits.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::N_ROUTED_EXPERTS),
                d,
                s,
            )
        );
        if let Some(nv) = layer.shared_w13.nvfp4_for_m(b) {
            time_op!(
                "shared_w13_lt",
                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                    self.scratch.h_norm.as_ptr(),
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    self.scratch.ffn_gate.as_mut_ptr(),
                    count_i32(b),
                    count_i32(layer.shared_w13.n),
                    count_i32(layer.shared_w13.k),
                    nv.alpha,
                    s,
                )
            );
        } else {
            time_op!(
                "shared_w13_lt",
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    self.scratch.h_norm.as_ptr(),
                    layer.shared_w13.weight.as_ptr(),
                    layer.shared_w13.scale_swizzled.as_ptr(),
                    self.scratch.ffn_gate.as_mut_ptr(),
                    count_i32(b),
                    count_i32(layer.shared_w13.n),
                    count_i32(layer.shared_w13.k),
                    s,
                )
            );
        }
        if let Some(nv) = layer.shared_w2.nvfp4_for_m(b) {
            time_op!(
                "shared_w2_lt",
                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                    self.scratch.ffn_act.as_ptr(),
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    self.scratch.sub_out.as_mut_ptr(),
                    count_i32(b),
                    count_i32(layer.shared_w2.n),
                    count_i32(layer.shared_w2.k),
                    nv.alpha,
                    s,
                )
            );
        } else {
            time_op!(
                "shared_w2_lt",
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    self.scratch.ffn_act.as_ptr(),
                    layer.shared_w2.weight.as_ptr(),
                    layer.shared_w2.scale_swizzled.as_ptr(),
                    self.scratch.sub_out.as_mut_ptr(),
                    count_i32(b),
                    count_i32(layer.shared_w2.n),
                    count_i32(layer.shared_w2.k),
                    s,
                )
            );
        }
        let n_loaded = count_i32(layer.n_routed_experts);
        time_op!(
            "moe_grouped_mxfp4",
            ffi::ds_moe_grouped_mxfp4_forward(
                self.scratch.h_norm.as_ptr(),
                layer.expert_ptr_table.as_ptr(),
                self.scratch.moe_indices.as_ptr(),
                self.scratch.moe_weights.as_ptr(),
                self.scratch.moe_act.as_mut_ptr(),
                self.scratch.sub_out_f32.as_mut_ptr(),
                self.scratch.moe_w2_partial_f32.as_mut_ptr(),
                self.scratch.moe_group_ws.as_mut_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                n_loaded,
                d,
                count_i32(self.expert_layout.local_inter),
                ds41::SWIGLU_LIMIT,
                s,
            )
        );
        drop(win_idxs);
        let _ = pos_uva;
        self.step_arena.reset();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        L1PrefixSelection, PrefixSnapshot, PrefixView, UnpackedPrefixBounce, make_promotion_room,
        select_l1_prefix, unpack_prefix_bounce_snapshot,
    };
    use crate::alined::alined_slice_mut;
    use crate::model::paged_kv::{KvPageTableCore, PageEnsureResult};
    use crate::prefix_policy::PrefixSnapshotKind;

    #[test]
    fn l1_owners_follow_the_evicted_slot_and_its_replacement() {
        let index = super::DpL1PrefixIndex::new();
        let a = [1; 193];
        let mut b = a;
        b[64] = 2;
        let mut c = a;
        c[128] = 3;
        for (slot, branch) in [&a, &b, &c].into_iter().enumerate() {
            index.register(1, slot, branch, None);
        }
        index.unregister(1, 1, 2);
        assert_eq!(index.query_owners(&a, None)[1], 192);
        assert_eq!(index.query_owners(&b, None)[1], 64);
        assert_eq!(index.query_owners(&c, None)[1], 192);
        // C moved into B's slot.
        index.unregister(1, 1, 1);
        assert_eq!(index.query_owners(&c, None)[1], 128);
        assert_eq!(index.query_owners(&a, None)[1], 192);
    }

    #[test]
    fn l1_owners_keep_a_live_sibling_with_identical_complete_blocks() {
        let index = super::DpL1PrefixIndex::new();
        let a = [1; 129];
        let mut b = a;
        b[128] = 2;
        index.register(0, 0, &a, Some("tenant"));
        index.register(0, 1, &b, Some("tenant"));
        index.unregister(0, 0, 1);
        assert_eq!(index.query_owners(&b, Some("tenant"))[0], 128);
        assert_eq!(index.query_owners(&b, None)[0], 0);
        index.unregister(0, 0, 0);
        assert_eq!(index.query_owners(&b, Some("tenant"))[0], 0);
    }

    #[test]
    fn promotion_eviction_invalidates_stale_l1_selection_across_tenants_and_oob() {
        struct MockState {
            snaps: Vec<PrefixSnapshot>,
            free: [usize; 4],
            victim_queue: Vec<usize>,
        }

        let prompt = PrefixView {
            tokens: &[1; 193],
            images: &[],
            salt: Some("tenant-a"),
        };

        // Case 1: evicting the matched slot swaps a different tenant's snapshot into `best_idx`.
        // Case 2: evicting slot 0 moves the last-slot match, leaving `best_idx` out of bounds.
        for (match_slot, victim_slot) in [(0usize, 0usize), (2usize, 0usize)] {
            let mut snaps = Vec::from([128, 128, 128].map(text_snapshot));
            for (i, snap) in snaps.iter_mut().enumerate() {
                snap.cache_salt = Some(if i == match_slot {
                    "tenant-a".into()
                } else {
                    "tenant-b".into()
                });
            }
            let (idx, len, exact, enc_replay) = select_l1_prefix(&snaps, prompt);
            assert_eq!(idx, Some(match_slot));
            let mut sel = L1PrefixSelection {
                idx,
                len,
                exact,
                enc_replay,
            };
            let mut state = MockState {
                snaps,
                free: [1, 4, 4, 4],
                victim_queue: vec![victim_slot],
            };
            let has_room = make_promotion_room(
                &mut state,
                &[2, 2, 2, 2],
                &mut sel,
                |s, src| s.free[src],
                |s| {
                    let Some(v) = s.victim_queue.pop() else {
                        return false;
                    };
                    let _ = s.snaps.swap_remove(v);
                    s.free[0] += 1;
                    true
                },
            );
            assert!(has_room);
            assert_eq!(
                sel,
                L1PrefixSelection {
                    idx: None,
                    len: 0,
                    exact: false,
                    enc_replay: false,
                },
                "eviction must clear saved L1 selection so failed promotion cannot restore a wrong-salt or OOB slot"
            );
        }
    }

    #[test]
    fn promotion_room_clears_selection_on_partial_eviction_and_keeps_when_unmutated() {
        struct MockState {
            snaps: Vec<PrefixSnapshot>,
            free: [usize; 4],
            victim_queue: Vec<usize>,
        }

        let prompt = PrefixView {
            tokens: &[1; 193],
            images: &[],
            salt: Some("tenant-a"),
        };

        // Failed room acquisition after an eviction must still leave selection cleared.
        let mut snaps = Vec::from([128, 128].map(text_snapshot));
        snaps[0].cache_salt = Some("tenant-a".into());
        snaps[1].cache_salt = Some("tenant-b".into());
        let (idx, len, exact, enc_replay) = select_l1_prefix(&snaps, prompt);
        let mut sel = L1PrefixSelection {
            idx,
            len,
            exact,
            enc_replay,
        };
        let mut state = MockState {
            snaps,
            free: [0, 4, 4, 4],
            victim_queue: vec![0],
        };
        let has_room = make_promotion_room(
            &mut state,
            &[4, 2, 2, 2],
            &mut sel,
            |s, src| s.free[src],
            |s| {
                let Some(v) = s.victim_queue.pop() else {
                    return false;
                };
                let _ = s.snaps.swap_remove(v);
                s.free[0] += 1;
                true
            },
        );
        assert!(!has_room);
        assert_eq!(sel.idx, None);

        // No eviction needed -> original L1 hit stays intact if upload later fails.
        let mut snaps = Vec::from([128, 128].map(text_snapshot));
        snaps[1].cache_salt = Some("tenant-a".into());
        let (idx, len, exact, enc_replay) = select_l1_prefix(&snaps, prompt);
        let original = L1PrefixSelection {
            idx,
            len,
            exact,
            enc_replay,
        };
        let mut sel = original;
        let mut state = MockState {
            snaps,
            free: [4, 4, 4, 4],
            victim_queue: vec![],
        };
        let has_room = make_promotion_room(
            &mut state,
            &[2, 2, 2, 2],
            &mut sel,
            |s, src| s.free[src],
            |_| unreachable!("no eviction needed when free >= need"),
        );
        assert!(has_room);
        assert_eq!(sel, original);
    }

    fn text_snapshot(len: usize) -> PrefixSnapshot {
        PrefixSnapshot {
            prefix_tokens: vec![1; len],
            prefix_images: vec![],
            engram_hist: [0; 3],
            window_kv: vec![],
            mtp_window_kv: None,
            window_blocks: vec![],
            kv_pages: std::array::from_fn(|_| vec![]),
            comp_kv_state: vec![],
            comp_sc_state: vec![],
            approx_bytes: 0,
            last_used: 0,
            hit_count: 0,
            kind: PrefixSnapshotKind::TurnTail,
            cache_salt: None,
            shift_generation: 0,
        }
    }

    #[test]
    fn l1_restore_preserves_slot_after_skips_and_reserves_last_token() {
        let prompt = PrefixView {
            tokens: &[1; 257],
            images: &[],
            salt: None,
        };
        let snaps = [128, 64, 96, 257, 192, 256].map(text_snapshot);
        // A full prompt match is partial because the last token must be replayed.
        assert_eq!(
            select_l1_prefix(&snaps[..5], prompt),
            (Some(3), 256, false, false)
        );
        assert_eq!(
            select_l1_prefix(&snaps, prompt),
            (Some(5), 256, true, false)
        );
    }

    #[test]
    fn l1_restore_keeps_encoder_replay_until_an_exact_tie() {
        let prompt = PrefixView {
            tokens: &[1; 512],
            images: &[],
            salt: None,
        };
        // Start the tail ring at 320, after the window needed for position 416.
        let len = super::WINDOW_RING_CAP + 320;
        let mut snaps = [128, 96, len, 224, 288, 288].map(text_snapshot);
        snaps[2].prefix_tokens[416] = 2;
        snaps[4].cache_salt = Some("other".into());
        assert_eq!(
            select_l1_prefix(&snaps[..5], prompt),
            (Some(2), 288, false, true)
        );
        assert_eq!(
            select_l1_prefix(&snaps, prompt),
            (Some(5), 288, true, false)
        );
        snaps[4].cache_salt = None;
        assert_eq!(
            select_l1_prefix(&snaps, prompt),
            (Some(4), 288, true, false)
        );
    }

    /// Build a deterministic synthetic bounce buffer matching `save_prefix_snapshot`'s layout:
    /// `[window_kv (win_total)] [mtp_window_kv (mtp_total)] [3 x (comp_kv_state, comp_sc_state)]`.
    fn make_synthetic_bounce(
        win_total: usize,
        mtp_total: usize,
        st_elems: usize,
        seed: u8,
    ) -> Vec<u8> {
        let st_bytes = st_elems * 4;
        let total = win_total + mtp_total + 6 * st_bytes;
        let mut buf = vec![0u8; total];
        for (i, b) in buf[..win_total].iter_mut().enumerate() {
            *b = seed.wrapping_add(u8::try_from(i % 251).expect("mod 251 fits u8"));
        }
        for (i, b) in buf[win_total..win_total + mtp_total].iter_mut().enumerate() {
            *b = seed
                .wrapping_mul(3)
                .wrapping_add(u8::try_from(i % 241).expect("mod 241 fits u8"));
        }
        let st_base = win_total + mtp_total;
        for src in 0..3 {
            let pair = &mut buf[st_base + (2 * src) * st_bytes..st_base + (2 * src + 2) * st_bytes];
            let (kv_raw, scale_raw) = pair.split_at_mut(st_bytes);
            let kv_sl = alined_slice_mut(kv_raw).expect("aligned kv");
            let sc_sl = alined_slice_mut(scale_raw).expect("aligned sc");
            for i in 0..st_elems {
                let s_val =
                    f32::from(seed) + f32::from(u16::try_from(src * 100 + i).expect("small"));
                kv_sl[i] = s_val * 0.25;
                sc_sl[i] = -s_val * 0.125;
            }
        }
        buf
    }

    #[test]
    fn unpack_prefix_bounce_snapshot_preserves_exact_bytes_and_comp_state() {
        let win_total = 128;
        let mtp_total = 64;
        let st_elems = 16;
        let bounce = make_synthetic_bounce(win_total, mtp_total, st_elems, 7);

        let UnpackedPrefixBounce {
            window_kv: win,
            mtp_window_kv: mtp,
            comp_kv_state: kvs,
            comp_sc_state: scs,
        } = unpack_prefix_bounce_snapshot(&bounce, win_total, mtp_total, Some(mtp_total), st_elems)
            .expect("unpack with mtp");
        assert_eq!(win.as_slice(), &bounce[..win_total]);
        assert_eq!(
            mtp.as_deref(),
            Some(&bounce[win_total..win_total + mtp_total])
        );
        assert_eq!(kvs.len(), 3);
        assert_eq!(scs.len(), 3);
        for src in 0..3 {
            for i in 0..st_elems {
                let s_val = 7.0 + f32::from(u16::try_from(src * 100 + i).expect("small"));
                assert_eq!(kvs[src][i].to_bits(), (s_val * 0.25).to_bits());
                assert_eq!(scs[src][i].to_bits(), (-s_val * 0.125).to_bits());
            }
        }

        let UnpackedPrefixBounce {
            window_kv: win_no_mtp,
            mtp_window_kv: mtp_none,
            ..
        } = unpack_prefix_bounce_snapshot(&bounce, win_total, mtp_total, None, st_elems)
            .expect("unpack without mtp");
        assert_eq!(win_no_mtp, win);
        assert!(mtp_none.is_none());
    }

    /// Pure-CPU harness mirroring `Gb300ModelRunner`'s async `save_prefix_snapshot` lifecycle
    /// (`PendingPrefixSave` + `KvPageTableCore` fork-on-write + `unpack_prefix_bounce_snapshot`) so
    /// all barrier points and race-freedom invariants are deterministically verified without GPU.
    struct AsyncPrefixSaveHarness {
        paged_kv: KvPageTableCore,
        page_table: Vec<i32>,
        bounce: Vec<u8>,
        d2h_complete: bool,
        stream_waits: Vec<usize>,
        flushes: usize,
        pending: Option<PendingTestSave>,
        cache: Vec<SavedTestSnap>,
    }

    struct PendingTestSave {
        seq_slot: usize,
        prefix_tokens: Vec<u32>,
        kind: PrefixSnapshotKind,
        win_total: usize,
        mtp_total: usize,
        st_elems: usize,
        has_mtp: bool,
        kv_pages: Vec<u32>,
        stream_waited: bool,
    }

    struct SavedTestSnap {
        prefix_tokens: Vec<u32>,
        window_kv: Vec<u8>,
        mtp_window_kv: Option<Vec<u8>>,
        comp_kv_state: Vec<Vec<f32>>,
        comp_sc_state: Vec<Vec<f32>>,
        kv_pages: Vec<u32>,
    }

    impl AsyncPrefixSaveHarness {
        fn new(max_slots: usize, max_logical_pages: usize, phys_pages: usize) -> Self {
            Self {
                paged_kv: KvPageTableCore::new(max_slots, max_logical_pages, phys_pages, 0)
                    .expect("init page table"),
                page_table: vec![-1; max_slots * max_logical_pages],
                bounce: Vec::new(),
                d2h_complete: false,
                stream_waits: Vec::new(),
                flushes: 0,
                pending: None,
                cache: Vec::new(),
            }
        }

        fn cache_len(&self) -> usize {
            self.cache.len() + usize::from(self.pending.is_some())
        }

        fn ensure_writable(&mut self, slot: usize, lp: usize) -> PageEnsureResult {
            self.paged_kv
                .ensure_writable_page(&mut self.page_table, slot, lp)
        }

        fn wait_stream_for_slot(&mut self, seq_slot: usize) {
            if let Some(ref mut p) = self.pending
                && p.seq_slot == seq_slot
                && !p.stream_waited
            {
                self.stream_waits.push(seq_slot);
                p.stream_waited = true;
            }
        }

        fn flush_pending(&mut self) -> bool {
            let Some(p) = self.pending.take() else {
                return false;
            };
            self.d2h_complete = true;
            self.flushes += 1;
            let UnpackedPrefixBounce {
                window_kv,
                mtp_window_kv,
                comp_kv_state,
                comp_sc_state,
            } = unpack_prefix_bounce_snapshot(
                &self.bounce,
                p.win_total,
                p.mtp_total,
                p.has_mtp.then_some(p.mtp_total),
                p.st_elems,
            )
            .expect("unpack synthetic bounce");
            let _ = p.kind;
            self.cache.push(SavedTestSnap {
                prefix_tokens: p.prefix_tokens,
                window_kv,
                mtp_window_kv,
                comp_kv_state,
                comp_sc_state,
                kv_pages: p.kv_pages,
            });
            true
        }

        fn poll_pending(&mut self) -> bool {
            if self.pending.is_none() || !self.d2h_complete {
                return false;
            }
            self.flush_pending()
        }

        fn save_async(&mut self, seq_slot: usize, prefix_tokens: &[u32], seed: u8) {
            self.flush_pending();
            let comp_len = prefix_tokens.len();
            let kv_pages = self
                .paged_kv
                .save_snapshot_pages(&self.page_table, seq_slot, comp_len)
                .expect("retain snapshot pages");
            let win_total = 128;
            let mtp_total = 64;
            let st_elems = 8;
            self.bounce = make_synthetic_bounce(win_total, mtp_total, st_elems, seed);
            self.d2h_complete = false;
            self.pending = Some(PendingTestSave {
                seq_slot,
                prefix_tokens: prefix_tokens.to_vec(),
                kind: PrefixSnapshotKind::TurnTail,
                win_total,
                mtp_total,
                st_elems,
                has_mtp: true,
                kv_pages,
                stream_waited: false,
            });
        }

        fn restore(&mut self, seq_slot: usize, prompt_tokens: &[u32]) -> Option<&SavedTestSnap> {
            self.flush_pending();
            self.reset_slot(seq_slot);
            self.cache
                .iter()
                .find(|s| prompt_tokens.starts_with(&s.prefix_tokens))
        }

        fn reset_slot(&mut self, seq_slot: usize) {
            if self
                .pending
                .as_ref()
                .is_some_and(|p| p.seq_slot == seq_slot)
            {
                self.flush_pending();
            }
            self.paged_kv.release_slot(&mut self.page_table, seq_slot);
        }
    }

    #[test]
    fn async_prefix_save_flushes_before_restore_second_save_and_slot_reset() {
        let mut h = AsyncPrefixSaveHarness::new(4, 8, 32);
        // Allocate page 0 for slot 0 covering 100 tokens.
        assert_eq!(
            h.ensure_writable(0, 0),
            PageEnsureResult::Ready {
                allocated: true,
                cow_forked: None,
            }
        );
        let p0 = u32::try_from(h.page_table[0]).expect("mapped page 0");
        let prefix_a: Vec<u32> = (1..=100).collect();

        // 1. Launch async save for slot 0: pending, not yet finalized into `cache`.
        h.save_async(0, &prefix_a, 11);
        assert!(h.pending.is_some());
        assert_eq!(h.cache.len(), 0);
        assert_eq!(h.cache_len(), 1);
        assert!(
            !h.poll_pending(),
            "poll must not block while D2H is in flight"
        );

        // 2. Different slot executing on `self.stream` does NOT wait; same slot waits ONCE.
        h.wait_stream_for_slot(1);
        assert!(h.stream_waits.is_empty());
        h.wait_stream_for_slot(0);
        h.wait_stream_for_slot(0);
        assert_eq!(h.stream_waits, vec![0]);

        // 3. Continuing to write slot 0 while save is still pending forks the shared page!
        match h.ensure_writable(0, 0) {
            PageEnsureResult::Ready {
                allocated: false,
                cow_forked: Some((old_p, new_p)),
            } => {
                assert_eq!(old_p, p0);
                assert_ne!(new_p, p0, "slot 0 must fork shared snapshot page");
            }
            other => panic!("expected CoW fork on shared snapshot page, got {other:?}"),
        }

        // 4. Immediate Turn-2 restore MUST flush pending save BEFORE lookup (zero miss!).
        let mut turn2_prompt = prefix_a.clone();
        turn2_prompt.push(999);
        let expected_bounce_a = make_synthetic_bounce(128, 64, 8, 11);
        let hit = h
            .restore(1, &turn2_prompt)
            .expect("NeverMissPriorPromptOnNextTurn: pending save must flush before restore");
        assert_eq!(hit.prefix_tokens, prefix_a);
        assert_eq!(hit.kv_pages, vec![p0]);
        assert_eq!(hit.window_kv.as_slice(), &expected_bounce_a[..128]);
        assert_eq!(
            hit.mtp_window_kv.as_deref(),
            Some(&expected_bounce_a[128..192])
        );
        assert_eq!(hit.comp_kv_state.len(), 3);
        assert_eq!(hit.comp_sc_state.len(), 3);
        assert_eq!(h.flushes, 1);

        // 5. Second save flushes any prior pending save before overwriting `prefix_bounce_u8`.
        let _ = h.ensure_writable(1, 0);
        let prefix_b: Vec<u32> = (200..300).collect();
        let prefix_c: Vec<u32> = (400..500).collect();
        h.save_async(1, &prefix_b, 22);
        assert!(h.pending.is_some());
        h.save_async(0, &prefix_c, 33);
        assert_eq!(h.flushes, 2, "second save must flush prior pending save");
        assert_eq!(h.cache.len(), 2);
        assert_eq!(h.cache[1].prefix_tokens, prefix_b);

        // 6. Resetting a DIFFERENT slot does NOT prematurely flush slot 0's pending save;
        //    resetting slot 0 DOES flush slot 0's pending save before releasing its pages.
        h.reset_slot(1);
        assert!(
            h.pending.is_some(),
            "resetting slot 1 must not flush slot 0"
        );
        h.reset_slot(0);
        assert!(
            h.pending.is_none(),
            "resetting slot 0 must flush its pending save"
        );
        assert_eq!(h.flushes, 3);
        assert_eq!(h.cache.len(), 3);
        assert_eq!(h.cache[2].prefix_tokens, prefix_c);
        assert!(!h.paged_kv.slot_has_pages(0));

        // 7. Non-blocking poll finalizes once `d2h_complete` flips true.
        let _ = h.ensure_writable(2, 0);
        let prefix_d: Vec<u32> = (600..700).collect();
        h.save_async(2, &prefix_d, 44);
        assert!(!h.poll_pending());
        h.d2h_complete = true;
        assert!(h.poll_pending());
        assert!(h.pending.is_none());
        assert_eq!(h.cache.len(), 4);
        assert_eq!(h.cache[3].prefix_tokens, prefix_d);
    }
}
