//! Arbitrary-N (`1..=16` GPUs) SM120 Expert-Parallelism (EP=N) worker pool.
//!
//! Rank 0 owns the public [`Gb300ModelRunner`] handle (matching the exact API expected by
//! `scheduler.rs`, `ds-server`, `ds-cli`, and `ds-bench`) and dispatches lockstep GPU commands
//! to `N - 1` dedicated OS worker threads (`ep_rank in 1..N`), each permanently bound to its
//! SM120 GPU via `cudaSetDevice`.
//!
//! Design properties:
//! - **Zero power-of-2 assumption**: works identically for N = 1, 2, 3, 4, 5, 6, 7, 8, 9, ..., 16.
//! - **Sub-microsecond decode dispatch**: fixed-size inline arrays (`Copy`) + spin-then-park
//!   generation barrier (~0.4 us wakeup during active decode, 0% CPU when idle).
//! - **Zero Engram / Embed RAM duplication**: all `N` GPUs read Rank 0's single portable pinned
//!   `engram_emb_uva`, `d_engram_ready`, `d_engram_expected`, and `embed_weight` over PCIe 5.0.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;

use anyhow::{Context, Result, anyhow};
use parking_lot::{Condvar, Mutex};

use super::{
    Gb300ModelRunner, LmHeadMode,
    MAX_RUNNER_TOKENS,
};

/// Raw addresses of Rank 0's portable pinned Engram staging buffers (`cudaHostAllocPortable | Mapped`),
/// readable directly by every GPU in the SM120 P2P mesh over PCIe 5.0.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SharedEngramPtrs {
    /// `[2]` pointers to Rank 0's `scratch.engram_emb_uva[0..2]` (`*const u16`).
    pub emb: [usize; 2],
    /// Pointer to Rank 0's `scratch.d_engram_ready` (`*const u32`, 2 words).
    pub ready: usize,
    /// Pointer to Rank 0's `scratch.d_engram_expected` (`*const u32`, 1 word).
    pub expected: usize,
}

/// Wave 38A: Static per-rank GDDR7 KV base pointers & CUDA device ordinal exchanged once at boot
/// for direct PCIe 5.0 P2P KV mirror copies (`ds_cuda_memcpy_peer`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RankKvPeerPtrs {
    pub dev_id: i32,
    pub win_kv_ptr: usize,
    pub comp_kv_state_ptrs: [usize; 3],
    pub comp_sc_state_ptrs: [usize; 3],
    pub paged_comp_ptrs: [usize; 4],
    pub paged_idx_ptrs: [usize; 4],
    pub paged_max_pages: [usize; 4],
}

/// Wave 38A: Owner-exported live page-table and decoder SWA boundary metadata for one slot
/// being consolidated into Mirrored-KV Narrow `TP=2/4` decode.
#[derive(Debug, Clone)]
pub(crate) struct NarrowOwnerSlotMeta {
    pub owner_local_slot: usize,
    pub dec_min_win_pos: usize,
    pub phys_pages: [Vec<u32>; 4],
}

/// Wave 38A: One sequence slot to synchronize from `owner_rank` onto every non-owner rank's
/// dedicated `mirror_slot` via parallel `ds_cuda_memcpy_peer`.
#[derive(Debug, Clone)]
pub(crate) struct NarrowMirrorSyncItem {
    pub global_slot: usize,
    pub owner_rank: usize,
    pub owner_local_slot: usize,
    pub mirror_slot: usize,
    pub cur_pos: usize,
    pub dec_min_win_pos: usize,
    pub owner_phys_pages: [Vec<u32>; 4],
}

/// Parameters for mirroring a prefix snapshot restore from Rank 0's portable pinned `prefix_bounce_u8`
/// (and optional `WindowBlock` slices) onto worker GPUs `1..N-1` in parallel.
#[derive(Debug, Clone)]
pub(crate) struct EpPrefixRestorePayload {
    pub seq_slot: usize,
    pub best_len: usize,
    pub best_exact: bool,
    pub best_enc_replay: bool,
    pub use_tail_ring: bool,
    pub dspark_restored: bool,
    pub bounce_ptr: usize,
    pub win_total: usize,
    pub st_elems: usize,
    pub st_base: usize,
    pub kv_pages: [Vec<u32>; 4],
    pub comp_lens: [usize; 4],
    /// For non-tail-ring partial restores: `(ring_off, len_bytes, src_ptr_in_host_ram)` copies
    /// per encoder layer (`0..enc_layers`) and optional MTP layers (`0..3`), backed by Rank 0's
    /// live `prefix_cache[idx]` during the synchronous worker join.
    pub block_copies: Vec<EpBlockCopyDesc>,
    pub mtp_block_copies: Vec<EpBlockCopyDesc>,
}

/// One contiguous H2D slice copy into a worker's GDDR7 `window_kv` (or `dsp.window_kv`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct EpBlockCopyDesc {
    pub layer_id: usize,
    pub ring_byte_off: usize,
    pub len_bytes: usize,
    pub src_addr: usize,
}

/// Single-slot request for batched DP-Attention prefix restore on a worker rank.
#[derive(Debug)]
pub(crate) struct DpRestoreReq {
    pub(crate) seq_slot: usize,
    pub(crate) prompt_tokens: Arc<[u32]>,
    pub(crate) prompt_images: Vec<crate::image_prefix::ImageSpan>,
    pub(crate) cache_salt: Option<String>,
    pub(crate) current_pos: usize,
}

/// Lockstep command dispatched from Rank 0 to each worker rank (`1..ep_size`).
#[derive(Debug)]
pub(crate) enum EpCommand {
    /// Benchmark/probe step (`forward_step`).
    ForwardStep {
        b: usize,
        token_ids: [u32; MAX_RUNNER_TOKENS],
        pos_ids: [i32; MAX_RUNNER_TOKENS],
    },
    /// Real-KV decode / verify step (`forward_real_step_with_overlap_inner` or `verify_prob_b6`).
    ForwardRealStep {
        b: usize,
        token_ids: [u32; MAX_RUNNER_TOKENS],
        pos_ids: [i32; MAX_RUNNER_TOKENS],
        seq_slots: [i32; MAX_RUNNER_TOKENS],
        use_prog: bool,
        lm_head_mode: LmHeadMode,
        is_verify_prob_b6: bool,
    },
    /// Small-chunk (`k <= 16`) intermediate prefill CUDA Graph step.
    ForwardRealPrefillStep {
        b: usize,
        token_ids: [u32; MAX_RUNNER_TOKENS],
        pos_ids: [i32; MAX_RUNNER_TOKENS],
        seq_slots: [i32; MAX_RUNNER_TOKENS],
    },
    /// Large-chunk (`64 <= k <= max_m`) prefill step.
    ForwardRealPrefillLarge {
        seq_slot: i32,
        start_pos: usize,
        tokens: Vec<u32>,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        engram_ptrs: [usize; 2],
        /// Address of Rank 0's `[AtomicBool; 2]` ready flags (valid for the duration of the call).
        engram_ready_ptr: usize,
        in_warmup: bool,
        is_probe_mode: bool,
        enc_min_win_pos: usize,
        dec_min_win_pos: usize,
        /// Optional encoded image spans (`Arc`-backed portable pinned `UvaPinnedBuf`, zero copy!).
        encoded_images: Vec<crate::vision::EncodedImage>,
    },
    /// Seed DSpark-5 MTP sliding-window KV cache.
    DsparkSeedKv {
        seq_slot: i32,
        start_pos: i32,
        n_tokens: usize,
    },
    /// Single-stream B=5 DSpark-5 draft (greedy or probabilistic).
    DsparkDraftSingle {
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        is_prob: bool,
        k_steps: usize,
    },
    /// Batched `nb x 5` DSpark-5 draft.
    DsparkDraftBatch {
        nb: usize,
        k_steps: usize,
        is_prob: bool,
        tids: Vec<u32>,
        pos: Vec<i32>,
        slots: Vec<i32>,
        start_pos: Vec<i32>,
    },
    /// Mirror `ensure_kv_pages_writable_batch` (CoW + page allocation).
    KvEnsureWritableBatch {
        pos_ids: Vec<i32>,
        seq_slots: Vec<i32>,
    },
    /// Mirror `ensure_kv_pages_writable_range`.
    KvEnsureWritableRange {
        seq_slot: usize,
        start_pos: usize,
        end_pos: usize,
    },
    /// Retain refcounts on worker `paged_kv` for a saved prefix snapshot.
    KvSaveSnapshotPages {
        seq_slot: usize,
        comp_lens: [usize; 4],
    },
    /// Release refcounts on worker `paged_kv` for an evicted prefix snapshot.
    KvReleaseSnapshotPages {
        kv_pages: [Vec<u32>; 4],
    },
    /// Release all KV pages and reset bounded-replay markers for `seq_slot`.
    KvReleaseSlot {
        seq_slot: usize,
    },
    /// Restore a prefix snapshot into `seq_slot` from Rank 0's portable pinned bounce buffer.
    KvRestoreFromBounce(EpPrefixRestorePayload),
    /// Allocate lockstep physical KV pages and upload L3 NVMe `kvpark` bytes from Rank 0's host RAM.
    KvParkUploadPages {
        comp_ptrs: [usize; 4],
        idx_ptrs: [usize; 4],
        n_pages: [usize; 4],
    },
    /// DP-Attention lockstep decode / packed short-prefill step on worker ranks.
    DpForwardRealStep(super::dp_attn::DpWorkerStepCmd),
    /// DP-Attention multi-stream `nb x 5` DSpark-5 draft step on worker ranks.
    DpDsparkDraftBatch(super::dp_attn::DpDsparkDraftBatchCmd),
    /// Wave 34.5: DP-Attention zero-gather sharded stochastic DSpark-5 rejection verify chunk.
    DpShardedRejectVerify(super::dp_attn::DpShardedRejectVerifyCmd),
    /// Wave 62B: DP-Attention 2-pass sharded stochastic rejection verify Pass 1 (target-only + stash rejected rows).
    DpShardedRejectVerifyPass1(super::dp_attn::DpShardedRejectVerifyPass1Cmd),
    /// Wave 62B: DP-Attention 2-pass sharded stochastic rejection verify Pass 2 (global compacted rejected-row residual draw).
    DpShardedRejectVerifyPass2(super::dp_attn::DpShardedRejectVerifyPass2Cmd),
    /// Wave 35C: DP-Attention post-L39 sparse-row `lm_head` + sharded sampling / chunked gather.
    DpSampleEmitRows(super::dp_attn::DpSampleEmitRowsCmd),
    /// DP-Attention chunked vocab gather to Rank 0 for stochastic / constrained sampling.
    DpGatherVocabChunk {
        row_off: usize,
        n_rows: usize,
    },
    /// DP-Attention non-owner MoE + shared-expert helper for `forward_real_prefill_large`.
    DpPrefillLargeMoeHelper {
        owner_rank: usize,
        k: usize,
        active_layers: usize,
        dec_off: usize,
        dec_k: usize,
        is_final: bool,
    },
    /// Wave 36A: `TP=N` head-parallel & token-split-indexer lockstep cold prefill on all ranks.
    DpTpPrefillLarge {
        owner_rank: usize,
        global_slot: usize,
        dp_local_slot: usize,
        start_pos: usize,
        tokens: Vec<u32>,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        engram_ptrs: [usize; 2],
        /// Address of Rank 0's `[AtomicBool; 2]` ready flags (valid for the duration of the call).
        engram_ready_ptr: usize,
        in_warmup: bool,
        is_probe_mode: bool,
        enc_min_win_pos: usize,
        dec_min_win_pos: usize,
        /// Optional encoded image spans (`Arc`-backed portable pinned `UvaPinnedBuf`, zero copy!).
        encoded_images: Vec<crate::vision::EncodedImage>,
    },
    /// DP-Attention owner-only prefix snapshot save on worker rank.
    DpSavePrefixSnapshot {
        seq_slot: usize,
        prefix_tokens: Vec<u32>,
        prefix_images: Vec<crate::image_prefix::ImageSpan>,
        cache_salt: Option<String>,
        engram_hist: [i64; 3],
        save_mtp: bool,
        kind: crate::prefix_policy::PrefixSnapshotKind,
        shift_generation: u8,
    },
    /// Wave 25: DP-Attention owner-only `CacheSlide` shifted-suffix prepare on worker rank.
    DpTryPrepareCacheSlideJump {
        seq_slot: usize,
        prompt_tokens: Vec<u32>,
        cache_salt: Option<String>,
        restored_len: usize,
        reply: Arc<Mutex<Option<(super::cacheslide::CacheSlidePendingJump, usize)>>>,
    },
    /// Wave 25: DP-Attention owner-only `CacheSlide` window-tail upload + RoPE shift on worker rank.
    DpCompleteCacheSlideJump {
        seq_slot: usize,
        jump: super::cacheslide::CacheSlidePendingJump,
    },
    /// DP-Attention owner-only prefix snapshot restore on worker rank.
    DpRestorePrefixSnapshot {
        seq_slot: usize,
        prompt_tokens: Vec<u32>,
        prompt_images: Vec<crate::image_prefix::ImageSpan>,
        cache_salt: Option<String>,
        current_pos: usize,
        reply: Arc<Mutex<Option<(usize, [i64; 3], usize)>>>,
    },
    /// DP-Attention batched prefix snapshot restore on worker rank (runs concurrently across all GPUs).
    DpRestorePrefixSnapshotsBatch {
        reqs: Vec<DpRestoreReq>,
        replies: Arc<Mutex<Vec<Option<(usize, [i64; 3], usize)>>>>,
    },
    /// DP-Attention owner-only 128-token `WindowBlock` capture on worker rank.
    DpCaptureWindowBlock {
        seq_slot: usize,
        end_pos: usize,
        capture_mtp: bool,
    },
    /// DP-Attention owner-only update of `slot_dec_min_win_pos` after YOCO 21-layer parallel prefill.
    DpSetSlotDecMinWinPos {
        seq_slot: usize,
        pos: usize,
    },
    /// Wave 38A: Syncs owner stream and exports live `phys_pages` + `dec_min_win_pos` for P2P mirror consolidation.
    NarrowExportOwnerMeta {
        slots: Vec<(usize, usize)>,
        reply: Arc<Mutex<Vec<NarrowOwnerSlotMeta>>>,
    },
    /// Wave 38A: Copies `window_kv`, `comp_{kv,sc}_state`, and mapped `paged_kv[0..4]` pages from
    /// `owner_rank` into each non-owner rank's `mirror_slot` via `ds_cuda_memcpy_peer`.
    NarrowSyncMirrors {
        items: Vec<NarrowMirrorSyncItem>,
    },
    /// Wave 38A: Pure-CPU `0.00 ms` release of non-owner mirror slots (`paged_kv[0..4].release_slot`).
    NarrowReleaseMirrors {
        mirror_slots: Vec<usize>,
    },
    /// Synchronize any pending async DSpark seed / prefill streams on worker.
    FlushAsync,
    /// Clean thread exit.
    Shutdown,
}

struct EpChannel {
    /// Incremented by coordinator after placing a new command in `cmd`.
    req_gen: AtomicU64,
    /// Set to `req_gen` by worker after completing the command and storing `result`.
    done_gen: AtomicU64,
    /// Fast shutdown flag.
    shutdown: AtomicBool,
    lock: Mutex<EpSlotState>,
    cvar_req: Condvar,
    cvar_done: Condvar,
}

struct EpSlotState {
    cmd: Option<EpCommand>,
    result: Result<()>,
}

impl EpChannel {
    fn new() -> Self {
        Self {
            req_gen: AtomicU64::new(0),
            done_gen: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            lock: Mutex::new(EpSlotState {
                cmd: None,
                result: Ok(()),
            }),
            cvar_req: Condvar::new(),
            cvar_done: Condvar::new(),
        }
    }

    fn send(&self, cmd: EpCommand) -> u64 {
        let next = {
            let mut st = self.lock.lock();
            debug_assert!(st.cmd.is_none(), "EpChannel::send overwrote pending command");
            st.cmd = Some(cmd);
            self.req_gen.fetch_add(1, Ordering::Release) + 1
        };
        self.cvar_req.notify_one();
        next
    }

    fn wait_done(&self, target_gen: u64) -> Result<()> {
        // Fast spin for sub-microsecond decode completion before parking on condvar.
        for _ in 0..4096 {
            if self.done_gen.load(Ordering::Acquire) >= target_gen {
                let mut st = self.lock.lock();
                return std::mem::replace(&mut st.result, Ok(()));
            }
            std::hint::spin_loop();
        }
        let mut st = self.lock.lock();
        while self.done_gen.load(Ordering::Acquire) < target_gen {
            self.cvar_done.wait(&mut st);
        }
        std::mem::replace(&mut st.result, Ok(()))
    }

    fn recv(&self, last_gen: u64) -> EpCommand {
        // Fast spin during active decode bursts (~200 us) for <0.5 us dispatch latency.
        for _ in 0..8192 {
            if self.req_gen.load(Ordering::Acquire) > last_gen {
                let mut st = self.lock.lock();
                if let Some(cmd) = st.cmd.take() {
                    return cmd;
                }
            }
            std::hint::spin_loop();
        }
        let mut st = self.lock.lock();
        loop {
            if let Some(cmd) = st.cmd.take() {
                return cmd;
            }
            if self.shutdown.load(Ordering::Acquire) {
                return EpCommand::Shutdown;
            }
            self.cvar_req.wait(&mut st);
        }
    }

    fn complete(&self, target_gen: u64, res: Result<()>) {
        {
            let mut st = self.lock.lock();
            st.result = res;
            // Store `done_gen` while holding `self.lock` so `wait_done` can never miss `cvar_done.notify_one()`.
            self.done_gen.store(target_gen, Ordering::Release);
        }
        self.cvar_done.notify_one();
    }
}

/// Pool of `N - 1` dedicated SM120 GPU worker threads owned by Rank 0's [`Gb300ModelRunner`].
pub(crate) struct EpWorkerPool {
    channels: Vec<Arc<EpChannel>>,
    handles: Vec<JoinHandle<()>>,
    /// Generation of the most recently dispatched batch of commands.
    in_flight_gens: Vec<u64>,
}

impl std::fmt::Debug for EpWorkerPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EpWorkerPool")
            .field("num_workers", &self.channels.len())
            .finish_non_exhaustive()
    }
}

impl EpWorkerPool {
    /// Spawns `workers` onto dedicated OS threads, each bound to its GPU ordinal.
    pub(crate) fn spawn(workers: Vec<(i32, Box<Gb300ModelRunner>)>) -> Self {
        let mut channels = Vec::with_capacity(workers.len());
        let mut handles = Vec::with_capacity(workers.len());
        let n = workers.len();
        for (gpu_id, mut runner) in workers {
            let rank = runner.ep_rank;
            let ch = Arc::new(EpChannel::new());
            let ch_w = Arc::clone(&ch);
            let handle = std::thread::Builder::new()
                .name(format!("sage-ep-gpu{gpu_id}-r{rank}"))
                .spawn(move || {
                    // Bind CUDA context permanently on this worker thread!
                    // SAFETY: `gpu_id` is a verified SM120 device ordinal from `Sm120Mesh`.
                    let _ = unsafe { ds_cuda::ffi::ds_cuda_set_device(gpu_id) };
                    let mut epoch = 0u64;
                    loop {
                        let cmd = ch_w.recv(epoch);
                        epoch += 1;
                        if matches!(cmd, EpCommand::Shutdown) {
                            ch_w.complete(epoch, Ok(()));
                            break;
                        }
                        let res = runner.execute_ep_worker_command(cmd);
                        if let Err(ref e) = res {
                            tracing::error!(
                                ep_rank = runner.ep_rank,
                                gpu_id,
                                error = ?e,
                                "EP worker command returned error"
                            );
                        }
                        ch_w.complete(epoch, res);
                    }
                })
                .expect("spawn EP worker thread");
            channels.push(ch);
            handles.push(handle);
        }
        Self {
            channels,
            handles,
            in_flight_gens: vec![0; n],
        }
    }

    /// Dispatches a command to all `N - 1` workers without blocking.
    #[inline]
    pub(crate) fn dispatch(&mut self, mut make_cmd: impl FnMut(usize) -> EpCommand) {
        for (i, ch) in self.channels.iter().enumerate() {
            self.in_flight_gens[i] = ch.send(make_cmd(i));
        }
    }

    /// Waits for all `N - 1` workers to finish the most recently dispatched command.
    pub(crate) fn wait_all(&self) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for (i, ch) in self.channels.iter().enumerate() {
            let g = self.in_flight_gens[i];
            if g > 0
                && let Err(e) = ch.wait_done(g)
                && first_err.is_none()
            {
                first_err = Some(e.context(format!("EP worker rank {}", i + 1)));
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Dispatches and immediately waits for completion across all `N - 1` workers.
    pub(crate) fn run_sync(&mut self, make_cmd: impl FnMut(usize) -> EpCommand) -> Result<()> {
        self.dispatch(make_cmd);
        self.wait_all()
    }

    /// Sends a command to ONE specific worker (`worker_idx = owner_rank - 1`) and waits for it.
    pub(crate) fn run_one_sync(&mut self, worker_idx: usize, cmd: EpCommand) -> Result<()> {
        let g = self.channels[worker_idx].send(cmd);
        self.in_flight_gens[worker_idx] = g;
        self.channels[worker_idx]
            .wait_done(g)
            .with_context(|| format!("EP worker rank {}", worker_idx + 1))
    }

    /// Sends a command to ONE specific worker without blocking (pair with `wait_one`).
    #[inline]
    pub(crate) fn dispatch_one(&mut self, worker_idx: usize, cmd: EpCommand) {
        self.in_flight_gens[worker_idx] = self.channels[worker_idx].send(cmd);
    }

    /// Waits for ONE specific worker (`worker_idx = owner_rank - 1`).
    pub(crate) fn wait_one(&self, worker_idx: usize) -> Result<()> {
        let g = self.in_flight_gens[worker_idx];
        if g > 0 {
            self.channels[worker_idx]
                .wait_done(g)
                .with_context(|| format!("EP worker rank {}", worker_idx + 1))?;
        }
        Ok(())
    }
}

impl Drop for EpWorkerPool {
    fn drop(&mut self) {
        for ch in &self.channels {
            ch.shutdown.store(true, Ordering::Release);
            let _ = ch.send(EpCommand::Shutdown);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Gb300ModelRunner {
    /// Executes one lockstep EP worker command on Ranks `1..ep_size`.
    pub(super) fn execute_ep_worker_command(&mut self, cmd: EpCommand) -> Result<()> {
        match cmd {
            EpCommand::ForwardStep {
                b,
                token_ids,
                pos_ids,
            } => {
                let _ = self.forward_step(&token_ids[..b], &pos_ids[..b])?;
                Ok(())
            }
            EpCommand::ForwardRealStep {
                b,
                token_ids,
                pos_ids,
                seq_slots,
                use_prog,
                lm_head_mode,
                is_verify_prob_b6,
            } => self.worker_forward_real_step(
                &token_ids[..b],
                &pos_ids[..b],
                &seq_slots[..b],
                use_prog,
                lm_head_mode,
                is_verify_prob_b6,
            ),
            EpCommand::ForwardRealPrefillStep {
                b,
                token_ids,
                pos_ids,
                seq_slots,
            } => self.worker_forward_real_prefill_step(
                &token_ids[..b],
                &pos_ids[..b],
                &seq_slots[..b],
            ),
            EpCommand::ForwardRealPrefillLarge {
                seq_slot,
                start_pos,
                tokens,
                is_final,
                prompt_len,
                shared_target,
                engram_ptrs,
                engram_ready_ptr,
                in_warmup,
                is_probe_mode,
                enc_min_win_pos,
                dec_min_win_pos,
                encoded_images,
            } => {
                self.in_warmup = in_warmup;
                self.is_probe_mode = is_probe_mode;
                if !self.dp_attn_enabled
                    && let Ok(su) = usize::try_from(seq_slot)
                {
                    if let Some(p) = self.slot_enc_min_win_pos.get_mut(su) {
                        *p = enc_min_win_pos;
                    }
                    self.set_local_slot_dec_min_win_pos(su, dec_min_win_pos);
                }
                self.worker_forward_real_prefill_large(
                    seq_slot,
                    start_pos,
                    &tokens,
                    is_final,
                    prompt_len,
                    shared_target,
                    engram_ptrs,
                    engram_ready_ptr,
                    &encoded_images,
                )
            }
            EpCommand::DsparkSeedKv {
                seq_slot,
                start_pos,
                n_tokens,
            } => self.dspark_seed_kv(seq_slot, start_pos, n_tokens),
            EpCommand::DsparkDraftSingle {
                seq_slot,
                start_pos,
                first_tok,
                is_prob,
                k_steps,
            } => self.worker_dspark_draft_single(seq_slot, start_pos, first_tok, is_prob, k_steps),
            EpCommand::DsparkDraftBatch {
                nb,
                k_steps,
                is_prob,
                tids,
                pos,
                slots,
                start_pos,
            } => self.worker_dspark_draft_batch(nb, k_steps, is_prob, &tids, &pos, &slots, &start_pos),
            EpCommand::KvEnsureWritableBatch {
                pos_ids,
                seq_slots,
            } => self.ensure_kv_pages_writable_batch(&pos_ids, &seq_slots),
            EpCommand::KvEnsureWritableRange {
                seq_slot,
                start_pos,
                end_pos,
            } => self.ensure_kv_pages_writable_range(seq_slot, start_pos, end_pos),
            EpCommand::KvSaveSnapshotPages {
                seq_slot,
                comp_lens,
            } => {
                let mut saved: [Vec<u32>; 4] = std::array::from_fn(|_| Vec::new());
                for (src, &comp_len) in comp_lens.iter().enumerate() {
                    if comp_len > 0
                        && let Some(pkv) = self.scratch.paged_kv.get_mut(src)
                    {
                        match pkv.save_snapshot_pages(seq_slot, comp_len) {
                            Ok(pages) => saved[src] = pages,
                            Err(err) => {
                                for (r_src, r_pages) in saved.iter().enumerate() {
                                    if let Some(r_pkv) = self.scratch.paged_kv.get_mut(r_src) {
                                        r_pkv.release_snapshot_pages(r_pages);
                                    }
                                }
                                return Err(err);
                            }
                        }
                    }
                }
                Ok(())
            }
            EpCommand::KvReleaseSnapshotPages { kv_pages } => {
                for (src, pages) in kv_pages.iter().enumerate() {
                    if let Some(pkv) = self.scratch.paged_kv.get_mut(src) {
                        pkv.release_snapshot_pages(pages);
                    }
                }
                Ok(())
            }
            EpCommand::KvReleaseSlot { seq_slot } => {
                self.reset_slot_prefix_blocks(seq_slot);
                self.set_local_slot_dec_min_win_pos(seq_slot, 0);
                Ok(())
            }
            EpCommand::KvRestoreFromBounce(payload) => self.worker_restore_prefix_from_bounce(&payload),
            EpCommand::KvParkUploadPages {
                comp_ptrs,
                idx_ptrs,
                n_pages,
            } => {
                let mut uploaded: [Vec<u32>; 4] = std::array::from_fn(|_| Vec::new());
                let upload_res: Result<()> = (|| {
                    for src in 0..self.scratch.paged_kv.len().min(4) {
                        let np = n_pages[src];
                        if np > 0 {
                            let comp_ptr = crate::nums::addr_ptr::<u8>(comp_ptrs[src]);
                            let idx_ptr = crate::nums::addr_ptr::<u8>(idx_ptrs[src]);
                            let res = self.scratch.paged_kv[src].alloc_and_upload_pages_h2d(
                                comp_ptr,
                                idx_ptr,
                                np,
                                &self.stream,
                            )?;
                            let Some(pages) = res else {
                                anyhow::bail!(
                                    "worker KvParkUploadPages out of free pages on src={src} (need {np})"
                                );
                            };
                            uploaded[src] = pages;
                        }
                    }
                    Ok(())
                })();
                if let Err(err) = upload_res {
                    let any_uploaded = uploaded.iter().any(|v| !v.is_empty());
                    if !any_uploaded || self.stream.sync().is_ok() {
                        for (r_src, r_pages) in uploaded.iter().enumerate() {
                            if let Some(r_pkv) = self.scratch.paged_kv.get_mut(r_src) {
                                r_pkv.release_snapshot_pages(r_pages);
                            }
                        }
                    }
                    return Err(err);
                }
                self.stream.sync().map_err(|e| anyhow!("{e}"))?;
                Ok(())
            }
            EpCommand::DpForwardRealStep(cmd) => self.worker_dp_forward_real_step(&cmd),
            EpCommand::DpDsparkDraftBatch(cmd) => self.worker_dp_dspark_draft_batch(&cmd),
            EpCommand::DpShardedRejectVerify(cmd) => self.worker_dp_sharded_reject_verify(&cmd),
            EpCommand::DpShardedRejectVerifyPass1(cmd) => {
                self.worker_dp_sharded_reject_verify_pass1(&cmd)
            }
            EpCommand::DpShardedRejectVerifyPass2(cmd) => {
                self.worker_dp_sharded_reject_verify_pass2(&cmd)
            }
            EpCommand::DpSampleEmitRows(cmd) => self.worker_dp_sample_emit_rows(&cmd),
            EpCommand::DpGatherVocabChunk { row_off, n_rows } => {
                self.worker_dp_gather_vocab_chunk(row_off, n_rows)
            }
            EpCommand::DpPrefillLargeMoeHelper {
                owner_rank,
                k,
                active_layers,
                dec_off,
                dec_k,
                is_final,
            } => self.dp_prefill_large_moe_helper(owner_rank, k, active_layers, dec_off, dec_k, is_final),
            EpCommand::DpTpPrefillLarge {
                owner_rank,
                global_slot,
                dp_local_slot,
                start_pos,
                tokens,
                is_final,
                prompt_len,
                shared_target,
                engram_ptrs,
                engram_ready_ptr,
                in_warmup,
                is_probe_mode,
                enc_min_win_pos,
                dec_min_win_pos,
                encoded_images,
            } => {
                self.in_warmup = in_warmup;
                self.is_probe_mode = is_probe_mode;
                self.forward_tp_prefill_large_body(
                    owner_rank,
                    global_slot,
                    dp_local_slot,
                    start_pos,
                    &tokens,
                    is_final,
                    prompt_len,
                    shared_target,
                    engram_ptrs,
                    engram_ready_ptr,
                    enc_min_win_pos,
                    dec_min_win_pos,
                    &encoded_images,
                    None,
                )
                .map(|_| ())
            }
            EpCommand::DpSavePrefixSnapshot {
                seq_slot,
                prefix_tokens,
                prefix_images,
                cache_salt,
                engram_hist,
                save_mtp,
                kind,
                shift_generation,
            } => {
                let view = crate::prefix_policy::PrefixView {
                    tokens: &prefix_tokens,
                    images: &prefix_images,
                    salt: cache_salt.as_deref(),
                };
                self.save_prefix_snapshot_with_shift_gen(
                    seq_slot,
                    view,
                    engram_hist,
                    save_mtp,
                    kind,
                    shift_generation,
                )?;
                // Flush immediately on DP worker so `hot_l2` publishes cross-rank right away!
                let _ = self.flush_pending_prefix_save()?;
                Ok(())
            }
            EpCommand::DpTryPrepareCacheSlideJump {
                seq_slot,
                prompt_tokens,
                cache_salt,
                restored_len,
                reply,
            } => {
                let view = crate::prefix_policy::PrefixView {
                    tokens: &prompt_tokens,
                    images: &[],
                    salt: cache_salt.as_deref(),
                };
                let res = self.try_prepare_cacheslide_jump_local(seq_slot, view, restored_len)?;
                *reply.lock() = res;
                Ok(())
            }
            EpCommand::DpCompleteCacheSlideJump { seq_slot, jump } => {
                self.complete_cacheslide_jump_local(seq_slot, jump)
            }
            EpCommand::DpRestorePrefixSnapshot {
                seq_slot,
                prompt_tokens,
                prompt_images,
                cache_salt,
                current_pos,
                reply,
            } => {
                let view = crate::prefix_policy::PrefixView {
                    tokens: &prompt_tokens,
                    images: &prompt_images,
                    salt: cache_salt.as_deref(),
                };
                let res = self.restore_prefix_snapshot(seq_slot, view, current_pos)?;
                *reply.lock() = res;
                Ok(())
            }
            EpCommand::DpRestorePrefixSnapshotsBatch { reqs, replies } => {
                let items: Vec<(usize, crate::prefix_policy::PrefixView<'_>, usize)> = reqs
                    .iter()
                    .map(|req| {
                        (
                            req.seq_slot,
                            crate::prefix_policy::PrefixView {
                                tokens: &req.prompt_tokens,
                                images: &req.prompt_images,
                                salt: req.cache_salt.as_deref(),
                            },
                            req.current_pos,
                        )
                    })
                    .collect();
                let out = self.restore_prefix_snapshots_local_batch(&items)?;
                *replies.lock() = out;
                Ok(())
            }
            EpCommand::DpCaptureWindowBlock {
                seq_slot,
                end_pos,
                capture_mtp,
            } => self.capture_prefill_window_block(seq_slot, end_pos, capture_mtp),
            EpCommand::DpSetSlotDecMinWinPos { seq_slot, pos } => {
                self.set_local_slot_dec_min_win_pos(seq_slot, pos);
                Ok(())
            }
            EpCommand::NarrowExportOwnerMeta { slots, reply } => {
                let metas = self.export_narrow_owner_slot_meta(&slots)?;
                *reply.lock() = metas;
                Ok(())
            }
            EpCommand::NarrowSyncMirrors { items } => self.exec_narrow_sync_mirrors(&items),
            EpCommand::NarrowReleaseMirrors { mirror_slots } => {
                self.exec_narrow_release_mirrors(&mirror_slots);
                Ok(())
            }
            EpCommand::FlushAsync => {
                self.flush_pending_dspark_seed()?;
                self.flush_async_prefill()?;
                Ok(())
            }
            EpCommand::Shutdown => Ok(()),
        }
    }

    /// Helper: copy an array slice into a fixed-size stack buffer `[T; N]`.
    #[inline]
    pub(super) fn pack_slice<T: Copy + Default, const N: usize>(src: &[T]) -> [T; N] {
        let mut out = [T::default(); N];
        let n = src.len().min(N);
        out[..n].copy_from_slice(&src[..n]);
        out
    }

    /// Worker-side `restore_prefix_snapshot` mirroring Rank 0's bounce buffer H2D copies + paged KV bind.
    fn worker_restore_prefix_from_bounce(&mut self, p: &EpPrefixRestorePayload) -> Result<()> {
        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let win_bytes = super::WINDOW_RING_CAP * super::WIN_KV_BYTES;
        let st_bytes = p.st_elems * 4;
        let s = self.stream.raw();
        let bounce_ptr = crate::nums::addr_ptr::<u8>(p.bounce_ptr);

        if p.use_tail_ring {
            for lid in 0..n_layers {
                let dst_off = (lid * max_b + p.seq_slot) * win_bytes;
                let src_off = lid * win_bytes;
                super::check_cuda(
                    // SAFETY: `bounce_ptr` is Rank 0's live portable pinned `prefix_bounce_u8`
                    // kept alive until `wait_all()` finishes; `window_kv` is sized for all layers/slots.
                    unsafe {
                        ds_cuda::ffi::ds_cuda_memcpy_h2d(
                            self.scratch.window_kv.as_ptr().cast_mut().add(dst_off).cast(),
                            bounce_ptr.add(src_off).cast(),
                            win_bytes,
                            s,
                        )
                    },
                    "worker_prefix_restore_win_kv",
                )?;
            }
            if p.dspark_restored
                && let Some(ref dsp) = self.dspark
            {
                for m_lid in 0..ds_config::ds41::NUM_MTP_LAYERS {
                    let dst_off = (m_lid * max_b + p.seq_slot) * win_bytes;
                    let src_off = p.win_total + m_lid * win_bytes;
                    super::check_cuda(
                        // SAFETY: portable pinned bounce buffer -> worker's DSpark `window_kv`.
                        unsafe {
                            ds_cuda::ffi::ds_cuda_memcpy_h2d(
                                dsp.window_kv.as_ptr().cast_mut().add(dst_off).cast(),
                                bounce_ptr.add(src_off).cast(),
                                win_bytes,
                                s,
                            )
                        },
                        "worker_prefix_restore_mtp_win_kv",
                    )?;
                }
            }
        } else {
            for c in &p.block_copies {
                let dst_off = (c.layer_id * max_b + p.seq_slot) * win_bytes + c.ring_byte_off;
                let src_ptr = crate::nums::addr_ptr::<u8>(c.src_addr);
                super::check_cuda(
                    // SAFETY: `src_ptr` lives in Rank 0's `WindowBlock` kept alive until `wait_all()`.
                    unsafe {
                        ds_cuda::ffi::ds_cuda_memcpy_h2d(
                            self.scratch.window_kv.as_ptr().cast_mut().add(dst_off).cast(),
                            src_ptr.cast(),
                            c.len_bytes,
                            s,
                        )
                    },
                    "worker_prefix_restore_win_block",
                )?;
            }
            if p.dspark_restored
                && let Some(ref dsp) = self.dspark
            {
                for c in &p.mtp_block_copies {
                    let dst_off = (c.layer_id * max_b + p.seq_slot) * win_bytes + c.ring_byte_off;
                    let src_ptr = crate::nums::addr_ptr::<u8>(c.src_addr);
                    super::check_cuda(
                        // SAFETY: `src_ptr` lives in Rank 0's `WindowBlock` kept alive until `wait_all()`.
                        unsafe {
                            ds_cuda::ffi::ds_cuda_memcpy_h2d(
                                dsp.window_kv.as_ptr().cast_mut().add(dst_off).cast(),
                                src_ptr.cast(),
                                c.len_bytes,
                                s,
                            )
                        },
                        "worker_prefix_restore_mtp_block",
                    )?;
                }
            }
        }

        if p.best_exact {
            for src in 0..3 {
                let st_off = p.seq_slot * p.st_elems;
                super::check_cuda(
                    // SAFETY: portable pinned bounce buffer -> worker's compressor state.
                    unsafe {
                        ds_cuda::ffi::ds_cuda_memcpy_h2d(
                            self.scratch.comp_kv_state[src].as_ptr().cast_mut().add(st_off).cast(),
                            bounce_ptr.add(p.st_base + (2 * src) * st_bytes).cast(),
                            st_bytes,
                            s,
                        )
                    },
                    "worker_prefix_restore_comp_kv_st",
                )?;
                super::check_cuda(
                    // SAFETY: portable pinned bounce buffer -> worker's compressor state.
                    unsafe {
                        ds_cuda::ffi::ds_cuda_memcpy_h2d(
                            self.scratch.comp_sc_state[src].as_ptr().cast_mut().add(st_off).cast(),
                            bounce_ptr.add(p.st_base + (2 * src + 1) * st_bytes).cast(),
                            st_bytes,
                            s,
                        )
                    },
                    "worker_prefix_restore_comp_sc_st",
                )?;
            }
        }

        for src in 0..self.scratch.paged_kv.len() {
            let clen = p.comp_lens[src];
            if clen > 0 {
                self.scratch.paged_kv[src]
                    .restore_snapshot_pages(p.seq_slot, &p.kv_pages[src], clen)
                    .with_context(|| format!("worker restore_snapshot_pages src={src}"))?;
            } else {
                self.scratch.paged_kv[src].release_slot(p.seq_slot);
            }
        }
        if let Some(enc_m) = self.slot_enc_min_win_pos.get_mut(p.seq_slot) {
            *enc_m = if p.best_enc_replay { p.best_len } else { 0 };
        }
        let dec_min = if !p.use_tail_ring && !p.best_enc_replay {
            p.best_len
        } else {
            0
        };
        self.set_local_slot_dec_min_win_pos(p.seq_slot, dec_min);
        self.stream.sync().map_err(|e| anyhow!("{e}"))?;
        Ok(())
    }
}
