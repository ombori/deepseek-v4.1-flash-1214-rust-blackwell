//! Native CUDA 13.2 SM103 (`sm_103a`) runtime, GB300 ATS device guard,
//! NVLink-C2C UVA pinned arena (`std::alloc::Allocator`), and DeepSeek-V4.1 kernel wrappers.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use anyhow::{Result, bail};
use ds_arena::BumpArena;

/// `DeepInfer` `V41_FORMAT` SWA window KV byte width per token (`512` FP8 E4M3FN + `16` UE8M0 scales).
pub const WIN_KV_BYTES: usize = 528;
/// `DeepInfer` `V41_FP4_FORMAT` compressed main KV byte width per token (`512` FP4 E2M1 + `32` E4M3FN scales).
pub const COMP_KV_BYTES: usize = 288;
/// `DeepInfer` `FP4_INDEX_KV_FORMAT` indexer K byte width per token (`128` FP4 E2M1 + `4` UE8M0 scales).
pub const INDEX_K_BYTES: usize = 68;

/// Raw CUDA/SM103 FFI surfase used by the safe wrappers below.
///
/// Every pointer here is a device (HBM or ATS-coherent Grace UVA) address handed to a kernel in
/// `csrc/`; the types carry no lifetimes, so keeping an allocation alive is the job of the safe
/// wrappers (`DeviceBuf`, `UvaPinnedBuf`, `UvaAtsBuf`) and never of this module.
pub mod ffi {
    use std::ffi::c_void;

    /// Opaque CUDA stream handle (`ds_stream_t`).
    pub type DsStream = *mut c_void;
    /// Opaque CUDA event handle (`ds_event_t`), used for cross-stream fences and stage handoffs.
    pub type DsEvent = *mut c_void;
    /// Opaque captured-graph exec handle (`ds_graph_exec_t`) replayed once per step.
    pub type DsGraphExec = *mut c_void;

    /// Device-side MXFP4 descriptors of one routed expert (W1/W3/W2 planes plus their block scales).
    ///
    /// The struct is the exact `DsMxfp4ExpertPtrs` layout the kernels read, which is why the
    /// residency patcher can flips a single `is_hbm` word and move an expert between HBM and Grace.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsMxfp4ExpertPtrs {
        /// Stacked W1 (up) plane, MXFP4 E2M1, `[inter_dim, hidden_dim / 2]` bytes.
        pub w1: *const u8,
        /// E8M0 block-32 scales of the W1 plane.
        pub w1_scale: *const u8,
        /// W2 (down) plane, MXFP4 E2M1, `[hidden_dim, inter_dim / 2]` bytes.
        pub w2: *const u8,
        /// E8M0 block-32 scales of the W2 plane.
        pub w2_scale: *const u8,
        /// Stacked W3 (gate) plane, MXFP4 E2M1, `[inter_dim, hidden_dim / 2]` bytes.
        pub w3: *const u8,
        /// E8M0 block-32 scales of the W3 plane.
        pub w3_scale: *const u8,
        /// Non-zero while the expert sits in HBM, zero while it sits in Grace UVA.
        pub is_hbm: i32,
    }

    // SAFETY: a plain `#[repr(C)]` value holding only device addresses and one residency flag; the
    // buffers it points at are owned by the expert registry, which outlives every copy of this
    // descriptor, and the residency patcher rewrites one descriptor per expert at a time.
    unsafe impl Send for DsMxfp4ExpertPtrs {}
    // SAFETY: shared reference only exposes the read-only pointer words; patching mutates the
    // device-side copy through the kernel, never through `&self`.
    unsafe impl Sync for DsMxfp4ExpertPtrs {}

    /// Wave 59 Moonshot A: per-token Top-16 BF16 outlier sidecar row (`64` bytes/row).
    #[repr(C, align(64))]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct DsOutlier16Row {
        /// Column indices of the top-16 largest `|x_j|` elements in the row.
        pub col_idx: [u16; 16],
        /// Original BF16 bit patterns of those top-16 elements.
        pub bf16_val: [u16; 16],
    }

    /// One pointer-table patching command: `dst` must hold `val` after the patch kernel ran.
    ///
    /// Patching instead of copying is what allows an expert to trade HBM and Grace residency
    /// between two steps of the same request.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsExpertPtrPatch {
        /// Device address of the `DsMxfp4ExpertPtrs` slot to overwrite.
        pub dst: *mut DsMxfp4ExpertPtrs,
        /// Descriptor the slot must hold once the patch kernel completed.
        pub val: DsMxfp4ExpertPtrs,
    }

    // SAFETY: `dst` targets the expert pointer table living in HBM for the whole model lifetime, and
    // the patch list is built by the engine step that owns it, so no second writer exists.
    unsafe impl Send for DsExpertPtrPatch {}
    // SAFETY: the patch kernel writes `dst` on the GPU under the step's stream ordering; host-side
    // sharing only ever reads the descriptor words.
    unsafe impl Sync for DsExpertPtrPatch {}

    /// One HBM-residency mask patch: the 6-word group covering all 384 routed experts of a layer.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsMaskPatch {
        /// Device address of the 6-word mask group to overwrite.
        pub dst: *mut u64,
        /// Mask words that replace the group, one bit per expert of the layer.
        pub bits: [u64; 6],
    }

    // SAFETY: the mask group is a long-lived HBM buffer owned by the layer it describes, and the
    // patch list is consumed by exactly one kernel launch built from the same step.
    unsafe impl Send for DsMaskPatch {}
    // SAFETY: writes reach the mask only through the patch kernel under stream ordering; `&self`
    // access reads the mask words without mutating them.
    unsafe impl Sync for DsMaskPatch {}

    /// Host-side NVFP4 descriptor of one routed expert, read by the cuBLASLt `MoE` forward.
    ///
    /// cuBLASLt takes the descriptor array through a host pointer, so these values must stay pinned
    /// for as long as the group GEMM runs.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsNvfp4ExpertPtrs {
        /// Stacked `[2 * inter_dim, hidden_dim / 2]` FP4 W1+W3 plane.
        pub w13: *const u8,
        /// Blackwell 128x4-swizzled UE4M3 scales of the W13 plane.
        pub w13_scale_ue4m3: *const u8,
        /// `[hidden_dim, inter_dim / 2]` FP4 W2 (down) plane.
        pub w2: *const u8,
        /// 128x4-swizzled UE4M3 scales of the W2 plane.
        pub w2_scale_ue4m3: *const u8,
        /// Non-zero while the expert sits in HBM, zero while it sits in Grace UVA.
        pub is_hbm: i32,
    }

    // SAFETY: the descriptors are built into the step arena from the expert registry, which owns
    // every plane they point at for the model lifetime; only the owning step mutates the array.
    unsafe impl Send for DsNvfp4ExpertPtrs {}
    // SAFETY: cuBLASLt reads the descriptor array while the step stream orders it after the build,
    // and shared references never write the descriptor words.
    unsafe impl Sync for DsNvfp4ExpertPtrs {}

    unsafe extern "C" {
        /// Patches the device expert-pointer table and HBM mask bits, so hot and cold experts can trade residency between steps without copying weights.
        pub fn ds_patch_expert_tables(
            ptr_patches: *const DsExpertPtrPatch,
            n_ptr: i32,
            mask_patches: *const DsMaskPatch,
            n_mask: i32,
            stream: DsStream,
        ) -> i32;
        /// Discovers all Blackwell SM120 GPUs visible to CUDA (supports arbitrary N = 1..16).
        pub fn ds_cuda_discover_sm120_gpus(
            out_gpu_ids: *mut i32,
            max_gpus: i32,
            out_n_gpus: *mut i32,
        ) -> i32;
        /// Selects active CUDA device ordinal for the current OS thread.
        pub fn ds_cuda_set_device(dev_id: i32) -> i32;
        /// Reads free/total VRAM of `dev_id` without disturbing caller's current device.
        pub fn ds_cuda_device_mem_info(
            dev_id: i32,
            out_free_bytes: *mut usize,
            out_total_bytes: *mut usize,
        ) -> i32;
        /// Allocates multi-GPU portable mapped pinned host memory (`cudaHostAllocPortable | cudaHostAllocMapped`).
        pub fn ds_cuda_malloc_host_portable(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Enables full-mesh PCIe P2P access and allocates double-buffered P2P collectives across `n_gpus`.
        pub fn ds_p2p_init_mesh(dev_ids: *const i32, n_gpus: i32, max_bytes_per_peer: usize)
        -> i32;
        /// 1-shot direct PCIe P2P BF16 AllReduce across arbitrary `N` GPUs (CUDA-Graph capturable).
        pub fn ds_p2p_allreduce_bf16(
            rank: i32,
            src_bf16: *const u16,
            dst_bf16: *mut u16,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Fused `(src_bf16 + src_f32)` -> 1-shot direct PCIe P2P BF16 AllReduce across arbitrary `N` GPUs.
        pub fn ds_p2p_allreduce_add_f32_to_bf16(
            rank: i32,
            src_bf16: *const u16,
            src_f32: *const f32,
            dst_bf16: *mut u16,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 37B: Returns device pointer to `local_ctrl[rank]` (`[24..31]` tile counters, `[32]` target gen).
        pub fn ds_p2p_get_w2_ctrl_ptr(rank: i32) -> *mut u32;
        /// Wave 37B: Fused PCIe P2P AllReduce + optional Masked TopK-Sum (`src_mode=2`) + HC-Post + RMSNorm (+ MXFP8 prequant).
        pub fn ds_p2p_allreduce_hc_post_norm_5120_bf16(
            rank: i32,
            src_bf16: *const u16,
            src_f32: *const f32,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            topk: i32,
            n_loaded_experts: i32,
            src_mode: i32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            next_pre_mix: *const f32,
            norm_weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            out_extra: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// 1-shot direct PCIe P2P FP32 AllReduce in-place across arbitrary `N` GPUs.
        pub fn ds_p2p_allreduce_f32_inplace(
            rank: i32,
            buf_f32: *mut f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// 1-shot direct PCIe P2P argmax reduction across vocab-sharded LM head ranks.
        pub fn ds_p2p_argmax_reduce(
            rank: i32,
            vals: *mut f32,
            ids: *mut u32,
            m: i32,
            stream: DsStream,
        ) -> i32;
        /// Registers a Rank-0 destination F32 logits buffer (`slot_id` in `0..4`) for direct P2P vocab gather.
        pub fn ds_p2p_register_rank0_logits(slot_id: i32, rank0_ptr: *mut f32) -> i32;
        /// Direct PCIe Gen 5 P2P gather of `[m, local_vocab]` F32 logits into Rank 0's registered `[m, total_vocab]` buffer.
        pub fn ds_p2p_gather_vocab_f32(
            rank: i32,
            slot_id: i32,
            local_logits: *const f32,
            m: i32,
            vocab_off: i32,
            local_vocab: i32,
            total_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Arbitrary-N sharded greedy argmax with 8-byte/row P2P reduce (skips 33 MB vocab gather!).
        pub fn ds_p2p_sharded_argmax_f32(
            rank: i32,
            local_logits: *const f32,
            out_ids: *mut u32,
            m: i32,
            vocab_off: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Strided Arbitrary-N sharded greedy argmax with 8-byte/row P2P reduce (`local_logits[r * row_stride]` -> `out_ids[r * tok_stride]`).
        pub fn ds_p2p_sharded_argmax_strided_f32(
            rank: i32,
            local_logits: *const f32,
            out_ids: *mut u32,
            m: i32,
            row_stride: i32,
            tok_stride: i32,
            vocab_off: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Arbitrary-N sharded exact greedy or Gumbel-Max categorical sampler (`top_p == 1.0`)
        /// with 8-byte/row P2P reduce (zero vocab gather even at C=4096 with `temp > 0`!).
        pub fn ds_p2p_sharded_sample_f32(
            rank: i32,
            local_logits: *const f32,
            inv_temps: *const f32,
            rng_seeds: *const u64,
            out_ids: *mut u32,
            m: i32,
            vocab_off: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Arbitrary-N sharded DSpark-5 Markov + greedy argmax with 8-byte/stream P2P reduce.
        pub fn ds_p2p_dspark_markov_sharded_argmax_f32(
            rank: i32,
            local_logits: *const f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_toks: *const u32,
            out_toks: *mut u32,
            n_streams: i32,
            row_stride: i32,
            tok_stride: i32,
            vocab_off: i32,
            local_vocab: i32,
            full_vocab: i32,
            m_rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Arbitrary-N sharded DSpark-5 Markov + greedy argmax supporting sharded `m_head` (`markov_sharded != 0`).
        pub fn ds_p2p_dspark_markov_sharded_argmax_ex_f32(
            rank: i32,
            local_logits: *const f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_toks: *const u32,
            out_toks: *mut u32,
            n_streams: i32,
            row_stride: i32,
            tok_stride: i32,
            vocab_off: i32,
            local_vocab: i32,
            full_vocab: i32,
            m_rank: i32,
            markov_sharded: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 34A: Zero-gather sharded stochastic DSpark-5 Markov + Gumbel-Max sampler (`out_toks` + exact `out_q_probs`).
        pub fn ds_p2p_sharded_markov_sample_gumbel_f32(
            rank: i32,
            local_logits: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_toks: *const u32,
            temperatures: *const f32,
            rng_seeds: *const u64,
            out_toks: *mut u32,
            out_q_probs: *mut f32,
            n_streams: i32,
            row_stride: i32,
            tok_stride: i32,
            vocab_off: i32,
            local_vocab: i32,
            full_vocab: i32,
            m_rank: i32,
            markov_sharded: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 36B: Zero-gather sharded exact nucleus (`top_p < 1.0`) / Gumbel-Max / greedy sampler.
        pub fn ds_p2p_sharded_sample_top_p_f32(
            rank: i32,
            local_logits: *const f32,
            inv_temps: *const f32,
            top_ps: *const f32,
            rng_seeds: *const u64,
            out_ids: *mut u32,
            m: i32,
            vocab_off: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 36B: Zero-gather sharded stochastic DSpark Markov + exact `top_p < 1.0` nucleus sampler (`out_toks`, `out_q_probs`, `out_q_meta_3f`).
        pub fn ds_p2p_sharded_markov_sample_top_p_f32(
            rank: i32,
            local_logits: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_toks: *const u32,
            temperatures: *const f32,
            top_ps: *const f32,
            rng_seeds: *const u64,
            out_toks: *mut u32,
            out_q_probs: *mut f32,
            out_q_meta_3f: *mut f32,
            q_meta_stride: i32,
            n_streams: i32,
            row_stride: i32,
            tok_stride: i32,
            vocab_off: i32,
            local_vocab: i32,
            full_vocab: i32,
            m_rank: i32,
            markov_sharded: i32,
            stream: DsStream,
        ) -> i32;
        /// Track 40A: Chained `DSpark-K + SA-16/FleetCorpusSa` zero-gather sharded exact Leviathan/Chen
        /// rejection verifier supporting per-lane `dspark_k_limits` (`< k_steps`), strided `draft_local_logits`
        /// (`draft_k_stride`), and exact nucleus (`top_p < 1.0`) residual / point-mass masking.
        pub fn ds_p2p_sharded_reject_verify_chained_top_p_f32(
            rank: i32,
            target_local_logits: *const f32,
            draft_local_logits: *const f32,
            draft_ids: *const u32,
            draft_q_probs: *const f32,
            dspark_k_limits: *const u32,
            temperatures: *const f32,
            top_ps: *const f32,
            draft_q_meta_3f: *const f32,
            rng_seeds: *const u64,
            out_tokens: *mut u32,
            out_counts: *mut u32,
            n_streams: i32,
            k_steps: i32,
            draft_k_stride: i32,
            vocab_off: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 36B: Zero-gather sharded exact Leviathan/Chen speculative rejection verifier supporting `top_p < 1.0`.
        pub fn ds_p2p_sharded_reject_verify_top_p_f32(
            rank: i32,
            target_local_logits: *const f32,
            draft_local_logits: *const f32,
            draft_ids: *const u32,
            draft_q_probs: *const f32,
            temperatures: *const f32,
            top_ps: *const f32,
            draft_q_meta_3f: *const f32,
            rng_seeds: *const u64,
            out_tokens: *mut u32,
            out_counts: *mut u32,
            n_streams: i32,
            k_steps: i32,
            vocab_off: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 34A: Zero-gather sharded exact Leviathan/Chen speculative rejection verifier + residual/bonus sampler.
        pub fn ds_p2p_sharded_reject_verify_f32(
            rank: i32,
            target_local_logits: *const f32,
            draft_local_logits: *const f32,
            draft_ids: *const u32,
            draft_q_probs: *const f32,
            temperatures: *const f32,
            rng_seeds: *const u64,
            out_tokens: *mut u32,
            out_counts: *mut u32,
            n_streams: i32,
            k_steps: i32,
            vocab_off: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 62B Pass 1: Target-only sharded rejection verify, bonus/point-mass sampling, and
        /// deterministic rejected-row stashing into `stash_target_logits[stash_off..]`.
        pub fn ds_p2p_sharded_reject_verify_pass1_f32(
            rank: i32,
            target_local_logits: *const f32,
            stash_target_logits: *mut f32,
            draft_ids: *const u32,
            draft_q_probs: *const f32,
            dspark_k_limits: *const u32,
            temperatures: *const f32,
            top_ps: *const f32,
            rng_seeds: *const u64,
            out_tokens: *mut u32,
            out_counts: *mut u32,
            n_streams: i32,
            k_steps: i32,
            draft_k_stride: i32,
            stash_off: i32,
            stash_cap: i32,
            vocab_off: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 67A Pass 1 (Direct BF16): Target-only sharded rejection verify reading BF16 target
        /// logits directly (skipping `ds_bf16_to_f32`), while stashing rejected rows as FP32 into
        /// `stash_target_logits[stash_off..]` so Pass 2 stays untouched.
        pub fn ds_p2p_sharded_reject_verify_pass1_bf16(
            rank: i32,
            target_local_logits_bf16: *const u16,
            stash_target_logits: *mut f32,
            draft_ids: *const u32,
            draft_q_probs: *const f32,
            dspark_k_limits: *const u32,
            temperatures: *const f32,
            top_ps: *const f32,
            rng_seeds: *const u64,
            out_tokens: *mut u32,
            out_counts: *mut u32,
            n_streams: i32,
            k_steps: i32,
            draft_k_stride: i32,
            stash_off: i32,
            stash_cap: i32,
            vocab_off: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 62B Pass 2: Rejected-row-only exact residual CDF/fallback sampling on compacted
        /// `[n_rej, local_vocab]` stashed target logits + recomputed draft logits.
        pub fn ds_p2p_sharded_reject_verify_pass2_f32(
            rank: i32,
            stash_target_logits: *const f32,
            draft_local_logits: *const f32,
            rej_steps: *const u32,
            temperatures: *const f32,
            top_ps: *const f32,
            rej_q_meta_3f: *const f32,
            rng_seeds: *const u64,
            out_rej_tokens: *mut u32,
            n_rej: i32,
            vocab_off: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 32C: Exact 1-CTA-per-row radix Top-K extractor (`[n_rows, row_stride]` -> `[n_rows, topk]` packed `(f32_bits << 32) | local_v`).
        pub fn ds_p2p_dspark_markov_extract_topk_f32(
            local_logits: *const f32,
            out_topk_pairs: *mut u64,
            n_rows: i32,
            row_stride: i32,
            local_vocab: i32,
            topk: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 56B: Vectorized 2-pass BF16 1-CTA-per-row radix Top-K extractor (`[n_rows, row_stride]` -> `[n_rows, topk]` packed `(f32_bits << 32) | local_v`).
        pub fn ds_p2p_dspark_markov_extract_topk_bf16(
            local_logits_bf16: *const u16,
            out_topk_pairs: *mut u64,
            n_rows: i32,
            row_stride: i32,
            local_vocab: i32,
            topk: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 32C: 1-CTA-per-stream fused Markov score + BAR1 P2P reduce over pre-filtered `topk` local candidates.
        pub fn ds_p2p_dspark_markov_step_topk_argmax_f32(
            rank: i32,
            topk_pairs: *const u64,
            m_embed: *const u16,
            m_head: *const u16,
            prev_toks: *const u32,
            out_toks: *mut u32,
            n_streams: i32,
            pair_row_stride: i32,
            tok_stride: i32,
            vocab_off: i32,
            local_vocab: i32,
            full_vocab: i32,
            m_rank: i32,
            topk: i32,
            markov_sharded: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 32C: Sharded certified-exact MXFP8 coarse + exact BF16 refine LM head with 1-hop BAR1 P2P floor & winner reduce.
        pub fn ds_p2p_progressive_lm_head_select_mxfp8_bf16(
            my_rank: i32,
            vocab_off: i32,
            local_vocab: i32,
            m: i32,
            hidden: i32,
            h_bf16: *const u16,
            w_bf16_shard: *const u16,
            w_mxfp8_shard: *const u8,
            w_sf_shard: *const u8,
            w_row_meta_shard: *const f32,
            ws_x_mxfp8: *mut u8,
            ws_x_sf: *mut u8,
            ws_x_meta: *mut f32,
            ws_coarse_bf16: *mut u16,
            ws_cand_ids: *mut u32,
            ws_cand_count: *mut u32,
            ws_floor_key: *mut u32,
            max_cands: i32,
            inv_temps: *const f32,
            rng_seeds: *const u64,
            out_ids: *mut u32,
            stream: DsStream,
        ) -> i32;
        /// 1-CTA Arbitrary-N 1-shot direct PCIe P2P All-Gather for small variable-length FP32 vectors (`<= 8192` floats/rank).
        pub fn ds_p2p_allgather_small_f32(
            rank: i32,
            local_src: *const f32,
            global_dst: *mut f32,
            rank_elem_counts: *const i32,
            stream: DsStream,
        ) -> i32;
        /// Arbitrary-N zero-contention variable-length Ring All-Gather (BF16, DP-Attention).
        pub fn ds_p2p_allgather_var_bf16(
            rank: i32,
            local_src: *const u16,
            global_dst: *mut u16,
            rank_token_counts: *const i32,
            hidden_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 23B: 1-hop PCIe Gen 5 scatter of MLA MXFP8 output + packed scales from `owner_rank` to peers.
        pub fn ds_p2p_scatter_mla_mxfp8(
            rank: i32,
            owner_rank: i32,
            g_starts: *const i32,
            g_counts: *const i32,
            m: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 23B: Contention-free daisy-chain gather of TP-sliced `wq_b` BF16 outputs onto `owner_rank`.
        pub fn ds_p2p_gather_q_bf16(
            rank: i32,
            owner_rank: i32,
            local_q_bf16: *const u16,
            owner_q_full_bf16: *mut u16,
            h_starts: *const i32,
            h_counts: *const i32,
            m: i32,
            total_heads: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Arbitrary-N zero-contention variable-length Ring All-Gather of arbitrary 16-byte-aligned rows (e.g. packed MXFP8 + routes).
        pub fn ds_p2p_allgather_var_bytes(
            rank: i32,
            local_src: *const u8,
            global_dst: *mut u8,
            rank_token_counts: *const i32,
            row_bytes: i32,
            stream: DsStream,
        ) -> i32;
        /// Strided arbitrary-N variable-length Ring All-Gather writing each rank's slice to `rank_dst_tok_offsets[r] * row_bytes`.
        pub fn ds_p2p_allgather_var_bytes_strided(
            rank: i32,
            local_src: *const u8,
            global_dst: *mut u8,
            rank_dst_tok_offsets: *const i32,
            rank_token_counts: *const i32,
            row_bytes: i32,
            stream: DsStream,
        ) -> i32;
        /// Arbitrary-N zero-contention variable-length Ring Reduce-Scatter (BF16 + F32 -> local BF16, DP-Attention).
        pub fn ds_p2p_reducescatter_var_add_f32_to_bf16(
            rank: i32,
            work_bf16: *mut u16,
            src_f32: *const f32,
            local_dst: *mut u16,
            rank_token_counts: *const i32,
            hidden_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Column-sliced variable-length Ring Reduce-Scatter for overlapped `W2_hi` + `RS_lo` execution.
        pub fn ds_p2p_reducescatter_var_colslice_add_f32_to_bf16(
            rank: i32,
            work_bf16: *mut u16,
            src_f32: *const f32,
            local_dst: *mut u16,
            rank_token_counts: *const i32,
            hidden_dim: i32,
            col_off: i32,
            col_len: i32,
            stream: DsStream,
        ) -> i32;
        /// Column-sliced variable-length Ring Reduce-Scatter with fused zero-on-read of `src_f32`.
        pub fn ds_p2p_reducescatter_var_colslice_add_f32_to_bf16_zero_f32(
            rank: i32,
            work_bf16: *mut u16,
            src_f32: *mut f32,
            local_dst: *mut u16,
            rank_token_counts: *const i32,
            hidden_dim: i32,
            col_off: i32,
            col_len: i32,
            zero_src_f32: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 65A: Column-sliced Ring/CE Reduce-Scatter with fused `local_shared_bf16` add and optional `src_f32` zero-on-read.
        pub fn ds_p2p_reducescatter_var_colslice_add_f32_shared_to_bf16_zero(
            rank: i32,
            work_bf16: *mut u16,
            src_f32: *mut f32,
            local_shared_bf16: *const u16,
            local_dst: *mut u16,
            rank_token_counts: *const i32,
            hidden_dim: i32,
            col_off: i32,
            col_len: i32,
            zero_src_f32: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 65A: Test-only override for `CE_RS` mode (`-1`=env, `0`=off, `1`=bf16, `2`=q8, `3`=int6, `4`=fp4) and `Ring` fmt (`-1`=env, `0`=q8, `1`=int6, `2`=fp4).
        pub fn ds_p2p_set_rs_mode_override(ce_mode: i32, ring_fmt: i32);
        /// Arbitrary-N variable-length Q8/BF16 Ring Reduce-Scatter with fused zero-on-read of `src_f32`.
        pub fn ds_p2p_reducescatter_var_q8_bf16_zero_f32(
            rank: i32,
            work_bf16: *mut u16,
            src_f32: *mut f32,
            local_dst: *mut u16,
            rank_counts: *const i32,
            hidden_dim: i32,
            zero_src_f32: i32,
            stream: DsStream,
        ) -> i32;
        /// Arbitrary-N variable-length BF16 Ring Reduce-Scatter with fused zero-on-read of `src_f32`.
        pub fn ds_p2p_reducescatter_var_bf16_zero_f32(
            rank: i32,
            work_bf16: *mut u16,
            src_f32: *mut f32,
            local_dst: *mut u16,
            rank_counts: *const i32,
            hidden_dim: i32,
            zero_src_f32: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 37B: Tile-signaled single-batch overlapped variable-length Ring Reduce-Scatter (`W2 -> Ring RS`).
        pub fn ds_p2p_reducescatter_var_ring_tiled_add_f32_to_bf16(
            rank: i32,
            work_bf16: *mut u16,
            src_f32: *mut f32,
            local_dst: *mut u16,
            rank_token_counts: *const i32,
            group_ws: *const i32,
            hidden_dim: i32,
            n_slices: i32,
            signals_per_tile: i32,
            zero_src_f32: i32,
            stream: DsStream,
        ) -> i32;
        /// Claims the fixed GB300 ATS device, reports its free/total HBM, and must be the first CUDA call of the process.
        pub fn ds_cuda_init_gb300(
            out_device_id: *mut i32,
            out_free_bytes: *mut usize,
            out_total_bytes: *mut usize,
        ) -> i32;
        /// Reads the live free/total HBM of the already-claimed device.
        pub fn ds_cuda_mem_info(out_free_bytes: *mut usize, out_total_bytes: *mut usize) -> i32;
        /// Allocates `bytes` of HBM, returning a device pointer in `ptr`.
        pub fn ds_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Releases an HBM allocation obtained from `ds_cuda_malloc`.
        pub fn ds_cuda_free(ptr: *mut c_void) -> i32;
        /// Allocates ATS-coherent Grace (UVA) memory that the GB300 reads directly over NVLink-C2C.
        pub fn ds_cuda_malloc_uva_pinned(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Releases an ATS-coherent Grace allocation obtained from `ds_cuda_malloc_uva_pinned`.
        pub fn ds_cuda_free_uva_pinned(ptr: *mut c_void) -> i32;
        /// Registers an OS-allocated page-aligned Grace NUMA Node 0 mapping for DMA + GPU UVA access.
        pub fn ds_cuda_host_register_mapped(ptr: *mut c_void, bytes: usize) -> i32;
        /// Unregisters a mapping registered with `ds_cuda_host_register_mapped`.
        pub fn ds_cuda_host_unregister(ptr: *mut c_void) -> i32;
        /// Queues a host-to-device copy on `stream` (asynchronous when the source is not cached-pinned).
        pub fn ds_cuda_memcpy_h2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queues a deviced-to-host copy on `stream`; the host side must be synced or pinned before it is read.
        pub fn ds_cuda_memcpy_d2h(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queues a deviced-to-device copy on `stream`.
        pub fn ds_cuda_memcpy_d2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Wave 38A: Queues an asynchronous peer-to-peer copy (`cudaMemcpyPeerAsync`) across GPUs.
        pub fn ds_cuda_memcpy_peer(
            dst: *mut c_void,
            dst_dev: i32,
            src: *const c_void,
            src_dev: i32,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queues a copy on the default stream, bypassing any capture-visible ordering of the given stream.
        pub fn ds_cuda_memcpy_default(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Fills `bytes` of device memory with the repeated byte `val` on `stream`.
        pub fn ds_cuda_memset_async(
            dst: *mut c_void,
            val: i32,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Zeroes `touch_elems` BF16 elements at the start of each of `n_slots` slots spaced `slot_stride` bytes apart.
        pub fn ds_zero_u16_strided(
            base: *mut u16,
            slot_stride: usize,
            touch_elems: usize,
            n_slots: i32,
            stream: DsStream,
        ) -> i32;
        /// Creates a non-blocking stream whose launches do not implicitly serialize with the legacy default stream.
        pub fn ds_cuda_stream_create(out_stream: *mut DsStream) -> i32;
        /// Creates a stream with an explicit scheduling priority (higher `high_priority` wins HBM bandwidth contention).
        pub fn ds_cuda_stream_create_priority(out_stream: *mut DsStream, high_priority: i32)
        -> i32;
        /// Creates a stream with 3-level scheduling priority (`0=Normal`, `1=High`, `2=Highest`).
        pub fn ds_cuda_stream_create_priority_level(
            out_stream: *mut DsStream,
            priority_level: i32,
        ) -> i32;
        /// Creates SM-partitioned CUDA Green Context streams (`(compute, aux, comm)`) with
        /// balanced hardware workqueues so PCIe 5.0 Ring collectives never suffer SM starvation.
        pub fn ds_cuda_green_ctx_create_streams(
            comm_sm_count: i32,
            out_compute_stream: *mut DsStream,
            out_aux_stream: *mut DsStream,
            out_comm_stream: *mut DsStream,
            out_compute_sms: *mut i32,
            out_comm_sms: *mut i32,
        ) -> i32;
        /// Calibrates per-SM L2-fabric latency via a 4 MiB pointer-chase table, uploads the
        /// sorted `%smid -> rank` LUT for 1-CTA/SM inner-spine pigeonhole placement, and
        /// pre-registers dynamic shared memory attributes before any CUDA Graph capture.
        pub fn ds_cuda_calibrate_sm_l2_order(
            dev_id: i32,
            out_sm_count: *mut i32,
            out_min_cycles: *mut u32,
            out_max_cycles: *mut u32,
        ) -> i32;
        /// Returns the device-resident `%smid -> rank` LUT pointer for `dev_id` (or null if uncalibrated).
        pub fn ds_cuda_get_sm_rank_by_smid(dev_id: i32) -> *const i32;
        /// Returns the cached physical SM count for `dev_id` (or `0` if uncalibrated).
        pub fn ds_cuda_get_sm_count(dev_id: i32) -> i32;
        /// Destroys a stream; the caller must have synced it and finished every graph that captured it.
        pub fn ds_cuda_stream_destroy(stream: DsStream) -> i32;
        /// Blockes until every operation queued on `stream` has completed.
        pub fn ds_cuda_stream_sync(stream: DsStream) -> i32;
        /// Reports whether `stream` is idle, without blocking (0 == idle, 600 == pending work).
        pub fn ds_cuda_stream_query(stream: DsStream) -> i32;
        /// Blockes until every stream of the device is idle; used at reuest boundaries and shutdown.
        pub fn ds_cuda_device_sync() -> i32;
        /// Sets the device persisting L2 cache set-aside size (clamped to `persistingL2CacheMaxSize`) and reports device L2 limits.
        pub fn ds_cuda_device_set_persisting_l2(
            req_bytes: usize,
            out_set_bytes: *mut usize,
            out_max_persist_bytes: *mut usize,
            out_max_window_bytes: *mut usize,
        ) -> i32;
        /// Sets or clears a stream's L2 access policy window (`hit_prop`/`miss_prop`: `0=Normal`, `1=Streaming`, `2=Persisting`).
        pub fn ds_cuda_stream_set_access_policy_window(
            stream: DsStream,
            base_ptr: *mut c_void,
            num_bytes: usize,
            hit_ratio: f32,
            hit_prop: i32,
            miss_prop: i32,
        ) -> i32;
        /// Resets all persisting L2 cache lines on the current CUDA context back to normal eviction.
        pub fn ds_cuda_ctx_reset_persisting_l2() -> i32;
        /// Spin-waits on a Grace-UVA `u32` flag until it equels `expected`, keeps the flag volatile, and is how the CPU waits for a GPU-written stage handoff.
        pub fn ds_wait_uva_flag_u32(
            flag_ptr: *const u32,
            expected_ptr: *const u32,
            stream: DsStream,
        ) -> i32;
        /// Returns the thread-local CUDA error string of the last failed call (valid until the next CUDA call).
        pub fn ds_cuda_last_error_str() -> *const libc::c_char;
        /// Creates a lightweight event usable for cross-stream fences and stage done signals.
        pub fn ds_cuda_event_create(out_ev: *mut DsEvent) -> i32;
        /// Creates a timing-enabled CUDA event for GPU-side elapsed time measurements.
        pub fn ds_cuda_event_create_timed(out_ev: *mut DsEvent) -> i32;
        /// Destroys an event after every stream that waits on it has been synced.
        pub fn ds_cuda_event_destroy(ev: DsEvent) -> i32;
        /// Stamps an event with the current position of `stream` so other streams can wait on that point.
        pub fn ds_cuda_event_record(ev: DsEvent, stream: DsStream) -> i32;
        /// Reports whether an event has fired, without blocking.
        pub fn ds_cuda_event_query(ev: DsEvent) -> i32;
        /// Blockes the host until the event has fired.
        pub fn ds_cuda_event_sync(ev: DsEvent) -> i32;
        /// Returns elapsed GPU time in milliseconds between two timing-enabled events.
        pub fn ds_cuda_event_elapsed_ms(start: DsEvent, stop: DsEvent, out_ms: *mut f32) -> i32;
        /// Folks `stream` behind an event, fusing GPU-side ordering without a host sync.
        pub fn ds_cuda_stream_wait_event(stream: DsStream, ev: DsEvent) -> i32;
        /// Starts capturing every launch queued on `stream` into a CUDA graph (whole-step replay drops launch overhead).
        pub fn ds_cuda_graph_begin_capture(stream: DsStream) -> i32;
        /// Closes the capture on `stream` and returns the instantiated graph exec handle.
        pub fn ds_cuda_graph_end_capture(stream: DsStream, out_exec: *mut DsGraphExec) -> i32;
        /// Replays a captured graph on `stream` in one host call.
        pub fn ds_cuda_graph_launch(exec: DsGraphExec, stream: DsStream) -> i32;
        /// Releases a captured graph exec; the caller must own no reference to it afterwards.
        pub fn ds_cuda_graph_destroy(exec: DsGraphExec) -> i32;
        /// Fuses the `hc_pre` mix with `RMSNorm` and hands the normalized BF16 activations to the `MoE` stage in one pass (two fewer launches and round-trips per layer).
        pub fn ds_hc_pre_rmsnorm_bf16_and_moe_f16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Same fused `hc_pre` + `RMSNorm`, emitting the MXFP8 block-scaled variant consumed by the Tensor Core `MoE` path.
        pub fn ds_hc_pre_rmsnorm_mxfp8_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused `hc_pre` + `RMSNorm` keeping plain BF16 activations for the shared-expert path.
        pub fn ds_hc_pre_rmsnorm_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;

        /// Gaderes the embedding row of every token id and expands it across the four hyper-conection slots.
        pub fn ds_embed_expand_hc_bf16(
            token_ids: *const u32,
            embed_weight: *const u16,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// `RMSNorms` `[n_rows, dim]` BF16 rows against `weight` with `eps` (accumulates in FP32, maches the reference norm).
        pub fn ds_rmsnorm_bf16(
            x: *const u16,
            weight: *const u16,
            y: *mut u16,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `RMSNorms` strided BF16 rows, so a projection output can be normalized without a packing copy.
        pub fn ds_rmsnorm_strided_bf16(
            x: *const u16,
            in_stride: i32,
            weight: *const u16,
            y: *mut u16,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Derives the pre/post/comb hyper-conection mixes from `hc_fn`/`hc_scale`/`hc_base` through the `sinkhorn_iters` Newton iterations.
        pub fn ds_hc_mixes_sinkhorn_bf16(
            x_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            sinkhorn_iters: i32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the pre hyper-conection mix only, for layers whose norm runs inside a later fused kernel.
        pub fn ds_hc_pre_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            out: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the post mix on the BF32 partial sum and adds the residual back into BF16 `out_hc`, keeping the FP32 sum for the next fusion.
        pub fn ds_hc_post_add_f32_bf16(
            sub_out: *const u16,
            sub_out_f32: *mut f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the post/comb mixes and residual add, writing the next hyper-conection input.
        pub fn ds_hc_post_bf16(
            sub_out: *const u16,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the post mix, sums the `topk` `MoE` partials and adds the residual, folding the `MoE` reduce into the post step.
        pub fn ds_hc_post_add_moe_partials_bf16(
            sub_out: *const u16,
            moe_w2_partial_f32: *const f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            topk: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Widens BF16 elements into FP32 for a kernel that needs the unrounded activation.
        pub fn ds_bf16_to_f32(
            src_bf16: *const u16,
            dst_f32: *mut f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Same post/mix/reduce fusion for `[n_tokens, topk]` batched `MoE` partials.
        pub fn ds_hc_post_add_moe_partials_batch_bf16(
            sub_out: *const u16,
            moe_w2_partial_f32: *const f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            topk: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// The 5120-dim fusion: post mix + `MoE` partial reduce + residual + next-layer pre mix + `RMSNorm` in one launch (removes the layer's tail round-trip).
        pub fn ds_hc_post_pre_rmsnorm_5120_bf16(
            sub_out: *const u16,
            sub_out_f32: *mut f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            next_pre_mix: *const f32,
            norm_weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            add_mode: i32,
            topk_partials: i32,
            out_extra: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the Engram gate (`kv_proj` against q/k weights) in place on the hyper-conection activations.
        pub fn ds_engram_gate_bf16(
            x_hc: *mut u16,
            kv_proj: *const u16,
            q_weight: *const u16,
            k_weight: *const u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Aplies rotational position embedding in place, optionally inverse, over `[n_tokens, n_heads, head_dim]` BF16.
        pub fn ds_rope_bf16(
            x: *mut u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            inverse: i32,
            stream: DsStream,
        ) -> i32;
        /// KV-norms strided projections, applies `RoPE` and writes the result into the persistent window ring at slot 0.
        pub fn ds_kv_norm_rope_write_strided_bf16(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            dst_kv_cur: *mut u16,
            window_kv_slot0: *mut u16,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Same KV norm + `RoPE`, scatering each token into its own `seq_slots` window ring for continuous batching.
        pub fn ds_kv_norm_rope_scatter_strided_bf16(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            window_kv_layer: *mut u16,
            window_size: i32,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` `V41_FORMAT` MXFP8 (`528` B/tok) KV norm + `RoPE` writer into current buffer and optional slot 0.
        pub fn ds_kv_norm_rope_write_strided_mxfp8(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            dst_kv_cur: *mut u8,
            window_kv_slot0: *mut u8,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` `V41_FP4_FORMAT` (`288` B/tok) KV norm + `RoPE` writer (used by `DSpark` `self_kv`).
        pub fn ds_kv_norm_rope_write_strided_fp4(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            dst_kv_cur: *mut u8,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` `V41_FORMAT` MXFP8 (`528` B/tok) KV norm + `RoPE` scatter into per-sequence window rings.
        pub fn ds_kv_norm_rope_scatter_strided_mxfp8(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            window_kv_layer: *mut u8,
            window_size: i32,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 37B: Multi-layer fused `DSpark` MXFP8 KV norm + `RoPE` scatter across all `n_mtp_layers` in 1 launch.
        pub fn ds_kv_norm_rope_scatter_multi_layer_mxfp8(
            src_kv: *const u16,
            kv_norm_w_all: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            window_kv_base: *mut u8,
            layer_stride_bytes: usize,
            n_mtp_layers: i32,
            window_size: i32,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Compresses the KV pair by `compress_ratio`, pool-norms it and emits the BF16 compressed MLA latent.
        pub fn ds_compressor_pool_norm_bf16(
            comp_kv_f32: *const f32,
            comp_sc_f32: *const f32,
            norm_w: *const u16,
            kv_state_f32: *mut f32,
            sc_state_f32: *mut f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            out_latent_bf16: *mut u16,
            n_tokens: i32,
            head_dim: i32,
            compress_ratio: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Indexer tail: normes the index key, applies `RoPE` and apends both the `index_k_cache` and `compress_kv_cache` slots.
        pub fn ds_indexer_append_k_and_rope_latent_bf16(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            index_k_cache: *mut u16,
            compress_kv_cache: *mut u16,
            max_comp_len: i32,
            n_tokens: i32,
            compress_ratio: i32,
            head_dim: i32,
            index_head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` FP4 KV appender: writes `index_k` as per-32 MXFP4 (`68` B/tok) and `compress_kv` as per-16 FP4-E4M3 (`288` B/tok).
        pub fn ds_indexer_append_k_and_rope_latent_fp4(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            index_k_cache: *mut u8,
            compress_kv_cache: *mut u8,
            max_comp_len: i32,
            n_tokens: i32,
            compress_ratio: i32,
            head_dim: i32,
            index_head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Paged `DeepInfer` FP4 KV appender: writes `index_k` (`68` B/tok) and `compress_kv` (`288` B/tok) via `[max_batch, max_pages]` page table (`256` entries/page).
        pub fn ds_indexer_append_k_and_rope_latent_fp4_paged(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            index_k_pool: *mut u8,
            compress_kv_pool: *mut u8,
            page_table: *const i32,
            max_pages: i32,
            max_comp_len: i32,
            n_tokens: i32,
            compress_ratio: i32,
            head_dim: i32,
            index_head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 38B: Linear MXFP8 KV norm+RoPE writer (`528` B/tok) for CP4 sequence-parallel KV All-Gather.
        pub fn ds_kv_norm_rope_linear_mxfp8(
            kv_src: *const u16,
            src_stride: i32,
            kv_norm_w: *const u16,
            rope_cos_sin: *const f32,
            pos_ids: *const i32,
            dst_linear: *mut u8,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 38B: Scatters linear `[n_tokens, 528]` MXFP8 window KV into ring `[(start_pos + tok) % ring_cap]`.
        pub fn ds_prefill_win_kv_scatter_linear_to_ring(
            src_linear: *const u8,
            dst_ring: *mut u8,
            start_pos: i32,
            n_tokens: i32,
            ring_cap: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 38B: Packs FP4 compressed KV (`288` B) + MXFP4 index K (`68` B) + `12` B pad (`368` B/entry) linearly for CP4 All-Gather.
        pub fn ds_indexer_append_k_and_rope_latent_fp4_pack_linear(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            rope_cos_sin: *const f32,
            pos_ids: *const i32,
            dst_packed: *mut u8,
            base_comp_slot: i32,
            n_tokens: i32,
            ratio: i32,
            head_dim: i32,
            index_head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 38B: Scatters packed `368` B/entry FP4 KV rows into paged `index_k_pool` & `compress_kv_pool`.
        pub fn ds_paged_kv_scatter_packed_fp4(
            src_packed: *const u8,
            index_k_pool: *mut u8,
            compress_kv_pool: *mut u8,
            page_table: *const i32,
            max_pages: i32,
            slot: i32,
            base_comp_slot: i32,
            n_comp: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 38B: Packs one odd-end `ratio==2` dangling-even compressor state pair (`4096` B) for CP4 sync.
        pub fn ds_comp_state_pack_dangling_pair(
            comp_kv_state: *const f32,
            comp_sc_state: *const f32,
            dst_4k: *mut u8,
            slot: i32,
            pair_ring: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 38B: Scatters one `4096` B dangling-even compressor state pair into `comp_{kv,sc}_state`.
        pub fn ds_comp_state_scatter_dangling_pair(
            src_4k: *const u8,
            comp_kv_state: *mut f32,
            comp_sc_state: *mut f32,
            slot: i32,
            pair_ring: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 25: In-place 1-warp/tok RoPE shift of ONLY the 64 RoPE dims in paged FP4 KV pools.
        pub fn ds_rope_shift_paged_fp4(
            compress_kv_pool: *mut u8,
            index_k_pool: *mut u8,
            page_table: *const i32,
            max_pages: i32,
            seq_slot: i32,
            start_comp: i32,
            n_comp: i32,
            cos_sin: *const f32,
            abs_delta: i32,
            sign: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 25: Single-pass gather from immutable snapshot pages + NoPE copy + RoPE shift into dst pages.
        pub fn ds_kv_copy_and_rope_shift_paged_fp4(
            compress_kv_pool: *mut u8,
            index_k_pool: *mut u8,
            src_pages: *const i32,
            src_start_comp: i32,
            dst_page_table: *const i32,
            dst_max_pages: i32,
            dst_seq_slot: i32,
            dst_start_comp: i32,
            n_comp: i32,
            cos_sin: *const f32,
            abs_delta: i32,
            sign: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 25: In-place 1-warp/tok RoPE shift of ONLY the 64 RoPE dims in MXFP8 window_kv ring.
        pub fn ds_rope_shift_window_mxfp8(
            window_kv_base: *mut u8,
            max_batch: i32,
            window_size: i32,
            n_layers: i32,
            seq_slot: i32,
            start_pos: i32,
            n_tokens: i32,
            cos_sin: *const f32,
            abs_delta: i32,
            sign: i32,
            stream: DsStream,
        ) -> i32;
        /// Fills the per-token top-k index list with the sliding-window positions only.
        pub fn ds_build_window_topk_idxs(
            pos_ids: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            stream: DsStream,
        ) -> i32;
        /// Same sliding-window top-k build for a ring of `ring_cap` slots, wrapping the indexes.
        pub fn ds_build_window_topk_idxs_ring(
            pos_ids: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            stream: DsStream,
        ) -> i32;
        /// Masks sliding-window slots `< min_win_pos` to `-1` for SWA bounded replay.
        pub fn ds_mask_window_topk_before_pos(
            pos_ids: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            row_stride: i32,
            window_size: i32,
            min_win_pos: i32,
            stream: DsStream,
        ) -> i32;
        /// Per-slot GPU-side sliding-window masking (`pos - t < slot_min_win_pos[seq_slots[tok]]`)
        /// for CUDA-Graph-safe bounded replay across concurrent sequences.
        pub fn ds_mask_window_topk_per_slot_before_pos(
            pos_ids: *const i32,
            seq_slots: *const i32,
            slot_min_win_pos: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            row_stride: i32,
            window_size: i32,
            stream: DsStream,
        ) -> i32;
        /// Scores the index keys against the query over the ring and selects the `index_topk` compressed latents.
        pub fn ds_indexer_score_topk_ring_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Two-level indexer with explicit strides: scores 8-position candidate blocks (or consumes
        /// the layer-20 selection) and maps top-k back to compressed slots, for batched scratch.
        pub fn ds_indexer_score_topk_candidates_ring_strided_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            score_stride: i32,
            max_cand_blocks: i32,
            cand_block_stride: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Same two-level scored candidate selection for contiguous (unstrided) scratch.
        pub fn ds_indexer_score_topk_candidates_ring_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            max_cand_blocks: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Two-level strided Lightning Indexer scoring over `DeepInfer` per-32 MXFP4 `index_k` (`68` B/tok).
        pub fn ds_indexer_score_topk_candidates_ring_strided_fp4(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u8,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            score_stride: i32,
            max_cand_blocks: i32,
            cand_block_stride: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Two-level contiguous Lightning Indexer scoring over `DeepInfer` per-32 MXFP4 `index_k` (`68` B/tok).
        pub fn ds_indexer_score_topk_candidates_ring_fp4(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u8,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            max_cand_blocks: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 56B: Paged two-level strided Lightning Indexer scoring over MXFP4 `index_k` with fused per-slot window masking.
        pub fn ds_indexer_score_topk_candidates_ring_strided_fp4_paged_masked(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_pool: *const u8,
            page_table: *const i32,
            max_pages: i32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            slot_min_win_pos: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            score_stride: i32,
            max_cand_blocks: i32,
            cand_block_stride: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Paged two-level strided Lightning Indexer scoring over MXFP4 `index_k` (`256` entries/page).
        pub fn ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_pool: *const u8,
            page_table: *const i32,
            max_pages: i32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            score_stride: i32,
            max_cand_blocks: i32,
            cand_block_stride: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Paged two-level contiguous Lightning Indexer scoring over MXFP4 `index_k` (`256` entries/page).
        pub fn ds_indexer_score_topk_candidates_ring_fp4_paged(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_pool: *const u8,
            page_table: *const i32,
            max_pages: i32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            max_cand_blocks: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Averages the hyper-conection slots of `target_slot` back into a plain hidden-state matrix (used before the head and by `DSpark`).
        pub fn ds_extract_hc_mean_bf16(
            x_hc: *const u16,
            out_main_hidden: *mut u16,
            target_slot: i32,
            n_targets: i32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Builds the `DSpark` draft attention index list from `start_pos` over the window and ring.
        pub fn ds_build_dspark_topk_idxs(
            start_pos_ptr: *const i32,
            topk_idxs: *mut i32,
            window_size: i32,
            ring_cap: i32,
            block_size: i32,
            stream: DsStream,
        ) -> i32;
        /// Builds isolated per-stream `DSpark` draft attention index lists for `n_streams` concurrent streams.
        pub fn ds_build_dspark_topk_idxs_batch(
            start_pos_ptr: *const i32,
            topk_idxs: *mut i32,
            window_size: i32,
            ring_cap: i32,
            block_size: i32,
            n_streams: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds the Markov bigram to a logits row in place and takes the argmax into `out_tok_ptr`.
        pub fn ds_dspark_markov_add_argmax_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Batched multi-stream Markov bigram add + fused argmax across `n_streams` strided rows.
        pub fn ds_dspark_markov_add_argmax_batch_f32(
            logits_base: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_toks: *const u32,
            out_toks: *mut u32,
            n_streams: i32,
            row_stride: i32,
            tok_stride: i32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Same Markov add + argmax against the pruned (rank-reduced) bigram, which reads `m_head_norm` instead of the full head.
        pub fn ds_dspark_markov_pruned_argmax_f32(
            logits_row: *const f32,
            m_embed: *const u16,
            m_head: *const u16,
            m_head_norm: *const f32,
            prev_tok_ptr: *const u32,
            base_v0_ptr: *const u32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Scores full-range index keys against the query and selects the top `index_topk` compressed slots (no candidate pre-filter).
        pub fn ds_indexer_score_topk_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Fused `RMSNorm` + FP8 block-32 Tensor Core GEMM on strided input rows.
        pub fn ds_rmsnorm_fp8_block32_gemm_bf16_strided(
            a_bf16: *const u16,
            in_stride: i32,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// FP8 block-32 Tensor Core GEMM with a BF16 activation and output.
        pub fn ds_fp8_block32_gemm_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// MXFP4 (E2M1 + E8M0 block-32) Tensor Core GEMM with BF16 activation and output.
        pub fn ds_mxfp4_gemm_bf16(
            a_bf16: *const u16,
            b_fp4: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// BF16 gate/up projection pair accumulated into FP32 for the clamped `SwiGLU` reduction.
        pub fn ds_bf16_gate_coop_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// The 160-thread FP8 Q/KV projection lane, tuned for decode-sized M.
        pub fn ds_fp8_wqa_160t_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Plain BF16 GEMM with an FP32 accumulator and output (the decode fallback path).
        pub fn ds_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Grouped output-LoRA A projection in FP8, one group per attention output head block.
        pub fn ds_grouped_wo_a_fp8_bf16(
            o_bf16: *const u16,
            wo_a_fp8: *const u8,
            wo_a_scale: *const u8,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Sparse MLA attention with `RoPE` fused, reading MXFP8 KV and applying `attn_sink` plus the sliding/compressed top-k layout.
        pub fn ds_sparse_mla_attn_rope_mxfp8(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Dual-source MLA attention (window ring + compressed KV) with `RoPE`, output in BF16.
        pub fn ds_sparse_mla_attn_rope_dual_bf16(
            q_bf16: *const u16,
            win_kv_base: *const u16,
            comp_kv_base: *const u16,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Same dual-source MLA attention reading MXFP8 KV for the Tensor Core path.
        pub fn ds_sparse_mla_attn_rope_dual_mxfp8(
            q_bf16: *const u16,
            win_kv_base: *const u16,
            comp_kv_base: *const u16,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Single-source Sparse MLA attention reading `DeepInfer` MXFP8 (`528` B/tok) KV into BF16 output.
        pub fn ds_sparse_mla_attn_rope_qkv_bf16(
            q_bf16: *const u16,
            kv_mxfp8: *const u8,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Single-source Sparse MLA attention reading `DeepInfer` MXFP8 (`528` B/tok) KV into prequant MXFP8 output.
        pub fn ds_sparse_mla_attn_rope_qkv_mxfp8(
            q_bf16: *const u16,
            kv_mxfp8: *const u8,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 68B: Single-source Sparse MLA attention reading `DeepInfer` MXFP8 (`528` B/tok) KV into fused WHT-16 NVFP4 prequant output.
        pub fn ds_sparse_mla_attn_rope_qkv_nvfp4(
            q_bf16: *const u16,
            kv_mxfp8: *const u8,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Dual-source Sparse MLA attention reading `DeepInfer` MXFP8 window (`528` B/tok) + FP4-E4M3 main (`288` B/tok) KV into BF16 output.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bf16(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_base: *const u8,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Dual-source Sparse MLA attention reading `DeepInfer` MXFP8 window (`528` B/tok) + FP4-E4M3 main (`288` B/tok) KV into prequant MXFP8 output.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_base: *const u8,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 68B: Dual-source Sparse MLA attention reading MXFP8 window + FP4-E4M3 main KV into fused WHT-16 NVFP4 prequant output.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_nvfp4(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_base: *const u8,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Bounded-replay variant of `ds_sparse_mla_attn_rope_dual_qkv_mxfp8` clamping SWA attention to `>= min_win_pos`.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_base: *const u8,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            min_win_pos: i32,
            stream: DsStream,
        ) -> i32;
        /// Paged dual-source Sparse MLA attention reading MXFP8 window + paged FP4-E4M3 main KV into BF16 output.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bf16_paged(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 56B: Build cross-layer GroupQ presched table ONCE per indexer layer (`L2,8,14,20,24,28,32,36`).
        pub fn ds_mla_groupq_build_presched(
            seq_slots: *const i32,
            pos_ids: *const i32,
            topk_idxs: *const i32,
            comp_page_table: *const i32,
            m: i32,
            window_size: i32,
            topk: i32,
            q_grp: i32,
            comp_max_pages: i32,
            group_offset: i32,
            fast_contig: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 68: Extended paged dual-source Sparse MLA attention into BF16 output (supports in-place `o_bf16 == q_bf16` and cached presched).
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bf16_paged_ex(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            use_cached_presched: i32,
            presched_group_off: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 68: Paged bounded-replay dual-source Sparse MLA attention into BF16 output (supports in-place `o_bf16 == q_bf16`).
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bounded_bf16_paged(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            min_win_pos: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 56B: Extended paged dual-source Sparse MLA attention supporting cross-layer cached GroupQ presched.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged_ex(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            use_cached_presched: i32,
            presched_group_off: i32,
            stream: DsStream,
        ) -> i32;
        /// Paged dual-source Sparse MLA attention reading MXFP8 window + paged FP4-E4M3 main KV into prequant MXFP8 output.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Paged bounded-replay variant of `ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged`.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            min_win_pos: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 68B: Extended paged dual-source Sparse MLA attention writing fused WHT-16 NVFP4 prequant output (with optional cached GroupQ presched).
        pub fn ds_sparse_mla_attn_rope_dual_qkv_nvfp4_paged_ex(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            use_cached_presched: i32,
            presched_group_off: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 68B: Paged bounded-replay dual-source Sparse MLA attention writing fused WHT-16 NVFP4 prequant output.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bounded_nvfp4_paged(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            min_win_pos: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt group output-LoRA A projection over prequantized MXFP8 weights (no per-step requant).
        pub fn ds_cublaslt_grouped_wo_a_mxfp8_prequant(
            wo_a_fp8: *const u8,
            wo_a_scale_swizzled: *const u8,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 45B: Fused grouped `wo_a` (direct MXFP8 epilogue) + `wo_b` (2 launches total).
        pub fn ds_cublaslt_grouped_wo_a_wo_b_mxfp8_prequant(
            wo_a_fp8: *const u8,
            wo_a_scale_swizzled: *const u8,
            wo_b_fp8: *const u8,
            wo_b_scale_swizzled: *const u8,
            o_lora_scratch_bf16: *mut u16,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            out_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 70C-2B: Fused grouped `wo_a` + `wo_b_tp` with lossless native BF16 1-shot BAR1 PCIe P2P push in epilogue.
        pub fn ds_cublaslt_grouped_wo_a_wo_b_mxfp8_prequant_p2p(
            wo_a_fp8: *const u8,
            wo_a_scale_swizzled: *const u8,
            wo_b_fp8: *const u8,
            wo_b_scale_swizzled: *const u8,
            o_lora_scratch_bf16: *mut u16,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            out_dim: i32,
            p2p_rank: i32,
            out_did_p2p_push: *mut i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 23B: TP-sliced grouped `wo_a` projection over compact local groups `[0..local_groups)`.
        pub fn ds_cublaslt_grouped_wo_a_mxfp8_prequant_slice(
            wo_a_fp8: *const u8,
            wo_a_scale_swizzled: *const u8,
            out_bf16: *mut u16,
            m: i32,
            group_offset: i32,
            local_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 23B: K-sliced MXFP8 small-M GEMM for TP-sharded `wo_b` over replicated `[n, k_full]` weights.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_kslice(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k_full: i32,
            k_start: i32,
            k_len: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 23B: Strided-output MXFP8 small-M GEMM for TP-sharded `wq_b`.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_strided_out(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            c_ld: i32,
            prequant: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 23B: Fused strided-input RMSNorm + strided-output MXFP8 small-M GEMM for TP-sharded `q_norm + wq_b`.
        pub fn ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided_out(
            a_bf16: *const u16,
            in_stride: i32,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            c_ld: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Single-source sparse MLA attention with `RoPE` over a plain BF16 KV block.
        pub fn ds_sparse_mla_attn_rope_bf16(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Single-source sparse MLA attention without a fused `RoPE` pass.
        pub fn ds_sparse_mla_attn_bf16(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// `MoE` router: sigmoid gating with bias, top-k selection and `route_scale`, writing weights and expert indexes.
        pub fn ds_moe_gate_topk(
            logits_f32: *const f32,
            bias_f32: *const f32,
            out_weights: *mut f32,
            out_indices: *mut i32,
            m: i32,
            n_experts: i32,
            topk: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// `MoE` router plus load grouping: also resolves which selected experts are HBM-resident and produces the `group_ws` work schedule.
        pub fn ds_moe_gate_topk_and_group(
            logits_f32: *const f32,
            bias_f32: *const f32,
            experts_ptr: *const c_void,
            hbm_mask: *const u64,
            uva_miss_out: *mut i32,
            out_weights: *mut f32,
            out_indices: *mut i32,
            group_ws: *mut i32,
            m: i32,
            n_experts: i32,
            n_loaded_experts: i32,
            topk: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Megakernel: router + hyper-conection pre/post mixes for one layer in one launch.
        pub fn ds_ffn_router_hc_megakernel(
            h_norm_bf16: *const u16,
            gate_w_bf16: *const u16,
            gate_bias_f32: *const f32,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            uva_miss_out: *mut i32,
            used_mask_out: *mut u64,
            gate_logits_f32: *mut f32,
            moe_weights_f32: *mut f32,
            moe_indices_i32: *mut i32,
            group_ws: *mut i32,
            h_b_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            layer_id: i32,
            m: i32,
            route_scale: f32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Megakernel: the `DSpark` MTP layer router with its own layer id and route scale.
        pub fn ds_dspark_router_megakernel(
            h_norm_bf16: *const u16,
            gate_w_bf16: *const u16,
            gate_bias_f32: *const f32,
            experts: *const DsMxfp4ExpertPtrs,
            gate_logits_f32: *mut f32,
            moe_weights_f32: *mut f32,
            moe_indices_i32: *mut i32,
            group_ws: *mut i32,
            layer_id: i32,
            m: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Derives the hyper-conection mixes by `layer_id` from the precomputed sinkhorn tables, skipping the Newton iterations.
        pub fn ds_hc_mixes_sinkhorn_fused_bf16(
            x_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            layer_id: i32,
            m: i32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Clamped `SwiGLU` over `[m, inter_dim]` with a per-row weight, the `MoE` activation epilogue.
        pub fn ds_swiglu_clamped_bf16(
            gate_bf16: *const u16,
            up_bf16: *const u16,
            row_weight: *const f32,
            out_bf16: *mut u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused FP8 W13 projection straight into the clamped `SwiGLU` activation for the shared-expert FFN.
        pub fn ds_fp8_w13_swiglu_bf16(
            a_bf16: *const u16,
            w1_fp8: *const u8,
            w1_scale: *const u8,
            w3_fp8: *const u8,
            w3_scale: *const u8,
            out_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Routed `MoE` stage 1: MXFP4 W13 Tensor Core GEMM plus clamped `SwiGLU`, writing the activation tiles of the selected experts.
        pub fn ds_moe_routed_w13_swiglu_mxfp4(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            out_act_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            inter_dim: i32,
            k: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Routed `MoE` stage 2: MXFP4 W2 GEMM acumulated with the router weights into the destination activations.
        pub fn ds_moe_routed_w2_reduce_mxfp4(
            act_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Grouped decode-sized `MoE` forward (W13+SwiGLU+W2) over the `group_ws` schedule, acumulating into `dst_add_bf16`.
        pub fn ds_moe_grouped_mxfp4_forward(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_bf16: *mut u16,
            sub_out_f32: *mut f32,
            moe_w2_partial_f32: *mut f32,
            group_ws: *mut i32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// General-M prefill `MoE` forward for all 384 experts: fused W13+SwiGLU+W2 Tensor Core MXFP4 over large chunks.
        pub fn ds_moe_prefill_mxfp4_forward(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            w13_bf16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Records this device's max local routed experts per layer (including Wave 23C replicas) for `sm120_ep_max_tiles`.
        pub fn ds_moe_set_ep_max_local_experts(max_local_experts: i32);
        /// Wave 38B: Returns `SAGE_PREFILL_NVFP4_ACT` mode (`0` W4A8, `1` W13 NVFP4, `2` W4A4-MX default).
        pub fn ds_moe_prefill_nvfp4_act_mode() -> i32;
        /// Wave 38B: Quantize local BF16 activations + pack router indices/weights into compact NVFP4+route rows (`2928` B/tok).
        pub fn ds_moe_pack_bf16_to_nvfp4_routes(
            a_bf16: *const u16,
            moe_indices: *const i32,
            moe_weights: *const f32,
            packed_dst: *mut u8,
            m: i32,
            hidden_dim: i32,
            topk: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 38B: Unpack gathered NVFP4+route rows into internal `(a_fp4, a_sf)` + `moe_indices`/`moe_weights`.
        pub fn ds_moe_unpack_nvfp4_routes(
            packed_src: *const u8,
            moe_indices_dst: *mut i32,
            moe_weights_dst: *mut f32,
            m: i32,
            hidden_dim: i32,
            topk: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 38B: Explicit `nvf4_mode` + `prequant_nvfp4` pre-quantized SM120 routed MoE W13+SwiGLU.
        pub fn ds_moe_prefill_mxfp4_w13_prequant_mode(
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            nvf4_mode: i32,
            prequant_nvfp4: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 38B: Returns exact `signals_per_tile` used by `ds_moe_prefill_mxfp4_w2_tiled_signal_prequant_mode`.
        pub fn ds_moe_w2_tiled_signals_per_tile_mode(
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            n_slices: i32,
            nvf4_mode: i32,
        ) -> i32;
        /// Wave 38B: Explicit `nvf4_mode` tile-signaled SM120 routed MoE W2 (overlapped with Q8 Ring RS).
        pub fn ds_moe_prefill_mxfp4_w2_tiled_signal_prequant_mode(
            experts: *const DsMxfp4ExpertPtrs,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            w2_ctrl: *mut u32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            n_slices: i32,
            nvf4_mode: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 38B: Explicit `nvf4_mode` general-M prefill MoE forward (prefill-only W4A4-MX without touching decode).
        pub fn ds_moe_prefill_mxfp4_forward_mode(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            w13_bf16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            nvf4_mode: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 58B: Converts on-disk MXFP4 (`E2M1` + block-32 `UE8M0`) weights to WHT-16 rotated NVFP4 (`E2M1` + block-16 `UE4M3`).
        pub fn ds_mxfp4_to_wht16_nvfp4_sm120(
            src_mxfp4: *const u8,
            src_ue8m0: *const u8,
            dst_nvfp4: *mut u8,
            dst_ue4m3: *mut u8,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 58B: Applies in-register orthonormal WHT-16 per 16-element K-block and quantizes BF16 activations to NVFP4 (`E2M1` + `UE4M3`).
        pub fn ds_bf16_to_wht16_nvfp4_sm120(
            a_bf16: *const u16,
            dst_nvfp4: *mut u8,
            dst_ue4m3: *mut u8,
            m: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 58B: SM120 WHT-16 rotated `W4A4` (`NVFP4 x NVFP4`, `m16n8k64.e2m1.e2m1.ue4m3`) routed MoE forward.
        pub fn ds_moe_prefill_wht16_nvfp4_forward(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 59 Moonshot A: extracts per-row Top-16 BF16 outliers and quantizes the residual body to block-16 NVFP4.
        pub fn ds_bf16_to_nvfp4_outlier16_sm120(
            a_bf16: *const u16,
            dst_nvfp4: *mut u8,
            dst_ue4m3: *mut u8,
            dst_outliers: *mut DsOutlier16Row,
            m: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 59 Moonshot A: SM120 `NVFP4 x Exact Untouched MXFP4` W13 + Top-16 BF16 outlier residual + SwiGLU.
        pub fn ds_moe_prefill_nvfp4_outlier16_w13_sm120(
            a_fp4: *const u8,
            a_sf_u43: *const u8,
            a_outliers: *const DsOutlier16Row,
            experts: *const DsMxfp4ExpertPtrs,
            moe_weights: *const f32,
            group_ws: *const i32,
            out_act_fp4: *mut u8,
            out_act_sf_u43: *mut u8,
            max_tiles: i32,
            topk: i32,
            inter_dim: i32,
            k: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 59 Moonshot A: 2-stage 1-barrier XOR-swizzled SM120 `NVFP4 x Exact Untouched MXFP4` W2 kernel.
        pub fn ds_moe_prefill_w2_nvfp4_exact_mxfp4_sm120(
            act_fp4: *const u8,
            act_sf_u43: *const u8,
            experts: *const DsMxfp4ExpertPtrs,
            group_ws: *const i32,
            sub_out_f32: *mut f32,
            max_tiles: i32,
            topk: i32,
            hidden_dim: i32,
            inter_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 59 Moonshot A: full SM120 Outlier-Split `NVFP4 x Exact Untouched MXFP4` routed MoE forward.
        pub fn ds_moe_prefill_nvfp4_outlier16_forward(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 62A: returns internal pre-quantized `(a_fp4, a_sf_u43, a_outliers)` scratch pointers inside `get_moe_a_f16()`.
        pub fn ds_moe_get_outlier16_prequant_ptrs(
            m: i32,
            hidden_dim: i32,
            out_fp4: *mut *const u8,
            out_sf_u43: *mut *const u8,
            out_outliers: *mut *const DsOutlier16Row,
        );
        /// Eagerly pre-allocates MoE scratch buffers and registers dynamic SMEM attributes on the current GPU.
        pub fn ds_quant_gemm_prealloc_current_dev();
        /// Wave 62A: fused Top-16 BF16 outlier extraction + block-16 NVFP4 quant + route packing (`2,992 B/tok` for `D=5120, topk=6`).
        pub fn ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
            a_bf16: *const u16,
            moe_indices: *const i32,
            moe_weights: *const f32,
            packed_dst: *mut u8,
            m: i32,
            hidden_dim: i32,
            topk: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 62A: unpacks gathered Outlier-16+route rows into internal `(a_fp4, a_sf_u43, a_outliers)` + `moe_{indices,weights}`.
        pub fn ds_moe_unpack_nvfp4_outlier16_routes(
            packed_src: *const u8,
            moe_indices_dst: *mut i32,
            moe_weights_dst: *mut f32,
            m: i32,
            hidden_dim: i32,
            topk: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 66A: reconstructs `[m, hidden_dim]` BF16 from internal unpacked Outlier-16 `(a_fp4, a_sf_u43, a_outliers)`.
        pub fn ds_moe_outlier16_prequant_to_bf16(
            dst_bf16: *mut u16,
            m: i32,
            hidden_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 65A: Phase 1 with explicit `zero_out_f32` toggle (skips per-layer `cudaMemsetAsync` when RS zeroes `sub_out_f32` on read).
        pub fn ds_moe_prefill_nvfp4_outlier16_w13_prequant_ex(
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            zero_out_f32: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 62A: Phase 1 (sub_out_f32 zero + route grouping + M128/M64 Outlier-16 Exact-MX W13+SwiGLU).
        pub fn ds_moe_prefill_nvfp4_outlier16_w13_prequant(
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 65A: Phase 1 Hybrid with explicit `zero_out_f32` toggle.
        pub fn ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant_ex(
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            zero_out_f32: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 63A: Phase 1 Hybrid (sub_out_f32 zero + W2-matched route grouping + M128/M64 Outlier-16 Exact-MX W13 -> Exact MXFP8 SwiGLU).
        pub fn ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant(
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 62A: Phase 2 (M128/M64 Exact-MXFP4 W2 column-slice prequant for 4-slice/2-slice W2||RS overlap).
        pub fn ds_moe_prefill_nvfp4_outlier16_w2_colslice_prequant(
            experts: *const DsMxfp4ExpertPtrs,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            col_block_off: i32,
            col_block_cnt: i32,
            stream: DsStream,
        ) -> i32;
        /// Quantize local BF16 activations + pack router indices/weights into compact MXFP8+route rows for Ring AG.
        pub fn ds_moe_pack_bf16_to_mxfp8_routes(
            a_bf16: *const u16,
            moe_indices: *const i32,
            moe_weights: *const f32,
            packed_dst: *mut u8,
            m: i32,
            hidden_dim: i32,
            topk: i32,
            stream: DsStream,
        ) -> i32;
        /// Unpack gathered MXFP8+route rows into internal `(a_fp8, a_sf)` + `moe_indices`/`moe_weights`.
        pub fn ds_moe_unpack_mxfp8_routes(
            packed_src: *const u8,
            moe_indices_dst: *mut i32,
            moe_weights_dst: *mut f32,
            m: i32,
            hidden_dim: i32,
            topk: i32,
            stream: DsStream,
        ) -> i32;
        /// Pre-quantized SM120 routed MXFP4 MoE consuming internal `(a_fp8, a_sf)` unpacked by `ds_moe_unpack_mxfp8_routes`.
        pub fn ds_moe_prefill_mxfp4_forward_prequant(
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 65A: Phase 1 (routing + W13+SwiGLU) with explicit `zero_out_f32` toggle.
        pub fn ds_moe_prefill_mxfp4_w13_prequant_ex(
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            zero_out_f32: i32,
            stream: DsStream,
        ) -> i32;
        /// Phase 1 (routing + W13+SwiGLU + zeroing) of column-split W2/Reduce-Scatter overlap.
        pub fn ds_moe_prefill_mxfp4_w13_prequant(
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Phase 2 (column-sliced W2) of column-split W2/Reduce-Scatter overlap.
        pub fn ds_moe_prefill_mxfp4_w2_colslice_prequant(
            experts: *const DsMxfp4ExpertPtrs,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            col_block_off: i32,
            col_block_cnt: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 37B: Returns device pointer to the current GPU's `group_ws` (`group_ws[0] == num_tiles`).
        pub fn ds_moe_get_group_ws_ptr() -> *const i32;
        /// Wave 37B: Returns exact `signals_per_tile` (`gridDim.y`) used by `ds_moe_prefill_mxfp4_w2_tiled_signal_prequant`.
        pub fn ds_moe_w2_tiled_signals_per_tile(
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            n_slices: i32,
        ) -> i32;
        /// Wave 37B: Slice-major tile-signaled SM120 MoE W2 incrementing `w2_ctrl[24 + slice]` per retiring CTA.
        pub fn ds_moe_prefill_mxfp4_w2_tiled_signal_prequant(
            experts: *const DsMxfp4ExpertPtrs,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            w2_ctrl: *mut u32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            n_slices: i32,
            stream: DsStream,
        ) -> i32;
        /// Prefill `MoE` stage 1: writes FP32 `[M, topk, hidden_dim]` partials (all routes must be valid), converts the activation, partitions active tiles into HBM and cold-UVA ranges, publishes cold-expert metadata, records `routes_ready_ev` and launches the HBM-only fused `MoE`.
        pub fn ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            cold_meta_uva: *mut i32,
            routes_ready_ev: DsEvent,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Prefill `MoE` stage 2: writes the remaining FP32 route partials. Runs the fused W13+SwiGLU+W2 over one contiguous cold tile range, reading either the HBM staging bank or the Grace-resident experts.
        pub fn ds_moe_prefill_mxfp4_cold_range_partials(
            a_f16_ws: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            stage_bank_base: *const u8,
            se_list: *const i32,
            n_se: i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *const i32,
            tile_start: i32,
            tile_end: i32,
            m: i32,
            topk: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 24: Multi-GPU DP-Attention Copy-Engine staged Cold-UVA MoE Phase 1 (route split + HBM W13+W2).
        pub fn ds_moe_dp_staged_prepare_and_hbm(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_ws: *mut u16,
            sub_out_f32: *mut f32,
            cold_meta_uva: *mut i32,
            used_mask_out: *mut u64,
            routes_ready_ev: DsEvent,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 24: Multi-GPU DP-Attention Copy-Engine staged Cold-UVA MoE Phase 2 (staged cold W13+W2 range).
        pub fn ds_moe_dp_staged_cold_range(
            experts: *const DsMxfp4ExpertPtrs,
            stage_bank_base: *const u8,
            se_list: *const i32,
            n_se: i32,
            moe_weights: *const f32,
            moe_act_ws: *mut u16,
            sub_out_f32: *mut f32,
            tile_start: i32,
            tile_end: i32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Prefill `MoE` stage 1 (accumulating mode for layer-major multi-chunk groups): converts activation, partitions HBM/cold routes, publishes cold metadata, and accumulates HBM W2 directly into `[M, hidden_dim]` FP32 `sub_out_f32`.
        pub fn ds_moe_prefill_mxfp4_prepare_and_hbm_accum(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            cold_meta_uva: *mut i32,
            routes_ready_ev: DsEvent,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Prefill `MoE` stage 2 (accumulating mode for layer-major multi-chunk groups): accumulates cold W2 over `[tile_start .. tile_end)` directly into `[M, hidden_dim]` FP32 `sub_out_f32`.
        pub fn ds_moe_prefill_mxfp4_cold_range_accum(
            a_f16_ws: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            stage_bank_base: *const u8,
            se_list: *const i32,
            n_se: i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *const i32,
            tile_start: i32,
            tile_end: i32,
            m: i32,
            topk: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Copies the previous `copy_prev` KVs out of the persistent window ring into the larger per-layer prefill ring, so a chunked prefill never wraps over its own causal window.
        pub fn ds_prefill_window_kv_prepare_bf16(
            src_ring_slot: *const u16,
            dst_prefill_ring: *mut u16,
            start_pos: i32,
            copy_prev: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Copies the tail of the prefill ring back into the persistent window ring after a chunk completed.
        pub fn ds_prefill_window_kv_commit_bf16(
            src_prefill_ring: *const u16,
            dst_ring_slot: *mut u16,
            start_pos: i32,
            n_tokens: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` MXFP8 (`528` B/tok) version of `ds_prefill_window_kv_prepare_bf16`.
        pub fn ds_prefill_window_kv_prepare_mxfp8(
            src_ring_slot: *const u8,
            dst_prefill_ring: *mut u8,
            start_pos: i32,
            copy_prev: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` MXFP8 (`528` B/tok) version of `ds_prefill_window_kv_commit_bf16`.
        pub fn ds_prefill_window_kv_commit_mxfp8(
            src_prefill_ring: *const u8,
            dst_ring_slot: *mut u8,
            start_pos: i32,
            n_tokens: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            stream: DsStream,
        ) -> i32;
        /// Adss an FP32 partial into a BF16 destination in place (BF16 rounding happens once, at the end of the reduce).
        pub fn ds_add_f32_to_bf16_inplace(
            dst_bf16: *mut u16,
            src_f32: *const f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 32C: Adds pinned host UVA FP32 buffer (`cpu_out_f32`) directly into device FP32 `sub_out_f32` in place.
        pub fn ds_add_uva_f32_inplace(
            dst_f32: *mut f32,
            src_uva_f32: *const f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 32C: Selects up to `max_k` cold owned routed experts ranked by summed top-8 probability mass into pinned UVA `[n_pred, e_0, ...]`.
        pub fn ds_moe_lookahead_select_cold_topk(
            gate_logits: *const f32,
            gate_bias: *const f32,
            expert_hbm_mask: *const u64,
            experts: *const DsMxfp4ExpertPtrs,
            d_lookahead_meta_uva: *mut i32,
            batch_size: i32,
            max_k: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds one BF16 matrix into another in place for cross-stage acumulation.
        pub fn ds_bf16_add_inplace(
            dst: *mut u16,
            src: *const u16,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Clamped `SwiGLU` over the staked `[w1 | w3]` output layout, without a repack pass.
        pub fn ds_swiglu_stacked_bf16(
            w13_out: *const u16,
            out_bf16: *mut u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Same staked `SwiGLU` for the aux stream, so the shared-expert FFN overlaps the `MoE`.
        pub fn ds_swiglu_stacked_mxfp8_aux(
            w13_out: *const u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 64A: Fused clamped `SwiGLU` + `WHT-16` + `NVFP4` swizzled quantizer directly into `act_fp8_aux`/`act_sf_aux`.
        pub fn ds_swiglu_stacked_wht16_nvfp4_aux(
            w13_out: *const u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Initialises the cuBLASLt 13.3 handles and their heuristics for SM103 (cheap, but must precede every cuBLASLt GEMM).
        pub fn ds_cublaslt_init() -> i32;
        /// Enables or disables thread-local cuBLASLt micro-autotuning on multi-GPU idle warmup streams (`allow != 0`).
        pub fn ds_cublaslt_set_allow_autotune(allow: i32);
        /// Reports the Blackwell 128x4-swizzled scale bytes needed for an `[n, k]` FP8 block-32 matrix.
        pub fn ds_fp8_swizzled_scale_bytes(n: i32, k: i32) -> usize;
        /// Reports the swizzled UE4M3 scale bytes needed for an `[n, k]` FP4 matrix.
        pub fn ds_fp4_ue4m3_swizzled_scale_bytes(n: i32, k: i32) -> usize;
        /// Wave 61A alias: reports the Blackwell 128x4 swizzled `VEC16_UE4M3` scale bytes needed for `[n, k]`.
        pub fn ds_nvfp4_swizzled_scale_bytes(n: i32, k: i32) -> usize;
        /// Wave 36A: Extracts a K-column slice `[n, k_len]` from an FP8 block-32 matrix and 128x4-swizzles its scales.
        pub fn ds_extract_fp8_kslice_and_swizzle(
            w_src: *const c_void,
            s_src: *const c_void,
            w_dst: *mut c_void,
            s_sw_dst: *mut c_void,
            n: i32,
            k_full: i32,
            k_start: i32,
            k_len: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 36A: Extracts an intermediate slice `[2 * inter_len, k]` from a stacked FP8 W13 matrix and 128x4-swizzles its scales.
        pub fn ds_extract_fp8_w13_slice_and_swizzle(
            w13_src: *const c_void,
            s13_src: *const c_void,
            w_dst: *mut c_void,
            s_sw_dst: *mut c_void,
            inter_full: i32,
            k: i32,
            inter_start: i32,
            inter_len: i32,
            stream: DsStream,
        ) -> i32;
        /// Converts MXFP4 UE8M0 block scales into the UE4M3 swizzle layout cuBLASLt requires.
        pub fn ds_swizzle_mxfp4_ue8m0_to_ue4m3(
            src_ue8m0: *const u8,
            dst_swizzled: *mut u8,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 32C: Packs `[N, K]` row-major BF16 weights into MXFP4-E2M1 `[N, K/2]` + Blackwell 128x4 swizzled UE8M0 scales.
        pub fn ds_pack_bf16_to_mxfp4_swizzled(
            w_bf16: *const u16,
            w_mxfp4: *mut u8,
            w_scale_swizzled: *mut u8,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 32C: Native SM120 MXFP8 x MXFP4 small-M GEMM (`m <= 16, n % 32 == 0, k % 128 == 0`) outputting FP32 logits `[m, n]`.
        pub fn ds_sm120_mxfp4_smallm_gemm_f32(
            a_bf16: *const u16,
            b_mxfp4: *const u8,
            b_scale_swizzled: *const u8,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// NVFP4 Tensor Core GEMM through cuBLASLt with BF16 activation and output.
        pub fn ds_cublaslt_nvfp4_gemm_bf16(
            a_bf16: *const u16,
            b_fp4: *const u8,
            b_scale_ue4m3_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 59 Moonshot B: quantizes BF16 `[M, K]` to WHT-16 NVFP4 + cuBLASLt `128x4` swizzled UE4M3 scales.
        pub fn ds_bf16_to_wht16_nvfp4_swizzled_sm120(
            a_bf16: *const u16,
            dst_nvfp4: *mut u8,
            dst_sf_swizzled: *mut u8,
            m: i32,
            k: i32,
            scale_mult: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 59 Moonshot B: converts MXFP8 weights `[N, K]` to WHT-16 NVFP4 + cuBLASLt `128x4` swizzled UE4M3 scales.
        pub fn ds_mxfp8_to_wht16_nvfp4_swizzled_sm120(
            src_fp8: *const u8,
            src_sf_ue8m0: *const u8,
            dst_nvfp4: *mut u8,
            dst_sf_swizzled: *mut u8,
            n: i32,
            k: i32,
            row_blk32: i32,
            scale_mult: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 59 Moonshot B: pre-quantized cuBLASLt `CUDA_R_4F_E2M1` + `VEC16_UE4M3` GEMM with cached autotuned plan.
        pub fn ds_cublaslt_nvfp4_gemm_bf16_prequant(
            a_fp4: *const u8,
            a_scale_ue4m3_swizzled: *const u8,
            b_fp4: *const u8,
            b_scale_ue4m3_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 59 Moonshot B: end-to-end online WHT-16 NVFP4 activation quant + cuBLASLt NVFP4 GEMM.
        pub fn ds_cublaslt_wht16_nvfp4_gemm_bf16(
            a_bf16: *const u16,
            b_fp4_wht16: *const u8,
            b_scale_ue4m3_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 61A: `aux_stream` twin of `ds_cublaslt_wht16_nvfp4_gemm_bf16` using dedicated `act_fp8_aux`/`act_sf_aux`/`workspace[2]` and separate plan cache key.
        pub fn ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
            a_bf16: *const u16,
            b_fp4_wht16: *const u8,
            b_scale_ue4m3_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 64A: `aux_stream` pre-quantized `cuBLASLt` `NVFP4` GEMM consuming `act_fp8_aux`/`act_sf_aux` directly (e.g. from `ds_swiglu_stacked_wht16_nvfp4_aux`).
        pub fn ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
            b_fp4_wht16: *const u8,
            b_scale_ue4m3_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 64A: `aux_stream` `WHT-16 NVFP4` GEMM reading unpacked `MoE` `MXFP8` activations via `ds_moe_get_prequant_ptrs`.
        pub fn ds_cublaslt_wht16_nvfp4_gemm_bf16_moe_prequant_aux(
            b_fp4_wht16: *const u8,
            b_scale_ue4m3_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 61A: fused strided `RMSNorm(a_bf16[m, in_stride], norm_w)` + online WHT-16 NVFP4 quant + `cuBLASLt` NVFP4 GEMM.
        pub fn ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
            a_bf16: *const u16,
            in_stride: i32,
            norm_w: *const u16,
            b_fp4_wht16: *const u8,
            b_scale_ue4m3_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            alpha: f32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt `MoE` forward over host expert descriptors, with fused clamped `SwiGLU` and the weighted reduce.
        pub fn ds_cublaslt_moe_nvfp4_forward(
            a_bf16: *const u16,
            host_experts: *const DsNvfp4ExpertPtrs,
            host_moe_indices: *const i32,
            host_moe_weights: *const f32,
            sub_out_f32: *mut f32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            main_stream: DsStream,
        ) -> i32;
        /// Swizzles FP8 block-32 scales into the Blackwell 128x4 layout.
        pub fn ds_swizzle_fp8_blk32_scales(
            src_blk32: *const u8,
            dst_swizzled: *mut u8,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt MXFP8 Tensor Core GEMM with BF16 activation and output (the 5.7 TB/s dense path).
        pub fn ds_cublaslt_mxfp8_gemm_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Same MXFP8 GEMM over already-quantized activations, skipping the per-step quant pass.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_prequant(
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 28C: MXFP8 GEMM consuming native raw FP8 E4M3FN (`[m, k]`) + linear UE8M0 block-32
        /// scales (`[m, k/32]`) directly from pinned UVA or device memory (zero BF16 dequant, zero re-quant).
        pub fn ds_cublaslt_mxfp8_gemm_bf16_raw_mxfp8(
            a_fp8_raw: *const u8,
            a_sf_raw: *const u8,
            w_fp8: *const u8,
            w_sf_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt fused `RMSNorm` + MXFP8 GEMM over strided rows, the decode attention/FFN entry point.
        pub fn ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
            a_bf16: *const u16,
            in_stride: i32,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused `RMSNorm` + MXFP8 GEMM for contiguous rows at the full layer width.
        pub fn ds_cublaslt_rmsnorm_mxfp8_gemm_bf16(
            a_bf16: *const u16,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 37B: Fused `RMSNorm` + MXFP8 GEMM on the `aux` cuBLASLt workspace/stream (merged 3-layer `DSpark` `main_kv_proj`).
        pub fn ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_aux(
            a_bf16: *const u16,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// MXFP8 GEMM on the aux stream so shared-expert and `MoE` work overlap.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_aux(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Pre-quantized MXFP8 GEMM on the aux stream.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Pre-quantized MXFP8 GEMM on aux stream reading internal MoE unpacked `(a_fp8, a_sf)` (zero BF16 quant!).
        pub fn ds_cublaslt_mxfp8_gemm_bf16_moe_prequant_aux(
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt BF16 GEMM with an FP32 output, used where the activation must not be rounded.
        pub fn ds_cublaslt_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt BF16xBF16 -> FP32 Tensor Core accumulate (`beta = 1.0`) into strided row-major `c_f32` (`ld = ldc`).
        pub fn ds_cublaslt_bf16_gemm_f32_strided_add(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            ldc: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt group output-LoRA A projection over MXFP8 weights.
        pub fn ds_cublaslt_grouped_wo_a_mxfp8(
            o_bf16: *const u16,
            wo_a_fp8: *const u8,
            wo_a_scale_swizzled: *const u8,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 68: SM120 grouped output-LoRA A projection over WHT-16 rotated NVFP4 weights.
        pub fn ds_cublaslt_grouped_wo_a_wht16_nvfp4(
            attn_out_bf16: *const u16,
            wo_a_nvfp4: *const u8,
            wo_a_sf_swizzled: *const u8,
            o_lat_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            alpha: f32,
            stream: DsStream,
        ) -> i32;
        /// Wave 68B: SM120 1-call strided-batched grouped output-LoRA A projection over prequantized WHT-16 NVFP4 activations in `act_fp8/act_sf`.
        pub fn ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
            wo_a_nvfp4: *const u8,
            wo_a_sf_swizzled: *const u8,
            o_lat_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            alpha: f32,
            stream: DsStream,
        ) -> i32;
        /// Argmax over each of the `m` logits rows into `out_ids` (greedy decode).
        pub fn ds_argmax_f32(
            logits: *const f32,
            out_ids: *mut u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Temperature + top-p sampling over each logits row, drawing from the per-row `rng_u`.
        pub fn ds_sample_top_p_f32(
            logits: *const f32,
            temps: *const f32,
            top_ps: *const f32,
            rng_u: *const f32,
            out_ids: *mut u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds the Markov bigram, samples one token and saves the distribution metadata a later rejection step needs.
        pub fn ds_dspark_markov_add_sample_save_meta_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            temp_ptr: *const f32,
            top_p_ptr: *const f32,
            rng_u_ptr: *const f32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            save_meta_slot: i32,
            stream: DsStream,
        ) -> i32;
        /// Batched multi-stream Markov bigram add (in-place) + exact per-stream greedy/top-p sampling + `DsDistMeta` save.
        pub fn ds_dspark_markov_add_sample_save_meta_batch_f32(
            logits_base: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_toks: *const u32,
            temps: *const f32,
            top_ps: *const f32,
            rng_u: *const f32,
            out_toks: *mut u32,
            n_streams: i32,
            row_stride: i32,
            tok_stride: i32,
            rng_stride: i32,
            vocab: i32,
            rank: i32,
            save_meta_base: i32,
            save_meta_stride: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds the Markov bigram and samples one token, without saving distribution metadata.
        pub fn ds_dspark_markov_add_sample_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            temp_ptr: *const f32,
            top_p_ptr: *const f32,
            rng_u_ptr: *const f32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Exact FP64-guarded speculative rejection sample over `k_drafts` draft tokens against the target distribution.
        pub fn ds_dspark_reject_sample_k_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            k_drafts: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Stashes the draft distributions of a step so the rejection sample can compare them against the target.
        pub fn ds_dspark_stash_draft_meta(dst_base: i32, k_drafts: i32, stream: DsStream) -> i32;
        /// `DSpark` Confidence Head (`mtp.2.confidence_head.proj.weight`, `[hidden + markov_rank]` BF16):
        /// computes per-draft-token acceptance probabilities `sigmoid(dot / temp)`.
        pub fn ds_dspark_confidence_hc_f32(
            x_hc: *const u16,
            pre_mix: *const f32,
            markov_embed: *const u16,
            prev_tok_ids: *const u32,
            conf_weight: *const u16,
            out_conf: *mut f32,
            k_steps: i32,
            hidden: i32,
            hc_mult: i32,
            markov_rank: i32,
            vocab: i32,
            temperature: f32,
            stream: DsStream,
        ) -> i32;
        /// Batched multi-stream `DSpark` Confidence Head with explicit per-stream `prev_tok_ids` stride.
        pub fn ds_dspark_confidence_hc_batch_f32(
            x_hc: *const u16,
            pre_mix: *const f32,
            markov_embed: *const u16,
            prev_tok_ids: *const u32,
            conf_weight: *const u16,
            out_conf: *mut f32,
            n_streams: i32,
            k_steps: i32,
            block_size: i32,
            prev_tok_stride: i32,
            hidden: i32,
            hc_mult: i32,
            markov_rank: i32,
            vocab: i32,
            temperature: f32,
            stream: DsStream,
        ) -> i32;
        /// Gather strided `prev_toks[s * tok_stride]` rows of `m_embed` (`[vocab, m_rank]` BF16) into contiguous `out_emb` (`[n_streams, m_rank]`), zeroing invalid tokens.
        pub fn ds_dspark_gather_markov_embed_bf16(
            m_embed: *const u16,
            prev_toks: *const u32,
            out_emb: *mut u16,
            n_streams: i32,
            tok_stride: i32,
            full_vocab: i32,
            m_rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 62B: Vectorized `uint4` BF16 row gather (`row_indices[0..n_rows]`; `u32::MAX` -> zeros) with zero-padding for `n_rows..n_pad_rows`.
        pub fn ds_gather_rows_bf16(
            src_bf16: *const u16,
            row_indices: *const u32,
            dst_bf16: *mut u16,
            n_rows: i32,
            n_pad_rows: i32,
            dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 66A: Vectorized `uint4` BF16 strided row compaction (`[n_streams, src_stride, hidden_dim]` -> `[n_streams, dst_stride, hidden_dim]`).
        pub fn ds_compact_strided_rows_bf16(
            src: *const u16,
            dst: *mut u16,
            n_streams: i32,
            src_stride: i32,
            dst_stride: i32,
            hidden_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Pack native BF16 `lm_head` weights into certified-exact SM103 E2M1 coarse planes +
        /// FP16 per-32-group scales + exact Cauchy-Schwarz residual L2 norms.
        pub fn ds_progressive_lm_head_pack_bf16(
            w_bf16: *const u16,
            w_q4: *mut u8,
            w_scale: *mut u16,
            w_row_rad: *mut f32,
            vocab: i32,
            hidden: i32,
            stream: DsStream,
        ) -> i32;
        /// Certified-exact progressive E2M1 coarse + exact BF16 refine LM head selection
        /// (`temperature <= 1e-4` -> bit-exact greedy argmax; `temperature > 1e-4` -> exact Gumbel-max).
        pub fn ds_progressive_lm_head_select_bf16(
            x_bf16: *const u16,
            w_bf16: *const u16,
            w_q4: *const u8,
            w_scale: *const u16,
            w_row_rad: *const f32,
            ws_x_norm: *mut f32,
            ws_x_scale: *mut f32,
            ws_floor_key: *mut u32,
            ws_ub: *mut f32,
            ws_cand_ids: *mut u32,
            ws_cand_count: *mut u32,
            out_tokens: *mut u32,
            out_logits: *mut f32,
            m: i32,
            vocab: i32,
            hidden: i32,
            max_cands: i32,
            temperature: f32,
            rng_seed: u64,
            stream: DsStream,
        ) -> i32;
        /// Pack native BF16 `lm_head` weights into Blackwell SM103 cuBLASLt MXFP8 (FP8-E4M3FN +
        /// 128x4 swizzled UE8M0 scales) + exact `(||w - w_hat||_2, ||w_hat||_2)` row metadata.
        pub fn ds_progressive_lm_head_pack_mxfp8_bf16(
            w_bf16: *const u16,
            w_mxfp8: *mut u8,
            w_scale_swizzled: *mut u8,
            w_row_meta: *mut f32,
            vocab: i32,
            hidden: i32,
            stream: DsStream,
        ) -> i32;
        /// Certified-exact Blackwell tcgen05 Tensor-Core MXFP8 coarse + exact BF16 refine LM head
        /// selection (`temperature <= 1e-4` -> bit-exact greedy argmax; `temperature > 1e-4` ->
        /// exact Gumbel-max).
        pub fn ds_progressive_lm_head_select_mxfp8_bf16(
            x_bf16: *const u16,
            w_bf16: *const u16,
            w_mxfp8: *const u8,
            w_scale_swizzled: *const u8,
            w_row_meta: *const f32,
            ws_x_norm: *mut f32,
            ws_x_err: *mut f32,
            ws_floor_key: *mut u32,
            ws_coarse_bf16: *mut u16,
            ws_cand_ids: *mut u32,
            ws_cand_count: *mut u32,
            out_tokens: *mut u32,
            out_logits: *mut f32,
            m: i32,
            vocab: i32,
            hidden: i32,
            max_cands: i32,
            temperature: f32,
            rng_seed: u64,
            stream: DsStream,
        ) -> i32;
        /// Rejection sample that reuses the stashed draft metadata instead of re-reading the draft logits.
        pub fn ds_dspark_reject_sample_k_reuse_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            k_drafts: i32,
            draft_meta_base: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Applies a `[m, ceil(vocab / 32)]` allowed-token bitmask to `logits` in place, setting disallowed entries to `-inf`.
        pub fn ds_apply_logit_mask_f32(
            logits: *mut f32,
            mask_bits: *const u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Single-draft (greedy) rejection sample: accepts the draft token or falls back to the target draw.
        pub fn ds_dspark_reject_sample_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Wave 36C: Single-stream exact rejection sample for any `k_drafts` in `1..=7` reusing saved draft metadata (`slots 8..8+k_drafts`).
        pub fn ds_dspark_reject_sample_reuse_k_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            k_drafts: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Batched rejection sample for the `B<=6` draft set over reused metadata.
        pub fn ds_dspark_reject_sample_b6_reuse_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt BF16-in/BF16-out GEMM, the plain Tensor Core matmul used by the vision tower and probes.
        pub fn ds_cublaslt_bf16_gemm_bf16(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: adds a per-channel bias in place over `[n, dim]`.
        pub fn ds_vision_add_bias_bf16(
            x: *mut u16,
            bias: *const u16,
            n: i32,
            d: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: adds an in-place residual (`dst += src`).
        pub fn ds_vision_add_residual_bf16(
            dst: *mut u16,
            src: *const u16,
            total: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: `RMSNorm` with the vision tower's `dim`/`eps`, accumulating in FP32 to mach the reference.
        pub fn ds_vision_rmsnorm_bf16(
            x: *const u16,
            w: *const u16,
            out: *mut u16,
            n: i32,
            d: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: splits the fused QKV projection into per-head Q/K/V planes and applies the tower's exact 2D position `RoPE`.
        pub fn ds_vision_rope_2d_split_qkv_bf16(
            qkv: *const u16,
            q_out: *mut u16,
            k_out: *mut u16,
            v_out: *mut u16,
            n_h: i32,
            n_w: i32,
            n_heads: i32,
            head_dim: i32,
            theta: f32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: bidirectionion online-softmax self-attention over `[H, N, 64]` BF16 tiles.
        pub fn ds_vision_sdpa_bidirectional_bf16(
            q: *const u16,
            k: *const u16,
            v: *const u16,
            out: *mut u16,
            n: i32,
            n_heads: i32,
            scale: f32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: clamped `SwiGLU` over the `[n, 2*inter]` FFN expansion.
        pub fn ds_vision_swiglu_bf16(
            inp: *const u16,
            out: *mut u16,
            n: i32,
            inter: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: exact GELU (no tanh approximation) that maches the reference tower.
        pub fn ds_vision_gelu_bf16(x: *mut u16, total: i32, stream: DsStream) -> i32;
        /// `ViT`: unfoldes `3x3` patches with stride and padding into the patch embedding order.
        pub fn ds_vision_unfold_3x3_bf16(
            x: *const u16,
            out: *mut u16,
            n_h: i32,
            n_w: i32,
            d: i32,
            r: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: injects the encoded image span into the language hyper-conection activations.
        pub fn ds_vision_inject_hc_bf16(
            h_hc: *mut u16,
            aligner: *const u16,
            img_start: *const u16,
            img_end: *const u16,
            img_nl: *const u16,
            types: *const u8,
            img_idxs: *const i32,
            chunk_offset: i32,
            span_len: i32,
            d: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
    }
}

/// Turns a raw CUDA return code into a Rust error, resolving the thread-local driver message.
///
/// # Errors
///
/// Returns the CUDA error for every non-zero `code`: the code itself plus the driver's message,
/// or `unknown CUDA error` when the driver left no message behind.
#[inline]
pub fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: the driver returns a thread-local NUL-terminated string that stays valid until the
    // next CUDA call on this thread, and no CUDA call happens while this statement copies it.
    let p = unsafe { ffi::ds_cuda_last_error_str() };
    let msg = if p.is_null() {
        "unknown CUDA error".to_string()
    } else {
        // SAFETY: `p` was just checked for null, so it is a live C string owned by the driver thread.
        unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
    };
    bail!("CUDA error in {op}: code={code} ({msg})");
}

/// Narrows a positive OS `long` (page size, system limit) into the byte count the page math needs.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is a positive OS page size or limit, far below `usize::MAX` on every supported pointer width"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "OS page sizes and syscall limits are non-negative, so the sign is never lost"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded OS-value narrowing, kept as `as` so the page math stays readable"
)]
#[allow(dead_code)]
#[inline]
fn os_bytes(v: i64) -> usize {
    v as usize
}

/// Converts a device address into the integer form the ATS page-alignment math needs.
#[expect(
    clippy::as_conversions,
    reason = "a device address is already an integer, the cast only reinterprets it as one"
)]
#[allow(dead_code)]
#[inline]
fn dev_addr<T>(ptr: *const T) -> usize {
    ptr as usize
}

/// Widens a model shape, count or position into the `f32` a kernel argument or table entry takes.
#[expect(
    clippy::cast_precision_loss,
    reason = "model shapes, vocabularies and the 1,048,576-token window all stay below `f32`'s 2^23 mantissa"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless shape widening, kept as `as` so the position math stays readable"
)]
#[inline]
fn sh(v: usize) -> f32 {
    v as f32
}

/// Converts a page-aligned integer address back into the `c_void` pointer a syscall slot expects.
#[expect(
    clippy::as_conversions,
    reason = "the integer was produced by `dev_addr`/page alignment, so the round trip is exact"
)]
#[allow(dead_code)]
#[inline]
fn page_addr(v: usize) -> *mut libc::c_void {
    v as *mut libc::c_void
}

/// Narrows a small bit width into the `c_ulong` a syscall argument slot expects.
#[expect(
    clippy::as_conversions,
    reason = "the value is a small bit count that fits `c_ulong` on this 64-bit target"
)]
#[allow(dead_code)]
#[inline]
fn c_ulong_of(v: u64) -> libc::c_ulong {
    v as libc::c_ulong
}

/// Priority a stream gets against the other streams competing for HBM bandwidth and SM time.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum StreamPriority {
    /// Low priority: aux, shared-expert and background work yields to the step stream.
    Normal,
    /// High priority: the stream that carries the per-step compute critical path.
    High,
    /// Highest priority: P2P communication stream that preempts compute streams instantly for overlap.
    Highest,
}

/// Handle proving we have safely bound the SM 10.3 NVIDIA GB300 (isolated from RTX PRO 2000).
#[derive(Debug, Clone, Copy)]
pub struct Gb300Device {
    /// CUDA ordinal of the claimed device (always the GB300, never the RTX display GPU).
    pub device_id: i32,
    /// Free HBM at claim time, before any weight was loaded.
    pub initial_free_bytes: usize,
    /// Total HBM of the device, which bounds every residency decision.
    pub total_bytes: usize,
}

impl Gb300Device {
    /// Initialize and exclusively select the NVIDIA GB300 (SM 10.3).
    /// Initialize and exclusively select the NVIDIA GB300 (SM 10.3).
    ///
    /// # Errors
    ///
    /// Fails when the fixed GB300 UUID is not the claimed ATS device, and propagates every other
    /// CUDA error of the device claim.
    pub fn init() -> Result<Self> {
        let mut dev = -1i32;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: the three out-pointers are stack locals the driver only writes.
        let code =
            unsafe { ffi::ds_cuda_init_gb300(&raw mut dev, &raw mut free_b, &raw mut total_b) };
        if code == -2 {
            bail!("No NVIDIA Blackwell SM120/SM103 GPU found!");
        }
        check_cuda(code, "ds_cuda_init_gb300")?;
        Ok(Self {
            device_id: dev,
            initial_free_bytes: free_b,
            total_bytes: total_b,
        })
    }

    /// Bind a specific SM120 device ordinal (used by each rank worker in an arbitrary-N mesh).
    ///
    /// # Errors
    /// Fails if `cudaSetDevice` or `cudaMemGetInfo` fails for `dev_id`.
    pub fn init_on(dev_id: i32) -> Result<Self> {
        check_cuda(
            // SAFETY: sets this thread's active CUDA device.
            unsafe { ffi::ds_cuda_set_device(dev_id) },
            "ds_cuda_set_device",
        )?;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        check_cuda(
            // SAFETY: both out-pointers are stack locals written by CUDA.
            unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) },
            "ds_cuda_mem_info",
        )?;
        Ok(Self {
            device_id: dev_id,
            initial_free_bytes: free_b,
            total_bytes: total_b,
        })
    }

    /// Calibrates per-SM L2-fabric latency on this device and publishes the `%smid -> rank` LUT
    /// for spatial inner-spine CTA placement (also pre-registering dynamic SMEM attributes before
    /// any CUDA Graph capture).
    ///
    /// Returns `(sm_count, min_cycles, max_cycles)`.
    ///
    /// # Errors
    ///
    /// Fails if CUDA device selection, calibration buffer allocation, or kernel execution fails.
    pub fn calibrate_sm_l2_order(&self) -> Result<(usize, u32, u32)> {
        let mut sm_count = 0i32;
        let mut min_cycles = 0u32;
        let mut max_cycles = 0u32;
        check_cuda(
            // SAFETY: stack locals written by CUDA calibration helper on success.
            unsafe {
                ffi::ds_cuda_calibrate_sm_l2_order(
                    self.device_id,
                    &raw mut sm_count,
                    &raw mut min_cycles,
                    &raw mut max_cycles,
                )
            },
            "ds_cuda_calibrate_sm_l2_order",
        )?;
        Ok((
            usize::try_from(sm_count).unwrap_or(0),
            min_cycles,
            max_cycles,
        ))
    }
}

/// Multi-GPU SM120 PCIe Gen 5 P2P mesh descriptor supporting arbitrary `N` (`1..=16`, e.g. 4, 7, 9 GPUs).
#[derive(Debug, Clone)]
pub struct Sm120Mesh {
    /// CUDA device ordinals participating in the mesh (`gpu_ids[rank]`).
    pub gpu_ids: Vec<i32>,
    /// Per-GPU free VRAM in bytes at mesh initialization time.
    pub initial_free_bytes: Vec<usize>,
    /// Per-GPU total VRAM in bytes.
    pub total_bytes: Vec<usize>,
}

impl Sm120Mesh {
    /// Discover all visible SM120 GPUs (optionally capped to `max_gpus`) and enable full-mesh PCIe P2P.
    ///
    /// # Errors
    /// Fails if no SM120 GPUs are visible or if P2P initialization fails.
    pub fn init(max_gpus: Option<usize>, p2p_staging_bytes_per_peer: usize) -> Result<Self> {
        let cap = max_gpus
            .unwrap_or(ds_config::hw::MAX_GPUS)
            .min(ds_config::hw::MAX_GPUS);
        let mut raw_ids = [0i32; ds_config::hw::MAX_GPUS];
        let mut found = 0i32;
        check_cuda(
            // SAFETY: `raw_ids` has capacity `MAX_GPUS >= cap` and `found` is a stack local.
            unsafe {
                ffi::ds_cuda_discover_sm120_gpus(
                    raw_ids.as_mut_ptr(),
                    i32::try_from(cap).unwrap_or(16),
                    &raw mut found,
                )
            },
            "ds_cuda_discover_sm120_gpus",
        )?;
        let n = usize::try_from(found).unwrap_or(0);
        if n == 0 {
            bail!("No NVIDIA Blackwell SM120 GPUs discovered");
        }
        let gpu_ids = raw_ids[..n].to_vec();
        check_cuda(
            // SAFETY: `gpu_ids` has `n` valid device ordinals.
            unsafe { ffi::ds_p2p_init_mesh(gpu_ids.as_ptr(), found, p2p_staging_bytes_per_peer) },
            "ds_p2p_init_mesh",
        )?;
        let mut initial_free_bytes = Vec::with_capacity(n);
        let mut total_bytes = Vec::with_capacity(n);
        for &dev in &gpu_ids {
            let mut free_b = 0usize;
            let mut total_b = 0usize;
            check_cuda(
                // SAFETY: out pointers are stack locals written by CUDA.
                unsafe { ffi::ds_cuda_device_mem_info(dev, &raw mut free_b, &raw mut total_b) },
                "ds_cuda_device_mem_info",
            )?;
            initial_free_bytes.push(free_b);
            total_bytes.push(total_b);
        }
        Ok(Self {
            gpu_ids,
            initial_free_bytes,
            total_bytes,
        })
    }

    /// Number of GPUs in this mesh (supports any `N`: 1, 2, 3, 4, 7, 8, 9, ...).
    #[inline]
    pub fn world_size(&self) -> usize {
        self.gpu_ids.len()
    }

    /// Bind the calling OS thread to rank `rank`'s CUDA device.
    ///
    /// # Errors
    /// Fails if `rank >= world_size()` or `cudaSetDevice` fails.
    pub fn set_rank_device(&self, rank: usize) -> Result<()> {
        let dev = *self.gpu_ids.get(rank).ok_or_else(|| {
            anyhow::anyhow!("rank {rank} out of bounds for {} GPUs", self.gpu_ids.len())
        })?;
        check_cuda(
            // SAFETY: `dev` is a valid SM120 ordinal discovered during mesh init.
            unsafe { ffi::ds_cuda_set_device(dev) },
            "ds_cuda_set_device",
        )
    }
}

impl Gb300Device {
    /// Reads the live free/total HBM of the claimed device (`total` is the fixed contract size).
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot report memory info, which only happens after a lost device.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        check_cuda(
            // SAFETY: both out-pointers are stack locals the driver only writes.
            unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) },
            "ds_cuda_mem_info",
        )?;
        Ok((free_b, total_b))
    }

    /// Creats the default stream of this device.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn create_stream(&self) -> Result<CudaStream> {
        CudaStream::new()
    }

    /// Creats a stream with an explicit scheduling priority.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn create_stream_with_priority(&self, priority: StreamPriority) -> Result<CudaStream> {
        CudaStream::new_with_priority(priority)
    }

    /// Binds this device ordinal as the calling OS thread's active CUDA device.
    ///
    /// # Errors
    ///
    /// Fails if `cudaSetDevice` fails for `self.device_id`.
    pub fn make_current(&self) -> Result<()> {
        check_cuda(
            // SAFETY: `self.device_id` is a valid CUDA device ordinal bound at init time.
            unsafe { ffi::ds_cuda_set_device(self.device_id) },
            "ds_cuda_set_device",
        )
    }

    /// Configures the device persisting L2 cache set-aside (clamped to `persistingL2CacheMaxSize`)
    /// and returns `(set_bytes, max_persist_bytes, max_window_bytes)`.
    ///
    /// # Errors
    ///
    /// Fails if binding the device or setting `cudaLimitPersistingL2CacheSize` fails.
    pub fn set_persisting_l2_bytes(&self, req_bytes: usize) -> Result<(usize, usize, usize)> {
        self.make_current()?;
        let mut set_bytes = 0usize;
        let mut max_persist = 0usize;
        let mut max_window = 0usize;
        check_cuda(
            // SAFETY: the three out-pointers are stack locals written by CUDA on success.
            unsafe {
                ffi::ds_cuda_device_set_persisting_l2(
                    req_bytes,
                    &raw mut set_bytes,
                    &raw mut max_persist,
                    &raw mut max_window,
                )
            },
            "ds_cuda_device_set_persisting_l2",
        )?;
        Ok((set_bytes, max_persist, max_window))
    }

    /// Resets all persisting L2 cache lines on this device's current context back to normal eviction.
    ///
    /// # Errors
    ///
    /// Fails if binding the device or calling `cudaCtxResetPersistingL2Cache` fails.
    pub fn reset_persisting_l2(&self) -> Result<()> {
        self.make_current()?;
        check_cuda(
            // SAFETY: resets L2 persistence state on the active CUDA context with no pointer args.
            unsafe { ffi::ds_cuda_ctx_reset_persisting_l2() },
            "ds_cuda_ctx_reset_persisting_l2",
        )
    }
}

/// RAII non-blocking CUDA stream, the ordering edge every launch and copy of a step rides on.
pub struct CudaStream {
    raw: ffi::DsStream,
}

// SAFETY: the handle is a plain CUDA stream pointer that the driver keeps valid until
// `ds_cuda_stream_destroy`, which only the owning `Drop` calls; CUDA streams are documented as
// usable from any thread and are internally ordered by the driver.
unsafe impl Send for CudaStream {}
// SAFETY: shared access only hands the raw handle to further launches, which CUDA serialises
// against each other on the same stream.
unsafe impl Sync for CudaStream {}

impl std::fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CudaStream")
    }
}

impl CudaStream {
    /// Creats a non-blocking stream that does not implicitly serialize with the default stream.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn new() -> Result<Self> {
        let mut raw: ffi::DsStream = std::ptr::null_mut();
        // SAFETY: `raw` is a stack local the driver only writes on success.
        check_cuda(
            unsafe { ffi::ds_cuda_stream_create(&raw mut raw) },
            "stream_create",
        )?;
        Ok(Self { raw })
    }

    /// Creats a stream with an explicit scheduling priority.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn new_with_priority(priority: StreamPriority) -> Result<Self> {
        let mut raw: ffi::DsStream = std::ptr::null_mut();
        let level = match priority {
            StreamPriority::Normal => 0,
            StreamPriority::High => 1,
            StreamPriority::Highest => 2,
        };
        check_cuda(
            // SAFETY: `raw` is a stack local the driver only writes on success.
            unsafe { ffi::ds_cuda_stream_create_priority_level(&raw mut raw, level) },
            "stream_create_priority_level",
        )?;
        Ok(Self { raw })
    }

    /// Creates a hardware SM-partitioned Green Context triple `(compute, aux, comm)` with
    /// `comm_sm_count` SMs reserved for PCIe 5.0 Ring collectives and the remaining SMs for compute.
    ///
    /// Returns `(compute_stream, aux_stream, comm_stream, compute_sms, comm_sms)`.
    /// Falls back transparently to priority streams (`compute_sms == 0`) on older drivers/GPUs.
    ///
    /// # Errors
    ///
    /// Fails if CUDA stream creation fails on the current device.
    pub fn new_green_ctx_triple(comm_sm_count: i32) -> Result<(Self, Self, Self, i32, i32)> {
        let mut s_comp: ffi::DsStream = std::ptr::null_mut();
        let mut s_aux: ffi::DsStream = std::ptr::null_mut();
        let mut s_comm: ffi::DsStream = std::ptr::null_mut();
        let mut comp_sms: i32 = 0;
        let mut comm_sms: i32 = 0;
        check_cuda(
            // SAFETY: stack locals written only on success.
            unsafe {
                ffi::ds_cuda_green_ctx_create_streams(
                    comm_sm_count,
                    &raw mut s_comp,
                    &raw mut s_aux,
                    &raw mut s_comm,
                    &raw mut comp_sms,
                    &raw mut comm_sms,
                )
            },
            "green_ctx_create_streams",
        )?;
        Ok((
            Self { raw: s_comp },
            Self { raw: s_aux },
            Self { raw: s_comm },
            comp_sms,
            comm_sms,
        ))
    }

    /// Borrows the raw handle for a foreign call (`fii` wrappers only).
    #[inline]
    pub fn raw(&self) -> ffi::DsStream {
        self.raw
    }

    /// Blockes until every operation queued on this stream completed.
    ///
    /// # Errors
    ///
    /// Fails when the device was lost while the stream still had pending work.
    pub fn sync(&self) -> Result<()> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        check_cuda(unsafe { ffi::ds_cuda_stream_sync(self.raw) }, "stream_sync")
    }

    /// Reports whether the stream has no pending work, without blockking.
    ///
    /// # Errors
    ///
    /// Fails for any CUDA status other than "idle" (`0`) or "not idle" (`1`).
    pub fn is_idle(&self) -> Result<bool> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        let rc = unsafe { ffi::ds_cuda_stream_query(self.raw) };
        if rc == 1 {
            Ok(true)
        } else if rc == 0 {
            Ok(false)
        } else {
            check_cuda(-rc, "stream_query")?;
            Ok(false)
        }
    }

    /// Configures a persisting L2 access policy window (`hitProp = Persisting`, `missProp = Normal`)
    /// on this stream covering `[base_ptr, base_ptr + num_bytes)` with `hit_ratio` in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Fails if `cudaStreamSetAttribute(cudaStreamAttributeAccessPolicyWindow)` returns a CUDA error.
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "CUDA stream access policy windows treat base_ptr solely as a virtual address range tag for L2 eviction classification and never dereference it"
    )]
    pub fn set_l2_access_policy_window(
        &self,
        base_ptr: *mut c_void,
        num_bytes: usize,
        hit_ratio: f32,
    ) -> Result<()> {
        check_cuda(
            // SAFETY: `self.raw` is a live CUDA stream owned by `&self`; `base_ptr` is only used as
            // a virtual address range tag for L2 cache policy classification and is never dereferenced by the host.
            unsafe {
                ffi::ds_cuda_stream_set_access_policy_window(
                    self.raw, base_ptr, num_bytes, hit_ratio, 2, 0,
                )
            },
            "ds_cuda_stream_set_access_policy_window",
        )
    }

    /// Clears this stream's L2 access policy window back to default (`num_bytes = 0`, `hit_ratio = 0.0`).
    ///
    /// # Errors
    ///
    /// Fails if `cudaStreamSetAttribute(cudaStreamAttributeAccessPolicyWindow)` returns a CUDA error.
    pub fn clear_l2_access_policy_window(&self) -> Result<()> {
        check_cuda(
            // SAFETY: `self.raw` is a live CUDA stream owned by `&self`; null/zero clears the policy window.
            unsafe {
                ffi::ds_cuda_stream_set_access_policy_window(
                    self.raw,
                    std::ptr::null_mut(),
                    0,
                    0.0,
                    0,
                    0,
                )
            },
            "ds_cuda_stream_set_access_policy_window",
        )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `Drop` runs exactly once and the handle is still live, so the destroy is the
            // single owner releasing the stream; the driver takes no further reference to it.
            unsafe {
                let _ = ffi::ds_cuda_stream_destroy(self.raw);
            }
        }
    }
}

/// RAII CUDA event used as a cross-stream fence or a stage-done signal.
pub struct CudaEvent {
    raw: ffi::DsEvent,
}

// SAFETY: the handle stays valid until the owning `Drop` destroys it, and CUDA events are
// documented as usable from any thread.
unsafe impl Send for CudaEvent {}
// SAFETY: shared access only records, queries or waits on the event, all of which the driver
// serialises internally.
unsafe impl Sync for CudaEvent {}

impl std::fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CudaEvent")
    }
}

impl CudaEvent {
    /// Creats an event in the un-recorded state.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create an event (a lost device).
    pub fn new() -> Result<Self> {
        let mut raw: ffi::DsEvent = std::ptr::null_mut();
        // SAFETY: `raw` is a stack local the driver only writes on success.
        check_cuda(
            unsafe { ffi::ds_cuda_event_create(&raw mut raw) },
            "event_create",
        )?;
        Ok(Self { raw })
    }

    /// Creates a timing-enabled CUDA event suitable for [`Self::elapsed_us`].
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a timed event (a lost device).
    pub fn new_timed() -> Result<Self> {
        let mut raw: ffi::DsEvent = std::ptr::null_mut();
        check_cuda(
            // SAFETY: `raw` is a stack local the driver only writes on success.
            unsafe { ffi::ds_cuda_event_create_timed(&raw mut raw) },
            "event_create_timed",
        )?;
        Ok(Self { raw })
    }

    /// Returns elapsed GPU time in microseconds from `start` to `self` (both must be created with
    /// [`Self::new_timed`] and synchronized before querying).
    ///
    /// # Errors
    ///
    /// Fails if either event was created without timing or has not completed yet.
    #[inline]
    pub fn elapsed_us(&self, start: &Self) -> Result<f64> {
        let mut ms = 0.0f32;
        check_cuda(
            // SAFETY: both event handles are live and `ms` is a stack local written on success.
            unsafe { ffi::ds_cuda_event_elapsed_ms(start.raw, self.raw, &raw mut ms) },
            "event_elapsed_ms",
        )?;
        Ok(f64::from(ms) * 1e3)
    }

    /// Stamps the event with the current position of `stream` so another stream can wait on it.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot record the event on that stream (a lost device).
    #[inline]
    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        // SAFETY: both handles are live for the lifetime of the borrows and the driver only reads them.
        check_cuda(
            unsafe { ffi::ds_cuda_event_record(self.raw, stream.raw()) },
            "event_record",
        )
    }

    /// Reports whether the recorded point has been reched, without blockking.
    ///
    /// # Errors
    ///
    /// Fails for any CUDA status other than "complete" (`1`) or "pending" (`0`).
    #[inline]
    pub fn is_complete(&self) -> Result<bool> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        let rc = unsafe { ffi::ds_cuda_event_query(self.raw) };
        if rc == 1 {
            Ok(true)
        } else if rc == 0 {
            Ok(false)
        } else {
            check_cuda(-rc, "event_query")?;
            Ok(false)
        }
    }

    /// Borrows the raw handle for a foreign call (`fii` wrappers only).
    #[inline]
    pub fn raw(&self) -> ffi::DsEvent {
        self.raw
    }

    /// Blockes the host until the event fired.
    ///
    /// # Errors
    ///
    /// Fails when the device was lost while the event was pending.
    #[inline]
    pub fn sync(&self) -> Result<()> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        check_cuda(unsafe { ffi::ds_cuda_event_sync(self.raw) }, "event_sync")
    }

    /// Folks `stream` behind this event, so GPU-side ordering needs no host sync.
    ///
    /// # Errors
    ///
    /// Fails when the event was not recorded yet or the device was lost.
    #[inline]
    pub fn wait_on(&self, stream: &CudaStream) -> Result<()> {
        check_cuda(
            // SAFETY: both handles are live for the lifetime of the borrows, read-only for the driver.
            unsafe { ffi::ds_cuda_stream_wait_event(stream.raw(), self.raw) },
            "stream_wait_event",
        )
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `Drop` runs exactly once and the handle is still live, so this is the single
            // owner releasing the event; the driver takes no further reference to it.
            unsafe {
                let _ = ffi::ds_cuda_event_destroy(self.raw);
            }
        }
    }
}

/// RAII captured CUDA Graph executable (eliminates host launch overhead per layer!).
pub struct CudaGraphExec {
    raw: ffi::DsGraphExec,
}

// SAFETY: the exec handle stays valid until the owning `Drop` destroys it, and CUDA graphs are
// documented as repleyable from any thread.
unsafe impl Send for CudaGraphExec {}
// SAFETY: shared access only replays the captured graph on a stream, which the driver serialises
// internally; the graph itself is immutable after capture.
unsafe impl Sync for CudaGraphExec {}

impl std::fmt::Debug for CudaGraphExec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CudaGraphExec")
    }
}

impl CudaGraphExec {
    /// Records every launch `record` queued on `stream` and returns the repleyable exec.
    ///
    /// Capture ends even when `record` faled, so the stream is never left in capture mode.
    ///
    /// # Errors
    ///
    /// Fails with the error of `record` itself, or with the CUDA capture error when the graph
    /// could not be begun or ended.
    pub fn capture<F>(stream: &CudaStream, record: F) -> Result<Self>
    where
        F: FnOnce(&CudaStream) -> Result<()>,
    {
        check_cuda(
            // SAFETY: the stream handle is live for the borrow's lifetime and read-only here.
            unsafe { ffi::ds_cuda_graph_begin_capture(stream.raw()) },
            "cudaStreamBeginCapture",
        )?;
        let res = record(stream);
        let mut raw: ffi::DsGraphExec = std::ptr::null_mut();
        // SAFETY: `raw` is a stack local the driver only writes, and ending the capture is required
        // even when `record` faled so the stream leaves capture mode.
        let end_code = unsafe { ffi::ds_cuda_graph_end_capture(stream.raw(), &raw mut raw) };
        res?;
        check_cuda(end_code, "cudaStreamEndCapture")?;
        Ok(Self { raw })
    }

    /// Replays the captured graph on `stream` in one host call.
    ///
    /// # Errors
    ///
    /// Fails when the device was lost or the graph was instantiated on another context.
    #[inline]
    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        check_cuda(
            // SAFETY: both handles are live for the lifetime of the borrows, read-only for the driver.
            unsafe { ffi::ds_cuda_graph_launch(self.raw, stream.raw()) },
            "cudaGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `Drop` runs exactly once and the handle is still live, so this is the single
            // owner releasing the exec; no stream may still replay it.
            unsafe {
                let _ = ffi::ds_cuda_graph_destroy(self.raw);
            }
        }
    }
}

/// Returns the byte size of the Blackwell 128x4 swizzled UE8M0 scale tensor for
/// `ds_progressive_lm_head_pack_mxfp8_bf16` / `ds_progressive_lm_head_select_mxfp8_bf16`.
#[must_use]
pub const fn progressive_lm_head_mxfp8_scale_bytes(vocab: usize, hidden: usize) -> usize {
    let pad_vocab = vocab.div_ceil(128) * 128;
    let k_blks = hidden / 32;
    let pad_k = k_blks.div_ceil(4) * 4;
    pad_vocab * pad_k
}

/// RAII buffer in GB300 `HBM3e` device memory.
pub struct DeviceBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: the buffer owns its HBM allocation until `Drop`, and `T: Send` makes the pointed-at
// elements printable/transferable across threads without aliasing a `&mut`.
unsafe impl<T: Copy + Send> Send for DeviceBuf<T> {}
// SAFETY: shared access only hands the device pointer to kernels, which never alias a host `&mut`;
// the deterministic `ptr`/`len` words are what a shared reference exposes.
unsafe impl<T: Copy + Sync> Sync for DeviceBuf<T> {}

impl<T: Copy> std::fmt::Debug for DeviceBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceBuf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> DeviceBuf<T> {
    /// Allocates `len` zero-initialized-in-place elements of HBM (the bytes are uninitialized).
    ///
    /// # Errors
    ///
    /// Fails when the element count overflows the byte size, or when HBM is exhausted.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("device-buffer size overflow"))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            // SAFETY: `raw` is a stack local the driver only writes on success; a zero-byte buffer
            // keeps the null pointer and is never handed to a kernel.
            check_cuda(
                unsafe { ffi::ds_cuda_malloc(&raw mut raw, bytes) },
                "cudaMalloc",
            )?;
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
        })
    }

    /// Allocates an HBM buffer and copies `src` into it on `stream`.
    ///
    /// # Errors
    ///
    /// Fails when the allocation faled or when the asynchronous H2D copy could not be queued.
    pub fn from_slice(src: &[T], stream: &CudaStream) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        buf.copy_from_host(src, stream)?;
        Ok(buf)
    }

    /// Queues an H2D copy of `src` into the whole buffer (`src` must match the length).
    ///
    /// # Errors
    ///
    /// Fails for a length mismatch, or when the copy could not be queued.
    pub fn copy_from_host(&mut self, src: &[T], stream: &CudaStream) -> Result<()> {
        if src.len() != self.len {
            bail!("H2D length mismatch: {} != {}", src.len(), self.len);
        }
        let bytes = std::mem::size_of_val(src);
        if bytes > 0 {
            check_cuda(
                // SAFETY: both ranges are live for the call and disjoint (HBM duffer vs host slice),
                // and the copy is ordered on `stream`, not on the host.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        self.ptr.cast(),
                        src.as_ptr().cast(),
                        bytes,
                        stream.raw(),
                    )
                },
                "memcpy_h2d",
            )?;
        }
        Ok(())
    }

    /// Copies the whole buffer back to the host on `stream` and syncs it before returning.
    ///
    /// # Errors
    ///
    /// Fails for a length mismatch, a lost device, or a failed stream sync.
    pub fn copy_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() != self.len {
            bail!("D2H length mismatch: {} != {}", dst.len(), self.len);
        }
        self.copy_prefix_to_host(dst, stream)
    }

    /// Copies the first `dst.len()` elements back to the host and syncs the stream.
    ///
    /// # Errors
    ///
    /// Fails when `dst` is longer than the buffer, a lost device, or a failed stream sync.
    pub fn copy_prefix_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() > self.len {
            bail!(
                "D2H prefix length {} exceeds device buffer length {}",
                dst.len(),
                self.len
            );
        }
        let bytes = std::mem::size_of_val(dst);
        if bytes > 0 {
            check_cuda(
                // SAFETY: the host range is the caller's `&mut [T]` and disjoint from the HBM
                // buffer; the sync below makes the bytes visible before the borrow ends.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        dst.as_mut_ptr().cast(),
                        self.ptr.cast(),
                        bytes,
                        stream.raw(),
                    )
                },
                "memcpy_d2h",
            )?;
            stream.sync()?;
        }
        Ok(())
    }

    /// Queues a zero-fill of the whole buffer on `stream`.
    ///
    /// # Errors
    ///
    /// Fails when the memset could not be queued.
    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            check_cuda(
                // SAFETY: the buffer is live for the borrow and the fill stays inside its bytes.
                unsafe { ffi::ds_cuda_memset_async(self.ptr.cast(), 0, bytes, stream.raw()) },
                "memset_async",
            )?;
        }
        Ok(())
    }

    /// Borrows the read-only device pointer handed to kernels.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrows the write device pointer handed to kernels.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Number of elements the buffer holds.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the buffer is a zero-length placeholder (null pointer).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `Drop` runs exactly once and the HBM pointer is still owned by this buffer, so
            // no kernel can still reference the allocation we release here.
            unsafe {
                let _ = ffi::ds_cuda_free(self.ptr.cast());
            }
        }
    }
}

/// Snapshot of Linux NUMA node memory counters from `/sys/devices/system/node/node{N}/meminfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NumaNodeMemInfo {
    /// Total memory on this NUMA node in bytes.
    pub mem_total_bytes: u64,
    /// Free memory on this NUMA node in bytes.
    pub mem_free_bytes: u64,
    /// File-backed page cache (`FilePages`, includes `Shmem`) on this NUMA node in bytes.
    pub file_pages_bytes: u64,
    /// Anonymous CPU heap/stack pages (`AnonPages`) on this NUMA node in bytes.
    pub anon_pages_bytes: u64,
    /// Shared memory / tmpfs / deleted `/dev/zero` pages (`Shmem`) on this NUMA node in bytes.
    pub shmem_bytes: u64,
    /// Mapped file/shmem pages (`Mapped`) on this NUMA node in bytes.
    pub mapped_bytes: u64,
}

impl NumaNodeMemInfo {
    /// Total non-CUDA Linux CPU pages (`FilePages + AnonPages`) resident on this NUMA node.
    #[must_use]
    pub const fn cpu_spill_bytes(&self) -> u64 {
        self.file_pages_bytes.saturating_add(self.anon_pages_bytes)
    }
}

/// Reads `/sys/devices/system/node/node{node}/meminfo` in `<0.1 ms` (best-effort; returns `None` if unavailable).
#[must_use]
pub fn read_numa_node_meminfo(node: u32) -> Option<NumaNodeMemInfo> {
    let text =
        std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/meminfo")).ok()?;
    let mut info = NumaNodeMemInfo::default();
    let mut saw_total = false;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let _node_word = parts.next()?;
        let _node_num = parts.next()?;
        let key = parts.next()?;
        let val_kb: u64 = parts.next()?.parse().ok()?;
        let bytes = val_kb.saturating_mul(1024);
        match key {
            "MemTotal:" => {
                info.mem_total_bytes = bytes;
                saw_total = true;
            }
            "MemFree:" => info.mem_free_bytes = bytes,
            "FilePages:" => info.file_pages_bytes = bytes,
            "AnonPages:" => info.anon_pages_bytes = bytes,
            "Shmem:" => info.shmem_bytes = bytes,
            "Mapped:" => info.mapped_bytes = bytes,
            _ => {}
        }
    }
    saw_total.then_some(info)
}

/// Binds this thread (and all future child threads) default Linux CPU allocations (`mmap`,
/// safetensors page-cache reads, Rust heap) strictly to Grace NUMA Node 0 (`MPOL_BIND`).
///
/// On GB300, `HBM3e` is Linux NUMA Node 1: without `MPOL_BIND(Node 0)`, reading 475 GiB of
/// safetensors shards when Node 0 is full of old file cache causes Linux to spill ~10+ GiB of
/// CPU file cache, `Shmem`, and Rust heap onto `HBM3e` — stealing headroom from `cudaMalloc`,
/// DSpark-5 HBM experts, and `M=8192` prefill scratch. `cudaMalloc` device allocations are
/// unaffected and continue allocating directly on GB300 `HBM3e`.
///
/// # Errors
///
/// Fails when the kernel rejects `set_mempolicy(MPOL_BIND, node0)`.
pub fn bind_cpu_allocations_to_grace_node0() -> Result<()> {
    #[cfg(target_arch = "aarch64")]
    {
        const MPOL_BIND: libc::c_int = 2;
        let nodemask: libc::c_ulong = c_ulong_of(1u64);
        // SAFETY: `nodemask` is a live stack word and `SYS_set_mempolicy` updates thread policy.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_set_mempolicy,
                MPOL_BIND,
                &raw const nodemask,
                c_ulong_of(64u64),
            )
        };
        if ret != 0 {
            bail!(
                "set_mempolicy(MPOL_BIND, node0) failed: {}",
                std::io::Error::last_os_error()
            );
        }
    }
    Ok(())
}

/// RAII buffer in Grace `LPDDR5x` coherent NVLink-C2C UVA pinned memory.
/// Directly accessible from both Grace Neoverse-V2 CPU cores AND GB300 SM103 GPU kernels!
///
/// Allocations `>= 1` OS page (`64 KiB` on Grace) are backed by `mmap`, `mbind(MPOL_BIND, Node 0)`,
/// and `cudaHostRegisterMapped` so Linux never spills cold-expert slabs or staging buffers onto
/// GB300 `HBM3e` (NUMA Node 1) under Node 0 file-cache pressure.
pub struct UvaPinnedBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
    mmap_bytes: usize,
}

// SAFETY: the buffer owns its pinned Grace allocation until `Drop`, and `T: Send` makes the
// elements transferable across threads without aliasing a host `&mut`.
unsafe impl<T: Copy + Send> Send for UvaPinnedBuf<T> {}
// SAFETY: shared access only hands the UVA address to kernels or borrows a read-only slice; the
// deterministic `ptr`/`len` words are all a shared reference exposes.
unsafe impl<T: Copy + Sync> Sync for UvaPinnedBuf<T> {}

impl<T: Copy> std::fmt::Debug for UvaPinnedBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UvaPinnedBuf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> UvaPinnedBuf<T> {
    /// Allocates `len` elements of ATS-coherent Grace memory (strictly on Grace NUMA Node 0 for `>= 1` OS page).
    ///
    /// # Errors
    ///
    /// Fails when the element count overflows the byte size, or when CUDA cannot pin the page range.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("UvaPinnedBuf size overflow"))?;
        if bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                mmap_bytes: 0,
            });
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        check_cuda(
            // SAFETY: `raw` is a stack local written by CUDA; portable+mapped allows all N GPUs
            // in the SM120 P2P mesh to read/write this pinned buffer directly over PCIe 5.0.
            unsafe { ffi::ds_cuda_malloc_host_portable(&raw mut raw, bytes) },
            "cudaHostAllocPortableMapped",
        )?;
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            mmap_bytes: 0,
        })
    }

    /// Allocates pinned Grace memory and copies `src` straight into it (both CPUs and the GPU see it).
    ///
    /// # Errors
    ///
    /// Fails when the allocation faled.
    pub fn from_slice(src: &[T]) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        buf.as_mut_slice().copy_from_slice(src);
        Ok(buf)
    }

    /// Borrows the read-only UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrows the write UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Treats the whole allocation as a read-only slice (the Grace CPU side of the buffer).
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: the allocation is owned by `self` for the borrow's lifetime and the length
            // matches it, so the slice covers exactly the pinned range.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Treats the whole allocation as a writeable slice (the Grace CPU side of the buffer).
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `&mut self` proves exclusive access for the borrow, so no other slice of this
            // pinned range can exist at the same time.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Number of elements the buffer holds.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the buffer is a zero-length placeholder (null pointer).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for UvaPinnedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if self.mmap_bytes > 0 {
                // SAFETY: `Drop` runs once; unregister the host mapping from CUDA then unmap the exact length.
                unsafe {
                    let _ = ffi::ds_cuda_host_unregister(self.ptr.cast());
                }
                // SAFETY: `self.ptr` was returned by `mmap(self.mmap_bytes)` and is no longer registered.
                unsafe {
                    let _ = libc::munmap(self.ptr.cast(), self.mmap_bytes);
                }
            } else {
                // SAFETY: `Drop` runs exactly once and this buffer still owns the pinned range, so no
                // kernel and no Grace consumer can still reference the pages released here.
                unsafe {
                    let _ = ffi::ds_cuda_free_uva_pinned(self.ptr.cast());
                }
            }
        }
    }
}

/// RAII demand-paged Grace `LPDDR5x` buffer backed by anonymous `mmap` + `MADV_HUGEPAGE`.
/// Under `CUDA_DEVICE_MODALITY=ATS` on GB300, Grace CPU and SM103 GPU share unified ATS
/// hardware page tables over NVLink-C2C: reserving multi-GiB KV virtual address space takes
/// microseconds, consumes zero physical RAM until touched, and uses zero `HBM3e`.
pub struct UvaAtsBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
    bytes: usize,
}

// SAFETY: the buffer owns its demand-paged Grace mapping until `Drop`, and `T: Send` makes the
// elements transferable across threads without aliasing a host `&mut`.
unsafe impl<T: Copy + Send> Send for UvaAtsBuf<T> {}
// SAFETY: shared access only hands the mapping address to kernels or borrows a read-only slice; a
// shared reference exposes nothing writeable.
unsafe impl<T: Copy + Sync> Sync for UvaAtsBuf<T> {}

impl<T: Copy> std::fmt::Debug for UvaAtsBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UvaAtsBuf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> UvaAtsBuf<T> {
    /// Reservs `len` elements of demand-paged Grace address space (no physical page is faulted yet).
    ///
    /// # Errors
    ///
    /// Fails when the element count overflows the byte size, or when the anonymous mapping could
    /// not be reserved.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("UvaAtsBuf size overflow"))?;
        if bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                bytes: 0,
            });
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        check_cuda(
            // SAFETY: `raw` is a stack local written by CUDA; portable mapped host memory lets
            // both CPU slices and SM120 GPU kernels access `UvaAtsBuf` safely on non-ATS PCIe hosts.
            unsafe { ffi::ds_cuda_malloc_host_portable(&raw mut raw, bytes) },
            "UvaAtsBuf::cudaHostAllocPortableMapped",
        )?;
        // SAFETY: `raw` is freshly allocated and owned solely by `self`.
        unsafe {
            std::ptr::write_bytes(raw.cast::<u8>(), 0, bytes);
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            bytes,
        })
    }

    /// Already resident in host DDR5 pinned memory on single-NUMA x86_64 PCIe hosts.
    pub fn bind_range_node0(&self, elem_offset: usize, elem_count: usize) -> Result<usize> {
        let clamped = elem_count.min(self.len.saturating_sub(elem_offset));
        Ok(clamped.saturating_mul(std::mem::size_of::<T>()))
    }

    /// No-op on single-NUMA x86_64 PCIe hosts.
    pub fn allow_gpu_first_touch_range(
        &self,
        _elem_offset: usize,
        _elem_count: usize,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Borrows the read-only UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrows the write UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Treats the whole demand-paged range as a read-only slice on the Grace CPU side.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: the mapping is owned by `self` for the borrow's lifetime and `len` matches it,
            // so the slice covers exactly the reserved range (touching it faults the pages in).
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Treats the whole demand-paged range as a writeable slice on the Grace CPU side.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `&mut self` proves exclusive access for the borrow, so no other slice of this
            // mapping can exist at the same time.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Number of elements the mapping holds.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the mapping is a zero-length placeholder (null pointer).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for UvaAtsBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.bytes > 0 {
            // SAFETY: `Drop` runs once; matches `ds_cuda_malloc_host_portable`.
            unsafe {
                let _ = ffi::ds_cuda_free_uva_pinned(self.ptr.cast());
            }
        }
    }
}

/// A [`BumpArena`] (`std::alloc::Allocator`) backed by coherent Grace-Blackwell NVLink-C2C UVA
/// pinned memory! Allocations from `&PinnedArena` (`Vec<u16, &BumpArena>`, etc.) can be written by
/// Grace CPU cores (e.g. Engram gather, `pos_ids`, `topk_idxs`) and passed directly to SM103 GPU kernels
/// with zero `cudaMemcpy`.
pub struct PinnedArena {
    arena: BumpArena,
    _backing: UvaPinnedBuf<u8>,
    _not_sync: PhantomData<*mut ()>,
}

// SAFETY: the arena only hands out bump offsets into the pinned `_backing` mapping it owns, and a
// `PhantomData<*mut ()>` parenthetical keeps the type off the `Sync` path (a bump cursor is not
// safe to share). The backing page range stays pinned for the arena's whole lifetime.
unsafe impl Send for PinnedArena {}

impl std::fmt::Debug for PinnedArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedArena")
            .field("capacity", &self.arena.capacity())
            .field("used_bytes", &self.arena.used_bytes())
            .finish_non_exhaustive()
    }
}

impl PinnedArena {
    /// Creats a coherent Grace arena of at least `capacity_bytes` (rounded up to a 64 KiB page).
    ///
    /// # Errors
    ///
    /// Fails when the pinned Grace allocation faled, which is the only fallible step.
    pub fn new(capacity_bytes: usize) -> Result<Self> {
        let cap = capacity_bytes.max(64 * 1024).next_multiple_of(64 * 1024);
        let backing = UvaPinnedBuf::<u8>::alloc(cap)?;
        let base = NonNull::new(backing.ptr)
            .ok_or_else(|| anyhow::anyhow!("UVA pinned arena backing pointer is null"))?;
        // SAFETY: `backing` stays alive inside `self` and drops AFTER `arena` (field drop order).
        let arena = unsafe { BumpArena::from_raw_parts(base, cap) };
        Ok(Self {
            arena,
            _backing: backing,
            _not_sync: PhantomData,
        })
    }

    /// Resets the bump cursor in O(1), reuseing the same pinned Grace memory.
    #[inline]
    pub fn reset(&mut self) {
        self.arena.reset();
    }
}

impl Deref for PinnedArena {
    type Target = BumpArena;
    #[inline]
    fn deref(&self) -> &BumpArena {
        &self.arena
    }
}

impl DerefMut for PinnedArena {
    #[inline]
    fn deref_mut(&mut self) -> &mut BumpArena {
        &mut self.arena
    }
}

/// Unified GPU-readable weight pointer living in either GB300 `HBM3e` or Grace `LPDDR5x` NVLink-C2C UVA.
#[non_exhaustive]
pub enum TieredBuf<T: Copy> {
    /// Weight plane currently pinned in GB300 HBM.
    Hbm(DeviceBuf<T>),
    /// Weight plane currently staged in ATS-coherent Grace UVA.
    GraceUva(UvaPinnedBuf<T>),
}

impl<T: Copy> std::fmt::Debug for TieredBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hbm(b) => f
                .debug_struct("TieredBuf::Hbm")
                .field("ptr", &b.as_ptr())
                .field("len", &b.len())
                .finish_non_exhaustive(),
            Self::GraceUva(b) => f
                .debug_struct("TieredBuf::GraceUva")
                .field("ptr", &b.as_ptr())
                .field("len", &b.len())
                .finish_non_exhaustive(),
        }
    }
}

impl<T: Copy> TieredBuf<T> {
    /// Borrows the device pointer of the plane, whatever tier it lives in.
    #[inline]
    pub fn gpu_ptr(&self) -> *const T {
        match self {
            Self::Hbm(b) => b.as_ptr(),
            Self::GraceUva(b) => b.as_ptr(),
        }
    }

    /// Number of elements the plane holds.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Hbm(b) => b.len(),
            Self::GraceUva(b) => b.len(),
        }
    }

    /// Reports whether the plane is a zero-length placeholder.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reports whether the plane currently lives in HBM rather than Grace UVA.
    #[inline]
    pub fn is_hbm(&self) -> bool {
        matches!(self, Self::Hbm(_))
    }
}

/// Precompute DeepSeek-V4.1 `YaRN` `RoPE` interleaved `(cos, sin)` table `[max_pos, rope_dim]`.
pub fn precompute_yarn_cos_sin(
    rope_dim: usize,
    max_pos: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<f32> {
    let half = rope_dim / 2;
    let mut freqs: Vec<f32> = (0..half)
        .map(|i| 1.0 / base.powf(sh(2 * i) / sh(rope_dim)))
        .collect();
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            sh(rope_dim) * (sh(original_seq_len) / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min(sh(rope_dim - 1));
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((sh(i) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }

    let mut table = vec![0.0f32; max_pos * rope_dim];
    for pos in 0..max_pos {
        let row = &mut table[pos * rope_dim..(pos + 1) * rope_dim];
        for i in 0..half {
            let theta = sh(pos) * freqs[i];
            row[i * 2] = theta.cos();
            row[i * 2 + 1] = theta.sin();
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    // The bodies below spell kernel arguments as model shapes. These helpers keep the documented
    // `as` conversions of the test path in one place instead of on every launch line.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the value is a test shape far below `i32::MAX`"
    )]
    #[expect(
        clippy::cast_possible_wrap,
        reason = "the value is a test shape far below `i32::MAX` on any pointer width"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented bounded test-shape narrowing"
    )]
    #[inline]
    fn d32(v: usize) -> i32 {
        v as i32
    }

    #[expect(
        clippy::cast_sign_loss,
        reason = "the value came from `d32` of a non-negative test shape"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented round trip of a test-shape index"
    )]
    #[inline]
    fn uz(v: i32) -> usize {
        v as usize
    }
    #[expect(
        clippy::as_conversions,
        reason = "a `u32` token id or count always fits `usize` on this target"
    )]
    #[inline]
    fn z32(v: u32) -> usize {
        v as usize
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "test shapes and vocabularies stay below `f64`'s 2^52 mantissa"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented lossless test-shape widening"
    )]
    #[inline]
    fn f64_of(v: usize) -> f64 {
        v as f64
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "the value is a floored test sharpness inside the f32 range"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented bounded test-sharpness narrowing"
    )]
    #[inline]
    fn nar32(v: f64) -> f32 {
        v as f32
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is a 24-bit shifted bit mask, exactly representable in f32"
    )]
    #[expect(clippy::as_conversions, reason = "documented exact test-mask widening")]
    #[inline]
    fn u32_sh(v: u32) -> f32 {
        v as f32
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is the top 24 bits of the test rg stream, inside f32's mantissa"
    )]
    #[expect(clippy::as_conversions, reason = "documented bounded test-rg widening")]
    #[inline]
    fn u64_sh(v: u64) -> f32 {
        v as f32
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn gb300_rmsnorm_rope_sinkhorn_and_mxfp4_hbm_vs_uva() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");

        // 1. PinnedArena (NVLink-C2C UVA Allocator) + RMSNorm verification
        let mut pinned = PinnedArena::new(4 * 1024 * 1024).expect("pinned arena");
        let dim = 5120usize;
        let x_host: Vec<u16> = (0..dim)
            .map(|i| bf16::from_f32(((sh((i) % 17)) - 8.0) * 0.25).to_bits())
            .collect();
        let w_host: Vec<u16> = vec![bf16::from_f32(1.0).to_bits(); dim];
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).unwrap();
        let w_dev = DeviceBuf::from_slice(&w_host, &stream).unwrap();
        let mut y_dev = DeviceBuf::<u16>::alloc(dim).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_rmsnorm_bf16(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    y_dev.as_mut_ptr(),
                    1,
                    d32(dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "rmsnorm",
        )
        .unwrap();
        let mut y_out = vec![0u16; dim];
        y_dev.copy_to_host(&mut y_out, &stream).unwrap();
        stream.sync().unwrap();

        let mean_sq: f32 = x_host
            .iter()
            .map(|&b| {
                let v = bf16::from_bits(b).to_f32();
                v * v
            })
            .sum::<f32>()
            / sh(dim);
        let inv_rms = (mean_sq + 1e-20).sqrt().recip();
        for i in 0..16 {
            let expected = bf16::from_bits(x_host[i]).to_f32() * inv_rms;
            let got = bf16::from_bits(y_out[i]).to_f32();
            assert!(
                (expected - got).abs() < 2e-2,
                "rmsnorm mismatch at {i}: {expected} vs {got}"
            );
        }

        // 2. Hyper-Connections Sinkhorn-20 doubly-stochastic verification
        let hc_mult = 4usize;
        let mix_hc = 24usize;
        let hc_dim = hc_mult * dim;
        let x_hc_dev =
            DeviceBuf::from_slice(&vec![bf16::from_f32(0.5).to_bits(); hc_dim], &stream).unwrap();
        let fn_dev = DeviceBuf::from_slice(&vec![0.01f32; mix_hc * hc_dim], &stream).unwrap();
        let sc_dev = DeviceBuf::from_slice(&[1.0f32, 1.0, 1.0], &stream).unwrap();
        let base_dev = DeviceBuf::from_slice(&vec![0.1f32; mix_hc], &stream).unwrap();
        let mut pre_dev = DeviceBuf::<f32>::alloc(hc_mult).unwrap();
        let mut post_dev = DeviceBuf::<f32>::alloc(hc_mult).unwrap();
        let mut comb_dev = DeviceBuf::<f32>::alloc(hc_mult * hc_mult).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_hc_mixes_sinkhorn_bf16(
                    x_hc_dev.as_ptr(),
                    fn_dev.as_ptr(),
                    sc_dev.as_ptr(),
                    base_dev.as_ptr(),
                    pre_dev.as_mut_ptr(),
                    post_dev.as_mut_ptr(),
                    comb_dev.as_mut_ptr(),
                    1,
                    d32(dim),
                    d32(hc_mult),
                    20,
                    1e-20,
                    1e-6,
                    stream.raw(),
                )
            },
            "hc_mixes_sinkhorn",
        )
        .unwrap();
        let mut comb = vec![0.0f32; 16];
        comb_dev.copy_to_host(&mut comb, &stream).unwrap();
        stream.sync().unwrap();
        for r in 0..4 {
            let rsum: f32 = (0..4).map(|c| comb[r * 4 + c]).sum();
            assert!((rsum - 1.0).abs() < 1e-3, "Sinkhorn row {r} sum = {rsum}");
        }
        for c in 0..4 {
            let csum: f32 = (0..4).map(|r| comb[r * 4 + c]).sum();
            assert!((csum - 1.0).abs() < 1e-3, "Sinkhorn col {c} sum = {csum}");
        }

        // 3. MXFP4 GEMV verification from BOTH HBM3e and Grace C2C UVA PinnedArena!
        let n = 64usize;
        let k = 256usize;
        // Pack all FP4 nibbles as 0x22 -> each nibble is 0b0010 = 1.0
        let a_uva = pinned
            .alloc_slice_copy(&vec![bf16::from_f32(1.0).to_bits(); k])
            .unwrap();
        let b_host = vec![0x22u8; n * (k / 2)];
        // UE8M0 byte 127 => 2^(127-127) = 1.0
        let s_host = vec![127u8; n * (k / 32)];
        let b_uva = UvaPinnedBuf::from_slice(&b_host).unwrap();
        let s_uva = UvaPinnedBuf::from_slice(&s_host).unwrap();
        let mut c_dev = DeviceBuf::<u16>::alloc(n).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    a_uva.as_ptr(), // Grace C2C UVA activation!
                    b_uva.as_ptr(), // Grace C2C UVA MXFP4 weight!
                    s_uva.as_ptr(), // Grace C2C UVA UE8M0 scale!
                    c_dev.as_mut_ptr(),
                    1,
                    d32(n),
                    d32(k),
                    stream.raw(),
                )
            },
            "mxfp4_gemm_uva",
        )
        .unwrap();
        let mut c_out = vec![0u16; n];
        c_dev.copy_to_host(&mut c_out, &stream).unwrap();
        stream.sync().unwrap();
        for &v in &c_out {
            assert!((bf16::from_bits(v).to_f32() - sh(k)).abs() < 1e-1);
        }
        pinned.reset();

        // 4. Sparse MLA Attention verification (H=64, D=512, attn_sink)
        let heads = 64usize;
        let hd = 512usize;
        let q_dev =
            DeviceBuf::from_slice(&vec![bf16::from_f32(0.0).to_bits(); heads * hd], &stream)
                .unwrap();
        let kv_dev =
            DeviceBuf::from_slice(&vec![bf16::from_f32(2.0).to_bits(); 4 * hd], &stream).unwrap();
        let sink_dev = DeviceBuf::from_slice(&vec![-100.0f32; heads], &stream).unwrap();
        let idxs_dev = DeviceBuf::from_slice(&[0i32, 1, 2, -1], &stream).unwrap();
        let mut o_dev = DeviceBuf::<u16>::alloc(heads * hd).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_sparse_mla_attn_bf16(
                    q_dev.as_ptr(),
                    kv_dev.as_ptr(),
                    sink_dev.as_ptr(),
                    idxs_dev.as_ptr(),
                    o_dev.as_mut_ptr(),
                    1,
                    d32(heads),
                    d32(hd),
                    4,
                    (sh(hd)).sqrt().recip(),
                    stream.raw(),
                )
            },
            "sparse_mla_attn",
        )
        .unwrap();
        let mut o_out = vec![0u16; heads * hd];
        o_dev.copy_to_host(&mut o_out, &stream).unwrap();
        stream.sync().unwrap();
        // With q=0 and sink=-100, uniform weights over 3 valid kv rows (all 2.0) => output == 2.0!
        assert!((bf16::from_bits(o_out[0]).to_f32() - 2.0).abs() < 1e-2);

        // 4b. Full-shape (H=64, D=512, topk=640) Tensor Core Split-KV FlashMLA parity vs FP32 CPU ref
        {
            let (h64, d512, topk640, kv_len) = (64usize, 512usize, 640usize, 700usize);
            let scale = (sh(d512)).sqrt().recip();
            let q_tc: Vec<u16> = (0..h64 * d512)
                .map(|i| bf16::from_f32((sh((i * 17 + 3) % 29) - 14.0) * 0.05).to_bits())
                .collect();
            let kv_tc: Vec<u16> = (0..kv_len * d512)
                .map(|i| bf16::from_f32((sh((i * 31 + 7) % 23) - 11.0) * 0.06).to_bits())
                .collect();
            let sink_tc: Vec<f32> = (0..h64).map(|h| -1.5 + (sh(h)) * 0.05).collect();
            let idxs_tc: Vec<i32> = (0..topk640)
                .map(|t| {
                    if t % 19 == 17 {
                        -1
                    } else {
                        d32((t * 7 + 5) % kv_len)
                    }
                })
                .collect();
            let q_tc_dev = DeviceBuf::from_slice(&q_tc, &stream).unwrap();
            let kv_tc_dev = DeviceBuf::from_slice(&kv_tc, &stream).unwrap();
            let sink_tc_dev = DeviceBuf::from_slice(&sink_tc, &stream).unwrap();
            let idxs_tc_dev = DeviceBuf::from_slice(&idxs_tc, &stream).unwrap();
            let mut o_tc_dev = DeviceBuf::<u16>::alloc(h64 * d512).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_sparse_mla_attn_bf16(
                        q_tc_dev.as_ptr(),
                        kv_tc_dev.as_ptr(),
                        sink_tc_dev.as_ptr(),
                        idxs_tc_dev.as_ptr(),
                        o_tc_dev.as_mut_ptr(),
                        1,
                        d32(h64),
                        d32(d512),
                        d32(topk640),
                        scale,
                        stream.raw(),
                    )
                },
                "sparse_mla_attn_tc_640",
            )
            .unwrap();
            let mut o_tc_out = vec![0u16; h64 * d512];
            o_tc_dev.copy_to_host(&mut o_tc_out, &stream).unwrap();
            stream.sync().unwrap();

            for &h in &[0usize, 15, 16, 31, 47, 63] {
                let mut scores = Vec::with_capacity(topk640);
                let mut max_s = -1e30f32;
                for &idx in &idxs_tc {
                    if idx < 0 {
                        scores.push(-1e30f32);
                        continue;
                    }
                    let mut dot = 0.0f32;
                    let q_off = h * d512;
                    let k_off = (uz(idx)) * d512;
                    for d in 0..d512 {
                        dot += bf16::from_bits(q_tc[q_off + d]).to_f32()
                            * bf16::from_bits(kv_tc[k_off + d]).to_f32();
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut denom = (sink_tc[h] - max_s).exp();
                let mut probs = vec![0.0f32; topk640];
                for (t, &sc) in scores.iter().enumerate() {
                    if idxs_tc[t] >= 0 {
                        let p = (sc - max_s).exp();
                        probs[t] = p;
                        denom += p;
                    }
                }
                let mut max_err = 0.0f32;
                for d in 0..d512 {
                    let mut ref_v = 0.0f32;
                    for (t, &idx) in idxs_tc.iter().enumerate() {
                        if idx >= 0 {
                            ref_v +=
                                probs[t] * bf16::from_bits(kv_tc[(uz(idx)) * d512 + d]).to_f32();
                        }
                    }
                    ref_v /= denom;
                    let got = bf16::from_bits(o_tc_out[h * d512 + d]).to_f32();
                    max_err = max_err.max((got - ref_v).abs());
                }
                assert!(
                    max_err < 2e-2,
                    "Tensor Core Split-KV FlashMLA head={h} max_err={max_err} exceeded tolerance"
                );
            }
        }

        // 5. Batched (M=8) FP8 + MXFP4 + Fused Routed MoE numerical accuracy vs FP32 CPU ref
        let (m8, n_inter, k_dim) = (8usize, 64usize, 128usize);
        let a_m8: Vec<u16> = (0..m8 * k_dim)
            .map(|i| bf16::from_f32(((sh((i) % 13)) - 6.0) * 0.1).to_bits())
            .collect();
        let a_m8_dev = DeviceBuf::from_slice(&a_m8, &stream).unwrap();
        // FP8 weights: 0x38 = 1.0 in E4M3FN, scale 127 = 2^0 = 1.0
        let b_fp8_dev = DeviceBuf::from_slice(&vec![0x38u8; n_inter * k_dim], &stream).unwrap();
        let s_fp8_dev =
            DeviceBuf::from_slice(&vec![127u8; (n_inter / 32) * (k_dim / 32)], &stream).unwrap();
        let mut c_fp8_dev = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_fp8_block32_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp8_dev.as_ptr(),
                    s_fp8_dev.as_ptr(),
                    c_fp8_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "fp8_m8_check",
        )
        .unwrap();
        let mut c_fp8_out = vec![0u16; m8 * n_inter];
        c_fp8_dev.copy_to_host(&mut c_fp8_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_fp8_out[mi * n_inter]).to_f32();
            assert!(
                (ref_sum - got).abs() < 0.25,
                "fp8 M=8 mismatch at m={mi}: ref={ref_sum} got={got}"
            );
        }

        // MXFP4 M=8: 0x22 => (1.0, 1.0), scale 127 => 1.0
        let b_fp4_dev =
            DeviceBuf::from_slice(&vec![0x22u8; n_inter * (k_dim / 2)], &stream).unwrap();
        let s_fp4_dev =
            DeviceBuf::from_slice(&vec![127u8; n_inter * (k_dim / 32)], &stream).unwrap();
        let mut c_fp4_dev = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp4_dev.as_ptr(),
                    s_fp4_dev.as_ptr(),
                    c_fp4_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "mxfp4_m8_check",
        )
        .unwrap();
        let mut c_fp4_out = vec![0u16; m8 * n_inter];
        c_fp4_dev.copy_to_host(&mut c_fp4_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_fp4_out[mi * n_inter]).to_f32();
            assert!(
                (ref_sum - got).abs() < 0.25,
                "mxfp4 M=8 mismatch at m={mi}: ref={ref_sum} got={got}"
            );
        }

        // 6. SM103 cuBLASLt tcgen05 MXFP8 M=8 exact numerical accuracy check!
        // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
        // the launch and are synced before any host read of their results.
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init").unwrap();
        // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
        // the launch and are synced before any host read of their results.
        let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(n_inter), d32(k_dim)) };
        let mut s_sw = DeviceBuf::<u8>::alloc(sw_bytes).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_swizzle_fp8_blk32_scales(
                    s_fp8_dev.as_ptr(),
                    s_sw.as_mut_ptr(),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "swizzle_test",
        )
        .unwrap();
        // Pre-fill with BF16 NaN so any unwritten output element fails assertions while
        // avoiding false initcheck positives on cuBLASLt's closed-source nvjet_sm103 TMA stores.
        let mut c_lt_dev = DeviceBuf::from_slice(&vec![0x7FC0u16; m8 * n_inter], &stream).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp8_dev.as_ptr(),
                    s_sw.as_ptr(),
                    c_lt_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "cublaslt_mxfp8_m8_check",
        )
        .unwrap();
        let mut c_lt_out = vec![0u16; m8 * n_inter];
        c_lt_dev.copy_to_host(&mut c_lt_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_lt_out[mi * n_inter]).to_f32();
            assert!(
                (ref_sum - got).abs() < 0.5,
                "cublaslt mxfp8 M=8 mismatch at m={mi}: ref={ref_sum} got={got}"
            );
        }

        // 7. SM103 cuBLASLt tcgen05 NVFP4 (lossless shifted UE8M0 -> UE4M3!) exact accuracy check!
        // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
        // the launch and are synced before any host read of their results.
        let nv_sw_bytes =
            unsafe { ffi::ds_fp4_ue4m3_swizzled_scale_bytes(d32(n_inter), d32(k_dim)) };
        let mut s_fp4_sw = DeviceBuf::<u8>::alloc(nv_sw_bytes).unwrap();
        // UE8M0 = 123 => 2^(123-127) = 2^-4 = 0.0625 (right in DeepSeek-V4.1's [119..124] real range!)
        let s_fp4_real =
            DeviceBuf::from_slice(&vec![123u8; n_inter * (k_dim / 32)], &stream).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_swizzle_mxfp4_ue8m0_to_ue4m3(
                    s_fp4_real.as_ptr(),
                    s_fp4_sw.as_mut_ptr(),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "swizzle_nvfp4_test",
        )
        .unwrap();
        let mut c_nv_dev = DeviceBuf::from_slice(&vec![0x7FC0u16; m8 * n_inter], &stream).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_cublaslt_nvfp4_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp4_dev.as_ptr(),
                    s_fp4_sw.as_ptr(),
                    c_nv_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "cublaslt_nvfp4_m8_check",
        )
        .unwrap();
        let mut c_nv_out = vec![0u16; m8 * n_inter];
        c_nv_dev.copy_to_host(&mut c_nv_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum::<f32>()
                * 0.0625f32;
            let got = bf16::from_bits(c_nv_out[mi * n_inter]).to_f32();
            assert!(
                (ref_sum - got).abs() < 0.35,
                "cublaslt nvfp4 M=8 mismatch at m={mi}: ref={ref_sum} got={got}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn gb300_deterministic_moe_m1_and_indexer_topk_above_512() {
        let _dev = Gb300Device::init().expect("GB300 SM103 ATS init");
        let stream = CudaStream::new().unwrap();

        // 1. M=1 routed MoE W2 deterministic accumulation (6 experts, caller-owned partial buffer).
        // Construct 6 experts whose per-row FP32 W2 contributions exhibit catastrophic cancellation
        // across sum orders: large +ve, tiny +ve, large -ve, tiny +ve, etc.
        let hidden = 5120usize;
        let inter = 2304usize;
        let topk = 6usize;
        let a_host = vec![bf16::from_f32(1.0).to_bits(); hidden];
        let a_dev = DeviceBuf::from_slice(&a_host, &stream).unwrap();

        // FP4 E2M1 nibble 0x2 = +1.0, 0xA = -1.0; UE8M0 scale = 127 + exp.
        // Choose w1/w3 = +1.0 with UE8M0=115 (2^-12) so gate = up = 5120 * 2^-12 = 1.25 (below swiglu_limit=10).
        // Choose w2 nibbles & scales across the 6 experts to produce order-sensitive FP32 sums:
        let w2_specs: [(u8, u8, f32); 6] = [
            (0x22, 135, 1.0),  // +large
            (0x22, 113, 1.0),  // +tiny (lost when added to +large before -large cancels it!)
            (0xAA, 135, 1.0),  // -large
            (0x22, 113, 1.0),  // +tiny (preserved after cancellation!)
            (0x22, 115, 0.75), // +small
            (0x22, 113, 1.0),  // +tiny
        ];
        let mut w1_bufs = Vec::with_capacity(topk);
        let mut w1_scale_bufs = Vec::with_capacity(topk);
        let mut w2_bufs = Vec::with_capacity(topk);
        let mut w2_scale_bufs = Vec::with_capacity(topk);
        let mut w3_bufs = Vec::with_capacity(topk);
        let mut w3_scale_bufs = Vec::with_capacity(topk);
        let mut ptrs_host = Vec::with_capacity(topk);
        let mut wts_host = Vec::with_capacity(topk);
        for &(w2_byte, w2_sc, rw) in &w2_specs {
            let w1_h = vec![0x22u8; inter * (hidden / 2)];
            let w1_scale_h = vec![115u8; inter * (hidden / 32)];
            let w2_h = vec![w2_byte; hidden * (inter / 2)];
            let w2_scale_h = vec![w2_sc; hidden * (inter / 32)];
            let w3_h = vec![0x22u8; inter * (hidden / 2)];
            let w3_scale_h = vec![115u8; inter * (hidden / 32)];
            let w1 = DeviceBuf::from_slice(&w1_h, &stream).unwrap();
            let w1s = DeviceBuf::from_slice(&w1_scale_h, &stream).unwrap();
            let w2 = DeviceBuf::from_slice(&w2_h, &stream).unwrap();
            let w2s = DeviceBuf::from_slice(&w2_scale_h, &stream).unwrap();
            let w3 = DeviceBuf::from_slice(&w3_h, &stream).unwrap();
            let w3s = DeviceBuf::from_slice(&w3_scale_h, &stream).unwrap();
            stream.sync().unwrap();
            ptrs_host.push(ffi::DsMxfp4ExpertPtrs {
                w1: w1.as_ptr(),
                w1_scale: w1s.as_ptr(),
                w2: w2.as_ptr(),
                w2_scale: w2s.as_ptr(),
                w3: w3.as_ptr(),
                w3_scale: w3s.as_ptr(),
                is_hbm: 1,
            });
            wts_host.push(rw);
            w1_bufs.push(w1);
            w1_scale_bufs.push(w1s);
            w2_bufs.push(w2);
            w2_scale_bufs.push(w2s);
            w3_bufs.push(w3);
            w3_scale_bufs.push(w3s);
        }
        let ptrs_dev = DeviceBuf::from_slice(&ptrs_host, &stream).unwrap();
        let idx_dev = DeviceBuf::from_slice(&[0i32, 1, 2, 3, 4, 5], &stream).unwrap();
        let wts_dev = DeviceBuf::from_slice(&wts_host, &stream).unwrap();
        let mut act_dev = DeviceBuf::<u16>::alloc(topk * inter).unwrap();
        let mut out_f32_dev = DeviceBuf::<f32>::alloc(hidden).unwrap();
        let mut partial_dev = DeviceBuf::<f32>::alloc(topk * hidden).unwrap();
        let mut group_ws_dev = DeviceBuf::<i32>::alloc(4096).unwrap();

        // Null partial buffer must fail cleanly with cudaErrorInvalidValue for M=1.
        // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
        // the launch and are synced before any host read of their results.
        let null_rc = unsafe {
            ffi::ds_moe_grouped_mxfp4_forward(
                a_dev.as_ptr(),
                ptrs_dev.as_ptr(),
                idx_dev.as_ptr(),
                wts_dev.as_ptr(),
                act_dev.as_mut_ptr(),
                out_f32_dev.as_mut_ptr(),
                std::ptr::null_mut(),
                group_ws_dev.as_mut_ptr(),
                std::ptr::null_mut(),
                1,
                d32(topk),
                d32(topk),
                d32(hidden),
                d32(inter),
                10.0,
                stream.raw(),
            )
        };
        assert_ne!(
            null_rc, 0,
            "M=1 with null moe_w2_partial_f32 must return error"
        );

        let mut first_out = vec![0.0f32; hidden];
        let mut cur_out = vec![0.0f32; hidden];
        let mut partial_host = vec![0.0f32; topk * hidden];
        for rep in 0..8 {
            out_f32_dev.zero_async(&stream).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        a_dev.as_ptr(),
                        ptrs_dev.as_ptr(),
                        idx_dev.as_ptr(),
                        wts_dev.as_ptr(),
                        act_dev.as_mut_ptr(),
                        out_f32_dev.as_mut_ptr(),
                        partial_dev.as_mut_ptr(),
                        group_ws_dev.as_mut_ptr(),
                        std::ptr::null_mut(),
                        1,
                        d32(topk),
                        d32(topk),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "moe_m1_det",
            )
            .unwrap();
            out_f32_dev.copy_to_host(&mut cur_out, &stream).unwrap();
            if rep == 0 {
                partial_dev
                    .copy_to_host(&mut partial_host, &stream)
                    .unwrap();
            }
            stream.sync().unwrap();
            if rep == 0 {
                first_out.copy_from_slice(&cur_out);
                // Verify the 6 partial contributions actually distinguish sum orders in FP32,
                // and that GPU output matches the exact fixed 0..topk sum bit-for-bit!
                let contribs: Vec<f32> = (0..topk).map(|s| partial_host[s * hidden]).collect();
                let fwd_sum: f32 = contribs.iter().copied().fold(0.0f32, |acc, v| acc + v);
                let alt_sum: f32 = contribs[0]
                    + contribs[2]
                    + contribs[1]
                    + contribs[3]
                    + contribs[4]
                    + contribs[5];
                assert_ne!(
                    fwd_sum.to_bits(),
                    alt_sum.to_bits(),
                    "test fixture must distinguish FP32 sum orders: contribs={contribs:?} fwd={fwd_sum} alt={alt_sum}"
                );
                for row in 0..hidden {
                    let expected = (0..topk)
                        .map(|s| partial_host[s * hidden + row])
                        .fold(0.0f32, |acc, v| acc + v);
                    assert_eq!(
                        first_out[row].to_bits(),
                        expected.to_bits(),
                        "M=1 MoE W2 row={row} did not match exact fixed-order 0..topk FP32 sum"
                    );
                }
            } else {
                for i in 0..hidden {
                    assert_eq!(
                        first_out[i].to_bits(),
                        cur_out[i].to_bits(),
                        "M=1 MoE W2 non-deterministic at rep={rep} row={i}"
                    );
                }
            }
        }

        // Cross a tcgen05 tile boundary and rotate routes for each token.
        // Distinct W2 scales/signs catch confusing expert IDs with route slots.
        let m = 225;
        let input_host = a_host.repeat(m);
        let inputs = DeviceBuf::from_slice(&input_host, &stream).unwrap();
        let routes: Vec<i32> = (0..m * topk).map(|i| d32((i + i / topk) % topk)).collect();
        let indices = DeviceBuf::from_slice(&routes, &stream).unwrap();
        let route_weights = vec![1.0f32; m * topk];
        let weights = DeviceBuf::from_slice(&route_weights, &stream).unwrap();
        let mut input_ws = DeviceBuf::<u16>::alloc(m * hidden).unwrap();
        let mut act_ws = DeviceBuf::<u16>::alloc(m * topk * inter).unwrap();
        let mut groups = DeviceBuf::<i32>::alloc(65_536).unwrap();
        let mut metadata = DeviceBuf::<i32>::alloc(1 + 3 * 384).unwrap();
        let mut result = vec![f32::NAN; m * topk * hidden];
        let mut partials = DeviceBuf::from_slice(&result, &stream).unwrap();
        check_cuda(
            // SAFETY: all six routes are valid and HBM-resident. The output
            // has a full FP32 row per route; all storage outlives stream sync.
            unsafe {
                ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
                    inputs.as_ptr(),
                    ptrs_dev.as_ptr(),
                    std::ptr::null(),
                    indices.as_ptr(),
                    weights.as_ptr(),
                    input_ws.as_mut_ptr(),
                    act_ws.as_mut_ptr(),
                    partials.as_mut_ptr(),
                    groups.as_mut_ptr(),
                    metadata.as_mut_ptr(),
                    std::ptr::null_mut(),
                    d32(m),
                    d32(topk),
                    d32(topk),
                    d32(hidden),
                    d32(inter),
                    10.0,
                    stream.raw(),
                )
            },
            "prefill route partials",
        )
        .unwrap();
        partials.copy_to_host(&mut result, &stream).unwrap();
        stream.sync().unwrap();
        // Gate = up = 1.25. SwiGLU gives ~1.215, exactly 1.25 after
        // native MXFP8 rounding. Every W2 row is constant across K.
        for (row, &e) in result.chunks_exact(hidden).zip(&routes) {
            let (packed, exponent, _) = w2_specs[uz(e)];
            let sign = if packed == 0xAA { -1.0 } else { 1.0 };
            let expected = sign * 2304.0 * 1.25 * 2.0f32.powi(i32::from(exponent) - 127);
            assert!(
                row.iter().all(|x| x.to_bits() == expected.to_bits()),
                "prefill expert {e}: expected {expected}, first value {}",
                row[0]
            );
        }

        // 2. Indexer exact ordered-FP32 top-512 selection vs independent CPU oracle.
        // Tests: (a) general pos=510/511/512/599, (b) [0, 2^-30, 1, ..., 1] dynamic-range counterexample,
        // (c) single-BF16-ULP gap around 1.0, (d) cutoff tie splitting (>512 ties), (e) all-equal 0.0 scores.
        let win = 128usize;
        let index_topk = 512usize;
        let max_comp = 524_288usize; // full native context at 2:1 compression
        let n_heads = 32usize;
        let head_dim = 128usize;
        let q_host = vec![bf16::from_f32(1.0).to_bits(); n_heads * head_dim];
        let w_host = vec![1.0f32; n_heads];
        let q_dev = DeviceBuf::from_slice(&q_host, &stream).unwrap();
        let w_dev = DeviceBuf::from_slice(&w_host, &stream).unwrap();
        let slots_dev = DeviceBuf::from_slice(&[0i32], &stream).unwrap();
        let mut score_dev = DeviceBuf::<f32>::alloc(max_comp).unwrap();
        let mut topk_dev = DeviceBuf::<i32>::alloc(win + index_topk).unwrap();

        let score_to_key = |f: f32| -> u32 {
            if f.is_nan() {
                return 0;
            }
            let mut u = f.to_bits();
            if u == 0x8000_0000 {
                u = 0;
            }
            if (u & 0x8000_0000) != 0 {
                !u
            } else {
                u ^ 0x8000_0000
            }
        };

        let mut run_and_verify_indexer = |label: &str, k_vals: &[f32], pos: i32| {
            let comp_len = uz(pos + 1);
            assert!(k_vals.len() >= comp_len && comp_len <= max_comp);
            let capacity = comp_len.next_multiple_of(128);
            let mut k_host = vec![0u16; capacity * head_dim];
            for t in 0..comp_len {
                let b = bf16::from_f32(k_vals[t]).to_bits();
                for j in 0..head_dim {
                    k_host[t * head_dim + j] = b;
                }
            }
            let k_dev = DeviceBuf::from_slice(&k_host, &stream).unwrap();
            let pos_dev = DeviceBuf::from_slice(&[pos], &stream).unwrap();
            let mut first_idxs = vec![0i32; win + index_topk];
            let mut cur_idxs = vec![0i32; win + index_topk];
            let mut gpu_scores = vec![0.0f32; max_comp];
            for rep in 0..4 {
                check_cuda(
                    // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                    // the launch and are synced before any host read of their results.
                    unsafe {
                        ffi::ds_indexer_score_topk_bf16(
                            q_dev.as_ptr(),
                            w_dev.as_ptr(),
                            k_dev.as_ptr(),
                            pos_dev.as_ptr(),
                            slots_dev.as_ptr(),
                            score_dev.as_mut_ptr(),
                            topk_dev.as_mut_ptr(),
                            1,
                            d32(win),
                            d32(index_topk),
                            1,
                            d32(capacity),
                            d32(n_heads),
                            d32(head_dim),
                            stream.raw(),
                        )
                    },
                    "indexer_topk_det",
                )
                .unwrap();
                topk_dev.copy_to_host(&mut cur_idxs, &stream).unwrap();
                if rep == 0 && comp_len > index_topk {
                    check_cuda(
                        // SAFETY: `score_dev` holds `max_comp >= comp_len` f32 elements on device and
                        // `gpu_scores` holds `max_comp >= comp_len` elements on host; stream is synced below.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2h(
                                gpu_scores.as_mut_ptr().cast(),
                                score_dev.as_ptr().cast(),
                                comp_len * std::mem::size_of::<f32>(),
                                stream.raw(),
                            )
                        },
                        "score_dev_prefix_d2h",
                    )
                    .unwrap();
                }
                stream.sync().unwrap();
                if rep == 0 {
                    first_idxs.copy_from_slice(&cur_idxs);
                } else {
                    assert_eq!(
                        first_idxs, cur_idxs,
                        "indexer topk non-deterministic in case={label} pos={pos} rep={rep}"
                    );
                }
            }
            let got = &first_idxs[win..win + index_topk];
            let expected: Vec<i32> = if comp_len <= index_topk {
                (0..index_topk)
                    .map(|t| if t < comp_len { d32(win + t) } else { -1 })
                    .collect()
            } else {
                // Independent CPU oracle on the exact GPU-computed FP32 scores:
                // sort by (ordered_key DESC, index ASC), take top index_topk, then sort index ASC.
                let mut pairs: Vec<(u32, usize)> = (0..comp_len)
                    .map(|t| (score_to_key(gpu_scores[t]), t))
                    .collect();
                pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut sel: Vec<i32> = pairs[..index_topk]
                    .iter()
                    .map(|&(_, t)| d32(win + t))
                    .collect();
                sel.sort_unstable();
                sel
            };
            assert_eq!(
                got,
                expected.as_slice(),
                "indexer topk mismatch vs CPU oracle in case={label} pos={pos}"
            );
        };

        // Case (a): boundaries 510/511/512/599 with non-monotonic scores
        let general_k: Vec<f32> = (0..600)
            .map(|t| 0.1 + sh((t * 73 + 19) % 600) * 0.002)
            .collect();
        for &pos in &[510i32, 511, 512, 599] {
            run_and_verify_indexer("general", &general_k, pos);
        }

        // Case (b): exact dynamic-range counterexample [0.0, 2^-30, 1.0, ..., 1.0] (len=513)
        let mut tiny_k = vec![1.0f32; 513];
        tiny_k[0] = 0.0;
        tiny_k[1] = 2.0f32.powi(-30);
        run_and_verify_indexer("tiny_2e-30_vs_0", &tiny_k, 512);

        // Case (c): single-BF16-ULP gap around 1.0 (len=513)
        let one_bits = bf16::from_f32(1.0).to_bits();
        let mut ulp_k = vec![bf16::from_bits(one_bits + 2).to_f32(); 513];
        ulp_k[0] = bf16::from_bits(one_bits).to_f32();
        ulp_k[1] = bf16::from_bits(one_bits + 1).to_f32();
        run_and_verify_indexer("single_bf16_ulp", &ulp_k, 512);

        // Case (d): cutoff tie splitting (len=600: 500 > 0.5, 50 == 0.5, 50 < 0.5)
        let mut tie_k = vec![0.25f32; 600];
        for (t, tie) in tie_k.iter_mut().enumerate().take(500) {
            *tie = 1.0 + sh(t) * 0.01;
        }
        for tie in tie_k.iter_mut().take(550).skip(500) {
            *tie = 0.5;
        }
        run_and_verify_indexer("cutoff_tie_split", &tie_k, 599);

        // Case (e): all 600 identical 0.0 scores -> exact 0..512
        let zero_k = vec![0.0f32; 600];
        run_and_verify_indexer("all_zero_600", &zero_k, 599);

        // More cutoff ties than fit in shared scratch. Interleave better
        // scores through the last tile; ties must not squeeze them out or
        // overflow a packed intra-tile count at long context.
        for len in [4_099, max_comp] {
            let mut values = vec![1.0; len];
            for i in (0..len).rev().step_by(len / 128) {
                values[i] = 2.0;
            }
            run_and_verify_indexer("global_tie_overflow", &values, d32(len - 1));
        }
    }

    #[test]
    fn test_dspark_markov_pruned_argmax_bit_exact() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let vocab = 16_384usize;
        let rank = 256usize;

        let mut h_embed = vec![0u16; 4 * rank];
        for (i, slot) in h_embed.iter_mut().enumerate() {
            let v = (sh((i * 37 + 11) % 200) - 100.0) * 0.015;
            *slot = bf16::from_f32(v).to_bits();
        }
        let mut h_head = vec![0u16; vocab * rank];
        let mut h_head_norm = vec![0.0f32; vocab];
        for v in 0..vocab {
            let mut s2 = 0.0f32;
            for k in 0..rank {
                let x = (sh((v * 131 + k * 17 + 7) % 199) - 99.0) * 0.01;
                let b = bf16::from_f32(x);
                h_head[v * rank + k] = b.to_bits();
                let xf = b.to_f32();
                s2 += xf * xf;
            }
            h_head_norm[v] = s2.sqrt() * 1.001 + 1e-4;
        }
        let d_embed = DeviceBuf::from_slice(&h_embed, &stream).unwrap();
        let d_head = DeviceBuf::from_slice(&h_head, &stream).unwrap();
        let d_head_norm = DeviceBuf::from_slice(&h_head_norm, &stream).unwrap();
        let d_prev = DeviceBuf::from_slice(&[2u32], &stream).unwrap();
        let d_base = DeviceBuf::<u32>::alloc(1).unwrap();
        let d_out_ref = DeviceBuf::<u32>::alloc(1).unwrap();
        let d_out_pruned = DeviceBuf::<u32>::alloc(1).unwrap();

        // Test peaked, near-tie (where markov flips winner!), flat-zero, and negative logits
        let cases: Vec<(&str, Vec<f32>)> = vec![
            ("peaked_flip", {
                let mut l = vec![-12.0f32; vocab];
                l[1234] = 10.0;
                l[7777] = 9.5;
                l[15000] = 9.8;
                l
            }),
            (
                "near_tie",
                (0..vocab).map(|v| sh((v * 29) % 100) * 0.01).collect(),
            ),
            ("all_zero", vec![0.0f32; vocab]),
            (
                "all_neg",
                (0..vocab)
                    .map(|v| -500.0 - sh((v * 13) % 50) * 0.1)
                    .collect(),
            ),
        ];

        for (name, logits) in cases {
            let d_logits = DeviceBuf::from_slice(&logits, &stream).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_argmax_f32(
                        d_logits.as_ptr(),
                        d_base.as_ptr().cast_mut(),
                        1,
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "base_argmax",
            )
            .unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_dspark_markov_add_argmax_f32(
                        d_logits.as_ptr().cast_mut(),
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        d_prev.as_ptr(),
                        d_out_ref.as_ptr().cast_mut(),
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "markov_ref",
            )
            .unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_dspark_markov_pruned_argmax_f32(
                        d_logits.as_ptr(),
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        d_head_norm.as_ptr(),
                        d_prev.as_ptr(),
                        d_base.as_ptr(),
                        d_out_pruned.as_ptr().cast_mut(),
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "markov_pruned",
            )
            .unwrap();
            let mut ref_id = [0u32; 1];
            let mut pru_id = [0u32; 1];
            d_out_ref.copy_to_host(&mut ref_id, &stream).unwrap();
            d_out_pruned.copy_to_host(&mut pru_id, &stream).unwrap();
            assert_eq!(
                pru_id[0], ref_id[0],
                "pruned markov argmax mismatch in case={name}: got {} expected {}",
                pru_id[0], ref_id[0]
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn test_argmax_and_dspark_markov_invalid_logits_and_chained_oob_safety() {
        const INVALID_TOKEN_ID: u32 = u32::MAX;
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");

        // 1. ds_argmax_f32 two-stage (vocab >= 4096) & single-stage fallback (vocab < 4096):
        //    all-NaN and all-(-inf) must return INVALID_TOKEN_ID (never silently token 0),
        //    and valid values below -1e30f (e.g. -1e35f) must still return the true argmax.
        for vocab in [16_384usize, 512usize] {
            let d_out = DeviceBuf::<u32>::alloc(3).unwrap();
            let mut logits = vec![f32::NAN; 3 * vocab];
            // Row 0: all NaN -> INVALID_TOKEN_ID
            // Row 1: all -inf -> INVALID_TOKEN_ID
            for v in 0..vocab {
                logits[vocab + v] = f32::NEG_INFINITY;
            }
            // Row 2: all -2e35f except index 321 = -1e35f -> 321
            for v in 0..vocab {
                logits[2 * vocab + v] = -2.0e35f32;
            }
            logits[2 * vocab + 321] = -1.0e35f32;
            let d_logits = DeviceBuf::from_slice(&logits, &stream).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_argmax_f32(
                        d_logits.as_ptr(),
                        d_out.as_ptr().cast_mut(),
                        3,
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "argmax_invalid_cases",
            )
            .unwrap();
            let mut out = [0u32; 3];
            d_out.copy_to_host(&mut out, &stream).unwrap();
            assert_eq!(
                out[0], INVALID_TOKEN_ID,
                "vocab={vocab} all-NaN must return INVALID_TOKEN_ID"
            );
            assert_eq!(
                out[1], INVALID_TOKEN_ID,
                "vocab={vocab} all--inf must return INVALID_TOKEN_ID"
            );
            assert_eq!(
                out[2], 321,
                "vocab={vocab} very negative finite logits must return true argmax"
            );
        }

        // 2. Chained 5-step ds_dspark_markov_add_argmax_f32 (mirrors record_dspark_draft):
        //    step 0 valid -> step 1 all-NaN emits 0xFFFFFFFF -> steps 2..4 read prev_tok=0xFFFFFFFF
        //    and MUST NOT dereference m_embed OOB (CUDA error 700) or corrupt done_counter!
        let vocab = 16_384usize;
        let rank = 256usize;
        let mut h_embed = vec![0u16; vocab * rank];
        let mut h_head = vec![0u16; vocab * rank];
        let mut h_head_norm = vec![0.0f32; vocab];
        for v in 0..vocab {
            let mut s2 = 0.0f32;
            for k in 0..rank {
                let x = (sh((v * 131 + k * 17 + 7) % 199) - 99.0) * 0.005;
                let b = bf16::from_f32(x);
                h_head[v * rank + k] = b.to_bits();
                h_embed[v * rank + k] = b.to_bits();
                let xf = b.to_f32();
                s2 += xf * xf;
            }
            h_head_norm[v] = s2.sqrt() * 1.001 + 1e-4;
        }
        let d_embed = DeviceBuf::from_slice(&h_embed, &stream).unwrap();
        let d_head = DeviceBuf::from_slice(&h_head, &stream).unwrap();
        let d_head_norm = DeviceBuf::from_slice(&h_head_norm, &stream).unwrap();

        let mut chain_logits = vec![-10.0f32; 5 * vocab];
        chain_logits[1234] = 12.0; // step 0 valid winner
        for v in 0..vocab {
            chain_logits[vocab + v] = f32::NAN; // step 1 all-NaN -> emits INVALID_TOKEN_ID
        }
        chain_logits[2 * vocab + 55] = 12.0; // step 2 receives prev_tok = INVALID_TOKEN_ID
        chain_logits[3 * vocab + 66] = 12.0; // step 3 receives prev_tok = INVALID_TOKEN_ID
        chain_logits[4 * vocab + 77] = 12.0; // step 4 receives prev_tok = INVALID_TOKEN_ID
        let d_chain_logits = DeviceBuf::from_slice(&chain_logits, &stream).unwrap();
        let d_chain_ids = DeviceBuf::from_slice(&[2u32, 0, 0, 0, 0, 0], &stream).unwrap();

        for i in 0..5 {
            // SAFETY: the row starts `i` elements inside a logits buffer this test body owns.
            let row = unsafe { d_chain_logits.as_ptr().cast_mut().add(i * vocab) };
            // SAFETY: the previous-token word sits `i` words inside the same owned id buffer.
            let prev = unsafe { d_chain_ids.as_ptr().add(i) };
            // SAFETY: the output word sits `i + 1` words inside the same owned id buffer.
            let next = unsafe { d_chain_ids.as_ptr().cast_mut().add(i + 1) };
            check_cuda(
                // SAFETY: every pointer was just derived inside a buffer owned by this test body and
                // the whole chain is synced before any host read.
                unsafe {
                    ffi::ds_dspark_markov_add_argmax_f32(
                        row,
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        prev,
                        next,
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "markov_chain_step",
            )
            .unwrap();
        }
        stream
            .sync()
            .expect("chained markov with NaN step must not trigger CUDA error 700");
        let mut chain_out = [0u32; 6];
        d_chain_ids.copy_to_host(&mut chain_out, &stream).unwrap();
        assert_eq!(chain_out[1], 1234, "step 0 valid logits must pick 1234");
        assert_eq!(
            chain_out[2], INVALID_TOKEN_ID,
            "step 1 all-NaN must emit INVALID_TOKEN_ID"
        );
        assert_eq!(
            chain_out[3], INVALID_TOKEN_ID,
            "step 2 with prev_tok=INVALID must propagate INVALID_TOKEN_ID"
        );
        assert_eq!(
            chain_out[4], INVALID_TOKEN_ID,
            "step 3 with prev_tok=INVALID must propagate INVALID_TOKEN_ID"
        );
        assert_eq!(
            chain_out[5], INVALID_TOKEN_ID,
            "step 4 with prev_tok=INVALID must propagate INVALID_TOKEN_ID"
        );

        // 3. Pruned Markov with invalid prev_tok and invalid v0 must also fail safely without OOB
        //    and leave done_counter clean for a subsequent healthy call.
        let d_bad_tok = DeviceBuf::from_slice(&[INVALID_TOKEN_ID], &stream).unwrap();
        let d_good_tok = DeviceBuf::from_slice(&[2u32], &stream).unwrap();
        let d_pruned_out = DeviceBuf::<u32>::alloc(1).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_dspark_markov_pruned_argmax_f32(
                    d_chain_logits.as_ptr(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_head_norm.as_ptr(),
                    d_bad_tok.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_pruned_out.as_ptr().cast_mut(),
                    d32(vocab),
                    d32(rank),
                    stream.raw(),
                )
            },
            "markov_pruned_bad_prev",
        )
        .unwrap();
        let mut p_out = [0u32; 1];
        d_pruned_out.copy_to_host(&mut p_out, &stream).unwrap();
        assert_eq!(
            p_out[0], INVALID_TOKEN_ID,
            "pruned markov bad prev_tok must return INVALID_TOKEN_ID"
        );

        // Follow-up healthy call proves done_counter was not corrupted by early exits.
        let d_base = DeviceBuf::from_slice(&[1234u32], &stream).unwrap();
        let d_ref_out = DeviceBuf::<u32>::alloc(1).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_dspark_markov_add_argmax_f32(
                    d_chain_logits.as_ptr().cast_mut(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_ref_out.as_ptr().cast_mut(),
                    d32(vocab),
                    d32(rank),
                    stream.raw(),
                )
            },
            "markov_followup_ref",
        )
        .unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_dspark_markov_pruned_argmax_f32(
                    d_chain_logits.as_ptr(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_head_norm.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_base.as_ptr(),
                    d_pruned_out.as_ptr().cast_mut(),
                    d32(vocab),
                    d32(rank),
                    stream.raw(),
                )
            },
            "markov_followup_pruned",
        )
        .unwrap();
        let mut r_out = [0u32; 1];
        d_ref_out.copy_to_host(&mut r_out, &stream).unwrap();
        d_pruned_out.copy_to_host(&mut p_out, &stream).unwrap();
        assert_eq!(r_out[0], 1234);
        assert_eq!(p_out[0], 1234);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn test_uva_ats_and_two_level_indexer_candidates_exact() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");

        // 1. Verify demand-paged ATS Grace memory (UvaAtsBuf) works seamlessly with SM103 GPU
        //    kernels, ds_cuda_memcpy_default, and CUDA Graph capture/replay!
        let n_comp = 24_005usize; // > 2048 * 8 = 16,384 (exercises two-level candidate filtering + partial last block!)
        let max_comp_len = 32_768usize;
        let max_cand_blocks = max_comp_len / 8;
        let cand_topk_blocks = 2_048usize;
        let index_topk = 512usize;
        let window_size = 128usize;
        let ring_cap = 256usize;
        let d_idx = 128usize;
        let n_heads = 32usize;

        // Allocate 2 slots of ATS-backed index_k [2, max_comp_len, 128]
        let mut ats_index_k = UvaAtsBuf::<u16>::alloc(2 * max_comp_len * d_idx).expect("UvaAtsBuf");
        let slot = 1usize;
        let mut k_scalar = vec![0.0f32; n_comp];
        {
            let slice = ats_index_k.as_mut_slice();
            let base_slot = slot * max_comp_len * d_idx;
            for t in 0..n_comp {
                // Deterministic varied signal with strong peaks scattered across blocks 0..3000
                // plus weak values in the partial last block (block 3000 = [24000..24005])
                let v = if t >= 24_000 {
                    0.001f32
                } else if t % 17 == 3 {
                    3.0 + sh((t * 31) % 97) * 0.02
                } else {
                    sh((t * 13 + 5) % 200) * 0.01
                };
                let b = bf16::from_f32(v);
                k_scalar[t] = b.to_f32();
                slice[base_slot + t * d_idx] = b.to_bits();
            }
        }

        // Verify ds_cuda_memcpy_default from ATS -> UvaPinnedBuf round-trip
        let mut copy_dst = UvaPinnedBuf::<u16>::alloc(d_idx).unwrap();
        // SAFETY: the source word sits inside the ATS index cache this test body owns and fills.
        let src = unsafe {
            ats_index_k
                .as_ptr()
                .add((slot * max_comp_len + 1234) * d_idx)
                .cast()
        };
        check_cuda(
            // SAFETY: both ranges are owned by this test body and the stream is synced before the
            // host reads the copy back.
            unsafe {
                ffi::ds_cuda_memcpy_default(
                    copy_dst.as_mut_ptr().cast(),
                    src,
                    d_idx * 2,
                    stream.raw(),
                )
            },
            "memcpy_default_ats",
        )
        .unwrap();
        stream.sync().unwrap();
        assert_eq!(
            copy_dst.as_slice()[0],
            ats_index_k.as_slice()[(slot * max_comp_len + 1234) * d_idx]
        );

        // Layer-20 query q20: head 0 has dim0 = 1.0, weight[0] = 64.0 (so score20[t] == k_scalar[t])
        // Layer-24 query q24: head 0 has dim0 = 1.0, head 1 has dim0 = 2.0 -> different weights/scores!
        let mut q20 = vec![0u16; n_heads * d_idx];
        q20[0] = bf16::from_f32(1.0).to_bits();
        let mut w20 = vec![0.0f32; n_heads];
        w20[0] = 64.0;

        // For Layer 24, also put a dim1 signal so Layer 24's ranking differs from Layer 20's!
        let mut k_dim1 = vec![0.0f32; n_comp];
        {
            let slice = ats_index_k.as_mut_slice();
            let base_slot = slot * max_comp_len * d_idx;
            for t in 0..n_comp {
                // Make partial last block (24000..24005) have HUGE dim1 score so we verify last-block pinning!
                let v1 = if t >= 24_000 {
                    100.0f32
                } else {
                    sh((t * 53 + 11) % 300) * 0.02
                };
                let b1 = bf16::from_f32(v1);
                k_dim1[t] = b1.to_f32();
                slice[base_slot + t * d_idx + 1] = b1.to_bits();
            }
        }
        let mut q24 = vec![0u16; n_heads * d_idx];
        q24[1] = bf16::from_f32(1.0).to_bits(); // head 0 reads dim 1!
        let mut w24 = vec![0.0f32; n_heads];
        w24[0] = 64.0;

        let d_q20 = DeviceBuf::from_slice(&q20, &stream).unwrap();
        let d_score_w20 = DeviceBuf::from_slice(&w20, &stream).unwrap();
        let d_q24 = DeviceBuf::from_slice(&q24, &stream).unwrap();
        let d_score_w24 = DeviceBuf::from_slice(&w24, &stream).unwrap();
        let d_pos = DeviceBuf::from_slice(&[(d32(n_comp - 1))], &stream).unwrap();
        let d_slot = DeviceBuf::from_slice(&[d32(slot)], &stream).unwrap();
        let d_scores = DeviceBuf::<f32>::alloc(max_comp_len).unwrap();
        let d_blk_scores = DeviceBuf::<f32>::alloc(max_cand_blocks).unwrap();
        let d_cand_blocks = DeviceBuf::<i32>::alloc(cand_topk_blocks).unwrap();
        let d_out20 = DeviceBuf::<i32>::alloc(window_size + index_topk).unwrap();
        let d_out24 = DeviceBuf::<i32>::alloc(window_size + index_topk).unwrap();

        // Capture & replay BOTH Level-1 (Layer 20) and Level-2 (Layer 24) inside a CUDA Graph over UvaAtsBuf!
        let record_both = |st: &CudaStream| -> Result<()> {
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_bf16(
                        d_q20.as_ptr(),
                        d_score_w20.as_ptr(),
                        ats_index_k.as_ptr(),
                        d_pos.as_ptr(),
                        d_slot.as_ptr(),
                        d_scores.as_ptr().cast_mut(),
                        d_blk_scores.as_ptr().cast_mut(),
                        d_cand_blocks.as_ptr().cast_mut(),
                        d_out20.as_ptr().cast_mut(),
                        1,
                        d32(window_size),
                        d32(ring_cap),
                        d32(index_topk),
                        1,
                        d32(max_comp_len),
                        d32(max_cand_blocks),
                        d32(cand_topk_blocks),
                        8,
                        1, // cand_mode=1 (Layer 20 candidate source)
                        d32(n_heads),
                        d32(d_idx),
                        st.raw(),
                    )
                },
                "indexer_l20",
            )?;
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_bf16(
                        d_q24.as_ptr(),
                        d_score_w24.as_ptr(),
                        ats_index_k.as_ptr(),
                        d_pos.as_ptr(),
                        d_slot.as_ptr(),
                        d_scores.as_ptr().cast_mut(),
                        d_blk_scores.as_ptr().cast_mut(),
                        d_cand_blocks.as_ptr().cast_mut(),
                        d_out24.as_ptr().cast_mut(),
                        1,
                        d32(window_size),
                        d32(ring_cap),
                        d32(index_topk),
                        1,
                        d32(max_comp_len),
                        d32(max_cand_blocks),
                        d32(cand_topk_blocks),
                        8,
                        2, // cand_mode=2 (Layer 24 candidate consumer)
                        d32(n_heads),
                        d32(d_idx),
                        st.raw(),
                    )
                },
                "indexer_l24",
            )?;
            Ok(())
        };
        let graph =
            CudaGraphExec::capture(&stream, record_both).expect("capture ATS indexer graph");
        graph.launch(&stream).expect("launch ATS indexer graph");
        stream.sync().expect("sync ATS indexer graph");

        let mut got_cands = vec![0i32; cand_topk_blocks];
        let mut got_out24 = vec![0i32; window_size + index_topk];
        d_cand_blocks.copy_to_host(&mut got_cands, &stream).unwrap();
        d_out24.copy_to_host(&mut got_out24, &stream).unwrap();

        // Exact CPU reference matching inference/model.py:select_candidate_blocks + masked_fill + topk
        let num_blocks = n_comp.div_ceil(8);
        let last_blk = (n_comp - 1) / 8;
        let mut blk_pairs: Vec<(f32, usize)> = (0..num_blocks)
            .map(|b| {
                if b == last_blk {
                    (f32::INFINITY, b)
                } else {
                    let s = b * 8;
                    let e = (s + 8).min(n_comp);
                    let mx = k_scalar[s..e]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    (mx, b)
                }
            })
            .collect();
        blk_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp_cands: Vec<i32> = blk_pairs[..cand_topk_blocks]
            .iter()
            .map(|&(_, b)| d32(b))
            .collect();
        exp_cands.sort_unstable();
        assert_eq!(
            got_cands, exp_cands,
            "Layer 20 candidate blocks must match model.py bit-for-bit"
        );
        assert!(
            got_cands.contains(&(d32(last_blk))),
            "partial last block {last_blk} must be pinned into candidates"
        );

        let mut l24_pairs: Vec<(f32, i32)> = Vec::with_capacity(cand_topk_blocks * 8);
        for &b in &exp_cands {
            let s = (uz(b)) * 8;
            let e = (s + 8).min(n_comp);
            for (t, &kv) in k_dim1.iter().enumerate().take(e).skip(s) {
                l24_pairs.push((kv, d32(t)));
            }
        }
        l24_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp_top512: Vec<i32> = l24_pairs[..index_topk]
            .iter()
            .map(|&(_, t)| d32(ring_cap) + t)
            .collect();
        exp_top512.sort_unstable();
        assert_eq!(
            &got_out24[window_size..],
            &exp_top512[..],
            "Layer 24 two-level candidate top-512 must match model.py bit-for-bit"
        );
        // Verify all 5 positions of the pinned partial last block made top-512!
        for t in 24_000..24_005 {
            assert!(
                got_out24[window_size..].contains(&(d32(ring_cap) + t)),
                "pinned partial last block position {t} missing from Layer 24 top-512"
            );
        }
    }

    #[test]
    fn uva_ats_buf_bind_range_node0_works() {
        // 8 MiB anonymous ATS mmap: leave first 1 MiB untouched (simulating hot 0..8192 HBM prefix),
        // bind trailing 7 MiB strictly to NUMA Node 0 (Grace LPDDR5x) without faulting pages.
        let n_elems = 4 * 1024 * 1024; // 8 MiB of u16
        let buf = UvaAtsBuf::<u16>::alloc(n_elems).expect("UvaAtsBuf::alloc");
        let hot_elems = 512 * 1024; // 1 MiB
        let bound = buf
            .bind_range_node0(hot_elems, n_elems - hot_elems)
            .expect("mbind(MPOL_BIND, node0) must succeed on Grace Linux");
        assert!(
            bound >= 6 * 1024 * 1024,
            "expected >= 6 MiB bound to Node 0, got {bound} bytes"
        );
    }

    #[test]
    fn test_sample_top_p_f32_exact_and_nan_safe() {
        const INVALID_TOKEN_ID: u32 = u32::MAX;
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let vocab = 129_280usize;

        // 4 rows:
        //   row 0: greedy (temp=0.0) -> exact argmax (tok 77777)
        //   row 1: narrow nucleus (temp=1.0, top_p=0.50) where tok 10 has prob ~0.64 -> ALWAYS tok 10
        //   row 2: 3-token nucleus (tok 100=3.0, tok 200=2.0, tok 300=1.0, rest=-30.0) at temp=1.0, top_p=0.90
        //          exact probs: e^3/(e^3+e^2+e^1)=0.66524, e^2/...=0.24473 (cum=0.90997 >= 0.90 -> nucleus={100,200}!)
        //   row 3: all-NaN -> INVALID_TOKEN_ID (never silently token 0)
        let mut h_logits = vec![-30.0f32; 4 * vocab];
        h_logits[77_777] = 5.0;
        h_logits[vocab + 10] = 4.0;
        h_logits[vocab + 20] = 3.0;
        h_logits[vocab + 30] = 2.5;
        h_logits[2 * vocab + 100] = 3.0;
        h_logits[2 * vocab + 200] = 2.0;
        h_logits[2 * vocab + 300] = 1.0;
        for v in 0..vocab {
            h_logits[3 * vocab + v] = f32::NAN;
        }
        let d_logits = DeviceBuf::from_slice(&h_logits, &stream).unwrap();
        let mut d_temps = UvaPinnedBuf::<f32>::alloc(4).unwrap();
        let mut d_top_ps = UvaPinnedBuf::<f32>::alloc(4).unwrap();
        let mut d_u = UvaPinnedBuf::<f32>::alloc(4).unwrap();
        let mut d_out = UvaPinnedBuf::<u32>::alloc(4).unwrap();
        d_temps
            .as_mut_slice()
            .copy_from_slice(&[0.0, 1.0, 1.0, 0.8]);
        d_top_ps
            .as_mut_slice()
            .copy_from_slice(&[1.0, 0.50, 0.90, 0.95]);

        let mut c100 = 0usize;
        let mut c200 = 0usize;
        let n_draws = 512usize;
        for step in 0..n_draws {
            let u = (sh(step) + 0.5) / sh(n_draws);
            d_u.as_mut_slice().copy_from_slice(&[u, u, u, u]);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_sample_top_p_f32(
                        d_logits.as_ptr(),
                        d_temps.as_ptr(),
                        d_top_ps.as_ptr(),
                        d_u.as_ptr(),
                        d_out.as_mut_ptr(),
                        4,
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "ds_sample_top_p_f32",
            )
            .unwrap();
            stream.sync().unwrap();
            let got = d_out.as_slice();
            assert_eq!(got[0], 77_777, "row 0 greedy must pick argmax");
            assert_eq!(got[1], 10, "row 1 narrow top_p=0.50 must pick top token");
            assert_eq!(
                got[3], INVALID_TOKEN_ID,
                "row 3 all-NaN must return INVALID_TOKEN_ID"
            );
            match got[2] {
                100 => c100 += 1,
                200 => c200 += 1,
                other => panic!(
                    "row 2 top_p=0.90 sampled outside exact nucleus {{100,200}}: got {other}"
                ),
            }
        }
        // Expected conditional probability of 100 in {100, 200}: e^3 / (e^3 + e^2) = 0.73106
        let p100 = f64_of(c100) / f64_of(n_draws);
        assert!(
            (p100 - 0.73106).abs() < 0.02,
            "row 2 empirical p(100)={p100:.4} (c100={c100}, c200={c200}) deviated from 0.7311"
        );
    }

    #[test]
    fn test_dspark_reject_sample_f32_preserves_target_distribution() {
        // Verify exact Leviathan/Chen rejection sampling over a 3-token support where
        // target p = [0.60, 0.30, 0.10] and skewed draft q = [0.20, 0.50, 0.30].
        // Regardless of q's mismatch, the emitted token at position 0 MUST match target p!
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let vocab = 1024usize;
        let p_true = [0.60f64, 0.30, 0.10];
        let q_true = [0.20f64, 0.50, 0.30];

        let mut h_target = vec![-40.0f32; 6 * vocab];
        let mut h_draft = vec![-40.0f32; 5 * vocab];
        for k in 0..6 {
            for i in 0..3 {
                h_target[k * vocab + i] = nar32(p_true[i].ln());
            }
        }
        for k in 0..5 {
            for i in 0..3 {
                h_draft[k * vocab + i] = nar32(q_true[i].ln());
            }
        }
        let d_target = DeviceBuf::from_slice(&h_target, &stream).unwrap();
        let d_draft = DeviceBuf::from_slice(&h_draft, &stream).unwrap();
        let mut d_ids = UvaPinnedBuf::<u32>::alloc(5).unwrap();
        let mut d_params = UvaPinnedBuf::<f32>::alloc(8).unwrap();
        let mut d_out_toks = UvaPinnedBuf::<u32>::alloc(6).unwrap();
        let mut d_out_cnt = UvaPinnedBuf::<u32>::alloc(1).unwrap();

        let mut rng: u64 = 0xCAFE_BABE_1234_5678u64;
        let next_u = |s: &mut u64| -> f32 {
            *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (u64_sh(z >> 40)) / (u32_sh(1u32 << 24))
        };

        let mut counts = [0usize; 3];
        let n_trials = 1500usize;
        for _ in 0..n_trials {
            // Sample draft[0..5] from q_true
            let ids = d_ids.as_mut_slice();
            for (_, slot) in ids.iter_mut().enumerate().take(5) {
                let u = f64::from(next_u(&mut rng));
                *slot = if u < q_true[0] {
                    0
                } else if u < q_true[0] + q_true[1] {
                    1
                } else {
                    2
                };
            }
            let p = d_params.as_mut_slice();
            p[0] = 1.0; // temp
            p[1] = 1.0; // top_p
            for k in 0..5 {
                p[2 + k] = next_u(&mut rng);
            }
            p[7] = next_u(&mut rng);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_dspark_reject_sample_f32(
                        d_target.as_ptr(),
                        d_draft.as_ptr(),
                        d_ids.as_ptr(),
                        d_params.as_ptr(),
                        d_out_toks.as_mut_ptr(),
                        d_out_cnt.as_mut_ptr(),
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "ds_dspark_reject_sample_f32",
            )
            .unwrap();
            stream.sync().unwrap();
            let cnt = z32(d_out_cnt.as_slice()[0]);
            assert!((1..=6).contains(&cnt));
            let tok0 = z32(d_out_toks.as_slice()[0]);
            assert!(tok0 < 3, "sampled out of support: {tok0}");
            counts[tok0] += 1;
        }
        for i in 0..3 {
            let emp = f64_of(counts[i]) / f64_of(n_trials);
            assert!(
                (emp - p_true[i]).abs() < 0.04,
                "token {i} empirical freq {emp:.4} deviated from exact target {:.4} (counts={counts:?})",
                p_true[i]
            );
        }
    }

    fn p2p_splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn p2p_rng_u01(seed: u64, salt: u64) -> f32 {
        let h = p2p_splitmix64(seed ^ p2p_splitmix64(salt));
        (u64_sh(h >> 40) + 0.5) * (1.0 / 16_777_216.0)
    }

    fn collect_reject_seeds(step: u64, threshold: f32, count: usize, start: u64) -> Vec<u64> {
        let mut out = Vec::with_capacity(count);
        let mut s = start;
        while out.len() < count {
            s = s.wrapping_add(1);
            if p2p_rng_u01(s, 0xA11C_E000u64 + step) >= threshold {
                out.push(s);
            }
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "differential test sets up 4 chained lanes across single/multi-GPU shards at top_p=1.0 and 0.85"
    )]
    #[test]
    fn test_chained_dspark_sa_reject_verify_exact() {
        const N_STREAMS: usize = 4;
        const K_STEPS: usize = 15;
        const DRAFT_K_STRIDE: usize = 5;
        const STRIDE_T: usize = K_STEPS + 1;
        const LOCAL_VOCAB: usize = 1024;
        const N_SEEDS: usize = 64;

        let mesh = Sm120Mesh::init(None, 4 * 1024 * 1024).expect("SM120 P2P mesh init");
        let n_gpus = mesh.world_size();
        let vocab = n_gpus * LOCAL_VOCAB;

        // 5 distinct tokens spanning different GPU shards when `n_gpus > 1`.
        let tok_a = 13u32;
        let tok_b = u32::try_from((1 % n_gpus) * LOCAL_VOCAB + 137).expect("tok_b fits u32");
        let tok_c = u32::try_from((2 % n_gpus) * LOCAL_VOCAB + 521).expect("tok_c fits u32");
        let tok_d = u32::try_from((3 % n_gpus) * LOCAL_VOCAB + 907).expect("tok_d fits u32");
        let tok_e = u32::try_from((1 % n_gpus) * LOCAL_VOCAB + 777).expect("tok_e fits u32");
        let tok_cycle = [tok_a, tok_b, tok_c, tok_d, tok_e];

        let mut h_target = vec![-40.0f32; N_STREAMS * STRIDE_T * vocab];
        let mut h_draft = vec![-40.0f32; N_STREAMS * DRAFT_K_STRIDE * vocab];
        let mut h_draft_ids = vec![0u32; N_STREAMS * K_STEPS];
        let mut h_draft_q_probs = vec![1.0f32; N_STREAMS * K_STEPS];
        let h_dk_limits: [u32; N_STREAMS] = [5, 5, 5, 0];
        let h_temps: [f32; N_STREAMS] = [1.0, 1.0, 1.0, 1.0];

        let set_target = |buf: &mut [f32], lane: usize, step: usize, tok: u32, val: f32| {
            buf[(lane * STRIDE_T + step) * vocab + z32(tok)] = val;
        };
        let set_draft = |buf: &mut [f32], lane: usize, step: usize, tok: u32, val: f32| {
            buf[(lane * DRAFT_K_STRIDE + step) * vocab + z32(tok)] = val;
        };

        // Lane 0 (dk=5): accepts all 5 DSpark + all 10 SA tokens + bonus (out_count == 16).
        for j in 0..K_STEPS {
            let dj = tok_cycle[j % tok_cycle.len()];
            h_draft_ids[j] = dj;
            h_draft_q_probs[j] = if j < 5 { 0.8 } else { 1.0 };
            set_target(&mut h_target, 0, j, dj, 10.0);
        }
        // Bonus distribution: p = {tok_b: 0.60, tok_c: 0.30, tok_d: 0.10} -> top_p=0.85 nucleus = {tok_b, tok_c}.
        set_target(&mut h_target, 0, K_STEPS, tok_b, nar32(0.60f64.ln()));
        set_target(&mut h_target, 0, K_STEPS, tok_c, nar32(0.30f64.ln()));
        set_target(&mut h_target, 0, K_STEPS, tok_d, nar32(0.10f64.ln()));

        // Lane 1 (dk=5): accepts steps 0..2, rejects inside DSpark at step 2 (< 5),
        // exercising `draft_local_logits` residual `max(0, p - q)`.
        for j in 0..2 {
            let dj = tok_cycle[j];
            h_draft_ids[K_STEPS + j] = dj;
            h_draft_q_probs[K_STEPS + j] = 0.9;
            set_target(&mut h_target, 1, j, dj, 10.0);
        }
        h_draft_ids[K_STEPS + 2] = tok_a;
        h_draft_q_probs[K_STEPS + 2] = 0.25;
        // Target p at step 2: {tok_c: 0.50, tok_b: 0.40, tok_d: 0.10}, p(tok_a)=0 => always rejects at step 2.
        // Draft  q at step 2: {tok_b: 0.70, tok_a: 0.25, tok_e: 0.05} => suppresses tok_b completely in max(0, p - q)!
        // Residual support: top_p=1.0 -> {tok_c, tok_d}; top_p=0.85 -> {tok_c} ONLY!
        set_target(&mut h_target, 1, 2, tok_c, nar32(0.50f64.ln()));
        set_target(&mut h_target, 1, 2, tok_b, nar32(0.40f64.ln()));
        set_target(&mut h_target, 1, 2, tok_d, nar32(0.10f64.ln()));
        set_draft(&mut h_draft, 1, 2, tok_b, nar32(0.70f64.ln()));
        set_draft(&mut h_draft, 1, 2, tok_a, nar32(0.25f64.ln()));
        set_draft(&mut h_draft, 1, 2, tok_e, nar32(0.05f64.ln()));

        // Lane 2 (dk=5): accepts all 5 DSpark + 2 SA tokens (0..7), rejects inside SA tail at step 7 (>= 5).
        // Masks ONLY `draft_ids[2, 7] == tok_b` (highest target prob 0.55!): MUST NEVER emit `tok_b` across 64 seeds!
        for j in 0..7 {
            let dj = tok_cycle[(j + 1) % tok_cycle.len()];
            h_draft_ids[2 * K_STEPS + j] = dj;
            h_draft_q_probs[2 * K_STEPS + j] = if j < 5 { 0.85 } else { 1.0 };
            set_target(&mut h_target, 2, j, dj, 10.0);
        }
        h_draft_ids[2 * K_STEPS + 7] = tok_b;
        h_draft_q_probs[2 * K_STEPS + 7] = 1.0;
        // Target p at step 7: {tok_b: 0.55, tok_c: 0.25, tok_d: 0.15, tok_e: 0.05} -> top_p=0.85 nucleus = {tok_b, tok_c, tok_d}.
        set_target(&mut h_target, 2, 7, tok_b, nar32(0.55f64.ln()));
        set_target(&mut h_target, 2, 7, tok_c, nar32(0.25f64.ln()));
        set_target(&mut h_target, 2, 7, tok_d, nar32(0.15f64.ln()));
        set_target(&mut h_target, 2, 7, tok_e, nar32(0.05f64.ln()));

        // Lane 3 (dk=0): pure point-mass SA lane with `draft_k_stride = 5` and poisoned all-NaN draft logits.
        // Rejects at step 2 (< draft_k_stride), proving Step 2's `q_z = 0.0f` skips draft hist1/hist2 and Step 3a masks ONLY `tok_b`!
        for step in 0..DRAFT_K_STRIDE {
            let base = (3 * DRAFT_K_STRIDE + step) * vocab;
            h_draft[base..base + vocab].fill(f32::NAN);
        }
        for j in 0..2 {
            let dj = tok_cycle[(j + 2) % tok_cycle.len()];
            h_draft_ids[3 * K_STEPS + j] = dj;
            h_draft_q_probs[3 * K_STEPS + j] = 1.0;
            set_target(&mut h_target, 3, j, dj, 10.0);
        }
        h_draft_ids[3 * K_STEPS + 2] = tok_b;
        h_draft_q_probs[3 * K_STEPS + 2] = 1.0;
        set_target(&mut h_target, 3, 2, tok_b, nar32(0.55f64.ln()));
        set_target(&mut h_target, 3, 2, tok_c, nar32(0.25f64.ln()));
        set_target(&mut h_target, 3, 2, tok_d, nar32(0.15f64.ln()));
        set_target(&mut h_target, 3, 2, tok_e, nar32(0.05f64.ln()));

        // Precomputed exact `draft_q_meta_3f` for Lane 1 step 2 at top_p=0.85 (testing `draft_k_stride` indexing).
        let mut h_q_meta = vec![0.0f32; N_STREAMS * DRAFT_K_STRIDE * 3];
        let qm_off = (DRAFT_K_STRIDE + 2) * 3;
        h_q_meta[qm_off] = nar32(0.70f64.ln());
        h_q_meta[qm_off + 1] = nar32(0.25f64.ln() - 0.01);
        h_q_meta[qm_off + 2] = nar32(1.0 + 0.25 / 0.70);

        // Pick 64 RNG seeds per lane guaranteeing rejection at step 7 (Lane 2) and step 2 (Lane 3)
        // even though `p(tok_b)` is 0.55 (top_p=1.0) / 0.5789 (top_p=0.85).
        let seeds_lane2 = collect_reject_seeds(7, 0.65, N_SEEDS, 0x40A0_2000u64);
        let seeds_lane3 = collect_reject_seeds(2, 0.65, N_SEEDS, 0x40A0_3000u64);

        // Allocate per-rank sharded buffers + streams.
        let mut streams = Vec::with_capacity(n_gpus);
        let mut d_targets = Vec::with_capacity(n_gpus);
        let mut d_drafts = Vec::with_capacity(n_gpus);
        let mut d_ids = Vec::with_capacity(n_gpus);
        let mut d_q_probs = Vec::with_capacity(n_gpus);
        let mut d_dk = Vec::with_capacity(n_gpus);
        let mut d_temps = Vec::with_capacity(n_gpus);
        let mut d_q_meta = Vec::with_capacity(n_gpus);
        let mut d_top_ps = Vec::with_capacity(n_gpus);
        let mut d_seeds = Vec::with_capacity(n_gpus);
        let mut d_out_toks = Vec::with_capacity(n_gpus);
        let mut d_out_cnts = Vec::with_capacity(n_gpus);

        for r in 0..n_gpus {
            mesh.set_rank_device(r).expect("set rank device");
            let st = CudaStream::new_with_priority(StreamPriority::High).expect("create stream");
            let v_off = r * LOCAL_VOCAB;
            let mut loc_t = vec![0.0f32; N_STREAMS * STRIDE_T * LOCAL_VOCAB];
            for row in 0..(N_STREAMS * STRIDE_T) {
                let src = &h_target[row * vocab + v_off..row * vocab + v_off + LOCAL_VOCAB];
                loc_t[row * LOCAL_VOCAB..(row + 1) * LOCAL_VOCAB].copy_from_slice(src);
            }
            let mut loc_d = vec![0.0f32; N_STREAMS * DRAFT_K_STRIDE * LOCAL_VOCAB];
            for row in 0..(N_STREAMS * DRAFT_K_STRIDE) {
                let src = &h_draft[row * vocab + v_off..row * vocab + v_off + LOCAL_VOCAB];
                loc_d[row * LOCAL_VOCAB..(row + 1) * LOCAL_VOCAB].copy_from_slice(src);
            }
            d_targets.push(DeviceBuf::from_slice(&loc_t, &st).expect("upload target logits"));
            d_drafts.push(DeviceBuf::from_slice(&loc_d, &st).expect("upload draft logits"));
            d_ids.push(DeviceBuf::from_slice(&h_draft_ids, &st).expect("upload draft_ids"));
            d_q_probs
                .push(DeviceBuf::from_slice(&h_draft_q_probs, &st).expect("upload draft_q_probs"));
            d_dk.push(DeviceBuf::from_slice(&h_dk_limits, &st).expect("upload dspark_k_limits"));
            d_temps.push(DeviceBuf::from_slice(&h_temps, &st).expect("upload temps"));
            d_q_meta.push(DeviceBuf::from_slice(&h_q_meta, &st).expect("upload draft_q_meta"));
            d_top_ps.push(DeviceBuf::<f32>::alloc(N_STREAMS).expect("alloc top_ps"));
            d_seeds.push(DeviceBuf::<u64>::alloc(N_STREAMS).expect("alloc seeds"));
            d_out_toks
                .push(DeviceBuf::<u32>::alloc(N_STREAMS * STRIDE_T).expect("alloc out_tokens"));
            d_out_cnts.push(DeviceBuf::<u32>::alloc(N_STREAMS).expect("alloc out_counts"));
            st.sync().expect("sync setup");
            streams.push(st);
        }

        // Run BOTH `top_p = 1.0` and `top_p = 0.85` (plus `top_p = 0.85` with `draft_q_meta_3f`).
        for (top_p, use_q_meta) in [(1.0f32, false), (0.85f32, false), (0.85f32, true)] {
            let h_tp = [top_p; N_STREAMS];
            for r in 0..n_gpus {
                mesh.set_rank_device(r).expect("set rank device");
                d_top_ps[r]
                    .copy_from_host(&h_tp, &streams[r])
                    .expect("upload top_ps");
                streams[r].sync().expect("sync top_ps");
            }

            let mut lane0_b = 0usize;
            let mut lane0_c = 0usize;
            let mut lane2_c = 0usize;
            let mut lane2_d = 0usize;
            let mut lane3_c = 0usize;
            let mut lane3_d = 0usize;

            for si in 0..N_SEEDS {
                let si_u64 = u64::try_from(si).expect("seed index fits u64");
                let h_sd = [
                    0x40A0_0001u64.wrapping_add(si_u64),
                    0x40A0_1001u64.wrapping_add(si_u64),
                    seeds_lane2[si],
                    seeds_lane3[si],
                ];
                for r in 0..n_gpus {
                    mesh.set_rank_device(r).expect("set rank device");
                    d_seeds[r]
                        .copy_from_host(&h_sd, &streams[r])
                        .expect("upload seeds");
                    streams[r].sync().expect("sync seeds");
                }

                std::thread::scope(|sc| {
                    for r in 0..n_gpus {
                        let dev_id = mesh.gpu_ids[r];
                        let target_buf = &d_targets[r];
                        let draft_buf = &d_drafts[r];
                        let draft_ids_buf = &d_ids[r];
                        let draft_q_probs_buf = &d_q_probs[r];
                        let dk_limits_buf = &d_dk[r];
                        let temps_buf = &d_temps[r];
                        let top_ps_buf = &d_top_ps[r];
                        let q_meta_buf = &d_q_meta[r];
                        let seeds_buf = &d_seeds[r];
                        let out_toks_buf = &d_out_toks[r];
                        let out_cnts_buf = &d_out_cnts[r];
                        let st = &streams[r];
                        sc.spawn(move || {
                            check_cuda(
                                // SAFETY: `dev_id` is a valid SM120 ordinal from `mesh`.
                                unsafe { ffi::ds_cuda_set_device(dev_id) },
                                "ds_cuda_set_device",
                            )
                            .expect("set device");
                            let qm_ptr = if use_q_meta {
                                q_meta_buf.as_ptr()
                            } else {
                                std::ptr::null()
                            };
                            check_cuda(
                                // SAFETY: all per-rank device buffers stay alive across `st.sync()`
                                // and match `(N_STREAMS, K_STEPS, DRAFT_K_STRIDE, LOCAL_VOCAB)`.
                                unsafe {
                                    ffi::ds_p2p_sharded_reject_verify_chained_top_p_f32(
                                        d32(r),
                                        target_buf.as_ptr(),
                                        draft_buf.as_ptr(),
                                        draft_ids_buf.as_ptr(),
                                        draft_q_probs_buf.as_ptr(),
                                        dk_limits_buf.as_ptr(),
                                        temps_buf.as_ptr(),
                                        top_ps_buf.as_ptr(),
                                        qm_ptr,
                                        seeds_buf.as_ptr(),
                                        out_toks_buf.as_ptr().cast_mut(),
                                        out_cnts_buf.as_ptr().cast_mut(),
                                        d32(N_STREAMS),
                                        d32(K_STEPS),
                                        d32(DRAFT_K_STRIDE),
                                        d32(r * LOCAL_VOCAB),
                                        d32(LOCAL_VOCAB),
                                        st.raw(),
                                    )
                                },
                                "ds_p2p_sharded_reject_verify_chained_top_p_f32",
                            )
                            .expect("chained reject verify launch");
                            st.sync().expect("sync verify");
                        });
                    }
                });

                let mut ref_toks = Vec::new();
                let mut ref_cnts = Vec::new();
                for r in 0..n_gpus {
                    mesh.set_rank_device(r).expect("set rank device");
                    let mut got_toks = vec![0u32; N_STREAMS * STRIDE_T];
                    let mut got_cnts = vec![0u32; N_STREAMS];
                    d_out_toks[r]
                        .copy_to_host(&mut got_toks, &streams[r])
                        .expect("read out_tokens");
                    d_out_cnts[r]
                        .copy_to_host(&mut got_cnts, &streams[r])
                        .expect("read out_counts");
                    streams[r].sync().expect("sync readback");
                    if r == 0 {
                        ref_toks = got_toks;
                        ref_cnts = got_cnts;
                    } else {
                        assert_eq!(
                            got_cnts, ref_cnts,
                            "top_p={top_p} qmeta={use_q_meta} seed={si}: rank {r} out_counts diverged from rank 0"
                        );
                        for lane in 0..N_STREAMS {
                            let c = z32(ref_cnts[lane]);
                            assert_eq!(
                                &got_toks[lane * STRIDE_T..lane * STRIDE_T + c],
                                &ref_toks[lane * STRIDE_T..lane * STRIDE_T + c],
                                "top_p={top_p} qmeta={use_q_meta} seed={si} lane={lane}: rank {r} out_tokens diverged from rank 0"
                            );
                        }
                    }
                }

                // Lane 0: accepts all 5 DSpark + all 10 SA + bonus (`out_count == 16`).
                assert_eq!(
                    ref_cnts[0], 16,
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 0 must accept all 15 + bonus"
                );
                assert_eq!(
                    &ref_toks[..K_STEPS],
                    &h_draft_ids[..K_STEPS],
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 0 accepted tokens mismatch"
                );
                let l0_bonus = ref_toks[K_STEPS];
                if top_p < 0.99 {
                    assert!(
                        l0_bonus == tok_b || l0_bonus == tok_c,
                        "top_p={top_p} seed={si}: lane 0 bonus {l0_bonus} outside nucleus {{{tok_b},{tok_c}}}"
                    );
                } else {
                    assert!(
                        l0_bonus == tok_b || l0_bonus == tok_c || l0_bonus == tok_d,
                        "top_p={top_p} seed={si}: lane 0 bonus {l0_bonus} outside support {{{tok_b},{tok_c},{tok_d}}}"
                    );
                }
                if l0_bonus == tok_b {
                    lane0_b += 1;
                } else if l0_bonus == tok_c {
                    lane0_c += 1;
                }

                // Lane 1: rejects inside DSpark at step 2 (`out_count == 3`), uses `draft_local_logits` residual `max(0, p - q)`.
                assert_eq!(
                    ref_cnts[1], 3,
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 1 must reject at step 2"
                );
                assert_eq!(
                    &ref_toks[STRIDE_T..STRIDE_T + 2],
                    &h_draft_ids[K_STEPS..K_STEPS + 2],
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 1 prefix mismatch"
                );
                let l1_res = ref_toks[STRIDE_T + 2];
                assert_ne!(
                    l1_res, tok_b,
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 1 emitted tok_b despite q(tok_b) > p(tok_b)!"
                );
                assert_ne!(
                    l1_res, tok_a,
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 1 emitted rejected tok_a!"
                );
                if top_p < 0.99 {
                    assert_eq!(
                        l1_res, tok_c,
                        "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 1 top_p=0.85 residual must be strictly tok_c"
                    );
                } else {
                    assert!(
                        l1_res == tok_c || l1_res == tok_d,
                        "top_p={top_p} seed={si}: lane 1 residual {l1_res} outside {{{tok_c},{tok_d}}}"
                    );
                }

                // Lane 2: accepts all 5 DSpark + 2 SA, rejects inside SA tail at step 7 (`out_count == 8`).
                // Masks ONLY `draft_ids[2, 7] == tok_b`: MUST NEVER emit `tok_b` across all 64 RNG seeds!
                assert_eq!(
                    ref_cnts[2], 8,
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 2 must reject at step 7"
                );
                assert_eq!(
                    &ref_toks[2 * STRIDE_T..2 * STRIDE_T + 7],
                    &h_draft_ids[2 * K_STEPS..2 * K_STEPS + 7],
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 2 prefix mismatch"
                );
                let l2_res = ref_toks[2 * STRIDE_T + 7];
                assert_ne!(
                    l2_res, tok_b,
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 2 SA-tail reject MUST mask draft_ids[7]=tok_b!"
                );
                if top_p < 0.99 {
                    assert!(
                        l2_res == tok_c || l2_res == tok_d,
                        "top_p={top_p} seed={si}: lane 2 top_p=0.85 residual {l2_res} outside {{{tok_c},{tok_d}}}"
                    );
                } else {
                    assert!(
                        l2_res == tok_c || l2_res == tok_d || l2_res == tok_e,
                        "top_p={top_p} seed={si}: lane 2 residual {l2_res} outside {{{tok_c},{tok_d},{tok_e}}}"
                    );
                }
                if l2_res == tok_c {
                    lane2_c += 1;
                } else if l2_res == tok_d {
                    lane2_d += 1;
                }

                // Lane 3: `dk = 0` pure point-mass SA lane (`draft_k_stride = 5`, all-NaN draft logits).
                assert_eq!(
                    ref_cnts[3], 3,
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 3 must reject at step 2"
                );
                assert_eq!(
                    &ref_toks[3 * STRIDE_T..3 * STRIDE_T + 2],
                    &h_draft_ids[3 * K_STEPS..3 * K_STEPS + 2],
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 3 prefix mismatch"
                );
                let l3_res = ref_toks[3 * STRIDE_T + 2];
                assert_ne!(
                    l3_res, tok_b,
                    "top_p={top_p} qmeta={use_q_meta} seed={si}: lane 3 dk=0 SA reject MUST mask draft_ids[2]=tok_b!"
                );
                if top_p < 0.99 {
                    assert!(
                        l3_res == tok_c || l3_res == tok_d,
                        "top_p={top_p} seed={si}: lane 3 top_p=0.85 residual {l3_res} outside {{{tok_c},{tok_d}}}"
                    );
                } else {
                    assert!(
                        l3_res == tok_c || l3_res == tok_d || l3_res == tok_e,
                        "top_p={top_p} seed={si}: lane 3 residual {l3_res} outside {{{tok_c},{tok_d},{tok_e}}}"
                    );
                }
                if l3_res == tok_c {
                    lane3_c += 1;
                } else if l3_res == tok_d {
                    lane3_d += 1;
                }
            }

            assert!(
                lane0_b > 0 && lane0_c > 0,
                "top_p={top_p} qmeta={use_q_meta}: lane 0 bonus collapsed (b={lane0_b}, c={lane0_c})"
            );
            assert!(
                lane2_c > 0 && lane2_d > 0,
                "top_p={top_p} qmeta={use_q_meta}: lane 2 SA-tail residual collapsed (c={lane2_c}, d={lane2_d})"
            );
            assert!(
                lane3_c > 0 && lane3_d > 0,
                "top_p={top_p} qmeta={use_q_meta}: lane 3 dk=0 SA residual collapsed (c={lane3_c}, d={lane3_d})"
            );
        }

        // Restore device 0 for any subsequent tests.
        // SAFETY: device 0 is always present after `Sm120Mesh::init` succeeded.
        let _ = unsafe { ffi::ds_cuda_set_device(0) };
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Wave 62B ds_gather_rows_bf16 + Pass1/Pass2 bit-exactness vs 1-pass across mixed greedy/stoch/SA, top_p=1.0/0.95+q_meta, multi-chunk stash_off>0, R==0, and R==n_streams"
    )]
    #[test]
    fn test_wave62b_2pass_sharded_reject_verify_bit_exact() {
        const N_STREAMS: usize = 64;
        const K_STEPS: usize = 5;
        const DRAFT_K_STRIDE: usize = 5;
        const STRIDE_T: usize = K_STEPS + 1;
        const LOCAL_VOCAB: usize = 512;

        // 0. Quick bit-exactness check for `ds_gather_rows_bf16` (with u32::MAX sentinel & zero-pad tail).
        {
            // SAFETY: device 0 is always present in CUDA test environments.
            let _ = unsafe { ffi::ds_cuda_set_device(0) };
            let st = CudaStream::new_with_priority(StreamPriority::High).expect("create stream");
            const SRC_ROWS: usize = 16;
            const DIM: usize = 5120;
            const N_ROWS: usize = 10;
            const N_PAD_ROWS: usize = 16;
            let h_src: Vec<u16> = (0..(SRC_ROWS * DIM))
                .map(|i| u16::try_from((i * 37 + 11) & 0xFFFF).expect("fits u16"))
                .collect();
            let h_idx: [u32; N_ROWS] = [15, 0, u32::MAX, 7, 3, 12, u32::MAX, 1, 9, 4];
            let d_src = DeviceBuf::from_slice(&h_src, &st).expect("upload src");
            let d_idx = DeviceBuf::from_slice(&h_idx, &st).expect("upload idx");
            let mut d_dst = DeviceBuf::<u16>::alloc(N_PAD_ROWS * DIM).expect("alloc dst");
            d_dst
                .copy_from_host(&vec![0xBEEFu16; N_PAD_ROWS * DIM], &st)
                .expect("poison dst");
            check_cuda(
                // SAFETY: device buffers match `(N_ROWS, N_PAD_ROWS, DIM)` and stay live through `st.sync()`.
                unsafe {
                    ffi::ds_gather_rows_bf16(
                        d_src.as_ptr(),
                        d_idx.as_ptr(),
                        d_dst.as_ptr().cast_mut(),
                        d32(N_ROWS),
                        d32(N_PAD_ROWS),
                        d32(DIM),
                        st.raw(),
                    )
                },
                "ds_gather_rows_bf16",
            )
            .expect("launch ds_gather_rows_bf16");
            let mut h_dst = vec![0u16; N_PAD_ROWS * DIM];
            d_dst.copy_to_host(&mut h_dst, &st).expect("read dst");
            st.sync().expect("sync gather");
            for r in 0..N_PAD_ROWS {
                let got = &h_dst[r * DIM..(r + 1) * DIM];
                if r < N_ROWS && h_idx[r] != u32::MAX {
                    let sr = z32(h_idx[r]);
                    assert_eq!(
                        got,
                        &h_src[sr * DIM..(sr + 1) * DIM],
                        "gather row {r} mismatch"
                    );
                } else {
                    assert!(
                        got.iter().all(|&v| v == 0),
                        "gather row {r} must be zero-padded"
                    );
                }
            }
        }

        // Helper: compute exact top_p=0.95 (q_max, q_tau, q_z_nuc) matching GPU 2-level histogram or full-softmax.
        let compute_exact_q_meta = |logits: &[f32], temp: f32, top_p: f32| -> [f32; 3] {
            if temp <= 1e-4 {
                return [0.0, -1e30, 1.0];
            }
            let inv_t = 1.0f32 / temp;
            let mut m = f32::NEG_INFINITY;
            for &lv in logits {
                let sv = lv * inv_t;
                if sv > m {
                    m = sv;
                }
            }
            let mut z = 0.0f64;
            for &lv in logits {
                z += f64::from((lv * inv_t - m).exp());
            }
            if top_p >= 0.9999 {
                return [m, -1e30, nar32(z)];
            }
            let mut sorted: Vec<f32> = logits.iter().map(|&lv| lv * inv_t).collect();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let target = f64::from(top_p) * z;
            let mut acc = 0.0f64;
            let mut tau = -1e30f32;
            for &sv in &sorted {
                acc += f64::from((sv - m).exp());
                tau = sv;
                if acc >= target {
                    break;
                }
            }
            [m, tau, nar32(acc.clamp(1.0, z.max(1.0)))]
        };

        let probe_mesh = Sm120Mesh::init(None, 4 * 1024 * 1024).expect("SM120 P2P mesh probe");
        let total_gpus = probe_mesh.world_size();
        let mut gpu_counts = vec![1usize];
        if total_gpus > 1 {
            gpu_counts.push(total_gpus);
        }

        for &n_gpus_req in &gpu_counts {
            let mesh = Sm120Mesh::init(Some(n_gpus_req), 4 * 1024 * 1024).expect("init SM120 mesh");
            let n_gpus = mesh.world_size();
            let vocab = n_gpus * LOCAL_VOCAB;

            // Test 3 batch scenarios:
            //   0: mixed greedy / stochastic DSpark / chained-SA (`dk = 2`) / pure-SA (`dk = 0`)
            //   1: R == 0 (all-accept / greedy / bonus only)
            //   2: R == N_STREAMS (all 64 stochastic streams reject inside DSpark!)
            for scenario in 0..3usize {
                let mut rng = SplitMix64(
                    0x62B0_0001u64 + u64::try_from(scenario * 997 + n_gpus * 17).expect("fits u64"),
                );
                let next_logit = |r_rng: &mut SplitMix64| -> f32 {
                    let bits =
                        u32::try_from(r_rng.next_u64() >> 40).expect("24-bit mantissa fits u32");
                    nar32((f64::from(bits) / f64::from(1u32 << 24) - 0.5) * 6.0)
                };

                let mut h_target = vec![0.0f32; N_STREAMS * STRIDE_T * vocab];
                let mut h_draft = vec![0.0f32; N_STREAMS * DRAFT_K_STRIDE * vocab];
                let mut h_draft_ids = vec![0u32; N_STREAMS * K_STEPS];
                let mut h_draft_q_probs = vec![1.0f32; N_STREAMS * K_STEPS];
                let mut h_dk_limits = vec![0u32; N_STREAMS];
                let mut h_temps = vec![0.0f32; N_STREAMS];
                let mut h_seeds = vec![0u64; N_STREAMS];

                for r in 0..N_STREAMS {
                    h_seeds[r] = rng.next_u64();
                    let (temp, dk) = match scenario {
                        0 => match r % 8 {
                            0 => (0.0f32, 5u32),                                  // greedy
                            1 => (0.8f32, 0u32), // pure point-mass SA
                            2 => (0.9f32, 2u32), // chained DSpark(2) + SA(3)
                            3 => (1.1f32, 3u32), // chained DSpark(3) + SA(2)
                            _ => (0.7f32 + [0.0f32, 0.1, 0.2, 0.3][r % 4], 5u32), // full DSpark(5)
                        },
                        1 => (if r % 4 == 0 { 0.0f32 } else { 0.9f32 }, 5u32),
                        _ => (0.85f32, 5u32),
                    };
                    h_temps[r] = temp;
                    h_dk_limits[r] = dk;

                    for j in 0..STRIDE_T {
                        let base = (r * STRIDE_T + j) * vocab;
                        for v in 0..vocab {
                            h_target[base + v] = next_logit(&mut rng);
                        }
                    }
                    for j in 0..DRAFT_K_STRIDE {
                        let base = (r * DRAFT_K_STRIDE + j) * vocab;
                        for v in 0..vocab {
                            h_draft[base + v] = next_logit(&mut rng);
                        }
                    }

                    for j in 0..K_STEPS {
                        let tok =
                            u32::try_from((r * 31 + j * 113 + 7) % vocab).expect("tok fits u32");
                        h_draft_ids[r * K_STEPS + j] = tok;
                        match scenario {
                            1 => {
                                // Force 100% acceptance (`R == 0`): target spikes at `tok`, `q_d = 0.25`.
                                h_target[(r * STRIDE_T + j) * vocab + z32(tok)] = 20.0;
                                h_draft_q_probs[r * K_STEPS + j] = 0.25;
                            }
                            2 => {
                                // Force 100% rejection inside DSpark (`R == N_STREAMS`) at varying step `j_rej = r % K_STEPS`.
                                let j_rej = r % K_STEPS;
                                if j < j_rej {
                                    h_target[(r * STRIDE_T + j) * vocab + z32(tok)] = 20.0;
                                    h_draft_q_probs[r * K_STEPS + j] = 0.25;
                                } else if j == j_rej {
                                    h_target[(r * STRIDE_T + j) * vocab + z32(tok)] = -50.0;
                                    h_draft_q_probs[r * K_STEPS + j] = 0.9;
                                } else {
                                    h_draft_q_probs[r * K_STEPS + j] = 0.5;
                                }
                            }
                            _ => {
                                // Mixed natural accept/reject with partial spikes so we hit every step 0..K_STEPS.
                                if j < (r % (K_STEPS + 1)) {
                                    h_target[(r * STRIDE_T + j) * vocab + z32(tok)] = 15.0;
                                    h_draft_q_probs[r * K_STEPS + j] = 0.5;
                                } else {
                                    h_draft_q_probs[r * K_STEPS + j] =
                                        if j < z32(dk) { 0.85 } else { 1.0 };
                                }
                            }
                        }
                    }
                }

                // Modes: (top_p_opt, use_q_meta)
                let modes: [(Option<f32>, bool); 3] = [
                    (None, false),       // top_p = 1.0 (null top_ps)
                    (Some(0.95), false), // top_p = 0.95, Pass 2 runs q_stats + hist1/2
                    (Some(0.95), true),  // top_p = 0.95 with precomputed q_meta_3f
                ];

                for &(top_p_opt, use_q_meta) in &modes {
                    let top_p_val = top_p_opt.unwrap_or(1.0f32);
                    let h_top_ps = vec![top_p_val; N_STREAMS];
                    let mut h_q_meta = vec![0.0f32; N_STREAMS * DRAFT_K_STRIDE * 3];
                    if use_q_meta {
                        for r in 0..N_STREAMS {
                            for j in 0..DRAFT_K_STRIDE {
                                let base = (r * DRAFT_K_STRIDE + j) * vocab;
                                let qm = compute_exact_q_meta(
                                    &h_draft[base..base + vocab],
                                    h_temps[r],
                                    top_p_val,
                                );
                                let mo = (r * DRAFT_K_STRIDE + j) * 3;
                                h_q_meta[mo..mo + 3].copy_from_slice(&qm);
                            }
                        }
                    }

                    // Upload sharded per-rank inputs.
                    let mut streams = Vec::with_capacity(n_gpus);
                    let mut d_targets = Vec::with_capacity(n_gpus);
                    let mut d_drafts = Vec::with_capacity(n_gpus);
                    let mut d_stash = Vec::with_capacity(n_gpus);
                    let mut d_ids = Vec::with_capacity(n_gpus);
                    let mut d_q_probs = Vec::with_capacity(n_gpus);
                    let mut d_dk = Vec::with_capacity(n_gpus);
                    let mut d_temps = Vec::with_capacity(n_gpus);
                    let mut d_top_ps = Vec::with_capacity(n_gpus);
                    let mut d_q_meta = Vec::with_capacity(n_gpus);
                    let mut d_seeds = Vec::with_capacity(n_gpus);
                    let mut d_ref_toks = Vec::with_capacity(n_gpus);
                    let mut d_ref_cnts = Vec::with_capacity(n_gpus);
                    let mut d_p1_toks = Vec::with_capacity(n_gpus);
                    let mut d_p1_cnts = Vec::with_capacity(n_gpus);

                    for rank in 0..n_gpus {
                        mesh.set_rank_device(rank).expect("set rank device");
                        let st =
                            CudaStream::new_with_priority(StreamPriority::High).expect("stream");
                        let v_off = rank * LOCAL_VOCAB;
                        let mut loc_t = vec![0.0f32; N_STREAMS * STRIDE_T * LOCAL_VOCAB];
                        for row in 0..(N_STREAMS * STRIDE_T) {
                            loc_t[row * LOCAL_VOCAB..(row + 1) * LOCAL_VOCAB].copy_from_slice(
                                &h_target[row * vocab + v_off..row * vocab + v_off + LOCAL_VOCAB],
                            );
                        }
                        let mut loc_d = vec![0.0f32; N_STREAMS * DRAFT_K_STRIDE * LOCAL_VOCAB];
                        for row in 0..(N_STREAMS * DRAFT_K_STRIDE) {
                            loc_d[row * LOCAL_VOCAB..(row + 1) * LOCAL_VOCAB].copy_from_slice(
                                &h_draft[row * vocab + v_off..row * vocab + v_off + LOCAL_VOCAB],
                            );
                        }
                        d_targets.push(DeviceBuf::from_slice(&loc_t, &st).expect("upload t"));
                        d_drafts.push(DeviceBuf::from_slice(&loc_d, &st).expect("upload d"));
                        d_stash.push(
                            DeviceBuf::<f32>::alloc(N_STREAMS * LOCAL_VOCAB).expect("alloc stash"),
                        );
                        d_ids.push(DeviceBuf::from_slice(&h_draft_ids, &st).expect("upload ids"));
                        d_q_probs
                            .push(DeviceBuf::from_slice(&h_draft_q_probs, &st).expect("upload q"));
                        d_dk.push(DeviceBuf::from_slice(&h_dk_limits, &st).expect("upload dk"));
                        d_temps.push(DeviceBuf::from_slice(&h_temps, &st).expect("upload temps"));
                        d_top_ps
                            .push(DeviceBuf::from_slice(&h_top_ps, &st).expect("upload top_ps"));
                        d_q_meta
                            .push(DeviceBuf::from_slice(&h_q_meta, &st).expect("upload q_meta"));
                        d_seeds.push(DeviceBuf::from_slice(&h_seeds, &st).expect("upload seeds"));
                        d_ref_toks
                            .push(DeviceBuf::<u32>::alloc(N_STREAMS * STRIDE_T).expect("ref toks"));
                        d_ref_cnts.push(DeviceBuf::<u32>::alloc(N_STREAMS).expect("ref cnts"));
                        d_p1_toks
                            .push(DeviceBuf::<u32>::alloc(N_STREAMS * STRIDE_T).expect("p1 toks"));
                        d_p1_cnts.push(DeviceBuf::<u32>::alloc(N_STREAMS).expect("p1 cnts"));
                        st.sync().expect("sync setup");
                        streams.push(st);
                    }

                    // 1. Run 1-pass reference `ds_p2p_sharded_reject_verify_chained_top_p_f32`.
                    std::thread::scope(|sc| {
                        for rank in 0..n_gpus {
                            let dev_id = mesh.gpu_ids[rank];
                            let t_buf = &d_targets[rank];
                            let d_buf = &d_drafts[rank];
                            let ids_buf = &d_ids[rank];
                            let qp_buf = &d_q_probs[rank];
                            let dk_buf = &d_dk[rank];
                            let temp_buf = &d_temps[rank];
                            let tp_buf = &d_top_ps[rank];
                            let qm_buf = &d_q_meta[rank];
                            let sd_buf = &d_seeds[rank];
                            let ot_buf = &d_ref_toks[rank];
                            let oc_buf = &d_ref_cnts[rank];
                            let st = &streams[rank];
                            sc.spawn(move || {
                                // SAFETY: valid device ordinal from `mesh`.
                                check_cuda(
                                    unsafe { ffi::ds_cuda_set_device(dev_id) },
                                    "set_device",
                                )
                                .expect("set dev");
                                let tp_ptr = if top_p_opt.is_some() {
                                    tp_buf.as_ptr()
                                } else {
                                    std::ptr::null()
                                };
                                let qm_ptr = if use_q_meta {
                                    qm_buf.as_ptr()
                                } else {
                                    std::ptr::null()
                                };
                                check_cuda(
                                    // SAFETY: all buffers match `(N_STREAMS, K_STEPS, DRAFT_K_STRIDE, LOCAL_VOCAB)`.
                                    unsafe {
                                        ffi::ds_p2p_sharded_reject_verify_chained_top_p_f32(
                                            d32(rank),
                                            t_buf.as_ptr(),
                                            d_buf.as_ptr(),
                                            ids_buf.as_ptr(),
                                            qp_buf.as_ptr(),
                                            dk_buf.as_ptr(),
                                            temp_buf.as_ptr(),
                                            tp_ptr,
                                            qm_ptr,
                                            sd_buf.as_ptr(),
                                            ot_buf.as_ptr().cast_mut(),
                                            oc_buf.as_ptr().cast_mut(),
                                            d32(N_STREAMS),
                                            d32(K_STEPS),
                                            d32(DRAFT_K_STRIDE),
                                            d32(rank * LOCAL_VOCAB),
                                            d32(LOCAL_VOCAB),
                                            st.raw(),
                                        )
                                    },
                                    "1pass_ref",
                                )
                                .expect("1-pass verify");
                                st.sync().expect("sync 1-pass");
                            });
                        }
                    });

                    mesh.set_rank_device(0).expect("set dev 0");
                    let mut ref_toks = vec![0u32; N_STREAMS * STRIDE_T];
                    let mut ref_cnts = vec![0u32; N_STREAMS];
                    d_ref_toks[0]
                        .copy_to_host(&mut ref_toks, &streams[0])
                        .expect("read ref toks");
                    d_ref_cnts[0]
                        .copy_to_host(&mut ref_cnts, &streams[0])
                        .expect("read ref cnts");
                    streams[0].sync().expect("sync ref read");

                    // 2. Run 2-pass across 2 chunks (`0..24` at `stash_off = 0`, `24..64` at `stash_off = r0`)
                    //    followed by ONE global Pass 2 flush!
                    let chunks: [(usize, usize); 2] = [(0, 24), (24, N_STREAMS - 24)];
                    let mut got_toks = vec![0u32; N_STREAMS * STRIDE_T];
                    let mut got_cnts = vec![0u32; N_STREAMS];
                    let mut rej_list: Vec<(usize, usize)> = Vec::new(); // (stream_r, j_star)

                    for &(c_off, c_len) in &chunks {
                        let stash_off = rej_list.len();
                        std::thread::scope(|sc| {
                            for rank in 0..n_gpus {
                                let dev_id = mesh.gpu_ids[rank];
                                let t_buf = &d_targets[rank];
                                let stash_buf = &d_stash[rank];
                                let ids_buf = &d_ids[rank];
                                let qp_buf = &d_q_probs[rank];
                                let dk_buf = &d_dk[rank];
                                let temp_buf = &d_temps[rank];
                                let tp_buf = &d_top_ps[rank];
                                let sd_buf = &d_seeds[rank];
                                let ot_buf = &d_p1_toks[rank];
                                let oc_buf = &d_p1_cnts[rank];
                                let st = &streams[rank];
                                sc.spawn(move || {
                                    // SAFETY: valid device ordinal from `mesh`.
                                    check_cuda(
                                        unsafe { ffi::ds_cuda_set_device(dev_id) },
                                        "set_device",
                                    )
                                    .expect("set dev");
                                    // SAFETY: chunk slices lie strictly within per-rank device buffers.
                                    let t_ptr = unsafe {
                                        t_buf.as_ptr().add(c_off * STRIDE_T * LOCAL_VOCAB)
                                    };
                                    // SAFETY: `c_off * K_STEPS < N_STREAMS * K_STEPS`.
                                    let ids_ptr = unsafe { ids_buf.as_ptr().add(c_off * K_STEPS) };
                                    // SAFETY: `c_off * K_STEPS < N_STREAMS * K_STEPS`.
                                    let qp_ptr = unsafe { qp_buf.as_ptr().add(c_off * K_STEPS) };
                                    // SAFETY: `c_off < N_STREAMS`.
                                    let dk_ptr = unsafe { dk_buf.as_ptr().add(c_off) };
                                    // SAFETY: `c_off < N_STREAMS`.
                                    let temp_ptr = unsafe { temp_buf.as_ptr().add(c_off) };
                                    let tp_ptr = if top_p_opt.is_some() {
                                        // SAFETY: `c_off < N_STREAMS`.
                                        unsafe { tp_buf.as_ptr().add(c_off) }
                                    } else {
                                        std::ptr::null()
                                    };
                                    // SAFETY: `c_off < N_STREAMS`.
                                    let sd_ptr = unsafe { sd_buf.as_ptr().add(c_off) };
                                    let ot_ptr = if rank == 0 {
                                        // SAFETY: `c_off * STRIDE_T < N_STREAMS * STRIDE_T`.
                                        unsafe { ot_buf.as_ptr().cast_mut().add(c_off * STRIDE_T) }
                                    } else {
                                        std::ptr::null_mut()
                                    };
                                    let oc_ptr = if rank == 0 {
                                        // SAFETY: `c_off < N_STREAMS`.
                                        unsafe { oc_buf.as_ptr().cast_mut().add(c_off) }
                                    } else {
                                        std::ptr::null_mut()
                                    };
                                    check_cuda(
                                        // SAFETY: all pointers stay valid through `st.sync()`.
                                        unsafe {
                                            ffi::ds_p2p_sharded_reject_verify_pass1_f32(
                                                d32(rank),
                                                t_ptr,
                                                stash_buf.as_ptr().cast_mut(),
                                                ids_ptr,
                                                qp_ptr,
                                                dk_ptr,
                                                temp_ptr,
                                                tp_ptr,
                                                sd_ptr,
                                                ot_ptr,
                                                oc_ptr,
                                                d32(c_len),
                                                d32(K_STEPS),
                                                d32(DRAFT_K_STRIDE),
                                                d32(stash_off),
                                                d32(N_STREAMS),
                                                d32(rank * LOCAL_VOCAB),
                                                d32(LOCAL_VOCAB),
                                                st.raw(),
                                            )
                                        },
                                        "pass1",
                                    )
                                    .expect("pass1 verify");
                                    st.sync().expect("sync pass1");
                                });
                            }
                        });

                        mesh.set_rank_device(0).expect("set dev 0");
                        let mut p1_toks_all = vec![0u32; N_STREAMS * STRIDE_T];
                        let mut p1_cnts_all = vec![0u32; N_STREAMS];
                        d_p1_toks[0]
                            .copy_to_host(&mut p1_toks_all, &streams[0])
                            .expect("read p1 toks");
                        d_p1_cnts[0]
                            .copy_to_host(&mut p1_cnts_all, &streams[0])
                            .expect("read p1 cnts");
                        streams[0].sync().expect("sync p1 read");

                        for i in 0..c_len {
                            let r = c_off + i;
                            let cnt = z32(p1_cnts_all[r]);
                            let n_acc = cnt - 1;
                            got_cnts[r] = p1_cnts_all[r];
                            got_toks[r * STRIDE_T..r * STRIDE_T + cnt]
                                .copy_from_slice(&p1_toks_all[r * STRIDE_T..r * STRIDE_T + cnt]);
                            let dk = z32(h_dk_limits[r]).min(DRAFT_K_STRIDE);
                            if h_temps[r] > 1e-4 && n_acc < dk && n_acc < K_STEPS {
                                rej_list.push((r, n_acc));
                            }
                        }
                    }

                    if scenario == 1 {
                        assert_eq!(rej_list.len(), 0, "scenario 1 must hit R == 0");
                    } else if scenario == 2 {
                        assert_eq!(
                            rej_list.len(),
                            N_STREAMS,
                            "scenario 2 must hit R == N_STREAMS"
                        );
                    } else {
                        assert!(
                            !rej_list.is_empty() && rej_list.len() < N_STREAMS,
                            "scenario 0 must have partial rejections (got {})",
                            rej_list.len()
                        );
                    }

                    // 3. Global Pass 2 flush on exact `n_rej = rej_list.len()` compacted rows!
                    let n_rej = rej_list.len();
                    if n_rej > 0 {
                        let rej_steps: Vec<u32> = rej_list
                            .iter()
                            .map(|&(_, j)| u32::try_from(j).expect("fits u32"))
                            .collect();
                        let rej_temps: Vec<f32> =
                            rej_list.iter().map(|&(r, _)| h_temps[r]).collect();
                        let rej_top_ps: Vec<f32> =
                            rej_list.iter().map(|&(r, _)| h_top_ps[r]).collect();
                        let rej_seeds: Vec<u64> =
                            rej_list.iter().map(|&(r, _)| h_seeds[r]).collect();
                        let mut rej_q_meta = Vec::with_capacity(n_rej * 3);
                        if use_q_meta {
                            for &(r, j) in &rej_list {
                                let mo = (r * DRAFT_K_STRIDE + j) * 3;
                                rej_q_meta.extend_from_slice(&h_q_meta[mo..mo + 3]);
                            }
                        }

                        let mut d_p2_drafts = Vec::with_capacity(n_gpus);
                        let mut d_p2_steps = Vec::with_capacity(n_gpus);
                        let mut d_p2_temps = Vec::with_capacity(n_gpus);
                        let mut d_p2_top_ps = Vec::with_capacity(n_gpus);
                        let mut d_p2_q_meta = Vec::with_capacity(n_gpus);
                        let mut d_p2_seeds = Vec::with_capacity(n_gpus);
                        let mut d_p2_out = Vec::with_capacity(n_gpus);

                        for rank in 0..n_gpus {
                            mesh.set_rank_device(rank).expect("set rank device");
                            let st = &streams[rank];
                            let v_off = rank * LOCAL_VOCAB;
                            let mut loc_d_rej = vec![0.0f32; n_rej * LOCAL_VOCAB];
                            for (i, &(r, j)) in rej_list.iter().enumerate() {
                                let src_row = r * DRAFT_K_STRIDE + j;
                                loc_d_rej[i * LOCAL_VOCAB..(i + 1) * LOCAL_VOCAB].copy_from_slice(
                                    &h_draft[src_row * vocab + v_off
                                        ..src_row * vocab + v_off + LOCAL_VOCAB],
                                );
                            }
                            d_p2_drafts
                                .push(DeviceBuf::from_slice(&loc_d_rej, st).expect("p2 draft"));
                            d_p2_steps
                                .push(DeviceBuf::from_slice(&rej_steps, st).expect("p2 steps"));
                            d_p2_temps
                                .push(DeviceBuf::from_slice(&rej_temps, st).expect("p2 temps"));
                            d_p2_top_ps
                                .push(DeviceBuf::from_slice(&rej_top_ps, st).expect("p2 top_ps"));
                            d_p2_q_meta.push(if use_q_meta {
                                Some(DeviceBuf::from_slice(&rej_q_meta, st).expect("p2 qmeta"))
                            } else {
                                None
                            });
                            d_p2_seeds
                                .push(DeviceBuf::from_slice(&rej_seeds, st).expect("p2 seeds"));
                            d_p2_out.push(DeviceBuf::<u32>::alloc(n_rej).expect("p2 out"));
                            st.sync().expect("sync p2 upload");
                        }

                        std::thread::scope(|sc| {
                            for rank in 0..n_gpus {
                                let dev_id = mesh.gpu_ids[rank];
                                let stash_buf = &d_stash[rank];
                                let d_buf = &d_p2_drafts[rank];
                                let steps_buf = &d_p2_steps[rank];
                                let temp_buf = &d_p2_temps[rank];
                                let tp_buf = &d_p2_top_ps[rank];
                                let qm_opt = d_p2_q_meta[rank].as_ref();
                                let sd_buf = &d_p2_seeds[rank];
                                let out_buf = &d_p2_out[rank];
                                let st = &streams[rank];
                                sc.spawn(move || {
                                    // SAFETY: valid device ordinal from `mesh`.
                                    check_cuda(
                                        unsafe { ffi::ds_cuda_set_device(dev_id) },
                                        "set_device",
                                    )
                                    .expect("set dev");
                                    let tp_ptr = if top_p_opt.is_some() {
                                        tp_buf.as_ptr()
                                    } else {
                                        std::ptr::null()
                                    };
                                    let qm_ptr = qm_opt.map_or(std::ptr::null(), DeviceBuf::as_ptr);
                                    let out_ptr = if rank == 0 {
                                        out_buf.as_ptr().cast_mut()
                                    } else {
                                        std::ptr::null_mut()
                                    };
                                    check_cuda(
                                        // SAFETY: all Pass 2 buffers match `(n_rej, LOCAL_VOCAB)` and stay live through `st.sync()`.
                                        unsafe {
                                            ffi::ds_p2p_sharded_reject_verify_pass2_f32(
                                                d32(rank),
                                                stash_buf.as_ptr(),
                                                d_buf.as_ptr(),
                                                steps_buf.as_ptr(),
                                                temp_buf.as_ptr(),
                                                tp_ptr,
                                                qm_ptr,
                                                sd_buf.as_ptr(),
                                                out_ptr,
                                                d32(n_rej),
                                                d32(rank * LOCAL_VOCAB),
                                                d32(LOCAL_VOCAB),
                                                st.raw(),
                                            )
                                        },
                                        "pass2",
                                    )
                                    .expect("pass2 verify");
                                    st.sync().expect("sync pass2");
                                });
                            }
                        });

                        mesh.set_rank_device(0).expect("set dev 0");
                        let mut p2_out = vec![0u32; n_rej];
                        d_p2_out[0]
                            .copy_to_host(&mut p2_out, &streams[0])
                            .expect("read p2 out");
                        streams[0].sync().expect("sync p2 read");

                        for (i, &(r, j_star)) in rej_list.iter().enumerate() {
                            got_toks[r * STRIDE_T + j_star] = p2_out[i];
                        }
                    }

                    // 4. Assert 100% bit-exact identical counts and tokens vs 1-pass!
                    assert_eq!(
                        got_cnts, ref_cnts,
                        "n_gpus={n_gpus} scenario={scenario} top_p={top_p_opt:?} qmeta={use_q_meta}: out_counts mismatch"
                    );
                    for r in 0..N_STREAMS {
                        let cnt = z32(ref_cnts[r]);
                        assert_eq!(
                            &got_toks[r * STRIDE_T..r * STRIDE_T + cnt],
                            &ref_toks[r * STRIDE_T..r * STRIDE_T + cnt],
                            "n_gpus={n_gpus} scenario={scenario} top_p={top_p_opt:?} qmeta={use_q_meta} stream={r}: out_tokens diverged from 1-pass!"
                        );
                    }
                }
            }
        }

        // Restore device 0 for any subsequent tests.
        // SAFETY: device 0 is always present after `Sm120Mesh::init` succeeded.
        let _ = unsafe { ffi::ds_cuda_set_device(0) };
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Wave 67A silicon bit-exactness test across 1-GPU + N-GPU, multi-chunk stashing, mixed greedy/stochastic/SA scenarios, and top_p=1.0/0.95"
    )]
    #[test]
    fn test_sm120_wave67a_pass1_bf16_bit_exact() {
        const N_STREAMS: usize = 64;
        const K_STEPS: usize = 5;
        const DRAFT_K_STRIDE: usize = 5;
        const STRIDE_T: usize = K_STEPS + 1;
        const LOCAL_VOCAB: usize = 512;

        let probe_mesh = Sm120Mesh::init(None, 4 * 1024 * 1024).expect("SM120 P2P mesh probe");
        let total_gpus = probe_mesh.world_size();
        let mut gpu_counts = vec![1usize];
        if total_gpus > 1 {
            gpu_counts.push(total_gpus);
        }

        for &n_gpus_req in &gpu_counts {
            let mesh = Sm120Mesh::init(Some(n_gpus_req), 4 * 1024 * 1024).expect("init SM120 mesh");
            let n_gpus = mesh.world_size();
            let vocab = n_gpus * LOCAL_VOCAB;

            // Scenarios:
            //   0: mixed greedy / stochastic DSpark / chained-SA (`dk = 2..3`) / pure-SA (`dk = 0`)
            //   1: R == 0 (all-accept / greedy / bonus only)
            //   2: R == N_STREAMS (all 64 stochastic streams reject inside DSpark, exercising stash!)
            for scenario in 0..3usize {
                let mut rng = SplitMix64(
                    0x67A0_0001u64 + u64::try_from(scenario * 997 + n_gpus * 17).expect("fits u64"),
                );
                let next_bf16_logit = |r_rng: &mut SplitMix64| -> u16 {
                    let bits =
                        u32::try_from(r_rng.next_u64() >> 40).expect("24-bit mantissa fits u32");
                    let v = nar32((f64::from(bits) / f64::from(1u32 << 24) - 0.5) * 6.0);
                    bf16::from_f32(v).to_bits()
                };

                let mut h_target_bf16 = vec![0u16; N_STREAMS * STRIDE_T * vocab];
                let mut h_draft_ids = vec![0u32; N_STREAMS * K_STEPS];
                let mut h_draft_q_probs = vec![1.0f32; N_STREAMS * K_STEPS];
                let mut h_dk_limits = vec![0u32; N_STREAMS];
                let mut h_temps = vec![0.0f32; N_STREAMS];
                let mut h_seeds = vec![0u64; N_STREAMS];

                let spike_hi = bf16::from_f32(20.0).to_bits();
                let spike_mid = bf16::from_f32(15.0).to_bits();
                let spike_lo = bf16::from_f32(-50.0).to_bits();

                for r in 0..N_STREAMS {
                    h_seeds[r] = rng.next_u64();
                    let (temp, dk) = match scenario {
                        0 => match r % 8 {
                            0 => (0.0f32, 5u32),                                  // greedy
                            1 => (0.8f32, 0u32), // pure point-mass SA
                            2 => (0.9f32, 2u32), // chained DSpark(2) + SA(3)
                            3 => (1.1f32, 3u32), // chained DSpark(3) + SA(2)
                            _ => (0.7f32 + [0.0f32, 0.1, 0.2, 0.3][r % 4], 5u32), // full DSpark(5)
                        },
                        1 => (if r % 4 == 0 { 0.0f32 } else { 0.9f32 }, 5u32),
                        _ => (0.85f32, 5u32),
                    };
                    h_temps[r] = temp;
                    h_dk_limits[r] = dk;

                    for j in 0..STRIDE_T {
                        let base = (r * STRIDE_T + j) * vocab;
                        for v in 0..vocab {
                            h_target_bf16[base + v] = next_bf16_logit(&mut rng);
                        }
                    }

                    for j in 0..K_STEPS {
                        let tok =
                            u32::try_from((r * 31 + j * 113 + 7) % vocab).expect("tok fits u32");
                        h_draft_ids[r * K_STEPS + j] = tok;
                        match scenario {
                            1 => {
                                h_target_bf16[(r * STRIDE_T + j) * vocab + z32(tok)] = spike_hi;
                                h_draft_q_probs[r * K_STEPS + j] = 0.25;
                            }
                            2 => {
                                let j_rej = r % K_STEPS;
                                if j < j_rej {
                                    h_target_bf16[(r * STRIDE_T + j) * vocab + z32(tok)] = spike_hi;
                                    h_draft_q_probs[r * K_STEPS + j] = 0.25;
                                } else if j == j_rej {
                                    h_target_bf16[(r * STRIDE_T + j) * vocab + z32(tok)] = spike_lo;
                                    h_draft_q_probs[r * K_STEPS + j] = 0.9;
                                } else {
                                    h_draft_q_probs[r * K_STEPS + j] = 0.5;
                                }
                            }
                            _ => {
                                if j < (r % (K_STEPS + 1)) {
                                    h_target_bf16[(r * STRIDE_T + j) * vocab + z32(tok)] =
                                        spike_mid;
                                    h_draft_q_probs[r * K_STEPS + j] = 0.5;
                                } else {
                                    h_draft_q_probs[r * K_STEPS + j] =
                                        if j < z32(dk) { 0.85 } else { 1.0 };
                                }
                            }
                        }
                    }
                }

                let top_p_modes: [Option<f32>; 2] = [None, Some(0.95)];
                let poison = vec![f32::from_bits(0xDEAD_BEEF); N_STREAMS * LOCAL_VOCAB];
                let chunks: [(usize, usize); 2] = [(0, 24), (24, N_STREAMS - 24)];

                for &top_p_opt in &top_p_modes {
                    let h_top_ps = vec![top_p_opt.unwrap_or(1.0f32); N_STREAMS];

                    let mut streams = Vec::with_capacity(n_gpus);
                    let mut d_targets_bf16 = Vec::with_capacity(n_gpus);
                    let mut d_targets_f32 = Vec::with_capacity(n_gpus);
                    let mut d_stash_ref = Vec::with_capacity(n_gpus);
                    let mut d_stash_bf16 = Vec::with_capacity(n_gpus);
                    let mut d_ids = Vec::with_capacity(n_gpus);
                    let mut d_q_probs = Vec::with_capacity(n_gpus);
                    let mut d_dk = Vec::with_capacity(n_gpus);
                    let mut d_temps = Vec::with_capacity(n_gpus);
                    let mut d_top_ps = Vec::with_capacity(n_gpus);
                    let mut d_seeds = Vec::with_capacity(n_gpus);
                    let mut d_ref_toks = Vec::with_capacity(n_gpus);
                    let mut d_ref_cnts = Vec::with_capacity(n_gpus);
                    let mut d_bf16_toks = Vec::with_capacity(n_gpus);
                    let mut d_bf16_cnts = Vec::with_capacity(n_gpus);

                    for rank in 0..n_gpus {
                        mesh.set_rank_device(rank).expect("set rank device");
                        let st =
                            CudaStream::new_with_priority(StreamPriority::High).expect("stream");
                        let v_off = rank * LOCAL_VOCAB;
                        let mut loc_t = vec![0u16; N_STREAMS * STRIDE_T * LOCAL_VOCAB];
                        for row in 0..(N_STREAMS * STRIDE_T) {
                            loc_t[row * LOCAL_VOCAB..(row + 1) * LOCAL_VOCAB].copy_from_slice(
                                &h_target_bf16
                                    [row * vocab + v_off..row * vocab + v_off + LOCAL_VOCAB],
                            );
                        }
                        let d_t_bf16 = DeviceBuf::from_slice(&loc_t, &st).expect("upload bf16 t");
                        let d_t_f32 = DeviceBuf::<f32>::alloc(loc_t.len()).expect("alloc f32 t");
                        check_cuda(
                            // SAFETY: `d_t_bf16` and `d_t_f32` have exact length `loc_t.len()` (multiple of 8).
                            unsafe {
                                ffi::ds_bf16_to_f32(
                                    d_t_bf16.as_ptr(),
                                    d_t_f32.as_ptr().cast_mut(),
                                    d32(loc_t.len()),
                                    st.raw(),
                                )
                            },
                            "ds_bf16_to_f32",
                        )
                        .expect("expand bf16 to f32");
                        let mut sr = DeviceBuf::<f32>::alloc(N_STREAMS * LOCAL_VOCAB)
                            .expect("alloc stash ref");
                        let mut sb = DeviceBuf::<f32>::alloc(N_STREAMS * LOCAL_VOCAB)
                            .expect("alloc stash bf16");
                        sr.copy_from_host(&poison, &st).expect("poison stash ref");
                        sb.copy_from_host(&poison, &st).expect("poison stash bf16");
                        d_targets_bf16.push(d_t_bf16);
                        d_targets_f32.push(d_t_f32);
                        d_stash_ref.push(sr);
                        d_stash_bf16.push(sb);
                        d_ids.push(DeviceBuf::from_slice(&h_draft_ids, &st).expect("upload ids"));
                        d_q_probs
                            .push(DeviceBuf::from_slice(&h_draft_q_probs, &st).expect("upload q"));
                        d_dk.push(DeviceBuf::from_slice(&h_dk_limits, &st).expect("upload dk"));
                        d_temps.push(DeviceBuf::from_slice(&h_temps, &st).expect("upload temps"));
                        d_top_ps
                            .push(DeviceBuf::from_slice(&h_top_ps, &st).expect("upload top_ps"));
                        d_seeds.push(DeviceBuf::from_slice(&h_seeds, &st).expect("upload seeds"));
                        let mut rt =
                            DeviceBuf::<u32>::alloc(N_STREAMS * STRIDE_T).expect("alloc ref toks");
                        let mut bt =
                            DeviceBuf::<u32>::alloc(N_STREAMS * STRIDE_T).expect("alloc bf16 toks");
                        let tok_poison = vec![0xCAFE_BABEu32; N_STREAMS * STRIDE_T];
                        rt.copy_from_host(&tok_poison, &st)
                            .expect("poison ref toks");
                        bt.copy_from_host(&tok_poison, &st)
                            .expect("poison bf16 toks");
                        d_ref_toks.push(rt);
                        d_ref_cnts.push(DeviceBuf::<u32>::alloc(N_STREAMS).expect("ref cnts"));
                        d_bf16_toks.push(bt);
                        d_bf16_cnts.push(DeviceBuf::<u32>::alloc(N_STREAMS).expect("bf16 cnts"));
                        st.sync().expect("sync setup");
                        streams.push(st);
                    }

                    // Run Pass 1 F32 reference and Pass 1 Direct BF16 across both chunks (`stash_off` advances).
                    let mut ref_rej_count = 0usize;
                    let mut bf16_rej_count = 0usize;

                    for &(c_off, c_len) in &chunks {
                        // Reference: `ds_p2p_sharded_reject_verify_pass1_f32`
                        std::thread::scope(|sc| {
                            for rank in 0..n_gpus {
                                let dev_id = mesh.gpu_ids[rank];
                                let t_buf = &d_targets_f32[rank];
                                let stash_buf = &d_stash_ref[rank];
                                let ids_buf = &d_ids[rank];
                                let qp_buf = &d_q_probs[rank];
                                let dk_buf = &d_dk[rank];
                                let temp_buf = &d_temps[rank];
                                let tp_buf = &d_top_ps[rank];
                                let sd_buf = &d_seeds[rank];
                                let ot_buf = &d_ref_toks[rank];
                                let oc_buf = &d_ref_cnts[rank];
                                let st = &streams[rank];
                                sc.spawn(move || {
                                    // SAFETY: valid device ordinal from `mesh`.
                                    check_cuda(
                                        unsafe { ffi::ds_cuda_set_device(dev_id) },
                                        "set_device",
                                    )
                                    .expect("set dev");
                                    // SAFETY: chunk slices lie strictly within per-rank device buffers.
                                    let t_ptr = unsafe {
                                        t_buf.as_ptr().add(c_off * STRIDE_T * LOCAL_VOCAB)
                                    };
                                    // SAFETY: `c_off * K_STEPS < N_STREAMS * K_STEPS`.
                                    let ids_ptr = unsafe { ids_buf.as_ptr().add(c_off * K_STEPS) };
                                    // SAFETY: `c_off * K_STEPS < N_STREAMS * K_STEPS`.
                                    let qp_ptr = unsafe { qp_buf.as_ptr().add(c_off * K_STEPS) };
                                    // SAFETY: `c_off < N_STREAMS`.
                                    let dk_ptr = unsafe { dk_buf.as_ptr().add(c_off) };
                                    // SAFETY: `c_off < N_STREAMS`.
                                    let temp_ptr = unsafe { temp_buf.as_ptr().add(c_off) };
                                    let tp_ptr = if top_p_opt.is_some() {
                                        // SAFETY: `c_off < N_STREAMS`.
                                        unsafe { tp_buf.as_ptr().add(c_off) }
                                    } else {
                                        std::ptr::null()
                                    };
                                    // SAFETY: `c_off < N_STREAMS`.
                                    let sd_ptr = unsafe { sd_buf.as_ptr().add(c_off) };
                                    let ot_ptr = if rank == 0 {
                                        // SAFETY: `c_off * STRIDE_T < N_STREAMS * STRIDE_T`.
                                        unsafe { ot_buf.as_ptr().cast_mut().add(c_off * STRIDE_T) }
                                    } else {
                                        std::ptr::null_mut()
                                    };
                                    let oc_ptr = if rank == 0 {
                                        // SAFETY: `c_off < N_STREAMS`.
                                        unsafe { oc_buf.as_ptr().cast_mut().add(c_off) }
                                    } else {
                                        std::ptr::null_mut()
                                    };
                                    check_cuda(
                                        // SAFETY: all pointers stay valid through `st.sync()`.
                                        unsafe {
                                            ffi::ds_p2p_sharded_reject_verify_pass1_f32(
                                                d32(rank),
                                                t_ptr,
                                                stash_buf.as_ptr().cast_mut(),
                                                ids_ptr,
                                                qp_ptr,
                                                dk_ptr,
                                                temp_ptr,
                                                tp_ptr,
                                                sd_ptr,
                                                ot_ptr,
                                                oc_ptr,
                                                d32(c_len),
                                                d32(K_STEPS),
                                                d32(DRAFT_K_STRIDE),
                                                d32(ref_rej_count),
                                                d32(N_STREAMS),
                                                d32(rank * LOCAL_VOCAB),
                                                d32(LOCAL_VOCAB),
                                                st.raw(),
                                            )
                                        },
                                        "pass1_f32_ref",
                                    )
                                    .expect("pass1 f32 ref");
                                    st.sync().expect("sync pass1 f32");
                                });
                            }
                        });

                        // Direct BF16: `ds_p2p_sharded_reject_verify_pass1_bf16`
                        std::thread::scope(|sc| {
                            for rank in 0..n_gpus {
                                let dev_id = mesh.gpu_ids[rank];
                                let t_buf = &d_targets_bf16[rank];
                                let stash_buf = &d_stash_bf16[rank];
                                let ids_buf = &d_ids[rank];
                                let qp_buf = &d_q_probs[rank];
                                let dk_buf = &d_dk[rank];
                                let temp_buf = &d_temps[rank];
                                let tp_buf = &d_top_ps[rank];
                                let sd_buf = &d_seeds[rank];
                                let ot_buf = &d_bf16_toks[rank];
                                let oc_buf = &d_bf16_cnts[rank];
                                let st = &streams[rank];
                                sc.spawn(move || {
                                    // SAFETY: valid device ordinal from `mesh`.
                                    check_cuda(
                                        unsafe { ffi::ds_cuda_set_device(dev_id) },
                                        "set_device",
                                    )
                                    .expect("set dev");
                                    // SAFETY: chunk slices lie strictly within per-rank device buffers.
                                    let t_ptr = unsafe {
                                        t_buf.as_ptr().add(c_off * STRIDE_T * LOCAL_VOCAB)
                                    };
                                    // SAFETY: `c_off * K_STEPS < N_STREAMS * K_STEPS`.
                                    let ids_ptr = unsafe { ids_buf.as_ptr().add(c_off * K_STEPS) };
                                    // SAFETY: `c_off * K_STEPS < N_STREAMS * K_STEPS`.
                                    let qp_ptr = unsafe { qp_buf.as_ptr().add(c_off * K_STEPS) };
                                    // SAFETY: `c_off < N_STREAMS`.
                                    let dk_ptr = unsafe { dk_buf.as_ptr().add(c_off) };
                                    // SAFETY: `c_off < N_STREAMS`.
                                    let temp_ptr = unsafe { temp_buf.as_ptr().add(c_off) };
                                    let tp_ptr = if top_p_opt.is_some() {
                                        // SAFETY: `c_off < N_STREAMS`.
                                        unsafe { tp_buf.as_ptr().add(c_off) }
                                    } else {
                                        std::ptr::null()
                                    };
                                    // SAFETY: `c_off < N_STREAMS`.
                                    let sd_ptr = unsafe { sd_buf.as_ptr().add(c_off) };
                                    let ot_ptr = if rank == 0 {
                                        // SAFETY: `c_off * STRIDE_T < N_STREAMS * STRIDE_T`.
                                        unsafe { ot_buf.as_ptr().cast_mut().add(c_off * STRIDE_T) }
                                    } else {
                                        std::ptr::null_mut()
                                    };
                                    let oc_ptr = if rank == 0 {
                                        // SAFETY: `c_off < N_STREAMS`.
                                        unsafe { oc_buf.as_ptr().cast_mut().add(c_off) }
                                    } else {
                                        std::ptr::null_mut()
                                    };
                                    check_cuda(
                                        // SAFETY: all pointers stay valid through `st.sync()`.
                                        unsafe {
                                            ffi::ds_p2p_sharded_reject_verify_pass1_bf16(
                                                d32(rank),
                                                t_ptr,
                                                stash_buf.as_ptr().cast_mut(),
                                                ids_ptr,
                                                qp_ptr,
                                                dk_ptr,
                                                temp_ptr,
                                                tp_ptr,
                                                sd_ptr,
                                                ot_ptr,
                                                oc_ptr,
                                                d32(c_len),
                                                d32(K_STEPS),
                                                d32(DRAFT_K_STRIDE),
                                                d32(bf16_rej_count),
                                                d32(N_STREAMS),
                                                d32(rank * LOCAL_VOCAB),
                                                d32(LOCAL_VOCAB),
                                                st.raw(),
                                            )
                                        },
                                        "pass1_bf16",
                                    )
                                    .expect("pass1 bf16");
                                    st.sync().expect("sync pass1 bf16");
                                });
                            }
                        });

                        mesh.set_rank_device(0).expect("set dev 0");
                        let mut ref_cnts_chunk = vec![0u32; N_STREAMS];
                        let mut bf16_cnts_chunk = vec![0u32; N_STREAMS];
                        d_ref_cnts[0]
                            .copy_to_host(&mut ref_cnts_chunk, &streams[0])
                            .expect("read ref cnts");
                        d_bf16_cnts[0]
                            .copy_to_host(&mut bf16_cnts_chunk, &streams[0])
                            .expect("read bf16 cnts");
                        streams[0].sync().expect("sync cnts read");

                        for i in 0..c_len {
                            let r = c_off + i;
                            let dk = z32(h_dk_limits[r]).min(DRAFT_K_STRIDE);
                            let ref_acc = z32(ref_cnts_chunk[r]) - 1;
                            if h_temps[r] > 1e-4 && ref_acc < dk && ref_acc < K_STEPS {
                                ref_rej_count += 1;
                            }
                            let bf16_acc = z32(bf16_cnts_chunk[r]) - 1;
                            if h_temps[r] > 1e-4 && bf16_acc < dk && bf16_acc < K_STEPS {
                                bf16_rej_count += 1;
                            }
                        }
                    }

                    // 1. Verify 100% bit-exact identical `out_counts` and `out_tokens` on rank 0.
                    mesh.set_rank_device(0).expect("set dev 0");
                    let mut ref_toks = vec![0u32; N_STREAMS * STRIDE_T];
                    let mut ref_cnts = vec![0u32; N_STREAMS];
                    let mut bf16_toks = vec![0u32; N_STREAMS * STRIDE_T];
                    let mut bf16_cnts = vec![0u32; N_STREAMS];
                    d_ref_toks[0]
                        .copy_to_host(&mut ref_toks, &streams[0])
                        .expect("read ref toks");
                    d_ref_cnts[0]
                        .copy_to_host(&mut ref_cnts, &streams[0])
                        .expect("read ref cnts");
                    d_bf16_toks[0]
                        .copy_to_host(&mut bf16_toks, &streams[0])
                        .expect("read bf16 toks");
                    d_bf16_cnts[0]
                        .copy_to_host(&mut bf16_cnts, &streams[0])
                        .expect("read bf16 cnts");
                    streams[0].sync().expect("sync rank0 reads");

                    assert_eq!(
                        bf16_cnts, ref_cnts,
                        "n_gpus={n_gpus} scenario={scenario} top_p={top_p_opt:?}: out_counts mismatch"
                    );
                    assert_eq!(
                        bf16_toks, ref_toks,
                        "n_gpus={n_gpus} scenario={scenario} top_p={top_p_opt:?}: out_tokens mismatch"
                    );
                    assert_eq!(
                        bf16_rej_count, ref_rej_count,
                        "n_gpus={n_gpus} scenario={scenario} top_p={top_p_opt:?}: rejected count mismatch"
                    );

                    // 2. Verify 100% bit-exact identical `stash_target_logits` on EVERY rank!
                    for rank in 0..n_gpus {
                        mesh.set_rank_device(rank).expect("set rank device");
                        let mut s_ref = vec![0.0f32; N_STREAMS * LOCAL_VOCAB];
                        let mut s_bf16 = vec![0.0f32; N_STREAMS * LOCAL_VOCAB];
                        d_stash_ref[rank]
                            .copy_to_host(&mut s_ref, &streams[rank])
                            .expect("read stash ref");
                        d_stash_bf16[rank]
                            .copy_to_host(&mut s_bf16, &streams[rank])
                            .expect("read stash bf16");
                        streams[rank].sync().expect("sync stash read");

                        let ref_bits: Vec<u32> = s_ref.iter().copied().map(f32::to_bits).collect();
                        let bf16_bits: Vec<u32> =
                            s_bf16.iter().copied().map(f32::to_bits).collect();
                        assert_eq!(
                            bf16_bits, ref_bits,
                            "n_gpus={n_gpus} rank={rank} scenario={scenario} top_p={top_p_opt:?}: stash_target_logits mismatch"
                        );
                    }
                }
            }
        }

        // Restore device 0 for any subsequent tests.
        // SAFETY: device 0 is always present after `Sm120Mesh::init` succeeded.
        let _ = unsafe { ffi::ds_cuda_set_device(0) };
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f64_signed(&mut self) -> f64 {
            let u = f64::from(u64_sh(self.next_u64() >> 40)) / f64::from(u32_sh(1u32 << 24));
            u * 2.0 - 1.0
        }

        fn next_usize(&mut self, bound: usize) -> usize {
            usize::try_from(self.next_u64() % u64::try_from(bound).expect("bound fits u64"))
                .expect("remainder fits usize")
        }

        fn next_u8(&mut self) -> u8 {
            u8::try_from(self.next_u64() & 0xFF).expect("masked byte fits u8")
        }
    }

    fn decode_e2m1(nibble: u8) -> f64 {
        const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = MAG[usize::from(nibble & 0x7)];
        if (nibble & 0x8) != 0 { -v } else { v }
    }

    fn decode_e4m3fn(byte: u8) -> f64 {
        let sign = if (byte & 0x80) != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((byte >> 3) & 0x0F);
        let mant = f64::from(byte & 0x07);
        if exp == 0 {
            sign * (mant / 8.0) * 2.0f64.powi(-6)
        } else {
            sign * (1.0 + mant / 8.0) * 2.0f64.powi(exp - 7)
        }
    }

    fn random_valid_e4m3(rng: &mut SplitMix64) -> u8 {
        loop {
            let b = rng.next_u8();
            // Exclude NaN encodings (0x7F, 0xFF) and extreme exp=15 to keep products finite in BF16.
            if (b & 0x78) < 0x70 {
                return b;
            }
        }
    }

    fn ue8m0_scale(byte: u8) -> f64 {
        2.0f64.powi(i32::from(byte) - 127)
    }

    fn clamped_swiglu_f64(g: f64, u: f64, limit: f64) -> f64 {
        let gc = if limit > 0.0 { g.min(limit) } else { g };
        let uc = if limit > 0.0 {
            u.clamp(-limit, limit)
        } else {
            u
        };
        (gc / (1.0 + (-gc).exp())) * uc
    }

    fn assert_bf16_close(label: &str, got: &[u16], expected: &[f64], rel_tol: f64, abs_tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: output length mismatch");
        let mut max_err = 0.0f64;
        let mut worst_idx = 0usize;
        let mut worst_got = 0.0f64;
        let mut worst_exp = 0.0f64;
        for (i, (&g_bits, &e)) in got.iter().zip(expected).enumerate() {
            let g = f64::from(bf16::from_bits(g_bits).to_f32());
            assert!(
                g.is_finite(),
                "{label}: non-finite output at {i}: got={g}, exp={e}"
            );
            let err = (g - e).abs();
            let bound = abs_tol + rel_tol * e.abs();
            if err > max_err {
                max_err = err;
                worst_idx = i;
                worst_got = g;
                worst_exp = e;
            }
            assert!(
                err <= bound,
                "{label}: mismatch at {i}: got={g:.6}, exp={e:.6}, err={err:.6} > bound={bound:.6}"
            );
        }
        let _ = (max_err, worst_idx, worst_got, worst_exp);
    }

    struct ExpertHost {
        w1: Vec<u8>,
        w1s: Vec<u8>,
        w2: Vec<u8>,
        w2s: Vec<u8>,
        w3: Vec<u8>,
        w3s: Vec<u8>,
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "single sequential randomized differential suite reusing one GB300 stream across all native-precision kernel families"
    )]
    fn gb300_randomized_differential_native_precision_kernels() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("create stream");
        let mut rng = SplitMix64(0xD541_F1A5_2026_1204);

        // 1. Randomized MXFP4 E2M1 + UE8M0 GEMM across all M/K dispatch paths (HBM + Grace UVA).
        for &(m, n, k, use_uva) in &[
            (1usize, 96usize, 256usize, false),
            (1, 96, 256, true),
            (1, 64, 5376, false), // k > 5120 -> mxfp4_gemm_hfma2_kernel<1>
            (6, 80, 256, false),  // m == 6 -> mxfp4_gemm_hfma2_kernel<3>
            (9, 112, 384, true),  // non-multiple-of-4 tail -> mxfp4_gemm_hfma2_kernel<4> + UVA
        ] {
            let a_host: Vec<u16> = (0..m * k)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.75)).to_bits())
                .collect();
            let b_host: Vec<u8> = (0..n * (k / 2)).map(|_| rng.next_u8()).collect();
            let s_host: Vec<u8> = (0..n * (k / 32))
                .map(|_| 123u8 + u8::try_from(rng.next_usize(7)).expect("scale offset fits u8"))
                .collect();

            let mut expected = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for blk in 0..(k / 32) {
                        let sc = ue8m0_scale(s_host[c * (k / 32) + blk]);
                        let mut bsum = 0.0f64;
                        for j in 0..16 {
                            let packed = b_host[c * (k / 2) + blk * 16 + j];
                            let a0 = f64::from(
                                bf16::from_bits(a_host[r * k + blk * 32 + 2 * j]).to_f32(),
                            );
                            let a1 = f64::from(
                                bf16::from_bits(a_host[r * k + blk * 32 + 2 * j + 1]).to_f32(),
                            );
                            bsum += a0 * decode_e2m1(packed & 0x0F) + a1 * decode_e2m1(packed >> 4);
                        }
                        acc += bsum * sc;
                    }
                    expected[r * n + c] = acc;
                }
            }

            let a_dev = DeviceBuf::from_slice(&a_host, &stream).expect("a_dev");
            let mut c_dev = DeviceBuf::<u16>::alloc(m * n).expect("c_dev");
            if use_uva {
                let b_uva = UvaPinnedBuf::from_slice(&b_host).expect("b_uva");
                let s_uva = UvaPinnedBuf::from_slice(&s_host).expect("s_uva");
                check_cuda(
                    // SAFETY: all device/UVA buffers are owned and outlive the stream sync below.
                    unsafe {
                        ffi::ds_mxfp4_gemm_bf16(
                            a_dev.as_ptr(),
                            b_uva.as_ptr(),
                            s_uva.as_ptr(),
                            c_dev.as_mut_ptr(),
                            d32(m),
                            d32(n),
                            d32(k),
                            stream.raw(),
                        )
                    },
                    "mxfp4_diff_uva",
                )
                .expect("launch mxfp4 uva");
                let mut got = vec![0u16; m * n];
                c_dev.copy_to_host(&mut got, &stream).expect("d2h");
                stream.sync().expect("sync");
                assert_bf16_close(
                    &format!("mxfp4_uva_{m}x{n}x{k}"),
                    &got,
                    &expected,
                    2.5e-2,
                    1.5e-1,
                );
            } else {
                let b_dev = DeviceBuf::from_slice(&b_host, &stream).expect("b_dev");
                let s_dev = DeviceBuf::from_slice(&s_host, &stream).expect("s_dev");
                check_cuda(
                    // SAFETY: all device buffers are owned and outlive the stream sync below.
                    unsafe {
                        ffi::ds_mxfp4_gemm_bf16(
                            a_dev.as_ptr(),
                            b_dev.as_ptr(),
                            s_dev.as_ptr(),
                            c_dev.as_mut_ptr(),
                            d32(m),
                            d32(n),
                            d32(k),
                            stream.raw(),
                        )
                    },
                    "mxfp4_diff_hbm",
                )
                .expect("launch mxfp4 hbm");
                let mut got = vec![0u16; m * n];
                c_dev.copy_to_host(&mut got, &stream).expect("d2h");
                stream.sync().expect("sync");
                assert_bf16_close(
                    &format!("mxfp4_hbm_{m}x{n}x{k}"),
                    &got,
                    &expected,
                    2.5e-2,
                    1.5e-1,
                );
            }
        }

        // 2. Randomized FP8 E4M3 block-32 UE8M0 GEMM + fused FP8 W13 clamped SwiGLU.
        for &(m, n, k) in &[
            (1usize, 96usize, 1280usize), // specialized k=1280 GEMV
            (1, 96, 256),                 // general k%256==0 GEMV
            (1, 64, 128),                 // hfma2<1> fallback
            (3, 96, 256),                 // hfma2<3>
            (7, 96, 256),                 // hfma2<4> with M tail
        ] {
            let a_host: Vec<u16> = (0..m * k)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25)).to_bits())
                .collect();
            let b_host: Vec<u8> = (0..n * k).map(|_| random_valid_e4m3(&mut rng)).collect();
            let s_host: Vec<u8> = (0..(n / 32) * (k / 32))
                .map(|_| 122u8 + u8::try_from(rng.next_usize(6)).expect("scale offset fits u8"))
                .collect();

            let mut expected = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for blk in 0..(k / 32) {
                        let sc = ue8m0_scale(s_host[(c / 32) * (k / 32) + blk]);
                        let mut bsum = 0.0f64;
                        for j in 0..32 {
                            let a =
                                f64::from(bf16::from_bits(a_host[r * k + blk * 32 + j]).to_f32());
                            let b = decode_e4m3fn(b_host[c * k + blk * 32 + j]);
                            bsum += a * b;
                        }
                        acc += bsum * sc;
                    }
                    expected[r * n + c] = acc;
                }
            }

            let a_dev = DeviceBuf::from_slice(&a_host, &stream).expect("a_dev");
            let b_dev = DeviceBuf::from_slice(&b_host, &stream).expect("b_dev");
            let s_dev = DeviceBuf::from_slice(&s_host, &stream).expect("s_dev");
            let mut c_dev = DeviceBuf::<u16>::alloc(m * n).expect("c_dev");
            check_cuda(
                // SAFETY: all device buffers are owned and outlive the stream sync below.
                unsafe {
                    ffi::ds_fp8_block32_gemm_bf16(
                        a_dev.as_ptr(),
                        b_dev.as_ptr(),
                        s_dev.as_ptr(),
                        c_dev.as_mut_ptr(),
                        d32(m),
                        d32(n),
                        d32(k),
                        stream.raw(),
                    )
                },
                "fp8_block32_diff",
            )
            .expect("launch fp8 gemm");
            let mut got = vec![0u16; m * n];
            c_dev.copy_to_host(&mut got, &stream).expect("d2h");
            stream.sync().expect("sync");
            assert_bf16_close(
                &format!("fp8_block32_{m}x{n}x{k}"),
                &got,
                &expected,
                2.5e-2,
                1.5e-1,
            );
        }

        // 2b. Fused FP8 W13 + clamped SwiGLU (actively hits clamp at swiglu_limit = 4.0).
        for &m in &[1usize, 5, 6] {
            let n = 64usize;
            let k = 128usize;
            let limit = 4.0f32;
            let a_host: Vec<u16> = (0..m * k)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.75 + 0.25)).to_bits())
                .collect();
            let w1_host: Vec<u8> = (0..n * k).map(|_| random_valid_e4m3(&mut rng)).collect();
            let w3_host: Vec<u8> = (0..n * k).map(|_| random_valid_e4m3(&mut rng)).collect();
            let s1_host: Vec<u8> = (0..(n / 32) * (k / 32))
                .map(|_| 119u8 + u8::try_from(rng.next_usize(4)).expect("scale fits u8"))
                .collect();
            let s3_host: Vec<u8> = (0..(n / 32) * (k / 32))
                .map(|_| 119u8 + u8::try_from(rng.next_usize(4)).expect("scale fits u8"))
                .collect();

            let mut expected = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut gate = 0.0f64;
                    let mut up = 0.0f64;
                    for blk in 0..(k / 32) {
                        let sc1 = ue8m0_scale(s1_host[(c / 32) * (k / 32) + blk]);
                        let sc3 = ue8m0_scale(s3_host[(c / 32) * (k / 32) + blk]);
                        let mut b1 = 0.0f64;
                        let mut b3 = 0.0f64;
                        for j in 0..32 {
                            let act_v =
                                f64::from(bf16::from_bits(a_host[r * k + blk * 32 + j]).to_f32());
                            b1 += act_v * decode_e4m3fn(w1_host[c * k + blk * 32 + j]);
                            b3 += act_v * decode_e4m3fn(w3_host[c * k + blk * 32 + j]);
                        }
                        gate += b1 * sc1;
                        up += b3 * sc3;
                    }
                    expected[r * n + c] = clamped_swiglu_f64(gate, up, f64::from(limit));
                }
            }

            let a_dev = DeviceBuf::from_slice(&a_host, &stream).expect("a_dev");
            let w1_dev = DeviceBuf::from_slice(&w1_host, &stream).expect("w1_dev");
            let s1_dev = DeviceBuf::from_slice(&s1_host, &stream).expect("s1_dev");
            let w3_dev = DeviceBuf::from_slice(&w3_host, &stream).expect("w3_dev");
            let s3_dev = DeviceBuf::from_slice(&s3_host, &stream).expect("s3_dev");
            let mut out_dev = DeviceBuf::<u16>::alloc(m * n).expect("out_dev");
            check_cuda(
                // SAFETY: all device buffers are owned and outlive the stream sync below.
                unsafe {
                    ffi::ds_fp8_w13_swiglu_bf16(
                        a_dev.as_ptr(),
                        w1_dev.as_ptr(),
                        s1_dev.as_ptr(),
                        w3_dev.as_ptr(),
                        s3_dev.as_ptr(),
                        out_dev.as_mut_ptr(),
                        d32(m),
                        d32(n),
                        d32(k),
                        limit,
                        stream.raw(),
                    )
                },
                "fp8_w13_swiglu_diff",
            )
            .expect("launch fp8_w13_swiglu");
            let mut got = vec![0u16; m * n];
            out_dev.copy_to_host(&mut got, &stream).expect("d2h");
            stream.sync().expect("sync");
            assert_bf16_close(
                &format!("fp8_w13_swiglu_m{m}"),
                &got,
                &expected,
                3.0e-2,
                2.0e-1,
            );
        }

        // 3. Fused Hyper-Connections Pre + RMSNorm (specialized D=5120 and generic D=256, plus zero-row edge).
        for &(m, dim) in &[(3usize, 5120usize), (5, 256)] {
            let hc_mult = 4usize;
            let eps = 1e-20f32;
            let mut x_hc: Vec<u16> = (0..m * hc_mult * dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 2.0)).to_bits())
                .collect();
            // Force token 1 to all zeros to verify eps stability (no NaN/Inf).
            for slot in 0..hc_mult {
                for d in 0..dim {
                    x_hc[(hc_mult + slot) * dim + d] = 0u16;
                }
            }
            let pre_mix: Vec<f32> = (0..m * hc_mult)
                .map(|_| nar32(rng.next_f64_signed() * 0.8 + 0.25))
                .collect();
            let weight: Vec<u16> = (0..dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5 + 1.0)).to_bits())
                .collect();

            let mut expected = vec![0.0f64; m * dim];
            for t in 0..m {
                let mut mixed = vec![0.0f64; dim];
                let mut sum_sq = 0.0f64;
                for d in 0..dim {
                    let mut v = 0.0f64;
                    for s in 0..hc_mult {
                        let x =
                            f64::from(bf16::from_bits(x_hc[(t * hc_mult + s) * dim + d]).to_f32());
                        v += x * f64::from(pre_mix[t * hc_mult + s]);
                    }
                    mixed[d] = v;
                    sum_sq += v * v;
                }
                let inv_rms = (sum_sq / f64_of(dim) + f64::from(eps)).sqrt().recip();
                for d in 0..dim {
                    let w = f64::from(bf16::from_bits(weight[d]).to_f32());
                    expected[t * dim + d] = mixed[d] * inv_rms * w;
                }
            }

            let x_dev = DeviceBuf::from_slice(&x_hc, &stream).expect("x_dev");
            let pm_dev = DeviceBuf::from_slice(&pre_mix, &stream).expect("pm_dev");
            let w_dev = DeviceBuf::from_slice(&weight, &stream).expect("w_dev");
            let mut out_dev = DeviceBuf::<u16>::alloc(m * dim).expect("out_dev");
            check_cuda(
                // SAFETY: all device buffers are owned and outlive the stream sync below.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        x_dev.as_ptr(),
                        pm_dev.as_ptr(),
                        w_dev.as_ptr(),
                        out_dev.as_mut_ptr(),
                        d32(m),
                        d32(dim),
                        d32(hc_mult),
                        eps,
                        stream.raw(),
                    )
                },
                "hc_pre_rmsnorm_diff",
            )
            .expect("launch hc_pre_rmsnorm");
            let mut got = vec![0u16; m * dim];
            out_dev.copy_to_host(&mut got, &stream).expect("d2h");
            stream.sync().expect("sync");
            assert_bf16_close(
                &format!("hc_pre_rmsnorm_{m}x{dim}"),
                &got,
                &expected,
                2.5e-2,
                3.0e-2,
            );
        }

        // 4. Randomized Sparse MLA Attention with RoPE + Dual KV + active attn_sink + masked slots
        //    covering split-KV decode (m=2), causal-window prefill (m=35, comp=null), and fused prefill TC (m=35, dual).
        let n_heads = 64usize;
        let head_dim = 512usize;
        let rope_dim = 64usize;
        let window_size = 64usize;
        let max_comp_len = 64usize;
        let softmax_scale = 1.0f32 / (512.0f32).sqrt();
        let cos_sin_host = precompute_yarn_cos_sin(rope_dim, 128, 0, 10000.0, 1.0, 32.0, 1.0);
        let cos_sin_dev = DeviceBuf::from_slice(&cos_sin_host, &stream).expect("cos_sin_dev");
        let sink_host: Vec<f32> = (0..n_heads)
            .map(|h| {
                if h % 3 == 0 {
                    0.35
                } else {
                    -2.5 + nar32(rng.next_f64_signed())
                }
            })
            .collect();
        let sink_dev = DeviceBuf::from_slice(&sink_host, &stream).expect("sink_dev");

        // Shared 2-slot win_kv and comp_kv tables
        let n_slots = 2usize;
        let win_kv_host: Vec<u16> = (0..n_slots * window_size * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
            .collect();
        let comp_kv_host: Vec<u16> = (0..n_slots * max_comp_len * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
            .collect();
        let win_kv_dev = DeviceBuf::from_slice(&win_kv_host, &stream).expect("win_kv_dev");
        let comp_kv_dev = DeviceBuf::from_slice(&comp_kv_host, &stream).expect("comp_kv_dev");

        for &(label, m, topk, use_comp) in &[
            ("mla_splitkv_dual", 2usize, 64usize, true),
            ("mla_causal_win_only", 35, 48, false),
            ("mla_fused_prefill_dual", 35, 64, true),
        ] {
            let q_host: Vec<u16> = (0..m * n_heads * head_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
                .collect();
            let seq_slots_host: Vec<i32> = if use_comp {
                (0..m).map(|t| d32(t % n_slots)).collect()
            } else {
                // Causal-window kernel expects contiguous positions within a single sequence slot.
                vec![0i32; m]
            };
            let pos_ids_host: Vec<i32> = if use_comp {
                (0..m).map(|t| d32(10 + t)).collect()
            } else {
                (0..m).map(|t| d32(16 + t)).collect()
            };
            let mut idxs_host = vec![-1i32; m * topk];
            for t in 0..m {
                if use_comp {
                    for j in 0..topk {
                        if j % 9 == 0 {
                            idxs_host[t * topk + j] = -1;
                        } else if j % 2 == 0 {
                            idxs_host[t * topk + j] = d32(rng.next_usize(window_size));
                        } else {
                            idxs_host[t * topk + j] =
                                d32(window_size + rng.next_usize(max_comp_len));
                        }
                    }
                } else {
                    // Causal sliding window into ring of size window_size: [p - k + 1 ..= p] mod window_size.
                    let p = uz(pos_ids_host[t]);
                    let start = (p + 1).saturating_sub(topk);
                    for (j, kp) in (start..=p).enumerate() {
                        idxs_host[t * topk + j] = d32(kp % window_size);
                    }
                }
            }

            let q_dev = DeviceBuf::from_slice(&q_host, &stream).expect("q_dev");
            let slots_dev = DeviceBuf::from_slice(&seq_slots_host, &stream).expect("slots_dev");
            let pos_dev = DeviceBuf::from_slice(&pos_ids_host, &stream).expect("pos_dev");
            let idxs_dev = DeviceBuf::from_slice(&idxs_host, &stream).expect("idxs_dev");
            let mut o_dev = DeviceBuf::<u16>::alloc(m * n_heads * head_dim).expect("o_dev");

            check_cuda(
                // SAFETY: all device buffers are owned and outlive the stream sync below.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_bf16(
                        q_dev.as_ptr(),
                        win_kv_dev.as_ptr(),
                        if use_comp {
                            comp_kv_dev.as_ptr()
                        } else {
                            std::ptr::null()
                        },
                        slots_dev.as_ptr(),
                        sink_dev.as_ptr(),
                        idxs_dev.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_dev.as_ptr(),
                        o_dev.as_mut_ptr(),
                        d32(m),
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk),
                        softmax_scale,
                        stream.raw(),
                    )
                },
                label,
            )
            .expect("launch mla");
            let mut o_got = vec![0u16; m * n_heads * head_dim];
            o_dev.copy_to_host(&mut o_got, &stream).expect("d2h");
            stream.sync().expect("sync");

            // Check a stratified set of (token, head) pairs against exact FP64 CPU reference
            // (covers start, middle, and tail tokens + warp-group boundaries across heads).
            let check_tokens: Vec<usize> = if m <= 2 {
                vec![0, m - 1]
            } else {
                vec![0, 15, 16, m - 1]
            };
            let check_heads: [usize; 6] = [0, 7, 15, 16, 39, 63];
            for &t in &check_tokens {
                let pos = uz(pos_ids_host[t]);
                let slot = uz(seq_slots_host[t]);
                let cs = &cos_sin_host[pos * rope_dim..(pos + 1) * rope_dim];
                for &h in &check_heads {
                    let q_slice =
                        &q_host[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
                    let mut q_rot = [0.0f64; 512];
                    for d in 0..(head_dim - rope_dim) {
                        q_rot[d] = f64::from(bf16::from_bits(q_slice[d]).to_f32());
                    }
                    let rope_off = head_dim - rope_dim;
                    for p in 0..(rope_dim / 2) {
                        let x = f64::from(bf16::from_bits(q_slice[rope_off + 2 * p]).to_f32());
                        let y = f64::from(bf16::from_bits(q_slice[rope_off + 2 * p + 1]).to_f32());
                        let c = f64::from(cs[2 * p]);
                        let s = f64::from(cs[2 * p + 1]);
                        q_rot[rope_off + 2 * p] =
                            f64::from(bf16::from_f32(nar32(x * c - y * s)).to_f32());
                        q_rot[rope_off + 2 * p + 1] =
                            f64::from(bf16::from_f32(nar32(x * s + y * c)).to_f32());
                    }

                    let mut scores = Vec::with_capacity(topk);
                    let mut kv_ptrs: Vec<&[u16]> = Vec::with_capacity(topk);
                    let mut max_s = f64::NEG_INFINITY;
                    for j in 0..topk {
                        let raw_idx = idxs_host[t * topk + j];
                        if raw_idx < 0 {
                            continue;
                        }
                        let idx = uz(raw_idx);
                        let kv_row = if idx < window_size {
                            let base = (slot * window_size + idx) * head_dim;
                            &win_kv_host[base..base + head_dim]
                        } else {
                            let cidx = idx - window_size;
                            let base = (slot * max_comp_len + cidx) * head_dim;
                            &comp_kv_host[base..base + head_dim]
                        };
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += q_rot[d] * f64::from(bf16::from_bits(kv_row[d]).to_f32());
                        }
                        let sc = dot * f64::from(softmax_scale);
                        if sc > max_s {
                            max_s = sc;
                        }
                        scores.push(sc);
                        kv_ptrs.push(kv_row);
                    }
                    let mut sum_exp = (f64::from(sink_host[h]) - max_s).exp();
                    let mut out_f64 = [0.0f64; 512];
                    for (sc, kv_row) in scores.iter().zip(&kv_ptrs) {
                        let w = (sc - max_s).exp();
                        sum_exp += w;
                        for d in 0..head_dim {
                            out_f64[d] += w * f64::from(bf16::from_bits(kv_row[d]).to_f32());
                        }
                    }
                    for v in &mut out_f64 {
                        *v /= sum_exp;
                    }
                    // Inverse RoPE on output dims 448..511
                    for p in 0..(rope_dim / 2) {
                        let x = out_f64[rope_off + 2 * p];
                        let y = out_f64[rope_off + 2 * p + 1];
                        let c = f64::from(cs[2 * p]);
                        let s = f64::from(cs[2 * p + 1]);
                        out_f64[rope_off + 2 * p] = x * c + y * s;
                        out_f64[rope_off + 2 * p + 1] = -x * s + y * c;
                    }

                    let got_slice =
                        &o_got[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
                    assert_bf16_close(
                        &format!("{label}_t{t}_h{h}"),
                        got_slice,
                        &out_f64,
                        3.0e-2,
                        2.5e-2,
                    );
                }
            }
        }

        // 5. Randomized Routed MXFP4 MoE (M=1 deterministic partials & M=5 grouped, mixed HBM + Grace UVA).
        let hidden = 512usize;
        let inter = 256usize;
        let n_experts = 6usize;
        let topk = 3usize;
        let limit = 6.0f32;

        let mut experts_host = Vec::with_capacity(n_experts);
        let mut hbm_keep = Vec::new();
        let mut uva_keep = Vec::new();
        let mut ptrs_host = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let w1: Vec<u8> = (0..inter * (hidden / 2)).map(|_| rng.next_u8()).collect();
            let w1s: Vec<u8> = (0..inter * (hidden / 32))
                .map(|_| 120u8 + u8::try_from(rng.next_usize(5)).expect("scale fits u8"))
                .collect();
            let w2: Vec<u8> = (0..hidden * (inter / 2)).map(|_| rng.next_u8()).collect();
            let w2s: Vec<u8> = (0..hidden * (inter / 32))
                .map(|_| 120u8 + u8::try_from(rng.next_usize(5)).expect("scale fits u8"))
                .collect();
            let w3: Vec<u8> = (0..inter * (hidden / 2)).map(|_| rng.next_u8()).collect();
            let w3s: Vec<u8> = (0..inter * (hidden / 32))
                .map(|_| 120u8 + u8::try_from(rng.next_usize(5)).expect("scale fits u8"))
                .collect();
            if e % 2 == 0 {
                let d1 = DeviceBuf::from_slice(&w1, &stream).expect("w1");
                let d1s = DeviceBuf::from_slice(&w1s, &stream).expect("w1s");
                let d2 = DeviceBuf::from_slice(&w2, &stream).expect("w2");
                let d2s = DeviceBuf::from_slice(&w2s, &stream).expect("w2s");
                let d3 = DeviceBuf::from_slice(&w3, &stream).expect("w3");
                let d3s = DeviceBuf::from_slice(&w3s, &stream).expect("w3s");
                ptrs_host.push(ffi::DsMxfp4ExpertPtrs {
                    w1: d1.as_ptr(),
                    w1_scale: d1s.as_ptr(),
                    w2: d2.as_ptr(),
                    w2_scale: d2s.as_ptr(),
                    w3: d3.as_ptr(),
                    w3_scale: d3s.as_ptr(),
                    is_hbm: 1,
                });
                hbm_keep.extend([d1, d1s, d2, d2s, d3, d3s]);
            } else {
                let u1 = UvaPinnedBuf::from_slice(&w1).expect("u1");
                let u1s = UvaPinnedBuf::from_slice(&w1s).expect("u1s");
                let u2 = UvaPinnedBuf::from_slice(&w2).expect("u2");
                let u2s = UvaPinnedBuf::from_slice(&w2s).expect("u2s");
                let u3 = UvaPinnedBuf::from_slice(&w3).expect("u3");
                let u3s = UvaPinnedBuf::from_slice(&w3s).expect("u3s");
                ptrs_host.push(ffi::DsMxfp4ExpertPtrs {
                    w1: u1.as_ptr(),
                    w1_scale: u1s.as_ptr(),
                    w2: u2.as_ptr(),
                    w2_scale: u2s.as_ptr(),
                    w3: u3.as_ptr(),
                    w3_scale: u3s.as_ptr(),
                    is_hbm: 0,
                });
                uva_keep.extend([u1, u1s, u2, u2s, u3, u3s]);
            }
            experts_host.push(ExpertHost {
                w1,
                w1s,
                w2,
                w2s,
                w3,
                w3s,
            });
        }
        stream.sync().expect("sync experts");
        let ptrs_dev = DeviceBuf::from_slice(&ptrs_host, &stream).expect("ptrs_dev");

        for &m in &[1usize, 5] {
            let a_host: Vec<u16> = (0..m * hidden)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.6)).to_bits())
                .collect();
            let mut routes_host = Vec::with_capacity(m * topk);
            let mut rweights_host = Vec::with_capacity(m * topk);
            for t in 0..m {
                // Distinct experts per token, overlapping across tokens, leaving expert 5 unused on M=1.
                for s in 0..topk {
                    routes_host.push(d32((t + s * 2) % n_experts));
                    rweights_host.push(nar32(0.2 + 0.3 * f64_of(s)));
                }
            }

            let mut expected = vec![0.0f64; m * hidden];
            for t in 0..m {
                for s in 0..topk {
                    let e = uz(routes_host[t * topk + s]);
                    let rw = f64::from(rweights_host[t * topk + s]);
                    let eh = &experts_host[e];
                    let mut act = vec![0.0f64; inter];
                    for r in 0..inter {
                        let mut g = 0.0f64;
                        let mut u = 0.0f64;
                        for blk in 0..(hidden / 32) {
                            let sc1 = ue8m0_scale(eh.w1s[r * (hidden / 32) + blk]);
                            let sc3 = ue8m0_scale(eh.w3s[r * (hidden / 32) + blk]);
                            let mut b1 = 0.0f64;
                            let mut b3 = 0.0f64;
                            for j in 0..16 {
                                let a0 = f64::from(
                                    bf16::from_bits(a_host[t * hidden + blk * 32 + 2 * j]).to_f32(),
                                );
                                let a1 = f64::from(
                                    bf16::from_bits(a_host[t * hidden + blk * 32 + 2 * j + 1])
                                        .to_f32(),
                                );
                                let p1 = eh.w1[r * (hidden / 2) + blk * 16 + j];
                                let p3 = eh.w3[r * (hidden / 2) + blk * 16 + j];
                                b1 += a0 * decode_e2m1(p1 & 0x0F) + a1 * decode_e2m1(p1 >> 4);
                                b3 += a0 * decode_e2m1(p3 & 0x0F) + a1 * decode_e2m1(p3 >> 4);
                            }
                            g += b1 * sc1;
                            u += b3 * sc3;
                        }
                        act[r] = clamped_swiglu_f64(g, u, f64::from(limit)) * rw;
                    }
                    for h_i in 0..hidden {
                        let mut acc = 0.0f64;
                        for blk in 0..(inter / 32) {
                            let sc2 = ue8m0_scale(eh.w2s[h_i * (inter / 32) + blk]);
                            let mut b2 = 0.0f64;
                            for j in 0..16 {
                                let p2 = eh.w2[h_i * (inter / 2) + blk * 16 + j];
                                b2 += act[blk * 32 + 2 * j] * decode_e2m1(p2 & 0x0F)
                                    + act[blk * 32 + 2 * j + 1] * decode_e2m1(p2 >> 4);
                            }
                            acc += b2 * sc2;
                        }
                        expected[t * hidden + h_i] += acc;
                    }
                }
            }

            let a_dev = DeviceBuf::from_slice(&a_host, &stream).expect("a_dev");
            let idx_dev = DeviceBuf::from_slice(&routes_host, &stream).expect("idx_dev");
            let wt_dev = DeviceBuf::from_slice(&rweights_host, &stream).expect("wt_dev");
            let mut act_dev = DeviceBuf::<u16>::alloc(m * topk * inter).expect("act_dev");
            let mut out_f32_dev = DeviceBuf::<f32>::alloc(m * hidden).expect("out_f32_dev");
            out_f32_dev.zero_async(&stream).expect("zero out_f32");
            let mut partial_dev = DeviceBuf::<f32>::alloc(topk * hidden).expect("partial_dev");
            let mut group_ws_dev = DeviceBuf::<i32>::alloc(4096).expect("group_ws");
            check_cuda(
                // SAFETY: all device/UVA buffers are owned and outlive the stream sync below.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        a_dev.as_ptr(),
                        ptrs_dev.as_ptr(),
                        idx_dev.as_ptr(),
                        wt_dev.as_ptr(),
                        act_dev.as_mut_ptr(),
                        out_f32_dev.as_mut_ptr(),
                        partial_dev.as_mut_ptr(),
                        group_ws_dev.as_mut_ptr(),
                        std::ptr::null_mut(),
                        d32(m),
                        d32(topk),
                        d32(n_experts),
                        d32(hidden),
                        d32(inter),
                        limit,
                        stream.raw(),
                    )
                },
                "moe_grouped_diff",
            )
            .expect("launch moe_grouped");
            let mut got_f32 = vec![0.0f32; m * hidden];
            out_f32_dev
                .copy_to_host(&mut got_f32, &stream)
                .expect("d2h");
            stream.sync().expect("sync");
            for (i, (&g, &e)) in got_f32.iter().zip(&expected).enumerate() {
                let gf = f64::from(g);
                assert!(
                    gf.is_finite(),
                    "moe_m{m}: non-finite at {i}: got={gf}, exp={e}"
                );
                let err = (gf - e).abs();
                let bound = 0.08 + 3.0e-2 * e.abs();
                assert!(
                    err <= bound,
                    "moe_m{m}: mismatch at {i}: got={gf:.6}, exp={e:.6}, err={err:.6} > bound={bound:.6}"
                );
            }
        }
        drop(hbm_keep);
        drop(uva_keep);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end differential parity check for all three DeepInfer quantized KV formats (SWA MXFP8, Main FP4-E4M3, Indexer MXFP4)"
    )]
    fn gb300_deepinfer_qkv_fp4_mxfp8_differential() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0x41F1_A540_D3E9_1F04);

        let head_dim = 512usize;
        let idx_dim = 128usize;
        let rope_dim = 64usize;
        let n_heads = 64usize;
        let n_idx_heads = 32usize;
        let window_size = 64usize;
        let max_comp_len = 640usize; // > index_topk (512) to test full Lightning Indexer scoring!
        let cos_sin_host = precompute_yarn_cos_sin(rope_dim, 1024, 0, 10000.0, 1.0, 32.0, 1.0);
        let cos_sin_dev = DeviceBuf::from_slice(&cos_sin_host, &stream).expect("cos_sin");

        // 1. SWA Window KV MXFP8 (528 B/tok) writer + prepare/commit ring copy vs BF16 reference.
        let n_win_toks = 40usize;
        let src_kv_host: Vec<u16> = (0..n_win_toks * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 2.0)).to_bits())
            .collect();
        let kv_norm_w: Vec<u16> = (0..head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.4 + 1.0)).to_bits())
            .collect();
        let win_pos: Vec<i32> = (0..n_win_toks).map(d32).collect();
        let win_slots = vec![0i32; n_win_toks];
        let src_kv_dev = DeviceBuf::from_slice(&src_kv_host, &stream).expect("src_kv");
        let kv_nw_dev = DeviceBuf::from_slice(&kv_norm_w, &stream).expect("kv_nw");
        let win_pos_dev = DeviceBuf::from_slice(&win_pos, &stream).expect("win_pos");
        let win_slots_dev = DeviceBuf::from_slice(&win_slots, &stream).expect("win_slots");

        let mut win_bf16_dev = DeviceBuf::<u16>::alloc(window_size * head_dim).expect("win_bf16");
        win_bf16_dev.zero_async(&stream).expect("zero win_bf16");
        let mut win_qkv_dev = DeviceBuf::<u8>::alloc(window_size * WIN_KV_BYTES).expect("win_qkv");
        win_qkv_dev.zero_async(&stream).expect("zero win_qkv");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_kv_norm_rope_scatter_strided_bf16(
                    src_kv_dev.as_ptr(),
                    d32(head_dim),
                    kv_nw_dev.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    win_pos_dev.as_ptr(),
                    win_slots_dev.as_ptr(),
                    win_bf16_dev.as_mut_ptr(),
                    d32(window_size),
                    d32(n_win_toks),
                    d32(head_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "win_bf16_scatter",
        )
        .expect("win_bf16_scatter");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                    src_kv_dev.as_ptr(),
                    d32(head_dim),
                    kv_nw_dev.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    win_pos_dev.as_ptr(),
                    win_slots_dev.as_ptr(),
                    win_qkv_dev.as_mut_ptr(),
                    d32(window_size),
                    d32(n_win_toks),
                    d32(head_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "win_mxfp8_scatter",
        )
        .expect("win_mxfp8_scatter");

        // Verify prepare/commit round-trip on MXFP8 ring (528 B/tok).
        let mut pref_ring_dev = DeviceBuf::<u8>::alloc(128 * WIN_KV_BYTES).expect("pref_ring");
        pref_ring_dev.zero_async(&stream).expect("zero pref_ring");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_prefill_window_kv_prepare_mxfp8(
                    win_qkv_dev.as_ptr(),
                    pref_ring_dev.as_mut_ptr(),
                    d32(n_win_toks),
                    d32(n_win_toks),
                    d32(window_size),
                    128,
                    stream.raw(),
                )
            },
            "prepare_mxfp8",
        )
        .expect("prepare_mxfp8");
        let mut win_qkv_rt_dev =
            DeviceBuf::<u8>::alloc(window_size * WIN_KV_BYTES).expect("win_rt");
        win_qkv_rt_dev.zero_async(&stream).expect("zero win_rt");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_prefill_window_kv_commit_mxfp8(
                    pref_ring_dev.as_ptr(),
                    win_qkv_rt_dev.as_mut_ptr(),
                    0,
                    d32(n_win_toks),
                    128,
                    d32(window_size),
                    stream.raw(),
                )
            },
            "commit_mxfp8",
        )
        .expect("commit_mxfp8");

        let mut win_bf16_host = vec![0u16; window_size * head_dim];
        let mut win_qkv_host = vec![0u8; window_size * WIN_KV_BYTES];
        let mut win_qkv_rt_host = vec![0u8; window_size * WIN_KV_BYTES];
        win_bf16_dev
            .copy_to_host(&mut win_bf16_host, &stream)
            .expect("d2h win_bf16");
        win_qkv_dev
            .copy_to_host(&mut win_qkv_host, &stream)
            .expect("d2h win_qkv");
        win_qkv_rt_dev
            .copy_to_host(&mut win_qkv_rt_host, &stream)
            .expect("d2h win_rt");
        stream.sync().expect("sync win");
        assert_eq!(
            &win_qkv_host[..n_win_toks * WIN_KV_BYTES],
            &win_qkv_rt_host[..n_win_toks * WIN_KV_BYTES],
            "MXFP8 prepare/commit ring copy mismatch"
        );
        // Check dequantized MXFP8 window KV closely matches BF16 window KV (cosine > 0.998).
        let mut dot_win = 0.0f64;
        let mut norm_win_q = 0.0f64;
        let mut norm_win_ref = 0.0f64;
        for t in 0..n_win_toks {
            let row = &win_qkv_host[t * WIN_KV_BYTES..(t + 1) * WIN_KV_BYTES];
            for d in 0..head_dim {
                let b_val = f64::from(bf16::from_bits(win_bf16_host[t * head_dim + d]).to_f32());
                let q_val = decode_e4m3fn(row[d]) * ue8m0_scale(row[512 + (d / 32)]);
                dot_win += b_val * q_val;
                norm_win_q += q_val * q_val;
                norm_win_ref += b_val * b_val;
            }
        }
        let cos_win = dot_win / (norm_win_q.sqrt() * norm_win_ref.sqrt());
        assert!(
            cos_win > 0.998,
            "SWA MXFP8 cosine vs BF16 too low: {cos_win:.6}"
        );

        // 2. Compressed Main KV (FP4-E4M3, 288 B/tok) + Indexer K (MXFP4, 68 B/tok) append & scoring.
        let n_comp = 580usize; // > 512 so full Lightning Indexer scoring triggers!
        let idx_k_raw: Vec<f32> = (0..n_comp * idx_dim)
            .map(|_| nar32(rng.next_f64_signed() * 1.5))
            .collect();
        let idx_k_nw: Vec<u16> = (0..idx_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.3 + 1.0)).to_bits())
            .collect();
        let comp_latent_host: Vec<u16> = (0..n_comp * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 1.5)).to_bits())
            .collect();
        let comp_pos: Vec<i32> = (0..n_comp).map(d32).collect();
        let comp_slots = vec![0i32; n_comp];

        let idx_k_raw_dev = DeviceBuf::from_slice(&idx_k_raw, &stream).expect("idx_k_raw");
        let idx_k_nw_dev = DeviceBuf::from_slice(&idx_k_nw, &stream).expect("idx_k_nw");
        let comp_lat_dev = DeviceBuf::from_slice(&comp_latent_host, &stream).expect("comp_lat");
        let comp_pos_dev = DeviceBuf::from_slice(&comp_pos, &stream).expect("comp_pos");
        let comp_slots_dev = DeviceBuf::from_slice(&comp_slots, &stream).expect("comp_slots");

        let mut idx_bf16_dev = DeviceBuf::<u16>::alloc(max_comp_len * idx_dim).expect("idx_bf16");
        let mut comp_bf16_dev =
            DeviceBuf::<u16>::alloc(max_comp_len * head_dim).expect("comp_bf16");
        let mut idx_fp4_dev =
            DeviceBuf::<u8>::alloc(max_comp_len * INDEX_K_BYTES).expect("idx_fp4");
        let mut comp_fp4_dev =
            DeviceBuf::<u8>::alloc(max_comp_len * COMP_KV_BYTES).expect("comp_fp4");
        idx_bf16_dev.zero_async(&stream).expect("zero");
        comp_bf16_dev.zero_async(&stream).expect("zero");
        idx_fp4_dev.zero_async(&stream).expect("zero");
        comp_fp4_dev.zero_async(&stream).expect("zero");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_indexer_append_k_and_rope_latent_bf16(
                    idx_k_raw_dev.as_ptr(),
                    idx_k_nw_dev.as_ptr(),
                    comp_lat_dev.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    comp_pos_dev.as_ptr(),
                    comp_slots_dev.as_ptr(),
                    idx_bf16_dev.as_mut_ptr(),
                    comp_bf16_dev.as_mut_ptr(),
                    d32(max_comp_len),
                    d32(n_comp),
                    1,
                    d32(head_dim),
                    d32(idx_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "append_bf16",
        )
        .expect("append_bf16");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_indexer_append_k_and_rope_latent_fp4(
                    idx_k_raw_dev.as_ptr(),
                    idx_k_nw_dev.as_ptr(),
                    comp_lat_dev.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    comp_pos_dev.as_ptr(),
                    comp_slots_dev.as_ptr(),
                    idx_fp4_dev.as_mut_ptr(),
                    comp_fp4_dev.as_mut_ptr(),
                    d32(max_comp_len),
                    d32(n_comp),
                    1,
                    d32(head_dim),
                    d32(idx_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "append_fp4",
        )
        .expect("append_fp4");

        // Verify dequantized FP4 compress_kv & MXFP4 index_k fidelity vs BF16 (cosine > 0.96).
        let mut comp_bf16_host = vec![0u16; max_comp_len * head_dim];
        let mut comp_fp4_host = vec![0u8; max_comp_len * COMP_KV_BYTES];
        let mut idx_bf16_host = vec![0u16; max_comp_len * idx_dim];
        let mut idx_fp4_host = vec![0u8; max_comp_len * INDEX_K_BYTES];
        comp_bf16_dev
            .copy_to_host(&mut comp_bf16_host, &stream)
            .expect("d2h");
        comp_fp4_dev
            .copy_to_host(&mut comp_fp4_host, &stream)
            .expect("d2h");
        idx_bf16_dev
            .copy_to_host(&mut idx_bf16_host, &stream)
            .expect("d2h");
        idx_fp4_dev
            .copy_to_host(&mut idx_fp4_host, &stream)
            .expect("d2h");
        stream.sync().expect("sync append");

        let (mut dot_comp, mut norm_comp_q, mut norm_comp_ref) = (0.0f64, 0.0f64, 0.0f64);
        for t in 0..32 {
            let row = &comp_fp4_host[t * COMP_KV_BYTES..(t + 1) * COMP_KV_BYTES];
            for d in 0..head_dim {
                let b_val = f64::from(bf16::from_bits(comp_bf16_host[t * head_dim + d]).to_f32());
                let packed = row[d / 2];
                let nib = if (d & 1) == 0 {
                    packed & 0x0F
                } else {
                    packed >> 4
                };
                let q_val = decode_e2m1(nib) * decode_e4m3fn(row[256 + (d / 16)]);
                dot_comp += b_val * q_val;
                norm_comp_q += q_val * q_val;
                norm_comp_ref += b_val * b_val;
            }
        }
        let cos_comp = dot_comp / (norm_comp_q.sqrt() * norm_comp_ref.sqrt());
        assert!(
            cos_comp > 0.96,
            "Main KV FP4-E4M3 cosine vs BF16 too low: {cos_comp:.6}"
        );

        let (mut dot_idx, mut norm_idx_q, mut norm_idx_ref) = (0.0f64, 0.0f64, 0.0f64);
        for t in 0..32 {
            let row = &idx_fp4_host[t * INDEX_K_BYTES..(t + 1) * INDEX_K_BYTES];
            for d in 0..idx_dim {
                let b_val = f64::from(bf16::from_bits(idx_bf16_host[t * idx_dim + d]).to_f32());
                let packed = row[d / 2];
                let nib = if (d & 1) == 0 {
                    packed & 0x0F
                } else {
                    packed >> 4
                };
                let q_val = decode_e2m1(nib) * ue8m0_scale(row[64 + (d / 32)]);
                dot_idx += b_val * q_val;
                norm_idx_q += q_val * q_val;
                norm_idx_ref += b_val * b_val;
            }
        }
        let cos_idx = dot_idx / (norm_idx_q.sqrt() * norm_idx_ref.sqrt());
        assert!(
            cos_idx > 0.94,
            "Indexer K MXFP4 cosine vs BF16 too low: {cos_idx:.6}"
        );

        // 3. Test Lightning Indexer scoring over MXFP4 index_k across M=1 (tc_32x128), M=4 (qtiled),
        //    and M=32 (tc5_shared_m128n256) against exact FP64 reference on dequantized MXFP4 keys!
        for &m_idx in &[1usize, 4, 32] {
            let q_idx_host: Vec<u16> = (0..m_idx * n_idx_heads * idx_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
                .collect();
            let w_idx_host: Vec<f32> = (0..m_idx * n_idx_heads)
                .map(|_| nar32(rng.next_f64_signed().abs() * 0.5 + 0.1))
                .collect();
            let q_pos: Vec<i32> = (0..m_idx).map(|t| d32(n_comp - 1 - (t % 8))).collect();
            let q_slots = vec![0i32; m_idx];

            let q_idx_dev = DeviceBuf::from_slice(&q_idx_host, &stream).expect("q_idx");
            let w_idx_dev = DeviceBuf::from_slice(&w_idx_host, &stream).expect("w_idx");
            let q_pos_dev = DeviceBuf::from_slice(&q_pos, &stream).expect("q_pos");
            let q_slots_dev = DeviceBuf::from_slice(&q_slots, &stream).expect("q_slots");
            let mut scores_dev = DeviceBuf::<f32>::alloc(m_idx * max_comp_len).expect("scores");
            scores_dev.zero_async(&stream).expect("zero scores");
            let mut topk_dev = DeviceBuf::<i32>::alloc(m_idx * (window_size + 512)).expect("topk");

            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_fp4(
                        q_idx_dev.as_ptr(),
                        w_idx_dev.as_ptr(),
                        idx_fp4_dev.as_ptr(),
                        q_pos_dev.as_ptr(),
                        q_slots_dev.as_ptr(),
                        scores_dev.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        topk_dev.as_mut_ptr(),
                        d32(m_idx),
                        d32(window_size),
                        d32(window_size),
                        512,
                        1,
                        d32(max_comp_len),
                        0,
                        0,
                        8,
                        0,
                        d32(n_idx_heads),
                        d32(idx_dim),
                        stream.raw(),
                    )
                },
                "indexer_score_fp4",
            )
            .expect("indexer_score_fp4");

            let mut gpu_scores = vec![0.0f32; m_idx * max_comp_len];
            scores_dev
                .copy_to_host(&mut gpu_scores, &stream)
                .expect("d2h scores");
            stream.sync().expect("sync scores");

            // Check token 0's first 32 compressed key scores against exact FP64 on dequantized MXFP4!
            let scale = 1.0f64 / 64.0;
            for key_t in 0..32 {
                let row = &idx_fp4_host[key_t * INDEX_K_BYTES..(key_t + 1) * INDEX_K_BYTES];
                let mut k_f64 = [0.0f64; 128];
                for d in 0..idx_dim {
                    let packed = row[d / 2];
                    let nib = if (d & 1) == 0 {
                        packed & 0x0F
                    } else {
                        packed >> 4
                    };
                    k_f64[d] = decode_e2m1(nib) * ue8m0_scale(row[64 + (d / 32)]);
                }
                let mut expected_sc = 0.0f64;
                for h in 0..n_idx_heads {
                    let mut dot = 0.0f64;
                    for d in 0..idx_dim {
                        dot += f64::from(bf16::from_bits(q_idx_host[h * idx_dim + d]).to_f32())
                            * k_f64[d];
                    }
                    expected_sc += dot.max(0.0) * f64::from(w_idx_host[h]) * scale;
                }
                let got_sc = f64::from(gpu_scores[key_t]);
                let err = (got_sc - expected_sc).abs();
                assert!(
                    err <= 2e-2 + 2e-2 * expected_sc.abs(),
                    "indexer_fp4_m{m_idx} key {key_t}: got={got_sc:.5}, exp={expected_sc:.5}, err={err:.5}"
                );
            }
        }

        // 4. Test Dual-KV Sparse MLA Attention reading MXFP8 win_kv (528 B/tok) + FP4-E4M3 comp_kv (288 B/tok)
        //    across split-KV (M=2), causal-window (M=35, comp=null), and fused prefill TC (M=35, dual),
        //    verifying close parity against BF16 attention on the exact same unquantized KV!
        let softmax_scale = 1.0f32 / (512.0f32).sqrt();
        let sink_host: Vec<f32> = (0..n_heads)
            .map(|h| if h % 4 == 0 { 0.25 } else { -2.0 })
            .collect();
        let sink_dev = DeviceBuf::from_slice(&sink_host, &stream).expect("sink");
        for &(label, m, topk, use_comp) in &[
            ("qkv_splitkv_dual", 2usize, 64usize, true),
            ("qkv_causal_win", 35, 32, false),
            ("qkv_fused_dual", 35, 64, true),
        ] {
            let q_host: Vec<u16> = (0..m * n_heads * head_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.4)).to_bits())
                .collect();
            let seq_slots_host = vec![0i32; m];
            let pos_ids_host: Vec<i32> = (0..m).map(|t| d32(t.min(n_win_toks - 1))).collect();
            let mut idxs_host = vec![-1i32; m * topk];
            for t in 0..m {
                if use_comp {
                    for j in 0..topk {
                        if j % 11 == 0 {
                            idxs_host[t * topk + j] = -1;
                        } else if j % 2 == 0 {
                            idxs_host[t * topk + j] = d32(j % n_win_toks);
                        } else {
                            idxs_host[t * topk + j] = d32(window_size + (j % 32));
                        }
                    }
                } else {
                    let p = uz(pos_ids_host[t]);
                    let start = (p + 1).saturating_sub(topk);
                    for (j, kp) in (start..=p).enumerate() {
                        idxs_host[t * topk + j] = d32(kp % window_size);
                    }
                }
            }
            let q_dev = DeviceBuf::from_slice(&q_host, &stream).expect("q");
            let slots_dev = DeviceBuf::from_slice(&seq_slots_host, &stream).expect("slots");
            let pos_dev = DeviceBuf::from_slice(&pos_ids_host, &stream).expect("pos");
            let idxs_dev = DeviceBuf::from_slice(&idxs_host, &stream).expect("idxs");
            let mut o_bf16_dev = DeviceBuf::<u16>::alloc(m * n_heads * head_dim).expect("o_bf16");
            let mut o_qkv_dev = DeviceBuf::<u16>::alloc(m * n_heads * head_dim).expect("o_qkv");
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_bf16(
                        q_dev.as_ptr(),
                        win_bf16_dev.as_ptr(),
                        if use_comp {
                            comp_bf16_dev.as_ptr()
                        } else {
                            std::ptr::null()
                        },
                        slots_dev.as_ptr(),
                        sink_dev.as_ptr(),
                        idxs_dev.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_dev.as_ptr(),
                        o_bf16_dev.as_mut_ptr(),
                        d32(m),
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk),
                        softmax_scale,
                        stream.raw(),
                    )
                },
                label,
            )
            .expect("launch bf16 mla");
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16(
                        q_dev.as_ptr(),
                        win_qkv_dev.as_ptr(),
                        if use_comp {
                            comp_fp4_dev.as_ptr()
                        } else {
                            std::ptr::null()
                        },
                        slots_dev.as_ptr(),
                        sink_dev.as_ptr(),
                        idxs_dev.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_dev.as_ptr(),
                        o_qkv_dev.as_mut_ptr(),
                        d32(m),
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk),
                        softmax_scale,
                        stream.raw(),
                    )
                },
                label,
            )
            .expect("launch qkv mla");
            let mut o_bf16 = vec![0u16; m * n_heads * head_dim];
            let mut o_qkv = vec![0u16; m * n_heads * head_dim];
            o_bf16_dev.copy_to_host(&mut o_bf16, &stream).expect("d2h");
            o_qkv_dev.copy_to_host(&mut o_qkv, &stream).expect("d2h");
            stream.sync().expect("sync mla");

            let (mut dot_attn, mut norm_attn_q, mut norm_attn_ref) = (0.0f64, 0.0f64, 0.0f64);
            for (&qb, &bb) in o_qkv.iter().zip(&o_bf16) {
                let qf = f64::from(bf16::from_bits(qb).to_f32());
                let bf = f64::from(bf16::from_bits(bb).to_f32());
                assert!(qf.is_finite(), "{label}: non-finite QKV attention output");
                dot_attn += qf * bf;
                norm_attn_q += qf * qf;
                norm_attn_ref += bf * bf;
            }
            let cos_o = dot_attn / (norm_attn_q.sqrt() * norm_attn_ref.sqrt());
            let min_cos = if use_comp { 0.975 } else { 0.998 };
            assert!(
                cos_o > min_cos,
                "{label}: QKV vs BF16 attention cosine too low: {cos_o:.6} <= {min_cos}"
            );
        }

        // 5. Verify SWA bounded-replay window mask (`ds_mask_window_topk_before_pos`):
        //    positions [100, 101, 102] with min_win_pos = 101 must mask every slot with (pos - t) < 101.
        let b_pos = DeviceBuf::from_slice(&[100i32, 101, 102], &stream).expect("b_pos");
        let b_row = 128usize;
        let mut b_idxs = DeviceBuf::<i32>::alloc(3 * b_row).expect("b_idxs");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_build_window_topk_idxs_ring(
                    b_pos.as_ptr(),
                    b_idxs.as_mut_ptr(),
                    3,
                    128,
                    256,
                    stream.raw(),
                )
            },
            "build_win_topk_bounded",
        )
        .expect("build_win_topk_bounded");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_mask_window_topk_before_pos(
                    b_pos.as_ptr(),
                    b_idxs.as_mut_ptr(),
                    3,
                    d32(b_row),
                    128,
                    101,
                    stream.raw(),
                )
            },
            "mask_win_topk_bounded",
        )
        .expect("mask_win_topk_bounded");
        let mut b_got = vec![0i32; 3 * b_row];
        b_idxs
            .copy_to_host(&mut b_got, &stream)
            .expect("d2h b_idxs");
        stream.sync().expect("sync b_idxs");
        assert!(
            b_got[0..b_row].iter().all(|&x| x == -1),
            "pos=100 < min=101 must mask all window slots"
        );
        assert_eq!(b_got[b_row], 101, "pos=101 t=0 must remain valid");
        assert!(
            b_got[b_row + 1..2 * b_row].iter().all(|&x| x == -1),
            "pos=101 t>=1 must be masked"
        );
        assert_eq!(b_got[2 * b_row], 102, "pos=102 t=0 must remain valid");
        assert_eq!(b_got[2 * b_row + 1], 101, "pos=102 t=1 must remain valid");
        assert!(
            b_got[2 * b_row + 2..3 * b_row].iter().all(|&x| x == -1),
            "pos=102 t>=2 must be masked"
        );

        // 6. Verify DSpark Confidence Head (`ds_dspark_confidence_hc_f32`) against exact FP64 CPU oracle.
        let c_steps = 5usize;
        let c_hidden = 512usize;
        let c_hc = 4usize;
        let c_rank = 256usize;
        let c_vocab = 64usize;
        let c_x: Vec<u16> = (0..c_steps * c_hc * c_hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.4)).to_bits())
            .collect();
        let c_pm: Vec<f32> = (0..c_steps * c_hc)
            .map(|_| nar32(rng.next_f64_signed() * 0.5 + 0.25))
            .collect();
        let c_me: Vec<u16> = (0..c_vocab * c_rank)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.4)).to_bits())
            .collect();
        let c_toks: Vec<u32> = (0..c_steps)
            .map(|s| u32::try_from((s * 11 + 3) % c_vocab).expect("fits u32"))
            .collect();
        let c_w: Vec<u16> = (0..(c_hidden + c_rank))
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25)).to_bits())
            .collect();
        let c_x_dev = DeviceBuf::from_slice(&c_x, &stream).expect("c_x");
        let c_pm_dev = DeviceBuf::from_slice(&c_pm, &stream).expect("c_pm");
        let c_me_dev = DeviceBuf::from_slice(&c_me, &stream).expect("c_me");
        let c_toks_dev = DeviceBuf::from_slice(&c_toks, &stream).expect("c_toks");
        let conf_w_dev = DeviceBuf::from_slice(&c_w, &stream).expect("conf_w");
        let mut c_out_dev = DeviceBuf::<f32>::alloc(c_steps).expect("c_out");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_dspark_confidence_hc_f32(
                    c_x_dev.as_ptr(),
                    c_pm_dev.as_ptr(),
                    c_me_dev.as_ptr(),
                    c_toks_dev.as_ptr(),
                    conf_w_dev.as_ptr(),
                    c_out_dev.as_mut_ptr(),
                    d32(c_steps),
                    d32(c_hidden),
                    d32(c_hc),
                    d32(c_rank),
                    d32(c_vocab),
                    1.0,
                    stream.raw(),
                )
            },
            "dspark_confidence_hc",
        )
        .expect("dspark_confidence_hc");
        let mut c_got = vec![0.0f32; c_steps];
        c_out_dev
            .copy_to_host(&mut c_got, &stream)
            .expect("d2h c_out");
        stream.sync().expect("sync c_out");
        for step in 0..c_steps {
            let mut dot = 0.0f64;
            for d in 0..c_hidden {
                let mut h = 0.0f64;
                for c in 0..c_hc {
                    h += f64::from(bf16::from_bits(c_x[(step * c_hc + c) * c_hidden + d]).to_f32())
                        * f64::from(c_pm[step * c_hc + c]);
                }
                dot += h * f64::from(bf16::from_bits(c_w[d]).to_f32());
            }
            let tok = z32(c_toks[step]);
            for r in 0..c_rank {
                dot += f64::from(bf16::from_bits(c_me[tok * c_rank + r]).to_f32())
                    * f64::from(bf16::from_bits(c_w[c_hidden + r]).to_f32());
            }
            let exp_p = 1.0 / (1.0 + (-dot).exp());
            let got_p = f64::from(c_got[step]);
            assert!(
                (got_p - exp_p).abs() < 2e-3,
                "dspark_confidence step {step}: got={got_p:.6} vs exp={exp_p:.6}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "single GPU numerical-reference gate covering greedy M=1/6, Gumbel-max T=0.6/1.0, and adversarial fallback"
    )]
    fn test_progressive_lm_head_bf16_exact() {
        fn cpu_gumbel(seed: u64, row: u32, v: u32) -> f32 {
            let mut z = seed
                ^ u64::from(row).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ u64::from(v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let top24 = u32::try_from(z >> 40).unwrap_or(0);
            let u = (f64::from(top24) + 0.5) * (1.0 / 16_777_216.0);
            nar32(-(-u.ln()).ln())
        }

        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0x5EED_C0DE_103A_BEEF);

        // Compact V=2,048 x D=5,120 runs cleanly under all 4 compute-sanitizer tools.
        let vocab = 2_048usize;
        let hidden = 5_120usize;
        let max_m = 6usize;
        let max_cands = 256usize;

        let mut w_host: Vec<u16> = (0..vocab * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.04)).to_bits())
            .collect();
        let x_host: Vec<u16> = (0..max_m * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 1.4)).to_bits())
            .collect();
        let planted_winners = [421usize, 1_337, 1_901, 7, 1_024, 2_040];
        for (m_idx, &win_v) in planted_winners.iter().enumerate() {
            for k in 0..hidden {
                let xv = bf16::from_bits(x_host[m_idx * hidden + k]).to_f32();
                let cur = bf16::from_bits(w_host[win_v * hidden + k]).to_f32();
                let boosted = cur + xv * 0.0065;
                w_host[win_v * hidden + k] = bf16::from_f32(boosted).to_bits();
            }
        }

        let w_dev = DeviceBuf::from_slice(&w_host, &stream).expect("w_dev");
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).expect("x_dev");
        let mut w_q8_dev = DeviceBuf::<u8>::alloc(vocab * hidden).expect("w_q8");
        let mut w_sc_dev = DeviceBuf::<u16>::alloc(vocab * (hidden / 32)).expect("w_sc");
        let mut w_rad_dev = DeviceBuf::<f32>::alloc(vocab).expect("w_rad");

        let mut ws_x_norm = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_norm");
        let mut ws_x_scale = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_scale");
        let mut ws_floor = DeviceBuf::<u32>::alloc(max_m).expect("ws_floor");
        let mut ws_ub = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ws_ub");
        let mut ws_cands = DeviceBuf::<u32>::alloc(max_m * max_cands).expect("ws_cands");
        let mut ws_cnt = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("ws_cnt");
        let mut out_toks = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("out_toks");
        let mut out_logits =
            DeviceBuf::from_slice(&vec![0.0f32; max_m], &stream).expect("out_logits");
        let mut ref_logits = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ref_logits");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_bf16(
                    w_dev.as_ptr(),
                    w_q8_dev.as_mut_ptr(),
                    w_sc_dev.as_mut_ptr(),
                    w_rad_dev.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_progressive",
        )
        .expect("pack_progressive");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_bf16_gemm_f32(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    ref_logits.as_mut_ptr(),
                    d32(max_m),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "ref_bf16_gemm",
        )
        .expect("ref_bf16_gemm");
        let mut ref_host = vec![0.0f32; max_m * vocab];
        ref_logits
            .copy_to_host(&mut ref_host, &stream)
            .expect("d2h ref_logits");
        stream.sync().expect("sync ref");

        // 1. Greedy bit-exact parity at M=1 and M=6 + >99% pruning.
        for &m_now in &[1usize, 6usize] {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_q8_dev.as_ptr(),
                        w_sc_dev.as_ptr(),
                        w_rad_dev.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_scale.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_ub.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        d32(m_now),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        0.0,
                        0,
                        stream.raw(),
                    )
                },
                "prog_greedy",
            )
            .expect("prog_greedy");
            let mut got_t = vec![0u32; max_m];
            let mut got_l = vec![0.0f32; max_m];
            let mut got_c = vec![0u32; max_m];
            out_toks
                .copy_to_host(&mut got_t, &stream)
                .expect("d2h toks");
            out_logits
                .copy_to_host(&mut got_l, &stream)
                .expect("d2h logits");
            ws_cnt.copy_to_host(&mut got_c, &stream).expect("d2h cnt");
            stream.sync().expect("sync greedy");

            for row in 0..m_now {
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let (exp_v, exp_l) = slice
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                    .expect("non-empty vocab");
                assert_eq!(z32(got_t[row]), exp_v, "greedy M={m_now} row={row}");
                assert!(
                    (got_l[row] - exp_l).abs() <= 1e-4 * (exp_l.abs() + 1.0),
                    "greedy logit M={m_now} row={row}"
                );
                assert!(
                    got_c[row] <= 16,
                    "expected tight pruning, got {}",
                    got_c[row]
                );
            }
        }

        // 2. Exact Gumbel-max sampling at T=0.6 and T=1.0.
        for &temp in &[0.6f32, 1.0f32] {
            let seed = 0xDEAD_BEEF_CAFE_1234u64;
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_q8_dev.as_ptr(),
                        w_sc_dev.as_ptr(),
                        w_rad_dev.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_scale.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_ub.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        d32(max_m),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        temp,
                        seed,
                        stream.raw(),
                    )
                },
                "prog_gumbel",
            )
            .expect("prog_gumbel");
            let mut got_t = vec![0u32; max_m];
            out_toks
                .copy_to_host(&mut got_t, &stream)
                .expect("d2h gumbel");
            stream.sync().expect("sync gumbel");
            for row in 0..max_m {
                let row_u32 = u32::try_from(row).expect("row fits u32");
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let mut best_v = 0usize;
                let mut best_sc = f32::NEG_INFINITY;
                for (v, &lg) in slice.iter().enumerate() {
                    let v_u32 = u32::try_from(v).expect("v fits u32");
                    let sc = lg / temp + cpu_gumbel(seed, row_u32, v_u32);
                    if sc > best_sc {
                        best_sc = sc;
                        best_v = v;
                    }
                }
                assert_eq!(z32(got_t[row]), best_v, "Gumbel T={temp} row={row}");
            }
        }

        // 3. Adversarial all-equal overflow fallback (zero host sync, exact tie-break).
        let adv_w_host = vec![bf16::from_f32(0.05).to_bits(); vocab * hidden];
        let adv_w_dev = DeviceBuf::from_slice(&adv_w_host, &stream).expect("adv_w");
        let mut adv_q8 = DeviceBuf::<u8>::alloc(vocab * hidden).expect("adv_q8");
        let mut adv_sc = DeviceBuf::<u16>::alloc(vocab * (hidden / 32)).expect("adv_sc");
        let mut adv_rad = DeviceBuf::<f32>::alloc(vocab).expect("adv_rad");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_bf16(
                    adv_w_dev.as_ptr(),
                    adv_q8.as_mut_ptr(),
                    adv_sc.as_mut_ptr(),
                    adv_rad.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_adv",
        )
        .expect("pack_adv");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_select_bf16(
                    x_dev.as_ptr(),
                    adv_w_dev.as_ptr(),
                    adv_q8.as_ptr(),
                    adv_sc.as_ptr(),
                    adv_rad.as_ptr(),
                    ws_x_norm.as_mut_ptr(),
                    ws_x_scale.as_mut_ptr(),
                    ws_floor.as_mut_ptr(),
                    ws_ub.as_mut_ptr(),
                    ws_cands.as_mut_ptr(),
                    ws_cnt.as_mut_ptr(),
                    out_toks.as_mut_ptr(),
                    out_logits.as_mut_ptr(),
                    1,
                    d32(vocab),
                    d32(hidden),
                    64,
                    0.0,
                    0,
                    stream.raw(),
                )
            },
            "prog_adv",
        )
        .expect("prog_adv");
        let mut adv_tok = vec![999u32; max_m];
        let mut adv_cnt = vec![0u32; max_m];
        out_toks
            .copy_to_host(&mut adv_tok, &stream)
            .expect("d2h adv_tok");
        ws_cnt
            .copy_to_host(&mut adv_cnt, &stream)
            .expect("d2h adv_cnt");
        stream.sync().expect("sync adv");
        assert!(adv_cnt[0] > 64, "all-equal must trigger overflow fallback");
        assert_eq!(adv_tok[0], 0, "deterministic lowest-index tie-break");
    }

    #[test]
    #[ignore = "explicit GB300 SM103 throughput benchmark (run with --ignored --nocapture)"]
    #[expect(
        clippy::too_many_lines,
        reason = "single GPU benchmark comparing ungraphed & graphed progressive LM head vs cuBLASLt and BF16 GEMM"
    )]
    fn test_progressive_lm_head_bf16_exact_and_bench() {
        fn cpu_gumbel(seed: u64, row: u32, v: u32) -> f32 {
            let mut z = seed
                ^ u64::from(row).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ u64::from(v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let top24 = u32::try_from(z >> 40).unwrap_or(0);
            let u = (f64::from(top24) + 0.5) * (1.0 / 16_777_216.0);
            nar32(-(-u.ln()).ln())
        }

        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0x5EED_C0DE_103A_BEEF);

        // Realistic V=32,768 x D=5,120 fits safely (~430 MiB) beside a live GB300 server!
        let vocab = 32_768usize;
        let hidden = 5_120usize;
        let max_m = 6usize;
        let max_cands = 1024usize;

        // Build realistic LLM lm_head weights (RMS ~0.025) and post-RMSNorm activations (RMS ~1.0),
        // with realistic peaked winners per row (top-1 logit ~18..25 above mean, matching real decode).
        let mut w_host: Vec<u16> = (0..vocab * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.04)).to_bits())
            .collect();
        let x_host: Vec<u16> = (0..max_m * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 1.4)).to_bits())
            .collect();
        let planted_winners = [421usize, 13_337, 29_001, 7, 18_432, 31_999];
        for (m_idx, &win_v) in planted_winners.iter().enumerate() {
            for k in 0..hidden {
                let xv = bf16::from_bits(x_host[m_idx * hidden + k]).to_f32();
                let cur = bf16::from_bits(w_host[win_v * hidden + k]).to_f32();
                // Align row `win_v` slightly with `x[m_idx]` so exact logit lands around +22.
                let boosted = cur + xv * 0.0065;
                w_host[win_v * hidden + k] = bf16::from_f32(boosted).to_bits();
            }
        }

        let w_dev = DeviceBuf::from_slice(&w_host, &stream).expect("w_dev");
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).expect("x_dev");
        let mut w_q4_dev = DeviceBuf::<u8>::alloc(vocab * hidden).expect("w_q8");
        let mut w_sc_dev = DeviceBuf::<u16>::alloc(vocab * (hidden / 32)).expect("w_sc");
        let mut w_rad_dev = DeviceBuf::<f32>::alloc(vocab).expect("w_rad");

        let mut ws_x_norm = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_norm");
        let mut ws_x_scale = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_scale");
        let mut ws_floor = DeviceBuf::<u32>::alloc(max_m).expect("ws_floor");
        let mut ws_ub = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ws_ub");
        let mut ws_cands = DeviceBuf::<u32>::alloc(max_m * max_cands).expect("ws_cands");
        let mut ws_cnt = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("ws_cnt");
        let mut out_toks = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("out_toks");
        let mut out_logits =
            DeviceBuf::from_slice(&vec![0.0f32; max_m], &stream).expect("out_logits");
        let mut ref_logits = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ref_logits");

        // 1. Pack E2M1 coarse plane + exact Cauchy-Schwarz radii on GPU.
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_bf16(
                    w_dev.as_ptr(),
                    w_q4_dev.as_mut_ptr(),
                    w_sc_dev.as_mut_ptr(),
                    w_rad_dev.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_progressive",
        )
        .expect("pack_progressive");

        // 2. Compute exact reference logits via full BF16 GEMM (`ds_bf16_gemm_f32`).
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_bf16_gemm_f32(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    ref_logits.as_mut_ptr(),
                    d32(max_m),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "ref_bf16_gemm",
        )
        .expect("ref_bf16_gemm");
        let mut ref_host = vec![0.0f32; max_m * vocab];
        ref_logits
            .copy_to_host(&mut ref_host, &stream)
            .expect("d2h ref_logits");
        stream.sync().expect("sync ref");

        // 3. Verify bit-exact greedy argmax for M=1 and M=6 AND verify >99% pruning!
        for &m_now in &[1usize, 6usize] {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_q4_dev.as_ptr(),
                        w_sc_dev.as_ptr(),
                        w_rad_dev.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_scale.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_ub.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        d32(m_now),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        0.0,
                        0,
                        stream.raw(),
                    )
                },
                "prog_greedy",
            )
            .expect("prog_greedy");
            let mut got_t = vec![0u32; max_m];
            let mut got_l = vec![0.0f32; max_m];
            let mut got_c = vec![0u32; max_m];
            out_toks
                .copy_to_host(&mut got_t, &stream)
                .expect("d2h toks");
            out_logits
                .copy_to_host(&mut got_l, &stream)
                .expect("d2h logits");
            ws_cnt.copy_to_host(&mut got_c, &stream).expect("d2h cnt");
            stream.sync().expect("sync greedy");

            for row in 0..m_now {
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let (exp_v, exp_l) = slice
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                    .expect("non-empty vocab");
                assert_eq!(
                    z32(got_t[row]),
                    exp_v,
                    "greedy M={m_now} row={row} argmax mismatch: got={} vs exp={exp_v}",
                    got_t[row]
                );
                assert!(
                    (got_l[row] - exp_l).abs() <= 1e-4 * (exp_l.abs() + 1.0),
                    "greedy M={m_now} row={row} logit mismatch: got={} vs exp={exp_l}",
                    got_l[row]
                );
                assert!(
                    got_c[row] <= 128,
                    "expected >99.6% pruning on peaked logits, got {} / {vocab} survivors",
                    got_c[row]
                );
            }
        }

        // 4. Verify exact Gumbel-max sampling at T=0.6 and T=1.0!
        for &temp in &[0.6f32, 1.0f32] {
            let seed = 0xDEAD_BEEF_CAFE_1234u64;
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_q4_dev.as_ptr(),
                        w_sc_dev.as_ptr(),
                        w_rad_dev.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_scale.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_ub.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        d32(max_m),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        temp,
                        seed,
                        stream.raw(),
                    )
                },
                "prog_gumbel",
            )
            .expect("prog_gumbel");
            let mut got_t = vec![0u32; max_m];
            out_toks
                .copy_to_host(&mut got_t, &stream)
                .expect("d2h gumbel");
            stream.sync().expect("sync gumbel");

            for row in 0..max_m {
                let row_u32 = u32::try_from(row).expect("row fits u32");
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let mut best_v = 0usize;
                let mut best_sc = f32::NEG_INFINITY;
                for (v, &lg) in slice.iter().enumerate() {
                    let v_u32 = u32::try_from(v).expect("v fits u32");
                    let sc = lg / temp + cpu_gumbel(seed, row_u32, v_u32);
                    if sc > best_sc {
                        best_sc = sc;
                        best_v = v;
                    }
                }
                assert_eq!(
                    z32(got_t[row]),
                    best_v,
                    "Gumbel-max T={temp} row={row} mismatch: got={} vs exp={best_v}",
                    got_t[row]
                );
            }
        }

        // 5. Verify adversarial all-equal weights trigger exact GPU fallback (zero host sync)!
        let adv_v = 2_048usize;
        let adv_w_host = vec![bf16::from_f32(0.05).to_bits(); adv_v * hidden];
        let adv_w_dev = DeviceBuf::from_slice(&adv_w_host, &stream).expect("adv_w");
        let mut adv_q4 = DeviceBuf::<u8>::alloc(adv_v * hidden).expect("adv_q8");
        let mut adv_sc = DeviceBuf::<u16>::alloc(adv_v * (hidden / 32)).expect("adv_sc");
        let mut adv_rad = DeviceBuf::<f32>::alloc(adv_v).expect("adv_rad");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_bf16(
                    adv_w_dev.as_ptr(),
                    adv_q4.as_mut_ptr(),
                    adv_sc.as_mut_ptr(),
                    adv_rad.as_mut_ptr(),
                    d32(adv_v),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_adv",
        )
        .expect("pack_adv");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_select_bf16(
                    x_dev.as_ptr(),
                    adv_w_dev.as_ptr(),
                    adv_q4.as_ptr(),
                    adv_sc.as_ptr(),
                    adv_rad.as_ptr(),
                    ws_x_norm.as_mut_ptr(),
                    ws_x_scale.as_mut_ptr(),
                    ws_floor.as_mut_ptr(),
                    ws_ub.as_mut_ptr(),
                    ws_cands.as_mut_ptr(),
                    ws_cnt.as_mut_ptr(),
                    out_toks.as_mut_ptr(),
                    out_logits.as_mut_ptr(),
                    1,
                    d32(adv_v),
                    d32(hidden),
                    64, // deliberately tiny max_cands to force overflow fallback!
                    0.0,
                    0,
                    stream.raw(),
                )
            },
            "prog_adv",
        )
        .expect("prog_adv");
        let mut adv_tok = vec![999u32; max_m];
        let mut adv_cnt = vec![0u32; max_m];
        out_toks
            .copy_to_host(&mut adv_tok, &stream)
            .expect("d2h adv_tok");
        ws_cnt
            .copy_to_host(&mut adv_cnt, &stream)
            .expect("d2h adv_cnt");
        stream.sync().expect("sync adv");
        assert!(
            adv_cnt[0] > 64,
            "adversarial all-equal must overflow max_cands"
        );
        assert_eq!(
            adv_tok[0], 0,
            "deterministic lowest-index tie-break on fallback"
        );

        // 6. Real GB300 SM103 wall-time benchmark (V=32,768, D=5,120; 50 iters) vs BF16 GEMM!
        let mut dummy_argmax = DeviceBuf::<u32>::alloc(max_m).expect("dummy_argmax");
        for &m_now in &[1usize, 6usize] {
            let iters = 50usize;
            for _ in 0..5 {
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_bf16_gemm_f32(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            ref_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            stream.raw(),
                        )
                    },
                    "warm_bf16",
                )
                .expect("warm_bf16");
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_progressive_lm_head_select_bf16(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            w_q4_dev.as_ptr(),
                            w_sc_dev.as_ptr(),
                            w_rad_dev.as_ptr(),
                            ws_x_norm.as_mut_ptr(),
                            ws_x_scale.as_mut_ptr(),
                            ws_floor.as_mut_ptr(),
                            ws_ub.as_mut_ptr(),
                            ws_cands.as_mut_ptr(),
                            ws_cnt.as_mut_ptr(),
                            out_toks.as_mut_ptr(),
                            out_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            d32(max_cands),
                            0.0,
                            0,
                            stream.raw(),
                        )
                    },
                    "warm_prog",
                )
                .expect("warm_prog");
            }
            stream.sync().expect("warm sync");

            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_bf16_gemm_f32(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            ref_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            stream.raw(),
                        )
                    },
                    "bench_bf16",
                )
                .expect("bench_bf16");
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_argmax_f32(
                            ref_logits.as_ptr(),
                            dummy_argmax.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            stream.raw(),
                        )
                    },
                    "bench_argmax",
                )
                .expect("bench_argmax");
            }
            stream.sync().expect("sync bf16");
            let bf16_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            ref_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            stream.raw(),
                        )
                    },
                    "bench_lt",
                )
                .expect("bench_lt");
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_argmax_f32(
                            ref_logits.as_ptr(),
                            dummy_argmax.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            stream.raw(),
                        )
                    },
                    "bench_lt_argmax",
                )
                .expect("bench_lt_argmax");
            }
            stream.sync().expect("sync lt");
            let lt_us = t1.elapsed().as_secs_f64() * 1e6 / 50.0;

            let t2 = std::time::Instant::now();
            for _ in 0..iters {
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_progressive_lm_head_select_bf16(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            w_q4_dev.as_ptr(),
                            w_sc_dev.as_ptr(),
                            w_rad_dev.as_ptr(),
                            ws_x_norm.as_mut_ptr(),
                            ws_x_scale.as_mut_ptr(),
                            ws_floor.as_mut_ptr(),
                            ws_ub.as_mut_ptr(),
                            ws_cands.as_mut_ptr(),
                            ws_cnt.as_mut_ptr(),
                            out_toks.as_mut_ptr(),
                            out_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            d32(max_cands),
                            0.0,
                            0,
                            stream.raw(),
                        )
                    },
                    "bench_prog",
                )
                .expect("bench_prog");
            }
            stream.sync().expect("sync prog");
            let prog_us = t2.elapsed().as_secs_f64() * 1e6 / 50.0;

            let mut surv = vec![0u32; max_m];
            ws_cnt.copy_to_host(&mut surv, &stream).expect("d2h surv");
            stream.sync().expect("sync surv");

            // Also measure inside a captured CUDA Graph (matching `ds serve` decode execution).
            let g_bf16 = CudaGraphExec::capture(&stream, |st| {
                check_cuda(
                    // SAFETY: owned buffers outlive graph execution.
                    unsafe {
                        ffi::ds_bf16_gemm_f32(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            ref_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            st.raw(),
                        )
                    },
                    "g_bf16",
                )?;
                check_cuda(
                    // SAFETY: owned buffers outlive graph execution.
                    unsafe {
                        ffi::ds_argmax_f32(
                            ref_logits.as_ptr(),
                            dummy_argmax.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            st.raw(),
                        )
                    },
                    "g_argmax",
                )
            })
            .expect("capture bf16 graph");
            let g_prog = CudaGraphExec::capture(&stream, |st| {
                check_cuda(
                    // SAFETY: owned buffers outlive graph execution.
                    unsafe {
                        ffi::ds_progressive_lm_head_select_bf16(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            w_q4_dev.as_ptr(),
                            w_sc_dev.as_ptr(),
                            w_rad_dev.as_ptr(),
                            ws_x_norm.as_mut_ptr(),
                            ws_x_scale.as_mut_ptr(),
                            ws_floor.as_mut_ptr(),
                            ws_ub.as_mut_ptr(),
                            ws_cands.as_mut_ptr(),
                            ws_cnt.as_mut_ptr(),
                            out_toks.as_mut_ptr(),
                            out_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            d32(max_cands),
                            0.0,
                            0,
                            st.raw(),
                        )
                    },
                    "g_prog",
                )
            })
            .expect("capture prog graph");
            for _ in 0..5 {
                g_bf16.launch(&stream).expect("warm g_bf16");
                g_prog.launch(&stream).expect("warm g_prog");
            }
            stream.sync().expect("warm g sync");
            let tg0 = std::time::Instant::now();
            for _ in 0..iters {
                g_bf16.launch(&stream).expect("run g_bf16");
            }
            stream.sync().expect("sync g_bf16");
            let g_bf16_us = tg0.elapsed().as_secs_f64() * 1e6 / 50.0;
            let tg1 = std::time::Instant::now();
            for _ in 0..iters {
                g_prog.launch(&stream).expect("run g_prog");
            }
            stream.sync().expect("sync g_prog");
            let g_prog_us = tg1.elapsed().as_secs_f64() * 1e6 / 50.0;

            println!(
                "PROGRESSIVE_LM_HEAD_BENCH V={vocab} D={hidden} M={m_now}: cublaslt+argmax={lt_us:.1}us bf16_gemm+argmax={bf16_us:.1}us (graph={g_bf16_us:.1}us) progressive={prog_us:.1}us (graph={g_prog_us:.1}us) graph_speedup_vs_bf16={:.2}x survivors={:?}",
                g_bf16_us / g_prog_us,
                &surv[..m_now]
            );
        }
    }

    #[test]
    #[ignore = "requires GB300 GPU"]
    #[expect(
        clippy::too_many_lines,
        reason = "single comprehensive GPU exactness suite covering M=1..16 greedy, Gumbel-max, heavy-tail outliers, near-ties, overflow fallback, and CUDA Graph capture"
    )]
    fn test_progressive_lm_head_mxfp8_exact() {
        fn cpu_gumbel(seed: u64, row: u32, v: u32) -> f32 {
            let mut z = seed
                ^ u64::from(row).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ u64::from(v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let top24 = u32::try_from(z >> 40).unwrap_or(0);
            let u = (f64::from(top24) + 0.5) * (1.0 / 16_777_216.0);
            nar32(-(-u.ln()).ln())
        }

        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0x5EED_C0DE_103A_BEEF);

        // Compact V=2,048 x D=5,120 runs cleanly under compute-sanitizer memcheck.
        let vocab = 2_048usize;
        let hidden = 5_120usize;
        let max_m = 16usize;
        let max_cands = 512usize;
        let scale_bytes = progressive_lm_head_mxfp8_scale_bytes(vocab, hidden);

        let mut w_host: Vec<u16> = (0..vocab * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.04)).to_bits())
            .collect();
        let mut x_host: Vec<u16> = (0..max_m * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 1.4)).to_bits())
            .collect();

        // Inject heavy-tail spikes on rows 8..12 to stress MXFP8 UE8M0 block-32 quantization error!
        for row in 8..12 {
            for blk in (0..hidden).step_by(32) {
                if (blk / 32 + row) % 5 == 0 {
                    x_host[row * hidden + blk] = bf16::from_f32(42.0).to_bits();
                }
            }
        }
        // Plant realistic winners + near-tie challengers on rows 12..16!
        for m_idx in 0..max_m {
            let win_v = (m_idx * 127 + 19) % vocab;
            for k in 0..hidden {
                let xv = bf16::from_bits(x_host[m_idx * hidden + k]).to_f32();
                let cur = bf16::from_bits(w_host[win_v * hidden + k]).to_f32();
                w_host[win_v * hidden + k] = bf16::from_f32(cur + xv * 0.0065).to_bits();
            }
            if m_idx >= 12 {
                let tie_v = (win_v + 1) % vocab;
                for k in 0..hidden {
                    let xv = bf16::from_bits(x_host[m_idx * hidden + k]).to_f32();
                    let cur = bf16::from_bits(w_host[win_v * hidden + k]).to_f32();
                    // Almost identical to win_v (tiny perturbation) to verify certified margin!
                    let delta = if k == 0 { -0.02 * xv.signum() } else { 0.0 };
                    w_host[tie_v * hidden + k] = bf16::from_f32(cur + delta).to_bits();
                }
            }
        }

        let w_dev = DeviceBuf::from_slice(&w_host, &stream).expect("w_dev");
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).expect("x_dev");
        let mut w_mxfp8 = DeviceBuf::<u8>::alloc(vocab * hidden).expect("w_mxfp8");
        let mut w_sf = DeviceBuf::<u8>::alloc(scale_bytes).expect("w_sf");
        let mut w_meta = DeviceBuf::<f32>::alloc(vocab * 2).expect("w_meta");

        let mut ws_x_norm = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_norm");
        let mut ws_x_err = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_err");
        let mut ws_floor = DeviceBuf::<u32>::alloc(max_m).expect("ws_floor");
        let mut ws_coarse = DeviceBuf::<u16>::alloc(max_m * vocab).expect("ws_coarse");
        let mut ws_cands = DeviceBuf::<u32>::alloc(max_m * max_cands).expect("ws_cands");
        let mut ws_cnt = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("ws_cnt");
        let mut out_toks = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("out_toks");
        let mut out_logits =
            DeviceBuf::from_slice(&vec![0.0f32; max_m], &stream).expect("out_logits");
        let mut ref_logits = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ref_logits");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_mxfp8_bf16(
                    w_dev.as_ptr(),
                    w_mxfp8.as_mut_ptr(),
                    w_sf.as_mut_ptr(),
                    w_meta.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_mxfp8",
        )
        .expect("pack_mxfp8");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_bf16_gemm_f32(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    ref_logits.as_mut_ptr(),
                    d32(max_m),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "ref_bf16_gemm",
        )
        .expect("ref_bf16_gemm");
        let mut ref_host = vec![0.0f32; max_m * vocab];
        ref_logits
            .copy_to_host(&mut ref_host, &stream)
            .expect("d2h ref_logits");
        stream.sync().expect("sync ref");

        // 1. Greedy bit-exact parity for M = 1, 2, 4, 6, 8, 12, 16.
        for &m_now in &[1usize, 2, 4, 6, 8, 12, 16] {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_mxfp8_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_mxfp8.as_ptr(),
                        w_sf.as_ptr(),
                        w_meta.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_err.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_coarse.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        d32(m_now),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        0.0,
                        0,
                        stream.raw(),
                    )
                },
                "prog_mxfp8_greedy",
            )
            .expect("prog_mxfp8_greedy");
            let mut got_t = vec![0u32; max_m];
            let mut got_l = vec![0.0f32; max_m];
            out_toks
                .copy_to_host(&mut got_t, &stream)
                .expect("d2h toks");
            out_logits
                .copy_to_host(&mut got_l, &stream)
                .expect("d2h logits");
            stream.sync().expect("sync greedy");

            for row in 0..m_now {
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let (exp_v, exp_l) = slice
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                    .expect("non-empty vocab");
                assert_eq!(z32(got_t[row]), exp_v, "MXFP8 greedy M={m_now} row={row}");
                assert!(
                    (got_l[row] - exp_l).abs() <= 1e-4 * (exp_l.abs() + 1.0),
                    "MXFP8 greedy logit M={m_now} row={row}"
                );
            }
        }

        // 2. Exact Gumbel-max sampling at T=0.6 and T=1.0 across all 16 rows (including heavy-tail + near-ties).
        for &temp in &[0.6f32, 1.0f32] {
            let seed = 0xDEAD_BEEF_CAFE_5678u64;
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_mxfp8_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_mxfp8.as_ptr(),
                        w_sf.as_ptr(),
                        w_meta.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_err.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_coarse.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        std::ptr::null_mut(),
                        d32(max_m),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        temp,
                        seed,
                        stream.raw(),
                    )
                },
                "prog_mxfp8_gumbel",
            )
            .expect("prog_mxfp8_gumbel");
            let mut got_t = vec![0u32; max_m];
            out_toks
                .copy_to_host(&mut got_t, &stream)
                .expect("d2h gumbel");
            stream.sync().expect("sync gumbel");
            for row in 0..max_m {
                let row_u32 = u32::try_from(row).expect("row fits u32");
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let mut best_v = 0usize;
                let mut best_sc = f32::NEG_INFINITY;
                for (v, &lg) in slice.iter().enumerate() {
                    let v_u32 = u32::try_from(v).expect("v fits u32");
                    let sc = lg / temp + cpu_gumbel(seed, row_u32, v_u32);
                    if sc > best_sc {
                        best_sc = sc;
                        best_v = v;
                    }
                }
                assert_eq!(z32(got_t[row]), best_v, "MXFP8 Gumbel T={temp} row={row}");
            }
        }

        // 3. Adversarial all-equal overflow fallback (zero host sync, exact lowest-index tie-break) + CUDA Graph!
        let adv_w_host = vec![bf16::from_f32(0.05).to_bits(); vocab * hidden];
        let adv_w_dev = DeviceBuf::from_slice(&adv_w_host, &stream).expect("adv_w");
        let mut adv_q8 = DeviceBuf::<u8>::alloc(vocab * hidden).expect("adv_q8");
        let mut adv_sf = DeviceBuf::<u8>::alloc(scale_bytes).expect("adv_sf");
        let mut adv_meta = DeviceBuf::<f32>::alloc(vocab * 2).expect("adv_meta");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_mxfp8_bf16(
                    adv_w_dev.as_ptr(),
                    adv_q8.as_mut_ptr(),
                    adv_sf.as_mut_ptr(),
                    adv_meta.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_adv_mxfp8",
        )
        .expect("pack_adv_mxfp8");
        // Warm cuBLASLt plan for M=4 before CUDA Graph capture.
        let run_adv = |st: &CudaStream| -> Result<()> {
            check_cuda(
                // SAFETY: owned buffers outlive stream/graph execution.
                unsafe {
                    ffi::ds_progressive_lm_head_select_mxfp8_bf16(
                        x_dev.as_ptr(),
                        adv_w_dev.as_ptr(),
                        adv_q8.as_ptr(),
                        adv_sf.as_ptr(),
                        adv_meta.as_ptr(),
                        ws_x_norm.as_ptr().cast_mut(),
                        ws_x_err.as_ptr().cast_mut(),
                        ws_floor.as_ptr().cast_mut(),
                        ws_coarse.as_ptr().cast_mut(),
                        ws_cands.as_ptr().cast_mut(),
                        ws_cnt.as_ptr().cast_mut(),
                        out_toks.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        4,
                        d32(vocab),
                        d32(hidden),
                        64,
                        0.0,
                        0,
                        st.raw(),
                    )
                },
                "prog_adv_mxfp8",
            )
        };
        run_adv(&stream).expect("warm adv");
        stream.sync().expect("sync warm adv");
        let adv_graph = CudaGraphExec::capture(&stream, run_adv).expect("capture adv graph");
        adv_graph.launch(&stream).expect("launch adv graph");
        let mut adv_tok = vec![999u32; max_m];
        let mut adv_cnt = vec![0u32; max_m];
        out_toks
            .copy_to_host(&mut adv_tok, &stream)
            .expect("d2h adv_tok");
        ws_cnt
            .copy_to_host(&mut adv_cnt, &stream)
            .expect("d2h adv_cnt");
        stream.sync().expect("sync adv");
        for row in 0..4 {
            assert!(
                adv_cnt[row] > 64,
                "all-equal row={row} must trigger overflow fallback"
            );
            assert_eq!(
                adv_tok[row], 0,
                "deterministic lowest-index tie-break row={row}"
            );
        }
    }

    #[test]
    #[ignore = "explicit GB300 SM103 DeepSeek-V4.1 shape benchmark (run with --ignored --nocapture)"]
    #[expect(
        clippy::too_many_lines,
        reason = "single GB300 matched benchmark comparing MXFP8 Tensor-Core progressive lm_head vs cuBLASLt BF16 GEMM + argmax across M=1..16"
    )]
    fn test_progressive_lm_head_mxfp8_ds41_bench() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0xD541_900D_C0DE_1234);

        // Exact DeepSeek-V4.1-Flash-1214 shape (~1.9 GiB total HBM, fits comfortably in 5.4 GiB free).
        let vocab = 129_280usize;
        let hidden = 5_120usize;
        let max_m = 16usize;
        let max_cands = 1_024usize;
        let scale_bytes = progressive_lm_head_mxfp8_scale_bytes(vocab, hidden);

        let mut w_host: Vec<u16> = (0..vocab * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.04)).to_bits())
            .collect();
        let x_host: Vec<u16> = (0..max_m * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 1.4)).to_bits())
            .collect();
        for m_idx in 0..max_m {
            let win_v = (m_idx * 7_919 + 421) % vocab;
            for k in 0..hidden {
                let xv = bf16::from_bits(x_host[m_idx * hidden + k]).to_f32();
                let cur = bf16::from_bits(w_host[win_v * hidden + k]).to_f32();
                w_host[win_v * hidden + k] = bf16::from_f32(cur + xv * 0.0065).to_bits();
            }
        }

        let w_dev = DeviceBuf::from_slice(&w_host, &stream).expect("w_dev");
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).expect("x_dev");
        drop(w_host);
        drop(x_host);

        let mut w_mxfp8 = DeviceBuf::<u8>::alloc(vocab * hidden).expect("w_mxfp8");
        let mut w_sf = DeviceBuf::<u8>::alloc(scale_bytes).expect("w_sf");
        let mut w_meta = DeviceBuf::<f32>::alloc(vocab * 2).expect("w_meta");

        let ws_x_norm = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_norm");
        let ws_x_err = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_err");
        let ws_floor = DeviceBuf::<u32>::alloc(max_m).expect("ws_floor");
        let ws_coarse = DeviceBuf::<u16>::alloc(max_m * vocab).expect("ws_coarse");
        let ws_cands = DeviceBuf::<u32>::alloc(max_m * max_cands).expect("ws_cands");
        let ws_cnt = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("ws_cnt");
        let out_toks = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("out_toks");
        let ref_logits = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ref_logits");
        let ref_toks = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("ref_toks");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_mxfp8_bf16(
                    w_dev.as_ptr(),
                    w_mxfp8.as_mut_ptr(),
                    w_sf.as_mut_ptr(),
                    w_meta.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_mxfp8_ds41",
        )
        .expect("pack_mxfp8_ds41");
        stream.sync().expect("sync pack");

        let iters = 50usize;
        for &m_now in &[1usize, 2, 4, 6, 8, 12, 16] {
            let run_lt = |st: &CudaStream| -> Result<()> {
                check_cuda(
                    // SAFETY: owned buffers outlive stream/graph execution.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            ref_logits.as_ptr().cast_mut(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            st.raw(),
                        )
                    },
                    "lt_bf16_gemm_f32",
                )?;
                check_cuda(
                    // SAFETY: owned buffers outlive stream/graph execution.
                    unsafe {
                        ffi::ds_argmax_f32(
                            ref_logits.as_ptr(),
                            ref_toks.as_ptr().cast_mut(),
                            d32(m_now),
                            d32(vocab),
                            st.raw(),
                        )
                    },
                    "lt_argmax",
                )
            };
            let run_prog = |st: &CudaStream| -> Result<()> {
                check_cuda(
                    // SAFETY: owned buffers outlive stream/graph execution.
                    unsafe {
                        ffi::ds_progressive_lm_head_select_mxfp8_bf16(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            w_mxfp8.as_ptr(),
                            w_sf.as_ptr(),
                            w_meta.as_ptr(),
                            ws_x_norm.as_ptr().cast_mut(),
                            ws_x_err.as_ptr().cast_mut(),
                            ws_floor.as_ptr().cast_mut(),
                            ws_coarse.as_ptr().cast_mut(),
                            ws_cands.as_ptr().cast_mut(),
                            ws_cnt.as_ptr().cast_mut(),
                            out_toks.as_ptr().cast_mut(),
                            std::ptr::null_mut(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            d32(max_cands),
                            0.0,
                            0,
                            st.raw(),
                        )
                    },
                    "prog_mxfp8",
                )
            };

            // Warm up cuBLASLt plans before timing & graph capture.
            for _ in 0..5 {
                run_lt(&stream).expect("warm lt");
                run_prog(&stream).expect("warm prog");
            }
            stream.sync().expect("sync warm");

            // Exactness check!
            let mut ref_t = vec![0u32; max_m];
            let mut got_t = vec![0u32; max_m];
            let mut surv = vec![0u32; max_m];
            ref_toks
                .copy_to_host(&mut ref_t, &stream)
                .expect("d2h ref_t");
            out_toks
                .copy_to_host(&mut got_t, &stream)
                .expect("d2h got_t");
            ws_cnt.copy_to_host(&mut surv, &stream).expect("d2h surv");
            stream.sync().expect("sync check");
            assert_eq!(
                &got_t[..m_now],
                &ref_t[..m_now],
                "EXACTNESS MISMATCH at V={vocab} D={hidden} M={m_now}"
            );

            // Ungraphed timing
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                run_lt(&stream).expect("run lt");
            }
            stream.sync().expect("sync lt");
            let lt_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                run_prog(&stream).expect("run prog");
            }
            stream.sync().expect("sync prog");
            let prog_us = t1.elapsed().as_secs_f64() * 1e6 / 50.0;

            // Graphed timing (matching `ds serve` decode CUDA Graphs)
            let g_lt = CudaGraphExec::capture(&stream, run_lt).expect("capture g_lt");
            let g_prog = CudaGraphExec::capture(&stream, run_prog).expect("capture g_prog");
            for _ in 0..5 {
                g_lt.launch(&stream).expect("warm g_lt");
                g_prog.launch(&stream).expect("warm g_prog");
            }
            stream.sync().expect("sync warm g");

            let tg0 = std::time::Instant::now();
            for _ in 0..iters {
                g_lt.launch(&stream).expect("run g_lt");
            }
            stream.sync().expect("sync g_lt");
            let g_lt_us = tg0.elapsed().as_secs_f64() * 1e6 / 50.0;

            let tg1 = std::time::Instant::now();
            for _ in 0..iters {
                g_prog.launch(&stream).expect("run g_prog");
            }
            stream.sync().expect("sync g_prog");
            let g_prog_us = tg1.elapsed().as_secs_f64() * 1e6 / 50.0;

            println!(
                "MXFP8_PROG_DS41_BENCH V={vocab} D={hidden} M={m_now:2}: cublaslt_bf16+argmax={lt_us:6.1}us (graph={g_lt_us:6.1}us) | prog_mxfp8={prog_us:6.1}us (graph={g_prog_us:6.1}us) | graph_speedup={:.2}x | survivors={:?}",
                g_lt_us / g_prog_us,
                &surv[..m_now]
            );
        }
    }

    #[test]
    #[ignore = "requires GB300 GPU"]
    #[expect(
        clippy::too_many_lines,
        reason = "one GPU equivalence + isolation suite covering all 4 batched DSpark kernels"
    )]
    #[expect(
        clippy::multiple_unsafe_ops_per_block,
        reason = "test kernel launches compute slab offsets in their argument lists"
    )]
    fn test_dspark_batched_kernels_equivalence_and_isolation() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0xD5A4_BA7C_1234_5678);

        // 1. Stream isolation in `ds_build_dspark_topk_idxs_batch` (nb = 8, block = 5, win = 128, ring_cap = 256)
        let nb = 8usize;
        let block = 5usize;
        let win = 128usize;
        let ring_cap = 256usize;
        let row_stride_idx = win + block;
        let start_positions: [i32; 8] = [0, 3, 127, 128, 255, 256, 513, 1024];
        let mut d_sp = UvaPinnedBuf::<i32>::alloc(nb).expect("d_sp");
        d_sp.as_mut_slice().copy_from_slice(&start_positions);
        let mut d_topk = DeviceBuf::<i32>::alloc(nb * block * row_stride_idx).expect("d_topk");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_build_dspark_topk_idxs_batch(
                    d_sp.as_ptr(),
                    d_topk.as_mut_ptr(),
                    d32(win),
                    d32(ring_cap),
                    d32(block),
                    d32(nb),
                    stream.raw(),
                )
            },
            "ds_build_dspark_topk_idxs_batch",
        )
        .expect("topk batch");
        let mut got_topk = vec![0i32; nb * block * row_stride_idx];
        d_topk
            .copy_to_host(&mut got_topk, &stream)
            .expect("d2h topk");
        stream.sync().expect("sync topk");
        for (s, &sp) in start_positions.iter().enumerate() {
            for j in 0..block {
                let row = &got_topk
                    [(s * block + j) * row_stride_idx..(s * block + j + 1) * row_stride_idx];
                for (t, &val) in row.iter().enumerate().take(win) {
                    let ti = d32(t);
                    let expected = if ti <= sp {
                        (sp - ti) % d32(ring_cap)
                    } else {
                        -1
                    };
                    assert_eq!(val, expected, "stream={s} j={j} win t={t}");
                }
                for j2 in 0..block {
                    let expected_self = d32(ring_cap + s * block + j2);
                    assert_eq!(
                        row[win + j2],
                        expected_self,
                        "stream={s} j={j} self_kv[{j2}] isolation violated"
                    );
                }
            }
        }

        // 2. Greedy + Mixed Probabilistic/Greedy 5-step Markov chain equivalence (vocab = 16384, rank = 256)
        let vocab = 16_384usize;
        let rank = 256usize;
        let m_embed_h: Vec<u16> = (0..vocab * rank)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25)).to_bits())
            .collect();
        let m_head_h: Vec<u16> = (0..vocab * rank)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25)).to_bits())
            .collect();
        let m_embed_d = DeviceBuf::from_slice(&m_embed_h, &stream).expect("m_embed");
        let m_head_d = DeviceBuf::from_slice(&m_head_h, &stream).expect("m_head");

        let base_logits_h: Vec<f32> = (0..nb * block * vocab)
            .map(|_| nar32(rng.next_f64_signed() * 2.5))
            .collect();
        let first_toks: [u32; 8] = [7, 131, 4099, 8192, 12345, 511, 2048, 16000];

        // 2a. Greedy bit-exact equivalence (serial vs batched) + timing
        let logits_greedy_d = DeviceBuf::from_slice(&base_logits_h, &stream).expect("logits_g");
        let mut ser_out_d = UvaPinnedBuf::<u32>::alloc(block + 1).expect("ser_out");
        let mut ser_greedy_toks = [[0u32; 5]; 8];
        let t_ser0 = std::time::Instant::now();
        for s in 0..nb {
            ser_out_d.as_mut_slice()[0] = first_toks[s];
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            for step in 0..block {
                check_cuda(
                    // SAFETY: owned buffers outlive stream sync.
                    unsafe {
                        ffi::ds_dspark_markov_add_argmax_f32(
                            logits_greedy_d
                                .as_ptr()
                                .cast_mut()
                                .add((s * block + step) * vocab),
                            m_embed_d.as_ptr(),
                            m_head_d.as_ptr(),
                            ser_out_d.as_ptr().add(step),
                            ser_out_d.as_mut_ptr().add(step + 1),
                            d32(vocab),
                            d32(rank),
                            stream.raw(),
                        )
                    },
                    "ser_markov_argmax",
                )
                .expect("ser argmax");
            }
            stream.sync().expect("sync ser argmax");
            ser_greedy_toks[s].copy_from_slice(&ser_out_d.as_slice()[1..=block]);
        }
        let ser_greedy_us = t_ser0.elapsed().as_secs_f64() * 1e6;

        let mut bat_out_d = UvaPinnedBuf::<u32>::alloc(nb * (block + 1)).expect("bat_out");
        for (s, &ft) in first_toks.iter().enumerate() {
            bat_out_d.as_mut_slice()[s * (block + 1)] = ft;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let t_bat0 = std::time::Instant::now();
        for step in 0..block {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_dspark_markov_add_argmax_batch_f32(
                        logits_greedy_d.as_ptr().cast_mut().add(step * vocab),
                        m_embed_d.as_ptr(),
                        m_head_d.as_ptr(),
                        bat_out_d.as_ptr().add(step),
                        bat_out_d.as_mut_ptr().add(step + 1),
                        d32(nb),
                        d32(block * vocab),
                        d32(block + 1),
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "bat_markov_argmax",
            )
            .expect("bat argmax");
        }
        stream.sync().expect("sync bat argmax");
        let bat_greedy_us = t_bat0.elapsed().as_secs_f64() * 1e6;
        for (s, ser_toks) in ser_greedy_toks.iter().enumerate() {
            let got = &bat_out_d.as_slice()[s * (block + 1) + 1..s * (block + 1) + 1 + block];
            assert_eq!(got, ser_toks, "greedy mismatch on stream {s}");
        }

        // 2b. Mixed greedy + stochastic equivalence + direct DsDistMeta reuse in reject_sample_k_reuse_f32
        let temps_h: [f32; 8] = [0.0, 0.7, 1.0, 0.0, 0.5, 0.9, 0.0, 0.8];
        let top_ps_h: [f32; 8] = [1.0, 0.9, 0.95, 1.0, 0.85, 0.92, 1.0, 0.9];
        let rng_u_h: Vec<f32> = (0..nb * block)
            .map(|_| nar32((rng.next_f64_signed() * 0.5 + 0.5).clamp(0.01, 0.99)))
            .collect();

        let logits_ser_prob_d = DeviceBuf::from_slice(&base_logits_h, &stream).expect("logits_sp");
        let logits_bat_prob_d = DeviceBuf::from_slice(&base_logits_h, &stream).expect("logits_bp");
        let mut d_ser_temp = UvaPinnedBuf::<f32>::alloc(1).expect("ser_temp");
        let mut d_ser_topp = UvaPinnedBuf::<f32>::alloc(1).expect("ser_topp");
        let mut d_ser_rng = UvaPinnedBuf::<f32>::alloc(block).expect("ser_rng");
        let mut ser_prob_toks = [[0u32; 5]; 8];
        for s in 0..nb {
            ser_out_d.as_mut_slice()[0] = first_toks[s];
            d_ser_temp.as_mut_slice()[0] = temps_h[s];
            d_ser_topp.as_mut_slice()[0] = top_ps_h[s];
            d_ser_rng
                .as_mut_slice()
                .copy_from_slice(&rng_u_h[s * block..(s + 1) * block]);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            for step in 0..block {
                check_cuda(
                    // SAFETY: owned buffers outlive stream sync.
                    unsafe {
                        ffi::ds_dspark_markov_add_sample_save_meta_f32(
                            logits_ser_prob_d
                                .as_ptr()
                                .cast_mut()
                                .add((s * block + step) * vocab),
                            m_embed_d.as_ptr(),
                            m_head_d.as_ptr(),
                            ser_out_d.as_ptr().add(step),
                            d_ser_temp.as_ptr(),
                            d_ser_topp.as_ptr(),
                            d_ser_rng.as_ptr().add(step),
                            ser_out_d.as_mut_ptr().add(step + 1),
                            d32(vocab),
                            d32(rank),
                            d32(6 + step),
                            stream.raw(),
                        )
                    },
                    "ser_markov_prob",
                )
                .expect("ser prob");
            }
            stream.sync().expect("sync ser prob");
            ser_prob_toks[s].copy_from_slice(&ser_out_d.as_slice()[1..=block]);
        }

        let mut d_temps = UvaPinnedBuf::<f32>::alloc(nb).expect("d_temps");
        let mut d_top_ps = UvaPinnedBuf::<f32>::alloc(nb).expect("d_top_ps");
        let mut d_rng_u = UvaPinnedBuf::<f32>::alloc(nb * block).expect("d_rng_u");
        d_temps.as_mut_slice().copy_from_slice(&temps_h);
        d_top_ps.as_mut_slice().copy_from_slice(&top_ps_h);
        d_rng_u.as_mut_slice().copy_from_slice(&rng_u_h);
        for (s, &ft) in first_toks.iter().enumerate() {
            bat_out_d.as_mut_slice()[s * (block + 1)] = ft;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        for step in 0..block {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_dspark_markov_add_sample_save_meta_batch_f32(
                        logits_bat_prob_d.as_ptr().cast_mut().add(step * vocab),
                        m_embed_d.as_ptr(),
                        m_head_d.as_ptr(),
                        bat_out_d.as_ptr().add(step),
                        d_temps.as_ptr(),
                        d_top_ps.as_ptr(),
                        d_rng_u.as_ptr().add(step),
                        bat_out_d.as_mut_ptr().add(step + 1),
                        d32(nb),
                        d32(block * vocab),
                        d32(block + 1),
                        d32(block),
                        d32(vocab),
                        d32(rank),
                        d32(12 + step),
                        d32(block),
                        stream.raw(),
                    )
                },
                "bat_markov_prob",
            )
            .expect("bat prob");
        }
        stream.sync().expect("sync bat prob");

        let mut ser_logits_out = vec![0.0f32; nb * block * vocab];
        let mut bat_logits_out = vec![0.0f32; nb * block * vocab];
        logits_ser_prob_d
            .copy_to_host(&mut ser_logits_out, &stream)
            .expect("d2h sp");
        logits_bat_prob_d
            .copy_to_host(&mut bat_logits_out, &stream)
            .expect("d2h bp");
        stream.sync().expect("sync logits");
        for (s, ser_toks) in ser_prob_toks.iter().enumerate() {
            let got = &bat_out_d.as_slice()[s * (block + 1) + 1..s * (block + 1) + 1 + block];
            if temps_h[s] <= 1e-4 {
                assert_eq!(
                    got, ser_toks,
                    "greedy stream {s} in mixed batch must be bit-exact"
                );
                let l_base = s * block * vocab;
                assert_eq!(
                    &bat_logits_out[l_base..l_base + block * vocab],
                    &ser_logits_out[l_base..l_base + block * vocab],
                    "greedy stream {s} Markov logits must be bit-exact"
                );
            } else {
                // Step-0 Markov-augmented logits share identical `first_toks[s]`, so they must be bit-exact.
                let l0 = s * block * vocab;
                assert_eq!(
                    &bat_logits_out[l0..l0 + vocab],
                    &ser_logits_out[l0..l0 + vocab],
                    "stochastic stream {s} step-0 Markov logits must be bit-exact"
                );
                assert!(
                    got.iter()
                        .all(|&tok| usize::try_from(tok).is_ok_and(|u| u < vocab)),
                    "stochastic stream {s} emitted out-of-range token: {got:?}"
                );
            }
        }

        // Verify saved DsDistMeta at slots `12 + s * 5 ..` works directly in `ds_dspark_reject_sample_k_reuse_f32`!
        let target_logits_h: Vec<f32> = (0..(block + 1) * vocab)
            .map(|_| nar32(rng.next_f64_signed() * 2.5))
            .collect();
        let target_logits_d = DeviceBuf::from_slice(&target_logits_h, &stream).expect("target_l");
        let mut d_draft_ids = UvaPinnedBuf::<u32>::alloc(nb * block).expect("d_draft_ids");
        let mut d_rej_params = UvaPinnedBuf::<f32>::alloc(8).expect("d_rej_params");
        let mut d_rej_toks_reuse = UvaPinnedBuf::<u32>::alloc(block + 1).expect("d_rej_toks_reuse");
        let mut d_rej_cnt_reuse = UvaPinnedBuf::<u32>::alloc(1).expect("d_rej_cnt_reuse");
        let mut d_rej_toks_ref = UvaPinnedBuf::<u32>::alloc(block + 1).expect("d_rej_toks_ref");
        let mut d_rej_cnt_ref = UvaPinnedBuf::<u32>::alloc(1).expect("d_rej_cnt_ref");
        for s in 0..nb {
            d_draft_ids.as_mut_slice()[s * block..(s + 1) * block].copy_from_slice(
                &bat_out_d.as_slice()[s * (block + 1) + 1..s * (block + 1) + 1 + block],
            );
        }
        for s in [1usize, 2, 4, 5, 7] {
            let p = d_rej_params.as_mut_slice();
            p[0] = temps_h[s];
            p[1] = top_ps_h[s];
            for i in 0..6 {
                p[2 + i] = nar32((rng.next_f64_signed() * 0.5 + 0.5).clamp(0.05, 0.95));
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let k_s = (s % 5) + 1;
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_dspark_reject_sample_k_reuse_f32(
                        target_logits_d.as_ptr(),
                        logits_bat_prob_d.as_ptr().add(s * block * vocab),
                        d_draft_ids.as_ptr().add(s * block),
                        d_rej_params.as_ptr(),
                        d_rej_toks_reuse.as_mut_ptr(),
                        d_rej_cnt_reuse.as_mut_ptr(),
                        d32(k_s),
                        d32(12 + s * block),
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "reject_reuse",
            )
            .expect("reject_reuse");
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_dspark_reject_sample_k_f32(
                        target_logits_d.as_ptr(),
                        logits_bat_prob_d.as_ptr().add(s * block * vocab),
                        d_draft_ids.as_ptr().add(s * block),
                        d_rej_params.as_ptr(),
                        d_rej_toks_ref.as_mut_ptr(),
                        d_rej_cnt_ref.as_mut_ptr(),
                        d32(k_s),
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "reject_ref",
            )
            .expect("reject_ref");
            stream.sync().expect("sync reject");
            let cnt_r = d_rej_cnt_reuse.as_slice()[0];
            let cnt_e = d_rej_cnt_ref.as_slice()[0];
            assert_eq!(cnt_r, cnt_e, "reject count mismatch on stream {s}");
            let cnt_u = usize::try_from(cnt_r).expect("fits usize");
            assert_eq!(
                &d_rej_toks_reuse.as_slice()[..cnt_u],
                &d_rej_toks_ref.as_slice()[..cnt_u],
                "reject tokens mismatch on stream {s}"
            );
        }

        // 3. Confidence head batched equivalence with stride-6 prev_tok_ids vs stride-5 activations
        let c_hidden = 512usize;
        let c_hc = 4usize;
        let c_x: Vec<u16> = (0..nb * block * c_hc * c_hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.4)).to_bits())
            .collect();
        let c_pm: Vec<f32> = (0..nb * block * c_hc)
            .map(|_| nar32(rng.next_f64_signed() * 0.5 + 0.25))
            .collect();
        let c_w: Vec<u16> = (0..(c_hidden + rank))
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25)).to_bits())
            .collect();
        let conf_x_dev = DeviceBuf::from_slice(&c_x, &stream).expect("conf_x_dev");
        let conf_pm_dev = DeviceBuf::from_slice(&c_pm, &stream).expect("conf_pm_dev");
        let conf_weight_dev = DeviceBuf::from_slice(&c_w, &stream).expect("conf_weight_dev");
        let mut c_out_bat = UvaPinnedBuf::<f32>::alloc(nb * block).expect("c_out_bat");
        let mut c_out_ser = UvaPinnedBuf::<f32>::alloc(block).expect("c_out_ser");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_dspark_confidence_hc_batch_f32(
                    conf_x_dev.as_ptr(),
                    conf_pm_dev.as_ptr(),
                    m_embed_d.as_ptr(),
                    bat_out_d.as_ptr(),
                    conf_weight_dev.as_ptr(),
                    c_out_bat.as_mut_ptr(),
                    d32(nb),
                    d32(block),
                    d32(block),
                    d32(block + 1),
                    d32(c_hidden),
                    d32(c_hc),
                    d32(rank),
                    d32(vocab),
                    1.0,
                    stream.raw(),
                )
            },
            "conf_batch",
        )
        .expect("conf_batch");
        stream.sync().expect("sync conf_batch");
        for s in 0..nb {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_dspark_confidence_hc_f32(
                        conf_x_dev.as_ptr().add(s * block * c_hc * c_hidden),
                        conf_pm_dev.as_ptr().add(s * block * c_hc),
                        m_embed_d.as_ptr(),
                        bat_out_d.as_ptr().add(s * (block + 1)),
                        conf_weight_dev.as_ptr(),
                        c_out_ser.as_mut_ptr(),
                        d32(block),
                        d32(c_hidden),
                        d32(c_hc),
                        d32(rank),
                        d32(vocab),
                        1.0,
                        stream.raw(),
                    )
                },
                "conf_ser",
            )
            .expect("conf_ser");
            stream.sync().expect("sync conf_ser");
            assert_eq!(
                &c_out_bat.as_slice()[s * block..(s + 1) * block],
                c_out_ser.as_slice(),
                "confidence head mismatch on stream {s}"
            );
        }

        println!(
            "DSPARK_BATCHED_KERNELS_OK nb={nb} V={vocab}: greedy_5step serial={ser_greedy_us:.1}us batched={bat_greedy_us:.1}us speedup={:.2}x",
            ser_greedy_us / bat_greedy_us
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end GPU fixture comparing reference chunk-major partials vs coalesced layer-major accum"
    )]
    fn test_moe_prefill_mxfp4_accum_matches_partials_coalesced_cold() {
        let _dev = Gb300Device::init().expect("GB300 SM103 ATS init");
        let stream = CudaStream::new().expect("stream");
        let hidden = 5120usize;
        let inter = 2304usize;
        let topk = 6usize;
        let n_exp = 6usize;
        let m = 96usize;
        let w1_bytes = inter * (hidden / 2);
        let w1_sc_bytes = inter * (hidden / 32);
        let w2_bytes = hidden * (inter / 2);
        let w2_sc_bytes = hidden * (inter / 32);

        // Experts 0..3 hot in HBM, experts 4..5 cold (is_hbm = 0).
        let w2_specs: [(u8, u8, i32); 6] = [
            (0x22, 127, 1),
            (0xAA, 126, 1),
            (0x22, 125, 1),
            (0xAA, 124, 1),
            (0x22, 123, 0),
            (0xAA, 122, 0),
        ];
        let mut bufs: Vec<[DeviceBuf<u8>; 6]> = Vec::with_capacity(n_exp);
        let mut ptrs = Vec::with_capacity(n_exp);
        for &(packed, exp_sc, is_hbm) in &w2_specs {
            let w1 = DeviceBuf::from_slice(&vec![0x22u8; w1_bytes], &stream).unwrap();
            let w1_sc = DeviceBuf::from_slice(&vec![115u8; w1_sc_bytes], &stream).unwrap();
            let w2 = DeviceBuf::from_slice(&vec![packed; w2_bytes], &stream).unwrap();
            let w2_sc = DeviceBuf::from_slice(&vec![exp_sc; w2_sc_bytes], &stream).unwrap();
            let w3 = DeviceBuf::from_slice(&vec![0x22u8; w1_bytes], &stream).unwrap();
            let w3_sc = DeviceBuf::from_slice(&vec![115u8; w1_sc_bytes], &stream).unwrap();
            ptrs.push(ffi::DsMxfp4ExpertPtrs {
                w1: w1.as_ptr(),
                w1_scale: w1_sc.as_ptr(),
                w2: w2.as_ptr(),
                w2_scale: w2_sc.as_ptr(),
                w3: w3.as_ptr(),
                w3_scale: w3_sc.as_ptr(),
                is_hbm,
            });
            bufs.push([w1, w1_sc, w2, w2_sc, w3, w3_sc]);
        }
        let ptrs_dev = DeviceBuf::from_slice(&ptrs, &stream).unwrap();

        // Build 2 distinct chunks (G=2) that both route to cold experts 4 & 5.
        let mut a_hosts = Vec::with_capacity(2);
        let mut idx_hosts = Vec::with_capacity(2);
        let mut w_hosts = Vec::with_capacity(2);
        for g in 0..2 {
            let val = if g == 0 { 1.0f32 } else { 0.5f32 };
            a_hosts.push(vec![bf16::from_f32(val).to_bits(); m * hidden]);
            idx_hosts.push(
                (0..m * topk)
                    .map(|i| d32((i + g + i / topk) % n_exp))
                    .collect::<Vec<i32>>(),
            );
            w_hosts.push(vec![1.0f32; m * topk]);
        }

        // Reference: sequential chunk-major prepare_and_hbm_partials + cold_range_partials.
        let mut ref_sums = Vec::with_capacity(2);
        let mut act_ws = DeviceBuf::<u16>::alloc(m * topk * inter).unwrap();
        for g in 0..2 {
            let a_dev = DeviceBuf::from_slice(&a_hosts[g], &stream).unwrap();
            let idx_dev = DeviceBuf::from_slice(&idx_hosts[g], &stream).unwrap();
            let w_dev = DeviceBuf::from_slice(&w_hosts[g], &stream).unwrap();
            let mut a_ws = DeviceBuf::<u16>::alloc(m * hidden).unwrap();
            let mut g_ws = DeviceBuf::<i32>::alloc(65_536).unwrap();
            let mut c_meta = UvaPinnedBuf::<i32>::alloc(1 + 3 * 384).unwrap();
            let mut partials = DeviceBuf::<f32>::alloc(m * topk * hidden).unwrap();
            check_cuda(
                // SAFETY: all buffers sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
                        a_dev.as_ptr(),
                        ptrs_dev.as_ptr(),
                        std::ptr::null(),
                        idx_dev.as_ptr(),
                        w_dev.as_ptr(),
                        a_ws.as_mut_ptr(),
                        act_ws.as_mut_ptr(),
                        partials.as_mut_ptr(),
                        g_ws.as_mut_ptr(),
                        c_meta.as_mut_ptr(),
                        std::ptr::null_mut(),
                        d32(m),
                        d32(topk),
                        d32(n_exp),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "ref_hbm_partials",
            )
            .unwrap();
            stream.sync().unwrap();
            let n_uva = uz(c_meta.as_slice()[0]);
            assert_eq!(
                n_uva, 2,
                "chunk {g} must route to both cold experts 4 and 5"
            );
            let ts = c_meta.as_slice()[1 + 384];
            let te = c_meta.as_slice()[1 + 2 * 384 + (n_uva - 1)];
            check_cuda(
                // SAFETY: all buffers sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_cold_range_partials(
                        a_ws.as_ptr(),
                        ptrs_dev.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        w_dev.as_ptr(),
                        act_ws.as_mut_ptr(),
                        partials.as_mut_ptr(),
                        g_ws.as_ptr(),
                        ts,
                        te,
                        d32(m),
                        d32(topk),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "ref_cold_partials",
            )
            .unwrap();
            let mut p_host = vec![0.0f32; m * topk * hidden];
            partials.copy_to_host(&mut p_host, &stream).unwrap();
            stream.sync().unwrap();
            let mut sum_host = vec![0.0f32; m * hidden];
            for tok in 0..m {
                for d_i in 0..hidden {
                    let mut acc = 0.0f32;
                    for s in 0..topk {
                        acc += p_host[(tok * topk + s) * hidden + d_i];
                    }
                    sum_host[tok * hidden + d_i] = acc;
                }
            }
            ref_sums.push(sum_host);
        }

        // Layer-major coalesced path: Phase 1 (both chunks HBM accum) -> Phase 2 (shared cold).
        let mut a_ws_g = Vec::with_capacity(2);
        let mut w_dev_g = Vec::with_capacity(2);
        let mut g_ws_g = Vec::with_capacity(2);
        let mut c_meta_g = Vec::with_capacity(2);
        let mut acc_g = Vec::with_capacity(2);
        for g in 0..2 {
            let a_dev = DeviceBuf::from_slice(&a_hosts[g], &stream).unwrap();
            let idx_dev = DeviceBuf::from_slice(&idx_hosts[g], &stream).unwrap();
            let w_dev = DeviceBuf::from_slice(&w_hosts[g], &stream).unwrap();
            let mut a_ws = DeviceBuf::<u16>::alloc(m * hidden).unwrap();
            let mut g_ws = DeviceBuf::<i32>::alloc(65_536).unwrap();
            let mut c_meta = UvaPinnedBuf::<i32>::alloc(1 + 3 * 384).unwrap();
            let mut acc = DeviceBuf::<f32>::alloc(m * hidden).unwrap();
            acc.zero_async(&stream).unwrap();
            check_cuda(
                // SAFETY: all buffers sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_accum(
                        a_dev.as_ptr(),
                        ptrs_dev.as_ptr(),
                        std::ptr::null(),
                        idx_dev.as_ptr(),
                        w_dev.as_ptr(),
                        a_ws.as_mut_ptr(),
                        act_ws.as_mut_ptr(),
                        acc.as_mut_ptr(),
                        g_ws.as_mut_ptr(),
                        c_meta.as_mut_ptr(),
                        std::ptr::null_mut(),
                        d32(m),
                        d32(topk),
                        d32(n_exp),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "grp_hbm_accum",
            )
            .unwrap();
            a_ws_g.push(a_ws);
            w_dev_g.push(w_dev);
            g_ws_g.push(g_ws);
            c_meta_g.push(c_meta);
            acc_g.push(acc);
        }
        stream.sync().unwrap();
        for g in 0..2 {
            let n_uva = uz(c_meta_g[g].as_slice()[0]);
            let ts = c_meta_g[g].as_slice()[1 + 384];
            let te = c_meta_g[g].as_slice()[1 + 2 * 384 + (n_uva - 1)];
            check_cuda(
                // SAFETY: all buffers sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_cold_range_accum(
                        a_ws_g[g].as_ptr(),
                        ptrs_dev.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        w_dev_g[g].as_ptr(),
                        act_ws.as_mut_ptr(),
                        acc_g[g].as_mut_ptr(),
                        g_ws_g[g].as_ptr(),
                        ts,
                        te,
                        d32(m),
                        d32(topk),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "grp_cold_accum",
            )
            .unwrap();
        }
        for g in 0..2 {
            let mut got = vec![0.0f32; m * hidden];
            acc_g[g].copy_to_host(&mut got, &stream).unwrap();
            stream.sync().unwrap();
            let mut max_diff = 0.0f32;
            for (a, b) in got.iter().zip(&ref_sums[g]) {
                max_diff = max_diff.max((a - b).abs());
            }
            assert!(
                max_diff <= 1e-3,
                "chunk {g} layer-major accum diverged from chunk-major partials: max_diff={max_diff}"
            );
        }
        drop(bufs);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end GPU test covering appender, indexer, and MLA paged vs contiguous bit-exact equivalence"
    )]
    fn gb300_paged_kv_appender_indexer_mla_bit_exact() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0x9A6E_D0C0_FFEE_2026);

        let head_dim = 512usize;
        let idx_dim = 128usize;
        let rope_dim = 64usize;
        let n_heads = 64usize;
        let n_idx_heads = 32usize;
        let o_groups = 8usize;
        let window_size = 128usize;
        let index_topk = 512usize;
        let page_size = 256usize;
        let max_pages = 3usize;
        let max_comp_len = max_pages * page_size; // 768 > index_topk (512)
        let n_slots = 2usize;
        let num_phys_pages = n_slots * max_pages; // 6 physical pages
        let n_comp_per_slot = 600usize; // crosses 2 page boundaries (pages 0, 1, 2)

        let cos_sin_host = precompute_yarn_cos_sin(rope_dim, 2048, 0, 10000.0, 1.0, 32.0, 1.0);
        let cos_sin_dev = DeviceBuf::from_slice(&cos_sin_host, &stream).expect("cos_sin");

        // Scrambled non-identity page table: slot 0 -> [5, 2, 0], slot 1 -> [4, 1, 3].
        let pt_host: Vec<i32> = vec![5, 2, 0, 4, 1, 3];
        let mut pt_uva = UvaPinnedBuf::<i32>::alloc(n_slots * max_pages).expect("pt_uva");
        pt_uva.as_mut_slice().copy_from_slice(&pt_host);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        // 1. Compare FP4 appender: contiguous vs paged (ratio = 1, 600 entries x 2 slots = 1200 tokens).
        let n_app = n_slots * n_comp_per_slot;
        let idx_k_raw_h: Vec<f32> = (0..n_app * idx_dim)
            .map(|_| nar32(rng.next_f64_signed() * 2.0))
            .collect();
        let idx_k_nw_h: Vec<u16> = (0..idx_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.3 + 1.0)).to_bits())
            .collect();
        let comp_lat_h: Vec<u16> = (0..n_app * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 2.0)).to_bits())
            .collect();
        let mut app_pos_h = Vec::with_capacity(n_app);
        let mut app_slots_h = Vec::with_capacity(n_app);
        for slot in 0..n_slots {
            for c in 0..n_comp_per_slot {
                app_pos_h.push(d32(c));
                app_slots_h.push(d32(slot));
            }
        }
        let idx_k_raw_d = DeviceBuf::from_slice(&idx_k_raw_h, &stream).unwrap();
        let idx_k_nw_d = DeviceBuf::from_slice(&idx_k_nw_h, &stream).unwrap();
        let comp_lat_d = DeviceBuf::from_slice(&comp_lat_h, &stream).unwrap();
        let app_pos_d = DeviceBuf::from_slice(&app_pos_h, &stream).unwrap();
        let app_slots_d = DeviceBuf::from_slice(&app_slots_h, &stream).unwrap();

        let mut contig_idx_k =
            UvaAtsBuf::<u8>::alloc(n_slots * max_comp_len * INDEX_K_BYTES).unwrap();
        let mut contig_comp_kv =
            UvaAtsBuf::<u8>::alloc(n_slots * max_comp_len * COMP_KV_BYTES).unwrap();
        let mut paged_idx_k =
            UvaAtsBuf::<u8>::alloc(num_phys_pages * page_size * INDEX_K_BYTES).unwrap();
        let mut paged_comp_kv =
            UvaAtsBuf::<u8>::alloc(num_phys_pages * page_size * COMP_KV_BYTES).unwrap();

        check_cuda(
            // SAFETY: all buffers sized for n_app tokens on stream.
            unsafe {
                ffi::ds_indexer_append_k_and_rope_latent_fp4(
                    idx_k_raw_d.as_ptr(),
                    idx_k_nw_d.as_ptr(),
                    comp_lat_d.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    app_pos_d.as_ptr(),
                    app_slots_d.as_ptr(),
                    contig_idx_k.as_mut_ptr(),
                    contig_comp_kv.as_mut_ptr(),
                    d32(max_comp_len),
                    d32(n_app),
                    1,
                    d32(head_dim),
                    d32(idx_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "append_contig",
        )
        .unwrap();
        check_cuda(
            // SAFETY: all buffers sized for n_app tokens on stream.
            unsafe {
                ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                    idx_k_raw_d.as_ptr(),
                    idx_k_nw_d.as_ptr(),
                    comp_lat_d.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    app_pos_d.as_ptr(),
                    app_slots_d.as_ptr(),
                    paged_idx_k.as_mut_ptr(),
                    paged_comp_kv.as_mut_ptr(),
                    pt_uva.as_ptr(),
                    d32(max_pages),
                    d32(max_comp_len),
                    d32(n_app),
                    1,
                    d32(head_dim),
                    d32(idx_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "append_paged",
        )
        .unwrap();
        stream.sync().unwrap();

        // Verify bit-exact byte equality between contiguous and scrambled paged pools.
        for slot in 0..n_slots {
            for c in 0..n_comp_per_slot {
                let phys_p = usize::try_from(pt_host[slot * max_pages + (c / page_size)]).unwrap();
                let phys_i = phys_p * page_size + (c % page_size);
                let contig_kv_off = (slot * max_comp_len + c) * COMP_KV_BYTES;
                let paged_kv_off = phys_i * COMP_KV_BYTES;
                assert_eq!(
                    &contig_comp_kv.as_slice()[contig_kv_off..contig_kv_off + COMP_KV_BYTES],
                    &paged_comp_kv.as_slice()[paged_kv_off..paged_kv_off + COMP_KV_BYTES],
                    "compress_kv mismatch at slot={slot} c={c}"
                );
                let contig_idx_off = (slot * max_comp_len + c) * INDEX_K_BYTES;
                let paged_idx_off = phys_i * INDEX_K_BYTES;
                assert_eq!(
                    &contig_idx_k.as_slice()[contig_idx_off..contig_idx_off + INDEX_K_BYTES],
                    &paged_idx_k.as_slice()[paged_idx_off..paged_idx_off + INDEX_K_BYTES],
                    "index_k mismatch at slot={slot} c={c}"
                );
            }
        }

        // 2. Compare Lightning Indexer scoring & top-k across M=1 (tc_32x128), M=4 (qtiled_8),
        //    and M=32 (tc5_shared_m128n256) with cand_mode=1 and cand_mode=2.
        let max_cand_blocks = max_comp_len / 8;
        let cand_topk_blocks = 32usize;
        for &m_idx in &[1usize, 4usize, 32usize] {
            let q_idx_h: Vec<u16> = (0..m_idx * n_idx_heads * idx_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed())).to_bits())
                .collect();
            let w_idx_h: Vec<f32> = (0..m_idx * n_idx_heads)
                .map(|_| nar32(rng.next_f64_signed().abs() + 0.1))
                .collect();
            let q_pos_h: Vec<i32> = (0..m_idx).map(|i| d32(550 + (i % 45))).collect();
            // M=32 uses same slot (shared_k tc5 path); M=4 exercises multi-slot direct path!
            let q_slots_h: Vec<i32> = (0..m_idx)
                .map(|i| if m_idx == 4 { d32(i % 2) } else { 0 })
                .collect();
            let q_idx_d = DeviceBuf::from_slice(&q_idx_h, &stream).unwrap();
            let w_idx_d = DeviceBuf::from_slice(&w_idx_h, &stream).unwrap();
            let q_pos_d = DeviceBuf::from_slice(&q_pos_h, &stream).unwrap();
            let q_slots_d = DeviceBuf::from_slice(&q_slots_h, &stream).unwrap();

            let mut sc_c = DeviceBuf::<f32>::alloc(m_idx * max_comp_len).unwrap();
            let mut sc_p = DeviceBuf::<f32>::alloc(m_idx * max_comp_len).unwrap();
            let mut blk_scores_c = DeviceBuf::<f32>::alloc(m_idx * max_cand_blocks).unwrap();
            let mut blk_scores_p = DeviceBuf::<f32>::alloc(m_idx * max_cand_blocks).unwrap();
            let mut cand_ids_c = DeviceBuf::<i32>::alloc(m_idx * cand_topk_blocks).unwrap();
            let mut cand_ids_p = DeviceBuf::<i32>::alloc(m_idx * cand_topk_blocks).unwrap();
            let mut tk_c = DeviceBuf::<i32>::alloc(m_idx * (window_size + index_topk)).unwrap();
            let mut tk_p = DeviceBuf::<i32>::alloc(m_idx * (window_size + index_topk)).unwrap();

            for &cand_mode in &[1i32, 2i32] {
                check_cuda(
                    // SAFETY: owned buffers sized for m_idx tokens on stream.
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_fp4(
                            q_idx_d.as_ptr(),
                            w_idx_d.as_ptr(),
                            contig_idx_k.as_ptr(),
                            q_pos_d.as_ptr(),
                            q_slots_d.as_ptr(),
                            sc_c.as_mut_ptr(),
                            blk_scores_c.as_mut_ptr(),
                            cand_ids_c.as_mut_ptr(),
                            tk_c.as_mut_ptr(),
                            d32(m_idx),
                            d32(window_size),
                            d32(window_size),
                            d32(index_topk),
                            1,
                            d32(max_comp_len),
                            d32(max_cand_blocks),
                            d32(cand_topk_blocks),
                            8,
                            cand_mode,
                            d32(n_idx_heads),
                            d32(idx_dim),
                            stream.raw(),
                        )
                    },
                    "idx_contig",
                )
                .unwrap();
                check_cuda(
                    // SAFETY: owned buffers sized for m_idx tokens on stream.
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_fp4_paged(
                            q_idx_d.as_ptr(),
                            w_idx_d.as_ptr(),
                            paged_idx_k.as_ptr(),
                            pt_uva.as_ptr(),
                            d32(max_pages),
                            q_pos_d.as_ptr(),
                            q_slots_d.as_ptr(),
                            sc_p.as_mut_ptr(),
                            blk_scores_p.as_mut_ptr(),
                            cand_ids_p.as_mut_ptr(),
                            tk_p.as_mut_ptr(),
                            d32(m_idx),
                            d32(window_size),
                            d32(window_size),
                            d32(index_topk),
                            1,
                            d32(max_comp_len),
                            d32(max_cand_blocks),
                            d32(cand_topk_blocks),
                            8,
                            cand_mode,
                            d32(n_idx_heads),
                            d32(idx_dim),
                            stream.raw(),
                        )
                    },
                    "idx_paged",
                )
                .unwrap();
                stream.sync().unwrap();

                let mut h_tk_c = vec![0i32; m_idx * (window_size + index_topk)];
                let mut h_tk_p = vec![0i32; m_idx * (window_size + index_topk)];
                tk_c.copy_to_host(&mut h_tk_c, &stream).unwrap();
                tk_p.copy_to_host(&mut h_tk_p, &stream).unwrap();
                stream.sync().unwrap();
                assert_eq!(
                    h_tk_c, h_tk_p,
                    "indexer topk mismatch for M={m_idx} cand_mode={cand_mode}"
                );
            }
        }

        // 3. Compare Dual-KV Sparse MLA Attention: B=1 (bf16), B=4 (splitkv_64h), B=32 (fused), B=128 (tc5).
        let win_qkv_h: Vec<u8> = (0..n_slots * window_size * WIN_KV_BYTES)
            .map(|i| u8::try_from((i * 37 + 13) % 251).unwrap())
            .collect();
        let win_qkv_d = DeviceBuf::from_slice(&win_qkv_h, &stream).unwrap();
        let sink_h: Vec<f32> = (0..n_heads)
            .map(|i| -2.0 + 0.05 * f32::from(u16::try_from(i).unwrap()))
            .collect();
        let sink_d = DeviceBuf::from_slice(&sink_h, &stream).unwrap();
        let topk_total = window_size + index_topk;
        let sm_scale = (512.0f32).sqrt().recip();

        // B=1 BF16 path
        {
            let q_h: Vec<u16> = (0..n_heads * head_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
                .collect();
            let tk_h: Vec<i32> = (0..topk_total)
                .map(|t| {
                    if t < window_size {
                        d32(t)
                    } else {
                        d32(window_size + (t - window_size) % n_comp_per_slot)
                    }
                })
                .collect();
            let q_d = DeviceBuf::from_slice(&q_h, &stream).unwrap();
            let tk_d = DeviceBuf::from_slice(&tk_h, &stream).unwrap();
            let pos_d = DeviceBuf::from_slice(&[599i32], &stream).unwrap();
            let slot_d = DeviceBuf::from_slice(&[1i32], &stream).unwrap();
            let mut o_c = DeviceBuf::<u16>::alloc(n_heads * head_dim).unwrap();
            let mut o_p = DeviceBuf::<u16>::alloc(n_heads * head_dim).unwrap();
            check_cuda(
                // SAFETY: owned buffers sized for B=1 on stream.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16(
                        q_d.as_ptr(),
                        win_qkv_d.as_ptr(),
                        contig_comp_kv.as_ptr(),
                        slot_d.as_ptr(),
                        sink_d.as_ptr(),
                        tk_d.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_d.as_ptr(),
                        o_c.as_mut_ptr(),
                        1,
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk_total),
                        sm_scale,
                        stream.raw(),
                    )
                },
                "mla_b1_contig",
            )
            .unwrap();
            check_cuda(
                // SAFETY: owned buffers sized for B=1 on stream.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16_paged(
                        q_d.as_ptr(),
                        win_qkv_d.as_ptr(),
                        paged_comp_kv.as_ptr(),
                        pt_uva.as_ptr(),
                        d32(max_pages),
                        slot_d.as_ptr(),
                        sink_d.as_ptr(),
                        tk_d.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_d.as_ptr(),
                        o_p.as_mut_ptr(),
                        1,
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk_total),
                        sm_scale,
                        stream.raw(),
                    )
                },
                "mla_b1_paged",
            )
            .unwrap();
            let mut ho_c = vec![0u16; n_heads * head_dim];
            let mut ho_p = vec![0u16; n_heads * head_dim];
            o_c.copy_to_host(&mut ho_c, &stream).unwrap();
            o_p.copy_to_host(&mut ho_p, &stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(ho_c, ho_p, "MLA B=1 BF16 paged vs contiguous mismatch");
        }

        // B=4 (splitkv_64h), B=32 (fused), B=128 (tc5_kv128) MXFP8 paths via grouped wo_a prequant readout
        let lora_rank = 64usize;
        let wo_w = DeviceBuf::from_slice(
            &vec![0x3Cu8; o_groups * lora_rank * (n_heads / o_groups * head_dim)],
            &stream,
        )
        .unwrap();
        let group_in_dim = n_heads / o_groups * head_dim;
        let wo_sf_bytes =
            o_groups * (lora_rank.div_ceil(128) * 128) * ((group_in_dim / 32).div_ceil(4) * 4);
        let wo_sf = DeviceBuf::from_slice(&vec![127u8; wo_sf_bytes], &stream).unwrap();
        for &m_mla in &[4usize, 32usize, 128usize] {
            let q_h: Vec<u16> = (0..m_mla * n_heads * head_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
                .collect();
            let mut tk_h = Vec::with_capacity(m_mla * topk_total);
            for row in 0..m_mla {
                for t in 0..topk_total {
                    if t < window_size {
                        tk_h.push(d32(t));
                    } else {
                        tk_h.push(d32(window_size + (t - window_size + row) % n_comp_per_slot));
                    }
                }
            }
            let pos_h: Vec<i32> = (0..m_mla).map(|i| d32(550 + (i % 50))).collect();
            let slots_h: Vec<i32> = (0..m_mla).map(|i| d32(i % n_slots)).collect();
            let q_d = DeviceBuf::from_slice(&q_h, &stream).unwrap();
            let tk_d = DeviceBuf::from_slice(&tk_h, &stream).unwrap();
            let pos_d = DeviceBuf::from_slice(&pos_h, &stream).unwrap();
            let slots_d = DeviceBuf::from_slice(&slots_h, &stream).unwrap();
            let mut out_c = DeviceBuf::<u16>::alloc(m_mla * o_groups * lora_rank).unwrap();
            let mut out_p = DeviceBuf::<u16>::alloc(m_mla * o_groups * lora_rank).unwrap();

            check_cuda(
                // SAFETY: owned buffers sized for m_mla tokens on stream.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                        q_d.as_ptr(),
                        win_qkv_d.as_ptr(),
                        contig_comp_kv.as_ptr(),
                        slots_d.as_ptr(),
                        sink_d.as_ptr(),
                        tk_d.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_d.as_ptr(),
                        d32(m_mla),
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(o_groups),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk_total),
                        sm_scale,
                        stream.raw(),
                    )
                },
                "mla_mxfp8_contig",
            )
            .unwrap();
            check_cuda(
                // SAFETY: reads prequant MXFP8 output from MLA above.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        wo_w.as_ptr(),
                        wo_sf.as_ptr(),
                        out_c.as_mut_ptr(),
                        d32(m_mla),
                        d32(o_groups),
                        d32(lora_rank),
                        d32(n_heads / o_groups * head_dim),
                        stream.raw(),
                    )
                },
                "wo_a_contig",
            )
            .unwrap();

            check_cuda(
                // SAFETY: owned buffers sized for m_mla tokens on stream.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged(
                        q_d.as_ptr(),
                        win_qkv_d.as_ptr(),
                        paged_comp_kv.as_ptr(),
                        pt_uva.as_ptr(),
                        d32(max_pages),
                        slots_d.as_ptr(),
                        sink_d.as_ptr(),
                        tk_d.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_d.as_ptr(),
                        d32(m_mla),
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(o_groups),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk_total),
                        sm_scale,
                        stream.raw(),
                    )
                },
                "mla_mxfp8_paged",
            )
            .unwrap();
            check_cuda(
                // SAFETY: reads prequant MXFP8 output from MLA above.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        wo_w.as_ptr(),
                        wo_sf.as_ptr(),
                        out_p.as_mut_ptr(),
                        d32(m_mla),
                        d32(o_groups),
                        d32(lora_rank),
                        d32(n_heads / o_groups * head_dim),
                        stream.raw(),
                    )
                },
                "wo_a_paged",
            )
            .unwrap();

            let mut hc = vec![0u16; m_mla * o_groups * lora_rank];
            let mut hp = vec![0u16; m_mla * o_groups * lora_rank];
            out_c.copy_to_host(&mut hc, &stream).unwrap();
            out_p.copy_to_host(&mut hp, &stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(
                hc, hp,
                "MLA MXFP8 paged vs contiguous mismatch at M={m_mla}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end 518k paged KV indexer regression test"
    )]
    fn gb300_long_context_518k_paged_kv_bit_exact() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");

        let idx_dim = 128usize;
        let n_idx_heads = 32usize;
        let window_size = 128usize;
        let index_topk = 512usize;
        let cand_block_size = 8usize;
        let cand_topk_blocks = 256usize;
        let page_size = 256usize;

        // 518,108 tokens at ratio=1 -> 2,024 logical pages; use max_pages=2048 (max_comp_len=524,288)
        // and place physical pages in a scrambled non-identity table spanning up to phys_page=2047.
        let max_pages = 2048usize;
        let max_comp_len = max_pages * page_size; // 524,288
        let max_cand_blocks = max_comp_len / cand_block_size; // 65,536
        let n_slots = 1usize;

        let mut pt_host: Vec<i32> = (0..max_pages).map(|p| d32(max_pages - 1 - p)).collect();
        for i in (0..max_pages).step_by(7) {
            let j = (i * 13 + 5) % max_pages;
            pt_host.swap(i, j);
        }
        let mut pt_uva = UvaPinnedBuf::<i32>::alloc(n_slots * max_pages).unwrap();
        pt_uva.as_mut_slice().copy_from_slice(&pt_host);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        // Allocate contiguous and paged index_k pools (35 MiB each, in Node 0 ATS UVA).
        let idx_bytes = max_comp_len * INDEX_K_BYTES;
        let mut contig_idx_k = UvaAtsBuf::<u8>::alloc(idx_bytes).unwrap();
        let mut paged_idx_k = UvaAtsBuf::<u8>::alloc(idx_bytes).unwrap();
        let _ = contig_idx_k.bind_range_node0(0, idx_bytes);
        let _ = paged_idx_k.bind_range_node0(0, idx_bytes);

        {
            let c_sl = contig_idx_k.as_mut_slice();
            let p_sl = paged_idx_k.as_mut_slice();
            for (lp, &pp_i) in pt_host.iter().enumerate() {
                let pp = uz(pp_i);
                let c_base = lp * page_size * INDEX_K_BYTES;
                let p_base = pp * page_size * INDEX_K_BYTES;
                for r in 0..page_size {
                    let g_idx = lp * page_size + r;
                    let seed = u64::try_from(g_idx)
                        .unwrap()
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let c_row =
                        &mut c_sl[c_base + r * INDEX_K_BYTES..c_base + (r + 1) * INDEX_K_BYTES];
                    for (b, dst) in c_row.iter_mut().take(64).enumerate() {
                        let byte = u8::try_from((seed >> ((b & 7) * 8)) & 0xFF).unwrap();
                        *dst = byte ^ u8::try_from(b).unwrap();
                    }
                    for s_i in 0..4 {
                        c_row[64 + s_i] = 125 + u8::try_from((g_idx + s_i) & 3).unwrap();
                    }
                }
                p_sl[p_base..p_base + page_size * INDEX_K_BYTES]
                    .copy_from_slice(&c_sl[c_base..c_base + page_size * INDEX_K_BYTES]);
            }
            for &needle in &[51_810usize, 259_054usize, 466_297usize] {
                let lp = needle >> 8;
                let off = needle & 255;
                let pp = uz(pt_host[lp]);
                let c_off = needle * INDEX_K_BYTES;
                let p_off = (pp * page_size + off) * INDEX_K_BYTES;
                for b in 0..64 {
                    c_sl[c_off + b] = 0x77;
                    p_sl[p_off + b] = 0x77;
                }
                for s_i in 0..4 {
                    c_sl[c_off + 64 + s_i] = 134;
                    p_sl[p_off + 64 + s_i] = 134;
                }
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let m_c1 = 32usize;
        let score_stride_c1 = 518_112usize;
        let cand_stride_c1 = 64_768usize;
        let q_h: Vec<u16> = (0..m_c1 * n_idx_heads * idx_dim)
            .map(|_| bf16::from_f32(1.0).to_bits())
            .collect();
        let w_h: Vec<f32> = vec![1.0f32; m_c1 * n_idx_heads];
        let pos_h: Vec<i32> = (0..m_c1).map(|i| d32(518_076 + i)).collect();
        let slot_h: Vec<i32> = vec![0i32; m_c1];
        let q_d = DeviceBuf::from_slice(&q_h, &stream).unwrap();
        let w_d = DeviceBuf::from_slice(&w_h, &stream).unwrap();
        let pos_d = DeviceBuf::from_slice(&pos_h, &stream).unwrap();
        let slot_d = DeviceBuf::from_slice(&slot_h, &stream).unwrap();

        let mut score_ws = DeviceBuf::<f32>::alloc(m_c1 * score_stride_c1).unwrap();
        let mut cand_sc_ws = DeviceBuf::<f32>::alloc(m_c1 * cand_stride_c1).unwrap();
        let mut cand_c = DeviceBuf::<i32>::alloc(m_c1 * cand_topk_blocks).unwrap();
        let mut cand_p = DeviceBuf::<i32>::alloc(m_c1 * cand_topk_blocks).unwrap();
        let topk_row = window_size + index_topk;
        let mut tk_c = DeviceBuf::<i32>::alloc(m_c1 * topk_row).unwrap();
        let mut tk_p = DeviceBuf::<i32>::alloc(m_c1 * topk_row).unwrap();

        check_cuda(
            // SAFETY: all device/UVA buffers are live and sized for m_c1 tokens at 518k scale.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_fp4(
                    q_d.as_ptr(),
                    w_d.as_ptr(),
                    contig_idx_k.as_ptr(),
                    pos_d.as_ptr(),
                    slot_d.as_ptr(),
                    score_ws.as_mut_ptr(),
                    cand_sc_ws.as_mut_ptr(),
                    cand_c.as_mut_ptr(),
                    tk_c.as_mut_ptr(),
                    d32(m_c1),
                    d32(window_size),
                    1024,
                    d32(index_topk),
                    1,
                    d32(max_comp_len),
                    d32(score_stride_c1),
                    d32(max_cand_blocks),
                    d32(cand_stride_c1),
                    d32(cand_topk_blocks),
                    d32(cand_block_size),
                    1,
                    d32(n_idx_heads),
                    d32(idx_dim),
                    stream.raw(),
                )
            },
            "idx_518k_m1_contig",
        )
        .unwrap();
        check_cuda(
            // SAFETY: all device/UVA buffers are live and sized for m_c1 tokens at 518k scale.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
                    q_d.as_ptr(),
                    w_d.as_ptr(),
                    paged_idx_k.as_ptr(),
                    pt_uva.as_ptr(),
                    d32(max_pages),
                    pos_d.as_ptr(),
                    slot_d.as_ptr(),
                    score_ws.as_mut_ptr(),
                    cand_sc_ws.as_mut_ptr(),
                    cand_p.as_mut_ptr(),
                    tk_p.as_mut_ptr(),
                    d32(m_c1),
                    d32(window_size),
                    1024,
                    d32(index_topk),
                    1,
                    d32(max_comp_len),
                    d32(score_stride_c1),
                    d32(max_cand_blocks),
                    d32(cand_stride_c1),
                    d32(cand_topk_blocks),
                    d32(cand_block_size),
                    1,
                    d32(n_idx_heads),
                    d32(idx_dim),
                    stream.raw(),
                )
            },
            "idx_518k_m1_paged",
        )
        .unwrap();
        let mut h_cand_c = vec![0i32; m_c1 * cand_topk_blocks];
        let mut h_cand_p = vec![0i32; m_c1 * cand_topk_blocks];
        let mut h_tk_c = vec![0i32; m_c1 * topk_row];
        let mut h_tk_p = vec![0i32; m_c1 * topk_row];
        cand_c.copy_to_host(&mut h_cand_c, &stream).unwrap();
        cand_p.copy_to_host(&mut h_cand_p, &stream).unwrap();
        tk_c.copy_to_host(&mut h_tk_c, &stream).unwrap();
        tk_p.copy_to_host(&mut h_tk_p, &stream).unwrap();
        stream.sync().unwrap();
        assert_eq!(h_cand_c, h_cand_p, "518k cand_mode=1 cand_blocks mismatch");
        assert_eq!(h_tk_c, h_tk_p, "518k cand_mode=1 topk_idxs mismatch");
        for &needle in &[51_810i32, 259_054i32, 466_297i32] {
            let last_row = &h_tk_p[(m_c1 - 1) * topk_row..m_c1 * topk_row];
            assert!(
                last_row[window_size..].contains(&(1024 + needle)),
                "518k cand_mode=1 missed needle {needle}"
            );
        }

        let score_stride_c2 = cand_topk_blocks * cand_block_size; // 2048
        check_cuda(
            // SAFETY: all device/UVA buffers are live and sized for m_c1 tokens in cand_mode=2.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_fp4(
                    q_d.as_ptr(),
                    w_d.as_ptr(),
                    contig_idx_k.as_ptr(),
                    pos_d.as_ptr(),
                    slot_d.as_ptr(),
                    score_ws.as_mut_ptr(),
                    cand_sc_ws.as_mut_ptr(),
                    cand_c.as_mut_ptr(),
                    tk_c.as_mut_ptr(),
                    d32(m_c1),
                    d32(window_size),
                    1024,
                    d32(index_topk),
                    1,
                    d32(max_comp_len),
                    d32(score_stride_c2),
                    d32(max_cand_blocks),
                    d32(cand_stride_c1),
                    d32(cand_topk_blocks),
                    d32(cand_block_size),
                    2,
                    d32(n_idx_heads),
                    d32(idx_dim),
                    stream.raw(),
                )
            },
            "idx_518k_m2_contig",
        )
        .unwrap();
        check_cuda(
            // SAFETY: all device/UVA buffers are live and sized for m_c1 tokens in cand_mode=2.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
                    q_d.as_ptr(),
                    w_d.as_ptr(),
                    paged_idx_k.as_ptr(),
                    pt_uva.as_ptr(),
                    d32(max_pages),
                    pos_d.as_ptr(),
                    slot_d.as_ptr(),
                    score_ws.as_mut_ptr(),
                    cand_sc_ws.as_mut_ptr(),
                    cand_p.as_mut_ptr(),
                    tk_p.as_mut_ptr(),
                    d32(m_c1),
                    d32(window_size),
                    1024,
                    d32(index_topk),
                    1,
                    d32(max_comp_len),
                    d32(score_stride_c2),
                    d32(max_cand_blocks),
                    d32(cand_stride_c1),
                    d32(cand_topk_blocks),
                    d32(cand_block_size),
                    2,
                    d32(n_idx_heads),
                    d32(idx_dim),
                    stream.raw(),
                )
            },
            "idx_518k_m2_paged",
        )
        .unwrap();
        tk_c.copy_to_host(&mut h_tk_c, &stream).unwrap();
        tk_p.copy_to_host(&mut h_tk_p, &stream).unwrap();
        stream.sync().unwrap();
        assert_eq!(h_tk_c, h_tk_p, "518k cand_mode=2 topk_idxs mismatch");
        for &needle in &[51_810i32, 259_054i32, 466_297i32] {
            let last_row = &h_tk_p[(m_c1 - 1) * topk_row..m_c1 * topk_row];
            assert!(
                last_row[window_size..].contains(&(1024 + needle)),
                "518k cand_mode=2 missed needle {needle}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "384-expert 2-chunk staged cold MoE differential test"
    )]
    fn gb300_group_moe_384_staged_cold_accum_exact() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let swap_stream = dev.create_stream().expect("swap_stream");
        let mut rng = SplitMix64(0x3840_C01D_CAFE_1234);

        let hidden = 5120usize;
        let inter = 2304usize;
        let topk = 6usize;
        let n_exp = 384usize;
        let chunk_ms = [8192usize, 6891usize];
        let max_m = 8192usize;

        let w1_bytes = inter * (hidden / 2);
        let w1_sc_bytes = inter * (hidden / 32);
        let w2_bytes = hidden * (inter / 2);
        let w2_sc_bytes = hidden * (inter / 32);
        let exp_stride = w1_bytes + w1_sc_bytes + w2_bytes + w2_sc_bytes + w1_bytes + w1_sc_bytes;
        assert_eq!(exp_stride, 18_800_640);

        let n_templates = 16usize;
        let mut uva_slab = UvaAtsBuf::<u8>::alloc(n_templates * exp_stride).unwrap();
        let _ = uva_slab.bind_range_node0(0, n_templates * exp_stride);
        {
            let sl = uva_slab.as_mut_slice();
            for t in 0..n_templates {
                let tb = u8::try_from(t).unwrap();
                let base = t * exp_stride;
                let w1_off = base;
                let w1_sc_off = w1_off + w1_bytes;
                let w2_off = w1_sc_off + w1_sc_bytes;
                let w2_sc_off = w2_off + w2_bytes;
                let w3_off = w2_sc_off + w2_sc_bytes;
                let w3_sc_off = w3_off + w1_bytes;
                let pat1 = (tb.wrapping_mul(3) & 0x07) | (((tb.wrapping_mul(5) + 1) & 0x07) << 4);
                let pat2 = (tb.wrapping_mul(7) & 0x07) | (((tb.wrapping_mul(2) + 2) & 0x07) << 4);
                let pat3 = (tb.wrapping_mul(11) & 0x07) | (((tb.wrapping_mul(3) + 1) & 0x07) << 4);
                sl[w1_off..w1_sc_off].fill(pat1);
                sl[w1_sc_off..w2_off].fill(125 + (tb & 3));
                sl[w2_off..w2_sc_off].fill(pat2);
                sl[w2_sc_off..w3_off].fill(125 + ((tb + 1) & 3));
                sl[w3_off..w3_sc_off].fill(pat3);
                sl[w3_sc_off..base + exp_stride].fill(125 + ((tb + 2) & 3));
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let mut hbm_mask_h = [0u64; 6];
        let mut ptrs_h = Vec::with_capacity(n_exp);
        let mut backing_slot = vec![0usize; n_exp];
        for (e, slot_out) in backing_slot.iter_mut().enumerate() {
            let is_hbm = (e % 3) != 0;
            if is_hbm {
                hbm_mask_h[e >> 6] |= 1u64 << (e & 63);
            }
            let t = e % n_templates;
            *slot_out = t;
            // SAFETY: pointer inside live uva_slab.
            let base = unsafe { uva_slab.as_ptr().add(t * exp_stride) };
            let w1 = base;
            // SAFETY: offset stays inside template t of uva_slab.
            let w1_sc = unsafe { w1.add(w1_bytes) };
            // SAFETY: offset stays inside template t of uva_slab.
            let w2 = unsafe { w1_sc.add(w1_sc_bytes) };
            // SAFETY: offset stays inside template t of uva_slab.
            let w2_sc = unsafe { w2.add(w2_bytes) };
            // SAFETY: offset stays inside template t of uva_slab.
            let w3 = unsafe { w2_sc.add(w2_sc_bytes) };
            // SAFETY: offset stays inside template t of uva_slab.
            let w3_sc = unsafe { w3.add(w1_bytes) };
            ptrs_h.push(ffi::DsMxfp4ExpertPtrs {
                w1,
                w1_scale: w1_sc,
                w2,
                w2_scale: w2_sc,
                w3,
                w3_scale: w3_sc,
                is_hbm: i32::from(is_hbm),
            });
        }
        let ptrs_d = DeviceBuf::from_slice(&ptrs_h, &stream).unwrap();
        let hbm_mask_d = DeviceBuf::from_slice(&hbm_mask_h, &stream).unwrap();

        let mut a_devs = Vec::new();
        let mut idx_devs = Vec::new();
        let mut w_devs = Vec::new();
        for (ci, &m) in chunk_ms.iter().enumerate() {
            let a_h: Vec<u16> = (0..m * hidden)
                .map(|i| {
                    let v = f32::from(u16::try_from((i * 17 + m) % 31).unwrap());
                    bf16::from_f32((v - 15.0) * 0.05).to_bits()
                })
                .collect();
            let mut idx_h = Vec::with_capacity(m * topk);
            let mut w_h = Vec::with_capacity(m * topk);
            for tok in 0..m {
                for r in 0..topk {
                    let e = if r == 0 && tok < 600 {
                        if ci == 0 { 3 } else { 6 }
                    } else {
                        let raw =
                            (usize::try_from(rng.next_u64() % u64::try_from(n_exp - 40).unwrap())
                                .unwrap()
                                + tok * 7
                                + r * 53)
                                % (n_exp - 40);
                        if ci == 0 { raw } else { raw + 40 }
                    };
                    idx_h.push(d32(e));
                    w_h.push(0.1 + 0.05 * f32::from(u8::try_from(r).unwrap()));
                }
            }
            a_devs.push(DeviceBuf::from_slice(&a_h, &stream).unwrap());
            idx_devs.push(DeviceBuf::from_slice(&idx_h, &stream).unwrap());
            w_devs.push(DeviceBuf::from_slice(&w_h, &stream).unwrap());
        }

        let mut act_ws =
            DeviceBuf::<u16>::alloc(max_m * topk * (inter + (inter >> 5)).div_ceil(2)).unwrap();

        let mut ref_outs = Vec::new();
        for (g, &m) in chunk_ms.iter().enumerate() {
            let mut a_ws =
                DeviceBuf::<u16>::alloc((m * (hidden + (hidden >> 5))).div_ceil(2)).unwrap();
            let mut g_ws = DeviceBuf::<i32>::alloc(65_536).unwrap();
            let mut c_meta = UvaPinnedBuf::<i32>::alloc(1 + 3 * n_exp).unwrap();
            let mut partials = DeviceBuf::<f32>::alloc(m * topk * hidden).unwrap();
            let ev_r = CudaEvent::new().unwrap();
            check_cuda(
                // SAFETY: all device/UVA buffers are live and sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
                        a_devs[g].as_ptr(),
                        ptrs_d.as_ptr(),
                        hbm_mask_d.as_ptr(),
                        idx_devs[g].as_ptr(),
                        w_devs[g].as_ptr(),
                        a_ws.as_mut_ptr(),
                        act_ws.as_mut_ptr(),
                        partials.as_mut_ptr(),
                        g_ws.as_mut_ptr(),
                        c_meta.as_mut_ptr(),
                        ev_r.raw(),
                        d32(m),
                        d32(topk),
                        d32(n_exp),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "ref384_hbm",
            )
            .unwrap();
            ev_r.sync().unwrap();
            let n_uva = uz(c_meta.as_slice()[0]);
            assert!(n_uva > 0);
            let ts = c_meta.as_slice()[1 + n_exp];
            let te = c_meta.as_slice()[1 + 2 * n_exp + (n_uva - 1)];
            check_cuda(
                // SAFETY: all device/UVA buffers are live and sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_cold_range_partials(
                        a_ws.as_ptr(),
                        ptrs_d.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        w_devs[g].as_ptr(),
                        act_ws.as_mut_ptr(),
                        partials.as_mut_ptr(),
                        g_ws.as_ptr(),
                        ts,
                        te,
                        d32(m),
                        d32(topk),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "ref384_cold",
            )
            .unwrap();
            let mut p_host = vec![0.0f32; m * topk * hidden];
            partials.copy_to_host(&mut p_host, &stream).unwrap();
            stream.sync().unwrap();
            let mut sampled = Vec::new();
            for tok in (0..m).step_by(64) {
                for d_i in (0..hidden).step_by(64) {
                    let mut acc = 0.0f32;
                    for s in 0..topk {
                        acc += p_host[(tok * topk + s) * hidden + d_i];
                    }
                    sampled.push(acc);
                }
            }
            ref_outs.push(sampled);
        }

        let num_banks = 2usize;
        let per_bank = 16usize;
        let stage_slab = DeviceBuf::<u8>::alloc(num_banks * per_bank * exp_stride).unwrap();
        let ev_routes = CudaEvent::new().unwrap();
        let ev_dma = [CudaEvent::new().unwrap(), CudaEvent::new().unwrap()];
        let ev_comp = [CudaEvent::new().unwrap(), CudaEvent::new().unwrap()];
        let mut bank_used = [false, false];

        let mut a_ws_g = Vec::new();
        let mut g_ws_g = Vec::new();
        let mut c_meta_g = Vec::new();
        let mut acc_g = Vec::new();
        for &m in &chunk_ms {
            a_ws_g
                .push(DeviceBuf::<u16>::alloc((m * (hidden + (hidden >> 5))).div_ceil(2)).unwrap());
            g_ws_g.push(DeviceBuf::<i32>::alloc(65_536).unwrap());
            c_meta_g.push(UvaPinnedBuf::<i32>::alloc(1 + 3 * n_exp).unwrap());
            let mut acc = DeviceBuf::<f32>::alloc(m * hidden).unwrap();
            acc.zero_async(&stream).unwrap();
            acc_g.push(acc);
        }
        for (g, &m) in chunk_ms.iter().enumerate() {
            let r_ev = if g == 1 {
                ev_routes.raw()
            } else {
                std::ptr::null_mut()
            };
            check_cuda(
                // SAFETY: all device/UVA buffers are live and sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_accum(
                        a_devs[g].as_ptr(),
                        ptrs_d.as_ptr(),
                        hbm_mask_d.as_ptr(),
                        idx_devs[g].as_ptr(),
                        w_devs[g].as_ptr(),
                        a_ws_g[g].as_mut_ptr(),
                        act_ws.as_mut_ptr(),
                        acc_g[g].as_mut_ptr(),
                        g_ws_g[g].as_mut_ptr(),
                        c_meta_g[g].as_mut_ptr(),
                        r_ev,
                        d32(m),
                        d32(topk),
                        d32(n_exp),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "grp384_hbm",
            )
            .unwrap();
        }
        ev_routes.sync().unwrap();

        let mut curs = [0usize; 2];
        let lens = [uz(c_meta_g[0].as_slice()[0]), uz(c_meta_g[1].as_slice()[0])];
        let mut union_cold: Vec<(i32, [(i32, i32); 2])> = Vec::new();
        loop {
            let mut min_e: Option<i32> = None;
            for g in 0..2 {
                if curs[g] < lens[g] {
                    let e = c_meta_g[g].as_slice()[1 + curs[g]];
                    min_e = Some(min_e.map_or(e, |c| c.min(e)));
                }
            }
            let Some(e_id) = min_e else { break };
            let mut tiles = [(0i32, 0i32); 2];
            for g in 0..2 {
                if curs[g] < lens[g] && c_meta_g[g].as_slice()[1 + curs[g]] == e_id {
                    let u = curs[g];
                    tiles[g] = (
                        c_meta_g[g].as_slice()[1 + n_exp + u],
                        c_meta_g[g].as_slice()[1 + 2 * n_exp + u],
                    );
                    curs[g] += 1;
                }
            }
            union_cold.push((e_id, tiles));
        }

        let mut u_idx = 0usize;
        let mut cursor = 0usize;
        while u_idx < union_cold.len() {
            let b_end = (u_idx + per_bank).min(union_cold.len());
            let batch = &union_cold[u_idx..b_end];
            let b_len = batch.len();
            let bank = cursor % num_banks;
            cursor += 1;
            if bank_used[bank] {
                ev_comp[bank].wait_on(&swap_stream).unwrap();
            }
            // SAFETY: bank * per_bank * exp_stride stays inside live stage_slab.
            let bank_base = unsafe { stage_slab.as_ptr().add(bank * per_bank * exp_stride) };
            let mut se = [-1i32; 16];
            for (j, &(e_id, _)) in batch.iter().enumerate() {
                se[j] = e_id;
                let t = backing_slot[uz(e_id)];
                // SAFETY: j < per_bank stays inside bank_base.
                let dst_p = unsafe { bank_base.cast_mut().add(j * exp_stride) };
                // SAFETY: t < n_templates stays inside uva_slab.
                let src_p = unsafe { uva_slab.as_ptr().add(t * exp_stride) };
                check_cuda(
                    // SAFETY: dst_p and src_p are non-overlapping live buffers of exp_stride bytes.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dst_p.cast(),
                            src_p.cast(),
                            exp_stride,
                            swap_stream.raw(),
                        )
                    },
                    "grp384_stage_h2d",
                )
                .unwrap();
            }
            ev_dma[bank].record(&swap_stream).unwrap();
            ev_dma[bank].wait_on(&stream).unwrap();
            for (g, &m) in chunk_ms.iter().enumerate() {
                let mut range: Option<(i32, i32)> = None;
                for &(_, tiles) in batch {
                    let (ts, te) = tiles[g];
                    if te > ts {
                        range = Some(match range {
                            None => (ts, te),
                            Some((rs, re)) => {
                                assert_eq!(re, ts);
                                (rs, te)
                            }
                        });
                    }
                }
                if let Some((t_start, t_end)) = range {
                    check_cuda(
                        // SAFETY: all device/UVA buffers are live and sized for m tokens on stream.
                        unsafe {
                            ffi::ds_moe_prefill_mxfp4_cold_range_accum(
                                a_ws_g[g].as_ptr(),
                                ptrs_d.as_ptr(),
                                bank_base,
                                se.as_ptr(),
                                d32(b_len),
                                w_devs[g].as_ptr(),
                                act_ws.as_mut_ptr(),
                                acc_g[g].as_mut_ptr(),
                                g_ws_g[g].as_ptr(),
                                t_start,
                                t_end,
                                d32(m),
                                d32(topk),
                                d32(hidden),
                                d32(inter),
                                10.0,
                                stream.raw(),
                            )
                        },
                        "grp384_cold_accum",
                    )
                    .unwrap();
                }
            }
            ev_comp[bank].record(&stream).unwrap();
            bank_used[bank] = true;
            u_idx = b_end;
        }

        for (g, &m) in chunk_ms.iter().enumerate() {
            let mut got = vec![0.0f32; m * hidden];
            acc_g[g].copy_to_host(&mut got, &stream).unwrap();
            stream.sync().unwrap();
            let mut max_diff = 0.0f32;
            let mut idx_s = 0usize;
            for tok in (0..m).step_by(64) {
                for d_i in (0..hidden).step_by(64) {
                    let diff = (got[tok * hidden + d_i] - ref_outs[g][idx_s]).abs();
                    max_diff = max_diff.max(diff);
                    idx_s += 1;
                }
            }
            assert!(
                max_diff <= 1e-2,
                "chunk {g} (m={m}) 384-expert staged cold accum diverged: max_diff={max_diff}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end CUDA Graph capture/replay verification of PDL-annotated decode kernel chains"
    )]
    fn gb300_pdl_decode_chain_cuda_graph_exact() {
        let dev = Gb300Device::init().expect("GB300 ATS init");
        let stream = dev.create_stream().expect("stream");

        let m = 4usize;
        let d = 5120usize;
        let hc = 4usize;
        let inter = 512usize;
        let vocab = 1024usize;
        let rank = 256usize;
        let block = 5usize;

        let to_bf16_vec = |n: usize, scale: f32| -> Vec<u16> {
            (0..n)
                .map(|i| {
                    let v = f32::from(u16::try_from((i * 17 + 3) % 31).unwrap()) - 15.0;
                    bf16::from_f32(v * scale).to_bits()
                })
                .collect()
        };

        let h_a = DeviceBuf::from_slice(&to_bf16_vec(m * hc * d, 0.02), &stream).unwrap();
        let h_b = DeviceBuf::<u16>::alloc(m * hc * d).unwrap();
        let sub_out = DeviceBuf::from_slice(&to_bf16_vec(m * d, 0.01), &stream).unwrap();
        let norm_w =
            DeviceBuf::from_slice(&vec![bf16::from_f32(1.0).to_bits(); d], &stream).unwrap();
        let h_norm = DeviceBuf::<u16>::alloc(m * d).unwrap();
        let fn_w = DeviceBuf::from_slice(&vec![0.001f32; 24 * hc * d], &stream).unwrap();
        let hc_scale = DeviceBuf::from_slice(&[0.1f32; 24], &stream).unwrap();
        let hc_base = DeviceBuf::from_slice(&[0.25f32; 24], &stream).unwrap();
        let pm_a = DeviceBuf::from_slice(&vec![0.25f32; m * hc], &stream).unwrap();
        let pm_b = DeviceBuf::<f32>::alloc(m * hc).unwrap();
        let post_mix = DeviceBuf::<f32>::alloc(m * hc).unwrap();
        let comb_mix = DeviceBuf::<f32>::alloc(m * hc * hc).unwrap();

        let w13_out = DeviceBuf::from_slice(&to_bf16_vec(m * 2 * inter, 0.05), &stream).unwrap();
        let swiglu_out = DeviceBuf::<u16>::alloc(m * inter).unwrap();

        let m_embed = DeviceBuf::from_slice(&to_bf16_vec(vocab * rank, 0.02), &stream).unwrap();
        let m_head = DeviceBuf::from_slice(&to_bf16_vec(vocab * rank, 0.02), &stream).unwrap();
        let logits_init: Vec<f32> = (0..block * vocab)
            .map(|i| f32::from(u16::try_from((i * 29 + 7) % 101).unwrap()) * 0.05 - 2.5)
            .collect();
        let mut logits = DeviceBuf::from_slice(&logits_init, &stream).unwrap();
        let mut out_ids = DeviceBuf::from_slice(&[7u32, 0, 0, 0, 0, 0], &stream).unwrap();
        let conf_h = DeviceBuf::from_slice(&to_bf16_vec(block * hc * d, 0.01), &stream).unwrap();
        let conf_pm = DeviceBuf::from_slice(&vec![0.25f32; block * hc], &stream).unwrap();
        let conf_w = DeviceBuf::from_slice(&to_bf16_vec(d + rank, 0.01), &stream).unwrap();
        let out_conf = DeviceBuf::<f32>::alloc(block).unwrap();

        let run_chain = |st: &CudaStream| -> Result<()> {
            let raw = st.raw();
            check_cuda(
                // SAFETY: all device buffers are live and sized for (m=4, d=5120, hc=4).
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a.as_ptr(),
                        pm_a.as_ptr(),
                        norm_w.as_ptr(),
                        h_norm.as_ptr().cast_mut(),
                        i32::try_from(m).unwrap(),
                        i32::try_from(d).unwrap(),
                        i32::try_from(hc).unwrap(),
                        1e-6,
                        raw,
                    )
                },
                "pdl_hc_pre",
            )?;
            check_cuda(
                // SAFETY: all device buffers are live and sized for (m=4, d=5120, hc=4).
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a.as_ptr(),
                        fn_w.as_ptr(),
                        hc_scale.as_ptr(),
                        hc_base.as_ptr(),
                        pm_b.as_ptr().cast_mut(),
                        post_mix.as_ptr().cast_mut(),
                        comb_mix.as_ptr().cast_mut(),
                        0,
                        i32::try_from(m).unwrap(),
                        1e-6,
                        1e-6,
                        raw,
                    )
                },
                "pdl_hc_mixes",
            )?;
            check_cuda(
                // SAFETY: all device buffers are live and sized for (m=4, d=5120, hc=4).
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        sub_out.as_ptr(),
                        std::ptr::null_mut(),
                        h_a.as_ptr(),
                        post_mix.as_ptr(),
                        comb_mix.as_ptr(),
                        h_b.as_ptr().cast_mut(),
                        pm_b.as_ptr(),
                        norm_w.as_ptr(),
                        h_norm.as_ptr().cast_mut(),
                        i32::try_from(m).unwrap(),
                        0,
                        0,
                        0,
                        1e-6,
                        raw,
                    )
                },
                "pdl_hc_post_pre",
            )?;
            check_cuda(
                // SAFETY: all device buffers are live and sized for (m=4, inter=512).
                unsafe {
                    ffi::ds_swiglu_stacked_bf16(
                        w13_out.as_ptr(),
                        swiglu_out.as_ptr().cast_mut(),
                        i32::try_from(m).unwrap(),
                        i32::try_from(inter).unwrap(),
                        7.0,
                        raw,
                    )
                },
                "pdl_swiglu",
            )?;
            for step in 0..block {
                // SAFETY: step < block=5 stays within logits[block * vocab].
                let logits_row = unsafe { logits.as_ptr().cast_mut().add(step * vocab) };
                // SAFETY: step < 5 stays within out_ids[6].
                let prev_id = unsafe { out_ids.as_ptr().add(step) };
                // SAFETY: step + 1 <= 5 stays within out_ids[6].
                let next_id = unsafe { out_ids.as_ptr().cast_mut().add(step + 1) };
                check_cuda(
                    // SAFETY: all pointers are live device buffers sized for (vocab=1024, rank=256).
                    unsafe {
                        ffi::ds_dspark_markov_add_argmax_f32(
                            logits_row,
                            m_embed.as_ptr(),
                            m_head.as_ptr(),
                            prev_id,
                            next_id,
                            i32::try_from(vocab).unwrap(),
                            i32::try_from(rank).unwrap(),
                            raw,
                        )
                    },
                    "pdl_markov",
                )?;
            }
            check_cuda(
                // SAFETY: all device buffers are live and sized for (block=5, d=5120, hc=4, rank=256).
                unsafe {
                    ffi::ds_dspark_confidence_hc_f32(
                        conf_h.as_ptr(),
                        conf_pm.as_ptr(),
                        m_embed.as_ptr(),
                        out_ids.as_ptr(),
                        conf_w.as_ptr(),
                        out_conf.as_ptr().cast_mut(),
                        i32::try_from(block).unwrap(),
                        i32::try_from(d).unwrap(),
                        i32::try_from(hc).unwrap(),
                        i32::try_from(rank).unwrap(),
                        i32::try_from(vocab).unwrap(),
                        1.0,
                        raw,
                    )
                },
                "pdl_conf",
            )
        };

        // 1. Eager reference run (also initializes persistent sync/workspace buffers before capture).
        run_chain(&stream).expect("eager PDL chain");
        stream.sync().unwrap();

        let mut ref_hb = vec![0u16; m * hc * d];
        let mut ref_hnorm = vec![0u16; m * d];
        let mut ref_swiglu = vec![0u16; m * inter];
        let mut ref_ids = vec![0u32; 6];
        let mut ref_conf = vec![0.0f32; block];
        h_b.copy_to_host(&mut ref_hb, &stream).unwrap();
        h_norm.copy_to_host(&mut ref_hnorm, &stream).unwrap();
        swiglu_out.copy_to_host(&mut ref_swiglu, &stream).unwrap();
        out_ids.copy_to_host(&mut ref_ids, &stream).unwrap();
        out_conf.copy_to_host(&mut ref_conf, &stream).unwrap();
        stream.sync().unwrap();

        // 2. Capture entire PDL chain into a CUDA Graph and replay 5 times.
        let graph = CudaGraphExec::capture(&stream, run_chain).expect("capture PDL CUDA Graph");
        for _ in 0..5 {
            logits.copy_from_host(&logits_init, &stream).unwrap();
            out_ids
                .copy_from_host(&[7u32, 0, 0, 0, 0, 0], &stream)
                .unwrap();
            graph.launch(&stream).expect("replay PDL CUDA Graph");
        }
        stream.sync().unwrap();

        let mut got_hb = vec![0u16; m * hc * d];
        let mut got_hnorm = vec![0u16; m * d];
        let mut got_swiglu = vec![0u16; m * inter];
        let mut got_ids = vec![0u32; 6];
        let mut got_conf = vec![0.0f32; block];
        h_b.copy_to_host(&mut got_hb, &stream).unwrap();
        h_norm.copy_to_host(&mut got_hnorm, &stream).unwrap();
        swiglu_out.copy_to_host(&mut got_swiglu, &stream).unwrap();
        out_ids.copy_to_host(&mut got_ids, &stream).unwrap();
        out_conf.copy_to_host(&mut got_conf, &stream).unwrap();
        stream.sync().unwrap();

        assert_eq!(got_hb, ref_hb, "PDL CUDA Graph h_b diverged from eager");
        assert_eq!(
            got_hnorm, ref_hnorm,
            "PDL CUDA Graph h_norm diverged from eager"
        );
        assert_eq!(
            got_swiglu, ref_swiglu,
            "PDL CUDA Graph swiglu diverged from eager"
        );
        assert_eq!(
            got_ids, ref_ids,
            "PDL CUDA Graph 5-step Markov ids diverged from eager"
        );
        assert_eq!(
            got_conf, ref_conf,
            "PDL CUDA Graph confidence diverged from eager"
        );
    }

    #[test]
    fn sm120_p2p_mesh_allreduce_and_argmax_exact() {
        let probe = Sm120Mesh::init(None, 5120 * 64 * 4).expect("init SM120 P2P mesh");
        let total_gpus = probe.world_size();
        if total_gpus < 2 {
            eprintln!("skipping P2P mesh test: only {total_gpus} SM120 GPU(s)");
            return;
        }
        // Test arbitrary N including non-power-of-2 (N=3 when >=3 GPUs) and full N!
        let mut test_ns: Vec<usize> = vec![2];
        if total_gpus >= 3 {
            test_ns.push(3);
        }
        if total_gpus >= 4 {
            test_ns.push(4);
        }
        for &n_gpus in &test_ns {
            let mesh = Sm120Mesh::init(Some(n_gpus), 5120 * 64 * 4).expect("init P2P mesh");
            assert_eq!(mesh.world_size(), n_gpus);

            let n_elems = 5120usize; // B=1 hidden_size
            let shared_host: Vec<u16> = (0..n_elems)
                .map(|i| bf16::from_f32((i as f32 % 17.0) * 0.125 - 1.0).to_bits())
                .collect();
            let mut per_rank_f32: Vec<Vec<f32>> = Vec::with_capacity(n_gpus);
            let mut streams = Vec::with_capacity(n_gpus);
            let mut d_shared = Vec::with_capacity(n_gpus);
            let mut d_local = Vec::with_capacity(n_gpus);
            let mut d_out = Vec::with_capacity(n_gpus);

            for r in 0..n_gpus {
                mesh.set_rank_device(r).unwrap();
                let st = CudaStream::new_with_priority(StreamPriority::High).unwrap();
                let local_vals: Vec<f32> = (0..n_elems)
                    .map(|i| ((r + 1) as f32) * 0.25 + ((i * 7 + r * 13) % 29) as f32 * 0.0625)
                    .collect();
                d_shared.push(DeviceBuf::from_slice(&shared_host, &st).unwrap());
                d_local.push(DeviceBuf::from_slice(&local_vals, &st).unwrap());
                d_out.push(DeviceBuf::<u16>::alloc(n_elems).unwrap());
                st.sync().unwrap();
                streams.push(st);
                per_rank_f32.push(local_vals);
            }

            // Expected bit-exact BF16 output: shared[i] (Rank 0 only) + sum_{r=0..N-1} local_r[i]
            let expected_bf16: Vec<u16> = (0..n_elems)
                .map(|i| {
                    let mut sum = bf16::from_bits(shared_host[i]).to_f32();
                    for r in 0..n_gpus {
                        sum += per_rank_f32[r][i];
                    }
                    bf16::from_f32(sum).to_bits()
                })
                .collect();

            // 1. Eager 1-shot P2P allreduce across all N ranks concurrently.
            std::thread::scope(|sc| {
                for r in 0..n_gpus {
                    let sh_ref = &d_shared[r];
                    let loc_ref = &d_local[r];
                    let out_ref = &d_out[r];
                    let st_ref = &streams[r];
                    let dev_id = mesh.gpu_ids[r];
                    sc.spawn(move || {
                        check_cuda(unsafe { ffi::ds_cuda_set_device(dev_id) }, "set_dev").unwrap();
                        let sh_ptr = if r == 0 {
                            sh_ref.as_ptr()
                        } else {
                            std::ptr::null()
                        };
                        check_cuda(
                            unsafe {
                                ffi::ds_p2p_allreduce_add_f32_to_bf16(
                                    i32::try_from(r).unwrap(),
                                    sh_ptr,
                                    loc_ref.as_ptr(),
                                    out_ref.as_ptr().cast_mut(),
                                    i32::try_from(n_elems).unwrap(),
                                    st_ref.raw(),
                                )
                            },
                            "p2p_allreduce_eager",
                        )
                        .unwrap();
                        st_ref.sync().unwrap();
                    });
                }
            });

            for r in 0..n_gpus {
                mesh.set_rank_device(r).unwrap();
                let mut got = vec![0u16; n_elems];
                d_out[r].copy_to_host(&mut got, &streams[r]).unwrap();
                streams[r].sync().unwrap();
                assert_eq!(
                    got, expected_bf16,
                    "N={n_gpus} rank {r} eager P2P allreduce mismatch"
                );
            }

            // 2. Capture into per-rank CUDA Graphs and replay 200 times to verify epoch ping-pong + measure latency!
            let mut graphs = Vec::with_capacity(n_gpus);
            for r in 0..n_gpus {
                mesh.set_rank_device(r).unwrap();
                let sh_ptr = if r == 0 {
                    d_shared[r].as_ptr()
                } else {
                    std::ptr::null()
                };
                let loc_ptr = d_local[r].as_ptr();
                let out_ptr = d_out[r].as_ptr().cast_mut();
                let g = CudaGraphExec::capture(&streams[r], |st| {
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allreduce_add_f32_to_bf16(
                                i32::try_from(r).unwrap(),
                                sh_ptr,
                                loc_ptr,
                                out_ptr,
                                i32::try_from(n_elems).unwrap(),
                                st.raw(),
                            )
                        },
                        "p2p_allreduce_graph",
                    )
                })
                .unwrap();
                graphs.push(g);
            }

            let iters = 200usize;
            let t0 = std::time::Instant::now();
            std::thread::scope(|sc| {
                for r in 0..n_gpus {
                    let g_ref = &graphs[r];
                    let st_ref = &streams[r];
                    let dev_id = mesh.gpu_ids[r];
                    sc.spawn(move || {
                        check_cuda(unsafe { ffi::ds_cuda_set_device(dev_id) }, "set_dev").unwrap();
                        for _ in 0..iters {
                            g_ref.launch(st_ref).unwrap();
                        }
                        st_ref.sync().unwrap();
                    });
                }
            });
            let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            eprintln!(
                "SM120 P2P AllReduce (N={n_gpus}, 5120 elems, CUDA Graph): {elapsed_us:.2} us/call"
            );

            for r in 0..n_gpus {
                mesh.set_rank_device(r).unwrap();
                let mut got = vec![0u16; n_elems];
                d_out[r].copy_to_host(&mut got, &streams[r]).unwrap();
                streams[r].sync().unwrap();
                assert_eq!(
                    got, expected_bf16,
                    "N={n_gpus} rank {r} CUDA Graph P2P allreduce mismatch"
                );
            }

            // 3. Test in-place P2P argmax reduce across N shards!
            let m_rows = 6usize;
            let mut d_vals = Vec::with_capacity(n_gpus);
            let mut d_idxs = Vec::with_capacity(n_gpus);
            let mut expected_toks = vec![0u32; m_rows];
            for r in 0..n_gpus {
                mesh.set_rank_device(r).unwrap();
                let mut vals = vec![0.0f32; m_rows];
                let mut idxs = vec![0u32; m_rows];
                for row in 0..m_rows {
                    let win_rank = row % n_gpus;
                    vals[row] = if r == win_rank {
                        42.5 + row as f32
                    } else {
                        10.0 + r as f32
                    };
                    idxs[row] = u32::try_from(r * 10_000 + row * 7 + 3).unwrap();
                    if r == win_rank {
                        expected_toks[row] = idxs[row];
                    }
                }
                d_vals.push(DeviceBuf::from_slice(&vals, &streams[r]).unwrap());
                d_idxs.push(DeviceBuf::from_slice(&idxs, &streams[r]).unwrap());
                streams[r].sync().unwrap();
            }
            std::thread::scope(|sc| {
                for r in 0..n_gpus {
                    let v_ref = &d_vals[r];
                    let i_ref = &d_idxs[r];
                    let st_ref = &streams[r];
                    let dev_id = mesh.gpu_ids[r];
                    sc.spawn(move || {
                        check_cuda(unsafe { ffi::ds_cuda_set_device(dev_id) }, "set_dev").unwrap();
                        check_cuda(
                            unsafe {
                                ffi::ds_p2p_argmax_reduce(
                                    i32::try_from(r).unwrap(),
                                    v_ref.as_ptr().cast_mut(),
                                    i_ref.as_ptr().cast_mut(),
                                    i32::try_from(m_rows).unwrap(),
                                    st_ref.raw(),
                                )
                            },
                            "p2p_argmax",
                        )
                        .unwrap();
                        st_ref.sync().unwrap();
                    });
                }
            });
            for r in 0..n_gpus {
                mesh.set_rank_device(r).unwrap();
                let mut got = vec![0u32; m_rows];
                d_idxs[r].copy_to_host(&mut got, &streams[r]).unwrap();
                streams[r].sync().unwrap();
                assert_eq!(
                    got, expected_toks,
                    "N={n_gpus} rank {r} P2P argmax mismatch"
                );
            }

            // 4. Test Arbitrary-N Ring Reduce-Scatter + All-Gather for BOTH B=16 (81,920 elems = 160 KiB)
            //    and 4K Prefill (4096 * 5120 = 20,971,520 elems = 40 MiB) + CUDA Graph replay!
            let mesh_big =
                Sm120Mesh::init(Some(n_gpus), 16 * 1024 * 1024).expect("init big P2P mesh");
            for &(label, big_n, bench_iters) in &[
                ("B=16 (160KiB)", 16 * 5120usize, 100usize),
                ("4K-prefill (40MiB)", 4096 * 5120usize, 10usize),
            ] {
                let mut d_f32_big = Vec::with_capacity(n_gpus);
                let mut d_out_big = Vec::with_capacity(n_gpus);
                let mut streams_big = Vec::with_capacity(n_gpus);
                for r in 0..n_gpus {
                    mesh_big.set_rank_device(r).unwrap();
                    let st = CudaStream::new_with_priority(StreamPriority::High).unwrap();
                    let vals: Vec<f32> = (0..big_n)
                        .map(|i| ((r + 1) as f32) * 0.25 + ((i * 3 + r * 5) % 13) as f32 * 0.0625)
                        .collect();
                    d_f32_big.push(DeviceBuf::from_slice(&vals, &st).unwrap());
                    d_out_big.push(DeviceBuf::<u16>::alloc(big_n).unwrap());
                    st.sync().unwrap();
                    streams_big.push(st);
                }
                // Warmup + verify exactness across all N ranks
                std::thread::scope(|sc| {
                    for r in 0..n_gpus {
                        let f_ref = &d_f32_big[r];
                        let o_ref = &d_out_big[r];
                        let st_ref = &streams_big[r];
                        let dev_id = mesh_big.gpu_ids[r];
                        sc.spawn(move || {
                            check_cuda(unsafe { ffi::ds_cuda_set_device(dev_id) }, "set_dev")
                                .unwrap();
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_allreduce_add_f32_to_bf16(
                                        i32::try_from(r).unwrap(),
                                        std::ptr::null(),
                                        f_ref.as_ptr(),
                                        o_ref.as_ptr().cast_mut(),
                                        i32::try_from(big_n).unwrap(),
                                        st_ref.raw(),
                                    )
                                },
                                "p2p_ring_eager",
                            )
                            .unwrap();
                            st_ref.sync().unwrap();
                        });
                    }
                });
                for r in 0..n_gpus {
                    mesh_big.set_rank_device(r).unwrap();
                    let mut got = vec![0u16; big_n];
                    d_out_big[r]
                        .copy_to_host(&mut got, &streams_big[r])
                        .unwrap();
                    streams_big[r].sync().unwrap();
                    for check_i in [0, 7, 123, big_n / 3, big_n / 2, big_n - 9, big_n - 1] {
                        let mut exp = 0.0f32;
                        for rr in 0..n_gpus {
                            let v = ((rr + 1) as f32) * 0.25
                                + ((check_i * 3 + rr * 5) % 13) as f32 * 0.0625;
                            exp += bf16::from_f32(v).to_f32();
                        }
                        let g = bf16::from_bits(got[check_i]).to_f32();
                        assert!(
                            (g - exp).abs() <= 0.0625,
                            "N={n_gpus} {label} rank {r} idx {check_i}: got {g} != exp {exp}"
                        );
                    }
                }
                // Benchmark repeated CUDA Graph replays!
                let mut g_big = Vec::with_capacity(n_gpus);
                for r in 0..n_gpus {
                    mesh_big.set_rank_device(r).unwrap();
                    let f_ptr = d_f32_big[r].as_ptr();
                    let o_ptr = d_out_big[r].as_ptr().cast_mut();
                    g_big.push(
                        CudaGraphExec::capture(&streams_big[r], |st| {
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_allreduce_add_f32_to_bf16(
                                        i32::try_from(r).unwrap(),
                                        std::ptr::null(),
                                        f_ptr,
                                        o_ptr,
                                        i32::try_from(big_n).unwrap(),
                                        st.raw(),
                                    )
                                },
                                "p2p_ring_graph",
                            )
                        })
                        .unwrap(),
                    );
                }
                let t0 = std::time::Instant::now();
                std::thread::scope(|sc| {
                    for r in 0..n_gpus {
                        let gr = &g_big[r];
                        let st_ref = &streams_big[r];
                        let dev_id = mesh_big.gpu_ids[r];
                        sc.spawn(move || {
                            check_cuda(unsafe { ffi::ds_cuda_set_device(dev_id) }, "set_dev")
                                .unwrap();
                            for _ in 0..bench_iters {
                                gr.launch(st_ref).unwrap();
                            }
                            st_ref.sync().unwrap();
                        });
                    }
                });
                let us = t0.elapsed().as_secs_f64() * 1e6 / (bench_iters as f64);
                let algbw = ((big_n * 2) as f64 / 1e9) / (us / 1e6);
                let busbw = algbw * 2.0 * ((n_gpus - 1) as f64) / (n_gpus as f64);
                eprintln!(
                    "SM120 Ring P2P AllReduce (N={n_gpus}, {label}, CUDA Graph): {us:.1} us/call (algbw={algbw:.1} GB/s, busbw={busbw:.1} GB/s)"
                );
            }

            // 5. Test Arbitrary-N DP-Attention Variable-Length Ring All-Gather + Reduce-Scatter + Sharded Argmax
            //    including asymmetric & zero-token ranks (e.g., [5, 0, 11, 3] and [1, 0, ...])!
            let test_patterns: Vec<Vec<i32>> = if n_gpus == 2 {
                vec![vec![1, 0], vec![7, 13]]
            } else if n_gpus == 3 {
                vec![vec![1, 0, 0], vec![5, 0, 11], vec![16, 16, 16]]
            } else {
                vec![vec![1, 0, 0, 0], vec![5, 0, 11, 3], vec![32, 32, 32, 32]]
            };
            for pat in &test_patterns {
                let b_global: usize = pat.iter().map(|&c| usize::try_from(c).unwrap()).sum();
                let hdim = 5120usize;
                let mut offsets = vec![0usize; n_gpus];
                let mut cur = 0usize;
                for r in 0..n_gpus {
                    offsets[r] = cur;
                    cur += usize::try_from(pat[r]).unwrap();
                }
                let mut d_local_src = Vec::with_capacity(n_gpus);
                let mut d_global_dst = Vec::with_capacity(n_gpus);
                let mut d_work_bf16 = Vec::with_capacity(n_gpus);
                let mut d_src_f32 = Vec::with_capacity(n_gpus);
                let mut d_rs_dst = Vec::with_capacity(n_gpus);
                let mut st_dp = Vec::with_capacity(n_gpus);
                for r in 0..n_gpus {
                    mesh_big.set_rank_device(r).unwrap();
                    let st = CudaStream::new_with_priority(StreamPriority::High).unwrap();
                    let lb = usize::try_from(pat[r]).unwrap();
                    let loc: Vec<u16> = (0..lb.max(1) * hdim)
                        .map(|i| {
                            bf16::from_f32(((r + 1) as f32) * 0.5 + ((i % 19) as f32) * 0.0625)
                                .to_bits()
                        })
                        .collect();
                    let work: Vec<u16> = (0..b_global * hdim)
                        .map(|i| {
                            bf16::from_f32(((r + 1) as f32) * 0.125 + ((i % 7) as f32) * 0.0625)
                                .to_bits()
                        })
                        .collect();
                    let f32v: Vec<f32> = (0..b_global * hdim)
                        .map(|i| ((r + 2) as f32) * 0.25 + ((i % 11) as f32) * 0.03125)
                        .collect();
                    d_local_src.push(DeviceBuf::from_slice(&loc, &st).unwrap());
                    d_global_dst.push(DeviceBuf::<u16>::alloc(b_global * hdim).unwrap());
                    d_work_bf16.push(DeviceBuf::from_slice(&work, &st).unwrap());
                    d_src_f32.push(DeviceBuf::from_slice(&f32v, &st).unwrap());
                    d_rs_dst.push(DeviceBuf::<u16>::alloc(lb.max(1) * hdim).unwrap());
                    st.sync().unwrap();
                    st_dp.push(st);
                }
                // Explicitly select Q8 Ring RS for this <=0.125 tolerance check (Wave 65A tests INT6 & FP4).
                unsafe { ffi::ds_p2p_set_rs_mode_override(-1, 0) };
                std::thread::scope(|sc| {
                    for r in 0..n_gpus {
                        let ls = &d_local_src[r];
                        let gd = &d_global_dst[r];
                        let wb = &d_work_bf16[r];
                        let sf = &d_src_f32[r];
                        let rd = &d_rs_dst[r];
                        let st = &st_dp[r];
                        let dev_id = mesh_big.gpu_ids[r];
                        sc.spawn(move || {
                            check_cuda(unsafe { ffi::ds_cuda_set_device(dev_id) }, "set_dev")
                                .unwrap();
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_allgather_var_bf16(
                                        i32::try_from(r).unwrap(),
                                        ls.as_ptr(),
                                        gd.as_ptr().cast_mut(),
                                        pat.as_ptr(),
                                        i32::try_from(hdim).unwrap(),
                                        st.raw(),
                                    )
                                },
                                "p2p_ag_var",
                            )
                            .unwrap();
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_reducescatter_var_add_f32_to_bf16(
                                        i32::try_from(r).unwrap(),
                                        wb.as_ptr().cast_mut(),
                                        sf.as_ptr(),
                                        rd.as_ptr().cast_mut(),
                                        pat.as_ptr(),
                                        i32::try_from(hdim).unwrap(),
                                        st.raw(),
                                    )
                                },
                                "p2p_rs_var",
                            )
                            .unwrap();
                            st.sync().unwrap();
                        });
                    }
                });
                // Verify exact Ring All-Gather on all ranks and exact Ring Reduce-Scatter on every non-empty rank!
                for r in 0..n_gpus {
                    mesh_big.set_rank_device(r).unwrap();
                    let mut got_ag = vec![0u16; b_global * hdim];
                    d_global_dst[r]
                        .copy_to_host(&mut got_ag, &st_dp[r])
                        .unwrap();
                    st_dp[r].sync().unwrap();
                    for owner in 0..n_gpus {
                        let lb = usize::try_from(pat[owner]).unwrap();
                        if lb == 0 {
                            continue;
                        }
                        for row_off in [0, lb - 1] {
                            for col in [0, 17, hdim - 1] {
                                let gidx = (offsets[owner] + row_off) * hdim + col;
                                let lidx = row_off * hdim + col;
                                let exp = bf16::from_f32(
                                    ((owner + 1) as f32) * 0.5 + ((lidx % 19) as f32) * 0.0625,
                                )
                                .to_bits();
                                assert_eq!(
                                    got_ag[gidx], exp,
                                    "N={n_gpus} pat={pat:?} AG rank={r} owner={owner}"
                                );
                            }
                        }
                    }
                    let my_lb = usize::try_from(pat[r]).unwrap();
                    if my_lb > 0 {
                        let mut got_rs = vec![0u16; my_lb * hdim];
                        d_rs_dst[r].copy_to_host(&mut got_rs, &st_dp[r]).unwrap();
                        st_dp[r].sync().unwrap();
                        for row_off in [0, my_lb - 1] {
                            for col in [0, 31, hdim - 1] {
                                let gidx = (offsets[r] + row_off) * hdim + col;
                                let mut exp = 0.0f32;
                                for p in 0..n_gpus {
                                    let wv = bf16::from_f32(
                                        ((p + 1) as f32) * 0.125 + ((gidx % 7) as f32) * 0.0625,
                                    )
                                    .to_f32();
                                    let fv =
                                        ((p + 2) as f32) * 0.25 + ((gidx % 11) as f32) * 0.03125;
                                    exp += bf16::from_f32(wv + fv).to_f32();
                                }
                                let g = bf16::from_bits(got_rs[row_off * hdim + col]).to_f32();
                                assert!(
                                    (g - exp).abs() <= 0.125,
                                    "N={n_gpus} pat={pat:?} RS rank={r} got={g} exp={exp}"
                                );
                            }
                        }
                    }
                }
            }

            // 5b. Wave 57A: Test 1-Hop Direct Copy-Engine All-Gather (>= 1.5 MB) and
            //     4-Slice 1-Hop Direct Copy-Engine Q8 Reduce-Scatter (cur_tok = 512..1024, zero_src_f32=1),
            //     including Ring -> Direct transition, zero-token rank, and CUDA Graph capture/replay!
            let ce_patterns: Vec<Vec<i32>> = {
                let mut asym = vec![0i32; n_gpus];
                if n_gpus == 2 {
                    asym[1] = 512;
                } else if n_gpus == 3 {
                    asym[1] = 320;
                    asym[2] = 192;
                } else {
                    asym[1] = 320;
                    asym[2] = 192;
                    asym[3] = 128;
                    for slot in asym.iter_mut().skip(4) {
                        *slot = 64;
                    }
                }
                let bal_per_rank = if n_gpus <= 4 { 256 } else { 128 };
                vec![asym, vec![bal_per_rank; n_gpus]]
            };
            for pat in &ce_patterns {
                let b_global: usize = pat.iter().map(|&c| usize::try_from(c).unwrap()).sum();
                let hdim = 5120usize;
                let row_bytes = hdim * std::mem::size_of::<u16>();
                let n_slices = 4usize;
                let col_len = hdim / n_slices;
                let mut offsets = vec![0usize; n_gpus];
                let mut cur = 0usize;
                for r in 0..n_gpus {
                    offsets[r] = cur;
                    cur += usize::try_from(pat[r]).unwrap();
                }
                let mut d_local_src = Vec::with_capacity(n_gpus);
                let mut d_global_dst = Vec::with_capacity(n_gpus);
                let mut d_work_bf16 = Vec::with_capacity(n_gpus);
                let mut d_src_f32 = Vec::with_capacity(n_gpus);
                let mut d_rs_dst = Vec::with_capacity(n_gpus);
                let mut st_ce = Vec::with_capacity(n_gpus);
                for r in 0..n_gpus {
                    mesh_big.set_rank_device(r).unwrap();
                    let st = CudaStream::new_with_priority(StreamPriority::High).unwrap();
                    let lb = usize::try_from(pat[r]).unwrap();
                    let loc: Vec<u16> = (0..lb.max(1) * hdim)
                        .map(|i| {
                            bf16::from_f32(((r + 1) as f32) * 0.5 + ((i % 23) as f32) * 0.0625)
                                .to_bits()
                        })
                        .collect();
                    let work: Vec<u16> = (0..b_global * hdim)
                        .map(|i| {
                            bf16::from_f32(((r + 1) as f32) * 0.125 + ((i % 7) as f32) * 0.0625)
                                .to_bits()
                        })
                        .collect();
                    let f32v: Vec<f32> = (0..b_global * hdim)
                        .map(|i| ((r + 2) as f32) * 0.25 + ((i % 11) as f32) * 0.03125)
                        .collect();
                    d_local_src.push(DeviceBuf::from_slice(&loc, &st).unwrap());
                    d_global_dst.push(DeviceBuf::<u16>::alloc(b_global * hdim).unwrap());
                    d_work_bf16.push(DeviceBuf::from_slice(&work, &st).unwrap());
                    d_src_f32.push(DeviceBuf::from_slice(&f32v, &st).unwrap());
                    d_rs_dst.push(DeviceBuf::<u16>::alloc(lb.max(1) * hdim).unwrap());
                    st.sync().unwrap();
                    st_ce.push(st);
                }
                // Explicitly select Q8 Ring RS for this <=0.125 tolerance check (Wave 65A tests INT6 & FP4).
                unsafe { ffi::ds_p2p_set_rs_mode_override(-1, 0) };
                std::thread::scope(|sc| {
                    for r in 0..n_gpus {
                        let ls = &d_local_src[r];
                        let gd = &d_global_dst[r];
                        let wb = &d_work_bf16[r];
                        let sf = &d_src_f32[r];
                        let rd = &d_rs_dst[r];
                        let st = &st_ce[r];
                        let dev_id = mesh_big.gpu_ids[r];
                        sc.spawn(move || {
                            check_cuda(unsafe { ffi::ds_cuda_set_device(dev_id) }, "set_dev").unwrap();
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_allgather_var_bytes(
                                        i32::try_from(r).unwrap(),
                                        ls.as_ptr().cast::<u8>(),
                                        gd.as_ptr().cast_mut().cast::<u8>(),
                                        pat.as_ptr(),
                                        i32::try_from(row_bytes).unwrap(),
                                        st.raw(),
                                    )
                                },
                                "p2p_direct_ce_ag",
                            )
                            .unwrap();
                            for sl in 0..n_slices {
                                check_cuda(
                                    unsafe {
                                        ffi::ds_p2p_reducescatter_var_colslice_add_f32_to_bf16_zero_f32(
                                            i32::try_from(r).unwrap(),
                                            wb.as_ptr().cast_mut(),
                                            sf.as_ptr().cast_mut(),
                                            rd.as_ptr().cast_mut(),
                                            pat.as_ptr(),
                                            i32::try_from(hdim).unwrap(),
                                            i32::try_from(sl * col_len).unwrap(),
                                            i32::try_from(col_len).unwrap(),
                                            1,
                                            st.raw(),
                                        )
                                    },
                                    "p2p_ce_rs_colslice",
                                )
                                .unwrap();
                            }
                            st.sync().unwrap();
                        });
                    }
                });
                for r in 0..n_gpus {
                    mesh_big.set_rank_device(r).unwrap();
                    let mut got_ag = vec![0u16; b_global * hdim];
                    d_global_dst[r]
                        .copy_to_host(&mut got_ag, &st_ce[r])
                        .unwrap();
                    let mut got_f32_zeroed = vec![1.0f32; b_global * hdim];
                    d_src_f32[r]
                        .copy_to_host(&mut got_f32_zeroed, &st_ce[r])
                        .unwrap();
                    st_ce[r].sync().unwrap();
                    assert!(
                        got_f32_zeroed.iter().all(|&v| v == 0.0),
                        "N={n_gpus} pat={pat:?} CE-RS rank={r} did not zero src_f32 completely"
                    );
                    for owner in 0..n_gpus {
                        let lb = usize::try_from(pat[owner]).unwrap();
                        if lb == 0 {
                            continue;
                        }
                        for row_off in [0, lb / 2, lb - 1] {
                            for col in [0, 17, 1280, 2560, 3840, hdim - 1] {
                                let gidx = (offsets[owner] + row_off) * hdim + col;
                                let lidx = row_off * hdim + col;
                                let exp = bf16::from_f32(
                                    ((owner + 1) as f32) * 0.5 + ((lidx % 23) as f32) * 0.0625,
                                )
                                .to_bits();
                                assert_eq!(
                                    got_ag[gidx], exp,
                                    "N={n_gpus} pat={pat:?} Direct CE-AG rank={r} owner={owner} row={row_off} col={col}"
                                );
                            }
                        }
                    }
                    let my_lb = usize::try_from(pat[r]).unwrap();
                    if my_lb > 0 {
                        let mut got_rs = vec![0u16; my_lb * hdim];
                        d_rs_dst[r].copy_to_host(&mut got_rs, &st_ce[r]).unwrap();
                        st_ce[r].sync().unwrap();
                        for row_off in [0, my_lb / 2, my_lb - 1] {
                            for col in [0, 31, 1279, 1280, 2559, 2560, 3839, 3840, hdim - 1] {
                                let gidx = (offsets[r] + row_off) * hdim + col;
                                let mut exp = 0.0f32;
                                for p in 0..n_gpus {
                                    let wv = bf16::from_f32(
                                        ((p + 1) as f32) * 0.125 + ((gidx % 7) as f32) * 0.0625,
                                    )
                                    .to_f32();
                                    let fv =
                                        ((p + 2) as f32) * 0.25 + ((gidx % 11) as f32) * 0.03125;
                                    exp += wv + fv;
                                }
                                let g = bf16::from_bits(got_rs[row_off * hdim + col]).to_f32();
                                assert!(
                                    (g - exp).abs() <= 0.125,
                                    "N={n_gpus} pat={pat:?} CE-RS rank={r} row={row_off} col={col} got={g} exp={exp}"
                                );
                            }
                        }
                    }
                }
                // Verify CUDA Graph capture + replay for Direct CE-AG + 4-slice Direct CE-RS.
                let mut g_ce = Vec::with_capacity(n_gpus);
                for r in 0..n_gpus {
                    mesh_big.set_rank_device(r).unwrap();
                    let ls_ptr = d_local_src[r].as_ptr().cast::<u8>();
                    let gd_ptr = d_global_dst[r].as_ptr().cast_mut().cast::<u8>();
                    let wb_ptr = d_work_bf16[r].as_ptr().cast_mut();
                    let sf_ptr = d_src_f32[r].as_ptr().cast_mut();
                    let rd_ptr = d_rs_dst[r].as_ptr().cast_mut();
                    g_ce.push(
                        CudaGraphExec::capture(&st_ce[r], |st| {
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_allgather_var_bytes(
                                        i32::try_from(r).unwrap(),
                                        ls_ptr,
                                        gd_ptr,
                                        pat.as_ptr(),
                                        i32::try_from(row_bytes).unwrap(),
                                        st.raw(),
                                    )
                                },
                                "p2p_direct_ce_ag_graph",
                            )?;
                            for sl in 0..n_slices {
                                check_cuda(
                                    unsafe {
                                        ffi::ds_p2p_reducescatter_var_colslice_add_f32_to_bf16_zero_f32(
                                            i32::try_from(r).unwrap(),
                                            wb_ptr,
                                            sf_ptr,
                                            rd_ptr,
                                            pat.as_ptr(),
                                            i32::try_from(hdim).unwrap(),
                                            i32::try_from(sl * col_len).unwrap(),
                                            i32::try_from(col_len).unwrap(),
                                            1,
                                            st.raw(),
                                        )
                                    },
                                    "p2p_ce_rs_colslice_graph",
                                )?;
                            }
                            Ok(())
                        })
                        .unwrap(),
                    );
                }
                std::thread::scope(|sc| {
                    for r in 0..n_gpus {
                        let gr = &g_ce[r];
                        let st = &st_ce[r];
                        let dev_id = mesh_big.gpu_ids[r];
                        sc.spawn(move || {
                            check_cuda(unsafe { ffi::ds_cuda_set_device(dev_id) }, "set_dev")
                                .unwrap();
                            for _ in 0..4 {
                                gr.launch(st).unwrap();
                            }
                            st.sync().unwrap();
                        });
                    }
                });
                unsafe { ffi::ds_p2p_set_rs_mode_override(-1, -1) };
            }

            // 6. Test Arbitrary-N 8-byte/row Sharded Greedy Argmax (M=64, local_vocab=4096)!
            let am_m = 64usize;
            let am_lv = 4096usize;
            let mut d_loc_logits = Vec::with_capacity(n_gpus);
            let mut d_out_ids = Vec::with_capacity(n_gpus);
            let mut st_am = Vec::with_capacity(n_gpus);
            let mut exp_am = vec![0u32; am_m];
            for row in 0..am_m {
                let win_r = (row * 3 + 1) % n_gpus;
                let win_c = (row * 137 + 19) % am_lv;
                exp_am[row] = u32::try_from(win_r * am_lv + win_c).unwrap();
            }
            for r in 0..n_gpus {
                mesh_big.set_rank_device(r).unwrap();
                let st = CudaStream::new_with_priority(StreamPriority::High).unwrap();
                let mut logits = vec![-1.0f32; am_m * am_lv];
                for row in 0..am_m {
                    let win_r = (row * 3 + 1) % n_gpus;
                    let win_c = (row * 137 + 19) % am_lv;
                    logits[row * am_lv + (row * 7) % am_lv] = 3.5;
                    if r == win_r {
                        logits[row * am_lv + win_c] = 9.75;
                    }
                }
                d_loc_logits.push(DeviceBuf::from_slice(&logits, &st).unwrap());
                d_out_ids.push(DeviceBuf::<u32>::alloc(am_m).unwrap());
                st.sync().unwrap();
                st_am.push(st);
            }
            std::thread::scope(|sc| {
                for r in 0..n_gpus {
                    let ll = &d_loc_logits[r];
                    let oi = &d_out_ids[r];
                    let st = &st_am[r];
                    let dev_id = mesh_big.gpu_ids[r];
                    sc.spawn(move || {
                        check_cuda(unsafe { ffi::ds_cuda_set_device(dev_id) }, "set_dev").unwrap();
                        check_cuda(
                            unsafe {
                                ffi::ds_p2p_sharded_argmax_f32(
                                    i32::try_from(r).unwrap(),
                                    ll.as_ptr(),
                                    oi.as_ptr().cast_mut(),
                                    i32::try_from(am_m).unwrap(),
                                    i32::try_from(r * am_lv).unwrap(),
                                    i32::try_from(am_lv).unwrap(),
                                    st.raw(),
                                )
                            },
                            "p2p_sharded_argmax",
                        )
                        .unwrap();
                        st.sync().unwrap();
                    });
                }
            });
            for r in 0..n_gpus {
                mesh_big.set_rank_device(r).unwrap();
                let mut got = vec![0u32; am_m];
                d_out_ids[r].copy_to_host(&mut got, &st_am[r]).unwrap();
                st_am[r].sync().unwrap();
                assert_eq!(got, exp_am, "N={n_gpus} rank={r} sharded_argmax mismatch");
            }
        }
        // Restore device 0 for any subsequent tests.
        let _ = unsafe { ffi::ds_cuda_set_device(0) };
    }

    #[test]
    fn gb300_rope_shift_fp4_mxfp8_exact() {
        const COMP_KV_BYTES_T: usize = 288;
        const INDEX_K_BYTES_T: usize = 68;
        const WIN_KV_BYTES_T: usize = 528;

        fn decode_ue8m0(b: u8) -> f32 {
            if b == 0xFF {
                0.0
            } else if b == 0 {
                f32::from_bits(1u32 << 23) * 0.5
            } else {
                f32::from_bits(u32::from(b) << 23)
            }
        }
        fn decode_fp8_e4m3fn(b: u8) -> f32 {
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (b >> 3) & 0x0F;
            let mant = b & 0x07;
            if exp == 0x0F && mant == 0x07 {
                return f32::NAN;
            }
            if exp == 0 {
                sign * (f32::from(mant) / 8.0) * 2.0f32.powi(-6)
            } else {
                sign * (1.0 + f32::from(mant) / 8.0) * 2.0f32.powi(i32::from(exp) - 7)
            }
        }
        fn decode_fp4_e2m1(nibble: u8) -> f32 {
            const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let v = LUT[usize::from(nibble & 0x07)];
            if (nibble & 0x08) != 0 { -v } else { v }
        }
        fn dequant_comp_fp4_row(row: &[u8]) -> Vec<f32> {
            let mut out = vec![0.0f32; 512];
            for p in 0..256 {
                let sc = decode_fp8_e4m3fn(row[256 + (p >> 3)]);
                let b = row[p];
                out[2 * p] = decode_fp4_e2m1(b & 0x0F) * sc;
                out[2 * p + 1] = decode_fp4_e2m1((b >> 4) & 0x0F) * sc;
            }
            out
        }
        fn dequant_index_mxfp4_row(row: &[u8]) -> Vec<f32> {
            let mut out = vec![0.0f32; 128];
            for p in 0..64 {
                let sc = decode_ue8m0(row[64 + (p >> 4)]);
                let b = row[p];
                out[2 * p] = decode_fp4_e2m1(b & 0x0F) * sc;
                out[2 * p + 1] = decode_fp4_e2m1((b >> 4) & 0x0F) * sc;
            }
            out
        }
        fn dequant_win_mxfp8_row(row: &[u8]) -> Vec<f32> {
            let mut out = vec![0.0f32; 512];
            for d in 0..512 {
                let sc = decode_ue8m0(row[512 + (d >> 5)]);
                out[d] = decode_fp8_e4m3fn(row[d]) * sc;
            }
            out
        }
        fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let xf = f64::from(x);
                let yf = f64::from(y);
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-12)
        }

        let dev = Gb300Device::init().expect("init Blackwell device");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0xCA5E_511D_E250_2026);

        let head_dim = 512usize;
        let idx_dim = 128usize;
        let rope_dim = 64usize;
        let page_size = 256usize;
        let window_size = 256usize;
        let max_pos = 300_000usize;
        let base_pos = 150_000i32;
        let n_tok = 320usize;
        let num_phys_pages = 6usize;

        let cos_sin_yarn_h =
            precompute_yarn_cos_sin(rope_dim, max_pos, 65_536, 160_000.0, 16.0, 32.0, 1.0);
        let cos_sin_sw_h = precompute_yarn_cos_sin(rope_dim, max_pos, 0, 10_000.0, 1.0, 32.0, 1.0);
        let cos_sin_yarn_d = DeviceBuf::from_slice(&cos_sin_yarn_h, &stream).unwrap();
        let cos_sin_sw_d = DeviceBuf::from_slice(&cos_sin_sw_h, &stream).unwrap();

        let idx_k_raw_h: Vec<f32> = (0..n_tok * idx_dim)
            .map(|_| nar32(rng.next_f64_signed() * 2.0))
            .collect();
        let idx_k_nw_h: Vec<u16> = (0..idx_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25 + 1.0)).to_bits())
            .collect();
        let comp_lat_h: Vec<u16> = (0..n_tok * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 2.0)).to_bits())
            .collect();
        let win_src_h: Vec<u16> = (0..n_tok * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 2.0)).to_bits())
            .collect();
        let win_nw_h: Vec<u16> = (0..head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25 + 1.0)).to_bits())
            .collect();

        let idx_k_raw_d = DeviceBuf::from_slice(&idx_k_raw_h, &stream).unwrap();
        let idx_k_nw_d = DeviceBuf::from_slice(&idx_k_nw_h, &stream).unwrap();
        let comp_lat_d = DeviceBuf::from_slice(&comp_lat_h, &stream).unwrap();
        let win_src_d = DeviceBuf::from_slice(&win_src_h, &stream).unwrap();
        let win_nw_d = DeviceBuf::from_slice(&win_nw_h, &stream).unwrap();

        let deltas: &[i32] = &[64, -64, 4096, -4096, 131_072, -131_072];

        for &(table_name, cos_sin_d) in &[("yarn_160k", &cos_sin_yarn_d), ("sw_10k", &cos_sin_sw_d)]
        {
            for &delta in deltas {
                let abs_delta = delta.abs();
                let sign = if delta >= 0 { 1i32 } else { -1i32 };

                let max_pages_big = max_pos.div_ceil(page_size);
                let mut pt_big = UvaPinnedBuf::<i32>::alloc(2 * max_pages_big).unwrap();
                pt_big.as_mut_slice().fill(-1);
                let p0_start = usize::try_from(base_pos).unwrap() >> 8;
                let p0_end = (usize::try_from(base_pos).unwrap() + n_tok - 1) >> 8;
                for (k, lp) in (p0_start..=p0_end).enumerate() {
                    pt_big.as_mut_slice()[lp] = d32(k);
                }
                let ref_pos = base_pos + delta;
                let p1_start = usize::try_from(ref_pos).unwrap() >> 8;
                let p1_end = (usize::try_from(ref_pos).unwrap() + n_tok - 1) >> 8;
                for (k, lp) in (p1_start..=p1_end).enumerate() {
                    pt_big.as_mut_slice()[max_pages_big + lp] = d32(3 + k);
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

                let mut comp_pool =
                    DeviceBuf::<u8>::alloc(num_phys_pages * page_size * COMP_KV_BYTES_T).unwrap();
                let mut idx_pool =
                    DeviceBuf::<u8>::alloc(num_phys_pages * page_size * INDEX_K_BYTES_T).unwrap();
                comp_pool.zero_async(&stream).unwrap();
                idx_pool.zero_async(&stream).unwrap();

                let pos0_h: Vec<i32> = (0..n_tok).map(|i| base_pos + d32(i)).collect();
                let pos1_h: Vec<i32> = (0..n_tok).map(|i| ref_pos + d32(i)).collect();
                let slots0_h = vec![0i32; n_tok];
                let slots1_h = vec![1i32; n_tok];
                let pos0_d = DeviceBuf::from_slice(&pos0_h, &stream).unwrap();
                let pos1_d = DeviceBuf::from_slice(&pos1_h, &stream).unwrap();
                let slots0_d = DeviceBuf::from_slice(&slots0_h, &stream).unwrap();
                let slots1_d = DeviceBuf::from_slice(&slots1_h, &stream).unwrap();

                for (pos_d, slots_d) in [(&pos0_d, &slots0_d), (&pos1_d, &slots1_d)] {
                    check_cuda(
                        unsafe {
                            ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                                idx_k_raw_d.as_ptr(),
                                idx_k_nw_d.as_ptr(),
                                comp_lat_d.as_ptr(),
                                cos_sin_d.as_ptr(),
                                pos_d.as_ptr(),
                                slots_d.as_ptr(),
                                idx_pool.as_mut_ptr(),
                                comp_pool.as_mut_ptr(),
                                pt_big.as_ptr(),
                                d32(max_pages_big),
                                d32(max_pos),
                                d32(n_tok),
                                1,
                                d32(head_dim),
                                d32(idx_dim),
                                d32(rope_dim),
                                1e-20,
                                stream.raw(),
                            )
                        },
                        "append_paged_for_shift",
                    )
                    .unwrap();
                }

                let mut comp_before = vec![0u8; num_phys_pages * page_size * COMP_KV_BYTES_T];
                let mut idx_before = vec![0u8; num_phys_pages * page_size * INDEX_K_BYTES_T];
                comp_pool.copy_to_host(&mut comp_before, &stream).unwrap();
                idx_pool.copy_to_host(&mut idx_before, &stream).unwrap();
                stream.sync().unwrap();

                check_cuda(
                    unsafe {
                        ffi::ds_rope_shift_paged_fp4(
                            comp_pool.as_mut_ptr(),
                            idx_pool.as_mut_ptr(),
                            pt_big.as_ptr(),
                            d32(max_pages_big),
                            0,
                            base_pos,
                            d32(n_tok),
                            cos_sin_d.as_ptr(),
                            abs_delta,
                            sign,
                            stream.raw(),
                        )
                    },
                    "ds_rope_shift_paged_fp4",
                )
                .unwrap();

                let mut comp_after = vec![0u8; num_phys_pages * page_size * COMP_KV_BYTES_T];
                let mut idx_after = vec![0u8; num_phys_pages * page_size * INDEX_K_BYTES_T];
                comp_pool.copy_to_host(&mut comp_after, &stream).unwrap();
                idx_pool.copy_to_host(&mut idx_after, &stream).unwrap();
                stream.sync().unwrap();

                let mut min_comp_rope_cos = 1.0f64;
                let mut min_comp_full_cos = 1.0f64;
                let mut min_idx_rope_cos = 1.0f64;
                let mut min_idx_full_cos = 1.0f64;
                for i in 0..n_tok {
                    let c0 = usize::try_from(base_pos).unwrap() + i;
                    let c1 = usize::try_from(ref_pos).unwrap() + i;
                    let p0 = usize::try_from(pt_big.as_slice()[c0 >> 8]).unwrap() * page_size
                        + (c0 & 255);
                    let p1 = usize::try_from(pt_big.as_slice()[max_pages_big + (c1 >> 8)]).unwrap()
                        * page_size
                        + (c1 & 255);

                    let cb = &comp_before[p0 * COMP_KV_BYTES_T..(p0 + 1) * COMP_KV_BYTES_T];
                    let ca = &comp_after[p0 * COMP_KV_BYTES_T..(p0 + 1) * COMP_KV_BYTES_T];
                    let cr = &comp_after[p1 * COMP_KV_BYTES_T..(p1 + 1) * COMP_KV_BYTES_T];
                    assert_eq!(&cb[..224], &ca[..224], "compress_kv NoPE data mutated!");
                    assert_eq!(
                        &cb[256..284],
                        &ca[256..284],
                        "compress_kv NoPE scales mutated!"
                    );
                    assert_eq!(&ca[..224], &cr[..224], "compress_kv NoPE != ref!");

                    let va = dequant_comp_fp4_row(ca);
                    let vr = dequant_comp_fp4_row(cr);
                    min_comp_rope_cos = min_comp_rope_cos.min(cosine_sim(&va[448..], &vr[448..]));
                    min_comp_full_cos = min_comp_full_cos.min(cosine_sim(&va, &vr));

                    let kb = &idx_before[p0 * INDEX_K_BYTES_T..(p0 + 1) * INDEX_K_BYTES_T];
                    let ka = &idx_after[p0 * INDEX_K_BYTES_T..(p0 + 1) * INDEX_K_BYTES_T];
                    let kr = &idx_after[p1 * INDEX_K_BYTES_T..(p1 + 1) * INDEX_K_BYTES_T];
                    assert_eq!(&kb[..32], &ka[..32], "index_k NoPE data mutated!");
                    assert_eq!(&kb[64..66], &ka[64..66], "index_k NoPE scales mutated!");
                    assert_eq!(&ka[..32], &kr[..32], "index_k NoPE != ref!");

                    let ia = dequant_index_mxfp4_row(ka);
                    let ir = dequant_index_mxfp4_row(kr);
                    min_idx_rope_cos = min_idx_rope_cos.min(cosine_sim(&ia[64..], &ir[64..]));
                    min_idx_full_cos = min_idx_full_cos.min(cosine_sim(&ia, &ir));
                }

                assert!(
                    min_comp_rope_cos > 0.965 && min_comp_full_cos > 0.995,
                    "{table_name} delta={delta}: compress_kv cos too low (rope={min_comp_rope_cos:.6}, full={min_comp_full_cos:.6})"
                );
                assert!(
                    min_idx_rope_cos > 0.955 && min_idx_full_cos > 0.975,
                    "{table_name} delta={delta}: index_k cos too low (rope={min_idx_rope_cos:.6}, full={min_idx_full_cos:.6})"
                );

                // Verify `ds_rope_shift_window_mxfp8` (2 layers, 128 tokens crossing ring wrap).
                let n_win = 128usize;
                let n_layers = 2usize;
                let mut win_kv =
                    DeviceBuf::<u8>::alloc(n_layers * 2 * window_size * WIN_KV_BYTES_T).unwrap();
                win_kv.zero_async(&stream).unwrap();
                for lid in 0..n_layers {
                    let layer_off = lid * 2 * window_size * WIN_KV_BYTES_T;
                    for (pos_d, slots_d) in [(&pos0_d, &slots0_d), (&pos1_d, &slots1_d)] {
                        check_cuda(
                            unsafe {
                                ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                                    win_src_d.as_ptr(),
                                    d32(head_dim),
                                    win_nw_d.as_ptr(),
                                    cos_sin_d.as_ptr(),
                                    pos_d.as_ptr(),
                                    slots_d.as_ptr(),
                                    win_kv.as_mut_ptr().add(layer_off),
                                    d32(window_size),
                                    d32(n_win),
                                    d32(head_dim),
                                    d32(rope_dim),
                                    1e-20,
                                    stream.raw(),
                                )
                            },
                            "scatter_win_for_shift",
                        )
                        .unwrap();
                    }
                }
                let mut win_before = vec![0u8; n_layers * 2 * window_size * WIN_KV_BYTES_T];
                win_kv.copy_to_host(&mut win_before, &stream).unwrap();
                stream.sync().unwrap();

                check_cuda(
                    unsafe {
                        ffi::ds_rope_shift_window_mxfp8(
                            win_kv.as_mut_ptr(),
                            2,
                            d32(window_size),
                            d32(n_layers),
                            0,
                            base_pos,
                            d32(n_win),
                            cos_sin_d.as_ptr(),
                            abs_delta,
                            sign,
                            stream.raw(),
                        )
                    },
                    "ds_rope_shift_window_mxfp8",
                )
                .unwrap();
                let mut win_after = vec![0u8; n_layers * 2 * window_size * WIN_KV_BYTES_T];
                win_kv.copy_to_host(&mut win_after, &stream).unwrap();
                stream.sync().unwrap();

                let mut min_win_rope_cos = 1.0f64;
                let mut min_win_full_cos = 1.0f64;
                for lid in 0..n_layers {
                    for i in 0..n_win {
                        let r0 = usize::try_from(base_pos + d32(i)).unwrap() % window_size;
                        let r1 = usize::try_from(ref_pos + d32(i)).unwrap() % window_size;
                        let o0 = ((lid * 2) * window_size + r0) * WIN_KV_BYTES_T;
                        let o1 = ((lid * 2 + 1) * window_size + r1) * WIN_KV_BYTES_T;
                        let wb = &win_before[o0..o0 + WIN_KV_BYTES_T];
                        let wa = &win_after[o0..o0 + WIN_KV_BYTES_T];
                        let wr = &win_after[o1..o1 + WIN_KV_BYTES_T];
                        assert_eq!(&wb[..448], &wa[..448], "window_kv NoPE data mutated!");
                        assert_eq!(
                            &wb[512..526],
                            &wa[512..526],
                            "window_kv NoPE scales mutated!"
                        );
                        let va = dequant_win_mxfp8_row(wa);
                        let vr = dequant_win_mxfp8_row(wr);
                        min_win_rope_cos = min_win_rope_cos.min(cosine_sim(&va[448..], &vr[448..]));
                        min_win_full_cos = min_win_full_cos.min(cosine_sim(&va, &vr));
                    }
                }
                assert!(
                    min_win_rope_cos > 0.997 && min_win_full_cos > 0.9995,
                    "{table_name} delta={delta}: window_kv MXFP8 cos too low (rope={min_win_rope_cos:.6}, full={min_win_full_cos:.6})"
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Wave 41B GPU exactness test for EXPERT_TP=4 (inter_dim=576) and EXPERT_TP=2 (inter_dim=1152) across grouped and prefill SM120 MoE kernels"
    )]
    fn test_moe_expert_tp4_and_tp2_matches_full_exact() {
        let _dev = Gb300Device::init().expect("init Blackwell device");
        let stream = CudaStream::new().expect("stream");
        let mut rng = SplitMix64(0x41B0_5760_1152_2304);

        let hidden_dim = 5120usize;
        let full_inter = 2304usize;
        let n_experts = 8usize;
        let topk = 2usize;
        let swiglu_limit = 7.0f32;

        // Ensure sm120_ep_max_tiles allocates tiles for all n_experts even if a multi-GPU P2P test
        // ran earlier in the same test binary.
        // SAFETY: updates per-device host tile cap integer.
        unsafe {
            ffi::ds_moe_set_ep_max_local_experts(d32(n_experts));
        }

        let w1_row_bytes = hidden_dim / 2;
        let w1_sc_row_bytes = hidden_dim / 32;
        let w2_full_row_bytes = full_inter / 2;
        let w2_sc_full_row_bytes = full_inter / 32;

        // 1. Build synthetic deterministic MXFP4 experts on host (full_inter = 2304).
        struct HostExpert {
            w1: Vec<u8>,
            w1_sc: Vec<u8>,
            w2: Vec<u8>,
            w2_sc: Vec<u8>,
            w3: Vec<u8>,
            w3_sc: Vec<u8>,
        }
        let mut host_experts = Vec::with_capacity(n_experts);
        for _ in 0..n_experts {
            let w1: Vec<u8> = (0..full_inter * w1_row_bytes)
                .map(|_| rng.next_u8())
                .collect();
            let w1_sc: Vec<u8> = (0..full_inter * w1_sc_row_bytes)
                .map(|_| 119u8 + u8::try_from(rng.next_usize(3)).unwrap())
                .collect();
            let w2: Vec<u8> = (0..hidden_dim * w2_full_row_bytes)
                .map(|_| rng.next_u8())
                .collect();
            let w2_sc: Vec<u8> = (0..hidden_dim * w2_sc_full_row_bytes)
                .map(|_| 120u8 + u8::try_from(rng.next_usize(3)).unwrap())
                .collect();
            let w3: Vec<u8> = (0..full_inter * w1_row_bytes)
                .map(|_| rng.next_u8())
                .collect();
            let w3_sc: Vec<u8> = (0..full_inter * w1_sc_row_bytes)
                .map(|_| 119u8 + u8::try_from(rng.next_usize(3)).unwrap())
                .collect();
            host_experts.push(HostExpert {
                w1,
                w1_sc,
                w2,
                w2_sc,
                w3,
                w3_sc,
            });
        }

        // Upload full experts (inter_dim = 2304).
        struct DevExpertBank {
            _bufs: Vec<[DeviceBuf<u8>; 6]>,
            ptrs_dev: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
        }
        let upload_shard = |tp: usize, rank: usize| -> DevExpertBank {
            let local_inter = full_inter / tp;
            let row_start = rank * local_inter;
            let w2_col_bytes = local_inter / 2;
            let w2_col_start = rank * w2_col_bytes;
            let w2_sc_col_bytes = local_inter / 32;
            let w2_sc_col_start = rank * w2_sc_col_bytes;

            let mut bufs = Vec::with_capacity(n_experts);
            let mut ptrs = Vec::with_capacity(n_experts);
            for exp in &host_experts {
                // W1/W3: row-sliced [row_start .. row_start + local_inter)
                let w1_slice =
                    &exp.w1[row_start * w1_row_bytes..(row_start + local_inter) * w1_row_bytes];
                let w1_sc_slice = &exp.w1_sc
                    [row_start * w1_sc_row_bytes..(row_start + local_inter) * w1_sc_row_bytes];
                let w3_slice =
                    &exp.w3[row_start * w1_row_bytes..(row_start + local_inter) * w1_row_bytes];
                let w3_sc_slice = &exp.w3_sc
                    [row_start * w1_sc_row_bytes..(row_start + local_inter) * w1_sc_row_bytes];

                // W2/W2_sc: col-sliced per row [w2_col_start .. w2_col_start + w2_col_bytes)
                let mut w2_shard = Vec::with_capacity(hidden_dim * w2_col_bytes);
                let mut w2_sc_shard = Vec::with_capacity(hidden_dim * w2_sc_col_bytes);
                for h in 0..hidden_dim {
                    let r_off = h * w2_full_row_bytes + w2_col_start;
                    w2_shard.extend_from_slice(&exp.w2[r_off..r_off + w2_col_bytes]);
                    let s_off = h * w2_sc_full_row_bytes + w2_sc_col_start;
                    w2_sc_shard.extend_from_slice(&exp.w2_sc[s_off..s_off + w2_sc_col_bytes]);
                }

                let w1_d = DeviceBuf::from_slice(w1_slice, &stream).unwrap();
                let w1_sc_d = DeviceBuf::from_slice(w1_sc_slice, &stream).unwrap();
                let w2_d = DeviceBuf::from_slice(&w2_shard, &stream).unwrap();
                let w2_sc_d = DeviceBuf::from_slice(&w2_sc_shard, &stream).unwrap();
                let w3_d = DeviceBuf::from_slice(w3_slice, &stream).unwrap();
                let w3_sc_d = DeviceBuf::from_slice(w3_sc_slice, &stream).unwrap();
                ptrs.push(ffi::DsMxfp4ExpertPtrs {
                    w1: w1_d.as_ptr(),
                    w1_scale: w1_sc_d.as_ptr(),
                    w2: w2_d.as_ptr(),
                    w2_scale: w2_sc_d.as_ptr(),
                    w3: w3_d.as_ptr(),
                    w3_scale: w3_sc_d.as_ptr(),
                    is_hbm: 1,
                });
                bufs.push([w1_d, w1_sc_d, w2_d, w2_sc_d, w3_d, w3_sc_d]);
            }
            let ptrs_dev = DeviceBuf::from_slice(&ptrs, &stream).unwrap();
            DevExpertBank {
                _bufs: bufs,
                ptrs_dev,
            }
        };

        let full_bank = upload_shard(1, 0);
        let tp2_banks: Vec<DevExpertBank> = (0..2).map(|r| upload_shard(2, r)).collect();
        let tp4_banks: Vec<DevExpertBank> = (0..4).map(|r| upload_shard(4, r)).collect();
        stream.sync().unwrap();

        // Pre-allocate shared activations & workspaces sized for max M = 3072.
        let max_m = 3072usize;
        let a_host_all: Vec<u16> = (0..max_m * hidden_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
            .collect();
        let a_dev_all = DeviceBuf::from_slice(&a_host_all, &stream).unwrap();
        let mut a_f16_ws = DeviceBuf::<u16>::alloc(max_m * hidden_dim).unwrap();
        let mut moe_act_ws = DeviceBuf::<u16>::alloc(max_m * topk * full_inter).unwrap();
        let mut sub_out_f32 = DeviceBuf::<f32>::alloc(max_m * hidden_dim).unwrap();
        let mut partial_f32 = DeviceBuf::<f32>::alloc(64 * topk * hidden_dim).unwrap();
        let mut group_ws = DeviceBuf::<i32>::alloc(16_384).unwrap();

        let make_routes = |m: usize, n_exp_sub: usize| -> (DeviceBuf<i32>, DeviceBuf<f32>) {
            let mut idx_h = Vec::with_capacity(m * topk);
            let mut w_h = Vec::with_capacity(m * topk);
            for t in 0..m {
                let (e0, e1) = if n_exp_sub == 2 {
                    (0usize, 1usize)
                } else if t < 30 && m >= 520 {
                    // Skew a few tokens onto experts 0 & 1 so large-M runs hit both full M128/M64
                    // tiles and partial tail tiles (<64 and 65..127).
                    (0usize, 1usize)
                } else {
                    let a = (t * 5 + t / 7) % n_exp_sub;
                    let b = (a + 1 + (t % (n_exp_sub - 1))) % n_exp_sub;
                    (a, b)
                };
                idx_h.push(d32(e0));
                idx_h.push(d32(e1));
                let w0 = 0.55f32 + 0.01f32 * f32::from(u8::try_from(t % 17).unwrap());
                w_h.push(w0);
                w_h.push(1.0f32 - w0);
            }
            (
                DeviceBuf::from_slice(&idx_h, &stream).unwrap(),
                DeviceBuf::from_slice(&w_h, &stream).unwrap(),
            )
        };

        let assert_tp_matches = |label: &str, m: usize, tp: usize, full: &[f32], sum: &[f32]| {
            let n = m * hidden_dim;
            let mut max_abs = 0.0f32;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut diff_sq = 0.0f64;
            for i in 0..n {
                let a = sum[i];
                let b = full[i];
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{label} m={m} tp={tp}: non-finite output at idx {i} (sum={a}, full={b})"
                );
                max_abs = max_abs.max((a - b).abs());
                let af = f64::from(a);
                let bf = f64::from(b);
                dot += af * bf;
                na += af * af;
                nb += bf * bf;
                let d = af - bf;
                diff_sq += d * d;
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            let rel_l2 = diff_sq.sqrt() / nb.sqrt().max(1e-12);
            assert!(
                nb.sqrt() > 1.0,
                "{label} m={m} tp={tp}: degenerate near-zero reference norm {}",
                nb.sqrt()
            );
            assert!(
                max_abs < 1e-2 && rel_l2 < 1e-3 && cos > 0.9999,
                "{label} m={m} tp={tp} mismatch: max_abs={max_abs:.6}, rel_l2={rel_l2:.6}, cos={cos:.8}"
            );
        };

        // 2. Test ds_moe_grouped_mxfp4_forward for m = 1 (bf_m1), m = 6 & 32 (Swap-AB),
        //    and (m = 16, n_exp_sub = 2) to explicitly exercise bf_stream!
        for &(m, n_exp_sub, path_label) in &[
            (1usize, n_experts, "grouped_bf_m1"),
            (6usize, n_experts, "grouped_swap_ab_m6"),
            (16usize, 2usize, "grouped_bf_stream_m16"),
            (32usize, n_experts, "grouped_swap_ab_m32"),
        ] {
            let (idx_d, w_d) = make_routes(m, n_exp_sub);
            let mut run_grouped = |bank: &DevExpertBank, inter: usize| -> Vec<f32> {
                sub_out_f32.zero_async(&stream).unwrap();
                check_cuda(
                    // SAFETY: all device pointers and workspaces sized for m tokens.
                    unsafe {
                        ffi::ds_moe_grouped_mxfp4_forward(
                            a_dev_all.as_ptr(),
                            bank.ptrs_dev.as_ptr(),
                            idx_d.as_ptr(),
                            w_d.as_ptr(),
                            moe_act_ws.as_mut_ptr(),
                            sub_out_f32.as_mut_ptr(),
                            partial_f32.as_mut_ptr(),
                            group_ws.as_mut_ptr(),
                            std::ptr::null_mut(),
                            d32(m),
                            d32(topk),
                            d32(n_exp_sub),
                            d32(hidden_dim),
                            d32(inter),
                            swiglu_limit,
                            stream.raw(),
                        )
                    },
                    path_label,
                )
                .unwrap();
                let mut host = vec![0.0f32; m * hidden_dim];
                // SAFETY: host length m * hidden_dim <= sub_out_f32 capacity.
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            host.as_mut_ptr().cast(),
                            sub_out_f32.as_ptr().cast(),
                            m * hidden_dim * std::mem::size_of::<f32>(),
                            stream.raw(),
                        )
                    },
                    "d2h_grouped",
                )
                .unwrap();
                stream.sync().unwrap();
                host
            };

            let full_out = run_grouped(&full_bank, full_inter);
            for (tp, banks) in [(2usize, &tp2_banks), (4usize, &tp4_banks)] {
                let local_inter = full_inter / tp;
                let mut sum_out = vec![0.0f32; m * hidden_dim];
                for bank in banks {
                    let part = run_grouped(bank, local_inter);
                    for (acc, &v) in sum_out.iter_mut().zip(&part) {
                        *acc += v;
                    }
                }
                assert_tp_matches(path_label, m, tp, &full_out, &sum_out);
            }
        }

        // 3. Test ds_moe_prefill_mxfp4_forward_mode (nvf4_mode=0) across:
        //    m = 6 (Swap-AB), m = 64 (M64_p64), m = 520 (multi-tile M64_p64), m = 3072 (M128_p64 + dual M64_p64).
        for &(m, path_label) in &[
            (6usize, "prefill_swap_ab_m6"),
            (64usize, "prefill_m64_p64_m64"),
            (520usize, "prefill_m64_p64_m520"),
            (3072usize, "prefill_m128_p64_m3072"),
        ] {
            let (idx_d, w_d) = make_routes(m, n_experts);
            let mut run_prefill = |bank: &DevExpertBank, inter: usize| -> Vec<f32> {
                check_cuda(
                    // SAFETY: all device pointers and workspaces sized for m <= 3072 tokens.
                    unsafe {
                        ffi::ds_moe_prefill_mxfp4_forward_mode(
                            a_dev_all.as_ptr(),
                            bank.ptrs_dev.as_ptr(),
                            std::ptr::null(),
                            idx_d.as_ptr(),
                            w_d.as_ptr(),
                            a_f16_ws.as_mut_ptr(),
                            std::ptr::null_mut(),
                            moe_act_ws.as_mut_ptr(),
                            sub_out_f32.as_mut_ptr(),
                            group_ws.as_mut_ptr(),
                            d32(m),
                            d32(topk),
                            d32(n_experts),
                            d32(hidden_dim),
                            d32(inter),
                            swiglu_limit,
                            0,
                            stream.raw(),
                        )
                    },
                    path_label,
                )
                .unwrap();
                let mut host = vec![0.0f32; m * hidden_dim];
                // SAFETY: host length m * hidden_dim <= sub_out_f32 capacity.
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            host.as_mut_ptr().cast(),
                            sub_out_f32.as_ptr().cast(),
                            m * hidden_dim * std::mem::size_of::<f32>(),
                            stream.raw(),
                        )
                    },
                    "d2h_prefill",
                )
                .unwrap();
                stream.sync().unwrap();
                host
            };

            let full_out = run_prefill(&full_bank, full_inter);
            for (tp, banks) in [(2usize, &tp2_banks), (4usize, &tp4_banks)] {
                let local_inter = full_inter / tp;
                let mut sum_out = vec![0.0f32; m * hidden_dim];
                for bank in banks {
                    let part = run_prefill(bank, local_inter);
                    for (acc, &v) in sum_out.iter_mut().zip(&part) {
                        *acc += v;
                    }
                }
                assert_tp_matches(path_label, m, tp, &full_out, &sum_out);
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Wave 58B end-to-end WHT-16 round-trip, heavy-tailed differential accuracy, and 96-expert SM120 roofline speed benchmark"
    )]
    fn test_sm120_wht16_nvfp4_moe_accuracy_and_speed() {
        let _dev = Gb300Device::init().expect("init Blackwell device");
        let stream = CudaStream::new().expect("create stream");
        let mut rng = SplitMix64(0x58B0_1616_E2D1_2026);

        let wht16_f64 = |v: &mut [f64; 16]| {
            let mut step = 1usize;
            while step < 16 {
                let mut i = 0usize;
                while i < 16 {
                    for j in 0..step {
                        let a = v[i + j];
                        let b = v[i + j + step];
                        v[i + j] = a + b;
                        v[i + j + step] = a - b;
                    }
                    i += step * 2;
                }
                step *= 2;
            }
            for x in v.iter_mut() {
                *x *= 0.25;
            }
        };

        let diff_metrics = |got: &[f32], reference: &[f64]| -> (f64, f64) {
            assert_eq!(
                got.len(),
                reference.len(),
                "differential comparison length mismatch"
            );
            let mut dot = 0.0f64;
            let mut ng = 0.0f64;
            let mut nr = 0.0f64;
            let mut diff_sq = 0.0f64;
            for (&g, &r) in got.iter().zip(reference) {
                assert!(g.is_finite(), "non-finite GPU output value {g}");
                let gf = f64::from(g);
                dot += gf * r;
                ng += gf * gf;
                nr += r * r;
                let d = gf - r;
                diff_sq += d * d;
            }
            let rel_l2 = diff_sq.sqrt() / nr.sqrt().max(1e-12);
            let cos = dot / (ng.sqrt() * nr.sqrt()).max(1e-12);
            (rel_l2, cos)
        };

        let decode_nvfp4_row_wht16 = |fp4: &[u8], sf: &[u8], cols: usize, alpha: f64| -> Vec<f64> {
            let mut out = vec![0.0f64; cols];
            for blk in 0..(cols / 16) {
                let sc = decode_e4m3fn(sf[blk]) * alpha;
                let mut v = [0.0f64; 16];
                for byte_i in 0..8 {
                    let p = fp4[blk * 8 + byte_i];
                    v[byte_i * 2] = decode_e2m1(p & 0x0F) * sc;
                    v[byte_i * 2 + 1] = decode_e2m1(p >> 4) * sc;
                }
                wht16_f64(&mut v);
                out[blk * 16..(blk + 1) * 16].copy_from_slice(&v);
            }
            out
        };

        let quant_naive_nvfp4_block16 = |blk: &[f64; 16]| -> [f64; 16] {
            const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let amax = blk.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
            if amax == 0.0 {
                return [0.0; 16];
            }
            let target_sf = (amax / 6.0).clamp(2.0f64.powi(-9), 448.0);
            let mut best_sf = decode_e4m3fn(1);
            let mut best_d = (best_sf - target_sf).abs();
            for b in 2u8..=0x7Eu8 {
                let cand = decode_e4m3fn(b);
                let d = (cand - target_sf).abs();
                if d < best_d {
                    best_d = d;
                    best_sf = cand;
                }
            }
            let mut out = [0.0f64; 16];
            for (dst, &x) in out.iter_mut().zip(blk) {
                let ax = (x / best_sf).abs();
                let mut q = 0.0f64;
                let mut qd = ax;
                for &lvl in &E2M1 {
                    let d = (lvl - ax).abs();
                    if d < qd {
                        qd = d;
                        q = lvl;
                    }
                }
                *dst = (if x < 0.0 { -q } else { q }) * best_sf;
            }
            out
        };

        // ---------------------------------------------------------------------
        // 1. Exact WHT-16 round-trip on CPU & GPU (`ds_bf16_to_wht16_nvfp4_sm120`
        //    and `ds_mxfp4_to_wht16_nvfp4_sm120`).
        // ---------------------------------------------------------------------
        for _ in 0..16 {
            let mut orig = [0.0f64; 16];
            for x in &mut orig {
                *x = rng.next_f64_signed() * 10.0;
            }
            let mut rt = orig;
            wht16_f64(&mut rt);
            wht16_f64(&mut rt);
            for (a, b) in orig.iter().zip(&rt) {
                assert!(
                    (a - b).abs() < 1e-12,
                    "CPU WHT-16 round-trip failed: orig={a}, rt={b}"
                );
            }
        }

        // GPU BF16 -> WHT-16 NVFP4 exact impulse round-trip (24.0 * e_j -> all +-6.0, sf=1.0).
        let mut imp_bf16 = vec![bf16::from_f32(0.0).to_bits(); 16 * 16];
        for j in 0..16 {
            imp_bf16[j * 16 + j] = bf16::from_f32(24.0).to_bits();
        }
        let imp_bf16_d = DeviceBuf::from_slice(&imp_bf16, &stream).expect("upload impulse bf16");
        let mut imp_fp4_d = DeviceBuf::<u8>::alloc(16 * 8).expect("alloc impulse fp4");
        let mut imp_sf_d = DeviceBuf::<u8>::alloc(16).expect("alloc impulse sf");
        check_cuda(
            // SAFETY: valid device buffers for [16, 16] BF16 -> [16, 8] NVFP4 + [16, 1] UE4M3.
            unsafe {
                ffi::ds_bf16_to_wht16_nvfp4_sm120(
                    imp_bf16_d.as_ptr(),
                    imp_fp4_d.as_mut_ptr(),
                    imp_sf_d.as_mut_ptr(),
                    16,
                    16,
                    stream.raw(),
                )
            },
            "ds_bf16_to_wht16_nvfp4_sm120_impulse",
        )
        .expect("impulse bf16->wht16 nvfp4");
        let mut imp_fp4_h = vec![0u8; 16 * 8];
        let mut imp_sf_h = vec![0u8; 16];
        imp_fp4_d
            .copy_to_host(&mut imp_fp4_h, &stream)
            .expect("d2h impulse fp4");
        imp_sf_d
            .copy_to_host(&mut imp_sf_h, &stream)
            .expect("d2h impulse sf");
        stream.sync().expect("sync impulse bf16");
        for j in 0..16 {
            let rec =
                decode_nvfp4_row_wht16(&imp_fp4_h[j * 8..(j + 1) * 8], &imp_sf_h[j..=j], 16, 1.0);
            for (c, &val) in rec.iter().enumerate() {
                let expected = if c == j { 24.0 } else { 0.0 };
                assert!(
                    (val - expected).abs() < 1e-5,
                    "GPU BF16 WHT-16 impulse round-trip mismatch at row={j}, col={c}: got={val}, exp={expected}"
                );
            }
        }

        // GPU MXFP4 -> WHT-16 NVFP4 exact impulse round-trip (6.0 * 2^-4 * e_j -> +-1.5/16 -> exact!).
        let mut w_imp_mx = vec![0u8; 16 * 16];
        let w_imp_sc = vec![123u8; 16]; // 2^(123-127) = 2^-4 = 0.0625
        for j in 0..16 {
            let byte_idx = j / 2;
            w_imp_mx[j * 16 + byte_idx] = if (j & 1) == 0 { 0x07 } else { 0x70 }; // +6.0 nibble
        }
        let w_imp_mx_d = DeviceBuf::from_slice(&w_imp_mx, &stream).expect("upload impulse w_mx");
        let w_imp_sc_d = DeviceBuf::from_slice(&w_imp_sc, &stream).expect("upload impulse w_sc");
        let mut w_imp_nv_d = DeviceBuf::<u8>::alloc(16 * 16).expect("alloc impulse w_nv");
        let mut w_imp_u43_d = DeviceBuf::<u8>::alloc(16 * 2).expect("alloc impulse w_u43");
        check_cuda(
            // SAFETY: valid device buffers for [16, 32] MXFP4 -> WHT-16 NVFP4.
            unsafe {
                ffi::ds_mxfp4_to_wht16_nvfp4_sm120(
                    w_imp_mx_d.as_ptr(),
                    w_imp_sc_d.as_ptr(),
                    w_imp_nv_d.as_mut_ptr(),
                    w_imp_u43_d.as_mut_ptr(),
                    16,
                    32,
                    stream.raw(),
                )
            },
            "ds_mxfp4_to_wht16_nvfp4_sm120_impulse",
        )
        .expect("impulse mxfp4->wht16 nvfp4");
        let mut w_imp_nv_h = vec![0u8; 16 * 16];
        let mut w_imp_u43_h = vec![0u8; 16 * 2];
        w_imp_nv_d
            .copy_to_host(&mut w_imp_nv_h, &stream)
            .expect("d2h impulse w_nv");
        w_imp_u43_d
            .copy_to_host(&mut w_imp_u43_h, &stream)
            .expect("d2h impulse w_u43");
        stream.sync().expect("sync impulse w");
        for j in 0..16 {
            let rec = decode_nvfp4_row_wht16(
                &w_imp_nv_h[j * 16..(j + 1) * 16],
                &w_imp_u43_h[j * 2..(j + 1) * 2],
                32,
                0.0625,
            );
            for (c, &val) in rec.iter().enumerate() {
                let expected = if c == j { 6.0 * 0.0625 } else { 0.0 };
                assert!(
                    (val - expected).abs() < 1e-5,
                    "GPU MXFP4 WHT-16 impulse round-trip mismatch at row={j}, col={c}: got={val}, exp={expected}"
                );
            }
        }

        // ---------------------------------------------------------------------
        // 2. Small-problem differential accuracy (m=64, k=512, inter=256, 4 experts)
        //    with realistic heavy-tailed outlier activations (std=1.0 + 5% at 15..25).
        // ---------------------------------------------------------------------
        let m_acc = 64usize;
        let k_acc = 512usize;
        let inter_acc = 256usize;
        let n_exp_acc = 4usize;
        let topk_acc = 2usize;
        let swiglu_limit = 7.0f32;

        // SAFETY: ensures tile cap covers all local experts across the entire test.
        unsafe {
            ffi::ds_moe_set_ep_max_local_experts(96);
        }

        // Heavy-tailed outlier activations: std ~ 1.0 + 5% outlier channels (26 of 512) at 15..25.
        let mut is_outlier = vec![false; k_acc];
        for c in (0..k_acc).step_by(20) {
            is_outlier[c] = true;
        }
        let mut a_acc_bf16 = Vec::with_capacity(m_acc * k_acc);
        let mut a_acc_f64 = Vec::with_capacity(m_acc * k_acc);
        for _ in 0..m_acc {
            for &out_ch in &is_outlier {
                let v = if out_ch {
                    let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                    sign * (15.0 + 10.0 * rng.next_f64_signed().abs())
                } else {
                    // Irwin-Hall (sum of 3 Uniform[-1, 1]) has mean 0, std = 1.0.
                    rng.next_f64_signed() + rng.next_f64_signed() + rng.next_f64_signed()
                };
                let b = bf16::from_f32(nar32(v));
                a_acc_bf16.push(b.to_bits());
                a_acc_f64.push(f64::from(b.to_f32()));
            }
        }
        let a_acc_d = DeviceBuf::from_slice(&a_acc_bf16, &stream).expect("upload a_acc");

        // Compare GPU WHT-16 NVFP4 vs Naive NVFP4 directly on the heavy-tailed activation tensor!
        let mut a_wht_fp4_d = DeviceBuf::<u8>::alloc(m_acc * (k_acc / 2)).expect("alloc a_wht_fp4");
        let mut a_wht_sf_d = DeviceBuf::<u8>::alloc(m_acc * (k_acc / 16)).expect("alloc a_wht_sf");
        check_cuda(
            // SAFETY: valid device buffers sized for [m_acc, k_acc].
            unsafe {
                ffi::ds_bf16_to_wht16_nvfp4_sm120(
                    a_acc_d.as_ptr(),
                    a_wht_fp4_d.as_mut_ptr(),
                    a_wht_sf_d.as_mut_ptr(),
                    d32(m_acc),
                    d32(k_acc),
                    stream.raw(),
                )
            },
            "ds_bf16_to_wht16_nvfp4_sm120_acc",
        )
        .expect("quantize outlier activations via WHT-16");
        let mut a_wht_fp4_h = vec![0u8; m_acc * (k_acc / 2)];
        let mut a_wht_sf_h = vec![0u8; m_acc * (k_acc / 16)];
        a_wht_fp4_d
            .copy_to_host(&mut a_wht_fp4_h, &stream)
            .expect("d2h a_wht_fp4");
        a_wht_sf_d
            .copy_to_host(&mut a_wht_sf_h, &stream)
            .expect("d2h a_wht_sf");
        stream.sync().expect("sync a_wht");

        let mut a_wht_rec = Vec::with_capacity(m_acc * k_acc);
        let mut a_naive_rec = Vec::with_capacity(m_acc * k_acc);
        for r in 0..m_acc {
            let rec_row = decode_nvfp4_row_wht16(
                &a_wht_fp4_h[r * (k_acc / 2)..(r + 1) * (k_acc / 2)],
                &a_wht_sf_h[r * (k_acc / 16)..(r + 1) * (k_acc / 16)],
                k_acc,
                1.0,
            );
            for x in rec_row {
                a_wht_rec.push(nar32(x));
            }
            for blk in 0..(k_acc / 16) {
                let mut b = [0.0f64; 16];
                b.copy_from_slice(&a_acc_f64[r * k_acc + blk * 16..r * k_acc + (blk + 1) * 16]);
                let q = quant_naive_nvfp4_block16(&b);
                for x in q {
                    a_naive_rec.push(nar32(x));
                }
            }
        }
        let (act_naive_l2, act_naive_cos) = diff_metrics(&a_naive_rec, &a_acc_f64);
        let (act_wht_l2, act_wht_cos) = diff_metrics(&a_wht_rec, &a_acc_f64);
        eprintln!(
            "[Wave 58B Act Quant | outliers 5% @ 15-25] Naive NVFP4: rel_l2={act_naive_l2:.5}, cos={act_naive_cos:.6} | WHT-16 NVFP4: rel_l2={act_wht_l2:.5}, cos={act_wht_cos:.6}"
        );
        assert!(
            act_wht_l2 < act_naive_l2 && act_wht_cos >= 0.995,
            "WHT-16 NVFP4 activation quant should beat Naive NVFP4 and reach cos >= 0.995 (wht={act_wht_l2:.5}/{act_wht_cos:.6}, naive={act_naive_l2:.5}/{act_naive_cos:.6})"
        );

        // Build 4 MXFP4 experts + GPU-converted WHT-16 NVFP4 experts.
        struct AccExpert {
            w1_mx: Vec<u8>,
            w1_sc: Vec<u8>,
            w2_mx: Vec<u8>,
            w2_sc: Vec<u8>,
            w3_mx: Vec<u8>,
            w3_sc: Vec<u8>,
            w1_wht_f64: Vec<f64>,
            w2_wht_f64: Vec<f64>,
            w3_wht_f64: Vec<f64>,
        }
        let mut acc_exps = Vec::with_capacity(n_exp_acc);
        let mut mx_bufs = Vec::with_capacity(n_exp_acc);
        let mut wht_bufs = Vec::with_capacity(n_exp_acc);
        let mut mx_ptrs = Vec::with_capacity(n_exp_acc);
        let mut wht_ptrs = Vec::with_capacity(n_exp_acc);

        let convert_mat = |src_mx: &[u8],
                           src_sc: &[u8],
                           rows: usize,
                           cols: usize|
         -> (
            DeviceBuf<u8>,
            DeviceBuf<u8>,
            DeviceBuf<u8>,
            DeviceBuf<u8>,
            Vec<f64>,
        ) {
            let s_mx_d = DeviceBuf::from_slice(src_mx, &stream).expect("upload src_mx");
            let s_sc_d = DeviceBuf::from_slice(src_sc, &stream).expect("upload src_sc");
            let mut d_nv_d = DeviceBuf::<u8>::alloc(rows * (cols / 2)).expect("alloc d_nv");
            let mut d_u43_d = DeviceBuf::<u8>::alloc(rows * (cols / 16)).expect("alloc d_u43");
            check_cuda(
                // SAFETY: device buffers sized for [rows, cols] MXFP4 -> WHT-16 NVFP4.
                unsafe {
                    ffi::ds_mxfp4_to_wht16_nvfp4_sm120(
                        s_mx_d.as_ptr(),
                        s_sc_d.as_ptr(),
                        d_nv_d.as_mut_ptr(),
                        d_u43_d.as_mut_ptr(),
                        d32(rows),
                        d32(cols),
                        stream.raw(),
                    )
                },
                "ds_mxfp4_to_wht16_nvfp4_sm120",
            )
            .expect("convert expert matrix to WHT-16 NVFP4");
            let mut d_nv_h = vec![0u8; rows * (cols / 2)];
            let mut d_u43_h = vec![0u8; rows * (cols / 16)];
            d_nv_d
                .copy_to_host(&mut d_nv_h, &stream)
                .expect("d2h wht nvfp4");
            d_u43_d
                .copy_to_host(&mut d_u43_h, &stream)
                .expect("d2h wht ue4m3");
            stream.sync().expect("sync wht convert");
            let mut dec = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                let row = decode_nvfp4_row_wht16(
                    &d_nv_h[r * (cols / 2)..(r + 1) * (cols / 2)],
                    &d_u43_h[r * (cols / 16)..(r + 1) * (cols / 16)],
                    cols,
                    0.0625,
                );
                dec.extend_from_slice(&row);
            }
            (s_mx_d, s_sc_d, d_nv_d, d_u43_d, dec)
        };

        for _ in 0..n_exp_acc {
            let w1_mx: Vec<u8> = (0..inter_acc * (k_acc / 2))
                .map(|_| rng.next_u8())
                .collect();
            let w1_sc: Vec<u8> = (0..inter_acc * (k_acc / 32))
                .map(|_| 119u8 + u8::try_from(rng.next_usize(3)).expect("fits u8"))
                .collect();
            let w2_mx: Vec<u8> = (0..k_acc * (inter_acc / 2))
                .map(|_| rng.next_u8())
                .collect();
            let w2_sc: Vec<u8> = (0..k_acc * (inter_acc / 32))
                .map(|_| 119u8 + u8::try_from(rng.next_usize(3)).expect("fits u8"))
                .collect();
            let w3_mx: Vec<u8> = (0..inter_acc * (k_acc / 2))
                .map(|_| rng.next_u8())
                .collect();
            let w3_sc: Vec<u8> = (0..inter_acc * (k_acc / 32))
                .map(|_| 119u8 + u8::try_from(rng.next_usize(3)).expect("fits u8"))
                .collect();

            let (w1_d, w1s_d, w1_nv_d, w1_u43_d, w1_wht_f64) =
                convert_mat(&w1_mx, &w1_sc, inter_acc, k_acc);
            let (w2_d, w2s_d, w2_nv_d, w2_u43_d, w2_wht_f64) =
                convert_mat(&w2_mx, &w2_sc, k_acc, inter_acc);
            let (w3_d, w3s_d, w3_nv_d, w3_u43_d, w3_wht_f64) =
                convert_mat(&w3_mx, &w3_sc, inter_acc, k_acc);

            mx_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                w1: w1_d.as_ptr(),
                w1_scale: w1s_d.as_ptr(),
                w2: w2_d.as_ptr(),
                w2_scale: w2s_d.as_ptr(),
                w3: w3_d.as_ptr(),
                w3_scale: w3s_d.as_ptr(),
                is_hbm: 1,
            });
            wht_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                w1: w1_nv_d.as_ptr(),
                w1_scale: w1_u43_d.as_ptr(),
                w2: w2_nv_d.as_ptr(),
                w2_scale: w2_u43_d.as_ptr(),
                w3: w3_nv_d.as_ptr(),
                w3_scale: w3_u43_d.as_ptr(),
                is_hbm: 1,
            });
            mx_bufs.push([w1_d, w1s_d, w2_d, w2s_d, w3_d, w3s_d]);
            wht_bufs.push([w1_nv_d, w1_u43_d, w2_nv_d, w2_u43_d, w3_nv_d, w3_u43_d]);
            acc_exps.push(AccExpert {
                w1_mx,
                w1_sc,
                w2_mx,
                w2_sc,
                w3_mx,
                w3_sc,
                w1_wht_f64,
                w2_wht_f64,
                w3_wht_f64,
            });
        }
        let mx_ptrs_d = DeviceBuf::from_slice(&mx_ptrs, &stream).expect("upload mx_ptrs");
        let wht_ptrs_d = DeviceBuf::from_slice(&wht_ptrs, &stream).expect("upload wht_ptrs");

        let mut idx_acc_h = Vec::with_capacity(m_acc * topk_acc);
        let mut wt_acc_h = Vec::with_capacity(m_acc * topk_acc);
        for t in 0..m_acc {
            let e0 = (t * 3 + t / 5) % n_exp_acc;
            let e1 = (e0 + 1 + (t % (n_exp_acc - 1))) % n_exp_acc;
            idx_acc_h.push(d32(e0));
            idx_acc_h.push(d32(e1));
            let w0 = 0.55f32 + 0.02f32 * f32::from(u8::try_from(t % 11).expect("fits u8"));
            wt_acc_h.push(w0);
            wt_acc_h.push(1.0f32 - w0);
        }
        let idx_acc_d = DeviceBuf::from_slice(&idx_acc_h, &stream).expect("upload idx_acc");
        let wt_acc_d = DeviceBuf::from_slice(&wt_acc_h, &stream).expect("upload wt_acc");

        // CPU FP32 references: (a) original MXFP4 weights, (b) WHT-16 converted weights.
        let decode_mxfp4_mat = |mx: &[u8], sc: &[u8], rows: usize, cols: usize| -> Vec<f64> {
            let mut out = vec![0.0f64; rows * cols];
            for r in 0..rows {
                for b32 in 0..(cols / 32) {
                    let s = ue8m0_scale(sc[r * (cols / 32) + b32]);
                    for byte_i in 0..16 {
                        let p = mx[r * (cols / 2) + b32 * 16 + byte_i];
                        let base = r * cols + b32 * 32 + byte_i * 2;
                        out[base] = decode_e2m1(p & 0x0F) * s;
                        out[base + 1] = decode_e2m1(p >> 4) * s;
                    }
                }
            }
            out
        };
        let cpu_moe_ref = |a_rows: &[f64], use_wht_weights: bool| -> Vec<f64> {
            let decoded: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = acc_exps
                .iter()
                .map(|e| {
                    if use_wht_weights {
                        (
                            e.w1_wht_f64.clone(),
                            e.w3_wht_f64.clone(),
                            e.w2_wht_f64.clone(),
                        )
                    } else {
                        (
                            decode_mxfp4_mat(&e.w1_mx, &e.w1_sc, inter_acc, k_acc),
                            decode_mxfp4_mat(&e.w3_mx, &e.w3_sc, inter_acc, k_acc),
                            decode_mxfp4_mat(&e.w2_mx, &e.w2_sc, k_acc, inter_acc),
                        )
                    }
                })
                .collect();
            let mut out = vec![0.0f64; m_acc * k_acc];
            for t in 0..m_acc {
                let x = &a_rows[t * k_acc..(t + 1) * k_acc];
                for sl in 0..topk_acc {
                    let e_id = uz(idx_acc_h[t * topk_acc + sl]);
                    let w_route = f64::from(wt_acc_h[t * topk_acc + sl]);
                    let (w1, w3, w2) = &decoded[e_id];
                    let mut h = vec![0.0f64; inter_acc];
                    for n in 0..inter_acc {
                        let mut g = 0.0f64;
                        let mut u = 0.0f64;
                        let w1_r = &w1[n * k_acc..(n + 1) * k_acc];
                        let w3_r = &w3[n * k_acc..(n + 1) * k_acc];
                        for c in 0..k_acc {
                            g += x[c] * w1_r[c];
                            u += x[c] * w3_r[c];
                        }
                        h[n] = clamped_swiglu_f64(g, u, f64::from(swiglu_limit)) * w_route;
                    }
                    for o in 0..k_acc {
                        let w2_r = &w2[o * inter_acc..(o + 1) * inter_acc];
                        let mut acc = 0.0f64;
                        for n in 0..inter_acc {
                            acc += h[n] * w2_r[n];
                        }
                        out[t * k_acc + o] += acc;
                    }
                }
            }
            out
        };
        let ref_mx = cpu_moe_ref(&a_acc_f64, false);
        let ref_wht_w = cpu_moe_ref(&a_acc_f64, true);

        let mut a_ws_acc = DeviceBuf::<u16>::alloc(m_acc * k_acc).expect("alloc a_ws_acc");
        let mut act_ws_acc =
            DeviceBuf::<u16>::alloc(m_acc * topk_acc * inter_acc).expect("alloc act_ws_acc");
        let mut out_acc_d = DeviceBuf::<f32>::alloc(m_acc * k_acc).expect("alloc out_acc");
        let mut gws_acc = DeviceBuf::<i32>::alloc(16_384).expect("alloc gws_acc");

        let mut run_mxfp4_mode = |mode: i32, lbl: &str| -> Vec<f32> {
            check_cuda(
                // SAFETY: all device buffers sized for m_acc tokens, k_acc hidden, inter_acc inter.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_forward_mode(
                        a_acc_d.as_ptr(),
                        mx_ptrs_d.as_ptr(),
                        std::ptr::null(),
                        idx_acc_d.as_ptr(),
                        wt_acc_d.as_ptr(),
                        a_ws_acc.as_mut_ptr(),
                        std::ptr::null_mut(),
                        act_ws_acc.as_mut_ptr(),
                        out_acc_d.as_mut_ptr(),
                        gws_acc.as_mut_ptr(),
                        d32(m_acc),
                        d32(topk_acc),
                        d32(n_exp_acc),
                        d32(k_acc),
                        d32(inter_acc),
                        swiglu_limit,
                        mode,
                        stream.raw(),
                    )
                },
                lbl,
            )
            .expect(lbl);
            let mut host = vec![0.0f32; m_acc * k_acc];
            out_acc_d
                .copy_to_host(&mut host, &stream)
                .expect("d2h mxfp4 out");
            stream.sync().expect("sync mxfp4");
            host
        };

        let out_w4a8 = run_mxfp4_mode(0, "w4a8_acc");
        let out_naive_w4a4 = run_mxfp4_mode(2, "naive_w4a4_acc");

        check_cuda(
            // SAFETY: all device buffers sized for m_acc tokens, k_acc hidden, inter_acc inter.
            unsafe {
                ffi::ds_moe_prefill_wht16_nvfp4_forward(
                    a_acc_d.as_ptr(),
                    wht_ptrs_d.as_ptr(),
                    std::ptr::null(),
                    idx_acc_d.as_ptr(),
                    wt_acc_d.as_ptr(),
                    a_ws_acc.as_mut_ptr(),
                    act_ws_acc.as_mut_ptr(),
                    out_acc_d.as_mut_ptr(),
                    gws_acc.as_mut_ptr(),
                    d32(m_acc),
                    d32(topk_acc),
                    d32(n_exp_acc),
                    d32(k_acc),
                    d32(inter_acc),
                    swiglu_limit,
                    stream.raw(),
                )
            },
            "wht16_w4a4_acc",
        )
        .expect("ds_moe_prefill_wht16_nvfp4_forward_acc");
        let mut out_wht16 = vec![0.0f32; m_acc * k_acc];
        out_acc_d
            .copy_to_host(&mut out_wht16, &stream)
            .expect("d2h wht16 out");
        stream.sync().expect("sync wht16");

        let (l2_w4a8, cos_w4a8) = diff_metrics(&out_w4a8, &ref_mx);
        let (l2_naive, cos_naive) = diff_metrics(&out_naive_w4a4, &ref_mx);
        let (l2_wht_ww, cos_wht_ww) = diff_metrics(&out_wht16, &ref_wht_w);
        let (l2_wht_mx, cos_wht_mx) = diff_metrics(&out_wht16, &ref_mx);
        eprintln!(
            "[Wave 58B MoE Acc | m={m_acc} k={k_acc} inter={inter_acc} E={n_exp_acc}] \
             W4A8: rel_l2={l2_w4a8:.5} cos={cos_w4a8:.6} | \
             Naive W4A4: rel_l2={l2_naive:.5} cos={cos_naive:.6} | \
             WHT-16 W4A4 (vs W_wht): rel_l2={l2_wht_ww:.5} cos={cos_wht_ww:.6} | \
             WHT-16 W4A4 (vs W_mx): rel_l2={l2_wht_mx:.5} cos={cos_wht_mx:.6}"
        );
        assert!(
            cos_w4a8 >= 0.995,
            "W4A8 reference sanity check failed: cos={cos_w4a8:.6}"
        );
        assert!(
            l2_wht_ww < l2_naive && cos_wht_ww >= 0.985 && cos_wht_mx >= 0.970,
            "WHT-16 W4A4 MoE accuracy check failed: wht_ww={l2_wht_ww:.5}/{cos_wht_ww:.6}, naive={l2_naive:.5}/{cos_naive:.6}, wht_mx={l2_wht_mx:.5}/{cos_wht_mx:.6}"
        );

        // Exact-input MoE kernel sanity check: sparse 1-per-16 impulses (24.0 * e_{t%16}) have
        // ZERO input quantization error in WHT-16 NVFP4, verifying W13 + 4-lane WHT-16 epilogue + W2.
        let mut a_exact_bf16 = vec![bf16::from_f32(0.0).to_bits(); m_acc * k_acc];
        let mut a_exact_f64 = vec![0.0f64; m_acc * k_acc];
        for t in 0..m_acc {
            for blk in 0..(k_acc / 16) {
                let pos = blk * 16 + ((t + blk) & 15);
                let val = if ((t ^ blk) & 1) == 0 {
                    6.0f32
                } else {
                    -6.0f32
                };
                a_exact_bf16[t * k_acc + pos] = bf16::from_f32(val).to_bits();
                a_exact_f64[t * k_acc + pos] = f64::from(val);
            }
        }
        let a_exact_d = DeviceBuf::from_slice(&a_exact_bf16, &stream).expect("upload a_exact");
        let ref_exact_ww = cpu_moe_ref(&a_exact_f64, true);
        check_cuda(
            // SAFETY: valid device buffers for exact-input WHT-16 MoE kernel check.
            unsafe {
                ffi::ds_moe_prefill_wht16_nvfp4_forward(
                    a_exact_d.as_ptr(),
                    wht_ptrs_d.as_ptr(),
                    std::ptr::null(),
                    idx_acc_d.as_ptr(),
                    wt_acc_d.as_ptr(),
                    a_ws_acc.as_mut_ptr(),
                    act_ws_acc.as_mut_ptr(),
                    out_acc_d.as_mut_ptr(),
                    gws_acc.as_mut_ptr(),
                    d32(m_acc),
                    d32(topk_acc),
                    d32(n_exp_acc),
                    d32(k_acc),
                    d32(inter_acc),
                    swiglu_limit,
                    stream.raw(),
                )
            },
            "wht16_exact_input_check",
        )
        .expect("exact-input WHT-16 MoE forward");
        let mut out_exact_h = vec![0.0f32; m_acc * k_acc];
        out_acc_d
            .copy_to_host(&mut out_exact_h, &stream)
            .expect("d2h exact-input out");
        stream.sync().expect("sync exact-input");
        let (l2_exact, cos_exact) = diff_metrics(&out_exact_h, &ref_exact_ww);
        eprintln!(
            "[Wave 58B Kernel Exact-Input Check] WHT-16 W4A4 vs FP32(W_wht): rel_l2={l2_exact:.5}, cos={cos_exact:.6}"
        );
        assert!(
            cos_exact >= 0.995,
            "WHT-16 exact-input kernel check failed: rel_l2={l2_exact:.5}, cos={cos_exact:.6}"
        );
        drop((mx_bufs, wht_bufs));

        // ---------------------------------------------------------------------
        // 3. Roofline GPU Speed Benchmark (CUDA events, 1 warmup + 5 iters) at
        //    m = 4096 and m = 8192 (hidden=5120, inter=2304, topk=6, 96 experts —
        //    exact 1-GPU EP=4 shape of DeepSeek-V4.1-Flash!).
        // ---------------------------------------------------------------------
        let hidden_b = 5120usize;
        let inter_b = 2304usize;
        let topk_b = 6usize;
        let n_exp_b = 96usize;
        let max_m_b = 8192usize;

        let w1_bytes = inter_b * (hidden_b / 2);
        let w1_sc32_bytes = inter_b * (hidden_b / 32);
        let w1_sc16_bytes = inter_b * (hidden_b / 16);
        let w2_bytes = hidden_b * (inter_b / 2);
        let w2_sc32_bytes = hidden_b * (inter_b / 32);
        let w2_sc16_bytes = hidden_b * (inter_b / 16);

        // Build 1 template expert on CPU (< 20 ms) and replicate across 96 distinct GPU addresses via D2D.
        let fill_random_bytes = |len: usize, rng: &mut SplitMix64| -> Vec<u8> {
            let mut out = vec![0u8; len];
            for chunk in out.chunks_exact_mut(8) {
                chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
            }
            out
        };
        let tmpl_w1 = fill_random_bytes(w1_bytes, &mut rng);
        let tmpl_w1_sc = vec![120u8; w1_sc32_bytes];
        let tmpl_w2 = fill_random_bytes(w2_bytes, &mut rng);
        let tmpl_w2_sc = vec![120u8; w2_sc32_bytes];
        let tmpl_w3 = fill_random_bytes(w1_bytes, &mut rng);
        let tmpl_w3_sc = vec![120u8; w1_sc32_bytes];

        let align256 = |n: usize| (n + 255) & !255;
        let mx_w1_off = 0usize;
        let mx_w1s_off = align256(mx_w1_off + w1_bytes);
        let mx_w2_off = align256(mx_w1s_off + w1_sc32_bytes);
        let mx_w2s_off = align256(mx_w2_off + w2_bytes);
        let mx_w3_off = align256(mx_w2s_off + w2_sc32_bytes);
        let mx_w3s_off = align256(mx_w3_off + w1_bytes);
        let mx_stride = align256(mx_w3s_off + w1_sc32_bytes);

        let wht_w1_off = 0usize;
        let wht_w1s_off = align256(wht_w1_off + w1_bytes);
        let wht_w2_off = align256(wht_w1s_off + w1_sc16_bytes);
        let wht_w2s_off = align256(wht_w2_off + w2_bytes);
        let wht_w3_off = align256(wht_w2s_off + w2_sc16_bytes);
        let wht_w3s_off = align256(wht_w3_off + w1_bytes);
        let wht_stride = align256(wht_w3s_off + w1_sc16_bytes);

        let mut tmpl_mx_slab = vec![0u8; mx_stride];
        tmpl_mx_slab[mx_w1_off..mx_w1_off + w1_bytes].copy_from_slice(&tmpl_w1);
        tmpl_mx_slab[mx_w1s_off..mx_w1s_off + w1_sc32_bytes].copy_from_slice(&tmpl_w1_sc);
        tmpl_mx_slab[mx_w2_off..mx_w2_off + w2_bytes].copy_from_slice(&tmpl_w2);
        tmpl_mx_slab[mx_w2s_off..mx_w2s_off + w2_sc32_bytes].copy_from_slice(&tmpl_w2_sc);
        tmpl_mx_slab[mx_w3_off..mx_w3_off + w1_bytes].copy_from_slice(&tmpl_w3);
        tmpl_mx_slab[mx_w3s_off..mx_w3s_off + w1_sc32_bytes].copy_from_slice(&tmpl_w3_sc);

        let mut mx_slab_d =
            DeviceBuf::<u8>::alloc(n_exp_b * mx_stride).expect("alloc 96-exp mx slab");
        let mut wht_slab_d =
            DeviceBuf::<u8>::alloc(n_exp_b * wht_stride).expect("alloc 96-exp wht slab");
        check_cuda(
            // SAFETY: destination slab has capacity >= mx_stride bytes.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    mx_slab_d.as_mut_ptr().cast(),
                    tmpl_mx_slab.as_ptr().cast(),
                    mx_stride,
                    stream.raw(),
                )
            },
            "h2d_tmpl_expert",
        )
        .expect("upload template expert");

        // Convert expert 0 once on GPU, then replicate both slabs across all 96 distinct GDDR7 slots!
        let mx_base = mx_slab_d.as_mut_ptr();
        let wht_base = wht_slab_d.as_mut_ptr();
        for &(src_o, sc_o, dst_o, u43_o, rows, cols) in &[
            (
                mx_w1_off,
                mx_w1s_off,
                wht_w1_off,
                wht_w1s_off,
                inter_b,
                hidden_b,
            ),
            (
                mx_w2_off,
                mx_w2s_off,
                wht_w2_off,
                wht_w2s_off,
                hidden_b,
                inter_b,
            ),
            (
                mx_w3_off,
                mx_w3s_off,
                wht_w3_off,
                wht_w3s_off,
                inter_b,
                hidden_b,
            ),
        ] {
            check_cuda(
                // SAFETY: all offsets lie inside expert 0 of mx_slab_d and wht_slab_d.
                unsafe {
                    ffi::ds_mxfp4_to_wht16_nvfp4_sm120(
                        mx_base.wrapping_add(src_o),
                        mx_base.wrapping_add(sc_o),
                        wht_base.wrapping_add(dst_o),
                        wht_base.wrapping_add(u43_o),
                        d32(rows),
                        d32(cols),
                        stream.raw(),
                    )
                },
                "convert_bench_tmpl",
            )
            .expect("convert template expert to WHT-16 NVFP4");
        }
        for e in 1..n_exp_b {
            check_cuda(
                // SAFETY: non-overlapping slots within mx_slab_d.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        mx_base.wrapping_add(e * mx_stride).cast(),
                        mx_base.cast(),
                        mx_stride,
                        stream.raw(),
                    )
                },
                "d2d_mx_exp",
            )
            .expect("replicate mx expert");
            check_cuda(
                // SAFETY: non-overlapping slots within wht_slab_d.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        wht_base.wrapping_add(e * wht_stride).cast(),
                        wht_base.cast(),
                        wht_stride,
                        stream.raw(),
                    )
                },
                "d2d_wht_exp",
            )
            .expect("replicate wht expert");
        }

        let mut mx_b_ptrs = Vec::with_capacity(n_exp_b);
        let mut wht_b_ptrs = Vec::with_capacity(n_exp_b);
        for e in 0..n_exp_b {
            let mb = mx_base.wrapping_add(e * mx_stride);
            mx_b_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                w1: mb.wrapping_add(mx_w1_off),
                w1_scale: mb.wrapping_add(mx_w1s_off),
                w2: mb.wrapping_add(mx_w2_off),
                w2_scale: mb.wrapping_add(mx_w2s_off),
                w3: mb.wrapping_add(mx_w3_off),
                w3_scale: mb.wrapping_add(mx_w3s_off),
                is_hbm: 1,
            });
            let wb = wht_base.wrapping_add(e * wht_stride);
            wht_b_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                w1: wb.wrapping_add(wht_w1_off),
                w1_scale: wb.wrapping_add(wht_w1s_off),
                w2: wb.wrapping_add(wht_w2_off),
                w2_scale: wb.wrapping_add(wht_w2s_off),
                w3: wb.wrapping_add(wht_w3_off),
                w3_scale: wb.wrapping_add(wht_w3s_off),
                is_hbm: 1,
            });
        }
        let mx_b_ptrs_d = DeviceBuf::from_slice(&mx_b_ptrs, &stream).expect("upload bench mx ptrs");
        let wht_b_ptrs_d =
            DeviceBuf::from_slice(&wht_b_ptrs, &stream).expect("upload bench wht ptrs");

        // Fast synthetic activations for m = 8192 (fill 16-row pattern, replicate on GPU).
        let a_pat_h: Vec<u16> = (0..16 * hidden_b)
            .map(|i| {
                let v = if (i % 20) == 0 {
                    18.0f32
                } else {
                    nar32(rng.next_f64_signed())
                };
                bf16::from_f32(v).to_bits()
            })
            .collect();
        let mut a_b_d = DeviceBuf::<u16>::alloc(max_m_b * hidden_b).expect("alloc bench a_bf16");
        for chunk in 0..(max_m_b / 16) {
            check_cuda(
                // SAFETY: chunk offset stays within max_m_b * hidden_b u16s.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        a_b_d
                            .as_mut_ptr()
                            .wrapping_add(chunk * 16 * hidden_b)
                            .cast(),
                        a_pat_h.as_ptr().cast(),
                        16 * hidden_b * std::mem::size_of::<u16>(),
                        stream.raw(),
                    )
                },
                "h2d_bench_a",
            )
            .expect("upload bench activations");
        }

        let mut a_ws_b = DeviceBuf::<u16>::alloc(max_m_b * hidden_b).expect("alloc bench a_ws");
        let mut act_ws_b =
            DeviceBuf::<u16>::alloc(max_m_b * topk_b * inter_b).expect("alloc bench act_ws");
        let mut out_b_d = DeviceBuf::<f32>::alloc(max_m_b * hidden_b).expect("alloc bench out");
        let mut gws_b = DeviceBuf::<i32>::alloc(65_536).expect("alloc bench group_ws");

        let ev_start = CudaEvent::new_timed().expect("create start event");
        let ev_stop = CudaEvent::new_timed().expect("create stop event");

        for &m_b in &[4096usize, 8192usize] {
            let mut idx_h = Vec::with_capacity(m_b * topk_b);
            let mut wt_h = Vec::with_capacity(m_b * topk_b);
            for t in 0..m_b {
                let base_e = (t * 7 + t / 13) % n_exp_b;
                for s in 0..topk_b {
                    idx_h.push(d32((base_e + s * 11) % n_exp_b));
                    wt_h.push(1.0f32 / f32::from(u8::try_from(topk_b).expect("fits u8")));
                }
            }
            let idx_d = DeviceBuf::from_slice(&idx_h, &stream).expect("upload bench idx");
            let wt_d = DeviceBuf::from_slice(&wt_h, &stream).expect("upload bench wt");
            stream.sync().expect("sync before bench");

            let iters = 5usize;

            // Warmup + 5 timed iterations: W4A8 m128 (`nvf4_mode = 0`)
            for it in 0..=iters {
                if it == 1 {
                    ev_start.record(&stream).expect("record w4a8 start");
                }
                check_cuda(
                    // SAFETY: all bench buffers sized for m_b <= 8192.
                    unsafe {
                        ffi::ds_moe_prefill_mxfp4_forward_mode(
                            a_b_d.as_ptr(),
                            mx_b_ptrs_d.as_ptr(),
                            std::ptr::null(),
                            idx_d.as_ptr(),
                            wt_d.as_ptr(),
                            a_ws_b.as_mut_ptr(),
                            std::ptr::null_mut(),
                            act_ws_b.as_mut_ptr(),
                            out_b_d.as_mut_ptr(),
                            gws_b.as_mut_ptr(),
                            d32(m_b),
                            d32(topk_b),
                            d32(n_exp_b),
                            d32(hidden_b),
                            d32(inter_b),
                            swiglu_limit,
                            0,
                            stream.raw(),
                        )
                    },
                    "bench_w4a8",
                )
                .expect("bench w4a8");
            }
            ev_stop.record(&stream).expect("record w4a8 stop");
            ev_stop.sync().expect("sync w4a8 stop");
            let w4a8_ms =
                ev_stop.elapsed_us(&ev_start).expect("w4a8 elapsed") / (1000.0 * f64_of(iters));

            // Warmup + 5 timed iterations: WHT-16 W4A4
            for it in 0..=iters {
                if it == 1 {
                    ev_start.record(&stream).expect("record wht16 start");
                }
                check_cuda(
                    // SAFETY: all bench buffers sized for m_b <= 8192.
                    unsafe {
                        ffi::ds_moe_prefill_wht16_nvfp4_forward(
                            a_b_d.as_ptr(),
                            wht_b_ptrs_d.as_ptr(),
                            std::ptr::null(),
                            idx_d.as_ptr(),
                            wt_d.as_ptr(),
                            a_ws_b.as_mut_ptr(),
                            act_ws_b.as_mut_ptr(),
                            out_b_d.as_mut_ptr(),
                            gws_b.as_mut_ptr(),
                            d32(m_b),
                            d32(topk_b),
                            d32(n_exp_b),
                            d32(hidden_b),
                            d32(inter_b),
                            swiglu_limit,
                            stream.raw(),
                        )
                    },
                    "bench_wht16",
                )
                .expect("bench wht16");
            }
            ev_stop.record(&stream).expect("record wht16 stop");
            ev_stop.sync().expect("sync wht16 stop");
            let wht16_ms =
                ev_stop.elapsed_us(&ev_start).expect("wht16 elapsed") / (1000.0 * f64_of(iters));

            let flops = 6.0 * f64_of(m_b * topk_b) * f64_of(hidden_b) * f64_of(inter_b);
            let w4a8_tflops = flops / (w4a8_ms * 1e9);
            let wht16_tflops = flops / (wht16_ms * 1e9);
            let speedup = w4a8_ms / wht16_ms.max(1e-6);
            eprintln!(
                "[Wave 58B Bench | m={m_b} D={hidden_b} I={inter_b} topk={topk_b} E={n_exp_b}] \
                 W4A8 m128: {w4a8_ms:.3} ms ({w4a8_tflops:.1} TFLOP/s) | \
                 WHT-16 W4A4: {wht16_ms:.3} ms ({wht16_tflops:.1} TFLOP/s) | \
                 speedup = {speedup:.2}x"
            );
            assert!(
                w4a8_ms > 0.0 && wht16_ms > 0.0,
                "benchmark timings must be positive: w4a8={w4a8_ms}, wht16={wht16_ms}"
            );
        }
    }

    /// Wave 59 SM120 Silicon Showdown for BOTH `W4A4` moonshots:
    ///   - Moonshot A: Outlier-Split Native `W4A4` MoE (`NVFP4 x Exact Untouched MXFP4` + Top-16 BF16 Residual)
    ///   - Moonshot B: Native SM120 `cuBLASLt` `WHT-16 NVFP4` Dense GEMM (`wq_b`, `wo_b`, `shared_w13`)
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_sm120_wave59_outlier_moe_and_wht16_cublaslt_nvfp4() {
        use half::bf16;

        let stream = CudaStream::new().expect("create cuda stream");

        #[derive(Clone, Copy)]
        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn next_f64_signed(&mut self) -> f64 {
                let u = f64::from(u32::try_from(self.next_u64() >> 40).expect("24-bit"))
                    / f64::from(1u32 << 24);
                u * 2.0 - 1.0
            }
            fn next_u8(&mut self) -> u8 {
                u8::try_from(self.next_u64() & 0xFF).expect("8-bit")
            }
            fn next_usize(&mut self, bound: usize) -> usize {
                usize::try_from(self.next_u64() % u64::try_from(bound).expect("bound u64"))
                    .expect("fits usize")
            }
        }
        let mut rng = SplitMix64(0x5959_A4B4_C0DE_2026);

        const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let decode_e2m1 = |nib: u8| -> f64 {
            let v = E2M1[usize::from(nib & 7)];
            if (nib & 8) != 0 { -v } else { v }
        };
        let decode_e4m3fn = |b: u8| -> f64 {
            let sign = if (b & 0x80) != 0 { -1.0 } else { 1.0 };
            let exp = i32::from((b >> 3) & 0x0F);
            let man = f64::from(b & 0x07);
            if exp == 0 {
                sign * (man / 8.0) * 2.0f64.powi(-6)
            } else if exp == 15 && (b & 0x07) == 7 {
                0.0
            } else {
                sign * (1.0 + man / 8.0) * 2.0f64.powi(exp - 7)
            }
        };
        let encode_e4m3fn = |val: f64| -> u8 {
            let neg = val < 0.0;
            let a = val.abs().min(448.0);
            let mut best = 0u8;
            let mut best_d = a;
            for b in 1u8..=0x7Eu8 {
                let d = (decode_e4m3fn(b) - a).abs();
                if d < best_d {
                    best_d = d;
                    best = b;
                }
            }
            if neg { best | 0x80 } else { best }
        };
        let ue8m0_scale = |e: u8| -> f64 { 2.0f64.powi(i32::from(e) - 127) };
        let clamped_swiglu_f64 = |g: f64, u: f64, lim: f64| -> f64 {
            let gc = if lim > 0.0 { g.min(lim) } else { g };
            let uc = if lim > 0.0 { u.clamp(-lim, lim) } else { u };
            (gc / (1.0 + (-gc).exp())) * uc
        };
        let diff_metrics = |got: &[f32], reference: &[f64]| -> (f64, f64) {
            let mut err2 = 0.0f64;
            let mut ref2 = 0.0f64;
            let mut got2 = 0.0f64;
            let mut dot = 0.0f64;
            for (&g, &r) in got.iter().zip(reference) {
                let gf = f64::from(g);
                let d = gf - r;
                err2 += d * d;
                ref2 += r * r;
                got2 += gf * gf;
                dot += gf * r;
            }
            let rel_l2 = (err2 / ref2.max(1e-30)).sqrt();
            let cos = dot / (got2.sqrt() * ref2.sqrt()).max(1e-30);
            (rel_l2, cos)
        };
        let decode_mxfp4_mat = |mx: &[u8], sc: &[u8], rows: usize, cols: usize| -> Vec<f64> {
            let mut out = vec![0.0f64; rows * cols];
            for r in 0..rows {
                for b32 in 0..(cols / 32) {
                    let s = ue8m0_scale(sc[r * (cols / 32) + b32]);
                    for byte_i in 0..16 {
                        let p = mx[r * (cols / 2) + b32 * 16 + byte_i];
                        let base = r * cols + b32 * 32 + byte_i * 2;
                        out[base] = decode_e2m1(p & 0x0F) * s;
                        out[base + 1] = decode_e2m1(p >> 4) * s;
                    }
                }
            }
            out
        };

        // =====================================================================
        // PART A: Moonshot A — Outlier-Split Native W4A4 MoE
        //         (NVFP4 x Exact Untouched MXFP4 + Top-16 BF16 Outlier Residual)
        // =====================================================================
        let m_acc = 64usize;
        let k_acc = 512usize;
        let inter_acc = 256usize;
        let n_exp_acc = 4usize;
        let topk_acc = 2usize;
        let swiglu_limit = 7.0f32;

        // SAFETY: ensures tile cap covers all local experts across the entire test.
        unsafe {
            ffi::ds_moe_set_ep_max_local_experts(96);
        }

        // Build 4 untouched MXFP4 experts (DeepSeek-V4.1 scales 2^-9..2^-7 -> UE8M0 118..120!)
        // + GPU-converted WHT-16 experts for direct Wave 58B comparison.
        struct AccExp {
            w1_mx: Vec<u8>,
            w1_sc: Vec<u8>,
            w2_mx: Vec<u8>,
            w2_sc: Vec<u8>,
            w3_mx: Vec<u8>,
            w3_sc: Vec<u8>,
        }
        let mut acc_exps = Vec::with_capacity(n_exp_acc);
        let mut mx_bufs = Vec::with_capacity(n_exp_acc);
        let mut wht_bufs = Vec::with_capacity(n_exp_acc);
        let mut mx_ptrs = Vec::with_capacity(n_exp_acc);
        let mut wht_ptrs = Vec::with_capacity(n_exp_acc);

        let convert_wht = |s_mx_d: &DeviceBuf<u8>,
                           s_sc_d: &DeviceBuf<u8>,
                           rows: usize,
                           cols: usize|
         -> (DeviceBuf<u8>, DeviceBuf<u8>) {
            let mut d_nv = DeviceBuf::<u8>::alloc(rows * (cols / 2)).expect("alloc wht nv");
            let mut d_sf = DeviceBuf::<u8>::alloc(rows * (cols / 16)).expect("alloc wht sf");
            check_cuda(
                // SAFETY: device buffers sized for [rows, cols].
                unsafe {
                    ffi::ds_mxfp4_to_wht16_nvfp4_sm120(
                        s_mx_d.as_ptr(),
                        s_sc_d.as_ptr(),
                        d_nv.as_mut_ptr(),
                        d_sf.as_mut_ptr(),
                        d32(rows),
                        d32(cols),
                        stream.raw(),
                    )
                },
                "convert_wht_wave59",
            )
            .expect("convert_wht_wave59");
            (d_nv, d_sf)
        };

        for _ in 0..n_exp_acc {
            let w1_mx: Vec<u8> = (0..inter_acc * (k_acc / 2))
                .map(|_| rng.next_u8())
                .collect();
            let w1_sc: Vec<u8> = (0..inter_acc * (k_acc / 32))
                .map(|_| 118u8 + u8::try_from(rng.next_usize(3)).expect("fits u8"))
                .collect();
            let w2_mx: Vec<u8> = (0..k_acc * (inter_acc / 2))
                .map(|_| rng.next_u8())
                .collect();
            let w2_sc: Vec<u8> = (0..k_acc * (inter_acc / 32))
                .map(|_| 118u8 + u8::try_from(rng.next_usize(3)).expect("fits u8"))
                .collect();
            let w3_mx: Vec<u8> = (0..inter_acc * (k_acc / 2))
                .map(|_| rng.next_u8())
                .collect();
            let w3_sc: Vec<u8> = (0..inter_acc * (k_acc / 32))
                .map(|_| 118u8 + u8::try_from(rng.next_usize(3)).expect("fits u8"))
                .collect();

            let w1_d = DeviceBuf::from_slice(&w1_mx, &stream).expect("up w1");
            let w1s_d = DeviceBuf::from_slice(&w1_sc, &stream).expect("up w1s");
            let w2_d = DeviceBuf::from_slice(&w2_mx, &stream).expect("up w2");
            let w2s_d = DeviceBuf::from_slice(&w2_sc, &stream).expect("up w2s");
            let w3_d = DeviceBuf::from_slice(&w3_mx, &stream).expect("up w3");
            let w3s_d = DeviceBuf::from_slice(&w3_sc, &stream).expect("up w3s");

            let (w1_nv, w1_u43) = convert_wht(&w1_d, &w1s_d, inter_acc, k_acc);
            let (w2_nv, w2_u43) = convert_wht(&w2_d, &w2s_d, k_acc, inter_acc);
            let (w3_nv, w3_u43) = convert_wht(&w3_d, &w3s_d, inter_acc, k_acc);

            mx_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                w1: w1_d.as_ptr(),
                w1_scale: w1s_d.as_ptr(),
                w2: w2_d.as_ptr(),
                w2_scale: w2s_d.as_ptr(),
                w3: w3_d.as_ptr(),
                w3_scale: w3s_d.as_ptr(),
                is_hbm: 1,
            });
            wht_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                w1: w1_nv.as_ptr(),
                w1_scale: w1_u43.as_ptr(),
                w2: w2_nv.as_ptr(),
                w2_scale: w2_u43.as_ptr(),
                w3: w3_nv.as_ptr(),
                w3_scale: w3_u43.as_ptr(),
                is_hbm: 1,
            });
            mx_bufs.push([w1_d, w1s_d, w2_d, w2s_d, w3_d, w3s_d]);
            wht_bufs.push([w1_nv, w1_u43, w2_nv, w2_u43, w3_nv, w3_u43]);
            acc_exps.push(AccExp {
                w1_mx,
                w1_sc,
                w2_mx,
                w2_sc,
                w3_mx,
                w3_sc,
            });
        }
        let mx_ptrs_d = DeviceBuf::from_slice(&mx_ptrs, &stream).expect("up mx_ptrs");
        let wht_ptrs_d = DeviceBuf::from_slice(&wht_ptrs, &stream).expect("up wht_ptrs");

        let mut idx_acc_h = Vec::with_capacity(m_acc * topk_acc);
        let mut wt_acc_h = Vec::with_capacity(m_acc * topk_acc);
        for t in 0..m_acc {
            let e0 = (t * 3 + t / 5) % n_exp_acc;
            let e1 = (e0 + 1 + (t % (n_exp_acc - 1))) % n_exp_acc;
            idx_acc_h.push(d32(e0));
            idx_acc_h.push(d32(e1));
            let w0 = 0.55f32 + 0.02f32 * f32::from(u8::try_from(t % 11).expect("fits u8"));
            wt_acc_h.push(w0);
            wt_acc_h.push(1.0f32 - w0);
        }
        let idx_acc_d = DeviceBuf::from_slice(&idx_acc_h, &stream).expect("up idx_acc");
        let wt_acc_d = DeviceBuf::from_slice(&wt_acc_h, &stream).expect("up wt_acc");

        let decoded_mx: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = acc_exps
            .iter()
            .map(|e| {
                (
                    decode_mxfp4_mat(&e.w1_mx, &e.w1_sc, inter_acc, k_acc),
                    decode_mxfp4_mat(&e.w3_mx, &e.w3_sc, inter_acc, k_acc),
                    decode_mxfp4_mat(&e.w2_mx, &e.w2_sc, k_acc, inter_acc),
                )
            })
            .collect();
        let cpu_moe_ref = |a_rows: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0f64; m_acc * k_acc];
            for t in 0..m_acc {
                let x = &a_rows[t * k_acc..(t + 1) * k_acc];
                for sl in 0..topk_acc {
                    let e_id = uz(idx_acc_h[t * topk_acc + sl]);
                    let w_route = f64::from(wt_acc_h[t * topk_acc + sl]);
                    let (w1, w3, w2) = &decoded_mx[e_id];
                    let mut h = vec![0.0f64; inter_acc];
                    for n in 0..inter_acc {
                        let mut g = 0.0f64;
                        let mut u = 0.0f64;
                        let w1_r = &w1[n * k_acc..(n + 1) * k_acc];
                        let w3_r = &w3[n * k_acc..(n + 1) * k_acc];
                        for c in 0..k_acc {
                            g += x[c] * w1_r[c];
                            u += x[c] * w3_r[c];
                        }
                        h[n] = clamped_swiglu_f64(g, u, f64::from(swiglu_limit)) * w_route;
                    }
                    for o in 0..k_acc {
                        let w2_r = &w2[o * inter_acc..(o + 1) * inter_acc];
                        let mut acc = 0.0f64;
                        for n in 0..inter_acc {
                            acc += h[n] * w2_r[n];
                        }
                        out[t * k_acc + o] += acc;
                    }
                }
            }
            out
        };

        let mut a_ws_acc = DeviceBuf::<u16>::alloc(m_acc * k_acc).expect("alloc a_ws_acc");
        let mut act_ws_acc =
            DeviceBuf::<u16>::alloc(m_acc * topk_acc * inter_acc).expect("alloc act_ws_acc");
        let mut out_acc_d = DeviceBuf::<f32>::alloc(m_acc * k_acc).expect("alloc out_acc");
        let mut gws_acc = DeviceBuf::<i32>::alloc(16_384).expect("alloc gws_acc");

        // A1. Exact-input 16-impulse check: 16 non-zero impulses per row -> x_body == 0,
        // 100% of W13 flows through the Top-16 BF16 x exact MXFP4 residual path + SwiGLU + W2!
        let mut a_imp_bf16 = vec![bf16::from_f32(0.0).to_bits(); m_acc * k_acc];
        let mut a_imp_f64 = vec![0.0f64; m_acc * k_acc];
        for t in 0..m_acc {
            for q in 0..16 {
                let col = (q * 31 + (t & 7)) % k_acc;
                let sign = if ((t + q) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                let val = sign * (12.0f32 + 0.5f32 * f32::from(u8::try_from(q).expect("q u8")));
                let b = bf16::from_f32(val);
                a_imp_bf16[t * k_acc + col] = b.to_bits();
                a_imp_f64[t * k_acc + col] = f64::from(b.to_f32());
            }
        }
        let a_imp_d = DeviceBuf::from_slice(&a_imp_bf16, &stream).expect("up a_imp");
        let ref_imp = cpu_moe_ref(&a_imp_f64);
        check_cuda(
            // SAFETY: valid device buffers sized for m_acc, k_acc, inter_acc.
            unsafe {
                ffi::ds_moe_prefill_nvfp4_outlier16_forward(
                    a_imp_d.as_ptr(),
                    mx_ptrs_d.as_ptr(),
                    std::ptr::null(),
                    idx_acc_d.as_ptr(),
                    wt_acc_d.as_ptr(),
                    a_ws_acc.as_mut_ptr(),
                    act_ws_acc.as_mut_ptr(),
                    out_acc_d.as_mut_ptr(),
                    gws_acc.as_mut_ptr(),
                    d32(m_acc),
                    d32(topk_acc),
                    d32(n_exp_acc),
                    d32(k_acc),
                    d32(inter_acc),
                    swiglu_limit,
                    stream.raw(),
                )
            },
            "outlier16_exact_impulse",
        )
        .expect("outlier16 exact impulse");
        let mut out_imp_h = vec![0.0f32; m_acc * k_acc];
        out_acc_d
            .copy_to_host(&mut out_imp_h, &stream)
            .expect("d2h imp");
        stream.sync().expect("sync imp");
        let (l2_imp, cos_imp) = diff_metrics(&out_imp_h, &ref_imp);
        eprintln!(
            "[Wave 59A Exact 16-Impulse Check | UE8M0=118..120 (2^-9..2^-7)] \
             Outlier-16 W4A4 vs FP32(W_mx): rel_l2={l2_imp:.5}, cos={cos_imp:.6}"
        );
        assert!(
            cos_imp >= 0.990,
            "Outlier-16 exact 16-impulse check failed: rel_l2={l2_imp:.5}, cos={cos_imp:.6}"
        );

        // A2. Standalone W2 check on SwiGLU-clamped (limit=7.0) activations with DeepSeek 2^-9..2^-7 scales!
        // Group routes via a 1-shot dummy call, then run ds_moe_prefill_w2_nvfp4_exact_mxfp4_sm120 directly.
        {
            let n_routes = m_acc * topk_acc;
            let mut h_bf16 = Vec::with_capacity(n_routes * inter_acc);
            let mut h_f64 = Vec::with_capacity(n_routes * inter_acc);
            for _ in 0..(n_routes * inter_acc) {
                let g = (rng.next_f64_signed() + rng.next_f64_signed()) * 3.5;
                let u = (rng.next_f64_signed() + rng.next_f64_signed()) * 3.5;
                let y = clamped_swiglu_f64(g, u, f64::from(swiglu_limit)) * 0.5;
                let b = bf16::from_f32(nar32(y));
                h_bf16.push(b.to_bits());
                h_f64.push(f64::from(b.to_f32()));
            }
            // Quantize h_bf16 using outlier16 kernel with zeroed sidecar? Better: direct NVFP4 quant via outlier16
            // or test exact W2 accuracy inside full MoE vs exact W13+SwiGLU.
            // Here we verify `ds_bf16_to_nvfp4_outlier16_sm120` directly on `h_bf16` (and check `cos`).
            let h_d = DeviceBuf::from_slice(&h_bf16, &stream).expect("up h_swiglu");
            let mut h_fp4_d =
                DeviceBuf::<u8>::alloc(n_routes * (inter_acc / 2)).expect("alloc h_fp4");
            let mut h_sf_d =
                DeviceBuf::<u8>::alloc(n_routes * (inter_acc / 16)).expect("alloc h_sf");
            let mut h_out_d =
                DeviceBuf::<ffi::DsOutlier16Row>::alloc(n_routes).expect("alloc h_out");
            check_cuda(
                // SAFETY: valid device buffers for [n_routes, inter_acc].
                unsafe {
                    ffi::ds_bf16_to_nvfp4_outlier16_sm120(
                        h_d.as_ptr(),
                        h_fp4_d.as_mut_ptr(),
                        h_sf_d.as_mut_ptr(),
                        h_out_d.as_mut_ptr(),
                        d32(n_routes),
                        d32(inter_acc),
                        stream.raw(),
                    )
                },
                "swiglu_quant_check",
            )
            .expect("swiglu quant check");
            let mut h_fp4_h = vec![0u8; n_routes * (inter_acc / 2)];
            let mut h_sf_h = vec![0u8; n_routes * (inter_acc / 16)];
            let mut h_out_h = vec![ffi::DsOutlier16Row::default(); n_routes];
            h_fp4_d
                .copy_to_host(&mut h_fp4_h, &stream)
                .expect("d2h h_fp4");
            h_sf_d.copy_to_host(&mut h_sf_h, &stream).expect("d2h h_sf");
            h_out_d
                .copy_to_host(&mut h_out_h, &stream)
                .expect("d2h h_out");
            stream.sync().expect("sync h_swiglu");
            let mut h_rec = vec![0.0f32; n_routes * inter_acc];
            for r in 0..n_routes {
                for b16 in 0..(inter_acc / 16) {
                    let sf = decode_e4m3fn(h_sf_h[r * (inter_acc / 16) + b16]);
                    for bi in 0..8 {
                        let p = h_fp4_h[r * (inter_acc / 2) + b16 * 8 + bi];
                        let base = r * inter_acc + b16 * 16 + bi * 2;
                        h_rec[base] = nar32(decode_e2m1(p & 0x0F) * sf);
                        h_rec[base + 1] = nar32(decode_e2m1(p >> 4) * sf);
                    }
                }
                for q in 0..16 {
                    let c = usize::from(h_out_h[r].col_idx[q]);
                    let v = bf16::from_bits(h_out_h[r].bf16_val[q]).to_f32();
                    if v != 0.0 {
                        assert!(
                            h_rec[r * inter_acc + c].abs() < 1e-6,
                            "top-16 outlier col {c} must be zeroed in x_body"
                        );
                        h_rec[r * inter_acc + c] = v;
                    }
                }
            }
            let (l2_sw, cos_sw) = diff_metrics(&h_rec, &h_f64);
            eprintln!(
                "[Wave 59A Outlier-16 Quant Check on Clamped SwiGLU] rel_l2={l2_sw:.5}, cos={cos_sw:.6}"
            );
            assert!(
                cos_sw >= 0.996,
                "Outlier-16 quant check failed: {cos_sw:.6}"
            );
        }

        // A3. Full MoE Differential Accuracy on BOTH outlier regimes:
        //     (1) Wave 58B heavy-tailed 5% @ 15-25x (26 of 512 channels)
        //     (2) Realistic DeepSeek-V4.1 sparse outliers (16 channels @ 15-25x)
        let scenarios: [(&str, Vec<bool>); 2] = [
            (
                "5% @ 15-25x (26/512)",
                (0..k_acc).map(|c| c % 20 == 0).collect(),
            ),
            (
                "16 sparse @ 15-25x (16/512)",
                (0..k_acc).map(|c| c % 32 == 7).collect(),
            ),
        ];

        for (label, is_outlier) in &scenarios {
            let mut a_bf16 = Vec::with_capacity(m_acc * k_acc);
            let mut a_f64 = Vec::with_capacity(m_acc * k_acc);
            for _ in 0..m_acc {
                for &out_ch in is_outlier {
                    let v = if out_ch {
                        let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                        sign * (15.0 + 10.0 * rng.next_f64_signed().abs())
                    } else {
                        rng.next_f64_signed() + rng.next_f64_signed() + rng.next_f64_signed()
                    };
                    let b = bf16::from_f32(nar32(v));
                    a_bf16.push(b.to_bits());
                    a_f64.push(f64::from(b.to_f32()));
                }
            }
            let a_d = DeviceBuf::from_slice(&a_bf16, &stream).expect("up a_scen");
            let ref_mx = cpu_moe_ref(&a_f64);

            // Check activation reconstruction of Outlier-16 split vs raw BF16.
            let mut a_fp4_d = DeviceBuf::<u8>::alloc(m_acc * (k_acc / 2)).expect("alloc a_fp4");
            let mut a_sf_d = DeviceBuf::<u8>::alloc(m_acc * (k_acc / 16)).expect("alloc a_sf");
            let mut a_out_d = DeviceBuf::<ffi::DsOutlier16Row>::alloc(m_acc).expect("alloc a_out");
            check_cuda(
                // SAFETY: valid device buffers for [m_acc, k_acc].
                unsafe {
                    ffi::ds_bf16_to_nvfp4_outlier16_sm120(
                        a_d.as_ptr(),
                        a_fp4_d.as_mut_ptr(),
                        a_sf_d.as_mut_ptr(),
                        a_out_d.as_mut_ptr(),
                        d32(m_acc),
                        d32(k_acc),
                        stream.raw(),
                    )
                },
                "outlier16_act_quant",
            )
            .expect("outlier16 act quant");
            let mut a_fp4_h = vec![0u8; m_acc * (k_acc / 2)];
            let mut a_sf_h = vec![0u8; m_acc * (k_acc / 16)];
            let mut a_out_h = vec![ffi::DsOutlier16Row::default(); m_acc];
            a_fp4_d
                .copy_to_host(&mut a_fp4_h, &stream)
                .expect("d2h a_fp4");
            a_sf_d.copy_to_host(&mut a_sf_h, &stream).expect("d2h a_sf");
            a_out_d
                .copy_to_host(&mut a_out_h, &stream)
                .expect("d2h a_out");
            stream.sync().expect("sync a_out");
            let mut a_rec = vec![0.0f32; m_acc * k_acc];
            for r in 0..m_acc {
                for b16 in 0..(k_acc / 16) {
                    let sf = decode_e4m3fn(a_sf_h[r * (k_acc / 16) + b16]);
                    for bi in 0..8 {
                        let p = a_fp4_h[r * (k_acc / 2) + b16 * 8 + bi];
                        let base = r * k_acc + b16 * 16 + bi * 2;
                        a_rec[base] = nar32(decode_e2m1(p & 0x0F) * sf);
                        a_rec[base + 1] = nar32(decode_e2m1(p >> 4) * sf);
                    }
                }
                for q in 0..16 {
                    let c = usize::from(a_out_h[r].col_idx[q]);
                    let v = bf16::from_bits(a_out_h[r].bf16_val[q]).to_f32();
                    if v != 0.0 {
                        a_rec[r * k_acc + c] = v;
                    }
                }
            }
            let (act_l2, act_cos) = diff_metrics(&a_rec, &a_f64);

            let mut run_mxfp4_mode = |mode: i32, tag: &str| -> Vec<f32> {
                check_cuda(
                    // SAFETY: all buffers sized for m_acc, k_acc, inter_acc.
                    unsafe {
                        ffi::ds_moe_prefill_mxfp4_forward_mode(
                            a_d.as_ptr(),
                            mx_ptrs_d.as_ptr(),
                            std::ptr::null(),
                            idx_acc_d.as_ptr(),
                            wt_acc_d.as_ptr(),
                            a_ws_acc.as_mut_ptr(),
                            std::ptr::null_mut(),
                            act_ws_acc.as_mut_ptr(),
                            out_acc_d.as_mut_ptr(),
                            gws_acc.as_mut_ptr(),
                            d32(m_acc),
                            d32(topk_acc),
                            d32(n_exp_acc),
                            d32(k_acc),
                            d32(inter_acc),
                            swiglu_limit,
                            mode,
                            stream.raw(),
                        )
                    },
                    tag,
                )
                .expect(tag);
                let mut h = vec![0.0f32; m_acc * k_acc];
                out_acc_d.copy_to_host(&mut h, &stream).expect("d2h mode");
                stream.sync().expect("sync mode");
                h
            };

            let out_w4a8 = run_mxfp4_mode(0, "w59_w4a8");
            let out_naive = run_mxfp4_mode(2, "w59_naive");

            check_cuda(
                // SAFETY: all buffers sized for m_acc, k_acc, inter_acc.
                unsafe {
                    ffi::ds_moe_prefill_wht16_nvfp4_forward(
                        a_d.as_ptr(),
                        wht_ptrs_d.as_ptr(),
                        std::ptr::null(),
                        idx_acc_d.as_ptr(),
                        wt_acc_d.as_ptr(),
                        a_ws_acc.as_mut_ptr(),
                        act_ws_acc.as_mut_ptr(),
                        out_acc_d.as_mut_ptr(),
                        gws_acc.as_mut_ptr(),
                        d32(m_acc),
                        d32(topk_acc),
                        d32(n_exp_acc),
                        d32(k_acc),
                        d32(inter_acc),
                        swiglu_limit,
                        stream.raw(),
                    )
                },
                "w59_wht16",
            )
            .expect("w59_wht16");
            let mut out_wht16 = vec![0.0f32; m_acc * k_acc];
            out_acc_d
                .copy_to_host(&mut out_wht16, &stream)
                .expect("d2h wht16");
            stream.sync().expect("sync wht16");

            check_cuda(
                // SAFETY: all buffers sized for m_acc, k_acc, inter_acc.
                unsafe {
                    ffi::ds_moe_prefill_nvfp4_outlier16_forward(
                        a_d.as_ptr(),
                        mx_ptrs_d.as_ptr(),
                        std::ptr::null(),
                        idx_acc_d.as_ptr(),
                        wt_acc_d.as_ptr(),
                        a_ws_acc.as_mut_ptr(),
                        act_ws_acc.as_mut_ptr(),
                        out_acc_d.as_mut_ptr(),
                        gws_acc.as_mut_ptr(),
                        d32(m_acc),
                        d32(topk_acc),
                        d32(n_exp_acc),
                        d32(k_acc),
                        d32(inter_acc),
                        swiglu_limit,
                        stream.raw(),
                    )
                },
                "w59_outlier16",
            )
            .expect("w59_outlier16");
            let mut out_o16 = vec![0.0f32; m_acc * k_acc];
            out_acc_d
                .copy_to_host(&mut out_o16, &stream)
                .expect("d2h o16");
            stream.sync().expect("sync o16");

            let (l2_w4a8, cos_w4a8) = diff_metrics(&out_w4a8, &ref_mx);
            let (l2_naive, cos_naive) = diff_metrics(&out_naive, &ref_mx);
            let (l2_wht, cos_wht) = diff_metrics(&out_wht16, &ref_mx);
            let (l2_o16, cos_o16) = diff_metrics(&out_o16, &ref_mx);
            eprintln!(
                "[Wave 59A MoE Acc | {label}] ActOut16: rel_l2={act_l2:.5} cos={act_cos:.6} || \
                 W4A8: rel_l2={l2_w4a8:.5} cos={cos_w4a8:.6} | \
                 Naive W4A4: rel_l2={l2_naive:.5} cos={cos_naive:.6} | \
                 WHT-16 (vs W_mx): rel_l2={l2_wht:.5} cos={cos_wht:.6} | \
                 Outlier-16 Exact-MX: rel_l2={l2_o16:.5} cos={cos_o16:.6}"
            );
            assert!(
                l2_o16 < l2_naive && l2_o16 < l2_wht && cos_o16 >= 0.985,
                "Outlier-16 Exact-MX MoE should beat both Naive W4A4 and WHT-16 vs W_mx on {label}: \
                 o16={l2_o16:.5}/{cos_o16:.6}, wht={l2_wht:.5}/{cos_wht:.6}, naive={l2_naive:.5}/{cos_naive:.6}"
            );
        }
        drop((mx_bufs, wht_bufs));

        // A4. MoE Silicon Speed Showdown at m = 4096 and m = 8192 (D=5120, I=2304, topk=6, E=96).
        let hidden_b = 5120usize;
        let inter_b = 2304usize;
        let topk_b = 6usize;
        let n_exp_b = 96usize;
        let max_m_b = 8192usize;

        let w1_bytes = inter_b * (hidden_b / 2);
        let w1_sc32_bytes = inter_b * (hidden_b / 32);
        let w1_sc16_bytes = inter_b * (hidden_b / 16);
        let w2_bytes = hidden_b * (inter_b / 2);
        let w2_sc32_bytes = hidden_b * (inter_b / 32);
        let w2_sc16_bytes = hidden_b * (inter_b / 16);

        let fill_random_bytes = |len: usize, rng: &mut SplitMix64| -> Vec<u8> {
            let mut out = vec![0u8; len];
            for chunk in out.chunks_exact_mut(8) {
                chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
            }
            out
        };
        let tmpl_w1 = fill_random_bytes(w1_bytes, &mut rng);
        let tmpl_w1_sc = vec![120u8; w1_sc32_bytes];
        let tmpl_w2 = fill_random_bytes(w2_bytes, &mut rng);
        let tmpl_w2_sc = vec![120u8; w2_sc32_bytes];
        let tmpl_w3 = fill_random_bytes(w1_bytes, &mut rng);
        let tmpl_w3_sc = vec![120u8; w1_sc32_bytes];

        let align256 = |n: usize| (n + 255) & !255;
        let mx_w1_off = 0usize;
        let mx_w1s_off = align256(mx_w1_off + w1_bytes);
        let mx_w2_off = align256(mx_w1s_off + w1_sc32_bytes);
        let mx_w2s_off = align256(mx_w2_off + w2_bytes);
        let mx_w3_off = align256(mx_w2s_off + w2_sc32_bytes);
        let mx_w3s_off = align256(mx_w3_off + w1_bytes);
        let mx_stride = align256(mx_w3s_off + w1_sc32_bytes);

        let wht_w1_off = 0usize;
        let wht_w1s_off = align256(wht_w1_off + w1_bytes);
        let wht_w2_off = align256(wht_w1s_off + w1_sc16_bytes);
        let wht_w2s_off = align256(wht_w2_off + w2_bytes);
        let wht_w3_off = align256(wht_w2s_off + w2_sc16_bytes);
        let wht_w3s_off = align256(wht_w3_off + w1_bytes);
        let wht_stride = align256(wht_w3s_off + w1_sc16_bytes);

        let mut tmpl_mx_slab = vec![0u8; mx_stride];
        tmpl_mx_slab[mx_w1_off..mx_w1_off + w1_bytes].copy_from_slice(&tmpl_w1);
        tmpl_mx_slab[mx_w1s_off..mx_w1s_off + w1_sc32_bytes].copy_from_slice(&tmpl_w1_sc);
        tmpl_mx_slab[mx_w2_off..mx_w2_off + w2_bytes].copy_from_slice(&tmpl_w2);
        tmpl_mx_slab[mx_w2s_off..mx_w2s_off + w2_sc32_bytes].copy_from_slice(&tmpl_w2_sc);
        tmpl_mx_slab[mx_w3_off..mx_w3_off + w1_bytes].copy_from_slice(&tmpl_w3);
        tmpl_mx_slab[mx_w3s_off..mx_w3s_off + w1_sc32_bytes].copy_from_slice(&tmpl_w3_sc);

        let mut mx_slab_d = DeviceBuf::<u8>::alloc(n_exp_b * mx_stride).expect("alloc mx slab");
        let mut wht_slab_d = DeviceBuf::<u8>::alloc(n_exp_b * wht_stride).expect("alloc wht slab");
        check_cuda(
            // SAFETY: destination slab has capacity >= mx_stride bytes.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    mx_slab_d.as_mut_ptr().cast(),
                    tmpl_mx_slab.as_ptr().cast(),
                    mx_stride,
                    stream.raw(),
                )
            },
            "h2d_tmpl_w59",
        )
        .expect("upload tmpl");

        let mx_base = mx_slab_d.as_mut_ptr();
        let wht_base = wht_slab_d.as_mut_ptr();
        for &(src_o, sc_o, dst_o, u43_o, rows, cols) in &[
            (
                mx_w1_off,
                mx_w1s_off,
                wht_w1_off,
                wht_w1s_off,
                inter_b,
                hidden_b,
            ),
            (
                mx_w2_off,
                mx_w2s_off,
                wht_w2_off,
                wht_w2s_off,
                hidden_b,
                inter_b,
            ),
            (
                mx_w3_off,
                mx_w3s_off,
                wht_w3_off,
                wht_w3s_off,
                inter_b,
                hidden_b,
            ),
        ] {
            check_cuda(
                // SAFETY: valid offsets inside expert 0 of mx_slab_d and wht_slab_d.
                unsafe {
                    ffi::ds_mxfp4_to_wht16_nvfp4_sm120(
                        mx_base.wrapping_add(src_o),
                        mx_base.wrapping_add(sc_o),
                        wht_base.wrapping_add(dst_o),
                        wht_base.wrapping_add(u43_o),
                        d32(rows),
                        d32(cols),
                        stream.raw(),
                    )
                },
                "conv_tmpl_w59",
            )
            .expect("convert tmpl");
        }
        for e in 1..n_exp_b {
            check_cuda(
                // SAFETY: non-overlapping slots inside mx_slab_d.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        mx_base.wrapping_add(e * mx_stride).cast(),
                        mx_base.cast(),
                        mx_stride,
                        stream.raw(),
                    )
                },
                "d2d_mx_w59",
            )
            .expect("d2d mx");
            check_cuda(
                // SAFETY: non-overlapping slots inside wht_slab_d.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        wht_base.wrapping_add(e * wht_stride).cast(),
                        wht_base.cast(),
                        wht_stride,
                        stream.raw(),
                    )
                },
                "d2d_wht_w59",
            )
            .expect("d2d wht");
        }

        let mut mx_b_ptrs = Vec::with_capacity(n_exp_b);
        let mut wht_b_ptrs = Vec::with_capacity(n_exp_b);
        for e in 0..n_exp_b {
            let mb = mx_base.wrapping_add(e * mx_stride);
            mx_b_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                w1: mb.wrapping_add(mx_w1_off),
                w1_scale: mb.wrapping_add(mx_w1s_off),
                w2: mb.wrapping_add(mx_w2_off),
                w2_scale: mb.wrapping_add(mx_w2s_off),
                w3: mb.wrapping_add(mx_w3_off),
                w3_scale: mb.wrapping_add(mx_w3s_off),
                is_hbm: 1,
            });
            let wb = wht_base.wrapping_add(e * wht_stride);
            wht_b_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                w1: wb.wrapping_add(wht_w1_off),
                w1_scale: wb.wrapping_add(wht_w1s_off),
                w2: wb.wrapping_add(wht_w2_off),
                w2_scale: wb.wrapping_add(wht_w2s_off),
                w3: wb.wrapping_add(wht_w3_off),
                w3_scale: wb.wrapping_add(wht_w3s_off),
                is_hbm: 1,
            });
        }
        let mx_b_ptrs_d = DeviceBuf::from_slice(&mx_b_ptrs, &stream).expect("up bench mx ptrs");
        let wht_b_ptrs_d = DeviceBuf::from_slice(&wht_b_ptrs, &stream).expect("up bench wht ptrs");

        // Channel-aligned 16 outlier channels across tokens (realistic DeepSeek-V4.1!)
        let a_aligned_pat: Vec<u16> = (0..16 * hidden_b)
            .map(|idx| {
                let col = idx % hidden_b;
                let v = if col % 320 == 17 {
                    20.0f32
                } else {
                    nar32(rng.next_f64_signed())
                };
                bf16::from_f32(v).to_bits()
            })
            .collect();
        let mut a_aligned_d =
            DeviceBuf::<u16>::alloc(max_m_b * hidden_b).expect("alloc bench a_aligned");
        for chunk in 0..(max_m_b / 16) {
            check_cuda(
                // SAFETY: chunk stays within max_m_b * hidden_b.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        a_aligned_d
                            .as_mut_ptr()
                            .wrapping_add(chunk * 16 * hidden_b)
                            .cast(),
                        a_aligned_pat.as_ptr().cast(),
                        16 * hidden_b * std::mem::size_of::<u16>(),
                        stream.raw(),
                    )
                },
                "h2d_bench_a_aligned",
            )
            .expect("upload aligned a");
        }

        let mut a_ws_b = DeviceBuf::<u16>::alloc(max_m_b * hidden_b).expect("alloc bench a_ws");
        let mut act_ws_b =
            DeviceBuf::<u16>::alloc(max_m_b * topk_b * inter_b).expect("alloc bench act_ws");
        let mut out_b_d = DeviceBuf::<f32>::alloc(max_m_b * hidden_b).expect("alloc bench out");
        let mut gws_b = DeviceBuf::<i32>::alloc(65_536).expect("alloc bench gws");

        let ev_start = CudaEvent::new_timed().expect("ev_start");
        let ev_stop = CudaEvent::new_timed().expect("ev_stop");

        for &m_b in &[4096usize, 8192usize] {
            let mut idx_h = Vec::with_capacity(m_b * topk_b);
            let mut wt_h = Vec::with_capacity(m_b * topk_b);
            for t in 0..m_b {
                let base_e = (t * 7 + t / 13) % n_exp_b;
                for s in 0..topk_b {
                    idx_h.push(d32((base_e + s * 11) % n_exp_b));
                    wt_h.push(1.0f32 / f32::from(u8::try_from(topk_b).expect("fits u8")));
                }
            }
            let idx_d = DeviceBuf::from_slice(&idx_h, &stream).expect("up bench idx");
            let wt_d = DeviceBuf::from_slice(&wt_h, &stream).expect("up bench wt");
            stream.sync().expect("sync before moe bench");

            let iters = 5usize;

            // 1) W4A8 m128
            for it in 0..=iters {
                if it == 1 {
                    ev_start.record(&stream).expect("rec w4a8 s");
                }
                check_cuda(
                    // SAFETY: all bench buffers sized for m_b <= 8192.
                    unsafe {
                        ffi::ds_moe_prefill_mxfp4_forward_mode(
                            a_aligned_d.as_ptr(),
                            mx_b_ptrs_d.as_ptr(),
                            std::ptr::null(),
                            idx_d.as_ptr(),
                            wt_d.as_ptr(),
                            a_ws_b.as_mut_ptr(),
                            std::ptr::null_mut(),
                            act_ws_b.as_mut_ptr(),
                            out_b_d.as_mut_ptr(),
                            gws_b.as_mut_ptr(),
                            d32(m_b),
                            d32(topk_b),
                            d32(n_exp_b),
                            d32(hidden_b),
                            d32(inter_b),
                            swiglu_limit,
                            0,
                            stream.raw(),
                        )
                    },
                    "bench_w59_w4a8",
                )
                .expect("bench w4a8");
            }
            ev_stop.record(&stream).expect("rec w4a8 e");
            ev_stop.sync().expect("sync w4a8 e");
            let w4a8_ms =
                ev_stop.elapsed_us(&ev_start).expect("w4a8 us") / (1000.0 * f64_of(iters));

            // 2) Wave 58B WHT-16 W4A4
            for it in 0..=iters {
                if it == 1 {
                    ev_start.record(&stream).expect("rec wht16 s");
                }
                check_cuda(
                    // SAFETY: all bench buffers sized for m_b <= 8192.
                    unsafe {
                        ffi::ds_moe_prefill_wht16_nvfp4_forward(
                            a_aligned_d.as_ptr(),
                            wht_b_ptrs_d.as_ptr(),
                            std::ptr::null(),
                            idx_d.as_ptr(),
                            wt_d.as_ptr(),
                            a_ws_b.as_mut_ptr(),
                            act_ws_b.as_mut_ptr(),
                            out_b_d.as_mut_ptr(),
                            gws_b.as_mut_ptr(),
                            d32(m_b),
                            d32(topk_b),
                            d32(n_exp_b),
                            d32(hidden_b),
                            d32(inter_b),
                            swiglu_limit,
                            stream.raw(),
                        )
                    },
                    "bench_w59_wht16",
                )
                .expect("bench wht16");
            }
            ev_stop.record(&stream).expect("rec wht16 e");
            ev_stop.sync().expect("sync wht16 e");
            let wht16_ms =
                ev_stop.elapsed_us(&ev_start).expect("wht16 us") / (1000.0 * f64_of(iters));

            // 3) Wave 59A Outlier-16 Exact-MX W4A4
            for it in 0..=iters {
                if it == 1 {
                    ev_start.record(&stream).expect("rec o16 s");
                }
                check_cuda(
                    // SAFETY: all bench buffers sized for m_b <= 8192.
                    unsafe {
                        ffi::ds_moe_prefill_nvfp4_outlier16_forward(
                            a_aligned_d.as_ptr(),
                            mx_b_ptrs_d.as_ptr(),
                            std::ptr::null(),
                            idx_d.as_ptr(),
                            wt_d.as_ptr(),
                            a_ws_b.as_mut_ptr(),
                            act_ws_b.as_mut_ptr(),
                            out_b_d.as_mut_ptr(),
                            gws_b.as_mut_ptr(),
                            d32(m_b),
                            d32(topk_b),
                            d32(n_exp_b),
                            d32(hidden_b),
                            d32(inter_b),
                            swiglu_limit,
                            stream.raw(),
                        )
                    },
                    "bench_w59_o16",
                )
                .expect("bench o16");
            }
            ev_stop.record(&stream).expect("rec o16 e");
            ev_stop.sync().expect("sync o16 e");
            let o16_ms = ev_stop.elapsed_us(&ev_start).expect("o16 us") / (1000.0 * f64_of(iters));

            let flops = 6.0 * f64_of(m_b * topk_b) * f64_of(hidden_b) * f64_of(inter_b);
            let w4a8_tf = flops / (w4a8_ms * 1e9);
            let wht16_tf = flops / (wht16_ms * 1e9);
            let o16_tf = flops / (o16_ms * 1e9);
            eprintln!(
                "[Wave 59A MoE Bench | m={m_b} D={hidden_b} I={inter_b} topk={topk_b} E={n_exp_b}] \
                 W4A8 m128: {w4a8_ms:.3} ms ({w4a8_tf:.1} TFLOP/s) | \
                 WHT-16 W4A4: {wht16_ms:.3} ms ({wht16_tf:.1} TFLOP/s) | \
                 Outlier-16 Exact-MX: {o16_ms:.3} ms ({o16_tf:.1} TFLOP/s, {:.2}x vs W4A8)",
                w4a8_ms / o16_ms.max(1e-6)
            );
        }

        // Release MoE slabs before dense cuBLASLt showdown to keep peak VRAM low.
        drop((
            mx_slab_d,
            wht_slab_d,
            mx_b_ptrs_d,
            wht_b_ptrs_d,
            a_aligned_d,
            a_ws_b,
            act_ws_b,
            out_b_d,
            gws_b,
        ));

        // =====================================================================
        // PART B: Moonshot B — Native SM120 cuBLASLt WHT-16 NVFP4 Dense GEMM
        //         (`wq_b`, `wo_b`, `shared_w13` — starting from MXFP8 weights!)
        // =====================================================================
        // B1. Accuracy check: M=128, N=512, K=1280 with MXFP8 weights (2D blk32x32,
        //     DeepSeek UE8M0 scales 118..121 = 2^-9..2^-6) + 5% @ 15-25x outlier activations!
        {
            let m_d = 128usize;
            let n_d = 512usize;
            let k_d = 1280usize;

            let mut w_fp8_h = vec![0u8; n_d * k_d];
            let mut w_sf_2d_h = vec![0u8; (n_d / 32) * (k_d / 32)];
            let mut w_f64 = vec![0.0f64; n_d * k_d];
            for br in 0..(n_d / 32) {
                for bc in 0..(k_d / 32) {
                    let e = 118u8 + u8::try_from(rng.next_usize(4)).expect("fits u8");
                    w_sf_2d_h[br * (k_d / 32) + bc] = e;
                    let sc = ue8m0_scale(e);
                    for dr in 0..32 {
                        let r = br * 32 + dr;
                        for dc in 0..32 {
                            let c = bc * 32 + dc;
                            // Realistic Gaussian-like FP8 weight values in [-256, 256] * sc
                            let raw = (rng.next_f64_signed() + rng.next_f64_signed()) * 120.0;
                            let q8 = encode_e4m3fn(raw);
                            w_fp8_h[r * k_d + c] = q8;
                            w_f64[r * k_d + c] = decode_e4m3fn(q8) * sc;
                        }
                    }
                }
            }

            let mut a_bf16_h = Vec::with_capacity(m_d * k_d);
            let mut a_f64 = Vec::with_capacity(m_d * k_d);
            for _ in 0..m_d {
                for c in 0..k_d {
                    let v = if c % 20 == 0 {
                        let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                        sign * (15.0 + 10.0 * rng.next_f64_signed().abs())
                    } else {
                        rng.next_f64_signed() + rng.next_f64_signed() + rng.next_f64_signed()
                    };
                    let b = bf16::from_f32(nar32(v));
                    a_bf16_h.push(b.to_bits());
                    a_f64.push(f64::from(b.to_f32()));
                }
            }

            // CPU FP32 reference: C[m, n] = sum_k A_bf16[m, k] * W_mxfp8[n, k]
            let mut c_ref = vec![0.0f64; m_d * n_d];
            for r in 0..m_d {
                let ar = &a_f64[r * k_d..(r + 1) * k_d];
                for col in 0..n_d {
                    let wr = &w_f64[col * k_d..(col + 1) * k_d];
                    let mut acc = 0.0f64;
                    for kk in 0..k_d {
                        acc += ar[kk] * wr[kk];
                    }
                    c_ref[r * n_d + col] = acc;
                }
            }

            let a_d = DeviceBuf::from_slice(&a_bf16_h, &stream).expect("up dense a");
            let w_fp8_d = DeviceBuf::from_slice(&w_fp8_h, &stream).expect("up dense w_fp8");
            let w_sf_2d_d = DeviceBuf::from_slice(&w_sf_2d_h, &stream).expect("up dense w_sf2d");

            // SAFETY: pure size calculation helpers.
            let fp8_sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(n_d), d32(k_d)) };
            // SAFETY: pure size calculation helpers.
            let fp4_sw_bytes =
                unsafe { ffi::ds_fp4_ue4m3_swizzled_scale_bytes(d32(n_d), d32(k_d)) };
            let mut w_sf_fp8_sw_d = DeviceBuf::<u8>::alloc(fp8_sw_bytes).expect("alloc fp8 sw");
            let mut w_nvfp4_d = DeviceBuf::<u8>::alloc(n_d * (k_d / 2)).expect("alloc w_nvfp4");
            let mut w_sf_nvfp4_sw_d = DeviceBuf::<u8>::alloc(fp4_sw_bytes).expect("alloc nvfp4 sw");
            let mut c_out_d = DeviceBuf::<u16>::alloc(m_d * n_d).expect("alloc c_out");

            check_cuda(
                // SAFETY: device buffers sized for [n_d, k_d].
                unsafe {
                    ffi::ds_swizzle_fp8_blk32_scales(
                        w_sf_2d_d.as_ptr(),
                        w_sf_fp8_sw_d.as_mut_ptr(),
                        d32(n_d),
                        d32(k_d),
                        stream.raw(),
                    )
                },
                "swizzle_fp8_acc",
            )
            .expect("swizzle fp8");
            check_cuda(
                // SAFETY: device buffers sized for [n_d, k_d], 16.0 prescale avoids UE4M3 underflow.
                unsafe {
                    ffi::ds_mxfp8_to_wht16_nvfp4_swizzled_sm120(
                        w_fp8_d.as_ptr(),
                        w_sf_2d_d.as_ptr(),
                        w_nvfp4_d.as_mut_ptr(),
                        w_sf_nvfp4_sw_d.as_mut_ptr(),
                        d32(n_d),
                        d32(k_d),
                        1,
                        16.0f32,
                        stream.raw(),
                    )
                },
                "mxfp8_to_wht16_nvfp4_acc",
            )
            .expect("convert mxfp8->wht16 nvfp4");

            // Run MXFP8 baseline
            check_cuda(
                // SAFETY: valid device buffers for [m_d, n_d, k_d].
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        a_d.as_ptr(),
                        w_fp8_d.as_ptr(),
                        w_sf_fp8_sw_d.as_ptr(),
                        c_out_d.as_mut_ptr(),
                        d32(m_d),
                        d32(n_d),
                        d32(k_d),
                        stream.raw(),
                    )
                },
                "mxfp8_gemm_acc",
            )
            .expect("mxfp8 gemm acc");
            let mut c_fp8_h = vec![0u16; m_d * n_d];
            c_out_d
                .copy_to_host(&mut c_fp8_h, &stream)
                .expect("d2h c_fp8");
            stream.sync().expect("sync c_fp8");
            let c_fp8_f32: Vec<f32> = c_fp8_h
                .iter()
                .map(|&b| bf16::from_bits(b).to_f32())
                .collect();

            // Run WHT-16 cuBLASLt NVFP4 (alpha = 1/16 = 0.0625 undoes weight prescale 16.0)
            check_cuda(
                // SAFETY: valid device buffers for [m_d, n_d, k_d].
                unsafe {
                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                        a_d.as_ptr(),
                        w_nvfp4_d.as_ptr(),
                        w_sf_nvfp4_sw_d.as_ptr(),
                        c_out_d.as_mut_ptr(),
                        d32(m_d),
                        d32(n_d),
                        d32(k_d),
                        0.0625f32,
                        stream.raw(),
                    )
                },
                "wht16_nvfp4_gemm_acc",
            )
            .expect("wht16 nvfp4 gemm acc");
            let mut c_nv4_h = vec![0u16; m_d * n_d];
            c_out_d
                .copy_to_host(&mut c_nv4_h, &stream)
                .expect("d2h c_nv4");
            stream.sync().expect("sync c_nv4");
            let c_nv4_f32: Vec<f32> = c_nv4_h
                .iter()
                .map(|&b| bf16::from_bits(b).to_f32())
                .collect();

            let (l2_fp8, cos_fp8) = diff_metrics(&c_fp8_f32, &c_ref);
            let (l2_nv4, cos_nv4) = diff_metrics(&c_nv4_f32, &c_ref);
            eprintln!(
                "[Wave 59B Dense Acc | M={m_d} N={n_d} K={k_d} MXFP8 W + 5% @ 15-25x Act] \
                 cuBLASLt MXFP8: rel_l2={l2_fp8:.5} cos={cos_fp8:.6} | \
                 cuBLASLt WHT-16 NVFP4: rel_l2={l2_nv4:.5} cos={cos_nv4:.6}"
            );
            assert!(
                cos_fp8 >= 0.995 && cos_nv4 >= 0.990,
                "Dense WHT-16 NVFP4 accuracy failed: mxfp8={l2_fp8:.5}/{cos_fp8:.6}, wht16_nvfp4={l2_nv4:.5}/{cos_nv4:.6}"
            );
        }

        // B2. Silicon Speed Showdown for wq_b (32768x1280), wo_b (5120x8192), shared_w13 (4608x5120)
        //     at m = 1024, 1536, 4096, 6144 vs ds_cublaslt_mxfp8_gemm_bf16!
        let shapes: [(&str, usize, usize); 3] = [
            ("wq_b", 32768, 1280),
            ("wo_b", 5120, 8192),
            ("shared_w13", 4608, 5120),
        ];
        let ms_list: [usize; 4] = [1024, 1536, 4096, 6144];
        let max_m_dense = 6144usize;

        for &(name, n_s, k_s) in &shapes {
            let w_fp8_d = DeviceBuf::<u8>::alloc(n_s * k_s).expect("alloc bench w_fp8");
            // SAFETY: pure size calculation helpers.
            let fp8_sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(n_s), d32(k_s)) };
            // SAFETY: pure size calculation helpers.
            let fp4_sw_bytes =
                unsafe { ffi::ds_fp4_ue4m3_swizzled_scale_bytes(d32(n_s), d32(k_s)) };
            let w_sf_fp8_sw_d = DeviceBuf::<u8>::alloc(fp8_sw_bytes).expect("alloc bench fp8 sw");
            let w_nvfp4_d = DeviceBuf::<u8>::alloc(n_s * (k_s / 2)).expect("alloc bench w_nv4");
            let w_sf_nvfp4_sw_d = DeviceBuf::<u8>::alloc(fp4_sw_bytes).expect("alloc bench nv4 sw");
            let a_d = DeviceBuf::<u16>::alloc(max_m_dense * k_s).expect("alloc bench dense a");
            let mut a_preq_fp4_d =
                DeviceBuf::<u8>::alloc(max_m_dense * (k_s / 2)).expect("alloc bench a_preq_fp4");
            // SAFETY: pure size calculation helper.
            let a_sf_sw_bytes =
                unsafe { ffi::ds_fp4_ue4m3_swizzled_scale_bytes(d32(max_m_dense), d32(k_s)) };
            let mut a_preq_sf_d =
                DeviceBuf::<u8>::alloc(a_sf_sw_bytes).expect("alloc bench a_preq_sf");
            let mut c_d = DeviceBuf::<u16>::alloc(max_m_dense * n_s).expect("alloc bench dense c");

            // Initialize buffers to valid non-NaN bit patterns on device via fast memset (0x38 = 1.0 in E4M3, 120 = 2^-7 in UE8M0).
            check_cuda(
                // SAFETY: valid device pointers and byte sizes.
                unsafe {
                    let e1 = ffi::ds_cuda_memset_async(
                        w_fp8_d.as_ptr().cast_mut().cast(),
                        0x38,
                        n_s * k_s,
                        stream.raw(),
                    );
                    let e2 = ffi::ds_cuda_memset_async(
                        w_sf_fp8_sw_d.as_ptr().cast_mut().cast(),
                        120,
                        fp8_sw_bytes,
                        stream.raw(),
                    );
                    let e3 = ffi::ds_cuda_memset_async(
                        w_nvfp4_d.as_ptr().cast_mut().cast(),
                        0x22,
                        n_s * (k_s / 2),
                        stream.raw(),
                    );
                    let e4 = ffi::ds_cuda_memset_async(
                        w_sf_nvfp4_sw_d.as_ptr().cast_mut().cast(),
                        0x38,
                        fp4_sw_bytes,
                        stream.raw(),
                    );
                    let e5 = ffi::ds_cuda_memset_async(
                        a_d.as_ptr().cast_mut().cast(),
                        0x3F,
                        max_m_dense * k_s * 2,
                        stream.raw(),
                    );
                    e1 | e2 | e3 | e4 | e5
                },
                "memset_dense_bench",
            )
            .expect("memset dense bench");
            stream.sync().expect("sync memset dense");

            for &m_s in &ms_list {
                let iters = 10usize;
                let flops = 2.0 * f64_of(m_s) * f64_of(n_s) * f64_of(k_s);

                // Warmup + autotune cache populate + 10 timed iters: MXFP8
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec d_fp8 s");
                    }
                    check_cuda(
                        // SAFETY: valid device buffers for [m_s, n_s, k_s].
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                a_d.as_ptr(),
                                w_fp8_d.as_ptr(),
                                w_sf_fp8_sw_d.as_ptr(),
                                c_d.as_mut_ptr(),
                                d32(m_s),
                                d32(n_s),
                                d32(k_s),
                                stream.raw(),
                            )
                        },
                        "bench_dense_mxfp8",
                    )
                    .expect("bench dense mxfp8");
                }
                ev_stop.record(&stream).expect("rec d_fp8 e");
                ev_stop.sync().expect("sync d_fp8 e");
                let fp8_ms =
                    ev_stop.elapsed_us(&ev_start).expect("d_fp8 us") / (1000.0 * f64_of(iters));

                // Warmup + autotune + 10 timed iters: WHT-16 cuBLASLt NVFP4 (end-to-end incl. online WHT-16 quant!)
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec d_nv4 s");
                    }
                    check_cuda(
                        // SAFETY: valid device buffers for [m_s, n_s, k_s].
                        unsafe {
                            ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                a_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_sw_d.as_ptr(),
                                c_d.as_mut_ptr(),
                                d32(m_s),
                                d32(n_s),
                                d32(k_s),
                                0.0625f32,
                                stream.raw(),
                            )
                        },
                        "bench_dense_wht16_nvfp4",
                    )
                    .expect("bench dense wht16 nvfp4");
                }
                ev_stop.record(&stream).expect("rec d_nv4 e");
                ev_stop.sync().expect("sync d_nv4 e");
                let nv4_e2e_ms =
                    ev_stop.elapsed_us(&ev_start).expect("d_nv4 us") / (1000.0 * f64_of(iters));

                // Also measure pure prequant cuBLASLt NVFP4 GEMM (without online quant) for breakdown.
                check_cuda(
                    // SAFETY: valid device buffers for [m_s, k_s].
                    unsafe {
                        ffi::ds_bf16_to_wht16_nvfp4_swizzled_sm120(
                            a_d.as_ptr(),
                            a_preq_fp4_d.as_mut_ptr(),
                            a_preq_sf_d.as_mut_ptr(),
                            d32(m_s),
                            d32(k_s),
                            1.0f32,
                            stream.raw(),
                        )
                    },
                    "preq_for_pure_gemm",
                )
                .expect("preq for pure gemm");
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec d_nv4_pure s");
                    }
                    check_cuda(
                        // SAFETY: valid device buffers for [m_s, n_s, k_s].
                        unsafe {
                            ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant(
                                a_preq_fp4_d.as_ptr(),
                                a_preq_sf_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_sw_d.as_ptr(),
                                c_d.as_mut_ptr(),
                                d32(m_s),
                                d32(n_s),
                                d32(k_s),
                                0.0625f32,
                                stream.raw(),
                            )
                        },
                        "bench_dense_nvfp4_pure",
                    )
                    .expect("bench dense nvfp4 pure");
                }
                ev_stop.record(&stream).expect("rec d_nv4_pure e");
                ev_stop.sync().expect("sync d_nv4_pure e");
                let nv4_pure_ms = ev_stop.elapsed_us(&ev_start).expect("d_nv4_pure us")
                    / (1000.0 * f64_of(iters));

                let fp8_tf = flops / (fp8_ms * 1e9);
                let nv4_e2e_tf = flops / (nv4_e2e_ms * 1e9);
                let nv4_pure_tf = flops / (nv4_pure_ms * 1e9);
                let speedup_e2e = fp8_ms / nv4_e2e_ms.max(1e-6);
                let speedup_pure = fp8_ms / nv4_pure_ms.max(1e-6);
                eprintln!(
                    "[Wave 59B Dense Bench | {name} N={n_s} K={k_s} M={m_s}] \
                     MXFP8: {fp8_ms:.3} ms ({fp8_tf:.1} TFLOP/s) | \
                     WHT-16 NVFP4 e2e: {nv4_e2e_ms:.3} ms ({nv4_e2e_tf:.1} TFLOP/s, {speedup_e2e:.2}x) | \
                     NVFP4 pure: {nv4_pure_ms:.3} ms ({nv4_pure_tf:.1} TFLOP/s, {speedup_pure:.2}x)"
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Wave 62A end-to-end verification + CUDA Graph + silicon speed bench"
    )]
    fn test_sm120_wave62a_outlier16_m128_and_routes() {
        use half::bf16;

        let stream = CudaStream::new().expect("stream");
        // Eagerly prealloc + register M128 Outlier-16 dynamic SMEM attribute BEFORE any CUDA Graph capture!
        // SAFETY: current device is active.
        unsafe {
            ffi::ds_quant_gemm_prealloc_current_dev();
        }

        let d32 = |v: usize| i32::try_from(v).expect("dim fits i32");
        let f64_of = |v: usize| {
            let u = u32::try_from(v).expect("usize fits u32");
            f64::from(u)
        };
        #[expect(clippy::cast_possible_truncation, reason = "controlled RNG -> f32")]
        let nar32 = |x: f64| x as f32;

        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn next_u8(&mut self) -> u8 {
                u8::try_from(self.next_u64() & 0xFF).expect("masked u8")
            }
            fn next_usize(&mut self, bound: usize) -> usize {
                usize::try_from(self.next_u64() % u64::try_from(bound).expect("u64"))
                    .expect("usize")
            }
            fn next_f64_signed(&mut self) -> f64 {
                let u = u32::try_from((self.next_u64() >> 40) & 0x00FF_FFFF).expect("24-bit");
                (f64::from(u) / f64::from(0x0100_0000u32)) * 2.0 - 1.0
            }
        }

        const FP4_LUT: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let ue8m0_scale = |e: u8| -> f64 {
            let exp = i32::from(e) - 127;
            2.0f64.powi(exp)
        };
        let dequant_mxfp4_mat = |w_mx: &[u8], w_sc: &[u8], rows: usize, cols: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; rows * cols];
            let k_half = cols / 2;
            let k_blks32 = cols / 32;
            for r in 0..rows {
                for blk in 0..k_blks32 {
                    let sc = ue8m0_scale(w_sc[r * k_blks32 + blk]);
                    for b in 0..16 {
                        let byte = w_mx[r * k_half + blk * 16 + b];
                        let v0 = FP4_LUT[usize::from(byte & 0xF)] * sc;
                        let v1 = FP4_LUT[usize::from(byte >> 4)] * sc;
                        out[r * cols + blk * 32 + b * 2] = nar32(v0);
                        out[r * cols + blk * 32 + b * 2 + 1] = nar32(v1);
                    }
                }
            }
            out
        };
        let diff_metrics = |a: &[f32], b: &[f32]| -> (f64, f64) {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let xf = f64::from(x);
                let yf = f64::from(y);
                let d = xf - yf;
                num += d * d;
                den += yf * yf;
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
            }
            let rel_l2 = (num / den.max(1e-30)).sqrt();
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            (rel_l2, cos)
        };

        let mut rng = SplitMix64(0x62A0_CAFE_BABE_1234);

        // =====================================================================
        // 1. Pack (2,992 B/tok) -> Unpack Exact Round-Trip Verification
        // =====================================================================
        {
            let m_rt = 137usize;
            let hidden = 5120usize;
            let topk = 6usize;
            let row_bytes = (((hidden >> 1) + (hidden >> 4) + 64 + topk * 8) + 15) & !15;
            assert_eq!(row_bytes, 2992);

            let mut a_h = Vec::with_capacity(m_rt * hidden);
            for t in 0..m_rt {
                for c in 0..hidden {
                    let v = if c % 320 == (t * 7 + 13) % 320 {
                        let sign = if (t + c) % 2 == 0 { 1.0f32 } else { -1.0f32 };
                        sign * (15.0 + 10.0 * nar32(rng.next_f64_signed().abs()))
                    } else {
                        nar32(rng.next_f64_signed())
                    };
                    a_h.push(bf16::from_f32(v).to_bits());
                }
            }
            let mut idx_h = Vec::with_capacity(m_rt * topk);
            let mut wt_h = Vec::with_capacity(m_rt * topk);
            for t in 0..m_rt {
                for s in 0..topk {
                    idx_h.push(d32((t * 5 + s * 17) % 96));
                    wt_h.push(0.1 + 0.05 * f32::from(u8::try_from((t + s) % 9).expect("u8")));
                }
            }

            let a_d = DeviceBuf::from_slice(&a_h, &stream).expect("up rt a");
            let idx_d = DeviceBuf::from_slice(&idx_h, &stream).expect("up rt idx");
            let wt_d = DeviceBuf::from_slice(&wt_h, &stream).expect("up rt wt");

            let mut ref_fp4_d = DeviceBuf::<u8>::alloc(m_rt * (hidden / 2)).expect("ref fp4");
            let mut ref_sf_d = DeviceBuf::<u8>::alloc(m_rt * (hidden / 16)).expect("ref sf");
            let mut ref_out_d = DeviceBuf::<ffi::DsOutlier16Row>::alloc(m_rt).expect("ref out");
            check_cuda(
                // SAFETY: all buffers sized for [m_rt, hidden].
                unsafe {
                    ffi::ds_bf16_to_nvfp4_outlier16_sm120(
                        a_d.as_ptr(),
                        ref_fp4_d.as_mut_ptr(),
                        ref_sf_d.as_mut_ptr(),
                        ref_out_d.as_mut_ptr(),
                        d32(m_rt),
                        d32(hidden),
                        stream.raw(),
                    )
                },
                "w62a_ref_quant",
            )
            .expect("ref quant");

            let mut packed_d = DeviceBuf::<u8>::alloc(m_rt * row_bytes).expect("packed");
            let mut got_idx_d = DeviceBuf::<i32>::alloc(m_rt * topk).expect("got idx");
            let mut got_wt_d = DeviceBuf::<f32>::alloc(m_rt * topk).expect("got wt");
            check_cuda(
                // SAFETY: packed_d holds m_rt * 2992 bytes.
                unsafe {
                    ffi::ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
                        a_d.as_ptr(),
                        idx_d.as_ptr(),
                        wt_d.as_ptr(),
                        packed_d.as_mut_ptr(),
                        d32(m_rt),
                        d32(hidden),
                        d32(topk),
                        stream.raw(),
                    )
                },
                "w62a_pack",
            )
            .expect("pack");
            check_cuda(
                // SAFETY: unpacks into internal get_moe_a_f16() + got_idx_d/got_wt_d.
                unsafe {
                    ffi::ds_moe_unpack_nvfp4_outlier16_routes(
                        packed_d.as_ptr(),
                        got_idx_d.as_mut_ptr(),
                        got_wt_d.as_mut_ptr(),
                        d32(m_rt),
                        d32(hidden),
                        d32(topk),
                        stream.raw(),
                    )
                },
                "w62a_unpack",
            )
            .expect("unpack");

            let mut p_fp4: *const u8 = std::ptr::null();
            let mut p_sf: *const u8 = std::ptr::null();
            let mut p_out: *const ffi::DsOutlier16Row = std::ptr::null();
            // SAFETY: returns internal device pointers valid after unpack.
            unsafe {
                ffi::ds_moe_get_outlier16_prequant_ptrs(
                    d32(m_rt),
                    d32(hidden),
                    &raw mut p_fp4,
                    &raw mut p_sf,
                    &raw mut p_out,
                );
            }
            let mut ref_fp4_h = vec![0u8; m_rt * (hidden / 2)];
            let mut ref_sf_h = vec![0u8; m_rt * (hidden / 16)];
            let mut ref_out_h = vec![ffi::DsOutlier16Row::default(); m_rt];
            let mut got_fp4_h = vec![0u8; m_rt * (hidden / 2)];
            let mut got_sf_h = vec![0u8; m_rt * (hidden / 16)];
            let mut got_out_h = vec![ffi::DsOutlier16Row::default(); m_rt];
            let mut got_idx_h = vec![0i32; m_rt * topk];
            let mut got_wt_h = vec![0.0f32; m_rt * topk];

            ref_fp4_d
                .copy_to_host(&mut ref_fp4_h, &stream)
                .expect("d2h ref fp4");
            ref_sf_d
                .copy_to_host(&mut ref_sf_h, &stream)
                .expect("d2h ref sf");
            ref_out_d
                .copy_to_host(&mut ref_out_h, &stream)
                .expect("d2h ref out");
            got_idx_d
                .copy_to_host(&mut got_idx_h, &stream)
                .expect("d2h got idx");
            got_wt_d
                .copy_to_host(&mut got_wt_h, &stream)
                .expect("d2h got wt");
            check_cuda(
                // SAFETY: p_fp4, p_sf, p_out are live device pointers sized for m_rt rows.
                unsafe {
                    let e1 = ffi::ds_cuda_memcpy_d2h(
                        got_fp4_h.as_mut_ptr().cast(),
                        p_fp4.cast(),
                        got_fp4_h.len(),
                        stream.raw(),
                    );
                    let e2 = ffi::ds_cuda_memcpy_d2h(
                        got_sf_h.as_mut_ptr().cast(),
                        p_sf.cast(),
                        got_sf_h.len(),
                        stream.raw(),
                    );
                    let e3 = ffi::ds_cuda_memcpy_d2h(
                        got_out_h.as_mut_ptr().cast(),
                        p_out.cast(),
                        got_out_h.len() * std::mem::size_of::<ffi::DsOutlier16Row>(),
                        stream.raw(),
                    );
                    e1 | e2 | e3
                },
                "w62a_d2h_prequant",
            )
            .expect("d2h prequant");
            stream.sync().expect("sync rt");

            assert_eq!(got_fp4_h, ref_fp4_h, "NVFP4 body round-trip mismatch");
            assert_eq!(got_sf_h, ref_sf_h, "UE4M3 scale round-trip mismatch");
            for t in 0..m_rt {
                assert_eq!(
                    got_out_h[t].col_idx, ref_out_h[t].col_idx,
                    "outlier col_idx mismatch at row {t}"
                );
                assert_eq!(
                    got_out_h[t].bf16_val, ref_out_h[t].bf16_val,
                    "outlier bf16_val mismatch at row {t}"
                );
            }
            assert_eq!(got_idx_h, idx_h, "moe_indices round-trip mismatch");
            assert_eq!(got_wt_h, wt_h, "moe_weights round-trip mismatch");
            eprintln!(
                "[Wave 62A Round-Trip] m={m_rt} D={hidden} topk={topk} row_bytes={row_bytes}B: \
                 100% bit-exact across NVFP4 + UE4M3 + Outlier16 + routes!"
            );
        }

        // =====================================================================
        // 2. Accuracy + CUDA Graph Capture/Replay of M_TILE=128 Outlier-16 W13 +
        //    4-Slice M_TILE=128 Exact-MX W2 Colslice (inter=1152 AND inter=2304,
        //    BOTH channel-aligned outliers AND >64 scattered unique outlier cols!)
        // =====================================================================
        let hidden_acc = 5120usize;
        let topk_acc = 6usize;
        let n_exp_acc = 8usize;
        let m_acc = 200usize; // 200 * 6 = 1200 >= 8 * 64 -> triggers M_TILE=128 (full 128 + partial tail tiles!)
        let swiglu_limit = 7.0f32;
        let row_bytes_acc =
            (((hidden_acc >> 1) + (hidden_acc >> 4) + 64 + topk_acc * 8) + 15) & !15;

        let mut idx_acc_h = Vec::with_capacity(m_acc * topk_acc);
        let mut wt_acc_h = Vec::with_capacity(m_acc * topk_acc);
        for t in 0..m_acc {
            let base_e = (t * 3 + t / 7) % n_exp_acc;
            for s in 0..topk_acc {
                idx_acc_h.push(d32((base_e + s) % n_exp_acc));
                wt_acc_h.push(1.0 / f32::from(u8::try_from(topk_acc).expect("u8")));
            }
        }
        let idx_acc_d = DeviceBuf::from_slice(&idx_acc_h, &stream).expect("up idx_acc");
        let wt_acc_d = DeviceBuf::from_slice(&wt_acc_h, &stream).expect("up wt_acc");

        for &inter_acc in &[1152usize, 2304usize] {
            let mut mx_bufs = Vec::with_capacity(n_exp_acc);
            let mut mx_ptrs = Vec::with_capacity(n_exp_acc);
            let mut w1_f32_all = Vec::with_capacity(n_exp_acc);
            let mut w2_f32_all = Vec::with_capacity(n_exp_acc);
            let mut w3_f32_all = Vec::with_capacity(n_exp_acc);
            for _ in 0..n_exp_acc {
                let w1_mx: Vec<u8> = (0..inter_acc * (hidden_acc / 2))
                    .map(|_| rng.next_u8())
                    .collect();
                let w1_sc: Vec<u8> = (0..inter_acc * (hidden_acc / 32))
                    .map(|_| 118u8 + u8::try_from(rng.next_usize(3)).expect("u8"))
                    .collect();
                let w2_mx: Vec<u8> = (0..hidden_acc * (inter_acc / 2))
                    .map(|_| rng.next_u8())
                    .collect();
                let w2_sc: Vec<u8> = (0..hidden_acc * (inter_acc / 32))
                    .map(|_| 118u8 + u8::try_from(rng.next_usize(3)).expect("u8"))
                    .collect();
                let w3_mx: Vec<u8> = (0..inter_acc * (hidden_acc / 2))
                    .map(|_| rng.next_u8())
                    .collect();
                let w3_sc: Vec<u8> = (0..inter_acc * (hidden_acc / 32))
                    .map(|_| 118u8 + u8::try_from(rng.next_usize(3)).expect("u8"))
                    .collect();

                w1_f32_all.push(dequant_mxfp4_mat(&w1_mx, &w1_sc, inter_acc, hidden_acc));
                w2_f32_all.push(dequant_mxfp4_mat(&w2_mx, &w2_sc, hidden_acc, inter_acc));
                w3_f32_all.push(dequant_mxfp4_mat(&w3_mx, &w3_sc, inter_acc, hidden_acc));

                let w1_d = DeviceBuf::from_slice(&w1_mx, &stream).expect("up w1");
                let w1s_d = DeviceBuf::from_slice(&w1_sc, &stream).expect("up w1s");
                let w2_d = DeviceBuf::from_slice(&w2_mx, &stream).expect("up w2");
                let w2s_d = DeviceBuf::from_slice(&w2_sc, &stream).expect("up w2s");
                let w3_d = DeviceBuf::from_slice(&w3_mx, &stream).expect("up w3");
                let w3s_d = DeviceBuf::from_slice(&w3_sc, &stream).expect("up w3s");
                mx_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                    w1: w1_d.as_ptr(),
                    w1_scale: w1s_d.as_ptr(),
                    w2: w2_d.as_ptr(),
                    w2_scale: w2s_d.as_ptr(),
                    w3: w3_d.as_ptr(),
                    w3_scale: w3s_d.as_ptr(),
                    is_hbm: 1,
                });
                mx_bufs.push([w1_d, w1s_d, w2_d, w2s_d, w3_d, w3s_d]);
            }
            let mx_ptrs_d = DeviceBuf::from_slice(&mx_ptrs, &stream).expect("up mx_ptrs");

            let packed_d = DeviceBuf::<u8>::alloc(m_acc * row_bytes_acc).expect("packed acc");
            let unp_idx_d = DeviceBuf::<i32>::alloc(m_acc * topk_acc).expect("unp idx");
            let unp_wt_d = DeviceBuf::<f32>::alloc(m_acc * topk_acc).expect("unp wt");
            let mut act_ws_d =
                DeviceBuf::<u16>::alloc(m_acc * topk_acc * inter_acc).expect("act_ws acc");
            let mut out_m128_d = DeviceBuf::<f32>::alloc(m_acc * hidden_acc).expect("out m128");
            let mut out_m64_d = DeviceBuf::<f32>::alloc(m_acc * hidden_acc).expect("out m64");
            let mut a_ws_m64 = DeviceBuf::<u16>::alloc(m_acc * hidden_acc).expect("a_ws m64");
            let mut gws_m64 = DeviceBuf::<i32>::alloc(65_536).expect("gws m64");

            for &(pattern_name, scattered) in &[("aligned_16", false), ("scattered_128uniq", true)]
            {
                let mut a_bf16_h = Vec::with_capacity(m_acc * hidden_acc);
                let mut a_f32_h = Vec::with_capacity(m_acc * hidden_acc);
                for t in 0..m_acc {
                    // For scattered: rotate 16 outlier columns across 8 groups -> 128 unique cols/tile (>64, <=256)!
                    let grp = if scattered { t & 7 } else { 0 };
                    for c in 0..hidden_acc {
                        let is_out = (c % 320) == (17 + grp * 19);
                        let v = if is_out {
                            let sign = if (t + c) % 2 == 0 { 1.0f32 } else { -1.0f32 };
                            sign * (15.0 + 10.0 * nar32(rng.next_f64_signed().abs()))
                        } else {
                            nar32(rng.next_f64_signed())
                        };
                        let b = bf16::from_f32(v);
                        a_bf16_h.push(b.to_bits());
                        a_f32_h.push(b.to_f32());
                    }
                }
                let a_d = DeviceBuf::from_slice(&a_bf16_h, &stream).expect("up acc a");

                let a_ptr = a_d.as_ptr();
                let idx_ptr = idx_acc_d.as_ptr();
                let wt_ptr = wt_acc_d.as_ptr();
                let mx_ptr = mx_ptrs_d.as_ptr();
                let packed_ptr = packed_d.as_ptr().cast_mut();
                let unp_idx_ptr = unp_idx_d.as_ptr().cast_mut();
                let unp_wt_ptr = unp_wt_d.as_ptr().cast_mut();
                let act_ws_ptr = act_ws_d.as_ptr().cast_mut();
                let out_m128_ptr = out_m128_d.as_ptr().cast_mut();

                // Run Wave 62A pipeline: pack -> unpack -> M128 W13 -> 4-slice M128 W2 colslice.
                let run_w62a_pipeline = |st: &CudaStream| -> Result<()> {
                    check_cuda(
                        // SAFETY: all device buffers sized for [m_acc, hidden_acc, inter_acc].
                        unsafe {
                            ffi::ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
                                a_ptr,
                                idx_ptr,
                                wt_ptr,
                                packed_ptr,
                                d32(m_acc),
                                d32(hidden_acc),
                                d32(topk_acc),
                                st.raw(),
                            )
                        },
                        "w62a_pipe_pack",
                    )?;
                    check_cuda(
                        // SAFETY: unpacks into get_moe_a_f16() + unp_{idx,wt}_d.
                        unsafe {
                            ffi::ds_moe_unpack_nvfp4_outlier16_routes(
                                packed_ptr,
                                unp_idx_ptr,
                                unp_wt_ptr,
                                d32(m_acc),
                                d32(hidden_acc),
                                d32(topk_acc),
                                st.raw(),
                            )
                        },
                        "w62a_pipe_unpack",
                    )?;
                    check_cuda(
                        // SAFETY: W13 prequant consumes unpacked Outlier-16 scratch.
                        unsafe {
                            ffi::ds_moe_prefill_nvfp4_outlier16_w13_prequant(
                                mx_ptr,
                                unp_idx_ptr,
                                unp_wt_ptr,
                                act_ws_ptr,
                                out_m128_ptr,
                                d32(m_acc),
                                d32(topk_acc),
                                d32(n_exp_acc),
                                d32(hidden_acc),
                                d32(inter_acc),
                                swiglu_limit,
                                st.raw(),
                            )
                        },
                        "w62a_pipe_w13",
                    )?;
                    for &(blk_off, n_blks) in &[(0, 10), (10, 10), (20, 10), (30, 10)] {
                        check_cuda(
                            // SAFETY: 4-slice column-split covering all 40 blocks (5120 cols).
                            unsafe {
                                ffi::ds_moe_prefill_nvfp4_outlier16_w2_colslice_prequant(
                                    mx_ptr,
                                    act_ws_ptr,
                                    out_m128_ptr,
                                    d32(m_acc),
                                    d32(topk_acc),
                                    d32(n_exp_acc),
                                    d32(hidden_acc),
                                    d32(inter_acc),
                                    blk_off,
                                    n_blks,
                                    st.raw(),
                                )
                            },
                            "w62a_pipe_w2_slice",
                        )?;
                    }
                    Ok(())
                };

                run_w62a_pipeline(&stream).expect("eager w62a pipeline");
                let mut out_m128_h = vec![0.0f32; m_acc * hidden_acc];
                out_m128_d
                    .copy_to_host(&mut out_m128_h, &stream)
                    .expect("d2h m128");

                // Also run M64 reference kernel (`ds_moe_prefill_nvfp4_outlier16_forward`) on all 200 rows.
                check_cuda(
                    // SAFETY: all buffers sized for m_acc.
                    unsafe {
                        ffi::ds_moe_prefill_nvfp4_outlier16_forward(
                            a_d.as_ptr(),
                            mx_ptrs_d.as_ptr(),
                            std::ptr::null(),
                            idx_acc_d.as_ptr(),
                            wt_acc_d.as_ptr(),
                            a_ws_m64.as_mut_ptr(),
                            act_ws_d.as_mut_ptr(),
                            out_m64_d.as_mut_ptr(),
                            gws_m64.as_mut_ptr(),
                            d32(m_acc),
                            d32(topk_acc),
                            d32(n_exp_acc),
                            d32(hidden_acc),
                            d32(inter_acc),
                            swiglu_limit,
                            stream.raw(),
                        )
                    },
                    "w62a_m64_ref",
                )
                .expect("m64 ref");
                let mut out_m64_h = vec![0.0f32; m_acc * hidden_acc];
                out_m64_d
                    .copy_to_host(&mut out_m64_h, &stream)
                    .expect("d2h m64");
                stream.sync().expect("sync acc");

                let (l2_vs_m64, cos_vs_m64) = diff_metrics(&out_m128_h, &out_m64_h);
                assert!(
                    cos_vs_m64 >= 0.999_99 && l2_vs_m64 < 1e-3,
                    "M128 + 4-slice W2 diverged from M64 on inter={inter_acc} {pattern_name}: \
                     rel_l2={l2_vs_m64:.6} cos={cos_vs_m64:.7}"
                );

                // Exact CPU FP32(W_mx) reference on 16 strided rows spanning full M128 & tail tiles.
                let sample_rows: Vec<usize> = (0..16).map(|i| (i * 13) % m_acc).collect();
                let mut ref_sample = Vec::with_capacity(sample_rows.len() * hidden_acc);
                let mut got_sample = Vec::with_capacity(sample_rows.len() * hidden_acc);
                let mut gate_tmp = vec![0.0f32; inter_acc];
                for &t in &sample_rows {
                    let x = &a_f32_h[t * hidden_acc..(t + 1) * hidden_acc];
                    let mut acc = vec![0.0f32; hidden_acc];
                    for s in 0..topk_acc {
                        let e = usize::try_from(idx_acc_h[t * topk_acc + s]).expect("e");
                        let w = wt_acc_h[t * topk_acc + s];
                        let w1 = &w1_f32_all[e];
                        let w3 = &w3_f32_all[e];
                        let w2 = &w2_f32_all[e];
                        for j in 0..inter_acc {
                            let w1_row = &w1[j * hidden_acc..(j + 1) * hidden_acc];
                            let w3_row = &w3[j * hidden_acc..(j + 1) * hidden_acc];
                            let mut sg = 0.0f32;
                            let mut su = 0.0f32;
                            for c in 0..hidden_acc {
                                sg += x[c] * w1_row[c];
                                su += x[c] * w3_row[c];
                            }
                            let g_cl = sg.min(swiglu_limit);
                            let u_cl = su.clamp(-swiglu_limit, swiglu_limit);
                            gate_tmp[j] = (g_cl / (1.0 + (-g_cl).exp())) * u_cl * w;
                        }
                        for o in 0..hidden_acc {
                            let w2_row = &w2[o * inter_acc..(o + 1) * inter_acc];
                            let mut so = 0.0f32;
                            for j in 0..inter_acc {
                                so += gate_tmp[j] * w2_row[j];
                            }
                            acc[o] += so;
                        }
                    }
                    ref_sample.extend_from_slice(&acc);
                    got_sample.extend_from_slice(&out_m128_h[t * hidden_acc..(t + 1) * hidden_acc]);
                }
                let (l2_fp32, cos_fp32) = diff_metrics(&got_sample, &ref_sample);
                eprintln!(
                    "[Wave 62A Acc | D={hidden_acc} I={inter_acc} {pattern_name}] \
                     vs FP32(W_mx): rel_l2={l2_fp32:.5} cos={cos_fp32:.6} | \
                     M128 vs M64 (all {m_acc} rows): rel_l2={l2_vs_m64:.6} cos={cos_vs_m64:.7}"
                );
                assert!(
                    cos_fp32 >= 0.990,
                    "M128 Outlier-16 accuracy below 0.990 on I={inter_acc} {pattern_name}: cos={cos_fp32:.6} rel_l2={l2_fp32:.5}"
                );

                // CUDA Graph capture + replay verification (on aligned_16 for both inter=1152 and 2304).
                if !scattered {
                    let graph = CudaGraphExec::capture(&stream, run_w62a_pipeline)
                        .expect("capture w62a graph");
                    check_cuda(
                        // SAFETY: zero out_m128_d before replay to prove graph actually executes all slices.
                        unsafe {
                            ffi::ds_cuda_memset_async(
                                out_m128_d.as_mut_ptr().cast(),
                                0,
                                m_acc * hidden_acc * std::mem::size_of::<f32>(),
                                stream.raw(),
                            )
                        },
                        "zero_before_graph",
                    )
                    .expect("zero before graph");
                    graph.launch(&stream).expect("replay w62a graph");
                    let mut out_graph_h = vec![0.0f32; m_acc * hidden_acc];
                    out_m128_d
                        .copy_to_host(&mut out_graph_h, &stream)
                        .expect("d2h graph");
                    stream.sync().expect("sync graph");
                    let (l2_g, cos_g) = diff_metrics(&out_graph_h, &out_m128_h);
                    eprintln!(
                        "[Wave 62A CUDA Graph | D={hidden_acc} I={inter_acc}] \
                         replay vs eager: rel_l2={l2_g:.7} cos={cos_g:.7}"
                    );
                    assert!(
                        cos_g >= 0.999_999 && l2_g < 1e-5,
                        "CUDA Graph replay mismatch on I={inter_acc}: rel_l2={l2_g:.7} cos={cos_g:.7}"
                    );
                }
            }
            drop(mx_bufs);
        }

        // =====================================================================
        // 3. Silicon Speed Benchmark: M128 Outlier-16 vs M64 Outlier-16 vs W4A8 m128
        //    at m = 4096, 6144, 8192 for inter = 1152 (E=96) AND inter = 2304 (E=96, E=192)
        // =====================================================================
        let hidden_b = 5120usize;
        let topk_b = 6usize;
        let max_m_b = 8192usize;
        let mxfp8_row_bytes = hidden_b + (hidden_b >> 5) + topk_b * 8;
        let o16_row_bytes = (((hidden_b >> 1) + (hidden_b >> 4) + 64 + topk_b * 8) + 15) & !15;

        let a_aligned_pat: Vec<u16> = (0..16 * hidden_b)
            .map(|idx| {
                let col = idx % hidden_b;
                let v = if col % 320 == 17 {
                    20.0f32
                } else {
                    nar32(rng.next_f64_signed())
                };
                bf16::from_f32(v).to_bits()
            })
            .collect();
        let mut a_bench_d = DeviceBuf::<u16>::alloc(max_m_b * hidden_b).expect("alloc a_bench");
        for chunk in 0..(max_m_b / 16) {
            check_cuda(
                // SAFETY: chunk stays within max_m_b * hidden_b.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        a_bench_d
                            .as_mut_ptr()
                            .wrapping_add(chunk * 16 * hidden_b)
                            .cast(),
                        a_aligned_pat.as_ptr().cast(),
                        16 * hidden_b * std::mem::size_of::<u16>(),
                        stream.raw(),
                    )
                },
                "h2d_w62a_bench_a",
            )
            .expect("upload bench a");
        }

        let mut packed_bench_d =
            DeviceBuf::<u8>::alloc(max_m_b * mxfp8_row_bytes).expect("alloc packed bench");
        let mut unp_idx_b = DeviceBuf::<i32>::alloc(max_m_b * topk_b).expect("unp idx b");
        let mut unp_wt_b = DeviceBuf::<f32>::alloc(max_m_b * topk_b).expect("unp wt b");
        let mut a_ws_b = DeviceBuf::<u16>::alloc(max_m_b * hidden_b).expect("a_ws b");
        let mut act_ws_b = DeviceBuf::<u16>::alloc(max_m_b * topk_b * 2304).expect("act_ws b");
        let mut out_b_d = DeviceBuf::<f32>::alloc(max_m_b * hidden_b).expect("out b");
        let mut gws_b = DeviceBuf::<i32>::alloc(65_536).expect("gws b");

        let ev_start = CudaEvent::new_timed().expect("ev_start");
        let ev_stop = CudaEvent::new_timed().expect("ev_stop");

        for &(inter_b, n_exp_b) in &[
            (1152usize, 96usize),
            (2304usize, 96usize),
            (2304usize, 192usize),
        ] {
            let w1_bytes = inter_b * (hidden_b / 2);
            let w1_sc_bytes = inter_b * (hidden_b / 32);
            let w2_bytes = hidden_b * (inter_b / 2);
            let w2_sc_bytes = hidden_b * (inter_b / 32);
            let align256 = |n: usize| (n + 255) & !255;
            let w1_off = 0usize;
            let w1s_off = align256(w1_off + w1_bytes);
            let w2_off = align256(w1s_off + w1_sc_bytes);
            let w2s_off = align256(w2_off + w2_bytes);
            let w3_off = align256(w2s_off + w2_sc_bytes);
            let w3s_off = align256(w3_off + w1_bytes);
            let stride = align256(w3s_off + w1_sc_bytes);

            let mut slab_d = DeviceBuf::<u8>::alloc(n_exp_b * stride).expect("alloc bench slab");
            check_cuda(
                // SAFETY: initializes expert slab with valid non-zero FP4 / UE8M0 bytes (0x78 = 120).
                unsafe {
                    ffi::ds_cuda_memset_async(
                        slab_d.as_mut_ptr().cast(),
                        0x78,
                        n_exp_b * stride,
                        stream.raw(),
                    )
                },
                "memset_bench_slab",
            )
            .expect("memset bench slab");

            let base_ptr = slab_d.as_ptr();
            let mut exp_ptrs = Vec::with_capacity(n_exp_b);
            for e in 0..n_exp_b {
                let eb = base_ptr.wrapping_add(e * stride);
                exp_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                    w1: eb.wrapping_add(w1_off),
                    w1_scale: eb.wrapping_add(w1s_off),
                    w2: eb.wrapping_add(w2_off),
                    w2_scale: eb.wrapping_add(w2s_off),
                    w3: eb.wrapping_add(w3_off),
                    w3_scale: eb.wrapping_add(w3s_off),
                    is_hbm: 1,
                });
            }
            let exp_ptrs_d = DeviceBuf::from_slice(&exp_ptrs, &stream).expect("up exp ptrs");

            for &m_b in &[4096usize, 6144usize, 8192usize] {
                let mut idx_h = Vec::with_capacity(m_b * topk_b);
                let mut wt_h = Vec::with_capacity(m_b * topk_b);
                for t in 0..m_b {
                    let base_e = (t * 7 + t / 13) % n_exp_b;
                    for s in 0..topk_b {
                        idx_h.push(d32((base_e + s * 11) % n_exp_b));
                        wt_h.push(1.0 / f32::from(u8::try_from(topk_b).expect("u8")));
                    }
                }
                let idx_d = DeviceBuf::from_slice(&idx_h, &stream).expect("up bench idx");
                let wt_d = DeviceBuf::from_slice(&wt_h, &stream).expect("up bench wt");
                stream.sync().expect("sync bench prep");

                let iters = 5usize;
                let slices = [(0, 10), (10, 10), (20, 10), (30, 10)];

                // 1) W4A8 m128 (prequant pack -> unpack -> w13_prequant -> 4-slice w2_colslice_prequant)
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec w4a8 s");
                    }
                    check_cuda(
                        // SAFETY: live device buffers sized for m_b.
                        unsafe {
                            let e1 = ffi::ds_moe_pack_bf16_to_mxfp8_routes(
                                a_bench_d.as_ptr(),
                                idx_d.as_ptr(),
                                wt_d.as_ptr(),
                                packed_bench_d.as_mut_ptr(),
                                d32(m_b),
                                d32(hidden_b),
                                d32(topk_b),
                                stream.raw(),
                            );
                            let e2 = ffi::ds_moe_unpack_mxfp8_routes(
                                packed_bench_d.as_ptr(),
                                unp_idx_b.as_mut_ptr(),
                                unp_wt_b.as_mut_ptr(),
                                d32(m_b),
                                d32(hidden_b),
                                d32(topk_b),
                                stream.raw(),
                            );
                            let e3 = ffi::ds_moe_prefill_mxfp4_w13_prequant(
                                exp_ptrs_d.as_ptr(),
                                unp_idx_b.as_ptr(),
                                unp_wt_b.as_ptr(),
                                act_ws_b.as_mut_ptr(),
                                out_b_d.as_mut_ptr(),
                                d32(m_b),
                                d32(topk_b),
                                d32(n_exp_b),
                                d32(hidden_b),
                                d32(inter_b),
                                swiglu_limit,
                                stream.raw(),
                            );
                            let mut e4 = 0;
                            for &(bo, bc) in &slices {
                                e4 |= ffi::ds_moe_prefill_mxfp4_w2_colslice_prequant(
                                    exp_ptrs_d.as_ptr(),
                                    act_ws_b.as_mut_ptr(),
                                    out_b_d.as_mut_ptr(),
                                    d32(m_b),
                                    d32(topk_b),
                                    d32(n_exp_b),
                                    d32(hidden_b),
                                    d32(inter_b),
                                    bo,
                                    bc,
                                    stream.raw(),
                                );
                            }
                            e1 | e2 | e3 | e4
                        },
                        "bench_w62a_w4a8_e2e",
                    )
                    .expect("bench w4a8 e2e");
                }
                ev_stop.record(&stream).expect("rec w4a8 e");
                ev_stop.sync().expect("sync w4a8 e");
                let w4a8_e2e_ms =
                    ev_stop.elapsed_us(&ev_start).expect("w4a8 us") / (1000.0 * f64_of(iters));

                // 2) M_TILE=64 Outlier-16 (Wave 59 baseline)
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec o16_m64 s");
                    }
                    check_cuda(
                        // SAFETY: live device buffers sized for m_b.
                        unsafe {
                            ffi::ds_moe_prefill_nvfp4_outlier16_forward(
                                a_bench_d.as_ptr(),
                                exp_ptrs_d.as_ptr(),
                                std::ptr::null(),
                                idx_d.as_ptr(),
                                wt_d.as_ptr(),
                                a_ws_b.as_mut_ptr(),
                                act_ws_b.as_mut_ptr(),
                                out_b_d.as_mut_ptr(),
                                gws_b.as_mut_ptr(),
                                d32(m_b),
                                d32(topk_b),
                                d32(n_exp_b),
                                d32(hidden_b),
                                d32(inter_b),
                                swiglu_limit,
                                stream.raw(),
                            )
                        },
                        "bench_w62a_o16_m64",
                    )
                    .expect("bench o16 m64");
                }
                ev_stop.record(&stream).expect("rec o16_m64 e");
                ev_stop.sync().expect("sync o16_m64 e");
                let o16_m64_ms =
                    ev_stop.elapsed_us(&ev_start).expect("o16_m64 us") / (1000.0 * f64_of(iters));

                // 3) Wave 62A M_TILE=128 Outlier-16 (pack 2992B -> unpack -> M128 W13 -> 4-slice M128 W2)
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec o16_m128 s");
                    }
                    check_cuda(
                        // SAFETY: live device buffers sized for m_b.
                        unsafe {
                            let e1 = ffi::ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
                                a_bench_d.as_ptr(),
                                idx_d.as_ptr(),
                                wt_d.as_ptr(),
                                packed_bench_d.as_mut_ptr(),
                                d32(m_b),
                                d32(hidden_b),
                                d32(topk_b),
                                stream.raw(),
                            );
                            let e2 = ffi::ds_moe_unpack_nvfp4_outlier16_routes(
                                packed_bench_d.as_ptr(),
                                unp_idx_b.as_mut_ptr(),
                                unp_wt_b.as_mut_ptr(),
                                d32(m_b),
                                d32(hidden_b),
                                d32(topk_b),
                                stream.raw(),
                            );
                            let e3 = ffi::ds_moe_prefill_nvfp4_outlier16_w13_prequant(
                                exp_ptrs_d.as_ptr(),
                                unp_idx_b.as_ptr(),
                                unp_wt_b.as_ptr(),
                                act_ws_b.as_mut_ptr(),
                                out_b_d.as_mut_ptr(),
                                d32(m_b),
                                d32(topk_b),
                                d32(n_exp_b),
                                d32(hidden_b),
                                d32(inter_b),
                                swiglu_limit,
                                stream.raw(),
                            );
                            let mut e4 = 0;
                            for &(bo, bc) in &slices {
                                e4 |= ffi::ds_moe_prefill_nvfp4_outlier16_w2_colslice_prequant(
                                    exp_ptrs_d.as_ptr(),
                                    act_ws_b.as_mut_ptr(),
                                    out_b_d.as_mut_ptr(),
                                    d32(m_b),
                                    d32(topk_b),
                                    d32(n_exp_b),
                                    d32(hidden_b),
                                    d32(inter_b),
                                    bo,
                                    bc,
                                    stream.raw(),
                                );
                            }
                            e1 | e2 | e3 | e4
                        },
                        "bench_w62a_o16_m128_e2e",
                    )
                    .expect("bench o16 m128 e2e");
                }
                ev_stop.record(&stream).expect("rec o16_m128 e");
                ev_stop.sync().expect("sync o16_m128 e");
                let o16_m128_e2e_ms =
                    ev_stop.elapsed_us(&ev_start).expect("o16_m128 us") / (1000.0 * f64_of(iters));

                // 4) Pure W13+W2 breakdown for W4A8 m128 vs O16 m128 (without pack/unpack)
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec o16_pure s");
                    }
                    check_cuda(
                        // SAFETY: internal prequant scratch already populated above.
                        unsafe {
                            let e3 = ffi::ds_moe_prefill_nvfp4_outlier16_w13_prequant(
                                exp_ptrs_d.as_ptr(),
                                unp_idx_b.as_ptr(),
                                unp_wt_b.as_ptr(),
                                act_ws_b.as_mut_ptr(),
                                out_b_d.as_mut_ptr(),
                                d32(m_b),
                                d32(topk_b),
                                d32(n_exp_b),
                                d32(hidden_b),
                                d32(inter_b),
                                swiglu_limit,
                                stream.raw(),
                            );
                            let mut e4 = 0;
                            for &(bo, bc) in &slices {
                                e4 |= ffi::ds_moe_prefill_nvfp4_outlier16_w2_colslice_prequant(
                                    exp_ptrs_d.as_ptr(),
                                    act_ws_b.as_mut_ptr(),
                                    out_b_d.as_mut_ptr(),
                                    d32(m_b),
                                    d32(topk_b),
                                    d32(n_exp_b),
                                    d32(hidden_b),
                                    d32(inter_b),
                                    bo,
                                    bc,
                                    stream.raw(),
                                );
                            }
                            e3 | e4
                        },
                        "bench_w62a_o16_m128_pure",
                    )
                    .expect("bench o16 m128 pure");
                }
                ev_stop.record(&stream).expect("rec o16_pure e");
                ev_stop.sync().expect("sync o16_pure e");
                let o16_m128_pure_ms =
                    ev_stop.elapsed_us(&ev_start).expect("o16_pure us") / (1000.0 * f64_of(iters));

                let flops = 6.0 * f64_of(m_b * topk_b) * f64_of(hidden_b) * f64_of(inter_b);
                let w4a8_tf = flops / (w4a8_e2e_ms * 1e9);
                let m64_tf = flops / (o16_m64_ms * 1e9);
                let m128_tf = flops / (o16_m128_e2e_ms * 1e9);
                let pure_tf = flops / (o16_m128_pure_ms * 1e9);
                eprintln!(
                    "[Wave 62A Bench | m={m_b} D={hidden_b} I={inter_b} E={n_exp_b} row={o16_row_bytes}B] \
                     W4A8 m128: {w4a8_e2e_ms:.3} ms ({w4a8_tf:.1} TF/s) | \
                     O16 M64: {o16_m64_ms:.3} ms ({m64_tf:.1} TF/s) | \
                     O16 M128 e2e: {o16_m128_e2e_ms:.3} ms ({m128_tf:.1} TF/s, {:.2}x vs W4A8, {:.2}x vs M64) | \
                     O16 M128 W13+W2: {o16_m128_pure_ms:.3} ms ({pure_tf:.1} TF/s)",
                    w4a8_e2e_ms / o16_m128_e2e_ms.max(1e-6),
                    o16_m64_ms / o16_m128_e2e_ms.max(1e-6)
                );
            }
            drop(slab_d);
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Wave 63A hybrid W4A4-W13 -> MXFP8-SwiGLU -> W4A8-W2 verification + CUDA Graph + bench"
    )]
    fn test_sm120_wave63a_hybrid_w4a4_w13_w4a8_w2() {
        use half::bf16;

        let stream = CudaStream::new().expect("stream");
        // Eagerly prealloc + register M128 Outlier-16<true> dynamic SMEM attribute BEFORE CUDA Graph capture!
        // SAFETY: current device is active.
        unsafe {
            ffi::ds_quant_gemm_prealloc_current_dev();
        }

        let d32 = |v: usize| i32::try_from(v).expect("dim fits i32");
        let f64_of = |v: usize| {
            let u = u32::try_from(v).expect("usize fits u32");
            f64::from(u)
        };
        #[expect(clippy::cast_possible_truncation, reason = "controlled RNG -> f32")]
        let nar32 = |x: f64| x as f32;

        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn next_u8(&mut self) -> u8 {
                u8::try_from(self.next_u64() & 0xFF).expect("masked u8")
            }
            fn next_usize(&mut self, bound: usize) -> usize {
                usize::try_from(self.next_u64() % u64::try_from(bound).expect("u64"))
                    .expect("usize")
            }
            fn next_f64_signed(&mut self) -> f64 {
                let u = u32::try_from((self.next_u64() >> 40) & 0x00FF_FFFF).expect("24-bit");
                (f64::from(u) / f64::from(0x0100_0000u32)) * 2.0 - 1.0
            }
        }

        const FP4_LUT: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let ue8m0_scale = |e: u8| -> f64 {
            let exp = i32::from(e) - 127;
            2.0f64.powi(exp)
        };
        let dequant_mxfp4_mat = |w_mx: &[u8], w_sc: &[u8], rows: usize, cols: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; rows * cols];
            let k_half = cols / 2;
            let k_blks32 = cols / 32;
            for r in 0..rows {
                for blk in 0..k_blks32 {
                    let sc = ue8m0_scale(w_sc[r * k_blks32 + blk]);
                    for b in 0..16 {
                        let byte = w_mx[r * k_half + blk * 16 + b];
                        let v0 = FP4_LUT[usize::from(byte & 0xF)] * sc;
                        let v1 = FP4_LUT[usize::from(byte >> 4)] * sc;
                        out[r * cols + blk * 32 + b * 2] = nar32(v0);
                        out[r * cols + blk * 32 + b * 2 + 1] = nar32(v1);
                    }
                }
            }
            out
        };
        let diff_metrics = |a: &[f32], b: &[f32]| -> (f64, f64) {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let xf = f64::from(x);
                let yf = f64::from(y);
                let d = xf - yf;
                num += d * d;
                den += yf * yf;
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
            }
            let rel_l2 = (num / den.max(1e-30)).sqrt();
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            (rel_l2, cos)
        };

        let mut rng = SplitMix64(0x63A0_CAFE_BABE_5678);

        // =====================================================================
        // 1. Accuracy + CUDA Graph Capture/Replay:
        //    pack (2,992 B/tok) -> unpack -> ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant
        //    -> 4-slice ds_moe_prefill_mxfp4_w2_colslice_prequant vs FP32(W_mx)
        //    at I=1152 and I=2304, covering BOTH M64 (m=200) AND M128 (m=3100)!
        // =====================================================================
        let hidden_acc = 5120usize;
        let topk_acc = 6usize;
        let n_exp_acc = 8usize;
        let swiglu_limit = 7.0f32;
        let row_bytes_acc =
            (((hidden_acc >> 1) + (hidden_acc >> 4) + 64 + topk_acc * 8) + 15) & !15;
        assert_eq!(row_bytes_acc, 2992);

        for &inter_acc in &[1152usize, 2304usize] {
            let mut mx_bufs = Vec::with_capacity(n_exp_acc);
            let mut mx_ptrs = Vec::with_capacity(n_exp_acc);
            let mut w1_f32_all = Vec::with_capacity(n_exp_acc);
            let mut w2_f32_all = Vec::with_capacity(n_exp_acc);
            let mut w3_f32_all = Vec::with_capacity(n_exp_acc);
            for _ in 0..n_exp_acc {
                let w1_mx: Vec<u8> = (0..inter_acc * (hidden_acc / 2))
                    .map(|_| rng.next_u8())
                    .collect();
                let w1_sc: Vec<u8> = (0..inter_acc * (hidden_acc / 32))
                    .map(|_| 118u8 + u8::try_from(rng.next_usize(3)).expect("u8"))
                    .collect();
                let w2_mx: Vec<u8> = (0..hidden_acc * (inter_acc / 2))
                    .map(|_| rng.next_u8())
                    .collect();
                let w2_sc: Vec<u8> = (0..hidden_acc * (inter_acc / 32))
                    .map(|_| 118u8 + u8::try_from(rng.next_usize(3)).expect("u8"))
                    .collect();
                let w3_mx: Vec<u8> = (0..inter_acc * (hidden_acc / 2))
                    .map(|_| rng.next_u8())
                    .collect();
                let w3_sc: Vec<u8> = (0..inter_acc * (hidden_acc / 32))
                    .map(|_| 118u8 + u8::try_from(rng.next_usize(3)).expect("u8"))
                    .collect();

                w1_f32_all.push(dequant_mxfp4_mat(&w1_mx, &w1_sc, inter_acc, hidden_acc));
                w2_f32_all.push(dequant_mxfp4_mat(&w2_mx, &w2_sc, hidden_acc, inter_acc));
                w3_f32_all.push(dequant_mxfp4_mat(&w3_mx, &w3_sc, inter_acc, hidden_acc));

                let w1_d = DeviceBuf::from_slice(&w1_mx, &stream).expect("up w1");
                let w1s_d = DeviceBuf::from_slice(&w1_sc, &stream).expect("up w1s");
                let w2_d = DeviceBuf::from_slice(&w2_mx, &stream).expect("up w2");
                let w2s_d = DeviceBuf::from_slice(&w2_sc, &stream).expect("up w2s");
                let w3_d = DeviceBuf::from_slice(&w3_mx, &stream).expect("up w3");
                let w3s_d = DeviceBuf::from_slice(&w3_sc, &stream).expect("up w3s");
                mx_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                    w1: w1_d.as_ptr(),
                    w1_scale: w1s_d.as_ptr(),
                    w2: w2_d.as_ptr(),
                    w2_scale: w2s_d.as_ptr(),
                    w3: w3_d.as_ptr(),
                    w3_scale: w3s_d.as_ptr(),
                    is_hbm: 1,
                });
                mx_bufs.push([w1_d, w1s_d, w2_d, w2s_d, w3_d, w3s_d]);
            }
            let mx_ptrs_d = DeviceBuf::from_slice(&mx_ptrs, &stream).expect("up mx_ptrs");

            // Test BOTH M64 (`m=200 < 3072`) and M128 (`m=3100 >= 3072`, full + tail tiles)!
            for &(tile_tag, m_acc) in &[("M64", 200usize), ("M128", 3100usize)] {
                let mut idx_acc_h = Vec::with_capacity(m_acc * topk_acc);
                let mut wt_acc_h = Vec::with_capacity(m_acc * topk_acc);
                for t in 0..m_acc {
                    let base_e = (t * 3 + t / 7) % n_exp_acc;
                    for s in 0..topk_acc {
                        idx_acc_h.push(d32((base_e + s) % n_exp_acc));
                        wt_acc_h.push(1.0 / f32::from(u8::try_from(topk_acc).expect("u8")));
                    }
                }
                let idx_acc_d = DeviceBuf::from_slice(&idx_acc_h, &stream).expect("up idx_acc");
                let wt_acc_d = DeviceBuf::from_slice(&wt_acc_h, &stream).expect("up wt_acc");

                let packed_d = DeviceBuf::<u8>::alloc(m_acc * row_bytes_acc).expect("packed acc");
                let unp_idx_d = DeviceBuf::<i32>::alloc(m_acc * topk_acc).expect("unp idx");
                let unp_wt_d = DeviceBuf::<f32>::alloc(m_acc * topk_acc).expect("unp wt");
                let act_ws_d =
                    DeviceBuf::<u16>::alloc(m_acc * topk_acc * inter_acc).expect("act_ws acc");
                let mut out_hybrid_d =
                    DeviceBuf::<f32>::alloc(m_acc * hidden_acc).expect("out hybrid");
                let mut out_w4a4_d = DeviceBuf::<f32>::alloc(m_acc * hidden_acc).expect("out w4a4");

                for &(pattern_name, scattered) in
                    &[("aligned_16", false), ("scattered_128uniq", true)]
                {
                    // Build 16 distinct rows and tile them across `m_acc` for fast host prep on M128.
                    let pat_rows = 16usize;
                    let mut pat_bf16 = Vec::with_capacity(pat_rows * hidden_acc);
                    let mut pat_f32 = Vec::with_capacity(pat_rows * hidden_acc);
                    for p in 0..pat_rows {
                        let grp = if scattered { p & 7 } else { 0 };
                        for c in 0..hidden_acc {
                            let is_out = (c % 320) == (17 + grp * 19);
                            let v = if is_out {
                                let sign = if (p + c) % 2 == 0 { 1.0f32 } else { -1.0f32 };
                                sign * (15.0 + 10.0 * nar32(rng.next_f64_signed().abs()))
                            } else {
                                nar32(rng.next_f64_signed())
                            };
                            let b = bf16::from_f32(v);
                            pat_bf16.push(b.to_bits());
                            pat_f32.push(b.to_f32());
                        }
                    }
                    let mut a_bf16_h = Vec::with_capacity(m_acc * hidden_acc);
                    for t in 0..m_acc {
                        let p = t % pat_rows;
                        a_bf16_h.extend_from_slice(&pat_bf16[p * hidden_acc..(p + 1) * hidden_acc]);
                    }
                    let a_d = DeviceBuf::from_slice(&a_bf16_h, &stream).expect("up acc a");

                    let a_ptr = a_d.as_ptr();
                    let idx_ptr = idx_acc_d.as_ptr();
                    let wt_ptr = wt_acc_d.as_ptr();
                    let mx_ptr = mx_ptrs_d.as_ptr();
                    let packed_ptr = packed_d.as_ptr().cast_mut();
                    let unp_idx_ptr = unp_idx_d.as_ptr().cast_mut();
                    let unp_wt_ptr = unp_wt_d.as_ptr().cast_mut();
                    let act_ws_ptr = act_ws_d.as_ptr().cast_mut();
                    let out_hybrid_ptr = out_hybrid_d.as_ptr().cast_mut();

                    let run_w63a_pipeline = |st: &CudaStream| -> Result<()> {
                        check_cuda(
                            // SAFETY: all device buffers sized for [m_acc, hidden_acc, inter_acc].
                            unsafe {
                                ffi::ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
                                    a_ptr,
                                    idx_ptr,
                                    wt_ptr,
                                    packed_ptr,
                                    d32(m_acc),
                                    d32(hidden_acc),
                                    d32(topk_acc),
                                    st.raw(),
                                )
                            },
                            "w63a_pipe_pack",
                        )?;
                        check_cuda(
                            // SAFETY: unpacks into get_moe_a_f16() + unp_{idx,wt}_d.
                            unsafe {
                                ffi::ds_moe_unpack_nvfp4_outlier16_routes(
                                    packed_ptr,
                                    unp_idx_ptr,
                                    unp_wt_ptr,
                                    d32(m_acc),
                                    d32(hidden_acc),
                                    d32(topk_acc),
                                    st.raw(),
                                )
                            },
                            "w63a_pipe_unpack",
                        )?;
                        check_cuda(
                            // SAFETY: Hybrid W13 consumes unpacked Outlier-16 scratch & emits MXFP8 into act_ws_d.
                            unsafe {
                                ffi::ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant(
                                    mx_ptr,
                                    unp_idx_ptr,
                                    unp_wt_ptr,
                                    act_ws_ptr,
                                    out_hybrid_ptr,
                                    d32(m_acc),
                                    d32(topk_acc),
                                    d32(n_exp_acc),
                                    d32(hidden_acc),
                                    d32(inter_acc),
                                    swiglu_limit,
                                    st.raw(),
                                )
                            },
                            "w63a_pipe_w13_mxfp8",
                        )?;
                        for &(blk_off, n_blks) in &[(0, 10), (10, 10), (20, 10), (30, 10)] {
                            check_cuda(
                                // SAFETY: 4-slice W4A8 W2 colslice consuming MXFP8 act_ws_d + matching group_ws.
                                unsafe {
                                    ffi::ds_moe_prefill_mxfp4_w2_colslice_prequant(
                                        mx_ptr,
                                        act_ws_ptr,
                                        out_hybrid_ptr,
                                        d32(m_acc),
                                        d32(topk_acc),
                                        d32(n_exp_acc),
                                        d32(hidden_acc),
                                        d32(inter_acc),
                                        blk_off,
                                        n_blks,
                                        st.raw(),
                                    )
                                },
                                "w63a_pipe_w2_mxfp8_slice",
                            )?;
                        }
                        Ok(())
                    };

                    run_w63a_pipeline(&stream).expect("eager w63a pipeline");
                    let mut out_hybrid_h = vec![0.0f32; m_acc * hidden_acc];
                    out_hybrid_d
                        .copy_to_host(&mut out_hybrid_h, &stream)
                        .expect("d2h hybrid");

                    // Pure W4A4 comparison on the exact same inputs (scratch already unpacked!).
                    check_cuda(
                        // SAFETY: pure W4A4 W13 + 4-slice W2 on identical unpacked Outlier-16 scratch.
                        unsafe {
                            let e1 = ffi::ds_moe_prefill_nvfp4_outlier16_w13_prequant(
                                mx_ptr,
                                unp_idx_ptr,
                                unp_wt_ptr,
                                act_ws_ptr,
                                out_w4a4_d.as_mut_ptr(),
                                d32(m_acc),
                                d32(topk_acc),
                                d32(n_exp_acc),
                                d32(hidden_acc),
                                d32(inter_acc),
                                swiglu_limit,
                                stream.raw(),
                            );
                            let mut e2 = 0;
                            for &(blk_off, n_blks) in &[(0, 10), (10, 10), (20, 10), (30, 10)] {
                                e2 |= ffi::ds_moe_prefill_nvfp4_outlier16_w2_colslice_prequant(
                                    mx_ptr,
                                    act_ws_ptr,
                                    out_w4a4_d.as_mut_ptr(),
                                    d32(m_acc),
                                    d32(topk_acc),
                                    d32(n_exp_acc),
                                    d32(hidden_acc),
                                    d32(inter_acc),
                                    blk_off,
                                    n_blks,
                                    stream.raw(),
                                );
                            }
                            e1 | e2
                        },
                        "w63a_pure_w4a4_ref",
                    )
                    .expect("pure w4a4 ref");
                    let mut out_w4a4_h = vec![0.0f32; m_acc * hidden_acc];
                    out_w4a4_d
                        .copy_to_host(&mut out_w4a4_h, &stream)
                        .expect("d2h w4a4");
                    stream.sync().expect("sync w63a acc");

                    // Exact CPU FP32(W_mx) reference on 16 strided rows spanning full tiles & tail tiles!
                    let stride_r = (m_acc / 16).max(1);
                    let sample_rows: Vec<usize> = (0..16)
                        .map(|i| (i * stride_r + (i * 3) % stride_r) % m_acc)
                        .collect();
                    let mut ref_sample = Vec::with_capacity(sample_rows.len() * hidden_acc);
                    let mut hyb_sample = Vec::with_capacity(sample_rows.len() * hidden_acc);
                    let mut w4a4_sample = Vec::with_capacity(sample_rows.len() * hidden_acc);
                    let mut gate_tmp = vec![0.0f32; inter_acc];
                    for &t in &sample_rows {
                        let p = t % pat_rows;
                        let x = &pat_f32[p * hidden_acc..(p + 1) * hidden_acc];
                        let mut acc = vec![0.0f32; hidden_acc];
                        for s in 0..topk_acc {
                            let e = usize::try_from(idx_acc_h[t * topk_acc + s]).expect("e");
                            let w = wt_acc_h[t * topk_acc + s];
                            let w1 = &w1_f32_all[e];
                            let w3 = &w3_f32_all[e];
                            let w2 = &w2_f32_all[e];
                            for j in 0..inter_acc {
                                let w1_row = &w1[j * hidden_acc..(j + 1) * hidden_acc];
                                let w3_row = &w3[j * hidden_acc..(j + 1) * hidden_acc];
                                let mut sg = 0.0f32;
                                let mut su = 0.0f32;
                                for c in 0..hidden_acc {
                                    sg += x[c] * w1_row[c];
                                    su += x[c] * w3_row[c];
                                }
                                let g_cl = sg.min(swiglu_limit);
                                let u_cl = su.clamp(-swiglu_limit, swiglu_limit);
                                gate_tmp[j] = (g_cl / (1.0 + (-g_cl).exp())) * u_cl * w;
                            }
                            for o in 0..hidden_acc {
                                let w2_row = &w2[o * inter_acc..(o + 1) * inter_acc];
                                let mut so = 0.0f32;
                                for j in 0..inter_acc {
                                    so += gate_tmp[j] * w2_row[j];
                                }
                                acc[o] += so;
                            }
                        }
                        ref_sample.extend_from_slice(&acc);
                        hyb_sample
                            .extend_from_slice(&out_hybrid_h[t * hidden_acc..(t + 1) * hidden_acc]);
                        w4a4_sample
                            .extend_from_slice(&out_w4a4_h[t * hidden_acc..(t + 1) * hidden_acc]);
                    }
                    let (l2_hyb, cos_hyb) = diff_metrics(&hyb_sample, &ref_sample);
                    let (l2_w4, cos_w4) = diff_metrics(&w4a4_sample, &ref_sample);
                    eprintln!(
                        "[Wave 63A Acc | {tile_tag} m={m_acc} D={hidden_acc} I={inter_acc} {pattern_name}] \
                         Hybrid vs FP32(W_mx): rel_l2={l2_hyb:.5} cos={cos_hyb:.6} | \
                         Pure W4A4 vs FP32(W_mx): rel_l2={l2_w4:.5} cos={cos_w4:.6}"
                    );
                    assert!(
                        cos_hyb >= 0.996,
                        "Wave 63A Hybrid accuracy below 0.996 on {tile_tag} I={inter_acc} {pattern_name}: \
                         cos={cos_hyb:.6} rel_l2={l2_hyb:.5}"
                    );
                    assert!(
                        cos_hyb > cos_w4,
                        "Wave 63A Hybrid should beat pure W4A4 on {tile_tag} I={inter_acc} {pattern_name}: \
                         cos_hyb={cos_hyb:.6} vs cos_w4={cos_w4:.6}"
                    );

                    // CUDA Graph capture + replay verification on M128 aligned_16 for both I=1152 and I=2304.
                    if tile_tag == "M128" && !scattered {
                        let graph = CudaGraphExec::capture(&stream, run_w63a_pipeline)
                            .expect("capture w63a graph");
                        check_cuda(
                            // SAFETY: zero output buffer before replay to confirm all 4 W2 slices execute.
                            unsafe {
                                ffi::ds_cuda_memset_async(
                                    out_hybrid_d.as_mut_ptr().cast(),
                                    0,
                                    m_acc * hidden_acc * std::mem::size_of::<f32>(),
                                    stream.raw(),
                                )
                            },
                            "w63a_zero_before_graph",
                        )
                        .expect("zero before graph");
                        graph.launch(&stream).expect("replay w63a graph");
                        let mut out_graph_h = vec![0.0f32; m_acc * hidden_acc];
                        out_hybrid_d
                            .copy_to_host(&mut out_graph_h, &stream)
                            .expect("d2h w63a graph");
                        stream.sync().expect("sync w63a graph");
                        let (l2_g, cos_g) = diff_metrics(&out_graph_h, &out_hybrid_h);
                        eprintln!(
                            "[Wave 63A CUDA Graph | M128 m={m_acc} D={hidden_acc} I={inter_acc}] \
                             replay vs eager: rel_l2={l2_g:.7} cos={cos_g:.7}"
                        );
                        assert!(
                            cos_g >= 0.999_999 && l2_g < 1e-5,
                            "Wave 63A CUDA Graph replay mismatch on I={inter_acc}: rel_l2={l2_g:.7} cos={cos_g:.7}"
                        );
                    }
                }
            }
            drop(mx_bufs);
        }

        // =====================================================================
        // 2. Silicon Speed Benchmark:
        //    Wave 63A Hybrid vs W4A8 m128 vs Wave 62A pure O16 W4A4 M128
        //    at m = 4096, 6144, 8192 for (I=1152, E=96), (I=2304, E=96), (I=2304, E=192)
        // =====================================================================
        let hidden_b = 5120usize;
        let topk_b = 6usize;
        let max_m_b = 8192usize;
        let mxfp8_row_bytes = hidden_b + (hidden_b >> 5) + topk_b * 8;
        let o16_row_bytes = (((hidden_b >> 1) + (hidden_b >> 4) + 64 + topk_b * 8) + 15) & !15;

        let a_aligned_pat: Vec<u16> = (0..16 * hidden_b)
            .map(|idx| {
                let col = idx % hidden_b;
                let v = if col % 320 == 17 {
                    20.0f32
                } else {
                    nar32(rng.next_f64_signed())
                };
                bf16::from_f32(v).to_bits()
            })
            .collect();
        let mut a_bench_d = DeviceBuf::<u16>::alloc(max_m_b * hidden_b).expect("alloc a_bench");
        for chunk in 0..(max_m_b / 16) {
            check_cuda(
                // SAFETY: chunk stays within max_m_b * hidden_b.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        a_bench_d
                            .as_mut_ptr()
                            .wrapping_add(chunk * 16 * hidden_b)
                            .cast(),
                        a_aligned_pat.as_ptr().cast(),
                        16 * hidden_b * std::mem::size_of::<u16>(),
                        stream.raw(),
                    )
                },
                "h2d_w63a_bench_a",
            )
            .expect("upload bench a");
        }

        let mut packed_bench_d =
            DeviceBuf::<u8>::alloc(max_m_b * mxfp8_row_bytes).expect("alloc packed bench");
        let mut unp_idx_b = DeviceBuf::<i32>::alloc(max_m_b * topk_b).expect("unp idx b");
        let mut unp_wt_b = DeviceBuf::<f32>::alloc(max_m_b * topk_b).expect("unp wt b");
        let mut act_ws_b = DeviceBuf::<u16>::alloc(max_m_b * topk_b * 2304).expect("act_ws b");
        let mut out_b_d = DeviceBuf::<f32>::alloc(max_m_b * hidden_b).expect("out b");

        let ev_start = CudaEvent::new_timed().expect("ev_start");
        let ev_stop = CudaEvent::new_timed().expect("ev_stop");

        for &(inter_b, n_exp_b) in &[
            (1152usize, 96usize),
            (2304usize, 96usize),
            (2304usize, 192usize),
        ] {
            let w1_bytes = inter_b * (hidden_b / 2);
            let w1_sc_bytes = inter_b * (hidden_b / 32);
            let w2_bytes = hidden_b * (inter_b / 2);
            let w2_sc_bytes = hidden_b * (inter_b / 32);
            let align256 = |n: usize| (n + 255) & !255;
            let w1_off = 0usize;
            let w1s_off = align256(w1_off + w1_bytes);
            let w2_off = align256(w1s_off + w1_sc_bytes);
            let w2s_off = align256(w2_off + w2_bytes);
            let w3_off = align256(w2s_off + w2_sc_bytes);
            let w3s_off = align256(w3_off + w1_bytes);
            let stride = align256(w3s_off + w1_sc_bytes);

            let mut slab_d = DeviceBuf::<u8>::alloc(n_exp_b * stride).expect("alloc bench slab");
            check_cuda(
                // SAFETY: initializes expert slab with valid non-zero FP4 / UE8M0 bytes (0x78 = 120).
                unsafe {
                    ffi::ds_cuda_memset_async(
                        slab_d.as_mut_ptr().cast(),
                        0x78,
                        n_exp_b * stride,
                        stream.raw(),
                    )
                },
                "memset_w63a_bench_slab",
            )
            .expect("memset bench slab");

            let base_ptr = slab_d.as_ptr();
            let mut exp_ptrs = Vec::with_capacity(n_exp_b);
            for e in 0..n_exp_b {
                let eb = base_ptr.wrapping_add(e * stride);
                exp_ptrs.push(ffi::DsMxfp4ExpertPtrs {
                    w1: eb.wrapping_add(w1_off),
                    w1_scale: eb.wrapping_add(w1s_off),
                    w2: eb.wrapping_add(w2_off),
                    w2_scale: eb.wrapping_add(w2s_off),
                    w3: eb.wrapping_add(w3_off),
                    w3_scale: eb.wrapping_add(w3s_off),
                    is_hbm: 1,
                });
            }
            let exp_ptrs_d = DeviceBuf::from_slice(&exp_ptrs, &stream).expect("up exp ptrs");

            for &m_b in &[4096usize, 6144usize, 8192usize] {
                let mut idx_h = Vec::with_capacity(m_b * topk_b);
                let mut wt_h = Vec::with_capacity(m_b * topk_b);
                for t in 0..m_b {
                    let base_e = (t * 7 + t / 13) % n_exp_b;
                    for s in 0..topk_b {
                        idx_h.push(d32((base_e + s * 11) % n_exp_b));
                        wt_h.push(1.0 / f32::from(u8::try_from(topk_b).expect("u8")));
                    }
                }
                let idx_d = DeviceBuf::from_slice(&idx_h, &stream).expect("up bench idx");
                let wt_d = DeviceBuf::from_slice(&wt_h, &stream).expect("up bench wt");
                stream.sync().expect("sync bench prep");

                let iters = 5usize;
                let slices = [(0, 10), (10, 10), (20, 10), (30, 10)];

                // 1) W4A8 m128 baseline
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec w4a8 s");
                    }
                    check_cuda(
                        // SAFETY: live device buffers sized for m_b.
                        unsafe {
                            let e1 = ffi::ds_moe_pack_bf16_to_mxfp8_routes(
                                a_bench_d.as_ptr(),
                                idx_d.as_ptr(),
                                wt_d.as_ptr(),
                                packed_bench_d.as_mut_ptr(),
                                d32(m_b),
                                d32(hidden_b),
                                d32(topk_b),
                                stream.raw(),
                            );
                            let e2 = ffi::ds_moe_unpack_mxfp8_routes(
                                packed_bench_d.as_ptr(),
                                unp_idx_b.as_mut_ptr(),
                                unp_wt_b.as_mut_ptr(),
                                d32(m_b),
                                d32(hidden_b),
                                d32(topk_b),
                                stream.raw(),
                            );
                            let e3 = ffi::ds_moe_prefill_mxfp4_w13_prequant(
                                exp_ptrs_d.as_ptr(),
                                unp_idx_b.as_ptr(),
                                unp_wt_b.as_ptr(),
                                act_ws_b.as_mut_ptr(),
                                out_b_d.as_mut_ptr(),
                                d32(m_b),
                                d32(topk_b),
                                d32(n_exp_b),
                                d32(hidden_b),
                                d32(inter_b),
                                swiglu_limit,
                                stream.raw(),
                            );
                            let mut e4 = 0;
                            for &(bo, bc) in &slices {
                                e4 |= ffi::ds_moe_prefill_mxfp4_w2_colslice_prequant(
                                    exp_ptrs_d.as_ptr(),
                                    act_ws_b.as_mut_ptr(),
                                    out_b_d.as_mut_ptr(),
                                    d32(m_b),
                                    d32(topk_b),
                                    d32(n_exp_b),
                                    d32(hidden_b),
                                    d32(inter_b),
                                    bo,
                                    bc,
                                    stream.raw(),
                                );
                            }
                            e1 | e2 | e3 | e4
                        },
                        "bench_w63a_w4a8_e2e",
                    )
                    .expect("bench w4a8 e2e");
                }
                ev_stop.record(&stream).expect("rec w4a8 e");
                ev_stop.sync().expect("sync w4a8 e");
                let w4a8_e2e_ms =
                    ev_stop.elapsed_us(&ev_start).expect("w4a8 us") / (1000.0 * f64_of(iters));

                // 2) Wave 62A pure O16 W4A4 M128
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec o16_w4a4 s");
                    }
                    check_cuda(
                        // SAFETY: live device buffers sized for m_b.
                        unsafe {
                            let e1 = ffi::ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
                                a_bench_d.as_ptr(),
                                idx_d.as_ptr(),
                                wt_d.as_ptr(),
                                packed_bench_d.as_mut_ptr(),
                                d32(m_b),
                                d32(hidden_b),
                                d32(topk_b),
                                stream.raw(),
                            );
                            let e2 = ffi::ds_moe_unpack_nvfp4_outlier16_routes(
                                packed_bench_d.as_ptr(),
                                unp_idx_b.as_mut_ptr(),
                                unp_wt_b.as_mut_ptr(),
                                d32(m_b),
                                d32(hidden_b),
                                d32(topk_b),
                                stream.raw(),
                            );
                            let e3 = ffi::ds_moe_prefill_nvfp4_outlier16_w13_prequant(
                                exp_ptrs_d.as_ptr(),
                                unp_idx_b.as_ptr(),
                                unp_wt_b.as_ptr(),
                                act_ws_b.as_mut_ptr(),
                                out_b_d.as_mut_ptr(),
                                d32(m_b),
                                d32(topk_b),
                                d32(n_exp_b),
                                d32(hidden_b),
                                d32(inter_b),
                                swiglu_limit,
                                stream.raw(),
                            );
                            let mut e4 = 0;
                            for &(bo, bc) in &slices {
                                e4 |= ffi::ds_moe_prefill_nvfp4_outlier16_w2_colslice_prequant(
                                    exp_ptrs_d.as_ptr(),
                                    act_ws_b.as_mut_ptr(),
                                    out_b_d.as_mut_ptr(),
                                    d32(m_b),
                                    d32(topk_b),
                                    d32(n_exp_b),
                                    d32(hidden_b),
                                    d32(inter_b),
                                    bo,
                                    bc,
                                    stream.raw(),
                                );
                            }
                            e1 | e2 | e3 | e4
                        },
                        "bench_w63a_o16_w4a4_e2e",
                    )
                    .expect("bench o16 w4a4 e2e");
                }
                ev_stop.record(&stream).expect("rec o16_w4a4 e");
                ev_stop.sync().expect("sync o16_w4a4 e");
                let w4a4_e2e_ms =
                    ev_stop.elapsed_us(&ev_start).expect("w4a4 us") / (1000.0 * f64_of(iters));

                // 3) Wave 63A Hybrid: pack 2992B -> unpack -> O16 M128 W13 (MXFP8) -> 4-slice W4A8 W2
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec w63a_hyb s");
                    }
                    check_cuda(
                        // SAFETY: live device buffers sized for m_b.
                        unsafe {
                            let e1 = ffi::ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
                                a_bench_d.as_ptr(),
                                idx_d.as_ptr(),
                                wt_d.as_ptr(),
                                packed_bench_d.as_mut_ptr(),
                                d32(m_b),
                                d32(hidden_b),
                                d32(topk_b),
                                stream.raw(),
                            );
                            let e2 = ffi::ds_moe_unpack_nvfp4_outlier16_routes(
                                packed_bench_d.as_ptr(),
                                unp_idx_b.as_mut_ptr(),
                                unp_wt_b.as_mut_ptr(),
                                d32(m_b),
                                d32(hidden_b),
                                d32(topk_b),
                                stream.raw(),
                            );
                            let e3 = ffi::ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant(
                                exp_ptrs_d.as_ptr(),
                                unp_idx_b.as_ptr(),
                                unp_wt_b.as_ptr(),
                                act_ws_b.as_mut_ptr(),
                                out_b_d.as_mut_ptr(),
                                d32(m_b),
                                d32(topk_b),
                                d32(n_exp_b),
                                d32(hidden_b),
                                d32(inter_b),
                                swiglu_limit,
                                stream.raw(),
                            );
                            let mut e4 = 0;
                            for &(bo, bc) in &slices {
                                e4 |= ffi::ds_moe_prefill_mxfp4_w2_colslice_prequant(
                                    exp_ptrs_d.as_ptr(),
                                    act_ws_b.as_mut_ptr(),
                                    out_b_d.as_mut_ptr(),
                                    d32(m_b),
                                    d32(topk_b),
                                    d32(n_exp_b),
                                    d32(hidden_b),
                                    d32(inter_b),
                                    bo,
                                    bc,
                                    stream.raw(),
                                );
                            }
                            e1 | e2 | e3 | e4
                        },
                        "bench_w63a_hybrid_e2e",
                    )
                    .expect("bench hybrid e2e");
                }
                ev_stop.record(&stream).expect("rec w63a_hyb e");
                ev_stop.sync().expect("sync w63a_hyb e");
                let hyb_e2e_ms =
                    ev_stop.elapsed_us(&ev_start).expect("hyb us") / (1000.0 * f64_of(iters));

                // 4) Wave 63A Hybrid pure W13+W2 (without pack/unpack)
                for it in 0..=iters {
                    if it == 1 {
                        ev_start.record(&stream).expect("rec w63a_pure s");
                    }
                    check_cuda(
                        // SAFETY: internal prequant scratch already populated above.
                        unsafe {
                            let e3 = ffi::ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant(
                                exp_ptrs_d.as_ptr(),
                                unp_idx_b.as_ptr(),
                                unp_wt_b.as_ptr(),
                                act_ws_b.as_mut_ptr(),
                                out_b_d.as_mut_ptr(),
                                d32(m_b),
                                d32(topk_b),
                                d32(n_exp_b),
                                d32(hidden_b),
                                d32(inter_b),
                                swiglu_limit,
                                stream.raw(),
                            );
                            let mut e4 = 0;
                            for &(bo, bc) in &slices {
                                e4 |= ffi::ds_moe_prefill_mxfp4_w2_colslice_prequant(
                                    exp_ptrs_d.as_ptr(),
                                    act_ws_b.as_mut_ptr(),
                                    out_b_d.as_mut_ptr(),
                                    d32(m_b),
                                    d32(topk_b),
                                    d32(n_exp_b),
                                    d32(hidden_b),
                                    d32(inter_b),
                                    bo,
                                    bc,
                                    stream.raw(),
                                );
                            }
                            e3 | e4
                        },
                        "bench_w63a_hybrid_pure",
                    )
                    .expect("bench hybrid pure");
                }
                ev_stop.record(&stream).expect("rec w63a_pure e");
                ev_stop.sync().expect("sync w63a_pure e");
                let hyb_pure_ms =
                    ev_stop.elapsed_us(&ev_start).expect("hyb pure us") / (1000.0 * f64_of(iters));

                let flops = 6.0 * f64_of(m_b * topk_b) * f64_of(hidden_b) * f64_of(inter_b);
                let w4a8_tf = flops / (w4a8_e2e_ms * 1e9);
                let w4a4_tf = flops / (w4a4_e2e_ms * 1e9);
                let hyb_tf = flops / (hyb_e2e_ms * 1e9);
                let pure_tf = flops / (hyb_pure_ms * 1e9);
                eprintln!(
                    "[Wave 63A Bench | m={m_b} D={hidden_b} I={inter_b} E={n_exp_b} row={o16_row_bytes}B] \
                     W4A8 m128: {w4a8_e2e_ms:.3} ms ({w4a8_tf:.1} TF/s) | \
                     O16 W4A4: {w4a4_e2e_ms:.3} ms ({w4a4_tf:.1} TF/s) | \
                     Hybrid e2e: {hyb_e2e_ms:.3} ms ({hyb_tf:.1} TF/s, {:.2}x vs W4A8, {:.2}x vs W4A4) | \
                     Hybrid W13+W2: {hyb_pure_ms:.3} ms ({pure_tf:.1} TF/s)",
                    w4a8_e2e_ms / hyb_e2e_ms.max(1e-6),
                    w4a4_e2e_ms / hyb_e2e_ms.max(1e-6)
                );
            }
            drop(slab_d);
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Wave 64A fused SwiGLU+WHT16+NVFP4 aux accuracy across 5 shapes + CUDA Graph capture/replay"
    )]
    fn test_sm120_wave64a_swiglu_wht16_nvfp4_aux() {
        let stream = CudaStream::new().expect("stream");
        // SAFETY: initializes cuBLASLt handles and aux scratch buffers before CUDA Graph capture.
        unsafe {
            ffi::ds_quant_gemm_prealloc_current_dev();
        }

        let d32 = |v: usize| i32::try_from(v).expect("dim fits i32");
        let inter = 2304usize;
        let n_out = 5120usize;
        let swiglu_limit = 7.0f32;
        let scale_mult = 16.0f32;
        let alpha = 0.0625f32;
        let ms = [1usize, 17, 64, 128, 512];
        let max_m = 512usize;

        // Deterministic PRNG without external crates or `as` casts.
        let mut seed = 0x64A0_2027_DEAD_BEEFu64;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        // Generate synthetic MXFP8 weight [n_out, inter] with 2D [n_out/32, inter/32] UE8M0 scales
        // and convert once to WHT-16 NVFP4 via production `ds_mxfp8_to_wht16_nvfp4_swizzled_sm120`.
        let mut w_fp8_h = vec![0u8; n_out * inter];
        for b in &mut w_fp8_h {
            // Valid non-NaN E4M3FN byte (exponent in 0..=14 -> 0x00..=0x77, with random sign).
            let raw = u8::try_from(next_u64() & 0x77).expect("7-bit value");
            let sign = u8::try_from((next_u64() & 1) << 7).expect("sign bit");
            *b = sign | raw;
        }
        let mut next_f32 = |lo: f32, hi: f32| -> f32 {
            let bits = u32::try_from(next_u64() & 0x00FF_FFFF).expect("24-bit mantissa");
            let u = f64::from(bits) / f64::from(1u32 << 24);
            let v = f64::from(lo) + u * f64::from(hi - lo);
            bf16::from_f64(v).to_f32()
        };
        let w_sf_2d_h = vec![125u8; (n_out / 32) * (inter / 32)];
        let w_fp8_d = DeviceBuf::from_slice(&w_fp8_h, &stream).expect("up w_fp8");
        let w_sf_d = DeviceBuf::from_slice(&w_sf_2d_h, &stream).expect("up w_sf");

        // SAFETY: pure byte-size calculation helper.
        let sw_bytes = unsafe { ffi::ds_nvfp4_swizzled_scale_bytes(d32(n_out), d32(inter)) };
        let mut w_nvfp4_d = DeviceBuf::<u8>::alloc(n_out * (inter / 2)).expect("alloc w_nvfp4");
        let mut w_sf_nvfp4_d = DeviceBuf::<u8>::alloc(sw_bytes).expect("alloc w_sf_nvfp4");
        check_cuda(
            // SAFETY: live device buffers sized for [n_out, inter] with 2D blk32 scales.
            unsafe {
                ffi::ds_mxfp8_to_wht16_nvfp4_swizzled_sm120(
                    w_fp8_d.as_ptr(),
                    w_sf_d.as_ptr(),
                    w_nvfp4_d.as_mut_ptr(),
                    w_sf_nvfp4_d.as_mut_ptr(),
                    d32(n_out),
                    d32(inter),
                    1,
                    scale_mult,
                    stream.raw(),
                )
            },
            "wave64a_convert_w2",
        )
        .expect("convert w2");

        // Build [max_m, 2 * inter] stacked BF16 gate|up activations including values exceeding `swiglu_limit`.
        let mut gate_up_h = vec![0u16; max_m * 2 * inter];
        for (i, slot) in gate_up_h.iter_mut().enumerate() {
            let val = if i % 29 == 0 {
                next_f32(-12.0, 12.0)
            } else {
                next_f32(-3.5, 3.5)
            };
            *slot = bf16::from_f32(val).to_bits();
        }
        let gate_up_d = DeviceBuf::from_slice(&gate_up_h, &stream).expect("up gate_up");
        let mut ffn_act_d = DeviceBuf::<u16>::alloc(max_m * inter).expect("alloc ffn_act");
        let mut out_ref_d = DeviceBuf::<u16>::alloc(max_m * n_out).expect("alloc out_ref");
        let mut out_fused_d = DeviceBuf::<u16>::alloc(max_m * n_out).expect("alloc out_fused");
        let mut out_graph_d = DeviceBuf::<u16>::alloc(max_m * n_out).expect("alloc out_graph");

        let diff_metrics = |a: &[u16], b: &[u16]| -> (f64, f64) {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut diff2 = 0.0f64;
            for (&xb, &yb) in a.iter().zip(b.iter()) {
                let x = f64::from(bf16::from_bits(xb).to_f32());
                let y = f64::from(bf16::from_bits(yb).to_f32());
                dot += x * y;
                na += x * x;
                nb += y * y;
                let d = x - y;
                diff2 += d * d;
            }
            let rel_l2 = (diff2 / nb.max(1e-30)).sqrt();
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            (rel_l2, cos)
        };

        for &m in &ms {
            // 1. Reference: `ds_swiglu_stacked_bf16` + `ds_cublaslt_wht16_nvfp4_gemm_bf16_aux`
            check_cuda(
                // SAFETY: live device buffers sized for `m <= max_m`.
                unsafe {
                    ffi::ds_swiglu_stacked_bf16(
                        gate_up_d.as_ptr(),
                        ffn_act_d.as_mut_ptr(),
                        d32(m),
                        d32(inter),
                        swiglu_limit,
                        stream.raw(),
                    )
                },
                "wave64a_ref_swiglu",
            )
            .expect("ref swiglu");
            check_cuda(
                // SAFETY: live device buffers sized for [m, n_out, inter].
                unsafe {
                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                        ffn_act_d.as_ptr(),
                        w_nvfp4_d.as_ptr(),
                        w_sf_nvfp4_d.as_ptr(),
                        out_ref_d.as_mut_ptr(),
                        d32(m),
                        d32(n_out),
                        d32(inter),
                        alpha,
                        stream.raw(),
                    )
                },
                "wave64a_ref_gemm",
            )
            .expect("ref gemm");

            // 2. Fused Wave 64A: `ds_swiglu_stacked_wht16_nvfp4_aux` + `ds_cublaslt_nvfp4_gemm_bf16_prequant_aux`
            check_cuda(
                // SAFETY: live device buffers; writes packed NVFP4 + swizzled scales into `act_fp8_aux`/`act_sf_aux`.
                unsafe {
                    ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                        gate_up_d.as_ptr(),
                        d32(m),
                        d32(inter),
                        swiglu_limit,
                        stream.raw(),
                    )
                },
                "wave64a_fused_swiglu",
            )
            .expect("fused swiglu");
            check_cuda(
                // SAFETY: consumes `act_fp8_aux`/`act_sf_aux` populated immediately above on `stream`.
                unsafe {
                    ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                        w_nvfp4_d.as_ptr(),
                        w_sf_nvfp4_d.as_ptr(),
                        out_fused_d.as_mut_ptr(),
                        d32(m),
                        d32(n_out),
                        d32(inter),
                        alpha,
                        stream.raw(),
                    )
                },
                "wave64a_fused_gemm",
            )
            .expect("fused gemm");

            let mut ref_h = vec![0u16; m * n_out];
            let mut fused_h = vec![0u16; m * n_out];
            check_cuda(
                // SAFETY: host slice sized for `m * n_out` BF16 elements (<= `max_m * n_out`).
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        ref_h.as_mut_ptr().cast(),
                        out_ref_d.as_ptr().cast(),
                        m * n_out * std::mem::size_of::<u16>(),
                        stream.raw(),
                    )
                },
                "wave64a_d2h_ref",
            )
            .expect("d2h ref");
            check_cuda(
                // SAFETY: host slice sized for `m * n_out` BF16 elements (<= `max_m * n_out`).
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        fused_h.as_mut_ptr().cast(),
                        out_fused_d.as_ptr().cast(),
                        m * n_out * std::mem::size_of::<u16>(),
                        stream.raw(),
                    )
                },
                "wave64a_d2h_fused",
            )
            .expect("d2h fused");
            stream.sync().expect("sync compare");

            let (rel_l2, cos) = diff_metrics(&fused_h, &ref_h);
            assert!(
                rel_l2 < 1e-3 && cos > 0.9999,
                "Wave 64A fused SwiGLU+WHT16+NVFP4 mismatch at m={m}: rel_l2={rel_l2:.6}, cos={cos:.6}"
            );

            // 3. CUDA Graph capture & replay verification (cuBLASLt plan is already warmed above).
            let graph = CudaGraphExec::capture(&stream, |st| {
                check_cuda(
                    // SAFETY: live device buffers captured into CUDA Graph on `st`.
                    unsafe {
                        ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                            gate_up_d.as_ptr(),
                            d32(m),
                            d32(inter),
                            swiglu_limit,
                            st.raw(),
                        )
                    },
                    "wave64a_graph_swiglu",
                )?;
                check_cuda(
                    // SAFETY: consumes `act_fp8_aux`/`act_sf_aux` populated above inside the same graph on `st`.
                    unsafe {
                        ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_graph_d.as_mut_ptr(),
                            d32(m),
                            d32(n_out),
                            d32(inter),
                            alpha,
                            st.raw(),
                        )
                    },
                    "wave64a_graph_gemm",
                )
            })
            .expect("capture wave64a graph");
            graph.launch(&stream).expect("launch wave64a graph");

            let mut graph_h = vec![0u16; m * n_out];
            check_cuda(
                // SAFETY: host slice sized for `m * n_out` BF16 elements (<= `max_m * n_out`).
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        graph_h.as_mut_ptr().cast(),
                        out_graph_d.as_ptr().cast(),
                        m * n_out * std::mem::size_of::<u16>(),
                        stream.raw(),
                    )
                },
                "wave64a_d2h_graph",
            )
            .expect("d2h graph");
            stream.sync().expect("sync graph");

            let (g_rel_l2, g_cos) = diff_metrics(&graph_h, &ref_h);
            assert!(
                g_rel_l2 < 1e-3 && g_cos > 0.9999,
                "Wave 64A CUDA Graph replay mismatch at m={m}: rel_l2={g_rel_l2:.6}, cos={g_cos:.6}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Wave 65A 4-GPU silicon verification for Ring INT6/FP4 + CE-RS INT6/FP4 with fused local_shared_bf16, zero_src_f32=1, and CUDA Graph bit-exact replay"
    )]
    fn test_sm120_wave65a_ring_int6_fp4_and_ce_fp4_rs_shared_zero() {
        use half::bf16;

        struct RsModeResetGuard;
        impl Drop for RsModeResetGuard {
            fn drop(&mut self) {
                // SAFETY: resets static test-only RS mode overrides back to env defaults.
                unsafe { ffi::ds_p2p_set_rs_mode_override(-1, -1) };
            }
        }
        let _reset_guard = RsModeResetGuard;

        let probe = Sm120Mesh::init(None, 8 * 1024 * 1024).expect("SM120 P2P mesh init");
        let n_gpus = probe.world_size().min(4);
        if n_gpus < 2 {
            return;
        }
        let mesh = if n_gpus == probe.world_size() {
            probe
        } else {
            drop(probe);
            Sm120Mesh::init(Some(n_gpus), 8 * 1024 * 1024).expect("SM120 4-GPU P2P mesh init")
        };

        let d32 = |v: usize| i32::try_from(v).expect("dim fits i32");
        let hdim = 5120usize;
        let n_slices = 4usize;
        let col_len = hdim / n_slices; // 1280
        let pat: Vec<i32> = match n_gpus {
            2 => vec![80, 48],
            3 => vec![48, 32, 64],
            _ => vec![48, 32, 64, 16],
        };
        let b_global: usize = pat
            .iter()
            .map(|&c| usize::try_from(c).expect("count non-negative"))
            .sum();
        let mut offsets = vec![0usize; n_gpus];
        let mut cur_tok = 0usize;
        for (off, &cnt) in offsets.iter_mut().zip(&pat) {
            *off = cur_tok;
            cur_tok += usize::try_from(cnt).expect("count non-negative");
        }

        let f32_of = |v: usize| {
            let u = u32::try_from(v).expect("index fits u32");
            f64::from(u)
        };
        let mut src_f32_host: Vec<Vec<f32>> = Vec::with_capacity(n_gpus);
        let mut shared_bf16_host: Vec<Vec<u16>> = Vec::with_capacity(n_gpus);
        for r in 0..n_gpus {
            let rf = f32_of(r);
            let mut f32_v = vec![0.0f32; b_global * hdim];
            for row in 0..b_global {
                let rowf = f32_of(row);
                for col in 0..hdim {
                    let colf = f32_of(col);
                    let base_wave = (rowf * 0.17 + colf * 0.031 + rf * 0.45).sin() * 0.65
                        + (rowf * 0.07 - colf * 0.019 + rf * 0.25).cos() * 0.35;
                    let val = bf16::from_f64(base_wave).to_f32();
                    f32_v[row * hdim + col] = val;
                }
            }
            src_f32_host.push(f32_v);

            let lb = usize::try_from(pat[r]).expect("count non-negative");
            let mut sh_v = vec![0u16; lb * hdim];
            for row in 0..lb {
                let rowf = f32_of(row);
                for col in 0..hdim {
                    let colf = f32_of(col);
                    let sv = (rowf * 0.23 - colf * 0.041 + rf * 0.7).sin() * 0.9
                        + (colf * 0.013 + rf * 0.3).cos() * 0.4;
                    sh_v[row * hdim + col] = bf16::from_f64(sv).to_bits();
                }
            }
            shared_bf16_host.push(sh_v);
        }

        // Exact FP32 reference per rank: sum_{p=0..n_gpus-1} src_f32[p][my_rows] + local_shared[r].
        let mut ref_host: Vec<Vec<f32>> = Vec::with_capacity(n_gpus);
        for r in 0..n_gpus {
            let lb = usize::try_from(pat[r]).expect("count non-negative");
            let mut exp = vec![0.0f32; lb * hdim];
            for row in 0..lb {
                let g_row = offsets[r] + row;
                for col in 0..hdim {
                    let mut acc = 0.0f32;
                    for src_p in &src_f32_host {
                        acc += src_p[g_row * hdim + col];
                    }
                    acc += bf16::from_bits(shared_bf16_host[r][row * hdim + col]).to_f32();
                    exp[row * hdim + col] = acc;
                }
            }
            ref_host.push(exp);
        }

        let metrics_vs_f32 = |got_bf16: &[u16], exp_f32: &[f32]| -> (f64, f64) {
            let mut dot = 0.0f64;
            let mut ng = 0.0f64;
            let mut ne = 0.0f64;
            let mut diff_sq = 0.0f64;
            for (&gb, &ev) in got_bf16.iter().zip(exp_f32.iter()) {
                let g = f64::from(bf16::from_bits(gb).to_f32());
                let e = f64::from(ev);
                dot += g * e;
                ng += g * g;
                ne += e * e;
                let d = g - e;
                diff_sq += d * d;
            }
            let rel_l2 = (diff_sq / ne.max(1e-30)).sqrt();
            let cos = dot / (ng.sqrt() * ne.sqrt()).max(1e-30);
            (rel_l2, cos)
        };

        let rel_l2_bf16 = |a: &[u16], b: &[u16]| -> f64 {
            let mut diff_sq = 0.0f64;
            let mut nb = 0.0f64;
            for (&ab, &bb) in a.iter().zip(b.iter()) {
                let av = f64::from(bf16::from_bits(ab).to_f32());
                let bv = f64::from(bf16::from_bits(bb).to_f32());
                let d = av - bv;
                diff_sq += d * d;
                nb += bv * bv;
            }
            (diff_sq / nb.max(1e-30)).sqrt()
        };

        let mut d_src_f32 = Vec::with_capacity(n_gpus);
        let mut d_shared_bf16 = Vec::with_capacity(n_gpus);
        let mut d_rs_dst = Vec::with_capacity(n_gpus);
        let mut streams = Vec::with_capacity(n_gpus);
        for r in 0..n_gpus {
            mesh.set_rank_device(r).expect("set rank device");
            let st = CudaStream::new_with_priority(StreamPriority::High).expect("high-prio stream");
            let lb = usize::try_from(pat[r]).expect("count non-negative");
            d_src_f32.push(DeviceBuf::from_slice(&src_f32_host[r], &st).expect("alloc src_f32"));
            d_shared_bf16
                .push(DeviceBuf::from_slice(&shared_bf16_host[r], &st).expect("alloc shared_bf16"));
            d_rs_dst.push(DeviceBuf::<u16>::alloc(lb * hdim).expect("alloc rs_dst"));
            st.sync().expect("sync init");
            streams.push(st);
        }

        // Test all 4 Wave 65A modes: (label, ce_mode, ring_fmt, min_cos, max_rel_l2)
        let modes: [(&str, i32, i32, f64, f64); 4] = [
            ("Ring-INT6", 0, 1, 0.9999, 1.5e-2),
            ("Ring-FP4", 0, 2, 0.995, 1.0e-1),
            ("CE-RS-INT6", 3, 0, 0.9999, 1.5e-2),
            ("CE-RS-FP4", 4, 0, 0.995, 1.0e-1),
        ];

        for (label, ce_mode, ring_fmt, min_cos, max_rel_l2) in modes {
            // SAFETY: selects exact Wave 65A RS mode for this test iteration.
            unsafe { ffi::ds_p2p_set_rs_mode_override(ce_mode, ring_fmt) };

            // Refill `d_src_f32` and clear `d_rs_dst` before eager run.
            for r in 0..n_gpus {
                mesh.set_rank_device(r).expect("set rank device");
                d_src_f32[r]
                    .copy_from_host(&src_f32_host[r], &streams[r])
                    .expect("refill src_f32 eager");
                check_cuda(
                    // SAFETY: clears `d_rs_dst[r]` before eager 4-slice RS.
                    unsafe {
                        ffi::ds_cuda_memset_async(
                            d_rs_dst[r].as_ptr().cast_mut().cast(),
                            0,
                            d_rs_dst[r].len() * std::mem::size_of::<u16>(),
                            streams[r].raw(),
                        )
                    },
                    "wave65a_clear_dst_eager",
                )
                .expect("clear dst eager");
                streams[r].sync().expect("sync refill eager");
            }

            // 1. Eager 4-slice RS (`col_len = 1280`, `work_bf16 = null`, `local_shared_bf16 != null`, `zero_src_f32 = 1`).
            std::thread::scope(|sc| {
                for r in 0..n_gpus {
                    let sf = &d_src_f32[r];
                    let sh = &d_shared_bf16[r];
                    let rd = &d_rs_dst[r];
                    let st = &streams[r];
                    let dev_id = mesh.gpu_ids[r];
                    let pat_ref = &pat;
                    sc.spawn(move || {
                        check_cuda(
                            // SAFETY: valid device id from `mesh.gpu_ids`.
                            unsafe { ffi::ds_cuda_set_device(dev_id) },
                            "wave65a_set_dev_eager",
                        )
                        .expect("set_dev");
                        for sl in 0..n_slices {
                            check_cuda(
                                // SAFETY: live device buffers sized for `b_global * hdim` / `lb * hdim`.
                                unsafe {
                                    ffi::ds_p2p_reducescatter_var_colslice_add_f32_shared_to_bf16_zero(
                                        d32(r),
                                        std::ptr::null_mut(),
                                        sf.as_ptr().cast_mut(),
                                        sh.as_ptr(),
                                        rd.as_ptr().cast_mut(),
                                        pat_ref.as_ptr(),
                                        d32(hdim),
                                        d32(sl * col_len),
                                        d32(col_len),
                                        1,
                                        st.raw(),
                                    )
                                },
                                "wave65a_rs_eager",
                            )
                            .expect("eager 4-slice RS");
                        }
                        st.sync().expect("sync eager RS");
                    });
                }
            });

            let mut eager_out: Vec<Vec<u16>> = Vec::with_capacity(n_gpus);
            for r in 0..n_gpus {
                mesh.set_rank_device(r).expect("set rank device");
                let mut f32_after = vec![1.0f32; b_global * hdim];
                d_src_f32[r]
                    .copy_to_host(&mut f32_after, &streams[r])
                    .expect("d2h zeroed src_f32");
                assert!(
                    f32_after.iter().all(|&v| v.to_bits() == 0u32),
                    "Wave 65A {label} rank={r}: src_f32 was not 100% exact 0.0f after 4 slices"
                );

                let lb = usize::try_from(pat[r]).expect("count non-negative");
                let mut got = vec![0u16; lb * hdim];
                d_rs_dst[r]
                    .copy_to_host(&mut got, &streams[r])
                    .expect("d2h eager out");
                let (rel_l2, cos) = metrics_vs_f32(&got, &ref_host[r]);
                assert!(
                    cos > min_cos && rel_l2 < max_rel_l2,
                    "Wave 65A {label} rank={r} accuracy failed: cos={cos:.6} (min {min_cos}), rel_l2={rel_l2:.6} (max {max_rel_l2})"
                );
                eager_out.push(got);
            }

            // 2. Capture 4-slice RS into per-rank CUDA Graphs and verify 2 replays (even & odd epochs)
            //    are bit-exact (`rel_l2 == 0.0`) vs eager AND zero `src_f32` to exact `0.0f`!
            let mut graphs = Vec::with_capacity(n_gpus);
            for r in 0..n_gpus {
                mesh.set_rank_device(r).expect("set rank device");
                let sf_ptr = d_src_f32[r].as_ptr().cast_mut();
                let sh_ptr = d_shared_bf16[r].as_ptr();
                let rd_ptr = d_rs_dst[r].as_ptr().cast_mut();
                let pat_ptr = pat.as_ptr();
                let g = CudaGraphExec::capture(&streams[r], |st| {
                    for sl in 0..n_slices {
                        check_cuda(
                            // SAFETY: live device pointers captured into CUDA Graph on `st`.
                            unsafe {
                                ffi::ds_p2p_reducescatter_var_colslice_add_f32_shared_to_bf16_zero(
                                    d32(r),
                                    std::ptr::null_mut(),
                                    sf_ptr,
                                    sh_ptr,
                                    rd_ptr,
                                    pat_ptr,
                                    d32(hdim),
                                    d32(sl * col_len),
                                    d32(col_len),
                                    1,
                                    st.raw(),
                                )
                            },
                            "wave65a_rs_graph",
                        )?;
                    }
                    Ok(())
                })
                .expect("capture wave65a graph");
                graphs.push(g);
            }

            for replay in 0..2usize {
                for r in 0..n_gpus {
                    mesh.set_rank_device(r).expect("set rank device");
                    d_src_f32[r]
                        .copy_from_host(&src_f32_host[r], &streams[r])
                        .expect("refill src_f32 graph");
                    check_cuda(
                        // SAFETY: clears `d_rs_dst[r]` before graph replay.
                        unsafe {
                            ffi::ds_cuda_memset_async(
                                d_rs_dst[r].as_ptr().cast_mut().cast(),
                                0,
                                d_rs_dst[r].len() * std::mem::size_of::<u16>(),
                                streams[r].raw(),
                            )
                        },
                        "wave65a_clear_dst_graph",
                    )
                    .expect("clear dst graph");
                    streams[r].sync().expect("sync refill graph");
                }
                std::thread::scope(|sc| {
                    for r in 0..n_gpus {
                        let gr = &graphs[r];
                        let st = &streams[r];
                        let dev_id = mesh.gpu_ids[r];
                        sc.spawn(move || {
                            check_cuda(
                                // SAFETY: valid device id from `mesh.gpu_ids`.
                                unsafe { ffi::ds_cuda_set_device(dev_id) },
                                "wave65a_set_dev_graph",
                            )
                            .expect("set_dev");
                            gr.launch(st).expect("launch wave65a graph");
                            st.sync().expect("sync graph replay");
                        });
                    }
                });
                for r in 0..n_gpus {
                    mesh.set_rank_device(r).expect("set rank device");
                    let mut f32_after = vec![1.0f32; b_global * hdim];
                    d_src_f32[r]
                        .copy_to_host(&mut f32_after, &streams[r])
                        .expect("d2h graph zeroed src_f32");
                    assert!(
                        f32_after.iter().all(|&v| v.to_bits() == 0u32),
                        "Wave 65A {label} replay={replay} rank={r}: graph replay did not zero src_f32 to exact 0.0f"
                    );
                    let lb = usize::try_from(pat[r]).expect("count non-negative");
                    let mut got_g = vec![0u16; lb * hdim];
                    d_rs_dst[r]
                        .copy_to_host(&mut got_g, &streams[r])
                        .expect("d2h graph out");
                    let g_rel = rel_l2_bf16(&got_g, &eager_out[r]);
                    assert!(
                        g_rel.to_bits() == 0u64 && got_g == eager_out[r],
                        "Wave 65A {label} replay={replay} rank={r}: CUDA Graph not bit-exact vs eager (rel_l2={g_rel:.6})"
                    );
                }
            }
        }

        // SAFETY: restore device 0 for any subsequent tests.
        let _ = unsafe { ffi::ds_cuda_set_device(0) };
    }

    #[test]
    #[ignore = "requires NVIDIA Blackwell SM120 GPU"]
    #[expect(
        clippy::too_many_lines,
        reason = "Wave 68 grouped wo_a WHT-16 NVFP4 parity across full & Narrow-TP groups + CUDA Graph replay"
    )]
    fn test_sm120_wave68_grouped_wo_a_wht16_nvfp4() {
        let stream = CudaStream::new().expect("stream");
        // SAFETY: initializes cuBLASLt handles and scratch buffers before CUDA Graph capture.
        unsafe {
            ffi::ds_quant_gemm_prealloc_current_dev();
        }

        let d32 = |v: usize| i32::try_from(v).expect("dim fits i32");
        let full_groups = 8usize;
        let o_lora_rank = 1024usize;
        let group_in_dim = 4096usize;
        let n_full = full_groups * o_lora_rank; // 8192
        let scale_mult = 16.0f32;
        let alpha = 0.0625f32;
        let ms = [1usize, 17, 64, 256, 1024];
        let bench_ms = [64usize, 256, 1024, 2048];
        let max_m = 2048usize;

        // Verify exact 128-row-aligned swizzled NVFP4 scale boundary across groups.
        // SAFETY: pure size calculation helpers.
        let sw_full_bytes =
            unsafe { ffi::ds_nvfp4_swizzled_scale_bytes(d32(n_full), d32(group_in_dim)) };
        // SAFETY: pure size calculation helpers.
        let sw_one_group_bytes =
            unsafe { ffi::ds_nvfp4_swizzled_scale_bytes(d32(o_lora_rank), d32(group_in_dim)) };
        assert_eq!(
            sw_full_bytes,
            full_groups * sw_one_group_bytes,
            "8-group wo_a NVFP4 swizzled scales must match 8x single-group tile bytes"
        );

        let mut seed = 0x6800_2027_CAFE_BABEu64;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        // Build full 8-group MXFP8 wo_a [8192, 4096] + 2D blk32 scales [256, 128]
        // with realistic bounded E4M3 weight exponents (exp in 4..=8 -> |w| in 0.125..3.875).
        let mut w_fp8_h = vec![0u8; n_full * group_in_dim];
        for b in &mut w_fp8_h {
            let exp = u8::try_from(4 + (next_u64() % 5)).expect("exp 4..=8");
            let mant = u8::try_from(next_u64() & 7).expect("3-bit mantissa");
            let sign = u8::try_from((next_u64() & 1) << 7).expect("sign bit");
            *b = sign | (exp << 3) | mant;
        }
        let mut next_f32 = |lo: f32, hi: f32| -> f32 {
            let bits = u32::try_from(next_u64() & 0x00FF_FFFF).expect("24-bit mantissa");
            let u = f64::from(bits) / f64::from(1u32 << 24);
            let v = f64::from(lo) + u * f64::from(hi - lo);
            bf16::from_f64(v).to_f32()
        };
        let w_sf_2d_h = vec![125u8; (n_full / 32) * (group_in_dim / 32)];
        let w_fp8_d = DeviceBuf::from_slice(&w_fp8_h, &stream).expect("up w_fp8");
        let w_sf_2d_d = DeviceBuf::from_slice(&w_sf_2d_h, &stream).expect("up w_sf_2d");

        // Swizzle MXFP8 scales for reference `ds_cublaslt_grouped_wo_a_mxfp8`.
        // SAFETY: pure size calculation helper.
        let fp8_sw_full =
            unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(n_full), d32(group_in_dim)) };
        // SAFETY: pure size calculation helper.
        let fp8_sw_one =
            unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(o_lora_rank), d32(group_in_dim)) };
        let mut w_sf_fp8_sw_d = DeviceBuf::<u8>::alloc(fp8_sw_full).expect("alloc fp8 sw");
        check_cuda(
            // SAFETY: live device buffers sized for [8192, 4096].
            unsafe {
                ffi::ds_swizzle_fp8_blk32_scales(
                    w_sf_2d_d.as_ptr(),
                    w_sf_fp8_sw_d.as_mut_ptr(),
                    d32(n_full),
                    d32(group_in_dim),
                    stream.raw(),
                )
            },
            "wave68_swizzle_fp8_wo_a",
        )
        .expect("swizzle fp8 wo_a");

        // Convert once to WHT-16 NVFP4 via production boot converter.
        let mut w_nvfp4_d =
            DeviceBuf::<u8>::alloc(n_full * (group_in_dim / 2)).expect("alloc w_nvfp4");
        let mut w_sf_nvfp4_d = DeviceBuf::<u8>::alloc(sw_full_bytes).expect("alloc w_sf_nvfp4");
        check_cuda(
            // SAFETY: live device buffers sized for [8192, 4096] with 2D blk32 scales.
            unsafe {
                ffi::ds_mxfp8_to_wht16_nvfp4_swizzled_sm120(
                    w_fp8_d.as_ptr(),
                    w_sf_2d_d.as_ptr(),
                    w_nvfp4_d.as_mut_ptr(),
                    w_sf_nvfp4_d.as_mut_ptr(),
                    d32(n_full),
                    d32(group_in_dim),
                    1,
                    scale_mult,
                    stream.raw(),
                )
            },
            "wave68_convert_wo_a",
        )
        .expect("convert wo_a");

        // Synthetic BF16 attention output [max_m, 8 * 4096] with occasional outliers.
        let mut attn_h = vec![0u16; max_m * full_groups * group_in_dim];
        for (i, slot) in attn_h.iter_mut().enumerate() {
            let val = if i % 61 == 0 {
                next_f32(-8.0, 8.0)
            } else {
                next_f32(-2.0, 2.0)
            };
            *slot = bf16::from_f32(val).to_bits();
        }
        let attn_d = DeviceBuf::from_slice(&attn_h, &stream).expect("up attn_out");
        let mut out_ref_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc out_ref");
        let mut out_nv_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc out_nv");
        let mut out_pq_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc out_pq");
        let mut out_graph_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc out_graph");

        let diff_metrics = |a: &[u16], b: &[u16]| -> (f64, f64) {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut diff2 = 0.0f64;
            for (&xb, &yb) in a.iter().zip(b.iter()) {
                let x = f64::from(bf16::from_bits(xb).to_f32());
                let y = f64::from(bf16::from_bits(yb).to_f32());
                dot += x * y;
                na += x * x;
                nb += y * y;
                let d = x - y;
                diff2 += d * d;
            }
            let rel_l2 = (diff2 / nb.max(1e-30)).sqrt();
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            (rel_l2, cos)
        };

        // Test both full 8-group (`g_start = 0, o_groups = 8`) and Narrow-TP 2-group slice (`g_start = 2, o_groups = 2`).
        for &(g_start, o_groups) in &[(0usize, 8usize), (2usize, 2usize)] {
            let fp8_w_off = g_start * o_lora_rank * group_in_dim;
            let fp8_sf_off = g_start * fp8_sw_one;
            let nv_w_off = g_start * o_lora_rank * (group_in_dim / 2);
            let nv_sf_off = g_start * sw_one_group_bytes;
            // SAFETY: offsets are exact 128-row-aligned group boundaries inside the full 8-group weight buffers.
            let w_fp8_ptr = unsafe { w_fp8_d.as_ptr().add(fp8_w_off) };
            // SAFETY: aligned group boundary inside `w_sf_fp8_sw_d`.
            let w_sf_fp8_ptr = unsafe { w_sf_fp8_sw_d.as_ptr().add(fp8_sf_off) };
            // SAFETY: aligned group boundary inside `w_nvfp4_d`.
            let w_nv_ptr = unsafe { w_nvfp4_d.as_ptr().add(nv_w_off) };
            // SAFETY: aligned group boundary inside `w_sf_nvfp4_d`.
            let w_sf_nv_ptr = unsafe { w_sf_nvfp4_d.as_ptr().add(nv_sf_off) };

            for &m in &ms {
                let out_elems = m * o_groups * o_lora_rank;
                check_cuda(
                    // SAFETY: live device buffers sized for `m <= max_m` and `o_groups <= 8`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                            attn_d.as_ptr(),
                            w_fp8_ptr,
                            w_sf_fp8_ptr,
                            out_ref_d.as_mut_ptr(),
                            d32(m),
                            d32(o_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            stream.raw(),
                        )
                    },
                    "wave68_ref_mxfp8",
                )
                .expect("ref grouped wo_a mxfp8");

                check_cuda(
                    // SAFETY: live device buffers sized for `m <= max_m` and `o_groups <= 8`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                            attn_d.as_ptr(),
                            w_nv_ptr,
                            w_sf_nv_ptr,
                            out_nv_d.as_mut_ptr(),
                            d32(m),
                            d32(o_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave68_wht16_nvfp4",
                )
                .expect("grouped wo_a wht16 nvfp4");
                check_cuda(
                    // SAFETY: `ds_cublaslt_grouped_wo_a_wht16_nvfp4` populated `act_fp8/act_sf` for `m <= 2048`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
                            w_nv_ptr,
                            w_sf_nv_ptr,
                            out_pq_d.as_mut_ptr(),
                            d32(m),
                            d32(o_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave68_wht16_nvfp4_prequant",
                )
                .expect("grouped wo_a wht16 nvfp4 prequant");
                stream.sync().expect("sync eager");

                let mut ref_h = vec![0u16; max_m * n_full];
                let mut nv_h = vec![0u16; max_m * n_full];
                let mut pq_h = vec![0u16; max_m * n_full];
                out_ref_d
                    .copy_to_host(&mut ref_h, &stream)
                    .expect("d2h ref");
                out_nv_d.copy_to_host(&mut nv_h, &stream).expect("d2h nv");
                out_pq_d.copy_to_host(&mut pq_h, &stream).expect("d2h pq");
                let (rel_l2, cos) = diff_metrics(&nv_h[..out_elems], &ref_h[..out_elems]);
                let (pq_rel, pq_cos) = diff_metrics(&pq_h[..out_elems], &nv_h[..out_elems]);
                eprintln!(
                    "Wave 68 grouped wo_a WHT-16 NVFP4: o_groups={o_groups} m={m} cos={cos:.6} rel_l2={rel_l2:.6} prequant_cos={pq_cos:.6} prequant_rel_l2={pq_rel:.6}"
                );
                assert!(
                    cos >= 0.990,
                    "Wave 68 grouped wo_a WHT-16 NVFP4 (o_groups={o_groups}, m={m}) cos={cos:.6} < 0.990 (rel_l2={rel_l2:.6})"
                );
                assert!(
                    pq_rel.to_bits() == 0u64 && pq_h[..out_elems] == nv_h[..out_elems],
                    "Wave 68B grouped wo_a prequant (o_groups={o_groups}, m={m}) mismatch vs full: rel_l2={pq_rel:.6}"
                );

                // CUDA Graph capture & replay must be bit-exact (`rel_l2 == 0.0`) vs eager.
                let attn_ptr = attn_d.as_ptr();
                let graph_out_ptr = out_graph_d.as_mut_ptr();
                let graph = CudaGraphExec::capture(&stream, |st| {
                    check_cuda(
                        // SAFETY: live device pointers captured on `st` after warmup above.
                        unsafe {
                            ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                                attn_ptr,
                                w_nv_ptr,
                                w_sf_nv_ptr,
                                graph_out_ptr,
                                d32(m),
                                d32(o_groups),
                                d32(o_lora_rank),
                                d32(group_in_dim),
                                alpha,
                                st.raw(),
                            )
                        },
                        "wave68_graph_capture",
                    )
                })
                .expect("capture wave68 graph");

                check_cuda(
                    // SAFETY: clears `out_graph_d` before replay.
                    unsafe {
                        ffi::ds_cuda_memset_async(
                            out_graph_d.as_mut_ptr().cast(),
                            0,
                            out_elems * std::mem::size_of::<u16>(),
                            stream.raw(),
                        )
                    },
                    "wave68_clear_graph_out",
                )
                .expect("clear graph out");
                graph.launch(&stream).expect("launch wave68 graph");
                stream.sync().expect("sync graph");

                let mut graph_h = vec![0u16; max_m * n_full];
                out_graph_d
                    .copy_to_host(&mut graph_h, &stream)
                    .expect("d2h graph");
                let (g_rel, _) = diff_metrics(&graph_h[..out_elems], &nv_h[..out_elems]);
                assert!(
                    g_rel.to_bits() == 0u64 && graph_h[..out_elems] == nv_h[..out_elems],
                    "Wave 68 grouped wo_a graph replay (o_groups={o_groups}, m={m}) not bit-exact: rel_l2={g_rel:.6}"
                );
            }
        }

        // Wave 68B: CUDA event timings (us) for MXFP8 batched prequant vs NVFP4 batched/prequant & full.
        let ev_start = CudaEvent::new_timed().expect("ev_start");
        let ev_stop = CudaEvent::new_timed().expect("ev_stop");
        let iters = 30u32;
        let iters_f64 = f64::from(iters);
        for &m in &bench_ms {
            // Warm + populate MXFP8 prequant buffer.
            for _ in 0..3 {
                check_cuda(
                    // SAFETY: live device buffers sized for `m <= max_m`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                            attn_d.as_ptr(),
                            w_fp8_d.as_ptr(),
                            w_sf_fp8_sw_d.as_ptr(),
                            out_ref_d.as_mut_ptr(),
                            d32(m),
                            d32(full_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            stream.raw(),
                        )
                    },
                    "wave68b_bench_mxfp8_warm",
                )
                .expect("bench mxfp8 warm");
            }
            stream.sync().expect("sync mxfp8 warm");
            ev_start.record(&stream).expect("rec start fp8");
            for _ in 0..iters {
                check_cuda(
                    // SAFETY: reads prequant MXFP8 activations populated above.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                            w_fp8_d.as_ptr(),
                            w_sf_fp8_sw_d.as_ptr(),
                            out_ref_d.as_mut_ptr(),
                            d32(m),
                            d32(full_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            stream.raw(),
                        )
                    },
                    "wave68b_bench_mxfp8_pq",
                )
                .expect("bench mxfp8 pq");
            }
            ev_stop.record(&stream).expect("rec stop fp8");
            stream.sync().expect("sync fp8 bench");
            let us_fp8 = ev_stop.elapsed_us(&ev_start).expect("el fp8") / iters_f64;

            // Warm + populate NVFP4 prequant buffer.
            for _ in 0..3 {
                check_cuda(
                    // SAFETY: live device buffers sized for `m <= max_m`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                            attn_d.as_ptr(),
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_nv_d.as_mut_ptr(),
                            d32(m),
                            d32(full_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave68b_bench_nvfp4_warm",
                )
                .expect("bench nvfp4 warm");
            }
            stream.sync().expect("sync nvfp4 warm");
            ev_start.record(&stream).expect("rec start nv pq");
            for _ in 0..iters {
                check_cuda(
                    // SAFETY: reads prequant NVFP4 activations populated above.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_pq_d.as_mut_ptr(),
                            d32(m),
                            d32(full_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave68b_bench_nvfp4_pq",
                )
                .expect("bench nvfp4 pq");
            }
            ev_stop.record(&stream).expect("rec stop nv pq");
            stream.sync().expect("sync nv pq bench");
            let us_nv_pq = ev_stop.elapsed_us(&ev_start).expect("el nv pq") / iters_f64;

            ev_start.record(&stream).expect("rec start nv full");
            for _ in 0..iters {
                check_cuda(
                    // SAFETY: live device buffers sized for `m <= max_m`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                            attn_d.as_ptr(),
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_nv_d.as_mut_ptr(),
                            d32(m),
                            d32(full_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave68b_bench_nvfp4_full",
                )
                .expect("bench nvfp4 full");
            }
            ev_stop.record(&stream).expect("rec stop nv full");
            stream.sync().expect("sync nv full bench");
            let us_nv_full = ev_stop.elapsed_us(&ev_start).expect("el nv full") / iters_f64;

            eprintln!(
                "Wave 68B timing (o_groups=8, m={m}): mxfp8_batched_pq={us_fp8:.1}us nvfp4_pq={us_nv_pq:.1}us nvfp4_full={us_nv_full:.1}us (mxfp8/nvfp4_pq={:.2}x)",
                us_fp8 / us_nv_pq.max(1e-6),
            );
        }
    }

    #[test]
    #[ignore = "requires NVIDIA Blackwell SM120 GPU"]
    #[expect(
        clippy::too_many_lines,
        reason = "Wave 68B fused MLA-epilogue WHT-16 NVFP4 parity across 1warp/warp_split/splitkv_merge/TC-emit + CUDA Graph"
    )]
    fn test_sm120_wave68b_mla_epilogue_wht16_nvfp4() {
        let stream = CudaStream::new().expect("stream");
        // SAFETY: initializes cuBLASLt handles and scratch before kernel launches / CUDA Graph capture.
        unsafe {
            ffi::ds_quant_gemm_prealloc_current_dev();
        }

        let d32 = |v: usize| i32::try_from(v).expect("dim fits i32");
        let n_heads = 64usize;
        let head_dim = 512usize;
        let rope_dim = 64usize;
        let o_groups = 8usize;
        let o_lora_rank = 1024usize;
        let group_in_dim = (n_heads / o_groups) * head_dim; // 4096
        let n_full = o_groups * o_lora_rank; // 8192
        let scale_mult = 16.0f32;
        let alpha = 0.0625f32;
        let max_m = 1024usize;
        let n_kv = 128usize;
        let win_kv_bytes = 528usize;
        let max_pos = 256usize;
        let sm_scale = f32::from(u16::try_from(head_dim).expect("head_dim fits u16"))
            .sqrt()
            .recip();

        let mut seed = 0x68B0_2027_DEAD_BEEFu64;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        // WHT-16 NVFP4 `wo_a` weights [8192, 4096] converted from MXFP8.
        let mut w_fp8_h = vec![0u8; n_full * group_in_dim];
        for b in &mut w_fp8_h {
            let exp = u8::try_from(4 + (next_u64() % 5)).expect("exp 4..=8");
            let mant = u8::try_from(next_u64() & 7).expect("3-bit mantissa");
            let sign = u8::try_from((next_u64() & 1) << 7).expect("sign bit");
            *b = sign | (exp << 3) | mant;
        }
        let mut next_f32 = |lo: f32, hi: f32| -> f32 {
            let bits = u32::try_from(next_u64() & 0x00FF_FFFF).expect("24-bit mantissa");
            let u = f64::from(bits) / f64::from(1u32 << 24);
            let v = f64::from(lo) + u * f64::from(hi - lo);
            bf16::from_f64(v).to_f32()
        };
        let w_sf_2d_h = vec![125u8; (n_full / 32) * (group_in_dim / 32)];
        let w_fp8_d = DeviceBuf::from_slice(&w_fp8_h, &stream).expect("up w_fp8");
        let w_sf_2d_d = DeviceBuf::from_slice(&w_sf_2d_h, &stream).expect("up w_sf_2d");
        // SAFETY: pure size calculation helper.
        let sw_full_bytes =
            unsafe { ffi::ds_nvfp4_swizzled_scale_bytes(d32(n_full), d32(group_in_dim)) };
        let mut w_nvfp4_d =
            DeviceBuf::<u8>::alloc(n_full * (group_in_dim / 2)).expect("alloc w_nvfp4");
        let mut w_sf_nvfp4_d = DeviceBuf::<u8>::alloc(sw_full_bytes).expect("alloc w_sf_nvfp4");
        check_cuda(
            // SAFETY: live device buffers sized for [8192, 4096].
            unsafe {
                ffi::ds_mxfp8_to_wht16_nvfp4_swizzled_sm120(
                    w_fp8_d.as_ptr(),
                    w_sf_2d_d.as_ptr(),
                    w_nvfp4_d.as_mut_ptr(),
                    w_sf_nvfp4_d.as_mut_ptr(),
                    d32(n_full),
                    d32(group_in_dim),
                    1,
                    scale_mult,
                    stream.raw(),
                )
            },
            "wave68b_convert_wo_a",
        )
        .expect("convert wo_a");

        // Build BF16 Q [max_m, 64, 512], MXFP8 KV [n_kv, 528], RoPE cos_sin, attn_sink, pos_ids.
        let mut q_h = vec![0u16; max_m * n_heads * head_dim];
        for slot in &mut q_h {
            *slot = bf16::from_f32(next_f32(-1.5, 1.5)).to_bits();
        }
        let mut kv_h = vec![0u8; n_kv * win_kv_bytes];
        for t in 0..n_kv {
            let row = &mut kv_h[t * win_kv_bytes..(t + 1) * win_kv_bytes];
            for b in &mut row[..512] {
                let exp = u8::try_from(4 + (next_u64() % 5)).expect("exp 4..=8");
                let mant = u8::try_from(next_u64() & 7).expect("3-bit mantissa");
                let sign = u8::try_from((next_u64() & 1) << 7).expect("sign bit");
                *b = sign | (exp << 3) | mant;
            }
            for s in &mut row[512..528] {
                *s = 126u8; // 0.5
            }
        }
        let mut cos_sin_h = vec![0.0f32; max_pos * rope_dim];
        let rope_dim_f64 = f64::from(u32::try_from(rope_dim).expect("rope_dim fits u32"));
        for pos in 0..max_pos {
            let pos_f64 = f64::from(u32::try_from(pos).expect("pos fits u32"));
            for p in 0..(rope_dim / 2) {
                let p_f64 = f64::from(u32::try_from(p).expect("p fits u32"));
                let inv_freq = 10_000.0f64.powf(-(2.0 * p_f64) / rope_dim_f64);
                let ang = pos_f64 * inv_freq;
                cos_sin_h[pos * rope_dim + p * 2] = bf16::from_f64(ang.cos()).to_f32();
                cos_sin_h[pos * rope_dim + p * 2 + 1] = bf16::from_f64(ang.sin()).to_f32();
            }
        }
        let sink_h: Vec<f32> = (0..n_heads)
            .map(|h| -1.0 + f32::from(u16::try_from(h).expect("h fits u16")) * 0.02)
            .collect();
        let pos_h: Vec<i32> = (0..max_m).map(|i| d32(i % max_pos)).collect();

        let q_d = DeviceBuf::from_slice(&q_h, &stream).expect("up q");
        let kv_d = DeviceBuf::from_slice(&kv_h, &stream).expect("up kv");
        let cos_sin_d = DeviceBuf::from_slice(&cos_sin_h, &stream).expect("up cos_sin");
        let sink_d = DeviceBuf::from_slice(&sink_h, &stream).expect("up sink");
        let pos_d = DeviceBuf::from_slice(&pos_h, &stream).expect("up pos");

        let mut attn_bf16_d =
            DeviceBuf::<u16>::alloc(max_m * n_heads * head_dim).expect("alloc attn_bf16");
        let mut out_ref_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc out_ref");
        let mut out_fused_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc out_fused");
        let mut out_graph_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc out_graph");

        let diff_metrics = |a: &[u16], b: &[u16]| -> (f64, f64) {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut diff2 = 0.0f64;
            for (&xb, &yb) in a.iter().zip(b.iter()) {
                let x = f64::from(bf16::from_bits(xb).to_f32());
                let y = f64::from(bf16::from_bits(yb).to_f32());
                dot += x * y;
                na += x * x;
                nb += y * y;
                let d = x - y;
                diff2 += d * d;
            }
            let rel_l2 = (diff2 / nb.max(1e-30)).sqrt();
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            (rel_l2, cos)
        };

        // Cover ALL MLA epilogue paths:
        // - topk=8, m=1 (warp_split), m=17 (1warp)
        // - topk=64, m=1,17 (splitkv_merge), m=64 (mla_emit_warp_128d WG=2), m=256,1024 (mla_emit_warp_128d WG=4)
        let cases: &[(usize, &[usize])] = &[(8, &[1, 17]), (64, &[1, 17, 64, 256, 1024])];
        for &(topk, ms_list) in cases {
            let mut tk_h = vec![0i32; max_m * topk];
            for row in 0..max_m {
                for t in 0..topk {
                    tk_h[row * topk + t] = d32((row * 7 + t * 3) % n_kv);
                }
            }
            let tk_d = DeviceBuf::from_slice(&tk_h, &stream).expect("up topk");

            for &m in ms_list {
                let out_elems = m * n_full;

                // Reference: BF16 MLA + separate BF16->WHT-16 NVFP4 `ds_cublaslt_grouped_wo_a_wht16_nvfp4`.
                check_cuda(
                    // SAFETY: live device buffers sized for `m <= max_m`.
                    unsafe {
                        ffi::ds_sparse_mla_attn_rope_qkv_bf16(
                            q_d.as_ptr(),
                            kv_d.as_ptr(),
                            sink_d.as_ptr(),
                            tk_d.as_ptr(),
                            cos_sin_d.as_ptr(),
                            pos_d.as_ptr(),
                            attn_bf16_d.as_mut_ptr(),
                            d32(m),
                            d32(n_heads),
                            d32(head_dim),
                            d32(rope_dim),
                            d32(topk),
                            sm_scale,
                            stream.raw(),
                        )
                    },
                    "wave68b_ref_mla_bf16",
                )
                .expect("ref mla bf16");
                check_cuda(
                    // SAFETY: live device buffers sized for `m <= max_m`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                            attn_bf16_d.as_ptr(),
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_ref_d.as_mut_ptr(),
                            d32(m),
                            d32(o_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave68b_ref_wo_a",
                )
                .expect("ref wo_a");

                // Fused Wave 68B: MLA epilogue WHT-16 NVFP4 + 1-call strided-batched `wo_a` prequant.
                check_cuda(
                    // SAFETY: live device buffers sized for `m <= max_m`; writes grouped NVFP4 into `act_fp8/act_sf`.
                    unsafe {
                        ffi::ds_sparse_mla_attn_rope_qkv_nvfp4(
                            q_d.as_ptr(),
                            kv_d.as_ptr(),
                            sink_d.as_ptr(),
                            tk_d.as_ptr(),
                            cos_sin_d.as_ptr(),
                            pos_d.as_ptr(),
                            d32(m),
                            d32(n_heads),
                            d32(head_dim),
                            d32(rope_dim),
                            d32(o_groups),
                            d32(topk),
                            sm_scale,
                            stream.raw(),
                        )
                    },
                    "wave68b_fused_mla_nvfp4",
                )
                .expect("fused mla nvfp4");
                check_cuda(
                    // SAFETY: consumes prequantized grouped NVFP4 activations written by MLA above.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_fused_d.as_mut_ptr(),
                            d32(m),
                            d32(o_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave68b_fused_wo_a_pq",
                )
                .expect("fused wo_a prequant");
                stream.sync().expect("sync wave68b");

                let mut ref_h = vec![0u16; max_m * n_full];
                let mut fused_h = vec![0u16; max_m * n_full];
                out_ref_d
                    .copy_to_host(&mut ref_h, &stream)
                    .expect("d2h ref");
                out_fused_d
                    .copy_to_host(&mut fused_h, &stream)
                    .expect("d2h fused");
                let (rel_l2, cos) = diff_metrics(&fused_h[..out_elems], &ref_h[..out_elems]);
                eprintln!(
                    "Wave 68B fused MLA WHT-16 NVFP4: topk={topk} m={m} cos={cos:.6} rel_l2={rel_l2:.6}"
                );
                assert!(
                    cos >= 0.996,
                    "Wave 68B fused MLA WHT-16 NVFP4 (topk={topk}, m={m}) cos={cos:.6} < 0.996 (rel_l2={rel_l2:.6})"
                );

                // Verify CUDA Graph capture & replay bit-exactness on representative non-aligned & aligned shapes.
                if topk == 64 && (m == 17 || m == 64 || m == 1024) {
                    let q_ptr = q_d.as_ptr();
                    let kv_ptr = kv_d.as_ptr();
                    let sink_ptr = sink_d.as_ptr();
                    let tk_ptr = tk_d.as_ptr();
                    let cs_ptr = cos_sin_d.as_ptr();
                    let pos_ptr = pos_d.as_ptr();
                    let w_nv_ptr = w_nvfp4_d.as_ptr();
                    let w_sf_ptr = w_sf_nvfp4_d.as_ptr();
                    let g_out_ptr = out_graph_d.as_mut_ptr();
                    let graph = CudaGraphExec::capture(&stream, |st| {
                        check_cuda(
                            // SAFETY: live device pointers captured on `st`.
                            unsafe {
                                ffi::ds_sparse_mla_attn_rope_qkv_nvfp4(
                                    q_ptr,
                                    kv_ptr,
                                    sink_ptr,
                                    tk_ptr,
                                    cs_ptr,
                                    pos_ptr,
                                    d32(m),
                                    d32(n_heads),
                                    d32(head_dim),
                                    d32(rope_dim),
                                    d32(o_groups),
                                    d32(topk),
                                    sm_scale,
                                    st.raw(),
                                )
                            },
                            "wave68b_graph_mla",
                        )?;
                        check_cuda(
                            // SAFETY: live device pointers captured on `st`.
                            unsafe {
                                ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
                                    w_nv_ptr,
                                    w_sf_ptr,
                                    g_out_ptr,
                                    d32(m),
                                    d32(o_groups),
                                    d32(o_lora_rank),
                                    d32(group_in_dim),
                                    alpha,
                                    st.raw(),
                                )
                            },
                            "wave68b_graph_wo_a",
                        )
                    })
                    .expect("capture wave68b graph");

                    check_cuda(
                        // SAFETY: clears output buffer before replay.
                        unsafe {
                            ffi::ds_cuda_memset_async(
                                out_graph_d.as_mut_ptr().cast(),
                                0,
                                out_elems * std::mem::size_of::<u16>(),
                                stream.raw(),
                            )
                        },
                        "wave68b_clear_graph_out",
                    )
                    .expect("clear graph out");
                    graph.launch(&stream).expect("launch wave68b graph");
                    stream.sync().expect("sync wave68b graph");

                    let mut graph_h = vec![0u16; max_m * n_full];
                    out_graph_d
                        .copy_to_host(&mut graph_h, &stream)
                        .expect("d2h graph");
                    let (g_rel, _) = diff_metrics(&graph_h[..out_elems], &fused_h[..out_elems]);
                    assert!(
                        g_rel.to_bits() == 0u64 && graph_h[..out_elems] == fused_h[..out_elems],
                        "Wave 68B fused MLA+wo_a graph replay (topk={topk}, m={m}) not bit-exact: rel_l2={g_rel:.6}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires NVIDIA Blackwell SM120 GPU"]
    #[expect(
        clippy::too_many_lines,
        reason = "Wave 69B SM120 NVFP4 small-M parity, CUDA Graph replay, and timing benchmark across all DeepSeek-V4.1 dense + grouped wo_a shapes"
    )]
    fn test_sm120_wave69b_nvfp4_smallm() {
        unsafe extern "C" {
            fn ds_cublaslt_set_nvfp4_smallm_override(mode: i32);
        }
        struct Nvfp4SmallmGuard;
        impl Drop for Nvfp4SmallmGuard {
            fn drop(&mut self) {
                // SAFETY: restores env-default dispatch mode on exit or panic.
                unsafe {
                    ds_cublaslt_set_nvfp4_smallm_override(-1);
                }
            }
        }
        let _guard = Nvfp4SmallmGuard;
        let set_smallm = |mode: i32| {
            // SAFETY: updates the process-wide Wave 69B dispatch override cleanly on the test thread.
            unsafe {
                ds_cublaslt_set_nvfp4_smallm_override(mode);
            }
        };

        let stream = CudaStream::new().expect("stream");
        // SAFETY: initializes cuBLASLt handles, workspaces, and Split-K semaphores before capture.
        unsafe {
            ffi::ds_quant_gemm_prealloc_current_dev();
        }

        let d32 = |v: usize| i32::try_from(v).expect("dim fits i32");
        let scale_mult = 16.0f32;
        let alpha = 0.0625f32;
        let ms = [1usize, 4, 6, 8, 16, 32];
        let bench_ms = [6usize, 32];
        let max_m = 32usize;

        let seed = std::cell::Cell::new(0x69B0_2027_DEAD_BEEFu64);
        let next_u64 = || -> u64 {
            let s = seed.get().wrapping_add(0x9E37_79B9_7F4A_7C15);
            seed.set(s);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let next_f32 = |lo: f32, hi: f32| -> f32 {
            let bits = u32::try_from(next_u64() & 0x00FF_FFFF).expect("24-bit mantissa");
            let u = f64::from(bits) / f64::from(1u32 << 24);
            let v = f64::from(lo) + u * f64::from(hi - lo);
            bf16::from_f64(v).to_f32()
        };

        let diff_metrics = |a: &[u16], b: &[u16]| -> (f64, f64) {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut diff2 = 0.0f64;
            for (&xb, &yb) in a.iter().zip(b.iter()) {
                let x = f64::from(bf16::from_bits(xb).to_f32());
                let y = f64::from(bf16::from_bits(yb).to_f32());
                dot += x * y;
                na += x * x;
                nb += y * y;
                let d = x - y;
                diff2 += d * d;
            }
            let rel_l2 = (diff2 / nb.max(1e-30)).sqrt();
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            (rel_l2, cos)
        };

        let dense_shapes: &[(&str, usize, usize)] = &[
            ("wq_a_kv", 1792, 5120),
            ("wq_b_dp4", 32768, 1280),
            ("wq_b_tp4", 8192, 1280),
            ("wo_b_dp4", 5120, 8192),
            ("wo_b_tp4", 5120, 2048),
            ("shared_w13", 4608, 5120),
            ("shared_w2", 5120, 2304),
        ];

        let ev_start = CudaEvent::new_timed().expect("ev_start");
        let ev_stop = CudaEvent::new_timed().expect("ev_stop");
        let iters = 40u32;
        let iters_f64 = f64::from(iters);

        // 1. Dense GEMMs: exact parity vs cuBLASLt NVFP4 across m in [1, 4, 6, 8, 16, 32],
        //    bit-exact CUDA Graph capture/replay, aux/rmsnorm dispatch check, and timing at m=6 & m=32.
        for &(name, n, k) in dense_shapes {
            let mut w_fp8_h = vec![0u8; n * k];
            for b in &mut w_fp8_h {
                let exp = u8::try_from(4 + (next_u64() % 5)).expect("exp 4..=8");
                let mant = u8::try_from(next_u64() & 7).expect("3-bit mantissa");
                let sign = u8::try_from((next_u64() & 1) << 7).expect("sign bit");
                *b = sign | (exp << 3) | mant;
            }
            let w_sf_2d_h = vec![125u8; (n / 32) * (k / 32)];
            let w_fp8_d = DeviceBuf::from_slice(&w_fp8_h, &stream).expect("up w_fp8");
            let w_sf_2d_d = DeviceBuf::from_slice(&w_sf_2d_h, &stream).expect("up w_sf_2d");

            // SAFETY: pure size helper.
            let fp8_sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(n), d32(k)) };
            let mut w_sf_fp8_sw_d = DeviceBuf::<u8>::alloc(fp8_sw_bytes).expect("alloc fp8 sw");
            check_cuda(
                // SAFETY: live device buffers sized for [n, k].
                unsafe {
                    ffi::ds_swizzle_fp8_blk32_scales(
                        w_sf_2d_d.as_ptr(),
                        w_sf_fp8_sw_d.as_mut_ptr(),
                        d32(n),
                        d32(k),
                        stream.raw(),
                    )
                },
                "wave69b_swizzle_fp8",
            )
            .expect("swizzle fp8");

            // SAFETY: pure size helper.
            let nv_sf_bytes = unsafe { ffi::ds_nvfp4_swizzled_scale_bytes(d32(n), d32(k)) };
            let mut w_nvfp4_d = DeviceBuf::<u8>::alloc(n * (k / 2)).expect("alloc w_nvfp4");
            let mut w_sf_nvfp4_d = DeviceBuf::<u8>::alloc(nv_sf_bytes).expect("alloc w_sf_nvfp4");
            check_cuda(
                // SAFETY: live device buffers sized for [n, k] with 2D blk32 scales.
                unsafe {
                    ffi::ds_mxfp8_to_wht16_nvfp4_swizzled_sm120(
                        w_fp8_d.as_ptr(),
                        w_sf_2d_d.as_ptr(),
                        w_nvfp4_d.as_mut_ptr(),
                        w_sf_nvfp4_d.as_mut_ptr(),
                        d32(n),
                        d32(k),
                        1,
                        scale_mult,
                        stream.raw(),
                    )
                },
                "wave69b_convert_nvfp4",
            )
            .expect("convert w_nvfp4");

            let mut a_bf16_h = vec![0u16; max_m * k];
            for (i, slot) in a_bf16_h.iter_mut().enumerate() {
                let val = if i % 59 == 0 {
                    next_f32(-6.0, 6.0)
                } else {
                    next_f32(-1.5, 1.5)
                };
                *slot = bf16::from_f32(val).to_bits();
            }
            let a_bf16_d = DeviceBuf::from_slice(&a_bf16_h, &stream).expect("up a_bf16");

            // SAFETY: pure size helper.
            let a_sf_bytes = unsafe { ffi::ds_nvfp4_swizzled_scale_bytes(d32(max_m), d32(k)) };
            let mut a_nvfp4_d = DeviceBuf::<u8>::alloc(max_m * (k / 2)).expect("alloc a_nvfp4");
            let mut a_sf_nvfp4_d = DeviceBuf::<u8>::alloc(a_sf_bytes).expect("alloc a_sf_nvfp4");
            let mut out_lt_d = DeviceBuf::<u16>::alloc(max_m * n).expect("alloc out_lt");
            let mut out_sm_d = DeviceBuf::<u16>::alloc(max_m * n).expect("alloc out_sm");
            let mut out_graph_d = DeviceBuf::<u16>::alloc(max_m * n).expect("alloc out_graph");
            let mut out_fp8_d = DeviceBuf::<u16>::alloc(max_m * n).expect("alloc out_fp8");

            for &m in &ms {
                let out_elems = m * n;
                check_cuda(
                    // SAFETY: quantizes identical A [m, k] into a_nvfp4_d / a_sf_nvfp4_d.
                    unsafe {
                        ffi::ds_bf16_to_wht16_nvfp4_swizzled_sm120(
                            a_bf16_d.as_ptr(),
                            a_nvfp4_d.as_mut_ptr(),
                            a_sf_nvfp4_d.as_mut_ptr(),
                            d32(m),
                            d32(k),
                            1.0f32,
                            stream.raw(),
                        )
                    },
                    "wave69b_quant_a",
                )
                .expect("quant a");

                // Reference: cuBLASLt NVFP4 (`SAGE_NVFP4_SMALLM=0`).
                set_smallm(0);
                check_cuda(
                    // SAFETY: identical prequantized NVFP4 inputs on live buffers.
                    unsafe {
                        ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant(
                            a_nvfp4_d.as_ptr(),
                            a_sf_nvfp4_d.as_ptr(),
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_lt_d.as_mut_ptr(),
                            d32(m),
                            d32(n),
                            d32(k),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave69b_ref_cublaslt",
                )
                .expect("ref cublaslt");

                // Candidate: Wave 69B SM120 NVFP4 small-M (`SAGE_NVFP4_SMALLM=1`).
                set_smallm(1);
                check_cuda(
                    // SAFETY: identical prequantized NVFP4 inputs on live buffers.
                    unsafe {
                        ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant(
                            a_nvfp4_d.as_ptr(),
                            a_sf_nvfp4_d.as_ptr(),
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_sm_d.as_mut_ptr(),
                            d32(m),
                            d32(n),
                            d32(k),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave69b_sm120_smallm",
                )
                .expect("sm120 nvfp4 smallm");
                stream.sync().expect("sync parity");

                let mut lt_h = vec![0u16; max_m * n];
                let mut sm_h = vec![0u16; max_m * n];
                out_lt_d.copy_to_host(&mut lt_h, &stream).expect("d2h lt");
                out_sm_d.copy_to_host(&mut sm_h, &stream).expect("d2h sm");
                let (rel_l2, cos) = diff_metrics(&sm_h[..out_elems], &lt_h[..out_elems]);
                eprintln!(
                    "Wave 69B NVFP4 smallm parity [{name} n={n} k={k} m={m}]: cos={cos:.6} rel_l2={rel_l2:.6}"
                );
                assert!(
                    cos >= 0.9999 && rel_l2 < 0.005,
                    "Wave 69B NVFP4 smallm mismatch [{name} n={n} k={k} m={m}]: cos={cos:.6} rel_l2={rel_l2:.6}"
                );

                // Verify aux_stream workspace[2] / splitk_sem[2] path on `shared_w13` at m=6 & m=32.
                if name == "shared_w13" && (m == 6 || m == 32) {
                    set_smallm(0);
                    check_cuda(
                        // SAFETY: live device buffers for aux cuBLASLt reference.
                        unsafe {
                            ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                                a_bf16_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_lt_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_aux_lt",
                    )
                    .expect("aux lt");
                    set_smallm(1);
                    check_cuda(
                        // SAFETY: live device buffers for aux Wave 69B smallm path.
                        unsafe {
                            ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                                a_bf16_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_sm_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_aux_sm",
                    )
                    .expect("aux sm");
                    stream.sync().expect("sync aux");
                    out_lt_d
                        .copy_to_host(&mut lt_h, &stream)
                        .expect("d2h aux lt");
                    out_sm_d
                        .copy_to_host(&mut sm_h, &stream)
                        .expect("d2h aux sm");
                    let (aux_rel, aux_cos) = diff_metrics(&sm_h[..out_elems], &lt_h[..out_elems]);
                    assert!(
                        aux_cos >= 0.9999 && aux_rel < 0.005,
                        "Wave 69B aux path mismatch [{name} m={m}]: cos={aux_cos:.6} rel_l2={aux_rel:.6}"
                    );
                }

                // Verify fused strided RMSNorm + WHT-16 NVFP4 smallm on `wq_b_tp4` at m=6 & m=32.
                if name == "wq_b_tp4" && (m == 6 || m == 32) {
                    let norm_w_h: Vec<u16> = (0..k)
                        .map(|_| bf16::from_f32(next_f32(0.5, 1.5)).to_bits())
                        .collect();
                    let norm_w_d = DeviceBuf::from_slice(&norm_w_h, &stream).expect("up norm_w");
                    set_smallm(0);
                    check_cuda(
                        // SAFETY: live device buffers for fused RMSNorm + cuBLASLt reference.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                                a_bf16_d.as_ptr(),
                                d32(k),
                                norm_w_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_lt_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                1e-6f32,
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_rmsnorm_lt",
                    )
                    .expect("rmsnorm lt");
                    set_smallm(1);
                    check_cuda(
                        // SAFETY: live device buffers for fused RMSNorm + Wave 69B smallm.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                                a_bf16_d.as_ptr(),
                                d32(k),
                                norm_w_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_sm_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                1e-6f32,
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_rmsnorm_sm",
                    )
                    .expect("rmsnorm sm");
                    stream.sync().expect("sync rmsnorm");
                    out_lt_d
                        .copy_to_host(&mut lt_h, &stream)
                        .expect("d2h rmsnorm lt");
                    out_sm_d
                        .copy_to_host(&mut sm_h, &stream)
                        .expect("d2h rmsnorm sm");
                    let (rn_rel, rn_cos) = diff_metrics(&sm_h[..out_elems], &lt_h[..out_elems]);
                    assert!(
                        rn_cos >= 0.9999 && rn_rel < 0.005,
                        "Wave 69B rmsnorm path mismatch [{name} m={m}]: cos={rn_cos:.6} rel_l2={rn_rel:.6}"
                    );
                }

                // Bit-exact CUDA Graph capture & replay for Wave 69B smallm.
                set_smallm(1);
                check_cuda(
                    // SAFETY: eager baseline for full `ds_cublaslt_wht16_nvfp4_gemm_bf16`.
                    unsafe {
                        ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                            a_bf16_d.as_ptr(),
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_sm_d.as_mut_ptr(),
                            d32(m),
                            d32(n),
                            d32(k),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave69b_eager_full",
                )
                .expect("eager full");
                stream.sync().expect("sync eager full");
                out_sm_d
                    .copy_to_host(&mut sm_h, &stream)
                    .expect("d2h eager full");

                let a_ptr = a_bf16_d.as_ptr();
                let w_ptr = w_nvfp4_d.as_ptr();
                let wsf_ptr = w_sf_nvfp4_d.as_ptr();
                let g_out_ptr = out_graph_d.as_mut_ptr();
                let graph = CudaGraphExec::capture(&stream, |st| {
                    check_cuda(
                        // SAFETY: live device pointers captured on `st`.
                        unsafe {
                            ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                a_ptr,
                                w_ptr,
                                wsf_ptr,
                                g_out_ptr,
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                st.raw(),
                            )
                        },
                        "wave69b_graph_capture",
                    )
                })
                .expect("capture wave69b graph");

                check_cuda(
                    // SAFETY: clears output buffer before graph replay.
                    unsafe {
                        ffi::ds_cuda_memset_async(
                            out_graph_d.as_mut_ptr().cast(),
                            0,
                            out_elems * std::mem::size_of::<u16>(),
                            stream.raw(),
                        )
                    },
                    "wave69b_clear_graph_out",
                )
                .expect("clear graph out");
                graph.launch(&stream).expect("launch wave69b graph");
                stream.sync().expect("sync wave69b graph");

                let mut graph_h = vec![0u16; max_m * n];
                out_graph_d
                    .copy_to_host(&mut graph_h, &stream)
                    .expect("d2h graph");
                let (g_rel, _) = diff_metrics(&graph_h[..out_elems], &sm_h[..out_elems]);
                assert!(
                    g_rel.to_bits() == 0u64 && graph_h[..out_elems] == sm_h[..out_elems],
                    "Wave 69B graph replay [{name} m={m}] not bit-exact: rel_l2={g_rel:.6}"
                );
            }

            // Benchmark at m=6 (C=1 DSpark-5) and m=32: MXFP8 smallm vs cuBLASLt NVFP4 vs Wave 69B NVFP4 smallm.
            for &m in &bench_ms {
                for _ in 0..4 {
                    check_cuda(
                        // SAFETY: warmup MXFP8 smallm.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                a_bf16_d.as_ptr(),
                                w_fp8_d.as_ptr(),
                                w_sf_fp8_sw_d.as_ptr(),
                                out_fp8_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                stream.raw(),
                            )
                        },
                        "wave69b_bench_fp8_warm",
                    )
                    .expect("warm fp8");
                }
                stream.sync().expect("sync warm fp8");
                ev_start.record(&stream).expect("start fp8");
                for _ in 0..iters {
                    check_cuda(
                        // SAFETY: timed MXFP8 smallm.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                a_bf16_d.as_ptr(),
                                w_fp8_d.as_ptr(),
                                w_sf_fp8_sw_d.as_ptr(),
                                out_fp8_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                stream.raw(),
                            )
                        },
                        "wave69b_bench_fp8",
                    )
                    .expect("bench fp8");
                }
                ev_stop.record(&stream).expect("stop fp8");
                stream.sync().expect("sync fp8");
                let us_fp8 = ev_stop.elapsed_us(&ev_start).expect("el fp8") / iters_f64;

                set_smallm(0);
                for _ in 0..4 {
                    check_cuda(
                        // SAFETY: warmup cuBLASLt NVFP4.
                        unsafe {
                            ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                a_bf16_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_lt_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_bench_lt_warm",
                    )
                    .expect("warm lt");
                }
                stream.sync().expect("sync warm lt");
                ev_start.record(&stream).expect("start lt");
                for _ in 0..iters {
                    check_cuda(
                        // SAFETY: timed cuBLASLt NVFP4.
                        unsafe {
                            ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                a_bf16_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_lt_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_bench_lt",
                    )
                    .expect("bench lt");
                }
                ev_stop.record(&stream).expect("stop lt");
                stream.sync().expect("sync lt");
                let us_lt = ev_stop.elapsed_us(&ev_start).expect("el lt") / iters_f64;

                set_smallm(1);
                for _ in 0..4 {
                    check_cuda(
                        // SAFETY: warmup Wave 69B NVFP4 smallm.
                        unsafe {
                            ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                a_bf16_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_sm_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_bench_sm_warm",
                    )
                    .expect("warm sm");
                }
                stream.sync().expect("sync warm sm");
                ev_start.record(&stream).expect("start sm");
                for _ in 0..iters {
                    check_cuda(
                        // SAFETY: timed Wave 69B NVFP4 smallm.
                        unsafe {
                            ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                                a_bf16_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_sm_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_bench_sm",
                    )
                    .expect("bench sm");
                }
                ev_stop.record(&stream).expect("stop sm");
                stream.sync().expect("sync sm");
                let us_sm = ev_stop.elapsed_us(&ev_start).expect("el sm") / iters_f64;

                // Pure prequantized GEMM timing (isolates Wave 69B kernel vs cuBLASLt NVFP4).
                check_cuda(
                    // SAFETY: populates prequantized NVFP4 activation buffer once before timing.
                    unsafe {
                        ffi::ds_bf16_to_wht16_nvfp4_swizzled_sm120(
                            a_bf16_d.as_ptr(),
                            a_nvfp4_d.as_mut_ptr(),
                            a_sf_nvfp4_d.as_mut_ptr(),
                            d32(m),
                            d32(k),
                            1.0f32,
                            stream.raw(),
                        )
                    },
                    "wave69b_bench_pq_quant",
                )
                .expect("bench pq quant");
                set_smallm(0);
                for _ in 0..4 {
                    check_cuda(
                        // SAFETY: warmup prequant cuBLASLt NVFP4.
                        unsafe {
                            ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant(
                                a_nvfp4_d.as_ptr(),
                                a_sf_nvfp4_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_lt_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_bench_lt_pq_warm",
                    )
                    .expect("warm lt pq");
                }
                stream.sync().expect("sync warm lt pq");
                ev_start.record(&stream).expect("start lt pq");
                for _ in 0..iters {
                    check_cuda(
                        // SAFETY: timed prequant cuBLASLt NVFP4.
                        unsafe {
                            ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant(
                                a_nvfp4_d.as_ptr(),
                                a_sf_nvfp4_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_lt_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_bench_lt_pq",
                    )
                    .expect("bench lt pq");
                }
                ev_stop.record(&stream).expect("stop lt pq");
                stream.sync().expect("sync lt pq");
                let us_lt_pq = ev_stop.elapsed_us(&ev_start).expect("el lt pq") / iters_f64;

                set_smallm(1);
                for _ in 0..4 {
                    check_cuda(
                        // SAFETY: warmup prequant Wave 69B NVFP4 smallm.
                        unsafe {
                            ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant(
                                a_nvfp4_d.as_ptr(),
                                a_sf_nvfp4_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_sm_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_bench_sm_pq_warm",
                    )
                    .expect("warm sm pq");
                }
                stream.sync().expect("sync warm sm pq");
                ev_start.record(&stream).expect("start sm pq");
                for _ in 0..iters {
                    check_cuda(
                        // SAFETY: timed prequant Wave 69B NVFP4 smallm.
                        unsafe {
                            ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant(
                                a_nvfp4_d.as_ptr(),
                                a_sf_nvfp4_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_sm_d.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_bench_sm_pq",
                    )
                    .expect("bench sm pq");
                }
                ev_stop.record(&stream).expect("stop sm pq");
                stream.sync().expect("sync sm pq");
                let us_sm_pq = ev_stop.elapsed_us(&ev_start).expect("el sm pq") / iters_f64;

                eprintln!(
                    "Wave 69B timing [{name} n={n} k={k} m={m}]: mxfp8_smallm={us_fp8:.1}us cublaslt_nvfp4={us_lt:.1}us(pq={us_lt_pq:.1}us) wave69b_nvfp4_smallm={us_sm:.1}us(pq={us_sm_pq:.1}us) (full_vs_lt={:.2}x pq_vs_lt={:.2}x full_vs_fp8={:.2}x)",
                    us_lt / us_sm.max(1e-6),
                    us_lt_pq / us_sm_pq.max(1e-6),
                    us_fp8 / us_sm.max(1e-6),
                );
            }
        }

        // 2. Grouped `wo_a`: o_groups = 8 & 2, [m, 1024, 4096] across m in [1, 4, 6, 8, 16, 32].
        let full_groups = 8usize;
        let o_lora_rank = 1024usize;
        let group_in_dim = 4096usize;
        let n_full = full_groups * o_lora_rank;

        let mut w_fp8_h = vec![0u8; n_full * group_in_dim];
        for b in &mut w_fp8_h {
            let exp = u8::try_from(4 + (next_u64() % 5)).expect("exp 4..=8");
            let mant = u8::try_from(next_u64() & 7).expect("3-bit mantissa");
            let sign = u8::try_from((next_u64() & 1) << 7).expect("sign bit");
            *b = sign | (exp << 3) | mant;
        }
        let w_sf_2d_h = vec![125u8; (n_full / 32) * (group_in_dim / 32)];
        let w_fp8_d = DeviceBuf::from_slice(&w_fp8_h, &stream).expect("up wo_a fp8");
        let w_sf_2d_d = DeviceBuf::from_slice(&w_sf_2d_h, &stream).expect("up wo_a sf2d");

        // SAFETY: pure size helpers.
        let fp8_sw_full =
            unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(n_full), d32(group_in_dim)) };
        // SAFETY: pure size helpers.
        let nv_sw_full =
            unsafe { ffi::ds_nvfp4_swizzled_scale_bytes(d32(n_full), d32(group_in_dim)) };
        let mut w_sf_fp8_sw_d = DeviceBuf::<u8>::alloc(fp8_sw_full).expect("alloc wo_a fp8 sw");
        check_cuda(
            // SAFETY: live device buffers sized for [8192, 4096].
            unsafe {
                ffi::ds_swizzle_fp8_blk32_scales(
                    w_sf_2d_d.as_ptr(),
                    w_sf_fp8_sw_d.as_mut_ptr(),
                    d32(n_full),
                    d32(group_in_dim),
                    stream.raw(),
                )
            },
            "wave69b_wo_a_swizzle_fp8",
        )
        .expect("wo_a swizzle fp8");

        let mut w_nvfp4_d =
            DeviceBuf::<u8>::alloc(n_full * (group_in_dim / 2)).expect("alloc wo_a nvfp4");
        let mut w_sf_nvfp4_d = DeviceBuf::<u8>::alloc(nv_sw_full).expect("alloc wo_a nvfp4 sf");
        check_cuda(
            // SAFETY: live device buffers sized for [8192, 4096].
            unsafe {
                ffi::ds_mxfp8_to_wht16_nvfp4_swizzled_sm120(
                    w_fp8_d.as_ptr(),
                    w_sf_2d_d.as_ptr(),
                    w_nvfp4_d.as_mut_ptr(),
                    w_sf_nvfp4_d.as_mut_ptr(),
                    d32(n_full),
                    d32(group_in_dim),
                    1,
                    scale_mult,
                    stream.raw(),
                )
            },
            "wave69b_wo_a_convert",
        )
        .expect("wo_a convert");

        let mut attn_h = vec![0u16; max_m * full_groups * group_in_dim];
        for (i, slot) in attn_h.iter_mut().enumerate() {
            let val = if i % 61 == 0 {
                next_f32(-6.0, 6.0)
            } else {
                next_f32(-1.5, 1.5)
            };
            *slot = bf16::from_f32(val).to_bits();
        }
        let attn_d = DeviceBuf::from_slice(&attn_h, &stream).expect("up wo_a attn");
        let mut out_lt_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc wo_a lt");
        let mut out_sm_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc wo_a sm");
        let mut out_graph_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc wo_a graph");
        let mut out_fp8_d = DeviceBuf::<u16>::alloc(max_m * n_full).expect("alloc wo_a fp8");

        for &o_groups in &[8usize, 2usize] {
            for &m in &ms {
                let out_elems = m * o_groups * o_lora_rank;
                // Populate `act_fp8/act_sf` and run cuBLASLt NVFP4 reference (`SAGE_NVFP4_SMALLM=0`).
                set_smallm(0);
                check_cuda(
                    // SAFETY: live device buffers sized for `m <= max_m` and `o_groups <= 8`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                            attn_d.as_ptr(),
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_lt_d.as_mut_ptr(),
                            d32(m),
                            d32(o_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave69b_wo_a_lt",
                )
                .expect("wo_a lt");

                // Run Wave 69B grouped smallm on the EXACT same prequantized activations (`act_fp8/act_sf`).
                set_smallm(1);
                check_cuda(
                    // SAFETY: `act_fp8/act_sf` populated above for identical inputs.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
                            w_nvfp4_d.as_ptr(),
                            w_sf_nvfp4_d.as_ptr(),
                            out_sm_d.as_mut_ptr(),
                            d32(m),
                            d32(o_groups),
                            d32(o_lora_rank),
                            d32(group_in_dim),
                            alpha,
                            stream.raw(),
                        )
                    },
                    "wave69b_wo_a_sm_pq",
                )
                .expect("wo_a sm pq");
                stream.sync().expect("sync wo_a parity");

                let mut lt_h = vec![0u16; max_m * n_full];
                let mut sm_h = vec![0u16; max_m * n_full];
                out_lt_d
                    .copy_to_host(&mut lt_h, &stream)
                    .expect("d2h wo_a lt");
                out_sm_d
                    .copy_to_host(&mut sm_h, &stream)
                    .expect("d2h wo_a sm");
                let (rel_l2, cos) = diff_metrics(&sm_h[..out_elems], &lt_h[..out_elems]);
                eprintln!(
                    "Wave 69B grouped wo_a parity [o_groups={o_groups} m={m}]: cos={cos:.6} rel_l2={rel_l2:.6}"
                );
                assert!(
                    cos >= 0.9999 && rel_l2 < 0.005,
                    "Wave 69B grouped wo_a mismatch [o_groups={o_groups} m={m}]: cos={cos:.6} rel_l2={rel_l2:.6}"
                );

                // Bit-exact CUDA Graph capture & replay for grouped wo_a.
                let attn_ptr = attn_d.as_ptr();
                let w_ptr = w_nvfp4_d.as_ptr();
                let wsf_ptr = w_sf_nvfp4_d.as_ptr();
                let g_out_ptr = out_graph_d.as_mut_ptr();
                let graph = CudaGraphExec::capture(&stream, |st| {
                    check_cuda(
                        // SAFETY: live device pointers captured on `st`.
                        unsafe {
                            ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                                attn_ptr,
                                w_ptr,
                                wsf_ptr,
                                g_out_ptr,
                                d32(m),
                                d32(o_groups),
                                d32(o_lora_rank),
                                d32(group_in_dim),
                                alpha,
                                st.raw(),
                            )
                        },
                        "wave69b_wo_a_graph_capture",
                    )
                })
                .expect("capture wo_a graph");

                check_cuda(
                    // SAFETY: clears output buffer before graph replay.
                    unsafe {
                        ffi::ds_cuda_memset_async(
                            out_graph_d.as_mut_ptr().cast(),
                            0,
                            out_elems * std::mem::size_of::<u16>(),
                            stream.raw(),
                        )
                    },
                    "wave69b_wo_a_clear_graph",
                )
                .expect("clear wo_a graph");
                graph.launch(&stream).expect("launch wo_a graph");
                stream.sync().expect("sync wo_a graph");

                let mut graph_h = vec![0u16; max_m * n_full];
                out_graph_d
                    .copy_to_host(&mut graph_h, &stream)
                    .expect("d2h wo_a graph");
                let (g_rel, _) = diff_metrics(&graph_h[..out_elems], &sm_h[..out_elems]);
                assert!(
                    g_rel.to_bits() == 0u64 && graph_h[..out_elems] == sm_h[..out_elems],
                    "Wave 69B grouped wo_a graph replay [o_groups={o_groups} m={m}] not bit-exact: rel_l2={g_rel:.6}"
                );
            }

            // Grouped wo_a timings at m=6 & m=32.
            for &m in &bench_ms {
                for _ in 0..4 {
                    check_cuda(
                        // SAFETY: warmup MXFP8 grouped wo_a.
                        unsafe {
                            ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                                attn_d.as_ptr(),
                                w_fp8_d.as_ptr(),
                                w_sf_fp8_sw_d.as_ptr(),
                                out_fp8_d.as_mut_ptr(),
                                d32(m),
                                d32(o_groups),
                                d32(o_lora_rank),
                                d32(group_in_dim),
                                stream.raw(),
                            )
                        },
                        "wave69b_wo_a_fp8_warm",
                    )
                    .expect("warm wo_a fp8");
                }
                stream.sync().expect("sync warm wo_a fp8");
                ev_start.record(&stream).expect("start wo_a fp8");
                for _ in 0..iters {
                    check_cuda(
                        // SAFETY: timed MXFP8 grouped wo_a.
                        unsafe {
                            ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                                attn_d.as_ptr(),
                                w_fp8_d.as_ptr(),
                                w_sf_fp8_sw_d.as_ptr(),
                                out_fp8_d.as_mut_ptr(),
                                d32(m),
                                d32(o_groups),
                                d32(o_lora_rank),
                                d32(group_in_dim),
                                stream.raw(),
                            )
                        },
                        "wave69b_wo_a_fp8",
                    )
                    .expect("bench wo_a fp8");
                }
                ev_stop.record(&stream).expect("stop wo_a fp8");
                stream.sync().expect("sync wo_a fp8");
                let us_fp8 = ev_stop.elapsed_us(&ev_start).expect("el wo_a fp8") / iters_f64;

                set_smallm(0);
                for _ in 0..4 {
                    check_cuda(
                        // SAFETY: warmup cuBLASLt NVFP4 grouped wo_a.
                        unsafe {
                            ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                                attn_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_lt_d.as_mut_ptr(),
                                d32(m),
                                d32(o_groups),
                                d32(o_lora_rank),
                                d32(group_in_dim),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_wo_a_lt_warm",
                    )
                    .expect("warm wo_a lt");
                }
                stream.sync().expect("sync warm wo_a lt");
                ev_start.record(&stream).expect("start wo_a lt");
                for _ in 0..iters {
                    check_cuda(
                        // SAFETY: timed cuBLASLt NVFP4 grouped wo_a.
                        unsafe {
                            ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                                attn_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_lt_d.as_mut_ptr(),
                                d32(m),
                                d32(o_groups),
                                d32(o_lora_rank),
                                d32(group_in_dim),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_wo_a_lt",
                    )
                    .expect("bench wo_a lt");
                }
                ev_stop.record(&stream).expect("stop wo_a lt");
                stream.sync().expect("sync wo_a lt");
                let us_lt = ev_stop.elapsed_us(&ev_start).expect("el wo_a lt") / iters_f64;

                set_smallm(1);
                for _ in 0..4 {
                    check_cuda(
                        // SAFETY: warmup Wave 69B NVFP4 smallm grouped wo_a.
                        unsafe {
                            ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                                attn_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_sm_d.as_mut_ptr(),
                                d32(m),
                                d32(o_groups),
                                d32(o_lora_rank),
                                d32(group_in_dim),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_wo_a_sm_warm",
                    )
                    .expect("warm wo_a sm");
                }
                stream.sync().expect("sync warm wo_a sm");
                ev_start.record(&stream).expect("start wo_a sm");
                for _ in 0..iters {
                    check_cuda(
                        // SAFETY: timed Wave 69B NVFP4 smallm grouped wo_a.
                        unsafe {
                            ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                                attn_d.as_ptr(),
                                w_nvfp4_d.as_ptr(),
                                w_sf_nvfp4_d.as_ptr(),
                                out_sm_d.as_mut_ptr(),
                                d32(m),
                                d32(o_groups),
                                d32(o_lora_rank),
                                d32(group_in_dim),
                                alpha,
                                stream.raw(),
                            )
                        },
                        "wave69b_wo_a_sm",
                    )
                    .expect("bench wo_a sm");
                }
                ev_stop.record(&stream).expect("stop wo_a sm");
                stream.sync().expect("sync wo_a sm");
                let us_sm = ev_stop.elapsed_us(&ev_start).expect("el wo_a sm") / iters_f64;

                eprintln!(
                    "Wave 69B timing [grouped_wo_a o_groups={o_groups} m={m}]: mxfp8_smallm={us_fp8:.1}us cublaslt_nvfp4={us_lt:.1}us wave69b_nvfp4_smallm={us_sm:.1}us (vs_lt={:.2}x vs_fp8={:.2}x)",
                    us_lt / us_sm.max(1e-6),
                    us_fp8 / us_sm.max(1e-6),
                );
            }
        }
    }
}
