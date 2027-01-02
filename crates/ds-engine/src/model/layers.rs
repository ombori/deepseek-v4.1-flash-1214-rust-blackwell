use crate::nums::{count_i32, dim_i16, size_f32};

use super::{
    CudaStream, Gb300ModelRunner, LmHeadMode, PROGRESSIVE_LM_HEAD_MAX_CANDS,
    PROGRESSIVE_LM_HEAD_MAX_M, Result, WINDOW_RING_CAP, check_cuda, ds41, ffi,
};

impl Gb300ModelRunner {
    #[inline]
    pub(super) fn has_engram_wait(&self) -> bool {
        self.engram_table_ptrs.is_some() || self.shared_engram.is_some()
    }

    /// Wave 45A: Effective compressed-KV length and active `topk_idxs` row layout for `layer`.
    ///
    /// Returns `Some((eff_comp_len, eff_index_topk, topk_row))` for compressed-KV layers
    /// (`layer.kv_src_idx.is_some()`) and `None` for pure-SWA layers (`L0..L1`).
    /// Because `kv_src_idx` and `compress_ratio` are identical across an indexer layer and every
    /// downstream layer reusing `d_active_topk_idxs` (`L2..L7`, `L8..L13`, `L14..L19`, `L20..L39`),
    /// all writers (indexer + window mask) and readers (paged MLA) share the exact same
    /// `topk_row = SLIDING_WINDOW + eff_index_topk` row stride. On `ctx_bucket == 0`
    /// (`eff_max_ctx = 512`), this tightens `topk_row` from `640` (40 tiles) to `384` (24 tiles =
    /// -40% MLA tiles) on all 18 `compress_ratio == 2` layers (`L2..L19`) while supplying exact
    /// `eff_comp_len` to paged MLA for auto GroupQ-SplitKV gating.
    #[inline]
    fn layer_eff_comp_and_topk(
        &self,
        layer: &super::LayerWeights,
        eff_max_ctx: usize,
    ) -> Option<(usize, usize, usize)> {
        let src = layer.kv_src_idx?;
        let max_comp_len = self.scratch.compress_max_lens[src];
        let capped_ctx = eff_max_ctx.clamp(1, self.scratch.max_seq_len);
        let ratio = layer.compress_ratio.max(1);
        let eff_comp_len = max_comp_len.min(capped_ctx.div_ceil(ratio)).max(1);
        let eff_index_topk = eff_comp_len.next_multiple_of(16).min(ds41::INDEX_TOPK);
        Some((
            eff_comp_len,
            eff_index_topk,
            ds41::SLIDING_WINDOW + eff_index_topk,
        ))
    }

    #[inline]
    pub(super) fn engram_ready_ptr(&self, idx: usize) -> *const u32 {
        if let Some(se) = self.shared_engram {
            // SAFETY: Rank 0's portable pinned `d_engram_ready` holds 2 words for the runner lifetime.
            unsafe { crate::nums::addr_ptr::<u32>(se.ready).add(idx) }
        } else {
            // SAFETY: `self.scratch.d_engram_ready` holds 2 words.
            unsafe { self.scratch.d_engram_ready.as_ptr().add(idx) }
        }
    }

    #[inline]
    pub(super) fn engram_expected_ptr(&self) -> *const u32 {
        if let Some(se) = self.shared_engram {
            crate::nums::addr_ptr::<u32>(se.expected)
        } else {
            self.scratch.d_engram_expected.as_ptr()
        }
    }

    #[inline]
    pub(super) fn engram_emb_ptr(&self, idx: usize) -> *const u16 {
        self.engram_emb_ptr_at(idx, 0)
    }

    #[inline]
    pub(super) fn engram_emb_ptr_at(&self, idx: usize, row_off: usize) -> *const u16 {
        let elem_off = row_off * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
        let base = if let Some(se) = self.shared_engram {
            crate::nums::addr_ptr::<u16>(se.emb[idx])
        } else {
            self.scratch.engram_emb_uva[idx].as_ptr()
        };
        // SAFETY: `row_off` is bounded by the `engram_emb_uva` allocation capacity.
        unsafe { base.add(elem_off) }
    }

    /// Resolve raw-MXFP8 `(fp8_ptr, sf_ptr)` pointers for token row `row_off` when `engram_emb_uva[idx]`
    /// is partitioned into `[0 .. cap_rows * 6144)` FP8 bytes followed by `[cap_rows * 6144 .. cap_rows * 6336)`
    /// linear UE8M0 scale bytes (fits inside the existing `cap_rows * 12288`-byte staging buffer).
    #[inline]
    pub(super) fn engram_raw_mxfp8_ptrs_at(
        &self,
        idx: usize,
        cap_rows: usize,
        row_off: usize,
    ) -> (*const u8, *const u8) {
        let fp8_off = row_off * ds_engram::ENGRAM_RAW_FP8_BYTES_PER_TOK;
        let sf_base = cap_rows * ds_engram::ENGRAM_RAW_FP8_BYTES_PER_TOK;
        let sf_off = sf_base + row_off * ds_engram::ENGRAM_RAW_SCALE_BYTES_PER_TOK;
        let base_u8 = if let Some(se) = self.shared_engram {
            crate::nums::addr_ptr::<u8>(se.emb[idx])
        } else {
            self.scratch.engram_emb_uva[idx].as_ptr().cast::<u8>()
        };
        #[expect(
            clippy::multiple_unsafe_ops_per_block,
            reason = "both byte offsets index disjoint FP8 and scale halves of the same live `engram_emb_uva` buffer"
        )]
        // SAFETY: `cap_rows * (6144 + 192) <= cap_rows * 12288` bytes of `engram_emb_uva`, and `row_off < cap_rows`.
        unsafe {
            (base_u8.add(fp8_off), base_u8.add(sf_off))
        }
    }

    /// Wave 28C: Execute Engram wait + native raw-MXFP8 `wkv` GEMM (zero BF16 dequant, zero GPU
    /// re-quant) + Engram gating on `h_a` (`[b, HC_MULT, HIDDEN_SIZE]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the Engram wait + wkv + gate launch sequence in record_layer_attn_inner_slice"
    )]
    pub(super) fn record_engram_raw_mxfp8(
        &self,
        eng: &super::EngramLayerWeights,
        h_a: *mut u16,
        a_fp8_raw: *const u8,
        a_sf_raw: *const u8,
        b: usize,
        skip_engram_wait: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        if self.has_engram_wait() && !skip_engram_wait {
            check_cuda(
                // SAFETY: the kernel waits on Rank 0's portable pinned epoch flag cell.
                unsafe {
                    ffi::ds_wait_uva_flag_u32(
                        self.engram_ready_ptr(eng.layer_hash_idx),
                        self.engram_expected_ptr(),
                        s,
                    )
                },
                "engram_wait_uva_flag",
            )?;
        }
        check_cuda(
            // SAFETY: `a_fp8_raw` (`[b, eng.wkv.k]`) and `a_sf_raw` (`[b, eng.wkv.k / 32]`) are
            // live UVA/device buffers sized for `b`, and `engram_kv_proj` is sized for `[b, eng.wkv.n]`.
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16_raw_mxfp8(
                    a_fp8_raw,
                    a_sf_raw,
                    eng.wkv.weight.as_ptr(),
                    eng.wkv.scale_swizzled.as_ptr(),
                    self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(eng.wkv.n),
                    count_i32(eng.wkv.k),
                    s,
                )
            },
            "engram_wkv_raw_mxfp8",
        )?;
        check_cuda(
            // SAFETY: `h_a`, `engram_kv_proj`, `q_weight`, and `k_weight` are live device buffers sized for `b`.
            unsafe {
                ffi::ds_engram_gate_bf16(
                    h_a,
                    self.scratch.engram_kv_proj.as_ptr(),
                    eng.q_weight.as_ptr(),
                    eng.k_weight.as_ptr(),
                    count_i32(b),
                    d,
                    hc,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "engram_gate",
        )
    }

    /// Record the pre-MoE portion of layer `lid` (static pointers -> 100% CUDA Graph capturable!).
    /// When `real_kv == true`, executes exact DeepSeek-V4.1 Engram (L1/L14), dual `RoPE` (10k SW / 160k `YaRN`),
    /// per-sequence sliding-window KV scatter, 4-source Compressor, 8-source Lightning Indexer, and dual-KV MLA!
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn record_layer_pre_moe(
        &self,
        lid: usize,
        b: usize,
        real_kv: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        let use_router_hc_mega = self.record_layer_attn_inner(
            lid,
            b,
            0,
            None,
            real_kv,
            false,
            self.scratch.max_seq_len,
            stream,
            None,
        )?;
        self.record_layer_ffn_replicated(lid, b, use_router_hc_mega, stream)
    }

    /// Attention + Engram + Compressor + Indexer + HC-post-attn + FFN pre-norm up to `scratch.h_norm`.
    /// Shared identically across `DP=1` (`for_dp = false`) and `DP=N` (`for_dp = true`).
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "internal helper sharing exact attention launch sequence across DP=1 and DP=N"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "optional profiling events and effective context ceiling for SAGE_PHASE_PROFILE / DP bucketing"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "linear CUDA kernel sequence preserving exact stream dependencies"
    )]
    pub(super) fn record_layer_attn_inner(
        &self,
        lid: usize,
        b: usize,
        engram_row_off: usize,
        engram_raw_cap_rows: Option<usize>,
        real_kv: bool,
        for_dp: bool,
        eff_max_ctx: usize,
        stream: &CudaStream,
        attn_prof: Option<&[ds_cuda::CudaEvent; 6]>,
    ) -> Result<bool> {
        self.record_layer_attn_inner_slice(
            lid,
            0,
            b,
            engram_row_off,
            engram_raw_cap_rows,
            real_kv,
            for_dp,
            true,
            false,
            eff_max_ctx,
            stream,
            &self.aux_stream,
            attn_prof,
        )
    }

    /// Attention + Engram + Compressor + Indexer + HC-post-attn + FFN pre-norm for local micro-batch
    /// slice `[row_off .. row_off + b]` using an explicit `aux_stream` (supports Green Context DBO!).
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "internal helper sharing exact attention launch sequence across DP=1, DP=N, and DBO micro-batches"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "micro-batch slice offsets, explicit aux stream, and optional profiling events"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "linear CUDA kernel sequence preserving exact stream dependencies"
    )]
    pub(super) fn record_layer_attn_inner_slice(
        &self,
        lid: usize,
        row_off: usize,
        b: usize,
        engram_row_off: usize,
        engram_raw_cap_rows: Option<usize>,
        real_kv: bool,
        for_dp: bool,
        extract_dspark: bool,
        skip_engram_wait: bool,
        eff_max_ctx: usize,
        stream: &CudaStream,
        aux_stream: &CudaStream,
        attn_prof: Option<&[ds_cuda::CudaEvent; 6]>,
    ) -> Result<bool> {
        if b == 0 {
            return Ok(false);
        }
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let aux = aux_stream.raw();
        let layer = &self.layers[lid];

        let layer_comp_topk = self.layer_eff_comp_and_topk(layer, eff_max_ctx);
        let topk_row_stride =
            layer_comp_topk.map_or(ds41::SLIDING_WINDOW, |(_, _, topk_row)| topk_row);
        // SAFETY: all persistent per-token buffers are sized for `max_batch >= row_off + b`.
        let (
            h_a,
            h_b,
            pm_a,
            pm_b,
            h_norm_p,
            sub_out_p,
            post_mix_p,
            comb_mix_p,
            tids_p,
            pos_p,
            slots_p,
            init_pre_p,
            cand_blocks_p,
            active_topk_p,
        ) = unsafe {
            (
                self.scratch
                    .h_hc
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HC_MULT * ds41::HIDDEN_SIZE),
                self.scratch
                    .h_hc_alt
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HC_MULT * ds41::HIDDEN_SIZE),
                self.scratch
                    .pre_mix
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HC_MULT),
                self.scratch
                    .next_pre_mix
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HC_MULT),
                self.scratch
                    .h_norm
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HIDDEN_SIZE),
                self.scratch
                    .sub_out
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HIDDEN_SIZE),
                self.scratch
                    .post_mix
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HC_MULT),
                self.scratch
                    .comb_mix
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HC_MULT * ds41::HC_MULT),
                self.scratch.d_token_ids.as_ptr().add(row_off),
                self.scratch.d_pos_ids.as_ptr().add(row_off),
                self.scratch.d_seq_slots.as_ptr().add(row_off),
                self.scratch
                    .d_init_pre
                    .as_ptr()
                    .add(row_off * ds41::HC_MULT),
                self.scratch
                    .cand_blocks
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::CANDIDATE_TOPK_BLOCKS),
                self.scratch
                    .d_active_topk_idxs
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * topk_row_stride),
            )
        };

        if lid == 0 {
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        init_pre_p.cast(),
                        b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "init_pre_mix_d2d",
            )?;
            if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            tids_p,
                            embed.as_ptr(),
                            h_a,
                            count_i32(b),
                            d,
                            hc,
                            s,
                        )
                    },
                    "embed_expand_hc",
                )?;
            }
        }

        // 0. DeepSeek-V4.1 Engram n-gram gating at layers 1 & 14 (0 HBM for 189 GiB host mmap tables!)
        if real_kv && let Some(ref eng) = layer.engram {
            if let Some(raw_cap_rows) = engram_raw_cap_rows {
                let (a_fp8_raw, a_sf_raw) = self.engram_raw_mxfp8_ptrs_at(
                    eng.layer_hash_idx,
                    raw_cap_rows,
                    engram_row_off + row_off,
                );
                self.record_engram_raw_mxfp8(
                    eng,
                    h_a,
                    a_fp8_raw,
                    a_sf_raw,
                    b,
                    skip_engram_wait,
                    stream,
                )?;
            } else {
                if self.has_engram_wait() && !skip_engram_wait {
                    check_cuda(
                        // SAFETY: the kernel waits on Rank 0's portable pinned epoch flag cell.
                        unsafe {
                            ffi::ds_wait_uva_flag_u32(
                                self.engram_ready_ptr(eng.layer_hash_idx),
                                self.engram_expected_ptr(),
                                s,
                            )
                        },
                        "engram_wait_uva_flag",
                    )?;
                }
                check_cuda(
                    // SAFETY: `engram_emb_ptr` points to portable pinned BF16 rows sized for `b`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.engram_emb_ptr_at(eng.layer_hash_idx, engram_row_off + row_off),
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale_swizzled.as_ptr(),
                            self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(eng.wkv.n),
                            count_i32(eng.wkv.k),
                            s,
                        )
                    },
                    "engram_wkv",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_engram_gate_bf16(
                            h_a,
                            self.scratch.engram_kv_proj.as_ptr(),
                            eng.q_weight.as_ptr(),
                            eng.k_weight.as_ptr(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "engram_gate",
                )?;
            }
        }

        // 0b. Extract DSpark target hidden h.mean(dim=2) right before layers 37, 38, 39!
        if real_kv
            && extract_dspark
            && let Some(ref dsp) = self.dspark
            && (37..=39).contains(&lid)
        {
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_extract_hc_mean_bf16(
                        h_a,
                        dsp.main_hidden.as_ptr().cast_mut(),
                        count_i32(lid - 37),
                        3,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "dspark_extract_hc_mean",
            )?;
        }

        // 1. Fused hc_pre + attn_norm (skipped when already cross-layer fused into previous layer's hc_post_ffn!).
        let attn_norm_prefused = lid > 0 && !(real_kv && layer.engram.is_some());
        let wq_a_kv_nv = layer.wq_a_kv.nvfp4_for_m(b);
        if !attn_norm_prefused {
            let err = if wq_a_kv_nv.is_some() {
                // SAFETY: live device buffers sized for `b` on stream `s`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                }
            } else {
                // SAFETY: live device buffers sized for `b` on stream `s`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                }
            };
            check_cuda(err, "hc_pre_attn_norm")?;
        }

        // 2. ONE contention-free stacked wq_a_kv [1792, 5120] GEMM (WHT-16 NVFP4 when enabled, else pre-quantized MXFP8!),
        //    then FORK aux_stream for fused 1.4us kv_norm+rope+write (ev_join_kv) + hc_attn_mixes behind MLA+wo_a+wo_b!
        let win_layer_off = lid * self.scratch.max_batch * WINDOW_RING_CAP * super::WIN_KV_BYTES;
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = if real_kv && layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };
        let wq_a_err = if let Some(nv) = wq_a_kv_nv {
            // SAFETY: live device buffers sized for `b` on stream `s`.
            unsafe {
                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                    h_norm_p,
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    self.scratch.qr.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(layer.wq_a_kv.n),
                    count_i32(layer.wq_a_kv.k),
                    nv.alpha,
                    s,
                )
            }
        } else {
            // SAFETY: live device buffers sized for `b` on stream `s`.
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
            }
        };
        check_cuda(wq_a_err, "wq_a_kv")?;
        self.ev_fork_attn.record(stream)?;
        self.ev_fork_attn.wait_on(aux_stream)?;
        if let Some(ev) = attn_prof {
            ev[0].record(stream)?;
        }
        let skip_idx_score = real_kv
            && layer.indexer.as_ref().is_some_and(|idx| {
                let max_comp_len = self.scratch.compress_max_lens[idx.kv_src_idx];
                let capped_ctx = eff_max_ctx.clamp(1, self.scratch.max_seq_len);
                let eff_comp_len = max_comp_len.min(capped_ctx.div_ceil(idx.ratio)).max(1);
                eff_comp_len <= ds41::INDEX_TOPK
            });
        if real_kv {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        pos_p,
                        slots_p,
                        self.scratch
                            .window_kv
                            .as_ptr()
                            .cast_mut()
                            .add(win_layer_off),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        aux,
                    )
                },
                "kv_norm_rope_scatter_aux",
            )?;
            // Run Compressor + Indexer K-append + weights_proj on aux_stream (workspace[1]) CONCURRENTLY
            // with q_norm + wq_b + indexer_wq_b + indexer_rope_q on main_stream (workspace[0])!
            if let Some(ref idx) = layer.indexer {
                if let Some(ref comp) = layer.compressor {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_p,
                                comp.wkv.as_ptr(),
                                self.scratch.comp_kv_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::HEAD_DIM),
                                d,
                                aux,
                            )
                        },
                        "comp_wkv_aux",
                    )?;
                    let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_p,
                                    wg.as_ptr(),
                                    self.scratch.comp_sc_f32.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(ds41::HEAD_DIM),
                                    d,
                                    aux,
                                )
                            },
                            "comp_wgate_aux",
                        )?;
                        (
                            self.scratch.comp_sc_f32.as_ptr(),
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
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_compressor_pool_norm_bf16(
                                self.scratch.comp_kv_f32.as_ptr(),
                                sc_ptr,
                                comp.norm.as_ptr(),
                                kv_st_ptr,
                                sc_st_ptr,
                                pos_p,
                                slots_p,
                                self.scratch.comp_latent.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(comp.ratio),
                                ds41::RMS_NORM_EPS,
                                aux,
                            )
                        },
                        "compressor_pool_norm_aux",
                    )?;
                    let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                    let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.comp_latent.as_ptr(),
                                wk.as_ptr(),
                                self.scratch.idx_k_raw_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::HEAD_DIM),
                                aux,
                            )
                        },
                        "indexer_wk_aux",
                    )?;
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                            ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                                self.scratch.idx_k_raw_f32.as_ptr(),
                                kn.as_ptr(),
                                self.scratch.comp_latent.as_ptr(),
                                rope_ptr,
                                pos_p,
                                slots_p,
                                pkv.index_k_pool.as_ptr().cast_mut(),
                                pkv.compress_kv_pool.as_ptr().cast_mut(),
                                pkv.page_table.as_ptr(),
                                pkv.max_pages_i32(),
                                count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                count_i32(b),
                                count_i32(comp.ratio),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                aux,
                            )
                        },
                        "indexer_append_k_and_rope_latent_aux",
                    )?;
                }
                // Wave 43C-1: When `eff_comp_len <= INDEX_TOPK`, every compressed key is automatically
                // in top-512 (Wave 43C-2 short-circuits without reading `idx_q_bf16` or `idx_w_f32`).
                if !skip_idx_score {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_p,
                                idx.weights_proj.as_ptr(),
                                self.scratch.idx_w_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::INDEX_N_HEADS),
                                d,
                                aux,
                            )
                        },
                        "indexer_weights_proj_aux",
                    )?;
                }
            }
        } else {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_mxfp8(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        pos_p,
                        self.scratch.kv_cur.as_ptr().cast_mut(),
                        self.scratch
                            .window_kv
                            .as_ptr()
                            .cast_mut()
                            .add(win_layer_off),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        aux,
                    )
                },
                "kv_norm_rope_write_aux",
            )?;
        }
        self.ev_join_kv.record(aux_stream)?;

        // 3. Q projection + (when real_kv) Lightning Indexer (100% bit-exact BF16 qr_norm, reusing MXFP8 quant!).
        if real_kv && let Some(idx) = layer.indexer.as_ref() {
            if skip_idx_score {
                // Wave 43C-1: `eff_comp_len <= INDEX_TOPK` -> skip `idx.wq_b` + `idx_rope` and run fused `q_norm + wq_b`!
                let err = if let Some(nv) = layer.wq_b.nvfp4_for_m(b) {
                    // SAFETY: live device buffers sized for `b`; fused RMSNorm + WHT-16 NVFP4 GEMM writes `scratch.q`.
                    unsafe {
                        ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(layer.wq_b.n),
                            count_i32(layer.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            nv.alpha,
                            s,
                        )
                    }
                } else if b == 1 {
                    // SAFETY: live device buffers sized for `b = 1`; fused RMSNorm + FP8 GEMV writes `scratch.q`.
                    unsafe {
                        ffi::ds_rmsnorm_fp8_block32_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(layer.wq_b.n),
                            count_i32(layer.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                } else {
                    // SAFETY: live device buffers sized for `b`; fused RMSNorm + MXFP8 GEMM writes `scratch.q`.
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
                    }
                };
                check_cuda(err, "q_norm_wq_b_skip_idx")?;
            } else {
                if let Some(nv) = layer.wq_b.nvfp4_for_m(b) {
                    // Wave 61A / 64A: Fused `q_norm + WHT-16 NVFP4 + wq_b`; `idx.wq_b` stays MXFP8 reading
                    // intact strided `scratch.qr` + `layer.q_norm` (does not assume `act_fp8` holds MXFP8).
                    check_cuda(
                        // SAFETY: live device buffers sized for `b` on stream `s`.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                                self.scratch.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                nv.weight.as_ptr(),
                                nv.scale_swizzled.as_ptr(),
                                self.scratch.q.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(layer.wq_b.n),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                nv.alpha,
                                s,
                            )
                        },
                        "q_norm_wq_b_wht16_nvfp4_idx",
                    )?;
                    check_cuda(
                        // SAFETY: `scratch.qr` and `layer.q_norm` are read-only; reuses warmed MXFP8 plan for `idx.wq_b`.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                self.scratch.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                idx.wq_b.weight.as_ptr(),
                                idx.wq_b.scale_swizzled.as_ptr(),
                                self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(idx.wq_b.n),
                                count_i32(idx.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "indexer_wq_b_strided",
                    )?;
                } else if b == 1 {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_rmsnorm_strided_bf16(
                                self.scratch.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                self.scratch.qr_norm.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::Q_LORA_RANK),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "q_norm_strided",
                    )?;
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_fp8_block32_gemm_bf16(
                                self.scratch.qr_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale.as_ptr(),
                                self.scratch.q.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(layer.wq_b.n),
                                count_i32(layer.wq_b.k),
                                s,
                            )
                        },
                        "wq_b_post_qnorm",
                    )?;
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_fp8_block32_gemm_bf16(
                                self.scratch.qr_norm.as_ptr(),
                                idx.wq_b.weight.as_ptr(),
                                idx.wq_b.scale.as_ptr(),
                                self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(idx.wq_b.n),
                                count_i32(idx.wq_b.k),
                                s,
                            )
                        },
                        "indexer_wq_b",
                    )?;
                } else {
                    // Wave 56B: Fuse `q_norm + MXFP8 quant + wq_b` (eliminates standalone `ds_rmsnorm_strided_bf16`
                    // and `qr_norm` GDDR7 round-trip while populating `act_fp8/act_sf` reused by `idx.wq_b`!).
                    check_cuda(
                        // SAFETY: live device buffers sized for `b`; writes `qr_norm` MXFP8 quant into `act_fp8/act_sf`.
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
                        "q_norm_wq_b_idx",
                    )?;
                    check_cuda(
                        // SAFETY: reuses `qr_norm` MXFP8 quant in `act_fp8/act_sf` from `q_norm_wq_b_idx` above.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                idx.wq_b.weight.as_ptr(),
                                idx.wq_b.scale_swizzled.as_ptr(),
                                self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(idx.wq_b.n),
                                count_i32(idx.wq_b.k),
                                s,
                            )
                        },
                        "indexer_wq_b_prequant",
                    )?;
                }
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_rope_bf16(
                            self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                            rope_ptr,
                            pos_p,
                            count_i32(b),
                            count_i32(ds41::INDEX_N_HEADS),
                            count_i32(ds41::INDEX_HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            0,
                            s,
                        )
                    },
                    "indexer_rope_q",
                )?;
            }
            // Join aux_stream (kv_norm_rope_scatter + compressor + indexer_append_k + weights_proj) before scoring!
            self.ev_join_kv.wait_on(stream)?;
            if let Some(ev) = attn_prof {
                ev[1].record(stream)?;
            }
            let max_cand_blocks = self
                .scratch
                .max_seq_len
                .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
            let max_comp_len = self.scratch.compress_max_lens[idx.kv_src_idx];
            let capped_ctx = eff_max_ctx.clamp(1, self.scratch.max_seq_len);
            let eff_comp_len = max_comp_len.min(capped_ctx.div_ceil(idx.ratio)).max(1);
            let eff_cand_blocks = max_cand_blocks
                .min(capped_ctx.div_ceil(ds41::CANDIDATE_BLOCK_SIZE))
                .max(1);
            // Wave 50F: When `eff_comp_len <= CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE` (16,384),
            // 100% of blocks fit in the candidate set; bypassing `cand_mode = 1/2` is bit-exact and
            // avoids `indexer_select_candidate_blocks` + indirect 2,048-block scan on `c1..c64`.
            let cand_mode =
                if eff_comp_len <= ds41::CANDIDATE_TOPK_BLOCKS * ds41::CANDIDATE_BLOCK_SIZE {
                    0
                } else {
                    match lid {
                        ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                        l if l > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                        _ => 0,
                    }
                };
            let (score_stride, cand_block_stride, idx_row_tile) =
                super::decode_indexer_row_tile_plan(
                    b,
                    eff_comp_len,
                    eff_cand_blocks,
                    cand_mode,
                    self.scratch.idx_score_scratch.len(),
                    self.scratch.cand_block_scores.len(),
                );
            let idx_q_row = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
            let eff_index_topk = layer_comp_topk.map_or(ds41::INDEX_TOPK, |(_, k, _)| k);
            let topk_row = ds41::SLIDING_WINDOW + eff_index_topk;
            let pkv = &self.scratch.paged_kv[idx.kv_src_idx];
            let slot_min_win_pos_p = if lid >= super::ENC_SWA_LAYERS {
                self.scratch.d_slot_dec_min_win_pos.as_ptr()
            } else {
                std::ptr::null()
            };
            let mut off = 0usize;
            while off < b {
                let sub = (b - off).min(idx_row_tile);
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "row-tile pointer offsets and the strided indexer launch are one stream-ordered step"
                    )]
                    // SAFETY: all input/output buffers have >= b rows and `sub * score_stride <= idx_score_scratch.len()`,
                    // `sub * cand_block_stride <= cand_block_scores.len()` when `cand_mode == 1`, and
                    // `slot_min_win_pos_p` is null or indexed by `slots_p[tok] < max_batch` (0 = unmasked).
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged_masked(
                            self.scratch.idx_q_bf16.as_ptr().add(off * idx_q_row),
                            self.scratch
                                .idx_w_f32
                                .as_ptr()
                                .add(off * ds41::INDEX_N_HEADS),
                            pkv.index_k_pool.as_ptr(),
                            pkv.page_table.as_ptr(),
                            pkv.max_pages_i32(),
                            pos_p.add(off),
                            slots_p.add(off),
                            slot_min_win_pos_p,
                            self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                            self.scratch.cand_block_scores.as_ptr().cast_mut(),
                            cand_blocks_p.add(off * ds41::CANDIDATE_TOPK_BLOCKS),
                            active_topk_p.add(off * topk_row),
                            count_i32(sub),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(eff_index_topk),
                            count_i32(idx.ratio),
                            count_i32(max_comp_len),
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
                    "indexer_score_topk_candidates",
                )?;
                off += sub;
            }
            // Wave 56B: Build cross-layer GroupQ presched ONCE on each of the 8 indexer layers
            // for `c32` (`b == 64`) and `c64..c1024` (`96 <= b <= 2048`), reusing across all downstream layers!
            let presched_group_off = row_off.div_ceil(4);
            let presched_groups = b.div_ceil(4);
            if layer_comp_topk.is_some()
                && (b == 64 || (96..=2048).contains(&b))
                && presched_group_off + presched_groups <= 520
            {
                check_cuda(
                    // SAFETY: `slots_p`, `pos_p`, `active_topk_p` cover `[row_off..row_off+b]`;
                    // `presched_group_off` keeps half-0 (`0..h0/4`) and half-1 (`h0/4..`) strictly disjoint.
                    unsafe {
                        ffi::ds_mla_groupq_build_presched(
                            slots_p,
                            pos_p,
                            active_topk_p,
                            pkv.page_table.as_ptr(),
                            count_i32(b),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(topk_row),
                            4,
                            pkv.max_pages_i32(),
                            count_i32(presched_group_off),
                            1,
                            s,
                        )
                    },
                    "mla_groupq_build_presched",
                )?;
            }
        } else {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    if let Some(nv) = layer.wq_b.nvfp4_for_m(b) {
                        ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(layer.wq_b.n),
                            count_i32(layer.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            nv.alpha,
                            s,
                        )
                    } else if b == 1 {
                        ffi::ds_rmsnorm_fp8_block32_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(layer.wq_b.n),
                            count_i32(layer.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    } else {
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
                    }
                },
                "q_norm_wq_b",
            )?;
            if real_kv && layer.compress_ratio == 0 {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_build_window_topk_idxs_ring(
                            pos_p,
                            active_topk_p,
                            count_i32(b),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            s,
                        )
                    },
                    "build_window_topk_idxs",
                )?;
                if lid >= super::ENC_SWA_LAYERS {
                    check_cuda(
                        // SAFETY: `active_topk_p` has row stride `SLIDING_WINDOW` for pure-SWA layers;
                        // `d_slot_dec_min_win_pos` is indexed by `slots_p[tok] < max_batch`.
                        unsafe {
                            ffi::ds_mask_window_topk_per_slot_before_pos(
                                pos_p,
                                slots_p,
                                self.scratch.d_slot_dec_min_win_pos.as_ptr(),
                                active_topk_p,
                                count_i32(b),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(ds41::SLIDING_WINDOW),
                                s,
                            )
                        },
                        "mask_window_topk_per_slot_win",
                    )?;
                }
            }
            // Wait ONLY for kv_ring_write (already finished!) before fused RoPE+MLA+invRoPE+direct MXFP8!
            self.ev_join_kv.wait_on(stream)?;
            if let Some(ev) = attn_prof {
                ev[1].record(stream)?;
            }
        }
        if let Some(ev) = attn_prof {
            ev[2].record(stream)?;
        }

        // Record fork BEFORE launching MLA, then launch critical-path MLA FIRST on HIGH-priority stream
        // before queuing low-priority hc_attn_mixes_aux so aux_stream NEVER preempts MLA!
        let wo_a_nv = layer.wo_a.nvfp4_for_m(b);
        let wo_a_nv_fused = wo_a_nv.is_some() && b <= 2048;
        self.ev_fork_shared.record(stream)?;
        self.ev_fork_shared.wait_on(aux_stream)?;
        if real_kv {
            let (comp_ptr, comp_pt_ptr, comp_max_pages, max_comp, topk) =
                if let Some(src) = layer.kv_src_idx {
                    let pkv = &self.scratch.paged_kv[src];
                    let (eff_comp_len, _, topk_row) = layer_comp_topk.unwrap_or((
                        self.scratch.compress_max_lens[src],
                        ds41::INDEX_TOPK,
                        ds41::SLIDING_WINDOW + ds41::INDEX_TOPK,
                    ));
                    (
                        pkv.compress_kv_pool.as_ptr(),
                        pkv.page_table.as_ptr(),
                        pkv.max_pages_i32(),
                        count_i32(eff_comp_len),
                        count_i32(topk_row),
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
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the launch are one device step on the same stream"
                )]
                // SAFETY: the kernel only touches the live device/`UVA` ranges built above, which outlive the call and were sized for this shape, and every launch stays on the stream they were created on.
                unsafe {
                    let presched_group_off = row_off.div_ceil(4);
                    let presched_groups = b.div_ceil(4);
                    let use_cached_presched = layer_comp_topk.is_some()
                        && (b == 64 || (96..=2048).contains(&b))
                        && presched_group_off + presched_groups <= 520
                        && self.layers.get(2).is_some_and(|l| l.indexer.is_some());
                    if wo_a_nv_fused {
                        ffi::ds_sparse_mla_attn_rope_dual_qkv_nvfp4_paged_ex(
                            self.scratch.q.as_ptr(),
                            self.scratch.window_kv.as_ptr().add(win_layer_off),
                            comp_ptr,
                            comp_pt_ptr,
                            comp_max_pages,
                            slots_p,
                            layer.attn_sink.as_ptr(),
                            active_topk_p,
                            rope_ptr,
                            pos_p,
                            count_i32(b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            count_i32(ds41::O_GROUPS),
                            count_i32(WINDOW_RING_CAP),
                            max_comp,
                            topk,
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            i32::from(use_cached_presched),
                            count_i32(presched_group_off),
                            s,
                        )
                    } else if wo_a_nv.is_some() {
                        ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16_paged_ex(
                            self.scratch.q.as_ptr(),
                            self.scratch.window_kv.as_ptr().add(win_layer_off),
                            comp_ptr,
                            comp_pt_ptr,
                            comp_max_pages,
                            slots_p,
                            layer.attn_sink.as_ptr(),
                            active_topk_p,
                            rope_ptr,
                            pos_p,
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            count_i32(WINDOW_RING_CAP),
                            max_comp,
                            topk,
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            i32::from(use_cached_presched),
                            count_i32(presched_group_off),
                            s,
                        )
                    } else if b == 1 {
                        ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16_paged(
                            self.scratch.q.as_ptr(),
                            self.scratch.window_kv.as_ptr().add(win_layer_off),
                            comp_ptr,
                            comp_pt_ptr,
                            comp_max_pages,
                            slots_p,
                            layer.attn_sink.as_ptr(),
                            active_topk_p,
                            rope_ptr,
                            pos_p,
                            self.scratch.attn_out.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            count_i32(WINDOW_RING_CAP),
                            max_comp,
                            topk,
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            s,
                        )
                    } else {
                        ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged_ex(
                            self.scratch.q.as_ptr(),
                            self.scratch.window_kv.as_ptr().add(win_layer_off),
                            comp_ptr,
                            comp_pt_ptr,
                            comp_max_pages,
                            slots_p,
                            layer.attn_sink.as_ptr(),
                            active_topk_p,
                            rope_ptr,
                            pos_p,
                            count_i32(b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            count_i32(ds41::O_GROUPS),
                            count_i32(WINDOW_RING_CAP),
                            max_comp,
                            topk,
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            i32::from(use_cached_presched),
                            count_i32(presched_group_off),
                            s,
                        )
                    }
                },
                "sparse_mla_attn_rope_dual",
            )?;
        } else {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the launch are one device step on the same stream"
                )]
                // SAFETY: the kernel only touches the live device/`UVA` ranges built above, which outlive the call and were sized for this shape, and every launch stays on the stream they were created on.
                unsafe {
                    if wo_a_nv_fused {
                        ffi::ds_sparse_mla_attn_rope_qkv_nvfp4(
                            self.scratch.q.as_ptr(),
                            self.scratch.window_kv.as_ptr().add(win_layer_off),
                            layer.attn_sink.as_ptr(),
                            self.scratch.d_win_idxs.as_ptr(),
                            rope_ptr,
                            pos_p,
                            count_i32(b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            count_i32(ds41::O_GROUPS),
                            8,
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            s,
                        )
                    } else if wo_a_nv.is_some() {
                        ffi::ds_sparse_mla_attn_rope_qkv_bf16(
                            self.scratch.q.as_ptr(),
                            self.scratch.window_kv.as_ptr().add(win_layer_off),
                            layer.attn_sink.as_ptr(),
                            self.scratch.d_win_idxs.as_ptr(),
                            rope_ptr,
                            pos_p,
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            8,
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            s,
                        )
                    } else {
                        ffi::ds_sparse_mla_attn_rope_qkv_mxfp8(
                            self.scratch.q.as_ptr(),
                            self.scratch.window_kv.as_ptr().add(win_layer_off),
                            layer.attn_sink.as_ptr(),
                            self.scratch.d_win_idxs.as_ptr(),
                            rope_ptr,
                            pos_p,
                            count_i32(b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            count_i32(ds41::O_GROUPS),
                            8,
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            s,
                        )
                    }
                },
                "sparse_mla_attn_rope_mxfp8",
            )?;
        }
        if let Some(ev) = attn_prof {
            ev[3].record(stream)?;
        }
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if b <= 16 {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        post_mix_p,
                        comb_mix_p,
                        count_i32(lid),
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux,
                    )
                } else {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        post_mix_p,
                        comb_mix_p,
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux,
                    )
                }
            },
            "hc_attn_mixes_aux",
        )?;
        self.ev_join_attn.record(aux_stream)?;
        if let Some(nv_a) = wo_a_nv {
            // Wave 68B: Fused MLA WHT-16 NVFP4 prequant (`b <= 2048`) -> 1-call strided-batched `wo_a`;
            // rare `b > 2048` fallback quantizes BF16 MLA output from `scratch.q`.
            check_cuda(
                // SAFETY: `act_fp8/act_sf` (when `wo_a_nv_fused`) or `scratch.q` holds MLA output from above.
                unsafe {
                    if wo_a_nv_fused {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
                            nv_a.weight.as_ptr(),
                            nv_a.scale_swizzled.as_ptr(),
                            self.scratch.o_lora.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::O_GROUPS),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                            nv_a.alpha,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                            self.scratch.q.as_ptr(),
                            nv_a.weight.as_ptr(),
                            nv_a.scale_swizzled.as_ptr(),
                            self.scratch.o_lora.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::O_GROUPS),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                            nv_a.alpha,
                            s,
                        )
                    }
                },
                "grouped_wo_a_wht16_nvfp4",
            )?;
            let wo_b_err = if let Some(nv) = layer.wo_b.nvfp4_for_m(b) {
                // SAFETY: live device buffers sized for `b` on stream `s`.
                unsafe {
                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        sub_out_p,
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        nv.alpha,
                        s,
                    )
                }
            } else if b == 1 {
                // SAFETY: live device buffers sized for `b = 1` on stream `s`.
                unsafe {
                    ffi::ds_fp8_block32_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale.as_ptr(),
                        sub_out_p,
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        s,
                    )
                }
            } else {
                // SAFETY: live device buffers sized for `b` on stream `s`.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        sub_out_p,
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        s,
                    )
                }
            };
            check_cuda(wo_b_err, "wo_b_after_wo_a_nvfp4")?;
        } else if b == 1 {
            // ONE-CALL grouped_wo_a: zero-barrier SM103 FP8 GEMV at B=1 (zero act_quant!).
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the launch are one device step on the same stream"
                )]
                // SAFETY: the kernel only touches the live device/`UVA` ranges built above, which outlive the call and were sized for this shape, and every launch stays on the stream they were created on.
                unsafe {
                    if real_kv {
                        ffi::ds_grouped_wo_a_fp8_bf16(
                            self.scratch.attn_out.as_ptr(),
                            layer.wo_a.weight.as_ptr(),
                            layer.wo_a.scale.as_ptr(),
                            self.scratch.o_lora.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::O_GROUPS),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                            layer.wo_a.weight.as_ptr(),
                            layer.wo_a.scale_swizzled.as_ptr(),
                            self.scratch.o_lora.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::O_GROUPS),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                            s,
                        )
                    }
                },
                "grouped_wo_a",
            )?;
            let wo_b_err = if let Some(nv) = layer.wo_b.nvfp4_for_m(b) {
                // SAFETY: live device buffers sized for `b = 1` on `s`.
                unsafe {
                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        sub_out_p,
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        nv.alpha,
                        s,
                    )
                }
            } else {
                // SAFETY: live device buffers sized for `b = 1` on `s`.
                unsafe {
                    ffi::ds_fp8_block32_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale.as_ptr(),
                        sub_out_p,
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        s,
                    )
                }
            };
            check_cuda(wo_b_err, "wo_b")?;
        } else if let Some(nv) = layer.wo_b.nvfp4_for_m(b) {
            // Wave 61A: `wo_a` (MXFP8 prequant -> BF16 `o_lora`) + WHT-16 NVFP4 `wo_b`!
            check_cuda(
                // SAFETY: `act_fp8/act_sf` holds compact `[b, O_GROUPS * group_in_dim]` from MLA above.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::O_GROUPS),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                        s,
                    )
                },
                "grouped_wo_a_before_nvfp4",
            )?;
            check_cuda(
                // SAFETY: live device buffers sized for `b` on stream `s`.
                unsafe {
                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        sub_out_p,
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        nv.alpha,
                        s,
                    )
                },
                "wo_b_wht16_nvfp4",
            )?;
        } else {
            // Wave 45B: Fused `wo_a -> MXFP8 -> wo_b` (eliminates BF16 round-trip + act_quant launch
            // for `smallm` shapes, falling back cleanly to `o_lora` + cuBLASLt at large `b`).
            check_cuda(
                // SAFETY: `act_fp8/act_sf` holds compact `[b, O_GROUPS * group_in_dim]` from MLA above;
                // `o_lora` scratch and `sub_out_p` are sized for `b`.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_wo_b_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        sub_out_p,
                        count_i32(b),
                        count_i32(ds41::O_GROUPS),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                        count_i32(layer.wo_b.n),
                        s,
                    )
                },
                "grouped_wo_a_wo_b",
            )?;
        }

        // Wait for hc_attn_mixes (finished ~28us ago!) before hc_post_attn
        if let Some(ev) = attn_prof {
            ev[4].record(stream)?;
        }
        self.ev_join_attn.wait_on(stream)?;

        let n_loaded = count_i32(layer.n_routed_experts);
        let use_router_hc_mega =
            !for_dp && b <= 16 && n_loaded == count_i32(ds41::N_ROUTED_EXPERTS);

        // 4+5. Fused hc_post_attn + hc_pre_ffn_norm (saves 40 launches + 40x 40KB*B round-trips!).
        //      For DP=N (`for_dp`), fork `hc_ffn_mixes_aux` on `aux_stream` WITHOUT stalling `stream`
        //      so it hides 100% behind `dp_local_moe_gate + dp_pack_mxfp8 + Ring AG` and joins cleanly
        //      via `ev_join_ffn` at the end of `record_layer_moe_dp` before `record_layer_post_moe_local_dp`!
        if for_dp {
            check_cuda(
                // SAFETY: live device scratch buffers owned by this rank on stream `s`.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        sub_out_p,
                        std::ptr::null_mut(),
                        h_a,
                        post_mix_p,
                        comb_mix_p,
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        0,
                        0,
                        0,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dp_hc_post_attn_pre_ffn_norm",
            )?;
            self.ev_fork_ffn.record(stream)?;
            self.ev_fork_ffn.wait_on(aux_stream)?;
            check_cuda(
                // SAFETY: live device buffers; `ev_fork_ffn` guarantees `h_b` is written and old
                // `post_mix`/`comb_mix` have been consumed before `hc_ffn_mixes_aux` writes them.
                unsafe {
                    if b <= 16 {
                        ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                            h_b,
                            layer.hc_ffn_fn.as_ptr(),
                            layer.hc_ffn_scale.as_ptr(),
                            layer.hc_ffn_base.as_ptr(),
                            pm_a,
                            post_mix_p,
                            comb_mix_p,
                            count_i32(lid),
                            count_i32(b),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            aux,
                        )
                    } else {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_b,
                            layer.hc_ffn_fn.as_ptr(),
                            layer.hc_ffn_scale.as_ptr(),
                            layer.hc_ffn_base.as_ptr(),
                            pm_a,
                            post_mix_p,
                            comb_mix_p,
                            count_i32(b),
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            aux,
                        )
                    }
                },
                "dp_hc_ffn_mixes_aux",
            )?;
            if let Some(ev) = attn_prof {
                ev[5].record(stream)?;
            }
            return Ok(false);
        } else if use_router_hc_mega {
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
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
                        if b >= 2 { 3 } else { 0 },
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "hc_post_attn_pre_ffn_norm",
            )?;
        } else {
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_hc_post_bf16(
                        self.scratch.sub_out.as_ptr(),
                        h_a,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_b,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "hc_post_attn",
            )?;
            self.ev_fork_ffn.record(stream)?;
            self.ev_fork_ffn.wait_on(&self.aux_stream)?;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the MoE launcher reads the expert slab through offsets computed in its argument list, so the arithmetic and the lauch are one devic step"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    if (2..=16).contains(&b) {
                        ffi::ds_hc_pre_rmsnorm_bf16_and_moe_f16(
                            h_b,
                            pm_b,
                            layer.ffn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    } else {
                        ffi::ds_hc_pre_rmsnorm_bf16(
                            h_b,
                            pm_b,
                            layer.ffn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                },
                "hc_pre_ffn_norm",
            )?;
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "hc_ffn_mixes_aux",
            )?;
        }

        Ok(use_router_hc_mega)
    }

    /// Wave 27A: KV-only fast exit for the final YOCO encoder layer (`lid == 20`, `encoder_only == true`).
    ///
    /// Expects `attn_norm_prefused` (Layer `lid - 1`'s fused `hc_post_ffn + next_attn_norm` already
    /// populated `scratch.h_norm[row_off..row_off + b]` and the pre-quantized MXFP8 activation).
    /// Populates 100% bit-identical `window_kv[lid]` and compressed `paged_kv[src]` (`index_k_pool`
    /// + `compress_kv_pool`), then joins `aux_stream` back onto `stream` — skipping `wq_b`, Indexer
    /// scoring, Sparse MLA, `wo_a/wo_b`, `hc_post_attn`, and `hc_ffn_mixes` completely!
    #[expect(
        clippy::too_many_lines,
        reason = "linear CUDA kernel sequence preserving exact stream dependencies for L20 KV-only tail"
    )]
    pub(super) fn record_layer_attn_kv_only_slice(
        &self,
        lid: usize,
        row_off: usize,
        b: usize,
        stream: &CudaStream,
        aux_stream: &CudaStream,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();
        let aux = aux_stream.raw();
        let layer = &self.layers[lid];
        // SAFETY: `scratch.h_norm` is sized for `max_batch >= row_off + b`.
        let h_norm_p = unsafe {
            self.scratch
                .h_norm
                .as_ptr()
                .add(row_off * ds41::HIDDEN_SIZE)
        };
        // SAFETY: `scratch.d_pos_ids` is sized for `max_batch >= row_off + b`.
        let pos_p = unsafe { self.scratch.d_pos_ids.as_ptr().add(row_off) };
        // SAFETY: `scratch.d_seq_slots` is sized for `max_batch >= row_off + b`.
        let slots_p = unsafe { self.scratch.d_seq_slots.as_ptr().add(row_off) };
        let win_layer_off = lid * self.scratch.max_batch * WINDOW_RING_CAP * super::WIN_KV_BYTES;
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = if layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };

        let yoco_wq_a_err = if let Some(nv) = layer.wq_a_kv.nvfp4_for_m(b) {
            // SAFETY: live device buffers sized for `b` on stream `s`.
            unsafe {
                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                    h_norm_p,
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    self.scratch.qr.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(layer.wq_a_kv.n),
                    count_i32(layer.wq_a_kv.k),
                    nv.alpha,
                    s,
                )
            }
        } else {
            // SAFETY: live device buffers; `dp_hc_post_ffn_pre_next_norm` pre-quantized MXFP8 input for `wq_a_kv`.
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
            }
        };
        check_cuda(yoco_wq_a_err, "wq_a_kv_yoco_tail")?;
        self.ev_fork_attn.record(stream)?;
        self.ev_fork_attn.wait_on(aux_stream)?;

        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "pointer offset arithmetic and kernel launch form one stream-ordered step"
            )]
            // SAFETY: populates `window_kv[lid]` for `[row_off..row_off + b]` bit-identically to full attention.
            unsafe {
                ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                    self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                    qr_kv_stride,
                    layer.kv_norm.as_ptr(),
                    rope_ptr,
                    pos_p,
                    slots_p,
                    self.scratch
                        .window_kv
                        .as_ptr()
                        .cast_mut()
                        .add(win_layer_off),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(b),
                    count_i32(ds41::HEAD_DIM),
                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                    ds41::RMS_NORM_EPS,
                    aux,
                )
            },
            "kv_norm_rope_scatter_yoco_tail",
        )?;

        if let Some(ref idx) = layer.indexer
            && let Some(ref comp) = layer.compressor
        {
            check_cuda(
                // SAFETY: live device buffers on `aux_stream` (matching pre-warmed cuBLASLt stream).
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        h_norm_p,
                        comp.wkv.as_ptr(),
                        self.scratch.comp_kv_f32.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        d,
                        aux,
                    )
                },
                "comp_wkv_yoco_tail",
            )?;
            let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                check_cuda(
                    // SAFETY: live device buffers on `aux_stream`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            h_norm_p,
                            wg.as_ptr(),
                            self.scratch.comp_sc_f32.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::HEAD_DIM),
                            d,
                            aux,
                        )
                    },
                    "comp_wgate_yoco_tail",
                )?;
                (
                    self.scratch.comp_sc_f32.as_ptr(),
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
                // SAFETY: live device buffers on `aux_stream`.
                unsafe {
                    ffi::ds_compressor_pool_norm_bf16(
                        self.scratch.comp_kv_f32.as_ptr(),
                        sc_ptr,
                        comp.norm.as_ptr(),
                        kv_st_ptr,
                        sc_st_ptr,
                        pos_p,
                        slots_p,
                        self.scratch.comp_latent.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(comp.ratio),
                        ds41::RMS_NORM_EPS,
                        aux,
                    )
                },
                "compressor_pool_norm_yoco_tail",
            )?;
            let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
            let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
            check_cuda(
                // SAFETY: live device buffers on `aux_stream`.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        self.scratch.comp_latent.as_ptr(),
                        wk.as_ptr(),
                        self.scratch.idx_k_raw_f32.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::INDEX_HEAD_DIM),
                        count_i32(ds41::HEAD_DIM),
                        aux,
                    )
                },
                "indexer_wk_yoco_tail",
            )?;
            check_cuda(
                // SAFETY: populates `paged_kv[comp.kv_src_idx]` bit-identically to full attention.
                unsafe {
                    let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                    ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                        self.scratch.idx_k_raw_f32.as_ptr(),
                        kn.as_ptr(),
                        self.scratch.comp_latent.as_ptr(),
                        rope_ptr,
                        pos_p,
                        slots_p,
                        pkv.index_k_pool.as_ptr().cast_mut(),
                        pkv.compress_kv_pool.as_ptr().cast_mut(),
                        pkv.page_table.as_ptr(),
                        pkv.max_pages_i32(),
                        count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                        count_i32(b),
                        count_i32(comp.ratio),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::INDEX_HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        aux,
                    )
                },
                "indexer_append_k_and_rope_latent_yoco_tail",
            )?;
        }

        // Join `aux_stream` back onto `stream` so subsequent slices / CUDA Graph capture stay clean.
        self.ev_join_kv.record(aux_stream)?;
        self.ev_join_kv.wait_on(stream)?;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "linear FFN + MoE + P2P AllReduce launch sequence for DP=1"
    )]
    fn record_layer_ffn_replicated(
        &self,
        lid: usize,
        b: usize,
        use_router_hc_mega: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = stream.raw();
        let layer = &self.layers[lid];
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();
        let n_loaded = count_i32(layer.n_routed_experts);

        self.ev_fork_shared.record(stream)?;
        self.ev_fork_shared.wait_on(&self.aux_stream)?;

        if use_router_hc_mega {
            // Launch router-only (384 CTAs, h_b_hc=null) on high-priority main stream so MoE starts ~5-11us earlier,
            // while hc_ffn_mixes_sinkhorn (200 CTAs) runs completely hidden on aux_stream behind MoE w13+w2!
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the MoE launcher reads the expert slab through offsets computed in its argument list, so the arithmetic and the lauch are one devic step"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    let miss_ptr = self
                        .scratch
                        .d_layer_uva_miss
                        .as_ptr()
                        .cast_mut()
                        .add(lid * 8);
                    let used_ptr = self
                        .scratch
                        .d_layer_used_mask
                        .as_ptr()
                        .cast_mut()
                        .add(lid * 6);
                    ffi::ds_ffn_router_hc_megakernel(
                        self.scratch.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        miss_ptr,
                        used_ptr,
                        self.scratch.gate_logits.as_ptr().cast_mut(),
                        self.scratch.moe_weights.as_ptr().cast_mut(),
                        self.scratch.moe_indices.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        count_i32(lid),
                        count_i32(b),
                        ds41::ROUTED_SCALING_FACTOR,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        s,
                    )
                },
                "ffn_router_only_megakernel",
            )?;
        }

        // Shared expert is sliced along the intermediate dim across all `ep_size` GPUs so every rank
        // runs 1/N of shared_w13 + SwiGLU + shared_w2 in parallel (zero Rank-0 straggler imbalance!).
        let shared_inter = count_i32(layer.shared_w2.k);
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the two GEMM launchers of this pair share one argument stagere and stay in one block so their stream order is visible"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if let Some(nv) = layer.shared_w13.nvfp4_for_m(b) {
                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
                        self.scratch.h_norm.as_ptr(),
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        nv.alpha,
                        self.aux_stream.raw(),
                    )
                } else if b == 1 {
                    ffi::ds_fp8_block32_gemm_bf16(
                        self.scratch.h_norm.as_ptr(),
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                } else if use_router_hc_mega {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                        self.scratch.h_norm.as_ptr(),
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                }
            },
            "shared_w13_aux",
        )?;
        let shared_w2_nv = layer.shared_w2.nvfp4_for_m(b);
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if shared_w2_nv.is_some() {
                    ffi::ds_swiglu_stacked_wht16_nvfp4_aux(
                        self.scratch.ffn_gate.as_ptr(),
                        count_i32(b),
                        shared_inter,
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                } else if b == 1 {
                    ffi::ds_swiglu_stacked_bf16(
                        self.scratch.ffn_gate.as_ptr(),
                        self.scratch.ffn_act.as_ptr().cast_mut(),
                        count_i32(b),
                        shared_inter,
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        self.scratch.ffn_gate.as_ptr(),
                        count_i32(b),
                        shared_inter,
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                }
            },
            "shared_swiglu_aux",
        )?;
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if let Some(nv) = shared_w2_nv {
                    ffi::ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        nv.alpha,
                        self.aux_stream.raw(),
                    )
                } else if b == 1 {
                    ffi::ds_fp8_block32_gemm_bf16(
                        self.scratch.ffn_act.as_ptr(),
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        self.aux_stream.raw(),
                    )
                }
            },
            "shared_w2_aux",
        )?;
        if use_router_hc_mega {
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        count_i32(lid),
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "hc_ffn_mixes_aux",
            )?;
        }
        self.ev_join_ffn.record(&self.aux_stream)?;

        if !use_router_hc_mega {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    if b <= 8 && !super::dp_attn::bf16_gate_fast_env() {
                        ffi::ds_bf16_gate_coop_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    }
                },
                "moe_gate_proj",
            )?;
            let use_subwarp_grouped = (2..=16).contains(&b);
            if use_subwarp_grouped {
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the MoE launcher reads the expert slab through offsets computed in its argument list, so the arithmetic and the lauch are one devic step"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        let miss_ptr = self
                            .scratch
                            .d_layer_uva_miss
                            .as_ptr()
                            .cast_mut()
                            .add(lid * 8);
                        ffi::ds_moe_gate_topk_and_group(
                            self.scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            layer.expert_ptr_table.as_ptr().cast(),
                            layer.expert_hbm_mask.as_ptr(),
                            miss_ptr,
                            self.scratch.moe_weights.as_ptr().cast_mut(),
                            self.scratch.moe_indices.as_ptr().cast_mut(),
                            self.scratch.moe_group_ws.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            n_loaded,
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "moe_gate_topk_and_group",
                )?;
            } else {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            self.scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            self.scratch.moe_weights.as_ptr().cast_mut(),
                            self.scratch.moe_indices.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "moe_gate_topk",
                )?;
            }
        }
        if self.use_single_gpu_staged_cold(lid) {
            self.record_layer_moe_single_gpu_staged_cold(lid, b, stream)?;
        } else {
            let pass_pregrouped = (2..=16).contains(&b);
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        if pass_pregrouped {
                            std::ptr::null()
                        } else {
                            self.scratch.h_norm.as_ptr()
                        },
                        layer.expert_ptr_table.as_ptr(),
                        if pass_pregrouped {
                            std::ptr::null()
                        } else {
                            self.scratch.moe_indices.as_ptr()
                        },
                        self.scratch.moe_weights.as_ptr(),
                        self.scratch.moe_act.as_ptr().cast_mut(),
                        if b <= 16 && self.ep_size <= 1 {
                            std::ptr::null_mut()
                        } else {
                            self.scratch.sub_out_f32.as_ptr().cast_mut()
                        },
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        count_i32(b),
                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                        n_loaded,
                        d,
                        count_i32(self.expert_layout.local_inter),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "moe_grouped_mxfp4_forward",
            )?;
        }
        self.ev_join_ffn.wait_on(stream)?;
        if self.ep_size > 1 {
            check_cuda(
                // SAFETY: direct PCIe Gen 5 P2P AllReduce across all `ep_size` GPUs
                // (every rank folds its 1/N `shared_out` + local routed F32 partials!).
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
                "ep_p2p_allreduce_ffn",
            )?;
        }
        Ok(())
    }

    /// Returns `true` when single-GPU (`ep_size == 1`) layer `lid` should route MoE through
    /// Wave 33C Copy-Engine `cold_stage_slab` + Layer `l+1` Lookahead + Zen 5 AVX-512 `q*` CPU
    /// split, accumulating routed outputs into `self.scratch.sub_out_f32` (`add_mode = 1` in
    /// `record_layer_post_moe_opts`) instead of `self.scratch.moe_w2_partial_f32`.
    #[inline]
    fn use_single_gpu_staged_cold(&self, lid: usize) -> bool {
        self.ep_size == 1
            && self.layers[lid].uva_expert_slab.is_some()
            && self
                .prefill_scratch
                .as_ref()
                .is_some_and(|p| p.cold_stage_slab.is_some())
    }

    /// Wave 33C: Single-GPU (RTX 5090 / 1x RTX PRO 6000) Copy-Engine Cold-UVA MoE Staging +
    /// Layer `l+1` Router Lookahead Prefetch + Zen 5 AVX-512 CPU-GPU `q*` Co-Execution.
    ///
    /// Replaces slow strided SM `cp.async` PCIe reads on `expert_ptr_table` with full `56 GB/s`
    /// Copy-Engine `cudaMemcpyAsync` staging, writing the exact summed FP32 routed output into
    /// `self.scratch.sub_out_f32` (`[b, 5120]`) for single-pass accumulation with `self.scratch.sub_out`
    /// in `record_layer_post_moe_opts`.
    fn record_layer_moe_single_gpu_staged_cold(
        &self,
        lid: usize,
        b: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.record_layer_moe_staged_cold_core(
            lid,
            b,
            self.scratch.h_norm.as_ptr(),
            self.scratch.moe_indices.as_ptr(),
            self.scratch.moe_weights.as_ptr(),
            self.scratch.moe_act.as_ptr().cast_mut(),
            self.scratch.sub_out_f32.as_ptr().cast_mut(),
            stream,
        )
    }

    /// Wave 23B: `C=1` Single-Owner `TP=N` Replicated-Weight Attention + Replicated `h_hc` (`b in 1..=8`).
    ///
    /// Runs identical replicated `h_hc` / `h_norm` across all `ep_size` ranks so MoE requires ZERO
    /// All-Gather and Layer 39 requires ZERO Final-Norm All-Gather:
    /// - Optional `wq_b` TP sharding (`SAGE_C1_TP_WQB=1`): every rank computes its rotated head slice
    ///   (`owner_rank` writes directly into `scratch.q` with `c_ld = 32768`; peers push compact slices
    ///   via contention-free daisy-chain `ds_p2p_gather_q_bf16` hidden behind indexer on 8 layers).
    /// - `owner_rank` runs MLA -> MXFP8 directly into `act_fp8/act_sf`, then 1-hop `ds_p2p_scatter_mla_mxfp8`
    ///   pushes only each peer's rotated `o_groups` slice (`49.5 KiB/peer` at `b=6, N=4`).
    /// - All ranks compute `1/N` of `wo_a` + `1/N` K-slice of `wo_b` -> fused PCIe AR + HC-Post +
    ///   `ffn_norm` (`out_extra=4` -> `act_fp8_aux/sf_aux`) + `hc_ffn_mixes_aux`!
    #[expect(
        clippy::too_many_arguments,
        reason = "single-owner TP attention orchestration mirrors record_layer_attn_inner_slice"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "linear stream-ordered CUDA sequence preserving exact cross-rank P2P synchronization"
    )]
    pub(super) fn record_layer_attn_single_owner_tp_ex(
        &self,
        lid: usize,
        b: usize,
        owner_rank: usize,
        extract_dspark: bool,
        eff_max_ctx: usize,
        stream: &CudaStream,
        aux_stream: &CudaStream,
        engram_raw_cap_rows: Option<usize>,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let aux = aux_stream.raw();
        let layer = &self.layers[lid];
        let is_owner = self.ep_rank == owner_rank;
        let tp_wqb = super::dp_attn::dp_use_single_owner_tp_wqb();

        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = self.scratch.next_pre_mix.as_ptr().cast_mut();
        let h_norm_p = self.scratch.h_norm.as_ptr().cast_mut();
        let sub_out_p = self.scratch.sub_out.as_ptr().cast_mut();
        let post_mix_p = self.scratch.post_mix.as_ptr().cast_mut();
        let comb_mix_p = self.scratch.comb_mix.as_ptr().cast_mut();
        let tids_p = self.scratch.d_token_ids.as_ptr();
        let pos_p = self.scratch.d_pos_ids.as_ptr();
        let slots_p = self.scratch.d_seq_slots.as_ptr();
        let init_pre_p = self.scratch.d_init_pre.as_ptr();
        let cand_blocks_p = self.scratch.cand_blocks.as_ptr().cast_mut();

        // 0. Layer 0 replicated embed on all ranks (embed_weight is shared portable UVA).
        if lid == 0 {
            check_cuda(
                // SAFETY: live device buffers sized for `b <= scratch.max_batch`.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        init_pre_p.cast(),
                        b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "tp_init_pre_mix_d2d",
            )?;
            if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    // SAFETY: `d_token_ids` holds all `b` replicated token IDs on every rank.
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            tids_p,
                            embed.as_ptr(),
                            h_a,
                            count_i32(b),
                            d,
                            hc,
                            s,
                        )
                    },
                    "tp_embed_expand_hc",
                )?;
            }
        }

        // 0a. Replicated Engram gating at Layers 1 & 14 on all ranks (reads Rank 0's shared UVA rows 0..b).
        if let Some(ref eng) = layer.engram {
            if let Some(raw_cap_rows) = engram_raw_cap_rows {
                let (a_fp8_raw, a_sf_raw) =
                    self.engram_raw_mxfp8_ptrs_at(eng.layer_hash_idx, raw_cap_rows, 0);
                self.record_engram_raw_mxfp8(eng, h_a, a_fp8_raw, a_sf_raw, b, false, stream)?;
            } else {
                if self.has_engram_wait() {
                    check_cuda(
                        // SAFETY: waits on Rank 0's portable pinned epoch flag cell.
                        unsafe {
                            ffi::ds_wait_uva_flag_u32(
                                self.engram_ready_ptr(eng.layer_hash_idx),
                                self.engram_expected_ptr(),
                                s,
                            )
                        },
                        "tp_engram_wait_uva_flag",
                    )?;
                }
                check_cuda(
                    // SAFETY: `engram_emb_ptr_at(idx, 0)` holds all `b` tokens in rank-packed order.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.engram_emb_ptr_at(eng.layer_hash_idx, 0),
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale_swizzled.as_ptr(),
                            self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(eng.wkv.n),
                            count_i32(eng.wkv.k),
                            s,
                        )
                    },
                    "tp_engram_wkv",
                )?;
                check_cuda(
                    // SAFETY: live device buffers sized for `b`.
                    unsafe {
                        ffi::ds_engram_gate_bf16(
                            h_a,
                            self.scratch.engram_kv_proj.as_ptr(),
                            eng.q_weight.as_ptr(),
                            eng.k_weight.as_ptr(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_engram_gate",
                )?;
            }
        }

        // 0b. Extract DSpark target hidden on `owner_rank` ONLY (Layers 37..=39).
        if is_owner
            && extract_dspark
            && let Some(ref dsp) = self.dspark
            && (37..=39).contains(&lid)
        {
            check_cuda(
                // SAFETY: owner-only DSpark scratch sized for `b <= scratch.max_batch`.
                unsafe {
                    ffi::ds_extract_hc_mean_bf16(
                        h_a,
                        dsp.main_hidden.as_ptr().cast_mut(),
                        count_i32(lid - 37),
                        3,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "tp_dspark_extract_hc_mean",
            )?;
        }

        // 1. Pre-attention norm (skipped on L>0 non-Engram layers where L-1 post-MoE prefused `out_extra=2`).
        let attn_norm_prefused = lid > 0 && layer.engram.is_none();
        let tp_wq_a_kv_nv = layer.wq_a_kv.nvfp4_for_m(b);
        if (is_owner || tp_wqb) && !attn_norm_prefused {
            let err = if tp_wq_a_kv_nv.is_some() {
                // SAFETY: writes `h_norm` on stream `s`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                }
            } else {
                // SAFETY: writes `h_norm` + prequant `act_fp8/act_sf` on stream `s`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                }
            };
            check_cuda(err, "tp_hc_pre_attn_norm")?;
        }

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
        let group_in_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS;

        if is_owner {
            let win_layer_off =
                lid * self.scratch.max_batch * WINDOW_RING_CAP * super::WIN_KV_BYTES;
            let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
            let rope_ptr = if layer.compress_ratio == 0 {
                self.rope_cos_sin_sw.as_ptr()
            } else {
                self.rope_cos_sin.as_ptr()
            };

            let tp_owner_wq_err = if let Some(nv) = tp_wq_a_kv_nv {
                // SAFETY: live device buffers sized for `b` -> `scratch.qr[b, 1792]`.
                unsafe {
                    ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                        h_norm_p,
                        nv.weight.as_ptr(),
                        nv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        nv.alpha,
                        s,
                    )
                }
            } else {
                // SAFETY: pre-quantized `h_norm` in `act_fp8/act_sf` -> `scratch.qr[b, 1792]`.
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
                }
            };
            check_cuda(tp_owner_wq_err, "tp_owner_wq_a_kv")?;
            self.ev_fork_attn.record(stream)?;
            self.ev_fork_attn.wait_on(aux_stream)?;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "pointer offset and kernel launch are one stream-ordered device op"
                )]
                // SAFETY: live device buffers on `aux_stream`.
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        pos_p,
                        slots_p,
                        self.scratch
                            .window_kv
                            .as_ptr()
                            .cast_mut()
                            .add(win_layer_off),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        aux,
                    )
                },
                "tp_owner_kv_scatter_aux",
            )?;
            let skip_idx_score = layer.indexer.as_ref().is_some_and(|idx| {
                let max_comp_len = self.scratch.compress_max_lens[idx.kv_src_idx];
                let capped_ctx = eff_max_ctx.clamp(1, self.scratch.max_seq_len);
                let eff_comp_len = max_comp_len.min(capped_ctx.div_ceil(idx.ratio)).max(1);
                eff_comp_len <= ds41::INDEX_TOPK
            });
            if let Some(ref idx) = layer.indexer {
                if let Some(ref comp) = layer.compressor {
                    check_cuda(
                        // SAFETY: live device buffers on `aux_stream`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_p,
                                comp.wkv.as_ptr(),
                                self.scratch.comp_kv_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::HEAD_DIM),
                                d,
                                aux,
                            )
                        },
                        "tp_owner_comp_wkv_aux",
                    )?;
                    let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                        check_cuda(
                            // SAFETY: live device buffers on `aux_stream`.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_p,
                                    wg.as_ptr(),
                                    self.scratch.comp_sc_f32.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(ds41::HEAD_DIM),
                                    d,
                                    aux,
                                )
                            },
                            "tp_owner_comp_wgate_aux",
                        )?;
                        (
                            self.scratch.comp_sc_f32.as_ptr(),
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
                        // SAFETY: live device buffers on `aux_stream`.
                        unsafe {
                            ffi::ds_compressor_pool_norm_bf16(
                                self.scratch.comp_kv_f32.as_ptr(),
                                sc_ptr,
                                comp.norm.as_ptr(),
                                kv_st_ptr,
                                sc_st_ptr,
                                pos_p,
                                slots_p,
                                self.scratch.comp_latent.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(comp.ratio),
                                ds41::RMS_NORM_EPS,
                                aux,
                            )
                        },
                        "tp_owner_compressor_pool_norm_aux",
                    )?;
                    let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                    let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                    check_cuda(
                        // SAFETY: live device buffers on `aux_stream`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.comp_latent.as_ptr(),
                                wk.as_ptr(),
                                self.scratch.idx_k_raw_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::HEAD_DIM),
                                aux,
                            )
                        },
                        "tp_owner_indexer_wk_aux",
                    )?;
                    check_cuda(
                        // SAFETY: live device buffers on `aux_stream`.
                        unsafe {
                            let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                            ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                                self.scratch.idx_k_raw_f32.as_ptr(),
                                kn.as_ptr(),
                                self.scratch.comp_latent.as_ptr(),
                                rope_ptr,
                                pos_p,
                                slots_p,
                                pkv.index_k_pool.as_ptr().cast_mut(),
                                pkv.compress_kv_pool.as_ptr().cast_mut(),
                                pkv.page_table.as_ptr(),
                                pkv.max_pages_i32(),
                                count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                count_i32(b),
                                count_i32(comp.ratio),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                aux,
                            )
                        },
                        "tp_owner_indexer_append_k_aux",
                    )?;
                }
                if !skip_idx_score {
                    check_cuda(
                        // SAFETY: live device buffers on `aux_stream`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_p,
                                idx.weights_proj.as_ptr(),
                                self.scratch.idx_w_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::INDEX_N_HEADS),
                                d,
                                aux,
                            )
                        },
                        "tp_owner_indexer_weights_proj_aux",
                    )?;
                }
            }
            self.ev_join_kv.record(aux_stream)?;

            let my_n_len = if tp_wqb {
                my_h_count * ds41::HEAD_DIM
            } else {
                layer.wq_b.n
            };
            if let Some(idx) = layer.indexer.as_ref() {
                if skip_idx_score {
                    check_cuda(
                        // SAFETY: `eff_comp_len <= INDEX_TOPK` -> skip `idx.wq_b` + `idx_rope`, run fused `q_norm + wq_b`.
                        unsafe {
                            if tp_wqb {
                                ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided_out(
                                    self.scratch.qr.as_ptr(),
                                    qr_kv_stride,
                                    layer.q_norm.as_ptr(),
                                    layer.wq_b.weight.as_ptr(),
                                    layer.wq_b.scale_swizzled.as_ptr(),
                                    self.scratch.q.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(my_n_len),
                                    count_i32(layer.wq_b.k),
                                    count_i32(layer.wq_b.n),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            } else {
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
                            }
                        },
                        "tp_owner_q_norm_wq_b_skip_idx",
                    )?;
                } else {
                    // Wave 56B: Fuse `q_norm + MXFP8 quant + wq_b` (populates `act_fp8/act_sf` reused by `idx.wq_b`!).
                    check_cuda(
                        // SAFETY: owner always owns heads `[0..my_h_count)` -> weight offset 0, writes directly into `c_ld = 32768`.
                        unsafe {
                            if tp_wqb {
                                ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided_out(
                                    self.scratch.qr.as_ptr(),
                                    qr_kv_stride,
                                    layer.q_norm.as_ptr(),
                                    layer.wq_b.weight.as_ptr(),
                                    layer.wq_b.scale_swizzled.as_ptr(),
                                    self.scratch.q.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(my_n_len),
                                    count_i32(layer.wq_b.k),
                                    count_i32(layer.wq_b.n),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            } else {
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
                            }
                        },
                        "tp_owner_q_norm_wq_b_idx",
                    )?;
                    check_cuda(
                        // SAFETY: reuses `qr_norm` MXFP8 quant in `act_fp8/act_sf` from `tp_owner_q_norm_wq_b_idx` above.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                idx.wq_b.weight.as_ptr(),
                                idx.wq_b.scale_swizzled.as_ptr(),
                                self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(idx.wq_b.n),
                                count_i32(idx.wq_b.k),
                                s,
                            )
                        },
                        "tp_owner_indexer_wq_b",
                    )?;
                    check_cuda(
                        // SAFETY: live device buffers sized for `b`.
                        unsafe {
                            ffi::ds_rope_bf16(
                                self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                                rope_ptr,
                                pos_p,
                                count_i32(b),
                                count_i32(ds41::INDEX_N_HEADS),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                0,
                                s,
                            )
                        },
                        "tp_owner_indexer_rope_q",
                    )?;
                }
                self.ev_join_kv.wait_on(stream)?;
                let max_cand_blocks = self
                    .scratch
                    .max_seq_len
                    .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
                let max_comp_len = self.scratch.compress_max_lens[idx.kv_src_idx];
                let capped_ctx = eff_max_ctx.clamp(1, self.scratch.max_seq_len);
                let eff_comp_len = max_comp_len.min(capped_ctx.div_ceil(idx.ratio)).max(1);
                let eff_cand_blocks = max_cand_blocks
                    .min(capped_ctx.div_ceil(ds41::CANDIDATE_BLOCK_SIZE))
                    .max(1);
                let cand_mode =
                    if eff_comp_len <= ds41::CANDIDATE_TOPK_BLOCKS * ds41::CANDIDATE_BLOCK_SIZE {
                        0
                    } else {
                        match lid {
                            ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                            l if l > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                            _ => 0,
                        }
                    };
                let (score_stride, cand_block_stride, idx_row_tile) =
                    super::decode_indexer_row_tile_plan(
                        b,
                        eff_comp_len,
                        eff_cand_blocks,
                        cand_mode,
                        self.scratch.idx_score_scratch.len(),
                        self.scratch.cand_block_scores.len(),
                    );
                let idx_q_row = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
                let eff_index_topk = self
                    .layer_eff_comp_and_topk(layer, eff_max_ctx)
                    .map_or(ds41::INDEX_TOPK, |(_, k, _)| k);
                let topk_row = ds41::SLIDING_WINDOW + eff_index_topk;
                let pkv = &self.scratch.paged_kv[idx.kv_src_idx];
                let slot_min_win_pos_p = if lid >= super::ENC_SWA_LAYERS {
                    self.scratch.d_slot_dec_min_win_pos.as_ptr()
                } else {
                    std::ptr::null()
                };
                let mut off = 0usize;
                while off < b {
                    let sub = (b - off).min(idx_row_tile);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "row-tile pointer offsets and indexer launch are one stream-ordered step"
                        )]
                        // SAFETY: live device buffers sized for `b`; `slot_min_win_pos_p` is null or indexed by `slots_p[tok] < max_batch`.
                        unsafe {
                            ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged_masked(
                                self.scratch.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                self.scratch
                                    .idx_w_f32
                                    .as_ptr()
                                    .add(off * ds41::INDEX_N_HEADS),
                                pkv.index_k_pool.as_ptr(),
                                pkv.page_table.as_ptr(),
                                pkv.max_pages_i32(),
                                pos_p.add(off),
                                slots_p.add(off),
                                slot_min_win_pos_p,
                                self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                cand_blocks_p.add(off * ds41::CANDIDATE_TOPK_BLOCKS),
                                self.scratch
                                    .d_active_topk_idxs
                                    .as_ptr()
                                    .cast_mut()
                                    .add(off * topk_row),
                                count_i32(sub),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(eff_index_topk),
                                count_i32(idx.ratio),
                                count_i32(max_comp_len),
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
                        "tp_owner_indexer_score_topk",
                    )?;
                    off += sub;
                }
            } else {
                check_cuda(
                    // SAFETY: owner owns heads `[0..my_h_count)` -> writes directly into `scratch.q` with `c_ld = 32768`.
                    unsafe {
                        if tp_wqb {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided_out(
                                self.scratch.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale_swizzled.as_ptr(),
                                self.scratch.q.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(my_n_len),
                                count_i32(layer.wq_b.k),
                                count_i32(layer.wq_b.n),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        } else {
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
                        }
                    },
                    "tp_owner_q_norm_wq_b",
                )?;
                if layer.compress_ratio == 0 {
                    check_cuda(
                        // SAFETY: live device buffers sized for `b`.
                        unsafe {
                            ffi::ds_build_window_topk_idxs_ring(
                                pos_p,
                                self.scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(WINDOW_RING_CAP),
                                s,
                            )
                        },
                        "tp_owner_build_window_topk",
                    )?;
                    if lid >= super::ENC_SWA_LAYERS {
                        check_cuda(
                            // SAFETY: `d_slot_dec_min_win_pos` is indexed by `slots_p[tok] < max_batch`.
                            unsafe {
                                ffi::ds_mask_window_topk_per_slot_before_pos(
                                    pos_p,
                                    slots_p,
                                    self.scratch.d_slot_dec_min_win_pos.as_ptr(),
                                    self.scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(ds41::SLIDING_WINDOW),
                                    count_i32(ds41::SLIDING_WINDOW),
                                    s,
                                )
                            },
                            "tp_owner_mask_window_topk_per_slot_win",
                        )?;
                    }
                }
                self.ev_join_kv.wait_on(stream)?;
            }

            // Collect peers' TP-sliced `wq_b` outputs into `scratch.q` (hidden behind indexer on 8 layers!).
            if tp_wqb {
                check_cuda(
                    // SAFETY: owner waits on daisy-chain flag and unpacks peers' slices into `scratch.q`.
                    unsafe {
                        ffi::ds_p2p_gather_q_bf16(
                            count_i32(self.ep_rank),
                            count_i32(owner_rank),
                            std::ptr::null(),
                            self.scratch.q.as_ptr().cast_mut(),
                            h_starts.as_ptr(),
                            h_counts.as_ptr(),
                            count_i32(b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            s,
                        )
                    },
                    "tp_owner_gather_q_bf16",
                )?;
            }

            // Fork aux_stream for `hc_attn_mixes_aux` behind MLA + scatter + wo_a + wo_b!
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(aux_stream)?;
            let (comp_ptr, comp_pt_ptr, comp_max_pages, max_comp, topk) =
                if let Some(src) = layer.kv_src_idx {
                    let pkv = &self.scratch.paged_kv[src];
                    let (eff_comp_len, _, topk_row) =
                        self.layer_eff_comp_and_topk(layer, eff_max_ctx).unwrap_or((
                            self.scratch.compress_max_lens[src],
                            ds41::INDEX_TOPK,
                            ds41::SLIDING_WINDOW + ds41::INDEX_TOPK,
                        ));
                    (
                        pkv.compress_kv_pool.as_ptr(),
                        pkv.page_table.as_ptr(),
                        pkv.max_pages_i32(),
                        count_i32(eff_comp_len),
                        count_i32(topk_row),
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
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "window_kv offset and MLA launch are one stream-ordered device op"
                )]
                // SAFETY: writes MXFP8 MLA output directly into `act_fp8/act_sf` for all `b in 1..=8`.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged(
                        self.scratch.q.as_ptr(),
                        self.scratch.window_kv.as_ptr().add(win_layer_off),
                        comp_ptr,
                        comp_pt_ptr,
                        comp_max_pages,
                        slots_p,
                        layer.attn_sink.as_ptr(),
                        self.scratch.d_active_topk_idxs.as_ptr(),
                        rope_ptr,
                        pos_p,
                        count_i32(b),
                        count_i32(ds41::NUM_ATTENTION_HEADS),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(ds41::O_GROUPS),
                        count_i32(WINDOW_RING_CAP),
                        max_comp,
                        topk,
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        s,
                    )
                },
                "tp_owner_sparse_mla_mxfp8",
            )?;
            check_cuda(
                // SAFETY: live device buffers sized for `b <= 8`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        post_mix_p,
                        comb_mix_p,
                        count_i32(lid),
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux,
                    )
                },
                "tp_owner_hc_attn_mixes_aux",
            )?;
            self.ev_join_attn.record(aux_stream)?;
        } else {
            // Peer rank: fork `hc_attn_mixes_aux` immediately behind owner's MLA!
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(aux_stream)?;
            check_cuda(
                // SAFETY: `h_a` is ready on stream before `ev_fork_shared`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        post_mix_p,
                        comb_mix_p,
                        count_i32(lid),
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux,
                    )
                },
                "tp_peer_hc_attn_mixes_aux",
            )?;
            self.ev_join_attn.record(aux_stream)?;

            if tp_wqb {
                // Compute ONLY the first 1280 rows (`wq_a`) of stacked `wq_a_kv` -> `scratch.qr[b, 1280]`.
                let tp_peer_wq_err = if let Some(nv) = tp_wq_a_kv_nv {
                    // SAFETY: `Q_LORA_RANK = 1280` is a multiple of 128 -> exact prefix of `wq_a_kv` NVFP4.
                    unsafe {
                        ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                            h_norm_p,
                            nv.weight.as_ptr(),
                            nv.scale_swizzled.as_ptr(),
                            self.scratch.qr.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::Q_LORA_RANK),
                            count_i32(layer.wq_a_kv.k),
                            nv.alpha,
                            s,
                        )
                    }
                } else {
                    // SAFETY: `Q_LORA_RANK = 1280` is a multiple of 128 -> exact prefix of `wq_a_kv`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            layer.wq_a_kv.weight.as_ptr(),
                            layer.wq_a_kv.scale_swizzled.as_ptr(),
                            self.scratch.qr.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::Q_LORA_RANK),
                            count_i32(layer.wq_a_kv.k),
                            s,
                        )
                    }
                };
                check_cuda(tp_peer_wq_err, "tp_peer_wq_a")?;
                let n_start = my_h_start * ds41::HEAD_DIM;
                let n_len = my_h_count * ds41::HEAD_DIM;
                let pad_k_q = ((ds41::Q_LORA_RANK >> 5) + 3) / 4 * 4;
                let sf_byte_off = (n_start >> 7) * (pad_k_q >> 2) * 512;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "aligned 128-row weight/scale slice offsets and launch are one stream op"
                    )]
                    // SAFETY: `n_start` and `n_len` are multiples of 512 (`4 * 128`), strictly within `wq_b`.
                    unsafe {
                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided_out(
                            self.scratch.qr.as_ptr(),
                            count_i32(ds41::Q_LORA_RANK),
                            layer.q_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr().add(n_start * ds41::Q_LORA_RANK),
                            layer.wq_b.scale_swizzled.as_ptr().add(sf_byte_off),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(n_len),
                            count_i32(ds41::Q_LORA_RANK),
                            count_i32(n_len),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_peer_q_norm_wq_b_slice",
                )?;
                check_cuda(
                    // SAFETY: pushes compact `[b, n_len]` to `owner_rank`'s `tp_buf` in daisy-chain order.
                    unsafe {
                        ffi::ds_p2p_gather_q_bf16(
                            count_i32(self.ep_rank),
                            count_i32(owner_rank),
                            self.scratch.q.as_ptr(),
                            std::ptr::null_mut(),
                            h_starts.as_ptr(),
                            h_counts.as_ptr(),
                            count_i32(b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            s,
                        )
                    },
                    "tp_peer_gather_q_bf16",
                )?;
            }
        }

        // 2. 1-hop PCIe Gen 5 scatter of MLA MXFP8 output from `owner_rank` to active peers!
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
            "tp_p2p_scatter_mla_mxfp8",
        )?;

        // 3. TP-sharded `wo_a` (compact local groups) + K-sliced `wo_b` (or zero if `my_g_count == 0`).
        if my_g_count > 0 {
            check_cuda(
                // SAFETY: `act_fp8/act_sf` holds compact `[0..my_g_count)` groups on every active rank.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant_slice(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(my_g_start),
                        count_i32(my_g_count),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(group_in_dim),
                        s,
                    )
                },
                "tp_grouped_wo_a_slice",
            )?;
        }
        check_cuda(
            // SAFETY: `k_start` and `k_len` are multiples of 1024 (`8 * 128`); `k_len == 0` zeroes `sub_out_p`.
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16_kslice(
                    self.scratch.o_lora.as_ptr(),
                    layer.wo_b.weight.as_ptr(),
                    layer.wo_b.scale_swizzled.as_ptr(),
                    sub_out_p,
                    count_i32(b),
                    count_i32(layer.wo_b.n),
                    count_i32(layer.wo_b.k),
                    count_i32(my_g_start * ds41::O_LORA_RANK),
                    count_i32(my_g_count * ds41::O_LORA_RANK),
                    s,
                )
            },
            "tp_wo_b_kslice",
        )?;

        // 4-5. Wave 37B / Wave 43B-1: Fused PCIe P2P AllReduce + HC-Post + FFN RMSNorm (+ MXFP8 aux prequant)!
        //      Only enabled on Attn AR when `SAGE_FUSED_AR_NORM=1` (both); default `2` (MoE-only) keeps
        //      Attn AR unfused so `hc_attn_mixes` on `aux_stream` overlaps freely behind PCIe Attn AR!
        if super::dp_attn::fused_ar_norm_attn_enabled()
            && b <= 16
            && self.ep_size >= 2
            && self.ep_size.is_power_of_two()
        {
            self.ev_join_attn.wait_on(stream)?;
            check_cuda(
                // SAFETY: live device buffers; 1-CTA (b=1) or 2-hop RHD (b=2..16) register-resident
                // AR + HC-Post + FFN RMSNorm (`out_extra=4` writes prequant MXFP8 into `aux` buffers).
                unsafe {
                    ffi::ds_p2p_allreduce_hc_post_norm_5120_bf16(
                        count_i32(self.ep_rank),
                        sub_out_p,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        0,
                        0,
                        h_a,
                        post_mix_p,
                        comb_mix_p,
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        if b >= 2 { 4 } else { 0 },
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "tp_attn_p2p_allreduce_hc_post_norm",
            )?;
        } else {
            // Unfused fallback (`SAGE_FUSED_AR_NORM=0`): 1-shot/Ring BF16 AR + fused HC-post/RMSNorm.
            check_cuda(
                // SAFETY: in-place safe for both 1-shot and Ring kernels; produces identical BF16 on every rank.
                unsafe {
                    ffi::ds_p2p_allreduce_bf16(
                        count_i32(self.ep_rank),
                        sub_out_p,
                        sub_out_p,
                        count_i32(b * ds41::HIDDEN_SIZE),
                        s,
                    )
                },
                "tp_attn_p2p_allreduce",
            )?;
            self.ev_join_attn.wait_on(stream)?;
            check_cuda(
                // SAFETY: live device buffers; `out_extra=4` writes prequant MXFP8 into `aux` buffers for `shared_w13`.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        sub_out_p,
                        std::ptr::null_mut(),
                        h_a,
                        post_mix_p,
                        comb_mix_p,
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        0,
                        0,
                        if b >= 2 { 4 } else { 0 },
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "tp_hc_post_attn_pre_ffn_norm",
            )?;
        }
        self.ev_fork_ffn.record(stream)?;
        self.ev_fork_ffn.wait_on(aux_stream)?;
        check_cuda(
            // SAFETY: `h_b` is ready before `ev_fork_ffn`; writes `pm_a, post_mix, comb_mix` for post-MoE.
            unsafe {
                ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                    h_b,
                    layer.hc_ffn_fn.as_ptr(),
                    layer.hc_ffn_scale.as_ptr(),
                    layer.hc_ffn_base.as_ptr(),
                    pm_a,
                    post_mix_p,
                    comb_mix_p,
                    count_i32(lid),
                    count_i32(b),
                    ds41::RMS_NORM_EPS,
                    ds41::HC_EPS,
                    aux,
                )
            },
            "tp_hc_ffn_mixes_aux",
        )?;
        Ok(())
    }

    /// Wave 38A: Mirrored-KV Narrow `TP=2/4` Attention (`C=1..32`, `B <= 256`, ZERO `gather_q`,
    /// ZERO `scatter_mla`, 4x local 16-head MLA, 1x PCIe AR per attention sub-layer!).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "linear stream-ordered Mirrored-KV Narrow TP attention preserving exact cross-rank P2P collective ordering"
    )]
    pub(super) fn record_layer_attn_narrow_tp(
        &self,
        lid: usize,
        b: usize,
        local_b: usize,
        tok_off: usize,
        extract_dspark: bool,
        eff_max_ctx: usize,
        fused_ar_norm: bool,
        stream: &CudaStream,
        aux_stream: &CudaStream,
        engram_raw_cap_rows: Option<usize>,
        phase_evs: Option<&[ds_cuda::CudaEvent; 7]>,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        debug_assert!(
            self.ep_size == 2 || self.ep_size == 4,
            "record_layer_attn_narrow_tp requires ep_size in {{2, 4}}, got {}",
            self.ep_size
        );
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let aux = aux_stream.raw();
        let layer = &self.layers[lid];

        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = self.scratch.next_pre_mix.as_ptr().cast_mut();
        let h_norm_p = self.scratch.h_norm.as_ptr().cast_mut();
        let sub_out_p = self.scratch.sub_out.as_ptr().cast_mut();
        let post_mix_p = self.scratch.post_mix.as_ptr().cast_mut();
        let comb_mix_p = self.scratch.comb_mix.as_ptr().cast_mut();
        let tids_p = self.scratch.d_token_ids.as_ptr();
        let pos_p = self.scratch.d_pos_ids.as_ptr();
        let slots_p = self.scratch.d_seq_slots.as_ptr();
        let init_pre_p = self.scratch.d_init_pre.as_ptr();
        let cand_blocks_p = self.scratch.cand_blocks.as_ptr().cast_mut();

        // Fixed balanced TP partition (`16` heads / `2` o_groups per GPU at EP=4; `32` / `4` at EP=2).
        let my_h_start = (ds41::NUM_ATTENTION_HEADS * self.ep_rank) / self.ep_size;
        let my_h_count = ds41::NUM_ATTENTION_HEADS / self.ep_size;
        let my_g_start = (ds41::O_GROUPS * self.ep_rank) / self.ep_size;
        let my_g_count = ds41::O_GROUPS / self.ep_size;
        let group_in_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS;

        // 0. Layer 0 replicated embed on all ranks (embed_weight is shared portable UVA).
        if lid == 0 {
            check_cuda(
                // SAFETY: live device buffers sized for `b <= scratch.max_batch`.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        init_pre_p.cast(),
                        b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "narrow_tp_init_pre_mix_d2d",
            )?;
            if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    // SAFETY: `d_token_ids` holds all `b` replicated token IDs on every rank.
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            tids_p,
                            embed.as_ptr(),
                            h_a,
                            count_i32(b),
                            d,
                            hc,
                            s,
                        )
                    },
                    "narrow_tp_embed_expand_hc",
                )?;
            }
        }

        // 0a. Replicated Engram gating at Layers 1 & 14 on all ranks (reads Rank 0's shared UVA rows 0..b).
        if let Some(ref eng) = layer.engram {
            if let Some(raw_cap_rows) = engram_raw_cap_rows {
                let (a_fp8_raw, a_sf_raw) =
                    self.engram_raw_mxfp8_ptrs_at(eng.layer_hash_idx, raw_cap_rows, 0);
                self.record_engram_raw_mxfp8(eng, h_a, a_fp8_raw, a_sf_raw, b, false, stream)?;
            } else {
                if self.has_engram_wait() {
                    check_cuda(
                        // SAFETY: waits on Rank 0's portable pinned epoch flag cell.
                        unsafe {
                            ffi::ds_wait_uva_flag_u32(
                                self.engram_ready_ptr(eng.layer_hash_idx),
                                self.engram_expected_ptr(),
                                s,
                            )
                        },
                        "narrow_tp_engram_wait_uva_flag",
                    )?;
                }
                check_cuda(
                    // SAFETY: `engram_emb_ptr_at(idx, 0)` holds all `b` tokens in rank-packed order.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.engram_emb_ptr_at(eng.layer_hash_idx, 0),
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale_swizzled.as_ptr(),
                            self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(eng.wkv.n),
                            count_i32(eng.wkv.k),
                            s,
                        )
                    },
                    "narrow_tp_engram_wkv",
                )?;
                check_cuda(
                    // SAFETY: live device buffers sized for `b`.
                    unsafe {
                        ffi::ds_engram_gate_bf16(
                            h_a,
                            self.scratch.engram_kv_proj.as_ptr(),
                            eng.q_weight.as_ptr(),
                            eng.k_weight.as_ptr(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "narrow_tp_engram_gate",
                )?;
            }
        }

        // 0b. Extract DSpark target hidden ONLY on this rank's own slice `[tok_off .. tok_off + local_b)` (L37..=L39).
        if extract_dspark
            && local_b > 0
            && let Some(ref dsp) = self.dspark
            && (37..=39).contains(&lid)
        {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "slice offset into h_hc and DSpark extraction are one stream-ordered op"
                )]
                // SAFETY: `tok_off + local_b <= b <= scratch.max_batch`; `dsp.main_hidden` sized for `max_batch`.
                unsafe {
                    ffi::ds_extract_hc_mean_bf16(
                        h_a.add(tok_off * ds41::HC_MULT * ds41::HIDDEN_SIZE),
                        dsp.main_hidden.as_ptr().cast_mut(),
                        count_i32(lid - 37),
                        3,
                        count_i32(local_b),
                        d,
                        hc,
                        s,
                    )
                },
                "narrow_tp_dspark_extract_hc_mean",
            )?;
        }

        // 1. Pre-attention norm (skipped on L>0 non-Engram layers where L-1 post-MoE prefused `out_extra=2`).
        let attn_norm_prefused = lid > 0 && layer.engram.is_none();
        let narrow_wq_a_kv_nv = layer.wq_a_kv.nvfp4_for_m(b);
        if !attn_norm_prefused {
            let err = if narrow_wq_a_kv_nv.is_some() {
                // SAFETY: writes `h_norm` on stream `s`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                }
            } else {
                // SAFETY: writes `h_norm` + prequant `act_fp8/act_sf` on stream `s`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                }
            };
            check_cuda(err, "narrow_tp_hc_pre_attn_norm")?;
        }

        let win_layer_off = lid * self.scratch.max_batch * WINDOW_RING_CAP * super::WIN_KV_BYTES;
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = if layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };

        // Replicated full `wq_a_kv` (`[b, 1792]`) on all ranks so every GPU maintains identical local KV!
        // Wave 45A: On the 4 compressor layers (`L2, L8, L14, L20`), `comp.wkv + wgate + pool_norm +
        // idx.wk + append_k` (+ `weights_proj`) depend ONLY on `h_norm_p` (already ready before
        // `wq_a_kv`!) and use dedicated `lt_ctx().workspace[1]`. Record `ev_fork_shared` before
        // `wq_a_kv`, queue high-priority `wq_a_kv` first on `stream`, then launch the compressor
        // chain on low-priority `aux_stream` so it overlaps BOTH `wq_a_kv` and TP-sharded `wq_b`,
        // waiting on `ev_fork_attn` only for the final 1.4us `kv_scatter`!
        let has_compressor = layer.indexer.is_some() && layer.compressor.is_some();
        if has_compressor {
            self.ev_fork_shared.record(stream)?;
        }
        if let Some(ev) = phase_evs {
            ev[0].record(stream)?;
        }
        let narrow_wq_err = if let Some(nv) = narrow_wq_a_kv_nv {
            // SAFETY: live device buffers -> `scratch.qr[b, 1792]`.
            unsafe {
                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                    h_norm_p,
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    self.scratch.qr.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(layer.wq_a_kv.n),
                    count_i32(layer.wq_a_kv.k),
                    nv.alpha,
                    s,
                )
            }
        } else {
            // SAFETY: pre-quantized `h_norm` in `act_fp8/act_sf` -> `scratch.qr[b, 1792]`.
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
            }
        };
        check_cuda(narrow_wq_err, "narrow_tp_wq_a_kv")?;

        // Fork `aux_stream` for rank-local KV scatter + compressor + indexer append + weights_proj.
        self.ev_fork_attn.record(stream)?;
        if let Some(ev) = phase_evs {
            ev[1].record(stream)?;
        }
        let layer_comp_topk = self.layer_eff_comp_and_topk(layer, eff_max_ctx);
        let skip_idx_score = layer.indexer.is_some()
            && layer_comp_topk.is_some_and(|(eff_comp_len, _, _)| eff_comp_len <= ds41::INDEX_TOPK);
        if has_compressor {
            self.ev_fork_shared.wait_on(aux_stream)?;
        } else {
            self.ev_fork_attn.wait_on(aux_stream)?;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "pointer offset and kernel launch are one stream-ordered device op"
                )]
                // SAFETY: `slots_p` holds rank-local slot indices (canonical on owner, mirror on non-owners).
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        pos_p,
                        slots_p,
                        self.scratch
                            .window_kv
                            .as_ptr()
                            .cast_mut()
                            .add(win_layer_off),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        aux,
                    )
                },
                "narrow_tp_kv_scatter_aux",
            )?;
        }
        if let Some(ref idx) = layer.indexer {
            if let Some(ref comp) = layer.compressor {
                check_cuda(
                    // SAFETY: live device buffers on `aux_stream`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            h_norm_p,
                            comp.wkv.as_ptr(),
                            self.scratch.comp_kv_f32.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::HEAD_DIM),
                            d,
                            aux,
                        )
                    },
                    "narrow_tp_comp_wkv_aux",
                )?;
                let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                    check_cuda(
                        // SAFETY: live device buffers on `aux_stream`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_p,
                                wg.as_ptr(),
                                self.scratch.comp_sc_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::HEAD_DIM),
                                d,
                                aux,
                            )
                        },
                        "narrow_tp_comp_wgate_aux",
                    )?;
                    (
                        self.scratch.comp_sc_f32.as_ptr(),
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
                    // SAFETY: live device buffers on `aux_stream`.
                    unsafe {
                        ffi::ds_compressor_pool_norm_bf16(
                            self.scratch.comp_kv_f32.as_ptr(),
                            sc_ptr,
                            comp.norm.as_ptr(),
                            kv_st_ptr,
                            sc_st_ptr,
                            pos_p,
                            slots_p,
                            self.scratch.comp_latent.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(comp.ratio),
                            ds41::RMS_NORM_EPS,
                            aux,
                        )
                    },
                    "narrow_tp_compressor_pool_norm_aux",
                )?;
                let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                check_cuda(
                    // SAFETY: live device buffers on `aux_stream`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.comp_latent.as_ptr(),
                            wk.as_ptr(),
                            self.scratch.idx_k_raw_f32.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::INDEX_HEAD_DIM),
                            count_i32(ds41::HEAD_DIM),
                            aux,
                        )
                    },
                    "narrow_tp_indexer_wk_aux",
                )?;
                check_cuda(
                    // SAFETY: live device buffers on `aux_stream`; `paged_kv[src]` pages ensured writable on all ranks.
                    unsafe {
                        let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                        ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                            self.scratch.idx_k_raw_f32.as_ptr(),
                            kn.as_ptr(),
                            self.scratch.comp_latent.as_ptr(),
                            rope_ptr,
                            pos_p,
                            slots_p,
                            pkv.index_k_pool.as_ptr().cast_mut(),
                            pkv.compress_kv_pool.as_ptr().cast_mut(),
                            pkv.page_table.as_ptr(),
                            pkv.max_pages_i32(),
                            count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                            count_i32(b),
                            count_i32(comp.ratio),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::INDEX_HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            ds41::RMS_NORM_EPS,
                            aux,
                        )
                    },
                    "narrow_tp_indexer_append_k_aux",
                )?;
            }
            if !skip_idx_score {
                check_cuda(
                    // SAFETY: live device buffers on `aux_stream`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            h_norm_p,
                            idx.weights_proj.as_ptr(),
                            self.scratch.idx_w_f32.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::INDEX_N_HEADS),
                            d,
                            aux,
                        )
                    },
                    "narrow_tp_indexer_weights_proj_aux",
                )?;
            }
        }
        if has_compressor {
            self.ev_fork_attn.wait_on(aux_stream)?;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "pointer offset and kernel launch are one stream-ordered device op"
                )]
                // SAFETY: `slots_p` holds rank-local slot indices (canonical on owner, mirror on non-owners).
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        pos_p,
                        slots_p,
                        self.scratch
                            .window_kv
                            .as_ptr()
                            .cast_mut()
                            .add(win_layer_off),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        aux,
                    )
                },
                "narrow_tp_kv_scatter_aux",
            )?;
        }
        self.ev_join_kv.record(aux_stream)?;

        // 2. TP-sharded Attention Core (1/N work per rank, ZERO `gather_q`, ZERO `scatter_mla`!).
        let n_start = my_h_start * ds41::HEAD_DIM;
        let n_len = my_h_count * ds41::HEAD_DIM;
        let pad_k_q = ((ds41::Q_LORA_RANK >> 5) + 3) / 4 * 4;
        let wq_b_w_off = n_start * ds41::Q_LORA_RANK;
        let wq_b_sf_off = (n_start >> 7) * (pad_k_q >> 2) * 512;
        let pad_k16_q = ((ds41::Q_LORA_RANK >> 4) + 3) / 4 * 4;
        let wq_b_nv_w_off = n_start * (ds41::Q_LORA_RANK / 2);
        let wq_b_nv_sf_off = (n_start >> 7) * (pad_k16_q >> 2) * 512;
        let wq_b_nv = if n_start.is_multiple_of(128) && n_len.is_multiple_of(128) {
            layer.wq_b.nvfp4_for_m(b)
        } else {
            None
        };

        if let Some(idx) = layer.indexer.as_ref() {
            if skip_idx_score {
                // Wave 43C-1: `eff_comp_len <= INDEX_TOPK` -> skip `idx.wq_b` + `idx_rope`, run fused `q_norm + wq_b`!
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "128-row-aligned wq_b slice offsets and fused norm+GEMM are one stream-ordered op"
                    )]
                    // SAFETY: `n_start` and `n_len` are multiples of 8192 (`64 * 128`), compact output `[b, n_len]`.
                    unsafe {
                        if let Some(nv) = wq_b_nv {
                            ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                                self.scratch.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                nv.weight.as_ptr().add(wq_b_nv_w_off),
                                nv.scale_swizzled.as_ptr().add(wq_b_nv_sf_off),
                                self.scratch.q.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(n_len),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                nv.alpha,
                                s,
                            )
                        } else {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                self.scratch.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr().add(wq_b_w_off),
                                layer.wq_b.scale_swizzled.as_ptr().add(wq_b_sf_off),
                                self.scratch.q.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(n_len),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        }
                    },
                    "narrow_tp_q_norm_wq_b_slice_skip_idx",
                )?;
                if let Some(ev) = phase_evs {
                    ev[2].record(stream)?;
                }
            } else {
                // Wave 56B / 64A: Fuse `q_norm + (WHT-16 NVFP4 or MXFP8) + wq_b` slice;
                // keep `idx.wq_b` bit-identical on MXFP8 (strided when `wq_b` used NVFP4, prequant when MXFP8).
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "128-row-aligned wq_b slice offsets and fused norm+GEMM launch are one stream-ordered op"
                    )]
                    // SAFETY: `n_start` and `n_len` are multiples of 8192 (`64 * 128`).
                    unsafe {
                        if let Some(nv) = wq_b_nv {
                            ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                                self.scratch.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                nv.weight.as_ptr().add(wq_b_nv_w_off),
                                nv.scale_swizzled.as_ptr().add(wq_b_nv_sf_off),
                                self.scratch.q.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(n_len),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                nv.alpha,
                                s,
                            )
                        } else {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                self.scratch.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr().add(wq_b_w_off),
                                layer.wq_b.scale_swizzled.as_ptr().add(wq_b_sf_off),
                                self.scratch.q.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(n_len),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        }
                    },
                    "narrow_tp_q_norm_wq_b_slice_idx",
                )?;
                if let Some(ev) = phase_evs {
                    ev[2].record(stream)?;
                }
                let idx_err = if wq_b_nv.is_some() {
                    // SAFETY: `scratch.qr` and `layer.q_norm` remain intact; keep indexer scores bit-identical on MXFP8.
                    unsafe {
                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            idx.wq_b.weight.as_ptr(),
                            idx.wq_b.scale_swizzled.as_ptr(),
                            self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(idx.wq_b.n),
                            count_i32(idx.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                } else {
                    // SAFETY: reuses `qr_norm` MXFP8 quant in `act_fp8/act_sf` from `narrow_tp_q_norm_wq_b_slice_idx` above.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            idx.wq_b.weight.as_ptr(),
                            idx.wq_b.scale_swizzled.as_ptr(),
                            self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(idx.wq_b.n),
                            count_i32(idx.wq_b.k),
                            s,
                        )
                    }
                };
                check_cuda(idx_err, "narrow_tp_indexer_wq_b")?;
                check_cuda(
                    // SAFETY: live device buffers sized for `b`.
                    unsafe {
                        ffi::ds_rope_bf16(
                            self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                            rope_ptr,
                            pos_p,
                            count_i32(b),
                            count_i32(ds41::INDEX_N_HEADS),
                            count_i32(ds41::INDEX_HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            0,
                            s,
                        )
                    },
                    "narrow_tp_indexer_rope_q",
                )?;
            }
            if !skip_idx_score {
                self.ev_join_kv.wait_on(stream)?;
            }
            let max_cand_blocks = self
                .scratch
                .max_seq_len
                .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
            let max_comp_len = self.scratch.compress_max_lens[idx.kv_src_idx];
            let capped_ctx = eff_max_ctx.clamp(1, self.scratch.max_seq_len);
            let eff_comp_len = max_comp_len.min(capped_ctx.div_ceil(idx.ratio)).max(1);
            let eff_cand_blocks = max_cand_blocks
                .min(capped_ctx.div_ceil(ds41::CANDIDATE_BLOCK_SIZE))
                .max(1);
            // Wave 50F: When `eff_comp_len <= CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE` (16,384),
            // 100% of blocks fit in the candidate set; bypassing `cand_mode = 1/2` is bit-exact and
            // avoids `indexer_select_candidate_blocks` + indirect 2,048-block scan on `c1..c64`.
            let cand_mode =
                if eff_comp_len <= ds41::CANDIDATE_TOPK_BLOCKS * ds41::CANDIDATE_BLOCK_SIZE {
                    0
                } else {
                    match lid {
                        ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                        l if l > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                        _ => 0,
                    }
                };
            let (score_stride, cand_block_stride, idx_row_tile) =
                super::decode_indexer_row_tile_plan(
                    b,
                    eff_comp_len,
                    eff_cand_blocks,
                    cand_mode,
                    self.scratch.idx_score_scratch.len(),
                    self.scratch.cand_block_scores.len(),
                );
            let idx_q_row = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
            let eff_index_topk = layer_comp_topk.map_or(ds41::INDEX_TOPK, |(_, k, _)| k);
            let topk_row = ds41::SLIDING_WINDOW + eff_index_topk;
            let pkv = &self.scratch.paged_kv[idx.kv_src_idx];
            let slot_min_win_pos_p = if lid >= super::ENC_SWA_LAYERS {
                self.scratch.d_slot_dec_min_win_pos.as_ptr()
            } else {
                std::ptr::null()
            };
            let mut off = 0usize;
            while off < b {
                let sub = (b - off).min(idx_row_tile);
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "row-tile pointer offsets and indexer launch are one stream-ordered step"
                    )]
                    // SAFETY: live device buffers sized for `b`; `slot_min_win_pos_p` is null or indexed by `slots_p[tok] < max_batch`.
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged_masked(
                            self.scratch.idx_q_bf16.as_ptr().add(off * idx_q_row),
                            self.scratch
                                .idx_w_f32
                                .as_ptr()
                                .add(off * ds41::INDEX_N_HEADS),
                            pkv.index_k_pool.as_ptr(),
                            pkv.page_table.as_ptr(),
                            pkv.max_pages_i32(),
                            pos_p.add(off),
                            slots_p.add(off),
                            slot_min_win_pos_p,
                            self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                            self.scratch.cand_block_scores.as_ptr().cast_mut(),
                            cand_blocks_p.add(off * ds41::CANDIDATE_TOPK_BLOCKS),
                            self.scratch
                                .d_active_topk_idxs
                                .as_ptr()
                                .cast_mut()
                                .add(off * topk_row),
                            count_i32(sub),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(eff_index_topk),
                            count_i32(idx.ratio),
                            count_i32(max_comp_len),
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
                    "narrow_tp_indexer_score_topk",
                )?;
                off += sub;
            }
            // Wave 56B: Build cross-layer GroupQ presched ONCE on each of the 8 indexer layers
            // for Narrow-TP4 `my_h_count == 16`, `b in 8..=64` (`c1` `m=8`, `c8` `m=64`)!
            if layer_comp_topk.is_some() && my_h_count == 16 && (8..=64).contains(&b) {
                check_cuda(
                    // SAFETY: `slots_p`, `pos_p`, `d_active_topk_idxs` hold `b` rows; `b <= 64` -> `<= 16 <= 520` groups.
                    unsafe {
                        ffi::ds_mla_groupq_build_presched(
                            slots_p,
                            pos_p,
                            self.scratch.d_active_topk_idxs.as_ptr(),
                            pkv.page_table.as_ptr(),
                            count_i32(b),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(topk_row),
                            4,
                            pkv.max_pages_i32(),
                            0,
                            1,
                            s,
                        )
                    },
                    "narrow_tp_mla_groupq_build_presched",
                )?;
            }
            // Wave 45A: When `skip_idx_score == true`, the exact short-context indexer fill and
            // window mask only read `pos_ids`/`slots_p`, so defer `ev_join_kv` until right before MLA.
            if skip_idx_score {
                self.ev_join_kv.wait_on(stream)?;
            }
        } else {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "128-row-aligned wq_b slice offsets and fused norm+GEMM are one stream-ordered op"
                )]
                // SAFETY: `n_start` and `n_len` are multiples of 8192 (`64 * 128`), compact output `[b, n_len]`.
                unsafe {
                    if let Some(nv) = wq_b_nv {
                        ffi::ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            nv.weight.as_ptr().add(wq_b_nv_w_off),
                            nv.scale_swizzled.as_ptr().add(wq_b_nv_sf_off),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(n_len),
                            count_i32(layer.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            nv.alpha,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr().add(wq_b_w_off),
                            layer.wq_b.scale_swizzled.as_ptr().add(wq_b_sf_off),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(n_len),
                            count_i32(layer.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                },
                "narrow_tp_q_norm_wq_b_slice",
            )?;
            if let Some(ev) = phase_evs {
                ev[2].record(stream)?;
            }
            if layer.compress_ratio == 0 {
                check_cuda(
                    // SAFETY: live device buffers sized for `b`.
                    unsafe {
                        ffi::ds_build_window_topk_idxs_ring(
                            pos_p,
                            self.scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            s,
                        )
                    },
                    "narrow_tp_build_window_topk",
                )?;
                if lid >= super::ENC_SWA_LAYERS {
                    check_cuda(
                        // SAFETY: `d_slot_dec_min_win_pos` is indexed by `slots_p[tok] < max_batch`.
                        unsafe {
                            ffi::ds_mask_window_topk_per_slot_before_pos(
                                pos_p,
                                slots_p,
                                self.scratch.d_slot_dec_min_win_pos.as_ptr(),
                                self.scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(ds41::SLIDING_WINDOW),
                                s,
                            )
                        },
                        "narrow_tp_mask_window_topk_per_slot_win",
                    )?;
                }
            }
            self.ev_join_kv.wait_on(stream)?;
        }

        // Fork `aux_stream` for `hc_attn_mixes` behind local MLA + `wo_a` + `wo_b`!
        self.ev_fork_shared.record(stream)?;
        self.ev_fork_shared.wait_on(aux_stream)?;
        check_cuda(
            // SAFETY: `h_a` is ready before `ev_fork_shared`; `b <= 16` uses fused kernel, `b > 16` uses general sinkhorn.
            unsafe {
                if b <= 16 {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        post_mix_p,
                        comb_mix_p,
                        count_i32(lid),
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux,
                    )
                } else {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        post_mix_p,
                        comb_mix_p,
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux,
                    )
                }
            },
            "narrow_tp_hc_attn_mixes_aux",
        )?;
        self.ev_join_attn.record(aux_stream)?;

        // LOCAL `my_h_count`-head Sparse MLA (`16` heads at EP=4, `32` at EP=2) writing compact MXFP8 into `act_fp8/sf`.
        let (comp_ptr, comp_pt_ptr, comp_max_pages, max_comp, topk) =
            if let Some(src) = layer.kv_src_idx {
                let pkv = &self.scratch.paged_kv[src];
                let (eff_comp_len, _, topk_row) = layer_comp_topk.unwrap_or((
                    self.scratch.compress_max_lens[src],
                    ds41::INDEX_TOPK,
                    ds41::SLIDING_WINDOW + ds41::INDEX_TOPK,
                ));
                (
                    pkv.compress_kv_pool.as_ptr(),
                    pkv.page_table.as_ptr(),
                    pkv.max_pages_i32(),
                    count_i32(eff_comp_len),
                    count_i32(topk_row),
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
        if let Some(ev) = phase_evs {
            ev[3].record(stream)?;
        }
        let narrow_wo_a_nv = layer.wo_a.nvfp4_for_m(b);
        let narrow_wo_a_nv_fused = narrow_wo_a_nv.is_some() && b <= 2048;
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "window_kv + attn_sink offsets and local MLA launch are one stream-ordered device op"
            )]
            // SAFETY: `scratch.q` holds `[b, my_h_count * 512]`; local KV pools and `slots_p` are rank-local.
            unsafe {
                let use_cached_presched = layer_comp_topk.is_some()
                    && my_h_count == 16
                    && (8..=64).contains(&b)
                    && self.layers.get(2).is_some_and(|l| l.indexer.is_some());
                if narrow_wo_a_nv_fused {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_nvfp4_paged_ex(
                        self.scratch.q.as_ptr(),
                        self.scratch.window_kv.as_ptr().add(win_layer_off),
                        comp_ptr,
                        comp_pt_ptr,
                        comp_max_pages,
                        slots_p,
                        layer.attn_sink.as_ptr().add(my_h_start),
                        self.scratch.d_active_topk_idxs.as_ptr(),
                        rope_ptr,
                        pos_p,
                        count_i32(b),
                        count_i32(my_h_count),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(my_g_count),
                        count_i32(WINDOW_RING_CAP),
                        max_comp,
                        topk,
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        i32::from(use_cached_presched),
                        0,
                        s,
                    )
                } else if narrow_wo_a_nv.is_some() {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16_paged_ex(
                        self.scratch.q.as_ptr(),
                        self.scratch.window_kv.as_ptr().add(win_layer_off),
                        comp_ptr,
                        comp_pt_ptr,
                        comp_max_pages,
                        slots_p,
                        layer.attn_sink.as_ptr().add(my_h_start),
                        self.scratch.d_active_topk_idxs.as_ptr(),
                        rope_ptr,
                        pos_p,
                        self.scratch.q.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(my_h_count),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(WINDOW_RING_CAP),
                        max_comp,
                        topk,
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        i32::from(use_cached_presched),
                        0,
                        s,
                    )
                } else {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged_ex(
                        self.scratch.q.as_ptr(),
                        self.scratch.window_kv.as_ptr().add(win_layer_off),
                        comp_ptr,
                        comp_pt_ptr,
                        comp_max_pages,
                        slots_p,
                        layer.attn_sink.as_ptr().add(my_h_start),
                        self.scratch.d_active_topk_idxs.as_ptr(),
                        rope_ptr,
                        pos_p,
                        count_i32(b),
                        count_i32(my_h_count),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(my_g_count),
                        count_i32(WINDOW_RING_CAP),
                        max_comp,
                        topk,
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        i32::from(use_cached_presched),
                        0,
                        s,
                    )
                }
            },
            "narrow_tp_sparse_mla_mxfp8",
        )?;
        if let Some(ev) = phase_evs {
            ev[4].record(stream)?;
        }

        // LOCAL `my_g_count`-group `wo_a` (`b = 1..=256`) + LOCAL K-sliced `wo_b` (`b = 1..=256`).
        let pad_k_woa = ((group_in_dim >> 5) + 3) / 4 * 4;
        let wo_a_w_off = my_g_start * ds41::O_LORA_RANK * group_in_dim;
        let wo_a_sf_off = ((my_g_start * ds41::O_LORA_RANK) >> 7) * (pad_k_woa >> 2) * 512;
        let mut did_p2p_push: i32 = 0;
        if let Some(nv) = narrow_wo_a_nv {
            let wo_a_nv_w_off = my_g_start * ds41::O_LORA_RANK * (group_in_dim / 2);
            let wo_a_nv_sf_off = my_g_start * ds41::O_LORA_RANK * (group_in_dim / 16);
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "aligned 128-row group slice offsets into wo_a NVFP4 weight/scales and grouped GEMM are one stream op"
                )]
                // SAFETY: `act_fp8/act_sf` (when `narrow_wo_a_nv_fused`) or `scratch.q` holds local MLA output;
                // `O_LORA_RANK = 1024` is 128-row aligned -> exact NVFP4 scale tile boundary.
                unsafe {
                    if narrow_wo_a_nv_fused {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
                            nv.weight.as_ptr().add(wo_a_nv_w_off),
                            nv.scale_swizzled.as_ptr().add(wo_a_nv_sf_off),
                            self.scratch.o_lora.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(my_g_count),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(group_in_dim),
                            nv.alpha,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_grouped_wo_a_wht16_nvfp4(
                            self.scratch.q.as_ptr(),
                            nv.weight.as_ptr().add(wo_a_nv_w_off),
                            nv.scale_swizzled.as_ptr().add(wo_a_nv_sf_off),
                            self.scratch.o_lora.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(my_g_count),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(group_in_dim),
                            nv.alpha,
                            s,
                        )
                    }
                },
                "narrow_tp_grouped_wo_a_wht16_nvfp4",
            )?;
            if let Some(ref w_tp) = layer.wo_b_tp {
                check_cuda(
                    // SAFETY: `wo_b_tp` is boot-time K-sliced `[5120, my_g_count * O_LORA_RANK]`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.scratch.o_lora.as_ptr(),
                            w_tp.weight.as_ptr(),
                            w_tp.scale_swizzled.as_ptr(),
                            sub_out_p,
                            count_i32(b),
                            count_i32(w_tp.n),
                            count_i32(w_tp.k),
                            s,
                        )
                    },
                    "narrow_tp_wo_b_tp_after_wo_a_nvfp4",
                )?;
            } else {
                check_cuda(
                    // SAFETY: `k_start` and `k_len` are multiples of 2048 (`16 * 128`); `b <= 256` supported natively.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_kslice(
                            self.scratch.o_lora.as_ptr(),
                            layer.wo_b.weight.as_ptr(),
                            layer.wo_b.scale_swizzled.as_ptr(),
                            sub_out_p,
                            count_i32(b),
                            count_i32(layer.wo_b.n),
                            count_i32(layer.wo_b.k),
                            count_i32(my_g_start * ds41::O_LORA_RANK),
                            count_i32(my_g_count * ds41::O_LORA_RANK),
                            s,
                        )
                    },
                    "narrow_tp_wo_b_kslice",
                )?;
            }
        } else if let Some(ref w_tp) = layer.wo_b_tp {
            if fused_ar_norm && b <= 16 && self.ep_size >= 2 {
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "aligned group slice offsets into wo_a weight/scales and fused wo_a->MXFP8->wo_b+P2P launch are one stream op"
                    )]
                    // SAFETY: `act_fp8/act_sf` holds compact `[0..my_g_count)` groups from local MLA above;
                    // `wo_b_tp` is boot-time K-sliced `[5120, my_g_count * O_LORA_RANK]`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wo_b_mxfp8_prequant_p2p(
                            layer.wo_a.weight.as_ptr().add(wo_a_w_off),
                            layer.wo_a.scale_swizzled.as_ptr().add(wo_a_sf_off),
                            w_tp.weight.as_ptr(),
                            w_tp.scale_swizzled.as_ptr(),
                            self.scratch.o_lora.as_ptr().cast_mut(),
                            sub_out_p,
                            count_i32(b),
                            count_i32(my_g_count),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(group_in_dim),
                            count_i32(w_tp.n),
                            count_i32(self.ep_rank),
                            &raw mut did_p2p_push,
                            s,
                        )
                    },
                    "narrow_tp_grouped_wo_a_wo_b_tp_p2p",
                )?;
            } else {
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "aligned group slice offsets into wo_a weight/scales and fused wo_a->MXFP8->wo_b launch are one stream op"
                    )]
                    // SAFETY: `act_fp8/act_sf` holds compact `[0..my_g_count)` groups from local MLA above;
                    // `wo_b_tp` is boot-time K-sliced `[5120, my_g_count * O_LORA_RANK]`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_wo_b_mxfp8_prequant(
                            layer.wo_a.weight.as_ptr().add(wo_a_w_off),
                            layer.wo_a.scale_swizzled.as_ptr().add(wo_a_sf_off),
                            w_tp.weight.as_ptr(),
                            w_tp.scale_swizzled.as_ptr(),
                            self.scratch.o_lora.as_ptr().cast_mut(),
                            sub_out_p,
                            count_i32(b),
                            count_i32(my_g_count),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(group_in_dim),
                            count_i32(w_tp.n),
                            s,
                        )
                    },
                    "narrow_tp_grouped_wo_a_wo_b_tp",
                )?;
            }
        } else {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "aligned group slice offsets into wo_a weight/scales and grouped GEMM are one stream op"
                )]
                // SAFETY: `act_fp8/act_sf` holds compact `[0..my_g_count)` groups from local MLA above.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr().add(wo_a_w_off),
                        layer.wo_a.scale_swizzled.as_ptr().add(wo_a_sf_off),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(my_g_count),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(group_in_dim),
                        s,
                    )
                },
                "narrow_tp_grouped_wo_a_slice",
            )?;
            check_cuda(
                // SAFETY: `k_start` and `k_len` are multiples of 2048 (`16 * 128`); `b <= 256` supported natively.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_kslice(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        sub_out_p,
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        count_i32(my_g_start * ds41::O_LORA_RANK),
                        count_i32(my_g_count * ds41::O_LORA_RANK),
                        s,
                    )
                },
                "narrow_tp_wo_b_kslice",
            )?;
        }
        if let Some(ev) = phase_evs {
            ev[5].record(stream)?;
        }

        // 3. PCIe Collective #1 — Attn AR + HC-Post + FFN Norm (+ MXFP8 Aux Prequant when shared_w13 uses MXFP8)!
        let narrow_sw13 = layer.shared_w13_tp.as_ref().unwrap_or(&layer.shared_w13);
        let narrow_out_extra = if narrow_sw13.nvfp4_for_m(b).is_none() {
            4
        } else {
            0
        };
        if fused_ar_norm && b <= 16 {
            self.ev_join_attn.wait_on(stream)?;
            let attn_ar_src_mode = if did_p2p_push != 0 { 3 } else { 0 };
            check_cuda(
                // SAFETY: live device buffers; `out_extra=4` writes prequant MXFP8 into `aux` buffers when `shared_w13` uses MXFP8;
                // `src_mode=3` runs receive-only lossless BF16 1-shot AR after `wo_b_tp` epilogue BAR1 push.
                unsafe {
                    ffi::ds_p2p_allreduce_hc_post_norm_5120_bf16(
                        count_i32(self.ep_rank),
                        sub_out_p,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        0,
                        attn_ar_src_mode,
                        h_a,
                        post_mix_p,
                        comb_mix_p,
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        narrow_out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "narrow_tp_attn_p2p_allreduce_hc_post_norm",
            )?;
        } else {
            check_cuda(
                // SAFETY: 100% CUDA-Graph safe in-place AR producing bit-identical BF16 `[b, 5120]` on every rank.
                unsafe {
                    ffi::ds_p2p_allreduce_bf16(
                        count_i32(self.ep_rank),
                        sub_out_p,
                        sub_out_p,
                        count_i32(b * ds41::HIDDEN_SIZE),
                        s,
                    )
                },
                "narrow_tp_attn_p2p_allreduce",
            )?;
            self.ev_join_attn.wait_on(stream)?;
            check_cuda(
                // SAFETY: live device buffers; `out_extra=4` writes prequant MXFP8 into `aux` buffers when `shared_w13` uses MXFP8.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        sub_out_p,
                        std::ptr::null_mut(),
                        h_a,
                        post_mix_p,
                        comb_mix_p,
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        h_norm_p,
                        count_i32(b),
                        0,
                        0,
                        narrow_out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "narrow_tp_hc_post_attn_pre_ffn_norm",
            )?;
        }

        // Fork `aux_stream` for `hc_ffn_mixes` (followed immediately by TP-sliced Shared Expert in `record_layer_moe_narrow_tp`).
        self.ev_fork_ffn.record(stream)?;
        self.ev_fork_ffn.wait_on(aux_stream)?;
        check_cuda(
            // SAFETY: `h_b` is ready before `ev_fork_ffn`; writes `pm_a, post_mix, comb_mix` for post-MoE.
            unsafe {
                if b <= 16 {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        post_mix_p,
                        comb_mix_p,
                        count_i32(lid),
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux,
                    )
                } else {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        post_mix_p,
                        comb_mix_p,
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux,
                    )
                }
            },
            "narrow_tp_hc_ffn_mixes_aux",
        )?;
        if let Some(ev) = phase_evs {
            ev[6].record(stream)?;
        }
        Ok(())
    }

    /// DP-Attention local post-MoE HC-post + next-layer attn norm (or final norm at Layer 39)
    /// for this rank's `b_local` tokens (`scratch.sub_out` already holds the reduced BF16 slice).
    pub(super) fn record_layer_post_moe_local_dp(
        &self,
        lid: usize,
        b_local: usize,
        real_kv: bool,
        seed_dspark: bool,
        stream: &CudaStream,
    ) -> Result<bool> {
        self.record_layer_post_moe_local_dp_slice_out(
            lid,
            0,
            b_local,
            real_kv,
            seed_dspark,
            None,
            stream,
            &self.aux_stream,
        )
    }

    /// Post-MoE HC residual + next-layer norm for local micro-batch slice `[row_off .. row_off + b_local]`.
    pub(super) fn record_layer_post_moe_local_dp_slice(
        &self,
        lid: usize,
        row_off: usize,
        b_local: usize,
        real_kv: bool,
        seed_dspark: bool,
        stream: &CudaStream,
    ) -> Result<bool> {
        self.record_layer_post_moe_local_dp_slice_out(
            lid,
            row_off,
            b_local,
            real_kv,
            seed_dspark,
            None,
            stream,
            &self.aux_stream,
        )
    }

    /// Post-MoE HC residual + next-layer/final norm with optional custom `out_norm_override`
    /// (used by Wave 23B single-owner TP mode to write Layer 39 `final_norm` straight into `dp.h_norm_global`!).
    #[expect(
        clippy::too_many_arguments,
        reason = "extends post-MoE local DP slice with optional final_norm destination override and explicit aux_stream"
    )]
    pub(super) fn record_layer_post_moe_local_dp_slice_out(
        &self,
        lid: usize,
        row_off: usize,
        b_local: usize,
        real_kv: bool,
        seed_dspark: bool,
        out_norm_override: Option<*mut u16>,
        stream: &CudaStream,
        aux_stream: &CudaStream,
    ) -> Result<bool> {
        if b_local == 0 {
            return Ok(false);
        }
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        // SAFETY: all persistent per-token buffers are sized for `max_batch >= row_off + b_local`.
        let (h_a, h_b, pm_a, sub_out_p, post_mix_p, comb_mix_p, h_norm_p) = unsafe {
            (
                self.scratch
                    .h_hc
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HC_MULT * ds41::HIDDEN_SIZE),
                self.scratch
                    .h_hc_alt
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HC_MULT * ds41::HIDDEN_SIZE),
                self.scratch
                    .pre_mix
                    .as_ptr()
                    .cast_mut()
                    .add(row_off * ds41::HC_MULT),
                self.scratch
                    .sub_out
                    .as_ptr()
                    .add(row_off * ds41::HIDDEN_SIZE),
                self.scratch.post_mix.as_ptr().add(row_off * ds41::HC_MULT),
                self.scratch
                    .comb_mix
                    .as_ptr()
                    .add(row_off * ds41::HC_MULT * ds41::HC_MULT),
                out_norm_override.unwrap_or_else(|| {
                    self.scratch
                        .h_norm
                        .as_ptr()
                        .cast_mut()
                        .add(row_off * ds41::HIDDEN_SIZE)
                }),
            )
        };

        let is_last = lid + 1 == self.layers.len();
        let fuse_next_attn = !(is_last || (real_kv && self.layers[lid + 1].engram.is_some()));
        if is_last || fuse_next_attn {
            let norm_w = if is_last {
                self.final_norm.as_ptr()
            } else {
                self.layers[lid + 1].attn_norm.as_ptr()
            };
            let out_extra =
                if fuse_next_attn && self.layers[lid + 1].wq_a_kv.nvfp4_for_m(b_local).is_none() {
                    2
                } else {
                    0
                };
            check_cuda(
                // SAFETY: live device scratch buffers owned by this rank on stream `s`.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        sub_out_p,
                        std::ptr::null_mut(),
                        h_b,
                        post_mix_p,
                        comb_mix_p,
                        h_a,
                        pm_a,
                        norm_w,
                        h_norm_p,
                        count_i32(b_local),
                        0,
                        0,
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dp_hc_post_ffn_pre_next_norm",
            )?;
        } else {
            check_cuda(
                // SAFETY: live device scratch buffers owned by this rank on stream `s`.
                unsafe {
                    ffi::ds_hc_post_bf16(
                        sub_out_p,
                        h_b,
                        post_mix_p,
                        comb_mix_p,
                        h_a,
                        count_i32(b_local),
                        d,
                        hc,
                        s,
                    )
                },
                "dp_hc_post_ffn",
            )?;
        }
        if is_last && real_kv && seed_dspark {
            return self.record_dspark_seed_overlap_aux(b_local, 0, stream, aux_stream);
        }
        Ok(false)
    }

    /// Wave 37B (`DeepInfer`): Merged 3-layer `DSpark` KV seeding on `aux_stream` behind Layer-39
    /// `lm_head`: 1× `main_proj` + 1× fused `RMSNorm + main_kv_proj[1536, 5120]` + 1× multi-layer
    /// `ds_kv_norm_rope_scatter_multi_layer_mxfp8` (3 launches total instead of 8!).
    ///
    /// `tok_off` offsets into `d_pos_ids` and `d_seq_slots` so Narrow `TP=2/4` ranks seed ONLY
    /// their own `[tok_off .. tok_off + b_local)` slice while Wide DP / single-GPU pass `0`.
    ///
    /// Records `self.ev_join_ffn` on `aux_stream` when launched and returns `Ok(true)`.
    pub(super) fn record_dspark_seed_overlap_aux(
        &self,
        b_local: usize,
        tok_off: usize,
        stream: &CudaStream,
        aux_stream: &CudaStream,
    ) -> Result<bool> {
        if !super::batch_size_overlaps_dspark_seed(b_local) {
            return Ok(false);
        }
        let Some(ref dsp) = self.dspark else {
            return Ok(false);
        };
        let aux = aux_stream.raw();
        let layer_stride_bytes = self.scratch.max_batch * WINDOW_RING_CAP * super::WIN_KV_BYTES;
        self.ev_fork_shared.record(stream)?;
        self.ev_fork_shared.wait_on(aux_stream)?;
        check_cuda(
            // SAFETY: `dsp.main_hidden` and `dsp.main_x_raw` are live device buffers sized for `b_local`.
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                    dsp.main_hidden.as_ptr(),
                    dsp.main_proj.weight.as_ptr(),
                    dsp.main_proj.scale_swizzled.as_ptr(),
                    dsp.main_x_raw.as_ptr().cast_mut(),
                    count_i32(b_local),
                    count_i32(dsp.main_proj.n),
                    count_i32(dsp.main_proj.k),
                    aux,
                )
            },
            "dp_dspark_main_proj_aux",
        )?;
        check_cuda(
            // SAFETY: fused `RMSNorm(main_x_raw, main_norm)` + merged 3-layer `main_kv_proj[1536, 5120]` -> `main_kv_raw[b_local, 1536]`.
            unsafe {
                ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_aux(
                    dsp.main_x_raw.as_ptr(),
                    dsp.main_norm.as_ptr(),
                    dsp.main_kv_proj.weight.as_ptr(),
                    dsp.main_kv_proj.scale_swizzled.as_ptr(),
                    dsp.main_kv_raw.as_ptr().cast_mut(),
                    count_i32(b_local),
                    count_i32(dsp.main_kv_proj.n),
                    count_i32(dsp.main_kv_proj.k),
                    ds41::RMS_NORM_EPS,
                    aux,
                )
            },
            "dp_dspark_main_kv_proj_aux",
        )?;
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "token slice offsets into d_pos_ids/d_seq_slots and multi-layer KV scatter are one stream op"
            )]
            // SAFETY: 1-launch 3-layer MXFP8 KV norm + RoPE + scatter across all `NUM_MTP_LAYERS`;
            // `tok_off + b_local <= scratch.max_batch`.
            unsafe {
                ffi::ds_kv_norm_rope_scatter_multi_layer_mxfp8(
                    dsp.main_kv_raw.as_ptr(),
                    dsp.main_kv_norm.as_ptr(),
                    self.rope_cos_sin_sw.as_ptr(),
                    self.scratch.d_pos_ids.as_ptr().add(tok_off),
                    self.scratch.d_seq_slots.as_ptr().add(tok_off),
                    dsp.window_kv.as_ptr().cast_mut(),
                    layer_stride_bytes,
                    count_i32(ds41::NUM_MTP_LAYERS),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(b_local),
                    count_i32(ds41::HEAD_DIM),
                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                    ds41::RMS_NORM_EPS,
                    aux,
                )
            },
            "dp_dspark_seed_kv_scatter_multi_aux",
        )?;
        // Record completion on `aux_stream`; caller joins AFTER Layer-39 `lm_head` so DSpark KV
        // seeding overlaps 100% in parallel with LM head instead of stalling `main_stream`!
        self.ev_join_ffn.record(aux_stream)?;
        Ok(true)
    }

    /// Record the post-MoE portion of layer `lid` (cross-layer fused `hc_post` + `next_attn_norm` / `final_norm`!).
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flag selects real-KV vs probe path for the same stage"
    )]
    pub(super) fn record_layer_post_moe(
        &self,
        lid: usize,
        b: usize,
        real_kv: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        self.record_layer_post_moe_opts(lid, b, real_kv, LmHeadMode::FullLogitsArgmax, stream)
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flag selects real-KV vs probe path for the same stage"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn record_layer_post_moe_opts(
        &self,
        lid: usize,
        b: usize,
        real_kv: bool,
        lm_head_mode: LmHeadMode,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();

        let is_last = lid + 1 == self.layers.len();
        let fuse_next_attn = !(is_last || (real_kv && self.layers[lid + 1].engram.is_some()));
        let use_partials_mode =
            self.ep_size <= 1 && b <= 16 && !self.use_single_gpu_staged_cold(lid);
        let (f32_ptr, add_mode, topk_p) = if self.ep_size > 1 {
            (std::ptr::null_mut(), 0, 0)
        } else if use_partials_mode {
            (
                self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                2,
                count_i32(ds41::NUM_EXPERTS_PER_TOK),
            )
        } else {
            (self.scratch.sub_out_f32.as_ptr().cast_mut(), 1, 0)
        };

        if is_last || fuse_next_attn {
            let norm_w = if is_last {
                self.final_norm.as_ptr()
            } else {
                self.layers[lid + 1].attn_norm.as_ptr()
            };
            let out_extra =
                if fuse_next_attn && self.layers[lid + 1].wq_a_kv.nvfp4_for_m(b).is_none() {
                    2
                } else {
                    0
                };
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        self.scratch.sub_out.as_ptr(),
                        f32_ptr,
                        h_b,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_a,
                        pm_a,
                        norm_w,
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        add_mode,
                        topk_p,
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "hc_post_ffn_pre_next_norm",
            )?;
        } else {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the MoE launcher reads the expert slab through offsets computed in its argument list, so the arithmetic and the lauch are one devic step"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    if self.ep_size > 1 {
                        ffi::ds_hc_post_bf16(
                            self.scratch.sub_out.as_ptr(),
                            h_b,
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            h_a,
                            count_i32(b),
                            d,
                            hc,
                            s,
                        )
                    } else if use_partials_mode {
                        ffi::ds_hc_post_add_moe_partials_batch_bf16(
                            self.scratch.sub_out.as_ptr(),
                            self.scratch.moe_w2_partial_f32.as_ptr(),
                            h_b,
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            h_a,
                            count_i32(b),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            d,
                            hc,
                            s,
                        )
                    } else {
                        ffi::ds_hc_post_add_f32_bf16(
                            self.scratch.sub_out.as_ptr(),
                            self.scratch.sub_out_f32.as_ptr().cast_mut(),
                            h_b,
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            h_a,
                            count_i32(b),
                            d,
                            hc,
                            s,
                        )
                    }
                },
                "hc_post_ffn_add_f32",
            )?;
        }

        if is_last {
            // Overlap DSpark-5 KV seeding on aux_stream completely behind Layer 39 lm_head (~207us)!
            // Enabled for all decode/verify batch sizes `b in 1..=16` so B=1..8 plain, DSpark, and
            // CPU PLD verify steps NEVER lose DSpark sliding-window KV sync (`not_synced=0`)!
            let overlap_dspark_seed =
                real_kv && self.dspark.is_some() && super::batch_size_overlaps_dspark_seed(b);
            if overlap_dspark_seed {
                let _ = self.record_dspark_seed_overlap_aux(b, 0, stream, &self.aux_stream)?;
            }
            if let Some(ref head) = self.head_weight {
                if self.ep_size > 1
                    && let Some(ref local_logits) = self.head_local_logits
                {
                    // Arbitrary-N Vocab-Sharded LM Head: every GPU computes its 1/N vocab shard
                    // in parallel (~280us vs 1.13ms!) and gathers directly to Rank 0 over PCIe Gen 5 P2P!
                    check_cuda(
                        // SAFETY: live device buffers owned by this rank on stream `s`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.h_norm.as_ptr(),
                                head.as_ptr(),
                                local_logits.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(self.head_local_vocab),
                                d,
                                s,
                            )
                        },
                        "lm_head_sharded",
                    )?;
                    if lm_head_mode == LmHeadMode::ShardedGreedyArgmax {
                        // Zero-bandwidth 8-byte/row P2P argmax across all `ep_size` GPUs
                        // (eliminates up to 33.1 MB PCIe vocab gather at B=64!).
                        check_cuda(
                            // SAFETY: live local logits and out_ids owned by this rank on `s`.
                            unsafe {
                                ffi::ds_p2p_sharded_argmax_f32(
                                    count_i32(self.ep_rank),
                                    local_logits.as_ptr(),
                                    self.scratch.out_ids.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(self.head_vocab_offset),
                                    count_i32(self.head_local_vocab),
                                    s,
                                )
                            },
                            "lm_head_p2p_sharded_argmax",
                        )?;
                    } else {
                        check_cuda(
                            // SAFETY: slot 0 is Rank 0's registered `scratch.logits` `[max_batch, VOCAB_SIZE]`.
                            unsafe {
                                ffi::ds_p2p_gather_vocab_f32(
                                    count_i32(self.ep_rank),
                                    0,
                                    local_logits.as_ptr(),
                                    count_i32(b),
                                    count_i32(self.head_vocab_offset),
                                    count_i32(self.head_local_vocab),
                                    count_i32(ds41::VOCAB_SIZE),
                                    s,
                                )
                            },
                            "lm_head_p2p_gather",
                        )?;
                        if self.ep_rank == 0 {
                            if let LmHeadMode::DsparkRejectReuse { k_drafts } = lm_head_mode {
                                if let Some(ref dsp) = self.dspark {
                                    check_cuda(
                                        #[expect(
                                            clippy::multiple_unsafe_ops_per_block,
                                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                                        )]
                                        // SAFETY: Rank 0's gathered `scratch.logits` holds full `[b, VOCAB_SIZE]` (`b == k_drafts + 1`).
                                        unsafe {
                                            ffi::ds_dspark_reject_sample_reuse_k_f32(
                                                self.scratch.logits.as_ptr(),
                                                dsp.draft_logits.as_ptr(),
                                                dsp.d_out_ids.as_ptr().add(1),
                                                dsp.d_reject_params.as_ptr(),
                                                dsp.d_reject_tokens.as_ptr().cast_mut(),
                                                dsp.d_reject_count.as_ptr().cast_mut(),
                                                count_i32(k_drafts),
                                                count_i32(ds41::VOCAB_SIZE),
                                                s,
                                            )
                                        },
                                        "ds_dspark_reject_sample_reuse_k_fused",
                                    )?;
                                }
                            } else {
                                check_cuda(
                                    // SAFETY: Rank 0's gathered `scratch.logits` holds full `[b, VOCAB_SIZE]`.
                                    unsafe {
                                        ffi::ds_argmax_f32(
                                            self.scratch.logits.as_ptr(),
                                            self.scratch.out_ids.as_ptr().cast_mut(),
                                            count_i32(b),
                                            count_i32(ds41::VOCAB_SIZE),
                                            s,
                                        )
                                    },
                                    "argmax",
                                )?;
                            }
                        }
                    }
                } else if lm_head_mode == LmHeadMode::ProgressiveMxfp8Greedy
                    && b <= PROGRESSIVE_LM_HEAD_MAX_M
                    && let Some(ref prog) = self.progressive_lm_head
                {
                    check_cuda(
                        // SAFETY: all device buffers are owned by `self` and sized for `b <= PROGRESSIVE_LM_HEAD_MAX_M` and `ds41::VOCAB_SIZE x ds41::HIDDEN_SIZE`.
                        unsafe {
                            ffi::ds_progressive_lm_head_select_mxfp8_bf16(
                                self.scratch.h_norm.as_ptr(),
                                head.as_ptr(),
                                prog.w_mxfp8.as_ptr(),
                                prog.w_scale_swizzled.as_ptr(),
                                prog.w_row_meta.as_ptr(),
                                prog.ws_x_norm.as_ptr().cast_mut(),
                                prog.ws_x_err.as_ptr().cast_mut(),
                                prog.ws_floor_key.as_ptr().cast_mut(),
                                prog.ws_coarse_bf16.as_ptr().cast_mut(),
                                prog.ws_cand_ids.as_ptr().cast_mut(),
                                prog.ws_cand_count.as_ptr().cast_mut(),
                                self.scratch.out_ids.as_ptr().cast_mut(),
                                std::ptr::null_mut(),
                                count_i32(b),
                                count_i32(ds41::VOCAB_SIZE),
                                d,
                                count_i32(PROGRESSIVE_LM_HEAD_MAX_CANDS),
                                0.0,
                                0,
                                s,
                            )
                        },
                        "progressive_lm_head_mxfp8",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.h_norm.as_ptr(),
                                head.as_ptr(),
                                self.scratch.logits.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::VOCAB_SIZE),
                                d,
                                s,
                            )
                        },
                        "lm_head",
                    )?;
                    if let LmHeadMode::DsparkRejectReuse { k_drafts } = lm_head_mode {
                        if let Some(ref dsp) = self.dspark {
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                                )]
                                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above (`b == k_drafts + 1`), which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                unsafe {
                                    ffi::ds_dspark_reject_sample_reuse_k_f32(
                                        self.scratch.logits.as_ptr(),
                                        dsp.draft_logits.as_ptr(),
                                        dsp.d_out_ids.as_ptr().add(1),
                                        dsp.d_reject_params.as_ptr(),
                                        dsp.d_reject_tokens.as_ptr().cast_mut(),
                                        dsp.d_reject_count.as_ptr().cast_mut(),
                                        count_i32(k_drafts),
                                        count_i32(ds41::VOCAB_SIZE),
                                        s,
                                    )
                                },
                                "ds_dspark_reject_sample_reuse_k_fused",
                            )?;
                        }
                    } else {
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_argmax_f32(
                                    self.scratch.logits.as_ptr(),
                                    self.scratch.out_ids.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(ds41::VOCAB_SIZE),
                                    s,
                                )
                            },
                            "argmax",
                        )?;
                    }
                }
            }
            if overlap_dspark_seed {
                self.ev_join_ffn.wait_on(stream)?;
            }
        }
        Ok(())
    }

    /// Record the last layer (Layer 39) for intermediate prefill chunks (`!is_final`):
    /// writes ONLY the persistent state needed by later tokens / `DSpark` (`dsp.main_hidden[2]`
    /// and `window_kv[lid]`), skipping dead Layer-39 attention, shared expert, `MoE` (including
    /// Grace-C2C cold experts), `hc_post_ffn`, `final_norm`, `lm_head`, and `argmax`.
    /// 100% bit-identical for all subsequent tokens and final logits!
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn record_last_layer_kv_only(
        &self,
        lid: usize,
        b: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let layer = &self.layers[lid];
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();

        if lid == 0 {
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        self.scratch.d_init_pre.as_ptr().cast(),
                        b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "init_pre_mix_d2d",
            )?;
            if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            self.scratch.d_token_ids.as_ptr(),
                            embed.as_ptr(),
                            h_a,
                            count_i32(b),
                            d,
                            hc,
                            s,
                        )
                    },
                    "embed_expand_hc",
                )?;
            }
        }

        if let Some(ref eng) = layer.engram {
            if self.has_engram_wait() {
                check_cuda(
                    // SAFETY: waits on Rank 0's portable pinned Engram epoch flag.
                    unsafe {
                        ffi::ds_wait_uva_flag_u32(
                            self.engram_ready_ptr(eng.layer_hash_idx),
                            self.engram_expected_ptr(),
                            s,
                        )
                    },
                    "engram_wait_uva_flag",
                )?;
            }
            check_cuda(
                // SAFETY: reads Rank 0's portable pinned Engram embeddings.
                unsafe {
                    if b == 1 {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.engram_emb_ptr(eng.layer_hash_idx),
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale.as_ptr(),
                            self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(eng.wkv.n),
                            count_i32(eng.wkv.k),
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.engram_emb_ptr(eng.layer_hash_idx),
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale_swizzled.as_ptr(),
                            self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(eng.wkv.n),
                            count_i32(eng.wkv.k),
                            s,
                        )
                    }
                },
                "engram_wkv",
            )?;
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_engram_gate_bf16(
                        h_a,
                        self.scratch.engram_kv_proj.as_ptr(),
                        eng.q_weight.as_ptr(),
                        eng.k_weight.as_ptr(),
                        count_i32(b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "engram_gate",
            )?;
        }

        if let Some(ref dsp) = self.dspark
            && (37..=39).contains(&lid)
        {
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_extract_hc_mean_bf16(
                        h_a,
                        dsp.main_hidden.as_ptr().cast_mut(),
                        count_i32(lid - 37),
                        3,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "dspark_extract_hc_mean",
            )?;
        }

        let attn_norm_prefused = lid > 0 && layer.engram.is_none();
        let last_wq_a_kv_nv = layer.wq_a_kv.nvfp4_for_m(b);
        if !attn_norm_prefused {
            let err = if last_wq_a_kv_nv.is_some() {
                // SAFETY: live device buffers sized for `b` on stream `s`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                }
            } else {
                // SAFETY: live device buffers sized for `b` on stream `s`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                }
            };
            check_cuda(err, "hc_pre_attn_norm")?;
        }

        let win_layer_off = lid * self.scratch.max_batch * WINDOW_RING_CAP * super::WIN_KV_BYTES;
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = if layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };
        let last_wq_err = if let Some(nv) = last_wq_a_kv_nv {
            // SAFETY: live device buffers sized for `b` on stream `s`.
            unsafe {
                ffi::ds_cublaslt_wht16_nvfp4_gemm_bf16(
                    self.scratch.h_norm.as_ptr(),
                    nv.weight.as_ptr(),
                    nv.scale_swizzled.as_ptr(),
                    self.scratch.qr.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(layer.wq_a_kv.n),
                    count_i32(layer.wq_a_kv.k),
                    nv.alpha,
                    s,
                )
            }
        } else if b == 1 {
            // SAFETY: live device buffers sized for `b = 1` on stream `s`.
            unsafe {
                ffi::ds_fp8_wqa_160t_bf16(
                    self.scratch.h_norm.as_ptr(),
                    layer.wq_a_kv.weight.as_ptr(),
                    layer.wq_a_kv.scale.as_ptr(),
                    self.scratch.qr.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(layer.wq_a_kv.n),
                    count_i32(layer.wq_a_kv.k),
                    s,
                )
            }
        } else {
            // SAFETY: live device buffers sized for `b` on stream `s`.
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
            }
        };
        check_cuda(last_wq_err, "wq_a_kv_last_prefill")?;
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                    self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                    qr_kv_stride,
                    layer.kv_norm.as_ptr(),
                    rope_ptr,
                    self.scratch.d_pos_ids.as_ptr(),
                    self.scratch.d_seq_slots.as_ptr(),
                    self.scratch
                        .window_kv
                        .as_ptr()
                        .cast_mut()
                        .add(win_layer_off),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(b),
                    count_i32(ds41::HEAD_DIM),
                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "kv_norm_rope_scatter_last_prefill",
        )?;
        Ok(())
    }

    /// Record a complete intermediate-prefill step (layers 0..N-2 full, layer N-1 KV-only;
    /// skips `final_norm` + LM head + argmax).
    pub(super) fn record_real_prefill_step(&self, b: usize, stream: &CudaStream) -> Result<()> {
        let n_layers = self.layers.len();
        for lid in 0..n_layers {
            if lid + 1 == n_layers {
                if self.layers[lid].compressor.is_none() {
                    self.record_last_layer_kv_only(lid, b, stream)?;
                } else {
                    self.record_layer_pre_moe(lid, b, true, stream)?;
                }
            } else {
                self.record_layer_pre_moe(lid, b, true, stream)?;
                self.record_layer_post_moe(lid, b, true, stream)?;
            }
        }
        Ok(())
    }

    /// Commit any Phase-1 background H2D expert copies whose per-swap `CudaEvent` has completed.
    /// Uses 1-launch Compute-Engine `ds_patch_expert_tables` over ATS UVA: ZERO H2D Copy-Engine blocking,
    /// ZERO pageable-memory stalls, 100% race-free 2-bank ping-pong!
    pub(super) fn commit_completed_hot_swaps(&mut self) -> Result<()> {
        if self.is_probe_mode || self.pending_swaps.is_empty() {
            return Ok(());
        }
        let n_layers = self.layers.len();
        let bank = self.commit_stage_bank;
        let mut mask_dirty = [false; ds41::NUM_HIDDEN_LAYERS];
        let mut committed = 0usize;

        while let Some(&(_, _, _, ev_idx)) = self.pending_swaps.front() {
            if committed >= 32 || !self.swap_events[ev_idx].is_complete()? {
                break;
            }
            let (lid, e_cold, hbm_slot, _) = self
                .pending_swaps
                .pop_front()
                .expect("`pending_swaps` checked non-empty above");
            let exp_layout = self.expert_layout;
            let layer = &mut self.layers[lid];
            let Some(hbm_slab) = layer.hbm_expert_slab.as_ref() else {
                continue;
            };
            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
            let hbm_base_ro = unsafe { hbm_slab.as_ptr().add(hbm_slot * exp_layout.stride) };
            let ptr_hbm = ffi::DsMxfp4ExpertPtrs {
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1: unsafe { hbm_base_ro.add(exp_layout.w1_off) },
                // SAFETY: the slab base plus this fixed expert byte offset stays inside the slab allocated for `exp_layout.stride` bytes per expert.
                w1_scale: unsafe { hbm_base_ro.add(exp_layout.w1_sc_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2: unsafe { hbm_base_ro.add(exp_layout.w2_off) },
                // SAFETY: the slab base plus this fixed expert byte offset stays inside the slab allocated for `exp_layout.stride` bytes per expert.
                w2_scale: unsafe { hbm_base_ro.add(exp_layout.w2_sc_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3: unsafe { hbm_base_ro.add(exp_layout.w3_off) },
                // SAFETY: the slab base plus this fixed expert byte offset stays inside the slab allocated for `exp_layout.stride` bytes per expert.
                w3_scale: unsafe { hbm_base_ro.add(exp_layout.w3_sc_off) },
                is_hbm: 1,
            };
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the patch lands in one stagere slot through the slab offset it computes"
            )]
            // SAFETY: the staging slot was sized for this batch and layer count and the current index stays below it, so the write lands inside the stagere.
            unsafe {
                self.commit_ptr_stage[bank]
                    .as_mut_ptr()
                    .add(committed)
                    .write(ffi::DsExpertPtrPatch {
                        dst: layer.expert_ptr_table.as_mut_ptr().add(e_cold),
                        val: ptr_hbm,
                    });
            }
            layer.hbm_ids[hbm_slot] = e_cold;
            layer.hbm_slot_of[e_cold] = dim_i16(hbm_slot);
            layer.hbm_mask_host[e_cold >> 6] |= 1u64 << (e_cold & 63);
            if lid < mask_dirty.len() {
                mask_dirty[lid] = true;
            }
            committed += 1;
        }

        if committed > 0 {
            let mut n_mask = 0usize;
            let mask_stage_ptr = self.commit_mask_stage[bank].as_mut_ptr();
            for lid in 0..n_layers.min(mask_dirty.len()) {
                if mask_dirty[lid] {
                    let layer = &self.layers[lid];
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the patch lands in one stagere slot through the slab offset it computes"
                    )]
                    // SAFETY: the staging slot was sized for this batch and layer count and the current index stays below it, so the write lands inside the stagere.
                    unsafe {
                        mask_stage_ptr.add(n_mask).write(ffi::DsMaskPatch {
                            dst: layer.expert_hbm_mask.as_ptr().cast_mut(),
                            bits: layer.hbm_mask_host,
                        });
                    }
                    n_mask += 1;
                }
            }
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_patch_expert_tables(
                        self.commit_ptr_stage[bank].as_ptr(),
                        count_i32(committed),
                        self.commit_mask_stage[bank].as_ptr(),
                        count_i32(n_mask),
                        self.stream.raw(),
                    )
                },
                "async_swap_commit_patch",
            )?;
            self.commit_stage_bank ^= 1;
        }
        Ok(())
    }
}
