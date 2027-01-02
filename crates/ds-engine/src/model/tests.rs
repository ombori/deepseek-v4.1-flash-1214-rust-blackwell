use super::*;

use crate::nums::{count_i32, token_u32};

#[test]
fn sample_batch_logits_keeps_per_request_temperature_and_top_p() {
    // 3 sequences in one batch sharing identical logits where token 2 is highest (1.0)
    // and tokens 0, 1, 3 are close behind (0.95).
    // Seq 0: greedy (temp=0.0) -> must ALWAYS pick token 2 even with stochastic batchmates.
    // Seq 1: narrow nucleus (temp=1.0, top_p=0.01) -> must ALWAYS pick token 2.
    // Seq 2: full stochastic (temp=1.0, top_p=1.0) -> must sample non-argmax tokens across draws.
    let vocab = 4usize;
    let row = [0.95f32, 0.95, 1.0, 0.95];
    let mut logits = Vec::with_capacity(3 * vocab);
    for _ in 0..3 {
        logits.extend_from_slice(&row);
    }
    let temps = [0.0f32, 1.0, 1.0];
    let top_ps = [1.0f32, 0.01, 1.0];

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut seq2_saw_non_argmax = false;
    for _ in 0..64 {
        let toks = sample_batch_logits(&logits, vocab, &temps, &top_ps, &mut rng).unwrap();
        assert_eq!(
            toks[0], 2,
            "greedy sequence must not inherit batchmate temperature"
        );
        assert_eq!(
            toks[1], 2,
            "top_p=0.01 must stay on highest-probability token"
        );
        if toks[2] != 2 {
            seq2_saw_non_argmax = true;
        }
    }
    assert!(
        seq2_saw_non_argmax,
        "stochastic sequence with temp=1.0, top_p=1.0 should sample beyond argmax"
    );
}

#[test]
fn sample_top_p_honors_small_and_full_nucleus_boundaries() {
    // 1. With 256 equal logits (p = 1/256 ≈ 0.0039), top_p = 0.001 must keep only 1 token.
    let equal_256 = vec![0.0f32; 256];
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    for _ in 0..64 {
        let tok = sample_top_p(&equal_256, 1.0, 0.001, &mut rng).unwrap();
        assert_eq!(
            tok, 0,
            "top_p=0.001 over 256 equal logits must keep only token 0"
        );
    }

    // 2. With 512 equal logits, top_p = 1.0 must sample across the full distribution (>= 256 included).
    let equal_512 = vec![0.0f32; 512];
    let mut saw_upper_half = false;
    let mut saw_lower_half = false;
    for _ in 0..128 {
        let tok = sample_top_p(&equal_512, 1.0, 1.0, &mut rng).unwrap();
        if tok >= 256 {
            saw_upper_half = true;
        } else {
            saw_lower_half = true;
        }
    }
    assert!(
        saw_lower_half && saw_upper_half,
        "top_p=1.0 over 512 equal logits must not truncate at 256 candidates"
    );
}

#[test]
fn sample_batch_logits_rejects_all_non_finite_rows() {
    let mut rng = 0x1234u64;
    let all_nan = [f32::NAN; 4];
    assert!(sample_batch_logits(&all_nan, 4, &[0.0], &[1.0], &mut rng).is_err());
    assert!(sample_batch_logits(&all_nan, 4, &[1.0], &[0.9], &mut rng).is_err());
    let all_neg_inf = [f32::NEG_INFINITY; 4];
    assert!(sample_batch_logits(&all_neg_inf, 4, &[0.0], &[1.0], &mut rng).is_err());
    assert!(sample_batch_logits(&all_neg_inf, 4, &[1.0], &[1.0], &mut rng).is_err());
}

#[test]
fn seq_slot_reuse_write_before_read_invariants_hold_from_pos_zero() {
    // Mirrors the exact index formulas in ds_norm_rope.cu across two back-to-back sequences
    // reusing the same seq_slot (no buffer zeroing between sequences):
    // - window_kv: writes pos % 128, reads (pos - t) % 128 for t <= pos
    // - comp_kv_state (ratio=2): writes pos & 1; at odd pos reads slot 0
    // - compress_kv/index_k: writes pos / ratio when (pos + 1) % ratio == 0,
    //   reads 0..min((pos + 1) / ratio, max_comp_len)
    const WIN: usize = ds41::SLIDING_WINDOW;
    const MAX_COMP: usize = 4096;

    // Generation tags written by sequence 1 (tag=1) then reused by sequence 2 (tag=2).
    let mut win_tag = [0u8; WIN];
    let mut comp_state_tag = [0u8; 2];
    let mut comp_kv_r2_tag = vec![0u8; MAX_COMP];
    let mut comp_kv_r1_tag = vec![0u8; MAX_COMP];

    for (seq_tag, seq_len) in [(1u8, 300usize), (2u8, 260usize)] {
        for pos in 0..seq_len {
            // 1. Sliding window write-then-read
            win_tag[pos % WIN] = seq_tag;
            for t in 0..WIN {
                if t <= pos {
                    let ring_slot = (pos - t) % WIN;
                    assert_eq!(
                        win_tag[ring_slot], seq_tag,
                        "stale window_kv read at seq={seq_tag} pos={pos} t={t}"
                    );
                }
            }

            // 2. Compressor ratio=2 pair state + compressed KV write-then-read
            let pair_slot = pos & 1;
            comp_state_tag[pair_slot] = seq_tag;
            if pair_slot == 1 {
                assert_eq!(
                    comp_state_tag[0], seq_tag,
                    "stale comp_kv_state[0] read at seq={seq_tag} pos={pos}"
                );
            }
            if (pos + 1) % 2 == 0 {
                let comp_slot = pos / 2;
                if comp_slot < MAX_COMP {
                    comp_kv_r2_tag[comp_slot] = seq_tag;
                }
            }
            let comp_len_r2 = pos.div_ceil(2).min(MAX_COMP);
            for (c, tag) in comp_kv_r2_tag.iter().enumerate().take(comp_len_r2) {
                assert_eq!(
                    *tag, seq_tag,
                    "stale compress_kv(ratio=2) read at seq={seq_tag} pos={pos} c={c}"
                );
            }

            // 3. Compressor ratio=1 compressed KV write-then-read
            if pos < MAX_COMP {
                comp_kv_r1_tag[pos] = seq_tag;
            }
            let comp_len_r1 = (pos + 1).min(MAX_COMP);
            for (c, tag) in comp_kv_r1_tag.iter().enumerate().take(comp_len_r1) {
                assert_eq!(
                    *tag, seq_tag,
                    "stale compress_kv(ratio=1) read at seq={seq_tag} pos={pos} c={c}"
                );
            }
        }
    }
}

#[test]
fn runner_bounds_reject_invalid_n_tokens_seq_slot_and_pos_before_cuda() {
    // Boundary: n_tokens == 64 allowed when max_batch == 64; 0 and 65 rejected.
    let tids64 = vec![1u32; MAX_RUNNER_TOKENS];
    let pos64 = vec![0i32; MAX_RUNNER_TOKENS];
    let slots64: Vec<i32> = (0..count_i32(MAX_RUNNER_TOKENS)).collect();
    let hist64 = vec![[2i64; 3]; MAX_RUNNER_TOKENS];
    let temps64 = vec![0.0f32; MAX_RUNNER_TOKENS];
    let top_ps64 = vec![1.0f32; MAX_RUNNER_TOKENS];
    validate_forward_real_step_inputs(
        &tids64,
        &pos64,
        &slots64,
        &hist64,
        &temps64,
        &top_ps64,
        MAX_RUNNER_TOKENS,
        GB300_ACTUAL_MAX_CONTEXT_TOKENS,
    )
    .expect("n_tokens=64 with max_batch=64 must pass");
    validate_forward_step_inputs(
        &tids64,
        &pos64,
        MAX_RUNNER_TOKENS,
        GB300_ACTUAL_MAX_CONTEXT_TOKENS,
    )
    .expect("forward_step n_tokens=64 must pass");

    // n_tokens == 0 rejected
    assert!(
        validate_forward_real_step_inputs(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            8,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );
    assert!(validate_forward_step_inputs(&[], &[], 8, GB300_ACTUAL_MAX_CONTEXT_TOKENS).is_err());

    // n_tokens == 65 rejected even if max_batch >= 65
    let tids65 = vec![1u32; MAX_RUNNER_TOKENS + 1];
    let pos65 = vec![0i32; MAX_RUNNER_TOKENS + 1];
    let slots65: Vec<i32> = (0..=count_i32(MAX_RUNNER_TOKENS)).collect();
    let hist65 = vec![[2i64; 3]; MAX_RUNNER_TOKENS + 1];
    let temps65 = vec![0.0f32; MAX_RUNNER_TOKENS + 1];
    let top_ps65 = vec![1.0f32; MAX_RUNNER_TOKENS + 1];
    let err65 = validate_forward_real_step_inputs(
        &tids65,
        &pos65,
        &slots65,
        &hist65,
        &temps65,
        &top_ps65,
        128,
        GB300_ACTUAL_MAX_CONTEXT_TOKENS,
    )
    .unwrap_err();
    assert!(err65.to_string().contains("64"));
    assert!(
        validate_forward_step_inputs(&tids65, &pos65, 128, GB300_ACTUAL_MAX_CONTEXT_TOKENS)
            .is_err()
    );

    // n_tokens > max_batch rejected
    assert!(
        validate_forward_real_step_inputs(
            &[1, 2, 3],
            &[0, 0, 0],
            &[0, 1, 0],
            &[[2; 3]; 3],
            &[0.0; 3],
            &[1.0; 3],
            2,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );

    // seq_slot < 0 or seq_slot >= max_batch rejected
    assert!(
        validate_forward_real_step_inputs(
            &[1],
            &[0],
            &[-1],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );
    assert!(
        validate_forward_real_step_inputs(
            &[1],
            &[0],
            &[4],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );
}

#[test]
fn runner_bounds_reject_invalid_pos_before_cuda() {
    // Forward rows must carry a position inside the native context, checked before any CUDA call.
    // pos boundaries: 1_048_575 ok, 1_048_576 and -1 rejected
    validate_forward_real_step_inputs(
        &[1],
        &[count_i32(GB300_ACTUAL_MAX_CONTEXT_TOKENS - 1)],
        &[0],
        &[[2; 3]],
        &[0.0],
        &[1.0],
        4,
        GB300_ACTUAL_MAX_CONTEXT_TOKENS,
    )
    .expect("pos=1_048_575 must pass");
    assert!(
        validate_forward_real_step_inputs(
            &[1],
            &[count_i32(GB300_ACTUAL_MAX_CONTEXT_TOKENS)],
            &[0],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );
    assert!(
        validate_forward_real_step_inputs(
            &[1],
            &[-1],
            &[0],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );

    // token_id >= VOCAB_SIZE (including u32::MAX sentinel) rejected before CUDA
    for bad_tok in [token_u32(ds41::VOCAB_SIZE), u32::MAX] {
        assert!(
            validate_forward_step_inputs(&[bad_tok], &[0], 4, GB300_ACTUAL_MAX_CONTEXT_TOKENS,)
                .is_err()
        );
        assert!(
            validate_forward_real_step_inputs(
                &[bad_tok],
                &[0],
                &[0],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );
    }
}

#[test]
fn prefill_dspark_seed_window_skips_early_chunks_and_covers_tail_ring() {
    // Short prompt (<= WINDOW_RING_CAP + 1 tokens): every chunk must seed DSpark.
    assert!(prefill_chunk_needs_dspark_seed(0, 16, 64, None));
    assert!(prefill_chunk_needs_dspark_seed(
        0,
        16,
        WINDOW_RING_CAP,
        Some(WINDOW_RING_CAP - 1)
    ));

    // Long 16,000-token prompt with default snapshot target = plen - 1 = 15,999:
    // tail ring covers [plen - (WINDOW_RING_CAP + 1) .. plen) = [15,807 .. 16,000) for WINDOW_RING_CAP = 192.
    let plen = 16_000;
    let target = Some(plen - 1);
    let tail_start = plen - (WINDOW_RING_CAP + 1); // 15_807
    let pre_chunk = (tail_start / 16) * 16; // 15_792
    assert!(!prefill_chunk_needs_dspark_seed(0, 16, plen, target));
    assert!(!prefill_chunk_needs_dspark_seed(8_000, 16, plen, target));
    assert!(!prefill_chunk_needs_dspark_seed(
        pre_chunk - 16,
        16,
        plen,
        target
    )); // ends <= tail_start
    assert!(prefill_chunk_needs_dspark_seed(pre_chunk, 16, plen, target)); // ends > tail_start
    assert!(prefill_chunk_needs_dspark_seed(15_984, 16, plen, target)); // final chunk

    // Explicit earlier shared-prefix snapshot target at 4,096:
    // seeds [4,096 - WINDOW_RING_CAP .. 4,096) in addition to final tail.
    let t_start = 4_096 - WINDOW_RING_CAP; // 3_904
    assert!(!prefill_chunk_needs_dspark_seed(
        t_start - 16,
        16,
        plen,
        Some(4_096)
    ));
    assert!(prefill_chunk_needs_dspark_seed(
        t_start,
        16,
        plen,
        Some(4_096)
    ));
    assert!(prefill_chunk_needs_dspark_seed(
        4_080,
        16,
        plen,
        Some(4_096)
    ));
    assert!(!prefill_chunk_needs_dspark_seed(
        4_096,
        16,
        plen,
        Some(4_096)
    ));

    // WindowBlock capture predicate: skips unseeded early blocks, enables seeded tail blocks.
    assert!(!prefill_block_has_dspark_seed(128, plen, target, 0, false));
    assert!(!prefill_block_has_dspark_seed(
        15_872, plen, target, 0, false
    )); // starts 15_744 < 15_807
    assert!(prefill_block_has_dspark_seed(
        16_000, plen, target, 0, false
    )); // starts 15_872 >= 15_807
    // Unsynced partial cache hit spanning a block boundary must not capture stale mtp_window_kv.
    assert!(!prefill_block_has_dspark_seed(
        256,
        300,
        Some(299),
        150,
        false
    ));
    assert!(prefill_block_has_dspark_seed(
        256,
        300,
        Some(299),
        150,
        true
    ));
}

#[test]
fn prefill_window_block_and_dspark_seed_planning() {
    // Full 512-token chunk starting at 0 captures blocks 0, 1, 2, 3 when prompt_len > 512.
    assert_eq!(
        prefill_completed_window_blocks(0, 0, 512, 1000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
        vec![0, 1, 2, 3]
    );
    // When end_pos == prompt_len (512), block 3 ends AT prompt_len so only 0, 1, 2 are captured
    // (matching `new_pos < plen` in capture_prefill_window_block).
    assert_eq!(
        prefill_completed_window_blocks(0, 0, 512, 512, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
        vec![0, 1, 2]
    );
    // Partial-prefix restore at even pos 15642 (existing_blocks = 122), chunk k = 256 -> [15642..15898).
    // Block 122 covers [15616..15744) (starts only 26 tokens before start_pos <= 128!) and 123 covers [15744..15872).
    assert_eq!(
        prefill_completed_window_blocks(122, 15642, 256, 16000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
        vec![122, 123]
    );
    // Past MAX_PREFIX_WIN_BLOCKS_PER_SNAP (1024 blocks = 131,072 tokens), no more WindowBlocks captured.
    assert_eq!(
        prefill_completed_window_blocks(
            MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
            MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK,
            512,
            MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK + 8192,
            MAX_PREFIX_WIN_BLOCKS_PER_SNAP
        ),
        Vec::<usize>::new()
    );

    // DSpark seed is skipped in the middle of a 64k prompt past 32k without pending blocks,
    // enabled when capturing blocks, approaching target, or within last WINDOW_RING_CAP (192) tokens.
    assert!(!prefill_needs_dspark_seed(
        40000,
        512,
        63189,
        Some(63188),
        false,
        false
    ));
    assert!(prefill_needs_dspark_seed(
        0,
        512,
        63189,
        Some(63188),
        false,
        true
    ));
    assert!(prefill_needs_dspark_seed(
        62528,
        512,
        63189,
        Some(63188),
        false,
        false
    ));
    assert!(prefill_needs_dspark_seed(
        15000,
        512,
        63189,
        Some(15600),
        false,
        false
    ));
    assert!(prefill_needs_dspark_seed(
        62677, 512, 63189, None, true, false
    ));
}

#[test]
fn prefill_m8192_ring_aliases_and_strip_decomposition_invariants() {
    assert_eq!(PREFILL_MAX_M, 8192);
    assert_eq!(PREFILL_ATTN_STRIP_M, 2048);
    assert_eq!(PREFILL_DSPARK_TAIL_M, 512);
    assert_eq!(EXP_STRIDE, 18_800_640);
    // Rolling ring must hold prior SLIDING_WINDOW (128) + PREFILL_ATTN_STRIP_M (2048) with zero
    // wraparound within any strip, and be an exact multiple of 128 (WindowBlock).
    // `ds_prefill_window_kv_{prepare,commit}_mxfp8` copies row-by-row with `% src_ring_cap` /
    // `% dst_ring_cap`, so `PREFILL_WIN_RING` does not need to be a multiple of `WINDOW_RING_CAP`.
    const { assert!(PREFILL_WIN_RING >= ds41::SLIDING_WINDOW + PREFILL_ATTN_STRIP_M) };
    assert_eq!(PREFILL_WIN_RING, 8448);
    assert_eq!(PREFILL_WIN_RING % PREFIX_WIN_BLOCK, 0);
    assert_eq!(MAX_WIN_BOUNCE_SLOTS, 64);
    assert_eq!(MAX_MTP_BOUNCE_SLOTS, 4);

    // Non-overlapping alias checks:
    // 1) h_hc holds moe_a_f16 + moe_act_f16 during routed MoE
    let hc_elems = PREFILL_MAX_M * ds41::HC_MULT * ds41::HIDDEN_SIZE;
    let moe_alias_elems = PREFILL_MAX_M * ds41::HIDDEN_SIZE
        + PREFILL_MAX_M * ds41::NUM_EXPERTS_PER_TOK * ds41::MOE_INTERMEDIATE_SIZE;
    assert!(moe_alias_elems <= hc_elems);
    // 2) cand_blocks (L20..L36) holds dspark_main_hidden (L37..L39)
    let cand_bytes = PREFILL_MAX_M * ds41::CANDIDATE_TOPK_BLOCKS * std::mem::size_of::<i32>();
    let dspark_bytes = PREFILL_DSPARK_TAIL_M * 3 * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>();
    assert!(dspark_bytes <= cand_bytes);
    // 3) cuBLASLt M=8192 activation & swizzled scale factor buffer bounds
    let max_act_fp8 = PREFILL_ATTN_STRIP_M * (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM);
    assert!(max_act_fp8 <= 8192 * 32768);
    let max_act_fp8_aux = PREFILL_ATTN_STRIP_M * ds41::HIDDEN_SIZE;
    assert!(max_act_fp8_aux <= 8192 * 8192);
    let pad_m = PREFILL_ATTN_STRIP_M.div_ceil(128) * 128;
    let wo_a_group_k_blks = (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) / 32;
    let wo_a_pad_k = wo_a_group_k_blks.div_ceil(4) * 4;
    assert!(ds41::O_GROUPS * pad_m * wo_a_pad_k <= 16 * 1024 * 1024);
    let engram_k_blks = (ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM) / 32;
    let engram_pad_k = engram_k_blks.div_ceil(4) * 4;
    assert!(pad_m * engram_pad_k <= 16 * 1024 * 1024);
    let engram_out_elems = PREFILL_ATTN_STRIP_M * (ds41::HC_MULT + 1) * ds41::HIDDEN_SIZE;
    let q_out_elems = PREFILL_ATTN_STRIP_M * ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
    assert!(engram_out_elems <= q_out_elems);

    // 8192-token chunk captures 64 consecutive 128-token WindowBlocks cleanly, and per-strip
    // rolling capture partitions all 64 blocks with every block captured exactly once!
    let blocks = prefill_completed_window_blocks(0, 0, 8192, 16000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP);
    assert_eq!(blocks, (0..64).collect::<Vec<_>>());
    let mut captured = Vec::new();
    let mut so = 0usize;
    while so < 8192 {
        let sub = prefill_strip_pow2(8192 - so, PREFILL_ATTN_STRIP_M);
        let strip_start = so;
        let strip_end = so + sub;
        for &b_idx in &blocks {
            let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
            if b_end > strip_start && b_end <= strip_end {
                captured.push(b_idx);
            }
        }
        so += sub;
    }
    assert_eq!(captured, blocks);

    // Strip decomposition of arbitrary multiple-of-64 chunks only yields power-of-2 strips <= PREFILL_ATTN_STRIP_M (2048)!
    for &k in &[
        64usize, 128, 192, 512, 1024, 1408, 1728, 2048, 3456, 3776, 4096, 8192,
    ] {
        let mut so = 0usize;
        while so < k {
            let sub = prefill_strip_pow2(k - so, PREFILL_ATTN_STRIP_M);
            assert!(
                matches!(sub, 64 | 128 | 256 | 512 | 1024 | 2048),
                "unexpected strip {sub} for k={k}"
            );
            so += sub;
        }
        assert_eq!(so, k);
    }
}

#[test]
fn prefill_indexer_compact_stride_and_batch_planning() {
    let score_cap = 16 * 1_048_576; // 64 MiB existing idx_score_scratch
    let cand_cap = 16 * (1_048_576 / 8); // 8 MiB existing cand_block_scores
    // 8k prompt (~16k tokens): full 512-token strip fits in 1 launch across all modes!
    for &(mode, ratio, max_clen) in &[(0, 2, 524_288), (1, 1, 1_048_576), (2, 1, 1_048_576)] {
        let (ss, cs, b) =
            prefill_indexer_compact_plan(16_000, 512, ratio, max_clen, mode, score_cap, cand_cap);
        assert_eq!(b, 512);
        assert!(b * ss <= score_cap);
        if mode == 1 {
            assert!(b * cs <= cand_cap);
        }
    }
    // 32k prompt (~63.2k tokens): L2/8/14 (512), L20 (256 = exact 2 launches), L24..36 (512)!
    let (ss0, _, b0) =
        prefill_indexer_compact_plan(63_200, 512, 2, 524_288, 0, score_cap, cand_cap);
    assert_eq!(b0, 512);
    assert!(b0 * ss0 <= score_cap);
    let (ss1, cs1, b1) =
        prefill_indexer_compact_plan(63_200, 512, 1, 1_048_576, 1, score_cap, cand_cap);
    assert_eq!(b1, 256);
    assert!(b1 * ss1 <= score_cap && b1 * cs1 <= cand_cap);
    let (ss2, _, b2) =
        prefill_indexer_compact_plan(63_200, 512, 1, 1_048_576, 2, score_cap, cand_cap);
    assert_eq!(b2, 512);
    assert_eq!(ss2, 16_384);
    assert!(b2 * ss2 <= score_cap);
    // Full 1M context (1,048,575): scales cleanly down to 16 on L20, 32 on L2/8/14, 512 on L24..36!
    let (ss_1m, cs_1m, b_1m) =
        prefill_indexer_compact_plan(1_048_575, 512, 1, 1_048_576, 1, score_cap, cand_cap);
    assert_eq!(b_1m, 16);
    assert!(b_1m * ss_1m <= score_cap && b_1m * cs_1m <= cand_cap);
    let (_, _, b_1m_c2) =
        prefill_indexer_compact_plan(1_048_575, 512, 1, 1_048_576, 2, score_cap, cand_cap);
    assert_eq!(b_1m_c2, 512);
}

#[test]
fn everystate_conform_engine_protocol_trace() {
    use std::io::Write as _;
    let trace = [
        r#"{"state":{"slotPhase":{"1":"idle","2":"idle","3":"idle"},"chunksLeft":{"1":0,"2":0,"3":0},"hbmFree":3,"wedged":false,"prefillAsyncInFlight":false,"prefillSlot":0,"prefillLayer":0,"stageBankSeq":0,"bankState":{"0":"free","1":"free"},"bankCompSynced":{"0":true,"1":true},"bankOverwrites":[],"hotSwapRace":false,"engramExpected":0,"engramReady":0}}"#,
        r#"{"state":{"slotPhase":{"1":"prefill_short","2":"idle","3":"idle"},"chunksLeft":{"1":1,"2":0,"3":0},"hbmFree":3,"wedged":false,"prefillAsyncInFlight":false,"prefillSlot":0,"prefillLayer":0,"stageBankSeq":0,"bankState":{"0":"free","1":"free"},"bankCompSynced":{"0":true,"1":true},"bankOverwrites":[],"hotSwapRace":false,"engramExpected":0,"engramReady":0}}"#,
    ];
    let tmp = std::env::temp_dir().join("ds_gb300_engine_conform.jsonl");
    let mut f = std::fs::File::create(&tmp).expect("create trace");
    for line in &trace {
        writeln!(f, "{line}").expect("write trace");
    }
    drop(f);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = match std::process::Command::new("everystate")
        .args([
            "conform",
            "-config",
            root.join("specs/Gb300Engine.cfg").to_str().unwrap(),
            "-trace",
            tmp.to_str().unwrap(),
            root.join("specs/Gb300Engine.tla").to_str().unwrap(),
        ])
        .output()
    {
        Ok(out) => out,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let _ = std::fs::remove_file(&tmp);
            eprintln!("skipping: everystate CLI not installed");
            return;
        }
        Err(err) => panic!("run everystate conform: {err}"),
    };
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "Gb300Engine conform failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn yoco_decoder_bounded_replay_plan_invariants() {
    // 1. Non-terminal chunk well before prompt tail skips decoder layers 21..39 completely.
    let p_enc = prefill_yoco_decoder_window(0, 8192, 20_000, false, None, 40);
    assert_eq!(
        p_enc.active_layers, ENC_SWA_LAYERS,
        "non-terminal chunk runs encoder layers 0..=20 only"
    );
    assert_eq!(
        p_enc.dec_k, 0,
        "encoder-only chunk runs zero decoder tokens"
    );

    // 2. Single-chunk or terminal chunk > YOCO_PREFILL_KEEP_TOKENS compacts decoder layers to trailing 144 tokens.
    let p_single = prefill_yoco_decoder_window(0, 4096, 4096, true, None, 40);
    assert_eq!(
        p_single.active_layers, 40,
        "terminal chunk runs all 40 layers"
    );
    assert_eq!(
        p_single.dec_k, YOCO_PREFILL_KEEP_TOKENS,
        "decoder compacts to trailing 144 tokens"
    );
    assert_eq!(
        p_single.dec_off,
        4096 - YOCO_PREFILL_KEEP_TOKENS,
        "decoder starts at k - 144"
    );
    assert!(
        p_single.dec_k >= ds41::SLIDING_WINDOW + 12,
        "decoder window covers 128 SWA + backtracking margin"
    );

    // 3. Short terminal chunk <= YOCO_PREFILL_KEEP_TOKENS runs all k tokens without compaction.
    let p_short = prefill_yoco_decoder_window(0, 96, 96, true, None, 40);
    assert_eq!(p_short.active_layers, 40, "short chunk runs all 40 layers");
    assert_eq!(p_short.dec_off, 0, "short chunk does not compact");
    assert_eq!(p_short.dec_k, 96, "short chunk keeps all tokens");

    // 4. Explicit shared_target preserves full chunk through decoder layers so tail snapshot is exact.
    let p_shared = prefill_yoco_decoder_window(0, 4096, 8192, false, Some(4096), 40);
    assert_eq!(
        p_shared.active_layers, 40,
        "shared_target chunk runs all 40 layers"
    );
    assert_eq!(
        p_shared.dec_off, 0,
        "shared_target chunk keeps full decoder window"
    );
    assert_eq!(p_shared.dec_k, 4096, "shared_target chunk processes full k");
}

#[test]
fn dspark_confidence_varlen_schedule_matches_deepinfer_ref() {
    // 1. Skewed B=4 (total_q=16 -> 12 extra draft slots): easy streams get 5 drafts, hard stream gets 0-1.
    let confs = [
        [0.98, 0.97, 0.96, 0.95, 0.94], // cum: 0.98, 0.95, 0.91, 0.87, 0.82 -> all 5!
        [0.95, 0.95, 0.95, 0.95, 0.95], // cum: 0.95, 0.90, 0.86, 0.81, 0.77 -> all 5!
        [0.80, 0.75, 0.40, 0.30, 0.20], // cum: 0.80, 0.60, 0.24, ... -> 2!
        [0.10, 0.10, 0.10, 0.10, 0.10], // cum: 0.10, ... -> 0!
    ];
    let lens = schedule_dspark_varlen_by_confidence(16, &confs, &[5, 5, 5, 5]);
    assert_eq!(
        lens,
        vec![6, 6, 3, 1],
        "high-confidence streams must receive all 5 drafts while low-confidence gets 0"
    );
    assert_eq!(
        lens.iter().sum::<usize>(),
        16,
        "total verify budget conserved"
    );

    // 2. Equal confidence ties break deterministically by lower flat index (seq 0..nb ascending).
    let tied = [[0.5; 5]; 6];
    let lens_tied = schedule_dspark_varlen_by_confidence(16, &tied, &[5; 6]);
    assert_eq!(
        lens_tied.iter().sum::<usize>(),
        16,
        "B=6 total verify tokens == 16"
    );
    assert_eq!(
        lens_tied,
        vec![3, 3, 3, 3, 2, 2],
        "deterministic tie-break across 6 equal streams"
    );

    // 3. B=8 unlocks dynamic varlen verification inside total_q=16!
    let b8 = [[0.9; 5]; 8];
    let lens_b8 = schedule_dspark_varlen_by_confidence(16, &b8, &[5; 8]);
    assert_eq!(
        lens_b8,
        vec![2; 8],
        "B=8 distributes 8 extra tokens across 8 streams"
    );

    // 4. Per-sequence max_extra cap is strictly respected (e.g. near max_output_tokens).
    let capped = schedule_dspark_varlen_by_confidence(16, &confs, &[1, 5, 5, 5]);
    assert_eq!(capped[0], 2, "seq 0 capped at 1 extra draft");
    assert_eq!(
        capped.iter().sum::<usize>(),
        16,
        "reallocated budget still fills 16"
    );
}

#[test]
fn live_hbm_expert_budget_trims_cold_experts_under_pressure() {
    const GIB: usize = 1024 * 1024 * 1024;
    let reserved = HBM_BACKBONE_DENSE_ESTIMATE_BYTES + HBM_POST_BACKBONE_RESERVE_BYTES;
    // Ample headroom above target + reserve hits full target without over-allocating.
    let ample_free = HBM_HOT_EXPERTS_TARGET * EXP_STRIDE + reserved + 10 * GIB;
    assert_eq!(
        compute_hbm_expert_budget(ample_free),
        HBM_HOT_EXPERTS_TARGET
    );

    // Clean single-GPU GB300 (~248 GiB free after head_weight): fits exact reserve-bounded budget.
    let at_248g = compute_hbm_expert_budget(248 * GIB);
    assert_eq!(
        at_248g,
        ((248 * GIB - reserved) / EXP_STRIDE).min(HBM_HOT_EXPERTS_TARGET)
    );
    assert!(at_248g * EXP_STRIDE + reserved <= 248 * GIB);

    // 10 GiB occupied on Node 1 (~238 GiB free after head_weight): trims cold experts further
    // so DSpark-5 (128/128), M=8192 prefill scratch, and CUDA graphs retain full reserve.
    let under_10g = compute_hbm_expert_budget(238 * GIB);
    assert!(under_10g < at_248g);
    assert!(under_10g < HBM_HOT_EXPERTS_TARGET);
    assert!(under_10g > ds41::NUM_HIDDEN_LAYERS * 256);
    assert!(under_10g * EXP_STRIDE + reserved <= 238 * GIB);

    // Extreme low memory saturates cleanly to 0 without underflow.
    assert_eq!(compute_hbm_expert_budget(0), 0);
    assert_eq!(compute_hbm_expert_budget(reserved), 0);
}

#[test]
fn prefill_group_hbm_capacity_sizing_respects_reserve() {
    let per_slot = PrefillGroupSlot::per_slot_hbm_bytes(PREFILL_MAX_M);
    // ~606.4 MiB per M=8192 slot (includes 20 MiB active topk + 64 MiB GDDR7 cand_blocks).
    assert!(
        per_slot > 580 * 1024 * 1024 && per_slot < 640 * 1024 * 1024,
        "expected ~606.4 MiB per M=8192 slot, got {per_slot} bytes"
    );
    // Below reserve + 2 slots -> 0 (clean G=1 fallback).
    assert_eq!(
        choose_prefill_group_capacity(PREFILL_GROUP_HBM_RESERVE_BYTES + per_slot, per_slot),
        0
    );
    // Reserve + 2 slots -> G=2.
    assert_eq!(
        choose_prefill_group_capacity(PREFILL_GROUP_HBM_RESERVE_BYTES + 2 * per_slot, per_slot),
        2
    );
    // Reserve + 3 slots -> G=3.
    assert_eq!(
        choose_prefill_group_capacity(PREFILL_GROUP_HBM_RESERVE_BYTES + 3 * per_slot, per_slot),
        3
    );
    // Live GB300 headroom (~6.0 GiB free) -> full G=4 while leaving ~4.0 GiB free!
    assert_eq!(
        choose_prefill_group_capacity(6 * 1024 * 1024 * 1024, per_slot),
        MAX_PREFILL_GROUP
    );
}

#[test]
fn prefill_group_planner_long_prompt_contention_and_edge_cases() {
    // 1. Long 518k prompt without decode contention -> G=4 encoder-only chunks (32,768 tok).
    let p_long = plan_prefill_group(0, 518_000, 518_000, 8192, 4, None, 40, false);
    assert_eq!(p_long.len(), 4);
    assert_eq!(p_long.iter().map(|c| c.len).sum::<usize>(), 32_768);
    assert!(
        p_long
            .iter()
            .all(|c| c.yoco.active_layers == ENC_SWA_LAYERS)
    );
    assert!(p_long.iter().all(|c| !c.need_dspark_seed && !c.is_final));

    // 2. Under decode contention -> capped at G=2 (16,384 tok) to bound interactive ITL.
    let p_cont = plan_prefill_group(0, 518_000, 518_000, 8192, 4, None, 40, true);
    assert_eq!(p_cont.len(), 2);
    assert_eq!(p_cont.iter().map(|c| c.len).sum::<usize>(), 16_384);

    // 3. Tail < 64 tokens is NOT mixed into a large-chunk group (stays on warm CUDA-Graph path).
    let p_small_tail = plan_prefill_group(0, 16_400, 16_400, 8192, 4, None, 40, false);
    assert_eq!(p_small_tail.len(), 2);
    assert_eq!(p_small_tail.iter().map(|c| c.len).sum::<usize>(), 16_384);
    assert!(!p_small_tail[1].is_final);

    // 4. Tail >= 64 tokens (16,500 = 8192 + 8192 + 116) with penultimate chunk within 256 of plen:
    //    chunk 1 ends at 16,384 (116 < 256 from plen), so chunk 1 AND chunk 2 would both need
    //    DSpark seed; planner stops at chunk 1 so at most 1 chunk per group seeds DSpark!
    let p_near_tail = plan_prefill_group(0, 16_500, 16_500, 8192, 4, None, 40, false);
    assert_eq!(p_near_tail.len(), 2);
    assert_eq!(p_near_tail.iter().filter(|c| c.need_dspark_seed).count(), 1);

    // 5. Tail >= 256 tokens (16,800 = 8192 + 8192 + 416): chunk 0 & 1 are encoder-only,
    //    only chunk 2 (416 tok) is terminal & seeds DSpark -> full G=3 group!
    let p_final_grp = plan_prefill_group(0, 16_800, 16_800, 8192, 4, None, 40, false);
    assert_eq!(p_final_grp.len(), 3);
    assert_eq!(p_final_grp[0].yoco.active_layers, ENC_SWA_LAYERS);
    assert_eq!(p_final_grp[1].yoco.active_layers, ENC_SWA_LAYERS);
    assert_eq!(p_final_grp[2].yoco.active_layers, 40);
    assert!(p_final_grp[2].is_final && p_final_grp[2].need_dspark_seed);
    assert_eq!(p_final_grp.iter().filter(|c| c.need_dspark_seed).count(), 1);

    // 6. G=1 fallback when max_group==1 or short prompt.
    let p_g1 = plan_prefill_group(0, 518_000, 518_000, 8192, 1, None, 40, false);
    assert_eq!(p_g1.len(), 1);
    let p_short = plan_prefill_group(0, 24, 24, 8192, 4, None, 40, false);
    assert_eq!(p_short.len(), 1);
    assert_eq!(p_short[0].len, 16);
}

#[test]
fn prefill_group_cold_expert_union_coalesces_duplicates() {
    let n_routed = ds41::N_ROUTED_EXPERTS;
    let make_meta = |entries: &[(i32, i32, i32)]| -> Vec<i32> {
        let mut m = vec![0i32; 1 + 3 * n_routed];
        m[0] = i32::try_from(entries.len()).unwrap();
        for (i, &(e, ts, te)) in entries.iter().enumerate() {
            m[1 + i] = e;
            m[1 + n_routed + i] = ts;
            m[1 + 2 * n_routed + i] = te;
        }
        m
    };
    // 4 chunks sharing cold experts 5, 12, 99 plus disjoint cold experts 7, 40.
    let m0 = make_meta(&[(5, 100, 102), (12, 102, 105), (99, 105, 106)]);
    let m1 = make_meta(&[(5, 200, 201), (7, 201, 204), (12, 204, 205), (99, 205, 208)]);
    let m2 = make_meta(&[(12, 300, 302), (40, 302, 303), (99, 303, 304)]);
    let m3 = make_meta(&[(5, 400, 403), (99, 403, 405)]);

    let union = merge_cold_expert_routes(&[&m0, &m1, &m2, &m3], n_routed);
    let ids: Vec<i32> = union.iter().map(|u| u.expert_id).collect();
    // 12 total per-chunk cold expert hits coalesce into just 5 unique DMA transfers!
    assert_eq!(ids, vec![5, 7, 12, 40, 99]);

    // Batch 0 = [5, 7, 12] (first 3 experts), Batch 1 = [40, 99] (last 2 experts).
    let b0 = &union[0..3];
    assert_eq!(batch_chunk_tile_range(b0, 0), Some((100, 105)));
    assert_eq!(batch_chunk_tile_range(b0, 1), Some((200, 205)));
    assert_eq!(batch_chunk_tile_range(b0, 2), Some((300, 302)));
    assert_eq!(batch_chunk_tile_range(b0, 3), Some((400, 403)));

    let b1 = &union[3..5];
    assert_eq!(batch_chunk_tile_range(b1, 0), Some((105, 106)));
    assert_eq!(batch_chunk_tile_range(b1, 1), Some((205, 208)));
    assert_eq!(batch_chunk_tile_range(b1, 2), Some((302, 304)));
    assert_eq!(batch_chunk_tile_range(b1, 3), Some((403, 405)));

    // A batch containing only expert 40 hits chunk 2 and returns None for chunks 0, 1, 3.
    let b_only_40 = &union[3..4];
    assert_eq!(batch_chunk_tile_range(b_only_40, 0), None);
    assert_eq!(batch_chunk_tile_range(b_only_40, 1), None);
    assert_eq!(batch_chunk_tile_range(b_only_40, 2), Some((302, 303)));
    assert_eq!(batch_chunk_tile_range(b_only_40, 3), None);
}

#[test]
fn progressive_lm_head_mxfp8_hbm_gating_and_eligibility() {
    let needed = ProgressiveLmHeadMxfp8::hbm_bytes(ds41::VOCAB_SIZE, ds41::HIDDEN_SIZE);
    // DeepSeek-V4.1 129,280 x 5,120 (MAX_M = 1024): 631.25 MiB FP8 + 19.73 MiB swizzled scales + 1 MiB meta + ~256.5 MiB workspace ~= 908.5 MiB.
    assert!(needed > 900 * 1024 * 1024 && needed < 920 * 1024 * 1024);

    // Must reject whenever free HBM would dip below the 2 GiB safety reserve.
    assert!(!should_alloc_progressive_lm_head(0, needed));
    assert!(!should_alloc_progressive_lm_head(
        PROGRESSIVE_LM_HEAD_HBM_RESERVE_BYTES + needed - 1,
        needed
    ));
    assert!(should_alloc_progressive_lm_head(
        PROGRESSIVE_LM_HEAD_HBM_RESERVE_BYTES + needed,
        needed
    ));
    assert!(!should_alloc_progressive_lm_head(usize::MAX, usize::MAX));

    // Eligibility: greedy + unmasked + 1..=16 ONLY.
    assert!(!is_progressive_lm_head_eligible(0, true, false));
    for b in 1..=PROGRESSIVE_LM_HEAD_MAX_M {
        assert!(is_progressive_lm_head_eligible(b, true, false));
        assert!(!is_progressive_lm_head_eligible(b, false, false));
        assert!(!is_progressive_lm_head_eligible(b, true, true));
        assert!(!is_progressive_lm_head_eligible(b, false, true));
    }
    assert!(!is_progressive_lm_head_eligible(
        PROGRESSIVE_LM_HEAD_MAX_M + 1,
        true,
        false
    ));
}

#[test]
fn wave33a_sharded_lm_head_and_dspark_vram_and_mode_tags() {
    // On ep_size=4, ranks own 32,256 or 32,384 vocab rows (1010 blocks of 128 / 4; avg 32,320).
    let local_vocab_avg = ds41::VOCAB_SIZE / 4; // 32,320
    assert_eq!(local_vocab_avg % 32, 0);
    assert_eq!(ds41::HIDDEN_SIZE % 128, 0);

    let prog_bytes = ProgressiveLmHeadMxfp8::hbm_bytes(local_vocab_avg, ds41::HIDDEN_SIZE);
    // ~230.15 MiB per GPU for certified MXFP8 progressive lm_head shard (MAX_M = 1024).
    assert!(prog_bytes > 225 * 1024 * 1024 && prog_bytes < 235 * 1024 * 1024);

    let mxfp4_bytes = dspark_mxfp4_head_hbm_bytes(local_vocab_avg, ds41::HIDDEN_SIZE);
    // ~78.91 MiB MXFP4 weights + ~4.94 MiB 128x4 swizzled scales = ~83.85 MiB per GPU.
    assert!(mxfp4_bytes > 80 * 1024 * 1024 && mxfp4_bytes < 88 * 1024 * 1024);

    let topk_bytes = DSPARK_MAX_BATCH_TOKENS * DSPARK_MARKOV_TOPK * std::mem::size_of::<u64>();
    assert_eq!(
        topk_bytes,
        DSPARK_MAX_BATCH_STREAMS * crate::dspark_control::DSPARK_MAX_K * 256 * 8
    );

    let markov_saved = (ds41::VOCAB_SIZE - local_vocab_avg)
        * ds41::DSPARK_MARKOV_RANK
        * std::mem::size_of::<u16>();
    // ~47.34 MiB saved per GPU by sharding markov_head.
    assert!(markov_saved > 45 * 1024 * 1024 && markov_saved < 50 * 1024 * 1024);

    // Verify all 6 DP base_mode_tag values (0..=5, incl. 5 = Wave 36B sharded top_p) x ctx_bucket (0..=2) x use_gc_dec (0..=1) are distinct.
    let mut seen = std::collections::HashSet::new();
    for base in 0u8..=5 {
        for ctx in 0u8..=2 {
            for gc in 0u8..=1 {
                let tag = base | (ctx << 3) | (gc << 7);
                assert!(
                    seen.insert(tag),
                    "mode_tag collision for base={base} ctx={ctx} gc={gc}"
                );
            }
        }
    }
    assert_eq!(seen.len(), 36);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "4-layer real-weight prefill_group vs prefill_chunk regression test"
)]
fn gb300_prefill_group_vs_chunk_equivalence() {
    let model_dir =
        std::path::Path::new("/home/tobi/src/deepseek-scratch/models/deepseek-4.1-flash-1214");
    if !model_dir.exists() {
        eprintln!("skipping: {} not found", model_dir.display());
        return;
    }
    let store = SafetensorsStore::open(model_dir, 12).expect("open safetensors");
    let mut runner = Gb300ModelRunner::load_single_layer_probe(&store, 2).expect("load probe");

    // Load Layer 2 (with real compressor + indexer -> writes paged_kv[0] & d_active_topk_idxs)
    // and Layer 3 (no indexer, compress_ratio=2 -> REUSES Layer 2's d_active_topk_idxs!).
    let mut staging = UvaPinnedBuf::<u8>::alloc(12 * EXP_STRIDE).expect("staging");
    let (mut l2, _, _) = load_layer_slabs(
        &store,
        2,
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
        &runner.stream,
        &mut |_| {},
    )
    .expect("load layer 2");
    l2.compressor = Some(CompressorWeights {
        ratio: 2,
        kv_src_idx: 0,
        wkv: load_u16_hbm(
            &store,
            "layers.2.attn.compressor.wkv.weight",
            &runner.stream,
        )
        .expect("wkv"),
        wgate: Some(
            load_u16_hbm(
                &store,
                "layers.2.attn.compressor.wgate.weight",
                &runner.stream,
            )
            .expect("wgate"),
        ),
        norm: load_u16_hbm(
            &store,
            "layers.2.attn.compressor.norm.weight",
            &runner.stream,
        )
        .expect("norm"),
    });
    l2.indexer = Some(IndexerWeights {
        wq_b: load_fp8_hbm(&store, "layers.2.attn.indexer.wq_b", &runner.stream).expect("wq_b"),
        weights_proj: load_u16_hbm(
            &store,
            "layers.2.attn.indexer.weights_proj.weight",
            &runner.stream,
        )
        .expect("wp"),
        wk: Some(
            load_u16_hbm(&store, "layers.2.attn.indexer.wk.weight", &runner.stream).expect("wk"),
        ),
        k_norm: Some(
            load_u16_hbm(
                &store,
                "layers.2.attn.indexer.k_norm.weight",
                &runner.stream,
            )
            .expect("kn"),
        ),
        ratio: 2,
        kv_src_idx: 0,
    });
    let (l3, _, _) = load_layer_slabs(
        &store,
        3,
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
        &runner.stream,
        &mut |_| {},
    )
    .expect("load layer 3");
    assert!(l3.indexer.is_none() && l3.compress_ratio == 2);
    let (mut l8, _, _) = load_layer_slabs(
        &store,
        8,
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
        &runner.stream,
        &mut |_| {},
    )
    .expect("load layer 8");
    l8.compressor = Some(CompressorWeights {
        ratio: 2,
        kv_src_idx: 1,
        wkv: load_u16_hbm(
            &store,
            "layers.8.attn.compressor.wkv.weight",
            &runner.stream,
        )
        .expect("wkv8"),
        wgate: Some(
            load_u16_hbm(
                &store,
                "layers.8.attn.compressor.wgate.weight",
                &runner.stream,
            )
            .expect("wgate8"),
        ),
        norm: load_u16_hbm(
            &store,
            "layers.8.attn.compressor.norm.weight",
            &runner.stream,
        )
        .expect("norm8"),
    });
    l8.indexer = Some(IndexerWeights {
        wq_b: load_fp8_hbm(&store, "layers.8.attn.indexer.wq_b", &runner.stream).expect("wq_b8"),
        weights_proj: load_u16_hbm(
            &store,
            "layers.8.attn.indexer.weights_proj.weight",
            &runner.stream,
        )
        .expect("wp8"),
        wk: Some(
            load_u16_hbm(&store, "layers.8.attn.indexer.wk.weight", &runner.stream).expect("wk8"),
        ),
        k_norm: Some(
            load_u16_hbm(
                &store,
                "layers.8.attn.indexer.k_norm.weight",
                &runner.stream,
            )
            .expect("kn8"),
        ),
        ratio: 2,
        kv_src_idx: 1,
    });
    runner.layers.push(l2);
    runner.layers.push(l3);
    runner.layers.push(l8);

    // Synthetic tiny embedding table [64, 5120] BF16 (0.6 MiB)
    let mut embed_uva = UvaPinnedBuf::<u16>::alloc(64 * ds41::HIDDEN_SIZE).expect("embed");
    for (i, dst) in embed_uva.as_mut_slice().iter_mut().enumerate() {
        let v = f32::from(u16::try_from((i * 13) % 29).unwrap());
        *dst = bf16::from_f32((v - 14.0) * 0.04).to_bits();
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    runner.embed_weight = Some(std::sync::Arc::new(embed_uva));

    // Full paged KV scratch (4 layers, 2 slots, vocab=1024) + PrefillScratch(max_m=1024)
    runner.scratch = ScratchBuffers::alloc(4, 2, 1024).expect("scratch");
    runner
        .scratch
        .window_kv
        .zero_async(&runner.stream)
        .expect("zero win");
    let mut ps = PrefillScratch::alloc(1024, &runner.stream).expect("prefill_scratch");
    while ps.group_slots.len() < 2 {
        ps.group_slots
            .push(PrefillGroupSlot::alloc(1024).expect("group_slot"));
    }
    runner.prefill_scratch = Some(ps);
    runner.stream.sync().expect("sync init");
    assert!(
        runner.max_prefill_group() >= 2,
        "need >=2 group slots, got {}",
        runner.max_prefill_group()
    );

    let tokens: Vec<u32> = (0..1536u32).map(|i| (i * 7 + 3) % 64).collect();
    let mut rng0 = 42u64;
    let mut rng1 = 42u64;

    // Slot 0: sequential G=1 chunks [1024, 512]
    let (_, h0) = runner
        .forward_real_prefill_chunk(
            0,
            0,
            &tokens[..1024],
            Some(&tokens[1024..]),
            [2, 2, 2],
            0.0,
            1.0,
            false,
            1536,
            None,
            None,
            &mut rng0,
        )
        .expect("chunk 0");
    let (_, h1) = runner
        .forward_real_prefill_chunk(
            0,
            1024,
            &tokens[1024..],
            None,
            h0,
            0.0,
            1.0,
            true,
            1536,
            None,
            None,
            &mut rng0,
        )
        .expect("chunk 1");
    let mut h_norm_ref = vec![0u16; 1024 * ds41::HIDDEN_SIZE];
    runner
        .prefill_scratch
        .as_ref()
        .unwrap()
        .h_norm
        .copy_to_host(&mut h_norm_ref, &runner.stream)
        .expect("copy ref");
    runner.stream.sync().expect("sync ref");

    // Slot 1: layer-major G=2 group [1024, 512] (exercises Layer 2 -> Layer 3 non-indexer
    // d_active_topk_idxs reuse across BOTH chunk 0 [0..1024] and chunk 1 [1024..1536]!)
    let (_, hg) = runner
        .forward_real_prefill_group(
            1,
            0,
            &tokens,
            &[1024, 512],
            None,
            [2, 2, 2],
            0.0,
            1.0,
            true,
            1536,
            None,
            None,
            &mut rng1,
        )
        .expect("group");
    let mut h_norm_grp = vec![0u16; 1024 * ds41::HIDDEN_SIZE];
    runner
        .prefill_scratch
        .as_ref()
        .unwrap()
        .h_norm
        .copy_to_host(&mut h_norm_grp, &runner.stream)
        .expect("copy grp");
    runner.stream.sync().expect("sync grp");
    assert_eq!(h1, hg);

    // Compare paged_kv[1] (Layer 8 — AFTER Layer 3 reused Layer 2's d_active_topk_idxs!)
    // Without per-slot d_active_topk_idxs, chunk 0's [0..512] tokens (comp 0..256) are massively
    // corrupted (~95% of bytes differ); with the fix, >99.9% of bytes match bit-for-bit!
    let pkv = &runner.scratch.paged_kv[1];
    let pt = pkv.page_table.as_slice();
    let max_pages = pkv.max_pages();
    let mut c_sl = vec![0u8; pkv.compress_kv_pool.len()];
    pkv.compress_kv_pool
        .copy_to_host(&mut c_sl, &runner.stream)
        .expect("copy compress_kv_pool to host");
    runner.stream.sync().expect("sync compress_kv_pool");
    let mut c0_byte_diffs = 0usize;
    let mut c1_byte_diffs = 0usize;
    for comp in 0..768 {
        let lp = comp >> KV_PAGE_SHIFT;
        let off = comp & KV_PAGE_MASK;
        let p0 = usize::try_from(pt[lp]).unwrap();
        let p1 = usize::try_from(pt[max_pages + lp]).unwrap();
        let c0 = &c_sl[(p0 * KV_PAGE_SIZE + off) * COMP_KV_BYTES
            ..(p0 * KV_PAGE_SIZE + off + 1) * COMP_KV_BYTES];
        let c1 = &c_sl[(p1 * KV_PAGE_SIZE + off) * COMP_KV_BYTES
            ..(p1 * KV_PAGE_SIZE + off + 1) * COMP_KV_BYTES];
        let d = c0.iter().zip(c1).filter(|(a, b)| a != b).count();
        if comp < 512 {
            c0_byte_diffs += d;
        } else {
            c1_byte_diffs += d;
        }
    }
    let c0_total = 512 * COMP_KV_BYTES;
    let c1_total = 256 * COMP_KV_BYTES;
    let max_h_diff = h_norm_ref[..ds41::HIDDEN_SIZE]
        .iter()
        .zip(&h_norm_grp[..ds41::HIDDEN_SIZE])
        .map(|(&a, &b)| (bf16::from_bits(a).to_f32() - bf16::from_bits(b).to_f32()).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "Layer 8 paged_kv[1] byte diffs: chunk0={c0_byte_diffs}/{c0_total} chunk1={c1_byte_diffs}/{c1_total} max_h_diff={max_h_diff}"
    );
    assert!(
        c0_byte_diffs * 50 < c0_total,
        "chunk 0 (non-last!) Layer 8 compress_kv diverged after Layer 3 topk reuse: {c0_byte_diffs}/{c0_total}"
    );
    assert!(
        c1_byte_diffs * 50 < c1_total,
        "chunk 1 (last) Layer 8 compress_kv diverged: {c1_byte_diffs}/{c1_total}"
    );
    assert!(max_h_diff <= 5e-2, "final h_norm diverged: {max_h_diff}");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies both B=1 and B=8 GPU topk isolation invariants across ring wraparound in one test"
)]
fn dspark_partial_acceptance_topk_isolation_gpu() {
    let Ok(dev) = Gb300Device::init() else {
        return;
    };
    let stream = dev.create_stream().expect("stream");
    let win = ds41::SLIDING_WINDOW; // 128
    let ring = WINDOW_RING_CAP; // 192
    let block = ds41::DSPARK_BLOCK_SIZE; // 5
    let row_stride = win + block;

    // 1. Single-stream B=1 invariant: across ring wraparound, for every k_drafts in 1..=5
    //    and every partial acceptance n_accepted in 0..k_drafts, rejected draft ring slots
    //    `((pos + n_accepted + 1)..=(pos + k_drafts)) % ring` have ZERO intersection with
    //    `ds_build_dspark_topk_idxs(next_start_pos = pos + n_accepted)`, and the next step's
    //    committed token at `new_pos = pos + n_accepted + 1` immediately overwrites the first
    //    rejected slot!
    let mut d_start = UvaPinnedBuf::<i32>::alloc(1).expect("d_start");
    let d_topk = DeviceBuf::<i32>::alloc(block * row_stride).expect("d_topk");
    let mut h_topk = vec![0i32; block * row_stride];
    for pos in [1usize, 5, 127, 128, 188, 190, 191, 192, 255, 383, 511, 1024] {
        for k_drafts in 1..=block {
            for n_accepted in 0..k_drafts {
                let next_start_pos = pos + n_accepted;
                let new_pos = pos + n_accepted + 1;
                let rejected_slots: Vec<i32> = ((pos + n_accepted + 1)..=(pos + k_drafts))
                    .map(|p| count_i32(p % ring))
                    .collect();
                assert_eq!(count_i32(new_pos % ring), rejected_slots[0]);

                d_start.as_mut_slice()[0] = count_i32(next_start_pos);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                check_cuda(
                    // SAFETY: live device/UVA buffers sized for `block * (win + block)`.
                    unsafe {
                        ffi::ds_build_dspark_topk_idxs(
                            d_start.as_ptr(),
                            d_topk.as_ptr().cast_mut(),
                            count_i32(win),
                            count_i32(ring),
                            count_i32(block),
                            stream.raw(),
                        )
                    },
                    "ds_build_dspark_topk_idxs",
                )
                .expect("topk kernel");
                d_topk
                    .copy_to_host(&mut h_topk, &stream)
                    .expect("copy topk");
                stream.sync().expect("sync topk");

                for b_tok in 0..block {
                    let row = &h_topk[b_tok * row_stride..(b_tok + 1) * row_stride];
                    for (t, &idx) in row[..win].iter().enumerate() {
                        let expected = if t <= next_start_pos {
                            count_i32((next_start_pos - t) % ring)
                        } else {
                            -1
                        };
                        assert_eq!(idx, expected);
                        assert!(!rejected_slots.contains(&idx));
                    }
                    for j in 0..block {
                        assert_eq!(row[win + j], count_i32(ring + j));
                    }
                }
            }
        }
    }

    // 2. Multi-stream B=8 batched invariant across ring wraparound.
    let nb = 8usize;
    let mut d_batch_start = UvaPinnedBuf::<i32>::alloc(nb).expect("d_batch_start");
    let d_batch_topk = DeviceBuf::<i32>::alloc(nb * block * row_stride).expect("d_batch_topk");
    let mut h_batch_topk = vec![0i32; nb * block * row_stride];
    let stream_cases: [(usize, usize, usize); 8] = [
        (2, 5, 0),
        (127, 5, 1),
        (251, 5, 2),
        (254, 5, 0),
        (255, 5, 3),
        (256, 5, 4),
        (510, 4, 1),
        (1023, 5, 2),
    ];
    for (s_idx, &(pos, _, n_acc)) in stream_cases.iter().enumerate() {
        d_batch_start.as_mut_slice()[s_idx] = count_i32(pos + n_acc);
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    check_cuda(
        // SAFETY: live device/UVA buffers sized for `nb * block * (win + block)`.
        unsafe {
            ffi::ds_build_dspark_topk_idxs_batch(
                d_batch_start.as_ptr(),
                d_batch_topk.as_ptr().cast_mut(),
                count_i32(win),
                count_i32(ring),
                count_i32(block),
                count_i32(nb),
                stream.raw(),
            )
        },
        "ds_build_dspark_topk_idxs_batch",
    )
    .expect("batch topk kernel");
    d_batch_topk
        .copy_to_host(&mut h_batch_topk, &stream)
        .expect("copy batch topk");
    stream.sync().expect("sync batch topk");

    for (s_idx, &(pos, k_drafts, n_acc)) in stream_cases.iter().enumerate() {
        let next_start_pos = pos + n_acc;
        let rejected: Vec<i32> = ((pos + n_acc + 1)..=(pos + k_drafts))
            .map(|p| count_i32(p % ring))
            .collect();
        for j_tok in 0..block {
            let row = &h_batch_topk
                [(s_idx * block + j_tok) * row_stride..(s_idx * block + j_tok + 1) * row_stride];
            for (t, &idx) in row[..win].iter().enumerate() {
                let expected = if t <= next_start_pos {
                    count_i32((next_start_pos - t) % ring)
                } else {
                    -1
                };
                assert_eq!(idx, expected);
                assert!(!rejected.contains(&idx));
            }
            for j in 0..block {
                assert_eq!(row[win + j], count_i32(ring + s_idx * block + j));
            }
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end GPU MXFP8 ring scatter sequence: k=0 priming -> k=5 partial accept -> overwrite"
)]
fn dspark_k0_priming_and_rejected_tail_overwrite_gpu() {
    let Ok(dev) = Gb300Device::init() else {
        return;
    };
    let stream = dev.create_stream().expect("stream");
    let ring = WINDOW_RING_CAP; // 192
    let p0 = ring - 2; // 190 (wraps across ring boundary during verify!)
    let head_dim = ds41::HEAD_DIM;
    let rope_dim = ds41::QK_ROPE_HEAD_DIM;
    let mut d_win = DeviceBuf::<u8>::alloc(ring * WIN_KV_BYTES).expect("d_win");
    d_win.zero_async(&stream).expect("zero d_win");
    let mut d_kv_norm = DeviceBuf::<u16>::alloc(head_dim).expect("d_kv_norm");
    let ones = vec![bf16::from_f32(1.0).to_bits(); head_dim];
    d_kv_norm
        .copy_from_host(&ones, &stream)
        .expect("copy kv_norm");
    let mut d_rope = DeviceBuf::<f32>::alloc(512 * rope_dim).expect("d_rope");
    let mut rope_host = vec![0.0f32; 512 * rope_dim];
    for p in 0..512 {
        for i in 0..(rope_dim / 2) {
            rope_host[p * rope_dim + 2 * i] = 1.0; // cos = 1, sin = 0
        }
    }
    d_rope
        .copy_from_host(&rope_host, &stream)
        .expect("copy rope");

    let mut d_raw = DeviceBuf::<u16>::alloc(6 * head_dim).expect("d_raw");
    let mut d_pos = UvaPinnedBuf::<i32>::alloc(6).expect("d_pos");
    let mut d_slots = UvaPinnedBuf::<i32>::alloc(6).expect("d_slots");
    d_slots.as_mut_slice().fill(0);

    // Step A: k = 0 plain fallback priming at pos = ring - 2.
    let plain_val = vec![bf16::from_f32(1.5).to_bits(); 6 * head_dim];
    d_raw
        .copy_from_host(&plain_val, &stream)
        .expect("copy plain");
    d_pos.as_mut_slice()[0] = count_i32(p0);
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    check_cuda(
        // SAFETY: live device/UVA buffers sized for b=1 scatter into `ring`-slot MXFP8 ring.
        unsafe {
            ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                d_raw.as_ptr(),
                count_i32(head_dim),
                d_kv_norm.as_ptr(),
                d_rope.as_ptr(),
                d_pos.as_ptr(),
                d_slots.as_ptr(),
                d_win.as_ptr().cast_mut(),
                count_i32(ring),
                1,
                count_i32(head_dim),
                count_i32(rope_dim),
                ds41::RMS_NORM_EPS,
                stream.raw(),
            )
        },
        "scatter_plain_k0",
    )
    .expect("scatter k=0");
    stream.sync().expect("sync k=0 before rewriting UVA d_pos");

    // Step B: k = 5 speculative verify at pos = (ring - 1)..=(ring + 4); only first 3 accepted!
    let mut ver_raw = vec![0u16; 6 * head_dim];
    for j in 0..6 {
        let v = if j < 3 { 2.0 + size_f32(j) } else { -7.5 };
        ver_raw[j * head_dim..(j + 1) * head_dim].fill(bf16::from_f32(v).to_bits());
        d_pos.as_mut_slice()[j] = count_i32(p0 + 1 + j);
    }
    d_raw.copy_from_host(&ver_raw, &stream).expect("copy ver");
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    check_cuda(
        // SAFETY: live device/UVA buffers sized for b=6 scatter into `ring`-slot MXFP8 ring.
        unsafe {
            ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                d_raw.as_ptr(),
                count_i32(head_dim),
                d_kv_norm.as_ptr(),
                d_rope.as_ptr(),
                d_pos.as_ptr(),
                d_slots.as_ptr(),
                d_win.as_ptr().cast_mut(),
                count_i32(ring),
                6,
                count_i32(head_dim),
                count_i32(rope_dim),
                ds41::RMS_NORM_EPS,
                stream.raw(),
            )
        },
        "scatter_verify_b6",
    )
    .expect("scatter b=6");

    let mut h_win_after_verify = vec![0u8; ring * WIN_KV_BYTES];
    d_win
        .copy_to_host(&mut h_win_after_verify, &stream)
        .expect("copy win");
    stream.sync().expect("sync win");
    for slot in [ring - 2, ring - 1, 0, 1] {
        let row = &h_win_after_verify[slot * WIN_KV_BYTES..(slot + 1) * WIN_KV_BYTES];
        assert!(
            row.iter().any(|&b| b != 0),
            "committed slot {slot} must be populated"
        );
    }
    let rejected_slot_2_before = h_win_after_verify[2 * WIN_KV_BYTES..3 * WIN_KV_BYTES].to_vec();

    // Step C: Next step at new_pos = ring + 2 immediately overwrites rejected slot 2 ((ring + 2) % ring).
    let next_val = vec![bf16::from_f32(3.25).to_bits(); 6 * head_dim];
    d_raw.copy_from_host(&next_val, &stream).expect("copy next");
    d_pos.as_mut_slice()[0] = count_i32(ring + 2);
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    check_cuda(
        // SAFETY: live device/UVA buffers sized for b=1 scatter into `ring`-slot MXFP8 ring.
        unsafe {
            ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                d_raw.as_ptr(),
                count_i32(head_dim),
                d_kv_norm.as_ptr(),
                d_rope.as_ptr(),
                d_pos.as_ptr(),
                d_slots.as_ptr(),
                d_win.as_ptr().cast_mut(),
                count_i32(ring),
                1,
                count_i32(head_dim),
                count_i32(rope_dim),
                ds41::RMS_NORM_EPS,
                stream.raw(),
            )
        },
        "scatter_overwrite_rejected",
    )
    .expect("scatter overwrite");
    let mut h_win_after_next = vec![0u8; ring * WIN_KV_BYTES];
    d_win
        .copy_to_host(&mut h_win_after_next, &stream)
        .expect("copy win2");
    stream.sync().expect("sync win2");
    assert_ne!(
        &h_win_after_next[2 * WIN_KV_BYTES..3 * WIN_KV_BYTES],
        rejected_slot_2_before.as_slice(),
        "next committed token at pos=ring+2 must immediately overwrite rejected ring slot 2"
    );
}

#[test]
fn expert_layout_sizes_alignment_and_vram_parity() {
    let full = ExpertLayout::full();
    assert_eq!(full, ExpertLayout::new(0, 1), "full() must match new(0, 1)");
    assert_eq!(
        full.local_inter,
        ds41::MOE_INTERMEDIATE_SIZE,
        "full layout must use full MOE_INTERMEDIATE_SIZE (2304)"
    );
    assert_eq!(
        full.stride, EXP_STRIDE,
        "full layout stride must equal EXP_STRIDE"
    );
    assert_eq!(full.stride, 18_800_640, "EXP_STRIDE must be 18,800,640 B");

    for tp_size in [1usize, 2, 4] {
        for tp_rank in 0..tp_size {
            let lay = ExpertLayout::new(tp_rank, tp_size);
            assert_eq!(lay.tp_rank, tp_rank, "tp_rank must round-trip");
            assert_eq!(lay.tp_size, tp_size, "tp_size must round-trip");
            assert_eq!(
                lay.local_inter,
                ds41::MOE_INTERMEDIATE_SIZE / tp_size,
                "local_inter must equal 2304 / tp_size"
            );
            assert_eq!(lay.w1_off, 0, "w1_off must start at 0");
            assert_eq!(
                lay.w1_sc_off,
                lay.w1_off + lay.w1_bytes,
                "w1_sc_off must be contiguous"
            );
            assert_eq!(
                lay.w2_off,
                lay.w1_sc_off + lay.w1_sc_bytes,
                "w2_off must be contiguous"
            );
            assert_eq!(
                lay.w2_sc_off,
                lay.w2_off + lay.w2_bytes,
                "w2_sc_off must be contiguous"
            );
            assert_eq!(
                lay.w3_off,
                lay.w2_sc_off + lay.w2_sc_bytes,
                "w3_off must be contiguous"
            );
            assert_eq!(
                lay.w3_sc_off,
                lay.w3_off + lay.w3_bytes,
                "w3_sc_off must be contiguous"
            );
            assert_eq!(
                lay.stride,
                lay.w3_sc_off + lay.w3_sc_bytes,
                "stride must equal end of w3_sc"
            );
            for off in [
                lay.w1_off,
                lay.w1_sc_off,
                lay.w2_off,
                lay.w2_sc_off,
                lay.w3_off,
                lay.w3_sc_off,
                lay.stride,
            ] {
                assert_eq!(
                    off % 256,
                    0,
                    "offset {off} for tp_size={tp_size} must be 256B aligned"
                );
            }
        }
    }

    let tp2 = ExpertLayout::new(0, 2);
    let tp4 = ExpertLayout::new(0, 4);
    assert_eq!(tp2.local_inter, 1152, "TP=2 local_inter must be 1152");
    assert_eq!(tp2.stride, 9_400_320, "TP=2 stride must be 9,400,320 B");
    assert_eq!(tp4.local_inter, 576, "TP=4 local_inter must be 576");
    assert_eq!(tp4.stride, 4_700_160, "TP=4 stride must be 4,700,160 B");
    assert_eq!(
        384 * tp4.stride,
        192 * tp2.stride,
        "TP=4 (384 local experts) and TP=2xEP=2 (192 local experts) must use identical per-GPU VRAM"
    );
    assert_eq!(
        192 * tp2.stride,
        96 * full.stride,
        "TP=2xEP=2 (192 local experts) and legacy EP=4 (96 local experts) must use identical per-GPU VRAM"
    );
}

#[test]
fn parse_expert_tp_edge_cases() {
    for raw in [None, Some(""), Some("  "), Some("auto"), Some(" AUTO ")] {
        assert_eq!(
            parse_expert_tp(raw, 4),
            2,
            "default {raw:?} at ep_size=4 must select TP=2"
        );
        assert_eq!(
            parse_expert_tp(raw, 8),
            2,
            "default {raw:?} at ep_size=8 must select TP=2"
        );
        assert_eq!(
            parse_expert_tp(raw, 1),
            1,
            "default {raw:?} at ep_size=1 must select 1"
        );
        assert_eq!(
            parse_expert_tp(raw, 2),
            1,
            "default {raw:?} at ep_size=2 must select 1"
        );
        assert_eq!(
            parse_expert_tp(raw, 3),
            1,
            "default {raw:?} at ep_size=3 must select 1"
        );
        assert_eq!(
            parse_expert_tp(raw, 7),
            1,
            "default {raw:?} at ep_size=7 must select 1"
        );
    }

    for raw in [
        Some("0"),
        Some("1"),
        Some("false"),
        Some("FALSE"),
        Some("off"),
        Some("no"),
        Some(" No "),
    ] {
        for ep_size in [1usize, 2, 4, 8] {
            assert_eq!(
                parse_expert_tp(raw, ep_size),
                1,
                "disabled/EP=N SAGE_EXPERT_TP={raw:?} with ep_size={ep_size} must return 1"
            );
        }
    }

    for raw in [Some("true"), Some("TRUE"), Some("on"), Some(" On ")] {
        assert_eq!(
            parse_expert_tp(raw, 4),
            4,
            "auto {raw:?} at ep_size=4 must select TP=4"
        );
        assert_eq!(
            parse_expert_tp(raw, 8),
            4,
            "auto {raw:?} at ep_size=8 must select TP=4"
        );
        assert_eq!(
            parse_expert_tp(raw, 2),
            2,
            "auto {raw:?} at ep_size=2 must select TP=2"
        );
        assert_eq!(
            parse_expert_tp(raw, 6),
            2,
            "auto {raw:?} at ep_size=6 must select TP=2"
        );
        assert_eq!(
            parse_expert_tp(raw, 1),
            1,
            "auto {raw:?} at ep_size=1 must fall back to 1"
        );
        assert_eq!(
            parse_expert_tp(raw, 3),
            1,
            "auto {raw:?} at ep_size=3 must fall back to 1"
        );
        assert_eq!(
            parse_expert_tp(raw, 7),
            1,
            "auto {raw:?} at ep_size=7 must fall back to 1"
        );
    }

    assert_eq!(
        parse_expert_tp(Some("2"), 2),
        2,
        "explicit TP=2 valid at ep_size=2"
    );
    assert_eq!(
        parse_expert_tp(Some("2"), 4),
        2,
        "explicit TP=2 valid at ep_size=4"
    );
    assert_eq!(
        parse_expert_tp(Some("2"), 6),
        2,
        "explicit TP=2 valid at ep_size=6"
    );
    assert_eq!(
        parse_expert_tp(Some("2"), 1),
        1,
        "explicit TP=2 invalid at ep_size=1"
    );
    assert_eq!(
        parse_expert_tp(Some("2"), 3),
        1,
        "explicit TP=2 invalid at ep_size=3"
    );

    assert_eq!(
        parse_expert_tp(Some(" 4 "), 4),
        4,
        "explicit TP=4 valid at ep_size=4"
    );
    assert_eq!(
        parse_expert_tp(Some("4"), 8),
        4,
        "explicit TP=4 valid at ep_size=8"
    );
    assert_eq!(
        parse_expert_tp(Some("4"), 2),
        1,
        "explicit TP=4 invalid at ep_size=2"
    );
    assert_eq!(
        parse_expert_tp(Some("4"), 6),
        1,
        "explicit TP=4 invalid at ep_size=6"
    );
    assert_eq!(
        parse_expert_tp(Some("4"), 1),
        1,
        "explicit TP=4 invalid at ep_size=1"
    );

    for bad in [Some("3"), Some("8"), Some("abc"), Some("-1")] {
        assert_eq!(
            parse_expert_tp(bad, 4),
            1,
            "invalid SAGE_EXPERT_TP={bad:?} must fall back to 1"
        );
    }
}

#[test]
fn wave56a_dp_prob_dspark_1024_streams_saves_vram_over_legacy_256() {
    assert_eq!(DSPARK_MAX_DP_PROB_BATCH_STREAMS, 4096);
    assert_eq!(DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS, 128);
    assert_eq!(DSPARK_DP_CHUNK_MAX_STREAMS, 256);

    // 4-GPU EP=4 vocab shard (max rank = 32,384, avg = 32,320).
    let max_local_vocab = (ds41::VOCAB_SIZE / 128).div_ceil(4) * 128;
    assert_eq!(max_local_vocab, 32_384);

    let k = crate::dspark_control::DSPARK_MAX_DP_BATCH_K;
    assert_eq!(DSPARK_DP_PROB_H_FINAL_MAX_ROWS, 1024 * k);
    let legacy_256_bytes = 256 * k * max_local_vocab * std::mem::size_of::<f32>();
    let new_h_final_bytes =
        DSPARK_DP_PROB_H_FINAL_MAX_ROWS * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>();
    let new_logits_scratch_bytes =
        DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS * k * max_local_vocab * std::mem::size_of::<f32>();
    let new_total_bytes = new_h_final_bytes + new_logits_scratch_bytes;

    assert_eq!(
        new_h_final_bytes, 73_400_320,
        "7,168 * 5120 BF16 = 70.00 MiB (0 extra VRAM at 4096 streams!)"
    );
    assert_eq!(
        new_logits_scratch_bytes, 116_064_256,
        "128 * 7 * 32384 F32 = 110.69 MiB"
    );
    assert_eq!(
        legacy_256_bytes, 232_128_512,
        "legacy 256 * 7 * 32384 F32 = 221.38 MiB"
    );
    assert!(
        legacy_256_bytes - new_total_bytes >= 40 * 1024 * 1024,
        "Wave 57B/60A must still save >= 40 MiB/GPU vs legacy 256-stream while scaling stochastic concurrency 16x (saved {} bytes)",
        legacy_256_bytes - new_total_bytes
    );
    // Single-stream C=1 with max K=11 fits inside both the 128-stream logits scratch and h_final.
    assert!(
        DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS * k >= crate::dspark_control::DSPARK_MAX_K,
        "128 * 7 = 896 rows comfortably holds C=1 K=11"
    );
}

#[test]
fn wave60a_4096_dspark_h_final_slab_zero_extra_vram_and_block_tag_collision_free() {
    // 1. Fixed 7,168-row `dp_prob_draft_h_final` slab (70.00 MiB/GPU, 0 B extra VRAM) fits EVERY
    //    legal Super-Batch `(C, K)` regime up to C = 4,096 (`C * (K + 1) <= 8,192`)!
    assert_eq!(DSPARK_MAX_BATCH_STREAMS, 4096);
    assert_eq!(DSPARK_MAX_DP_PROB_BATCH_STREAMS, 4096);
    assert_eq!(DSPARK_DP_PROB_H_FINAL_MAX_ROWS, 7_168);
    for (c, k, expected_rows) in [
        (512usize, 7usize, 3_584usize),
        (1024, 7, 7_168),
        (1024, 5, 5_120),
        (1365, 5, 6_825),
        (2048, 3, 6_144),
        (2730, 2, 5_460),
        (4096, 1, 4_096),
    ] {
        assert_eq!(c * k, expected_rows);
        assert!(
            c * k <= DSPARK_DP_PROB_H_FINAL_MAX_ROWS,
            "C={c}, K={k} ({} rows) must fit inside fixed 7,168-row h_final slab",
            c * k
        );
    }

    // 2. `dspark_markov_topk_pairs` stays bounded to 1,024 rows (2.0 MiB/GPU, 1 lm_head chunk),
    //    NEVER scaling with `DSPARK_MAX_BATCH_TOKENS = 45,056`!
    let topk_rows = DSPARK_MAX_LOCAL_BATCH_TOKENS.max(1024);
    assert_eq!(topk_rows, 1024);
    assert_eq!(
        topk_rows * DSPARK_MARKOV_TOPK * std::mem::size_of::<u64>(),
        2 * 1024 * 1024,
        "dspark_markov_topk_pairs must stay fixed at 2.0 MiB/GPU"
    );

    // 3. Exhaustive collision-freedom check for `dspark_block_tag_bits(block)` across ALL legal
    //    `(ks, block, has_top_p, is_prob)` combinations (including truncated blocks 1 and 3!).
    let legal_ks_blocks: &[(usize, usize)] = &[
        (1, 1),
        (1, 3),
        (1, 5),
        (2, 3),
        (2, 5),
        (3, 3),
        (3, 5),
        (4, 5),
        (5, 5),
        (6, 7),
        (7, 7),
        (8, 9),
        (9, 9),
        (10, 11),
        (11, 11),
    ];
    let mut seen = std::collections::HashSet::new();
    for &(ks, block) in legal_ks_blocks {
        for has_top_p in [false, true] {
            for is_prob in [false, true] {
                let tag = u8::try_from(ks & 0x0F).unwrap()
                    | dspark::dspark_block_tag_bits(block)
                    | if has_top_p { 0x40 } else { 0 }
                    | if is_prob { 0x80 } else { 0 };
                assert!(
                    seen.insert(tag),
                    "gkey_tag collision (0x{tag:02x}) for ks={ks} block={block} has_top_p={has_top_p} is_prob={is_prob}"
                );
            }
        }
    }
    assert_eq!(seen.len(), legal_ks_blocks.len() * 4);
}

#[test]
fn wave57b_high_c_dspark_turbo_chunking_and_mxfp8_coverage() {
    assert_eq!(PROGRESSIVE_LM_HEAD_MAX_M, 1024);
    assert_eq!(DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS, 128);
    assert_eq!(DSPARK_DP_CHUNK_MAX_STREAMS, 256);

    let dp_local_logits_rows = 1024usize;
    let draft_logits_cap_rows =
        DSPARK_DP_PROB_LOGITS_CHUNK_STREAMS * crate::dspark_control::DSPARK_MAX_DP_BATCH_K;
    assert_eq!(draft_logits_cap_rows, 896);

    // Drafting at block=5 reuses dp.local_logits (1024 rows) -> 204 streams/chunk, 1020 rows <= MXFP8 cap.
    let draft_chunk_b5 =
        (dp_local_logits_rows / ds41::DSPARK_BLOCK_SIZE).clamp(1, DSPARK_DP_CHUNK_MAX_STREAMS);
    assert_eq!(draft_chunk_b5, 204);
    assert!(draft_chunk_b5 * ds41::DSPARK_BLOCK_SIZE <= PROGRESSIVE_LM_HEAD_MAX_M);

    // Verify recompute at K=3 (stride_t=4, draft_k_stride=3): 256 streams/chunk -> 4 chunks for C=1024!
    let p2p_verify_chunk_max = 512usize;
    let p2p_verify_max_rows = 4096usize;
    let k3_max_recompute = DSPARK_DP_CHUNK_MAX_STREAMS
        .min(p2p_verify_chunk_max)
        .min(p2p_verify_max_rows / 4)
        .min(draft_logits_cap_rows / 3);
    let k3_chunk = (dp_local_logits_rows / 4).clamp(1, k3_max_recompute);
    assert_eq!(k3_chunk, 256);
    assert_eq!(1024usize.div_ceil(k3_chunk), 4);
    assert!(k3_chunk * 3 <= draft_logits_cap_rows);
    assert!(k3_chunk * 3 <= PROGRESSIVE_LM_HEAD_MAX_M);

    // Direct zero-recompute fast path covers C=1..=128 even at K=7 (896 rows <= 1024 MXFP8 cap).
    assert!(draft_logits_cap_rows <= PROGRESSIVE_LM_HEAD_MAX_M);
}

#[test]
fn wave58a_dp_superbatch_decoupling_and_single_chunk_draft() {
    // 4x 96 GiB (est_post_weight_free_gib ~ 11.35 >= 10.5, < 15.0 -> vram_lmb_cap = 1024):
    // Wave 58A / 69A decouples `local_step_cap = 2048`, `attn_strip_cap = 2048`, and
    // `dp_max_global_b = 8192` while keeping `window_kv` slots at `local_max_slots = 1024`!
    let caps = compute_dp_superbatch_caps(true, 4, 1024, 1024, NARROW_MAX_SLOTS, 11.35, true);
    assert!(caps.enabled);
    assert_eq!(caps.local_max_slots, 1024);
    assert_eq!(caps.slot_stride, 1024 + NARROW_MAX_SLOTS + 1);
    assert_eq!(caps.local_step_cap, 2048);
    assert_eq!(caps.attn_strip_cap, 2048);
    assert_eq!(caps.dp_max_global_b, 8192);

    // Tighter VRAM (`9.5 <= est_post_weight_free_gib < 10.5`) selects `attn_strip_cap = 1536`
    // so single-wave `C=1024 x K=5` (`local_b = 1536`) still fits with only +18 MiB vs 1280!
    let caps_mid = compute_dp_superbatch_caps(true, 4, 1024, 1024, NARROW_MAX_SLOTS, 10.0, true);
    assert!(caps_mid.enabled);
    assert_eq!(caps_mid.local_step_cap, 2048);
    assert_eq!(caps_mid.attn_strip_cap, 1536);
    assert_eq!(caps_mid.dp_max_global_b, 8192);

    // Explicit `SAGE_ATTN_STRIP_CAP` override clamps cleanly to `slot_stride..=step_cap`.
    let caps_1280 = compute_dp_superbatch_caps_with_strip_override(
        true,
        4,
        1024,
        1024,
        NARROW_MAX_SLOTS,
        11.35,
        true,
        Some(1280),
    );
    assert_eq!(caps_1280.attn_strip_cap, 1280);
    let caps_low = compute_dp_superbatch_caps_with_strip_override(
        true,
        4,
        1024,
        1024,
        NARROW_MAX_SLOTS,
        11.35,
        true,
        Some(512),
    );
    assert_eq!(caps_low.attn_strip_cap, caps.slot_stride);
    let caps_high = compute_dp_superbatch_caps_with_strip_override(
        true,
        4,
        1024,
        1024,
        NARROW_MAX_SLOTS,
        11.35,
        true,
        Some(4096),
    );
    assert_eq!(caps_high.attn_strip_cap, caps.local_step_cap);

    // Single-chunk C=1024 x block=5 drafting (`1280`), single-wave C=1024 x K=5 verify
    // (`1536`), and single-wave C=2048 x K=3 / C=4096 x K=1 (`2048`) all fit inside
    // `attn_strip_cap = 2048` AND `dp_max_global_b = 8192`!
    let block = ds41::DSPARK_BLOCK_SIZE; // 5
    let local_streams_c1024 = 1024usize / 4; // 256
    assert_eq!(local_streams_c1024 * block, 1280);
    assert!(local_streams_c1024 * block <= caps.attn_strip_cap);
    assert!(1024 * block <= caps.dp_max_global_b);
    assert!(caps.attn_strip_cap / block >= local_streams_c1024);

    // C=1024 x K=5 verify (`local_b = 1536`, `b_global = 6144`) and K=7 (`2048`, `8192`) fit!
    assert!(local_streams_c1024 * 6 <= caps.attn_strip_cap);
    assert!(1024 * 6 <= caps.dp_max_global_b);
    assert!(local_streams_c1024 * 8 <= caps.attn_strip_cap);
    assert!(1024 * 8 <= caps.dp_max_global_b);

    // Verify `SAGE_DP_SUPERBATCH=0` reverts cleanly to legacy `dp_max_global_b = 4096`.
    let legacy = compute_dp_superbatch_caps(true, 4, 1024, 1024, NARROW_MAX_SLOTS, 11.35, false);
    assert!(!legacy.enabled);
    assert_eq!(legacy.local_max_slots, 1024);
    assert_eq!(legacy.slot_stride, 1024 + NARROW_MAX_SLOTS + 1);
    assert_eq!(legacy.local_step_cap, legacy.slot_stride);
    assert_eq!(legacy.attn_strip_cap, legacy.slot_stride);
    assert_eq!(legacy.dp_max_global_b, 4096);

    // Verify tight VRAM gate (`est_post_weight_free_gib < 9.5`) keeps legacy sizing.
    let tight = compute_dp_superbatch_caps(true, 4, 1024, 1024, NARROW_MAX_SLOTS, 9.0, true);
    assert!(!tight.enabled);
    assert_eq!(tight.dp_max_global_b, 4096);

    // Verify exact transient arena sizing deltas stay compact:
    // - `1057 -> 1280`: +15.71 MiB (< 20 MiB)
    // - `1280 -> 1536`: +18.03 MiB (< 20 MiB)
    // - `1280 -> 2048`: +54.09 MiB (< 56 MiB)
    // - `1057 -> 2048`: +69.80 MiB (< 72 MiB)
    let (plan_slot, _) = plan_scratch_arena(
        caps.slot_stride,
        ds41::VOCAB_SIZE,
        GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        true,
    )
    .expect("plan slot");
    let (plan_1280, _) = plan_scratch_arena(
        1280,
        ds41::VOCAB_SIZE,
        GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        true,
    )
    .expect("plan 1280");
    let (plan_1536, _) = plan_scratch_arena(
        1536,
        ds41::VOCAB_SIZE,
        GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        true,
    )
    .expect("plan 1536");
    let (plan_2048, _) = plan_scratch_arena(
        caps.attn_strip_cap,
        ds41::VOCAB_SIZE,
        GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        true,
    )
    .expect("plan 2048");
    assert!(
        plan_1280.total_bytes.saturating_sub(plan_slot.total_bytes) < 20 * 1024 * 1024,
        "1057 -> 1280 arena delta must be < 20 MiB"
    );
    assert!(
        plan_1536.total_bytes.saturating_sub(plan_1280.total_bytes) < 20 * 1024 * 1024,
        "1280 -> 1536 arena delta must be < 20 MiB"
    );
    assert!(
        plan_2048.total_bytes.saturating_sub(plan_1280.total_bytes) < 56 * 1024 * 1024,
        "1280 -> 2048 arena delta must be < 56 MiB"
    );
    assert!(
        plan_2048.total_bytes.saturating_sub(plan_slot.total_bytes) < 72 * 1024 * 1024,
        "1057 -> 2048 arena delta must be < 72 MiB"
    );
}

#[test]
fn wave58a_dp_split_attn_ag_counts_edge_cases_and_strip_bound() {
    let strip_cap = 1024usize;
    // 1. Edge cases: c = 0, c = 1, c = 1536, c = 2048 in one ragged batch!
    let mut rc = [0i32; 16];
    rc[0] = 0;
    rc[1] = 1;
    rc[2] = 1536;
    rc[3] = 2048;
    let (off0, rc0, off1, rc1) = dp_attn::dp_split_attn_ag_counts(&rc, 4, false, strip_cap);
    assert_eq!(rc0[0], 0);
    assert_eq!(rc1[0], 0);
    assert_eq!(rc0[1], 1);
    assert_eq!(rc1[1], 0);
    assert_eq!(rc0[2], 768);
    assert_eq!(rc1[2], 768);
    assert_eq!(rc0[3], 1024);
    assert_eq!(rc1[3], 1024);
    let mut expected_off = 0i32;
    for r in 0..4 {
        assert!(rc0[r] >= 0 && rc1[r] >= 0, "negative split on rank {r}");
        assert_eq!(rc0[r] + rc1[r], rc[r]);
        assert_eq!(off0[r], expected_off);
        assert_eq!(off1[r], expected_off + rc0[r]);
        assert!(rc0[r] <= i32::try_from(strip_cap).unwrap());
        assert!(rc1[r] <= i32::try_from(strip_cap).unwrap());
        expected_off += rc[r];
    }
    assert_eq!(expected_off, 1 + 1536 + 2048);

    // 2. Sweep every c in 0..=2048 to guarantee ZERO negative counts and BOTH halves <= 1024.
    for c in 0..=2048i32 {
        let mut arr = [0i32; 16];
        arr[0] = c;
        arr[1] = c;
        arr[2] = c;
        arr[3] = c;
        for enc in [false, true] {
            let (o0, r0, o1, r1) = dp_attn::dp_split_attn_ag_counts(&arr, 4, enc, strip_cap);
            for r in 0..4 {
                assert!(r0[r] >= 0 && r1[r] >= 0, "c={c} enc={enc} r={r} negative");
                assert_eq!(r0[r] + r1[r], c, "c={c} enc={enc} r={r} sum mismatch");
                assert_eq!(
                    o0[r] + r0[r],
                    o1[r],
                    "c={c} enc={enc} r={r} offset mismatch"
                );
                assert!(
                    r0[r] <= i32::try_from(strip_cap).unwrap()
                        && r1[r] <= i32::try_from(strip_cap).unwrap(),
                    "c={c} enc={enc} r={r} exceeded strip_cap={strip_cap}: r0={} r1={}",
                    r0[r],
                    r1[r]
                );
            }
        }
    }

    // 3. `dp_use_attn_ag_overlap` MUST force 2-wave strip-attention whenever ANY rank > strip_cap,
    //    even if another rank has c = 0 or c = 1!
    assert!(dp_attn::dp_use_attn_ag_overlap(
        1 + 1536 + 2048,
        &rc,
        4,
        false,
        false,
        false,
        strip_cap
    ));
    let mut sym_k5 = [0i32; 16];
    sym_k5[..4].fill(1536);
    assert!(dp_attn::dp_use_attn_ag_overlap(
        6144, &sym_k5, 4, false, false, false, strip_cap
    ));
    let mut sym_k3 = [0i32; 16];
    sym_k3[..4].fill(1024);
    assert!(!dp_attn::dp_use_attn_ag_overlap(
        4096, &sym_k3, 4, false, false, false, strip_cap
    ));

    // 4. Wave 69A: With `strip_limit = 2048`, BOTH `C=1024 K=5` (`1536`) and `b_global=8192`
    //    (`2048`) run in single-wave mode (`!dp_use_attn_ag_overlap`); with `strip_limit = 1536`,
    //    `1536` runs single-wave and `2048` runs 2-wave (`1024 + 1024`).
    let mut sym_k7 = [0i32; 16];
    sym_k7[..4].fill(2048);
    assert!(!dp_attn::dp_use_attn_ag_overlap(
        6144, &sym_k5, 4, false, false, false, 2048
    ));
    assert!(!dp_attn::dp_use_attn_ag_overlap(
        8192, &sym_k7, 4, false, false, false, 2048
    ));
    assert!(!dp_attn::dp_use_attn_ag_overlap(
        6144, &sym_k5, 4, false, false, false, 1536
    ));
    assert!(dp_attn::dp_use_attn_ag_overlap(
        8192, &sym_k7, 4, false, false, false, 1536
    ));
}

#[test]
fn l2_persist_env_parsing() {
    assert_eq!(parse_l2_persist_mib(None), 0, "default persisting L2 MiB (opt-in)");
    assert_eq!(
        parse_l2_persist_mib(Some("")),
        0,
        "empty value falls back to default"
    );
    assert_eq!(
        parse_l2_persist_mib(Some("0")),
        0,
        "zero disables persisting L2"
    );
    assert_eq!(
        parse_l2_persist_mib(Some(" 48 ")),
        48,
        "trimmed numeric value parses cleanly"
    );
    assert_eq!(
        parse_l2_persist_mib(Some("invalid")),
        0,
        "invalid value falls back to default"
    );

    assert_eq!(
        L2PersistTarget::parse(None),
        L2PersistTarget::Kv3,
        "default persisting L2 target is kv3"
    );
    assert_eq!(
        L2PersistTarget::parse(Some("")),
        L2PersistTarget::Kv3,
        "empty target defaults to kv3"
    );
    assert_eq!(
        L2PersistTarget::parse(Some("KV3")),
        L2PersistTarget::Kv3,
        "case-insensitive kv3"
    );
    assert_eq!(
        L2PersistTarget::parse(Some(" kv3_idx ")),
        L2PersistTarget::Kv3Idx,
        "trimmed kv3_idx"
    );
    assert_eq!(
        L2PersistTarget::parse(Some("arena")),
        L2PersistTarget::Arena,
        "arena target"
    );
    assert_eq!(
        L2PersistTarget::parse(Some("DSPARK_WIN")),
        L2PersistTarget::DsparkWin,
        "dspark_win target"
    );
    assert_eq!(
        L2PersistTarget::parse(Some("unknown_target")),
        L2PersistTarget::Kv3,
        "unrecognized target falls back to kv3"
    );
}
