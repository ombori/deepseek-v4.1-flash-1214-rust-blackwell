#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* ds_stream_t;

// Device & memory management (GB300 SM103 ATS)
int ds_cuda_init_gb300(int* out_device_id, size_t* out_free_bytes, size_t* out_total_bytes);
int ds_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes);
int ds_cuda_malloc(void** ptr, size_t bytes);
int ds_cuda_free(void* ptr);
int ds_cuda_malloc_uva_pinned(void** ptr, size_t bytes);
int ds_cuda_free_uva_pinned(void* ptr);
int ds_cuda_host_register_mapped(void* ptr, size_t bytes);
int ds_cuda_host_unregister(void* ptr);
int ds_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memcpy_peer(
    void* dst,
    int dst_dev,
    const void* src,
    int src_dev,
    size_t bytes,
    ds_stream_t stream);
int ds_cuda_memcpy_default(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memset_async(void* dst, int val, size_t bytes, ds_stream_t stream);
int ds_zero_u16_strided(
    uint16_t* base,
    size_t slot_stride,
    size_t touch_elems,
    int n_slots,
    ds_stream_t stream);
int ds_cuda_stream_create(ds_stream_t* out_stream);
int ds_cuda_stream_create_priority(ds_stream_t* out_stream, int high_priority);
int ds_cuda_stream_create_priority_level(ds_stream_t* out_stream, int priority_level);
int ds_cuda_green_ctx_create_streams(
    int comm_sm_count,
    ds_stream_t* out_compute_stream,
    ds_stream_t* out_aux_stream,
    ds_stream_t* out_comm_stream,
    int* out_compute_sms,
    int* out_comm_sms);
int ds_cuda_calibrate_sm_l2_order(
    int dev_id,
    int* out_sm_count,
    uint32_t* out_min_cycles,
    uint32_t* out_max_cycles);
const int32_t* ds_cuda_get_sm_rank_by_smid(int dev_id);
int ds_cuda_get_sm_count(int dev_id);
int ds_cuda_stream_destroy(ds_stream_t stream);
int ds_cuda_stream_sync(ds_stream_t stream);
int ds_cuda_stream_query(ds_stream_t stream);
int ds_cuda_device_sync(void);
int ds_cuda_device_set_persisting_l2(
    size_t req_bytes,
    size_t* out_set_bytes,
    size_t* out_max_persist_bytes,
    size_t* out_max_window_bytes);
int ds_cuda_stream_set_access_policy_window(
    ds_stream_t stream,
    void* base_ptr,
    size_t num_bytes,
    float hit_ratio,
    int hit_prop,
    int miss_prop);
int ds_cuda_ctx_reset_persisting_l2(void);
int ds_wait_uva_flag_u32(
    const uint32_t* flag_ptr,
    const uint32_t* expected_ptr,
    ds_stream_t stream);
const char* ds_cuda_last_error_str(void);

// CUDA Graph capture & replay (eliminates host launch overhead per layer!)
typedef void* ds_event_t;
int ds_cuda_event_create(ds_event_t* out_ev);
int ds_cuda_event_create_timed(ds_event_t* out_ev);
int ds_cuda_event_destroy(ds_event_t ev);
int ds_cuda_event_record(ds_event_t ev, ds_stream_t stream);
int ds_cuda_event_query(ds_event_t ev);
int ds_cuda_event_sync(ds_event_t ev);
int ds_cuda_event_elapsed_ms(ds_event_t start, ds_event_t stop, float* out_ms);
int ds_cuda_stream_wait_event(ds_stream_t stream, ds_event_t ev);

typedef void* ds_graph_exec_t;
int ds_cuda_graph_begin_capture(ds_stream_t stream);
int ds_cuda_graph_end_capture(ds_stream_t stream, ds_graph_exec_t* out_exec);
int ds_cuda_graph_launch(ds_graph_exec_t exec, ds_stream_t stream);
int ds_cuda_graph_destroy(ds_graph_exec_t exec);

// Fused hc_pre + RMSNorm (saves 2 launches + 2 memory round-trips per layer!)
int ds_hc_pre_rmsnorm_bf16_and_moe_f16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream);

int ds_hc_pre_rmsnorm_mxfp8_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream);

int ds_hc_pre_rmsnorm_bf16(
    const uint16_t* x_hc,   // [N, hc_mult, D]
    const float* pre_mix,   // [N, hc_mult]
    const uint16_t* weight, // [D]
    uint16_t* out_norm,     // [N, D]
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream);

// Norm / Hyper-Connections / RoPE / Engram / Embed
int ds_embed_expand_hc_bf16(
    const uint32_t* token_ids,    // [N]
    const uint16_t* embed_weight, // [vocab, D] BF16
    uint16_t* out_hc,             // [N, hc_mult, D] BF16
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_rmsnorm_bf16(
    const uint16_t* x,      // [N, D]
    const uint16_t* weight, // [D]
    uint16_t* y,            // [N, D]
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream);

int ds_rmsnorm_strided_bf16(
    const uint16_t* x,      // [N, in_stride]
    int in_stride,
    const uint16_t* weight, // [D]
    uint16_t* y,            // [N, D]
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream);

int ds_hc_mixes_sinkhorn_bf16(
    const uint16_t* x_hc,     // [N, hc_mult * D] BF16
    const float* hc_fn,       // [mix_hc, hc_mult * D] F32
    const float* hc_scale,    // [3] F32
    const float* hc_base,     // [mix_hc] F32
    float* out_pre,           // [N, hc_mult] F32
    float* out_post,          // [N, hc_mult] F32
    float* out_comb,          // [N, hc_mult, hc_mult] F32
    int n_tokens,
    int dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream);

int ds_hc_pre_bf16(
    const uint16_t* x_hc,  // [N, hc_mult, D]
    const float* pre_mix,  // [N, hc_mult]
    uint16_t* out,         // [N, D]
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_hc_post_add_f32_bf16(
    const uint16_t* sub_out,
    float* sub_out_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_hc_post_bf16(
    const uint16_t* sub_out,  // [N, D]
    const uint16_t* residual, // [N, hc_mult, D]
    const float* post_mix,    // [N, hc_mult]
    const float* comb_mix,    // [N, hc_mult, hc_mult]
    uint16_t* out_hc,         // [N, hc_mult, D]
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_hc_post_add_moe_partials_bf16(
    const uint16_t* sub_out,
    const float* moe_w2_partial_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int topk,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_bf16_to_f32(
    const uint16_t* src_bf16,
    float* dst_f32,
    int n_elems,
    ds_stream_t stream);

int ds_hc_post_add_moe_partials_batch_bf16(
    const uint16_t* sub_out,
    const float* moe_w2_partial_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int topk,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_hc_post_pre_rmsnorm_5120_bf16(
    const uint16_t* sub_out,
    float* sub_out_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    int n_tokens,
    int add_mode,
    int topk_partials,
    int out_extra,
    float eps,
    ds_stream_t stream);

int ds_engram_gate_bf16(
    uint16_t* x_hc,           // [N, hc_mult, D] in/out
    const uint16_t* kv_proj,  // [N, (hc_mult + 1) * D] BF16
    const uint16_t* q_weight, // [hc_mult, D] BF16
    const uint16_t* k_weight, // [hc_mult, D] BF16
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream);

int ds_rope_bf16(
    uint16_t* x,           // [N, n_heads, head_dim] (rotates last rope_dim)
    const float* cos_sin,  // [max_pos, rope_dim] interleaved (cos, sin)
    const int32_t* pos_ids,// [N]
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse,
    ds_stream_t stream);

int ds_kv_norm_rope_write_strided_bf16(
    const uint16_t* src_kv,    // [N, in_stride] starting at kv offset
    int in_stride,
    const uint16_t* kv_norm_w, // [512] BF16
    const float* cos_sin,      // [max_pos, rope_dim]
    const int32_t* pos_ids,    // [N]
    uint16_t* dst_kv_cur,      // [N, 512] BF16
    uint16_t* window_kv_slot0, // [512] BF16 (receives tok 0)
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_kv_norm_rope_scatter_strided_bf16(
    const uint16_t* src_kv,    // [N, in_stride] starting at kv offset
    int in_stride,
    const uint16_t* kv_norm_w, // [512] BF16
    const float* cos_sin,      // [max_pos, rope_dim]
    const int32_t* pos_ids,    // [N]
    const int32_t* seq_slots,  // [N]
    uint16_t* window_kv_layer, // [max_batch, window_size, head_dim] BF16
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

// DeepInfer V41_FORMAT (MXFP8: 528 B/tok) SWA KV norm+RoPE writers & ring copy
int ds_kv_norm_rope_write_strided_mxfp8(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint8_t* dst_kv_cur,       // [N, 528] MXFP8
    uint8_t* window_kv_slot0,  // [528] MXFP8 (nullable)
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_kv_norm_rope_write_strided_fp4(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint8_t* dst_kv_cur,       // [N, 288] FP4-E4M3
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_kv_norm_rope_scatter_strided_mxfp8(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* window_kv_layer,  // [max_batch, window_size, 528] MXFP8
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_kv_norm_rope_scatter_multi_layer_mxfp8(
    const uint16_t* src_kv,
    const uint16_t* kv_norm_w_all,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* window_kv_base,
    size_t layer_stride_bytes,
    int n_mtp_layers,
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_prefill_window_kv_prepare_mxfp8(
    const uint8_t* src_ring_slot,
    uint8_t* dst_prefill_ring,
    int start_pos,
    int copy_prev,
    int src_ring_cap,
    int dst_ring_cap,
    ds_stream_t stream);

int ds_prefill_window_kv_commit_mxfp8(
    const uint8_t* src_prefill_ring,
    uint8_t* dst_ring_slot,
    int start_pos,
    int n_tokens,
    int src_ring_cap,
    int dst_ring_cap,
    ds_stream_t stream);

int ds_compressor_pool_norm_bf16(
    const float* comp_kv_f32,  // [N, 512] F32
    const float* comp_sc_f32,  // [N, 512] F32 (nullptr when ratio == 1)
    const uint16_t* norm_w,    // [512] BF16
    float* kv_state_f32,       // [max_batch, 2, 512] F32 (nullptr when ratio == 1)
    float* sc_state_f32,       // [max_batch, 2, 512] F32 (nullptr when ratio == 1)
    const int32_t* pos_ids,    // [N]
    const int32_t* seq_slots,  // [N]
    uint16_t* out_latent_bf16, // [N, 512] BF16 (pre-RoPE)
    int n_tokens,
    int head_dim,
    int compress_ratio,
    float eps,
    ds_stream_t stream);

int ds_indexer_append_k_and_rope_latent_bf16(
    const float* idx_k_raw_f32,     // [N, 128] F32
    const uint16_t* idx_k_norm_w,   // [128] BF16
    const uint16_t* comp_latent,    // [N, 512] BF16 (pre-RoPE)
    const float* cos_sin,           // [max_pos, rope_dim]
    const int32_t* pos_ids,         // [N]
    const int32_t* seq_slots,       // [N]
    uint16_t* index_k_cache,        // [max_batch, max_comp_len, 128] BF16
    uint16_t* compress_kv_cache,    // [max_batch, max_comp_len, 512] BF16
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

// Zero-copy shared paged KV prefix blocks (256 compressed entries per physical page).
#define DS_KV_PAGE_SIZE 256
#define DS_KV_PAGE_SHIFT 8
#define DS_KV_PAGE_MASK 255

// DeepInfer FP4 KV appender: index_k per-32 MXFP4 (68 B/tok) + compress_kv per-16 FP4-E4M3 (288 B/tok)
int ds_indexer_append_k_and_rope_latent_fp4(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* index_k_cache,         // [max_batch, max_comp_len, 68] MXFP4
    uint8_t* compress_kv_cache,     // [max_batch, max_comp_len, 288] FP4-E4M3
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_indexer_append_k_and_rope_latent_fp4_paged(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* index_k_pool,          // [num_phys_pages, 256, 68] MXFP4
    uint8_t* compress_kv_pool,      // [num_phys_pages, 256, 288] FP4-E4M3
    const int32_t* page_table,      // [max_batch, max_pages] physical page IDs (nullable -> contiguous)
    int max_pages,
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

// Wave 38B: CP4 sequence-parallel compact linear KV pack/scatter & dangling-even sync.
int ds_kv_norm_rope_linear_mxfp8(
    const uint16_t* kv_src,
    int src_stride,
    const uint16_t* kv_norm_w,
    const float* rope_cos_sin,
    const int32_t* pos_ids,
    uint8_t* dst_linear,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_prefill_win_kv_scatter_linear_to_ring(
    const uint8_t* src_linear,
    uint8_t* dst_ring,
    int start_pos,
    int n_tokens,
    int ring_cap,
    ds_stream_t stream);

int ds_indexer_append_k_and_rope_latent_fp4_pack_linear(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* rope_cos_sin,
    const int32_t* pos_ids,
    uint8_t* dst_packed,
    int base_comp_slot,
    int n_tokens,
    int ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_paged_kv_scatter_packed_fp4(
    const uint8_t* src_packed,
    uint8_t* index_k_pool,
    uint8_t* compress_kv_pool,
    const int32_t* page_table,
    int max_pages,
    int slot,
    int base_comp_slot,
    int n_comp,
    ds_stream_t stream);

int ds_comp_state_pack_dangling_pair(
    const float* comp_kv_state,
    const float* comp_sc_state,
    uint8_t* dst_4k,
    int slot,
    int pair_ring,
    int head_dim,
    ds_stream_t stream);

int ds_comp_state_scatter_dangling_pair(
    const uint8_t* src_4k,
    float* comp_kv_state,
    float* comp_sc_state,
    int slot,
    int pair_ring,
    int head_dim,
    ds_stream_t stream);

// Wave 25: RoPE-Decoupled CacheSlide in-place / copy+shift FP4 & MXFP8 kernels.
int ds_rope_shift_paged_fp4(
    uint8_t* compress_kv_pool,
    uint8_t* index_k_pool,
    const int32_t* page_table,
    int max_pages,
    int seq_slot,
    int start_comp,
    int n_comp,
    const float* cos_sin,
    int abs_delta,
    int sign,
    ds_stream_t stream);

int ds_kv_copy_and_rope_shift_paged_fp4(
    uint8_t* compress_kv_pool,
    uint8_t* index_k_pool,
    const int32_t* src_pages,
    int src_start_comp,
    const int32_t* dst_page_table,
    int dst_max_pages,
    int dst_seq_slot,
    int dst_start_comp,
    int n_comp,
    const float* cos_sin,
    int abs_delta,
    int sign,
    ds_stream_t stream);

int ds_rope_shift_window_mxfp8(
    uint8_t* window_kv_base,
    int max_batch,
    int window_size,
    int n_layers,
    int seq_slot,
    int start_pos,
    int n_tokens,
    const float* cos_sin,
    int abs_delta,
    int sign,
    ds_stream_t stream);

int ds_build_window_topk_idxs(
    const int32_t* pos_ids,
    int32_t* topk_idxs,        // [N, window_size]
    int n_tokens,
    int window_size,
    ds_stream_t stream);

int ds_build_window_topk_idxs_ring(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    ds_stream_t stream);

int ds_mask_window_topk_before_pos(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int row_stride,
    int window_size,
    int min_win_pos,
    ds_stream_t stream);

int ds_mask_window_topk_per_slot_before_pos(
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    const int32_t* slot_min_win_pos,
    int32_t* topk_idxs,
    int n_tokens,
    int row_stride,
    int window_size,
    ds_stream_t stream);

int ds_indexer_score_topk_ring_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream);

// Exact DeepSeek-V4.1 two-level Lightning Indexer with Layer-20 candidate block pre-filtering:
//   cand_mode == 0: standard full-range scoring (layers 2, 8, 14)
//   cand_mode == 1: candidate source (layer 20) — scores all positions, selects top `cand_topk_blocks`
//                   8-position blocks (pinning the newest partial block to +inf) into `cand_blocks`
//   cand_mode == 2: candidate consumer (layers 24, 28, 32, 36) — when compress_len > cand_topk_blocks * 8,
//                   scores ONLY the `cand_topk_blocks` selected blocks and maps top-k back to original slots
int ds_indexer_score_topk_candidates_ring_strided_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream);

int ds_indexer_score_topk_candidates_ring_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int max_cand_blocks,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream);

int ds_indexer_score_topk_candidates_ring_strided_fp4(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream);

int ds_indexer_score_topk_candidates_ring_fp4(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int max_cand_blocks,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream);

int ds_indexer_score_topk_candidates_ring_strided_fp4_paged_masked(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_pool,
    const int32_t* page_table,
    int max_pages,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    const int32_t* slot_min_win_pos,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream);

int ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_pool,
    const int32_t* page_table,
    int max_pages,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream);

int ds_indexer_score_topk_candidates_ring_fp4_paged(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_pool,
    const int32_t* page_table,
    int max_pages,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int max_cand_blocks,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream);

int ds_extract_hc_mean_bf16(
    const uint16_t* x_hc,
    uint16_t* out_main_hidden,
    int target_slot,
    int n_targets,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_build_dspark_topk_idxs(
    const int32_t* start_pos_ptr,
    int32_t* topk_idxs,
    int window_size,
    int ring_cap,
    int block_size,
    ds_stream_t stream);

int ds_build_dspark_topk_idxs_batch(
    const int32_t* start_pos_ptr,
    int32_t* topk_idxs,
    int window_size,
    int ring_cap,
    int block_size,
    int n_streams,
    ds_stream_t stream);

int ds_dspark_markov_add_argmax_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream);

int ds_dspark_markov_add_argmax_batch_f32(
    float* logits_base,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_toks,
    uint32_t* out_toks,
    int n_streams,
    int row_stride,
    int tok_stride,
    int vocab,
    int rank,
    ds_stream_t stream);

int ds_dspark_markov_pruned_argmax_f32(
    const float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const float* m_head_norm,
    const uint32_t* prev_tok_ptr,
    const uint32_t* base_v0_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream);

int ds_indexer_score_topk_bf16(
    const uint16_t* q_idx_bf16,    // [N, 32, 128] BF16 (already RoPE'd)
    const float* w_idx_f32,        // [N, 32] F32
    const uint16_t* index_k_cache, // [max_batch, max_comp_len, 128] BF16
    const int32_t* pos_ids,        // [N]
    const int32_t* seq_slots,      // [N]
    float* score_scratch,          // [N, max_comp_len] F32
    int32_t* topk_idxs,            // [N, window_size + index_topk]
    int n_tokens,
    int window_size,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream);

// Quantized GEMV / GEMM (SM103 FP8 32x32 UE8M0 & MXFP4 1x32 UE8M0 & BF16)
int ds_rmsnorm_fp8_block32_gemm_bf16_strided(
    const uint16_t* a_bf16,
    int in_stride,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream);

int ds_fp8_block32_gemm_bf16(
    const uint16_t* a_bf16,    // [M, K] BF16
    const uint8_t* b_fp8,      // [N, K] F8_E4M3
    const uint8_t* b_scale,    // [N/32, K/32] F8_E8M0
    uint16_t* c_bf16,          // [M, N] BF16
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_mxfp4_gemm_bf16(
    const uint16_t* a_bf16,    // [M, K] BF16
    const uint8_t* b_fp4,      // [N, K/2] packed 2x FP4 E2M1 along K (HBM or Grace C2C UVA!)
    const uint8_t* b_scale,    // [N, K/32] F8_E8M0 (HBM or Grace C2C UVA!)
    uint16_t* c_bf16,          // [M, N] BF16
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_bf16_gate_coop_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_fp8_wqa_160t_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_bf16_gemm_f32(
    const uint16_t* a_bf16, // [M, K] BF16
    const uint16_t* b_bf16, // [N, K] BF16
    float* c_f32,           // [M, N] F32
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_grouped_wo_a_fp8_bf16(
    const uint16_t* o_bf16,    // [M, o_groups, group_in_dim] (M, 8, 4096)
    const uint8_t* wo_a_fp8,   // [o_groups * o_lora_rank, group_in_dim] (8192, 4096)
    const uint8_t* wo_a_scale, // [8192/32, 4096/32] F8_E8M0
    uint16_t* out_bf16,        // [M, o_groups * o_lora_rank] (M, 8192)
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream);

// Sparse MLA Attention (sliding window + compressed KV + attn_sink)
int ds_sparse_mla_attn_rope_mxfp8(
    const uint16_t* q_bf16,
    const uint16_t* kv_bf16,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_bf16(
    const uint16_t* q_bf16,
    const uint16_t* win_kv_base,
    const uint16_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_mxfp8(
    const uint16_t* q_bf16,       // [M, n_heads, 512]
    const uint16_t* win_kv_base,  // [max_batch, window_size, 512]
    const uint16_t* comp_kv_base, // [max_batch, max_comp_len, 512] (nullable if compress_ratio==0)
    const int32_t* seq_slots,     // [M]
    const float* attn_sink,       // [n_heads]
    const int32_t* topk_idxs,     // [M, topk] (<window_size -> win_kv, >=window_size -> comp_kv)
    const float* cos_sin,         // [max_pos, rope_dim]
    const int32_t* pos_ids,       // [M]
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

// DeepInfer QKV Sparse MLA readers: win_kv = MXFP8 (528 B/tok), comp_kv = FP4-E4M3 (288 B/tok)
int ds_sparse_mla_attn_rope_qkv_bf16(
    const uint16_t* q_bf16,
    const uint8_t* kv_mxfp8,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_qkv_mxfp8(
    const uint16_t* q_bf16,
    const uint8_t* kv_mxfp8,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_qkv_nvfp4(
    const uint16_t* q_bf16,
    const uint8_t* kv_mxfp8,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_bf16(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_nvfp4(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    int min_win_pos,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_bf16_paged(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_mla_groupq_build_presched(
    const int32_t* seq_slots,
    const int32_t* pos_ids,
    const int32_t* topk_idxs,
    const int32_t* comp_page_table,
    int m,
    int window_size,
    int topk,
    int q_grp,
    int comp_max_pages,
    int group_offset,
    int fast_contig,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_bf16_paged_ex(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    int use_cached_presched,
    int presched_group_off,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_bounded_bf16_paged(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    int min_win_pos,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged_ex(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    int use_cached_presched,
    int presched_group_off,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    int min_win_pos,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_nvfp4_paged_ex(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    int use_cached_presched,
    int presched_group_off,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_qkv_bounded_nvfp4_paged(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    int min_win_pos,
    ds_stream_t stream);

int ds_cublaslt_grouped_wo_a_mxfp8_prequant(
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream);

int ds_cublaslt_grouped_wo_a_wo_b_mxfp8_prequant(
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    const uint8_t* wo_b_fp8,
    const uint8_t* wo_b_scale_swizzled,
    uint16_t* o_lora_scratch_bf16,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    int out_dim,
    ds_stream_t stream);

int ds_cublaslt_grouped_wo_a_wo_b_mxfp8_prequant_p2p(
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    const uint8_t* wo_b_fp8,
    const uint8_t* wo_b_scale_swizzled,
    uint16_t* o_lora_scratch_bf16,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    int out_dim,
    int p2p_rank,
    int* out_did_p2p_push,
    ds_stream_t stream);

int ds_cublaslt_grouped_wo_a_mxfp8_prequant_slice(
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    uint16_t* out_bf16,
    int m,
    int group_offset,
    int local_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream);

int ds_cublaslt_mxfp8_gemm_bf16_kslice(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k_full,
    int k_start,
    int k_len,
    ds_stream_t stream);

int ds_cublaslt_mxfp8_gemm_bf16_strided_out(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    int c_ld,
    int prequant,
    ds_stream_t stream);

int ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided_out(
    const uint16_t* a_bf16,
    int in_stride,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    int c_ld,
    float eps,
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_bf16(
    const uint16_t* q_bf16,
    const uint16_t* kv_bf16,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

int ds_sparse_mla_attn_bf16(
    const uint16_t* q_bf16,     // [M, n_heads, head_dim]
    const uint16_t* kv_bf16,    // [kv_len, head_dim] (shared KV across heads!)
    const float* attn_sink,     // [n_heads] F32
    const int32_t* topk_idxs,   // [M, topk] (-1 for masked)
    uint16_t* o_bf16,           // [M, n_heads, head_dim]
    int m,
    int n_heads,
    int head_dim,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

// MoE routing + clamped SwiGLU + weighted accumulate + argmax
int ds_moe_gate_topk(
    const float* logits_f32,  // [M, n_experts]
    const float* bias_f32,    // [n_experts]
    float* out_weights,       // [M, topk]
    int32_t* out_indices,     // [M, topk]
    int m,
    int n_experts,
    int topk,
    float route_scale,
    ds_stream_t stream);

int ds_moe_gate_topk_and_group(
    const float* logits_f32,
    const float* bias_f32,
    const void* experts_ptr,
    const uint64_t* hbm_mask,
    int32_t* uva_miss_out,
    float* out_weights,
    int32_t* out_indices,
    int32_t* group_ws,
    int m,
    int n_experts,
    int n_loaded_experts,
    int topk,
    float route_scale,
    ds_stream_t stream);

int ds_swiglu_clamped_bf16(
    const uint16_t* gate_bf16, // [M, inter_dim]
    const uint16_t* up_bf16,   // [M, inter_dim]
    const float* row_weight,   // optional [M] F32 (NULL if unweighted)
    uint16_t* out_bf16,        // [M, inter_dim]
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

typedef struct {
    const uint8_t* w1;
    const uint8_t* w1_scale;
    const uint8_t* w2;
    const uint8_t* w2_scale;
    const uint8_t* w3;
    const uint8_t* w3_scale;
    int is_hbm;
} DsMxfp4ExpertPtrs;

typedef struct {
    DsMxfp4ExpertPtrs* dst;
    DsMxfp4ExpertPtrs val;
} DsExpertPtrPatch;

typedef struct {
    uint64_t* dst;
    uint64_t bits[6];
} DsMaskPatch;

int ds_patch_expert_tables(
    const DsExpertPtrPatch* ptr_patches,
    int n_ptr,
    const DsMaskPatch* mask_patches,
    int n_mask,
    ds_stream_t stream);

int ds_ffn_router_hc_megakernel(
    const uint16_t* h_norm_bf16,
    const uint16_t* gate_w_bf16,
    const float* gate_bias_f32,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    int32_t* uva_miss_out,
    uint64_t* used_mask_out,
    float* gate_logits_f32,
    float* moe_weights_f32,
    int32_t* moe_indices_i32,
    int32_t* group_ws,
    const uint16_t* h_b_hc,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int layer_id,
    int m,
    float route_scale,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream);

int ds_dspark_router_megakernel(
    const uint16_t* h_norm_bf16,
    const uint16_t* gate_w_bf16,
    const float* gate_bias_f32,
    const DsMxfp4ExpertPtrs* experts,
    float* gate_logits_f32,
    float* moe_weights_f32,
    int32_t* moe_indices_i32,
    int32_t* group_ws,
    int layer_id,
    int m,
    float route_scale,
    ds_stream_t stream);

int ds_hc_mixes_sinkhorn_fused_bf16(
    const uint16_t* x_hc,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int layer_id,
    int m,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream);

int ds_fp8_w13_swiglu_bf16(
    const uint16_t* a_bf16,     // [M, K] BF16
    const uint8_t* w1_fp8,      // [N, K] F8_E4M3
    const uint8_t* w1_scale,    // [N/32, K/32] F8_E8M0
    const uint8_t* w3_fp8,      // [N, K] F8_E4M3
    const uint8_t* w3_scale,    // [N/32, K/32] F8_E8M0
    uint16_t* out_bf16,         // [M, N] BF16
    int m,
    int n,
    int k,
    float swiglu_limit,
    ds_stream_t stream);

int ds_moe_routed_w13_swiglu_mxfp4(
    const uint16_t* a_bf16,              // [M, K] BF16
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table (HBM or Grace UVA ptrs!)
    const int32_t* moe_indices,          // [M, topk]
    const float* moe_weights,            // [M, topk]
    uint16_t* out_act_bf16,              // [M, topk, inter_dim] BF16
    int m,
    int topk,
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit,
    ds_stream_t stream);

int ds_moe_routed_w2_reduce_mxfp4(
    const uint16_t* act_bf16,            // [M, topk, inter_dim] BF16
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table
    const int32_t* moe_indices,          // [M, topk]
    uint16_t* dst_add_bf16,              // [M, hidden_dim] BF16 (in-place add!)
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    ds_stream_t stream);

int ds_moe_grouped_mxfp4_forward(
    const uint16_t* a_bf16,              // [M, K] BF16
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table
    const int32_t* moe_indices,          // [M, topk]
    const float* moe_weights,            // [M, topk]
    uint16_t* moe_act_bf16,              // [M, topk, inter_dim] scratch
    float* sub_out_f32,                  // [M, hidden_dim] scratch
    float* moe_w2_partial_f32,           // [topk, hidden_dim] caller-owned scratch for M=1 deterministic reduction
    int32_t* group_ws,                   // [2048] i32 scratch workspace on GPU
    uint16_t* dst_add_bf16,              // [M, hidden_dim] BF16 (in-place add!)
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// General-M (up to M=4096, all 384 experts, fused W13+SwiGLU Tensor Core MXFP4)
// routed MoE forward for large-chunk prefill.
int ds_moe_prefill_mxfp4_forward(
    const uint16_t* a_bf16,              // [M, hidden_dim] BF16
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table
    const uint64_t* hbm_mask,            // [6] 384-bit HBM residency mask (or NULL)
    const int32_t* moe_indices,          // [M, topk]
    const float* moe_weights,            // [M, topk]
    uint16_t* a_f16_ws,                  // [M, hidden_dim] FP16 scratch (caller-owned)
    uint16_t* w13_bf16_ws,               // unused when fused W13+SwiGLU is used (may be NULL)
    uint16_t* moe_act_f16_ws,            // [M, topk, inter_dim] FP16 scratch (caller-owned)
    float* sub_out_f32,                  // [M, hidden_dim] FP32 output (zeroed internally)
    int32_t* group_ws,                   // [32768] i32 workspace on GPU
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Packed MXFP8 + route All-Gather helpers for DP=N high-concurrency MoE (1.92x less PCIe!).
void ds_moe_set_ep_max_local_experts(int max_local_experts);
int ds_moe_prefill_nvfp4_act_mode(void);
int ds_moe_pack_bf16_to_nvfp4_routes(
    const uint16_t* a_bf16,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint8_t* packed_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream);
int ds_moe_unpack_nvfp4_routes(
    const uint8_t* packed_src,
    int32_t* moe_indices_dst,
    float* moe_weights_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream);
int ds_moe_prefill_mxfp4_w13_prequant_mode(
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    int nvf4_mode,
    int prequant_nvfp4,
    ds_stream_t stream);
int ds_moe_w2_tiled_signals_per_tile_mode(
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    int n_slices,
    int nvf4_mode);
int ds_moe_prefill_mxfp4_w2_tiled_signal_prequant_mode(
    const DsMxfp4ExpertPtrs* experts,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    uint32_t* w2_ctrl,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    int n_slices,
    int nvf4_mode,
    ds_stream_t stream);
int ds_moe_prefill_mxfp4_forward_mode(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* a_f16_ws,
    uint16_t* w13_bf16_ws,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int32_t* group_ws,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    int nvf4_mode,
    ds_stream_t stream);
// Wave 58B: In-Register 16-Point Walsh-Hadamard (WHT-16) Rotated W4A4 (NVFP4 x NVFP4) MoE
int ds_mxfp4_to_wht16_nvfp4_sm120(
    const uint8_t* src_mxfp4,
    const uint8_t* src_ue8m0,
    uint8_t* dst_nvfp4,
    uint8_t* dst_ue4m3,
    int n,
    int k,
    ds_stream_t stream);
int ds_bf16_to_wht16_nvfp4_sm120(
    const uint16_t* a_bf16,
    uint8_t* dst_nvfp4,
    uint8_t* dst_ue4m3,
    int m,
    int k,
    ds_stream_t stream);
int ds_moe_prefill_wht16_nvfp4_forward(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* a_f16_ws,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int32_t* group_ws,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);
// Wave 59 Moonshot A: Outlier-Split Native W4A4 MoE (NVFP4 x Exact Untouched MXFP4 + Top-16 BF16 Residual)
typedef struct {
    uint16_t col_idx[16];
    uint16_t bf16_val[16];
} DsOutlier16Row;
int ds_bf16_to_nvfp4_outlier16_sm120(
    const uint16_t* a_bf16,
    uint8_t* dst_nvfp4,
    uint8_t* dst_ue4m3,
    DsOutlier16Row* dst_outliers,
    int m,
    int k,
    ds_stream_t stream);
int ds_moe_prefill_nvfp4_outlier16_w13_sm120(
    const uint8_t* a_fp4,
    const uint8_t* a_sf_u43,
    const DsOutlier16Row* a_outliers,
    const DsMxfp4ExpertPtrs* experts,
    const float* moe_weights,
    const int32_t* group_ws,
    uint8_t* out_act_fp4,
    uint8_t* out_act_sf_u43,
    int max_tiles,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit,
    ds_stream_t stream);
int ds_moe_prefill_w2_nvfp4_exact_mxfp4_sm120(
    const uint8_t* act_fp4,
    const uint8_t* act_sf_u43,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* group_ws,
    float* sub_out_f32,
    int max_tiles,
    int topk,
    int hidden_dim,
    int inter_dim,
    ds_stream_t stream);
int ds_moe_prefill_nvfp4_outlier16_forward(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* a_f16_ws,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int32_t* group_ws,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);
// Wave 62A: Live DP-Attention Outlier-16 W4A4 packed routes + M_TILE=128 W13 & W2 colslice.
void ds_moe_get_outlier16_prequant_ptrs(
    int m,
    int hidden_dim,
    const uint8_t** out_fp4,
    const uint8_t** out_sf_u43,
    const DsOutlier16Row** out_outliers);
int ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
    const uint16_t* a_bf16,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint8_t* packed_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream);
int ds_moe_unpack_nvfp4_outlier16_routes(
    const uint8_t* packed_src,
    int32_t* moe_indices_dst,
    float* moe_weights_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream);
int ds_moe_outlier16_prequant_to_bf16(
    uint16_t* dst_bf16,
    int m,
    int hidden_dim,
    ds_stream_t stream);
int ds_moe_prefill_nvfp4_outlier16_w13_prequant_ex(
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    int zero_out_f32,
    ds_stream_t stream);
int ds_moe_prefill_nvfp4_outlier16_w13_prequant(
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);
int ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant_ex(
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    int zero_out_f32,
    ds_stream_t stream);
int ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant(
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);
int ds_moe_prefill_nvfp4_outlier16_w2_colslice_prequant(
    const DsMxfp4ExpertPtrs* experts,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    int col_block_off,
    int col_block_cnt,
    ds_stream_t stream);
int ds_moe_pack_bf16_to_mxfp8_routes(
    const uint16_t* a_bf16,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint8_t* packed_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream);

int ds_moe_unpack_mxfp8_routes(
    const uint8_t* packed_src,
    int32_t* moe_indices_dst,
    float* moe_weights_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream);

int ds_moe_prefill_mxfp4_forward_prequant(
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

int ds_moe_prefill_mxfp4_w13_prequant_ex(
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    int zero_out_f32,
    ds_stream_t stream);

int ds_moe_prefill_mxfp4_w13_prequant(
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

int ds_moe_prefill_mxfp4_w2_colslice_prequant(
    const DsMxfp4ExpertPtrs* experts,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    int col_block_off,
    int col_block_cnt,
    ds_stream_t stream);

const int32_t* ds_moe_get_group_ws_ptr(void);

int ds_moe_w2_tiled_signals_per_tile(
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    int n_slices);

int ds_moe_prefill_mxfp4_w2_tiled_signal_prequant(
    const DsMxfp4ExpertPtrs* experts,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    uint32_t* w2_ctrl,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    int n_slices,
    ds_stream_t stream);

// Split HBM / Cold-UVA prefill MoE Stage 1 (M <= 8192):
// Converts a_bf16->MXFP8, partitions active tiles into [0..n_hbm) and [n_hbm..n_total),
// writes active cold-expert metadata into ATS-pinned cold_meta_uva ([1 + 3*384]),
// records routes_ready_ev (so CPU wakes up while HBM MoE runs!),
// and launches HBM-only fused W13+SwiGLU + W2 on stream.
int ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
    const uint16_t* a_bf16,              // [M, hidden_dim] BF16
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table
    const uint64_t* hbm_mask,            // [6] 384-bit HBM residency mask (or NULL)
    const int32_t* moe_indices,          // [M, topk]
    const float* moe_weights,            // [M, topk]
    uint16_t* a_f16_ws,                  // [M, hidden_dim] MXFP8 scratch (caller-owned)
    uint16_t* moe_act_f16_ws,            // [M, topk, inter_dim] MXFP8 scratch (caller-owned)
    float* sub_out_f32,                  // [M, topk, hidden_dim] FP32 partials; every route must be valid
    int32_t* group_ws,                   // [65536] i32 workspace on GPU
    int32_t* cold_meta_uva,              // [1 + 3*384] ATS-pinned cold metadata
    ds_event_t routes_ready_ev,          // recorded after routing, before HBM MoE
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Split HBM / Cold-UVA prefill MoE Stage 2 (M <= 8192):
// Executes fused W13+SwiGLU + W2 for contiguous cold tile range [tile_start .. tile_end)
// and writes each cold route to its own FP32 partial. When stage_bank_base != NULL, reads MXFP4 weights
// from the HBM staging bank (up to 16 contiguous EXP_STRIDE slots) at 8 TB/s;
// when stage_bank_base == NULL, reads directly from experts[e].
int ds_moe_prefill_mxfp4_cold_range_partials(
    const uint16_t* a_f16_ws,            // [M, hidden_dim] MXFP8 (from Stage 1)
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table (fallback if stage_bank_base==NULL)
    const uint8_t* stage_bank_base,      // HBM staging bank base (or NULL for direct UVA)
    const int32_t* se_list,
    int n_se,
    const float* moe_weights,            // [M, topk]
    uint16_t* moe_act_f16_ws,            // [M, topk, inter_dim] MXFP8 scratch
    float* sub_out_f32,                  // [M, topk, hidden_dim] FP32 partials; every route must be valid
    const int32_t* group_ws,             // [65536] i32 workspace from Stage 1
    int tile_start,
    int tile_end,
    int m,
    int topk,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Split HBM / Cold-UVA prefill MoE Stage 1 (accumulating mode for multi-chunk layer-major groups):
// Wave 24: Multi-GPU DP-Attention Copy-Engine staged Cold-UVA MoE (Swap-AB for m<=96, SM120 Prefill for m>96).
// Phase 1: Quantize (if a_bf16 != nullptr, else reuse prequant get_moe_a_f16()), split HBM/UVA routes,
// publish cold_meta_uva + optional used_mask_out[6], record routes_ready_ev, zero sub_out_f32, run HBM W13+W2.
int ds_moe_dp_staged_prepare_and_hbm(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_ws,
    float* sub_out_f32,
    int32_t* cold_meta_uva,
    uint64_t* used_mask_out,
    ds_event_t routes_ready_ev,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Phase 2: Execute W13+W2 for staged cold tile range [tile_start, tile_end) reading 100% from GDDR7 stage_bank_base.
int ds_moe_dp_staged_cold_range(
    const DsMxfp4ExpertPtrs* experts,
    const uint8_t* stage_bank_base,
    const int32_t* se_list,
    int n_se,
    const float* moe_weights,
    uint16_t* moe_act_ws,
    float* sub_out_f32,
    int tile_start,
    int tile_end,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Identical to ds_moe_prefill_mxfp4_prepare_and_hbm_partials, but accumulates HBM W2 outputs directly
// into caller-initialized [M, hidden_dim] FP32 `sub_out_f32` (6x smaller HBM footprint per chunk).
int ds_moe_prefill_mxfp4_prepare_and_hbm_accum(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* a_f16_ws,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int32_t* group_ws,
    int32_t* cold_meta_uva,
    ds_event_t routes_ready_ev,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Split HBM / Cold-UVA prefill MoE Stage 2 (accumulating mode for multi-chunk layer-major groups):
// Accumulates cold W2 outputs directly into [M, hidden_dim] FP32 `sub_out_f32`.
int ds_moe_prefill_mxfp4_cold_range_accum(
    const uint16_t* a_f16_ws,
    const DsMxfp4ExpertPtrs* experts,
    const uint8_t* stage_bank_base,
    const int32_t* se_list,
    int n_se,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    const int32_t* group_ws,
    int tile_start,
    int tile_end,
    int m,
    int topk,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Prefill sliding-window ring staging helpers:
// 1) Prepare: copy [max(0, start_pos - copy_prev) .. start_pos) from persistent ring (cap=256)
//    into larger per-layer prefill ring (cap=1024) so M<=512 causal attention has zero wraparound overwrite.
// 2) Commit: copy tail min(n_tokens, dst_ring_cap) new KVs back into persistent ring (cap=256).
int ds_prefill_window_kv_prepare_bf16(
    const uint16_t* src_ring_slot,       // [src_ring_cap, head_dim]
    uint16_t* dst_prefill_ring,          // [dst_ring_cap, head_dim]
    int start_pos,
    int copy_prev,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim,
    ds_stream_t stream);

int ds_prefill_window_kv_commit_bf16(
    const uint16_t* src_prefill_ring,    // [src_ring_cap, head_dim]
    uint16_t* dst_ring_slot,             // [dst_ring_cap, head_dim]
    int start_pos,
    int n_tokens,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim,
    ds_stream_t stream);

int ds_add_f32_to_bf16_inplace(
    uint16_t* dst_bf16,
    const float* src_f32,
    int n_elems,
    ds_stream_t stream);

int ds_add_uva_f32_inplace(
    float* dst_f32,
    const float* src_uva_f32,
    int n_elems,
    ds_stream_t stream);

int ds_moe_lookahead_select_cold_topk(
    const float* gate_logits,
    const float* gate_bias,
    const uint64_t* expert_hbm_mask,
    const DsMxfp4ExpertPtrs* experts,
    int32_t* d_lookahead_meta_uva,
    int batch_size,
    int max_k,
    ds_stream_t stream);

int ds_bf16_add_inplace(
    uint16_t* dst,
    const uint16_t* src,
    int n_elems,
    ds_stream_t stream);

// SM103 cuBLASLt 13.3 tcgen05 MXFP8 (5.7 TB/s) & BF16 (6.5 TB/s) Tensor Core GEMM
typedef struct {
    const uint8_t* w13;             // [2 * inter_dim, hidden_dim/2] stacked w1+w3 FP4
    const uint8_t* w13_scale_ue4m3; // Blackwell 128x4 swizzled shifted UE4M3
    const uint8_t* w2;              // [hidden_dim, inter_dim/2] FP4
    const uint8_t* w2_scale_ue4m3;  // Blackwell 128x4 swizzled shifted UE4M3
    int is_hbm;
} DsNvfp4ExpertPtrs;

int ds_swiglu_stacked_bf16(
    const uint16_t* w13_out,
    uint16_t* out_bf16,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);
int ds_swiglu_stacked_mxfp8_aux(
    const uint16_t* w13_out,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);
int ds_swiglu_stacked_wht16_nvfp4_aux(
    const uint16_t* w13_out,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);
int ds_cublaslt_init(void);
void ds_cublaslt_set_allow_autotune(int allow);
size_t ds_fp8_swizzled_scale_bytes(int n, int k);
size_t ds_fp4_ue4m3_swizzled_scale_bytes(int n, int k);
size_t ds_nvfp4_swizzled_scale_bytes(int n, int k);
int ds_extract_fp8_kslice_and_swizzle(
    const void* w_src,
    const void* s_src,
    void* w_dst,
    void* s_sw_dst,
    int n,
    int k_full,
    int k_start,
    int k_len,
    ds_stream_t stream);
int ds_extract_fp8_w13_slice_and_swizzle(
    const void* w13_src,
    const void* s13_src,
    void* w_dst,
    void* s_sw_dst,
    int inter_full,
    int k,
    int inter_start,
    int inter_len,
    ds_stream_t stream);
int ds_swizzle_fp8_blk32_scales(
    const uint8_t* src_blk32,
    uint8_t* dst_swizzled,
    int n,
    int k,
    ds_stream_t stream);
int ds_cublaslt_mxfp8_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_cublaslt_mxfp8_gemm_bf16_prequant(
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_cublaslt_mxfp8_gemm_bf16_raw_mxfp8(
    const uint8_t* a_fp8_raw,
    const uint8_t* a_sf_raw,
    const uint8_t* w_fp8,
    const uint8_t* w_sf_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
    const uint16_t* a_bf16,
    int in_stride,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream);
int ds_cublaslt_rmsnorm_mxfp8_gemm_bf16(
    const uint16_t* a_bf16,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream);

int ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_aux(
    const uint16_t* a_bf16,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream);

int ds_cublaslt_mxfp8_gemm_bf16_aux(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);
int ds_cublaslt_mxfp8_gemm_bf16_moe_prequant_aux(
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);
int ds_cublaslt_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream);
int ds_cublaslt_bf16_gemm_f32_strided_add(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    int ldc,
    ds_stream_t stream);
int ds_swizzle_mxfp4_ue8m0_to_ue4m3(
    const uint8_t* src_ue8m0,
    uint8_t* dst_swizzled,
    int n,
    int k,
    ds_stream_t stream);
int ds_pack_bf16_to_mxfp4_swizzled(
    const uint16_t* w_bf16,
    uint8_t* w_mxfp4,
    uint8_t* w_scale_swizzled,
    int n,
    int k,
    ds_stream_t stream);
int ds_sm120_mxfp4_smallm_gemm_f32(
    const uint16_t* a_bf16,
    const uint8_t* b_mxfp4,
    const uint8_t* b_scale_swizzled,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream);
int ds_cublaslt_nvfp4_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp4,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);
// Wave 59 Moonshot B: Native SM120 cuBLASLt WHT-16 NVFP4 Dense GEMM
int ds_bf16_to_wht16_nvfp4_swizzled_sm120(
    const uint16_t* a_bf16,
    uint8_t* dst_nvfp4,
    uint8_t* dst_sf_swizzled,
    int m,
    int k,
    float scale_mult,
    ds_stream_t stream);
int ds_mxfp8_to_wht16_nvfp4_swizzled_sm120(
    const uint8_t* src_fp8,
    const uint8_t* src_sf_ue8m0,
    uint8_t* dst_nvfp4,
    uint8_t* dst_sf_swizzled,
    int n,
    int k,
    int row_blk32,
    float scale_mult,
    ds_stream_t stream);
int ds_cublaslt_nvfp4_gemm_bf16_prequant(
    const uint8_t* a_fp4,
    const uint8_t* a_scale_ue4m3_swizzled,
    const uint8_t* b_fp4,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float alpha,
    ds_stream_t stream);
int ds_cublaslt_wht16_nvfp4_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp4_wht16,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float alpha,
    ds_stream_t stream);
int ds_cublaslt_wht16_nvfp4_gemm_bf16_aux(
    const uint16_t* a_bf16,
    const uint8_t* b_fp4_wht16,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float alpha,
    ds_stream_t stream);
int ds_cublaslt_nvfp4_gemm_bf16_prequant_aux(
    const uint8_t* b_fp4_wht16,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float alpha,
    ds_stream_t stream);
int ds_cublaslt_wht16_nvfp4_gemm_bf16_moe_prequant_aux(
    const uint8_t* b_fp4_wht16,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float alpha,
    ds_stream_t stream);
int ds_cublaslt_rmsnorm_wht16_nvfp4_gemm_bf16_strided(
    const uint16_t* a_bf16,
    int in_stride,
    const uint16_t* norm_w,
    const uint8_t* b_fp4_wht16,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    float alpha,
    ds_stream_t stream);
int ds_cublaslt_moe_nvfp4_forward(
    const uint16_t* a_bf16,
    const DsNvfp4ExpertPtrs* host_experts,
    const int32_t* host_moe_indices,
    const float* host_moe_weights,
    float* sub_out_f32,
    uint16_t* dst_add_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t main_stream);
int ds_cublaslt_grouped_wo_a_mxfp8(
    const uint16_t* o_bf16,
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream);
int ds_cublaslt_grouped_wo_a_wht16_nvfp4(
    const uint16_t* attn_out_bf16,
    const uint8_t* wo_a_nvfp4,
    const uint8_t* wo_a_sf_swizzled,
    uint16_t* o_lat_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    float alpha,
    ds_stream_t stream);
int ds_cublaslt_grouped_wo_a_wht16_nvfp4_prequant(
    const uint8_t* wo_a_nvfp4,
    const uint8_t* wo_a_sf_swizzled,
    uint16_t* o_lat_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    float alpha,
    ds_stream_t stream);

int ds_argmax_f32(
    const float* logits, // [M, vocab]
    uint32_t* out_ids,   // [M]
    int m,
    int vocab,
    ds_stream_t stream);

int ds_sample_top_p_f32(
    const float* logits, // [M, vocab]
    const float* temps,  // [M]
    const float* top_ps, // [M]
    const float* rng_u,  // [M] uniform in [0, 1)
    uint32_t* out_ids,   // [M]
    int m,
    int vocab,
    ds_stream_t stream);

int ds_dspark_markov_add_sample_save_meta_f32(
    float* logits_row,           // [vocab] updated in-place with Markov bigram
    const uint16_t* m_embed,     // [vocab, rank] BF16
    const uint16_t* m_head,      // [vocab, rank] BF16
    const uint32_t* prev_tok_ptr,// [1]
    const float* temp_ptr,       // [1]
    const float* top_p_ptr,      // [1]
    const float* rng_u_ptr,      // [1]
    uint32_t* out_tok_ptr,       // [1]
    int vocab,
    int rank,
    int save_meta_slot,          // >= 0 saves DsDistMeta to g_mb_ws->meta[save_meta_slot]
    ds_stream_t stream);

int ds_dspark_markov_add_sample_save_meta_batch_f32(
    float* logits_base,          // [n_streams, row_stride] updated in-place with Markov bigram
    const uint16_t* m_embed,     // [vocab, rank] BF16
    const uint16_t* m_head,      // [vocab, rank] BF16
    const uint32_t* prev_toks,   // [n_streams * tok_stride]
    const float* temps,          // [n_streams]
    const float* top_ps,         // [n_streams]
    const float* rng_u,          // [n_streams * rng_stride]
    uint32_t* out_toks,          // [n_streams * tok_stride]
    int n_streams,
    int row_stride,
    int tok_stride,
    int rng_stride,
    int vocab,
    int rank,
    int save_meta_base,          // >= 0 saves stream s to g_mb_ws->meta[save_meta_base + s * save_meta_stride]
    int save_meta_stride,
    ds_stream_t stream);

int ds_dspark_markov_add_sample_f32(
    float* logits_row,           // [vocab] updated in-place with Markov bigram
    const uint16_t* m_embed,     // [vocab, rank] BF16
    const uint16_t* m_head,      // [vocab, rank] BF16
    const uint32_t* prev_tok_ptr,// [1]
    const float* temp_ptr,       // [1]
    const float* top_p_ptr,      // [1]
    const float* rng_u_ptr,      // [1]
    uint32_t* out_tok_ptr,       // [1]
    int vocab,
    int rank,
    ds_stream_t stream);

int ds_dspark_reject_sample_k_f32(
    const float* target_logits,  // [k_drafts + 1, vocab]
    const float* draft_logits,   // [k_drafts, vocab]
    const uint32_t* draft_ids,   // [k_drafts]
    const float* params,         // [8]: temp, top_p, u_acc[0..5], u_tail
    uint32_t* out_tokens,        // [k_drafts + 1]
    uint32_t* out_count,         // [1] in 1..=(k_drafts + 1)
    int k_drafts,                // 1..=5
    int vocab,
    ds_stream_t stream);

int ds_dspark_stash_draft_meta(
    int dst_base,
    int k_drafts,
    ds_stream_t stream);

int ds_dspark_reject_sample_k_reuse_f32(
    const float* target_logits,  // [k_drafts + 1, vocab]
    const float* draft_logits,   // [k_drafts, vocab]
    const uint32_t* draft_ids,   // [k_drafts]
    const float* params,         // [8]: temp, top_p, u_acc[0..5], u_tail
    uint32_t* out_tokens,        // [k_drafts + 1]
    uint32_t* out_count,         // [1] in 1..=(k_drafts + 1)
    int k_drafts,                // 1..=5
    int draft_meta_base,         // slot base in g_mb_ws->meta[12..31]
    int vocab,
    ds_stream_t stream);

int ds_apply_logit_mask_f32(
    float* logits,
    const uint32_t* mask_bits,
    int m,
    int vocab,
    ds_stream_t stream);

int ds_dspark_reject_sample_f32(
    const float* target_logits,  // [6, vocab]
    const float* draft_logits,   // [5, vocab]
    const uint32_t* draft_ids,   // [5]
    const float* params,         // [8]: temp, top_p, u_acc[0..5], u_tail
    uint32_t* out_tokens,        // [6]
    uint32_t* out_count,         // [1] in 1..=6
    int vocab,
    ds_stream_t stream);

int ds_dspark_reject_sample_reuse_k_f32(
    const float* target_logits,  // [k_drafts + 1, vocab]
    const float* draft_logits,   // [k_drafts, vocab]
    const uint32_t* draft_ids,   // [k_drafts]
    const float* params,         // [10]: temp, top_p, u_acc[0..7], u_tail
    uint32_t* out_tokens,        // [k_drafts + 1]
    uint32_t* out_count,         // [1] in 1..=(k_drafts + 1)
    int k_drafts,
    int vocab,
    ds_stream_t stream);

int ds_dspark_reject_sample_b6_reuse_f32(
    const float* target_logits,  // [6, vocab]
    const float* draft_logits,   // [5, vocab]
    const uint32_t* draft_ids,   // [5]
    const float* params,         // [8]: temp, top_p, u_acc[0..5], u_tail
    uint32_t* out_tokens,        // [6]
    uint32_t* out_count,         // [1] in 1..=6
    int vocab,
    ds_stream_t stream);

int ds_cublaslt_bf16_gemm_bf16(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_vision_add_bias_bf16(uint16_t* x, const uint16_t* bias, int n, int d, ds_stream_t stream);
int ds_vision_add_residual_bf16(uint16_t* dst, const uint16_t* src, int total, ds_stream_t stream);
int ds_vision_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out, int n, int d, float eps, ds_stream_t stream);
int ds_vision_rope_2d_split_qkv_bf16(
    const uint16_t* qkv, uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    int n_h, int n_w, int n_heads, int head_dim, float theta, ds_stream_t stream);
int ds_vision_sdpa_bidirectional_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int n, int n_heads, float scale, ds_stream_t stream);
int ds_vision_swiglu_bf16(const uint16_t* inp, uint16_t* out, int n, int inter, ds_stream_t stream);
int ds_vision_gelu_bf16(uint16_t* x, int total, ds_stream_t stream);
int ds_vision_unfold_3x3_bf16(const uint16_t* x, uint16_t* out, int n_h, int n_w, int d, int r, ds_stream_t stream);
int ds_vision_inject_hc_bf16(
    uint16_t* h_hc, const uint16_t* aligner, const uint16_t* img_start, const uint16_t* img_end,
    const uint16_t* img_nl, const uint8_t* types, const int32_t* img_idxs,
    int chunk_offset, int span_len, int d, int hc_mult, ds_stream_t stream);

int ds_dspark_confidence_hc_f32(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* markov_embed,
    const uint32_t* prev_tok_ids,
    const uint16_t* conf_weight,
    float* out_conf,
    int k_steps,
    int hidden,
    int hc_mult,
    int markov_rank,
    int vocab,
    float temperature,
    ds_stream_t stream);

int ds_dspark_confidence_hc_batch_f32(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* markov_embed,
    const uint32_t* prev_tok_ids,
    const uint16_t* conf_weight,
    float* out_conf,
    int n_streams,
    int k_steps,
    int block_size,
    int prev_tok_stride,
    int hidden,
    int hc_mult,
    int markov_rank,
    int vocab,
    float temperature,
    ds_stream_t stream);
int ds_dspark_gather_markov_embed_bf16(
    const uint16_t* m_embed,
    const uint32_t* prev_toks,
    uint16_t* out_emb,
    int n_streams,
    int tok_stride,
    int full_vocab,
    int m_rank,
    ds_stream_t stream);
int ds_gather_rows_bf16(
    const uint16_t* src_bf16,
    const uint32_t* row_indices,
    uint16_t* dst_bf16,
    int n_rows,
    int n_pad_rows,
    int dim,
    ds_stream_t stream);
int ds_compact_strided_rows_bf16(
    const uint16_t* src,
    uint16_t* dst,
    int n_streams,
    int src_stride,
    int dst_stride,
    int hidden_dim,
    ds_stream_t stream);

// Certified-exact SM103 progressive Q8_0 coarse + exact BF16 refine LM head readout.
int ds_progressive_lm_head_pack_bf16(
    const uint16_t* w_bf16,      // [vocab, hidden] native BF16 weights (untouched)
    uint8_t* w_q8,               // [vocab, hidden] biased u8 (s8 + 128) coarse codes
    uint16_t* w_scale,           // [vocab, hidden / 32] FP16 per-32-group scales
    float* w_row_rad,            // [vocab] certified Cauchy-Schwarz L2 residual norm
    int vocab,
    int hidden,
    ds_stream_t stream);

int ds_progressive_lm_head_select_bf16(
    const uint16_t* x_bf16,      // [m, hidden] BF16 post-norm activations (m in 1..=8)
    const uint16_t* w_bf16,      // [vocab, hidden] native BF16 weights
    const uint8_t* w_q8,         // [vocab, hidden] biased u8 coarse weights
    const uint16_t* w_scale,     // [vocab, hidden / 32] FP16 group scales
    const float* w_row_rad,      // [vocab] certified L2 residual norms
    float* ws_x_norm,            // [m] workspace: activation L2 norms
    float* ws_x_scale,           // [m] workspace: unused (reserved, kept for ABI stability)
    uint32_t* ws_floor_key,      // [m] workspace: ordered-float certified floor keys
    float* ws_ub,                // [m, vocab] workspace: per-vocab certified upper bounds
    uint32_t* ws_cand_ids,       // [m, max_cands] workspace: surviving vocab IDs
    uint32_t* ws_cand_count,     // [m] workspace: surviving count per row
    uint32_t* out_tokens,        // [m] exact argmax or exact Gumbel-max token IDs
    float* out_logits,           // [m] exact BF16 dot-product logit of out_tokens[m] (nullable)
    int m,
    int vocab,
    int hidden,
    int max_cands,
    float temperature,
    uint64_t rng_seed,
    ds_stream_t stream);

// Certified-exact SM103 Blackwell tcgen05 Tensor-Core MXFP8 coarse + exact BF16 refine LM head.
int ds_progressive_lm_head_pack_mxfp8_bf16(
    const uint16_t* w_bf16,      // [vocab, hidden] native BF16 weights (untouched)
    uint8_t* w_mxfp8,            // [vocab, hidden] FP8-E4M3FN coarse weights
    uint8_t* w_scale_swizzled,   // [pad_vocab * pad_k] Blackwell 128x4 swizzled UE8M0 scales
    float* w_row_meta,           // [vocab * 2] interleaved (||w - w_hat||_2, ||w_hat||_2)
    int vocab,
    int hidden,
    ds_stream_t stream);

int ds_progressive_lm_head_select_mxfp8_bf16(
    const uint16_t* x_bf16,      // [m, hidden] BF16 post-norm activations (m in 1..=16)
    const uint16_t* w_bf16,      // [vocab, hidden] native BF16 weights
    const uint8_t* w_mxfp8,      // [vocab, hidden] FP8-E4M3FN coarse weights
    const uint8_t* w_scale_swizzled, // [pad_vocab * pad_k] swizzled UE8M0 scales
    const float* w_row_meta,     // [vocab * 2] interleaved (||w - w_hat||_2, ||w_hat||_2)
    float* ws_x_norm,            // [m] workspace: exact activation L2 norms
    float* ws_x_err,             // [m] workspace: exact activation MXFP8 quantization error L2 norms
    uint32_t* ws_floor_key,      // [m] workspace: ordered-float certified floor keys
    uint16_t* ws_coarse_bf16,    // [m, vocab] workspace: cuBLASLt MXFP8 coarse BF16 logits
    uint32_t* ws_cand_ids,       // [m, max_cands] workspace: surviving vocab IDs
    uint32_t* ws_cand_count,     // [m] workspace: surviving count per row
    uint32_t* out_tokens,        // [m] exact argmax or exact Gumbel-max token IDs
    float* out_logits,           // [m] exact BF16 dot-product logit of out_tokens[m] (nullable)
    int m,
    int vocab,
    int hidden,
    int max_cands,
    float temperature,
    uint64_t rng_seed,
    ds_stream_t stream);

// Native SM120 Multi-GPU Discovery & Direct PCIe Gen 5 P2P Collectives (arbitrary N = 1..16 GPUs)
int ds_cuda_discover_sm120_gpus(int* out_gpu_ids, int max_gpus, int* out_n_gpus);
int ds_cuda_set_device(int dev_id);
int ds_cuda_device_mem_info(int dev_id, size_t* out_free_bytes, size_t* out_total_bytes);
int ds_cuda_malloc_host_portable(void** ptr, size_t bytes);
int ds_p2p_init_mesh(const int* dev_ids, int n_gpus, size_t max_bytes_per_peer);
int ds_p2p_allreduce_bf16(
    int rank,
    const uint16_t* src_bf16,
    uint16_t* dst_bf16,
    int n_elems,
    ds_stream_t stream);
int ds_p2p_allreduce_add_f32_to_bf16(
    int rank,
    const uint16_t* src_bf16,
    const float* src_f32,
    uint16_t* dst_bf16,
    int n_elems,
    ds_stream_t stream);
#define DS_P2P_EPILOGUE_MAX_GPUS 16

typedef struct {
    int rank;
    int n_gpus;
    uint8_t* peer_recv[DS_P2P_EPILOGUE_MAX_GPUS][2];
    uint32_t* peer_flags[DS_P2P_EPILOGUE_MAX_GPUS];
    uint32_t* my_ctrl;
    size_t peer_stride_bytes;
} DsP2pEpilogueArgs;

int ds_p2p_get_epilogue_args(int rank, DsP2pEpilogueArgs* out);

uint32_t* ds_p2p_get_w2_ctrl_ptr(int rank);
int ds_p2p_allreduce_hc_post_norm_5120_bf16(
    int rank,
    const uint16_t* src_bf16,
    const float* src_f32,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    int topk,
    int n_loaded_experts,
    int src_mode,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    int n_tokens,
    int out_extra,
    float eps,
    ds_stream_t stream);
int ds_p2p_allreduce_f32_inplace(
    int rank,
    float* buf_f32,
    int n_elems,
    ds_stream_t stream);
int ds_p2p_argmax_reduce(
    int rank,
    float* vals,
    uint32_t* ids,
    int m,
    ds_stream_t stream);
int ds_p2p_register_rank0_logits(int slot_id, float* rank0_ptr);
int ds_p2p_gather_vocab_f32(
    int rank,
    int slot_id,
    const float* local_logits,
    int m,
    int vocab_off,
    int local_vocab,
    int total_vocab,
    ds_stream_t stream);
int ds_p2p_sharded_argmax_f32(
    int rank,
    const float* local_logits,
    uint32_t* out_ids,
    int m,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream);
int ds_p2p_sharded_argmax_strided_f32(
    int rank,
    const float* local_logits,
    uint32_t* out_ids,
    int m,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream);
int ds_p2p_sharded_sample_f32(
    int rank,
    const float* local_logits,
    const float* inv_temps,
    const uint64_t* rng_seeds,
    uint32_t* out_ids,
    int m,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream);
int ds_p2p_dspark_markov_sharded_argmax_f32(
    int rank,
    const float* local_logits,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_toks,
    uint32_t* out_toks,
    int n_streams,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    ds_stream_t stream);
int ds_p2p_dspark_markov_sharded_argmax_ex_f32(
    int rank,
    const float* local_logits,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_toks,
    uint32_t* out_toks,
    int n_streams,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    int markov_sharded,
    ds_stream_t stream);
int ds_p2p_sharded_markov_sample_gumbel_f32(
    int rank,
    float* local_logits,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_toks,
    const float* temperatures,
    const uint64_t* rng_seeds,
    uint32_t* out_toks,
    float* out_q_probs,
    int n_streams,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    int markov_sharded,
    ds_stream_t stream);
int ds_p2p_sharded_sample_top_p_f32(
    int rank,
    const float* local_logits,
    const float* inv_temps,
    const float* top_ps,
    const uint64_t* rng_seeds,
    uint32_t* out_ids,
    int m,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream);
int ds_p2p_sharded_markov_sample_top_p_f32(
    int rank,
    float* local_logits,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_toks,
    const float* temperatures,
    const float* top_ps,
    const uint64_t* rng_seeds,
    uint32_t* out_toks,
    float* out_q_probs,
    float* out_q_meta_3f,
    int q_meta_stride,
    int n_streams,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    int markov_sharded,
    ds_stream_t stream);
int ds_p2p_sharded_reject_verify_chained_top_p_f32(
    int rank,
    const float* target_local_logits,
    const float* draft_local_logits,
    const uint32_t* draft_ids,
    const float* draft_q_probs,
    const uint32_t* dspark_k_limits,
    const float* temperatures,
    const float* top_ps,
    const float* draft_q_meta_3f,
    const uint64_t* rng_seeds,
    uint32_t* out_tokens,
    uint32_t* out_counts,
    int n_streams,
    int k_steps,
    int draft_k_stride,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream);
int ds_p2p_sharded_reject_verify_top_p_f32(
    int rank,
    const float* target_local_logits,
    const float* draft_local_logits,
    const uint32_t* draft_ids,
    const float* draft_q_probs,
    const float* temperatures,
    const float* top_ps,
    const float* draft_q_meta_3f,
    const uint64_t* rng_seeds,
    uint32_t* out_tokens,
    uint32_t* out_counts,
    int n_streams,
    int k_steps,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream);
int ds_p2p_sharded_reject_verify_f32(
    int rank,
    const float* target_local_logits,
    const float* draft_local_logits,
    const uint32_t* draft_ids,
    const float* draft_q_probs,
    const float* temperatures,
    const uint64_t* rng_seeds,
    uint32_t* out_tokens,
    uint32_t* out_counts,
    int n_streams,
    int k_steps,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream);
int ds_p2p_sharded_reject_verify_pass1_f32(
    int rank,
    const float* target_local_logits,
    float* stash_target_logits,
    const uint32_t* draft_ids,
    const float* draft_q_probs,
    const uint32_t* dspark_k_limits,
    const float* temperatures,
    const float* top_ps,
    const uint64_t* rng_seeds,
    uint32_t* out_tokens,
    uint32_t* out_counts,
    int n_streams,
    int k_steps,
    int draft_k_stride,
    int stash_off,
    int stash_cap,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream);
int ds_p2p_sharded_reject_verify_pass1_bf16(
    int rank,
    const uint16_t* target_local_logits_bf16,
    float* stash_target_logits,
    const uint32_t* draft_ids,
    const float* draft_q_probs,
    const uint32_t* dspark_k_limits,
    const float* temperatures,
    const float* top_ps,
    const uint64_t* rng_seeds,
    uint32_t* out_tokens,
    uint32_t* out_counts,
    int n_streams,
    int k_steps,
    int draft_k_stride,
    int stash_off,
    int stash_cap,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream);
int ds_p2p_sharded_reject_verify_pass2_f32(
    int rank,
    const float* stash_target_logits,
    const float* draft_local_logits,
    const uint32_t* rej_steps,
    const float* temperatures,
    const float* top_ps,
    const float* rej_q_meta_3f,
    const uint64_t* rng_seeds,
    uint32_t* out_rej_tokens,
    int n_rej,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream);
int ds_p2p_dspark_markov_extract_topk_f32(
    const float* local_logits,
    uint64_t* out_topk_pairs,
    int n_rows,
    int row_stride,
    int local_vocab,
    int topk,
    ds_stream_t stream);
int ds_p2p_dspark_markov_extract_topk_bf16(
    const uint16_t* local_logits_bf16,
    uint64_t* out_topk_pairs,
    int n_rows,
    int row_stride,
    int local_vocab,
    int topk,
    ds_stream_t stream);
int ds_p2p_dspark_markov_step_topk_argmax_f32(
    int rank,
    const uint64_t* topk_pairs,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_toks,
    uint32_t* out_toks,
    int n_streams,
    int pair_row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    int topk,
    int markov_sharded,
    ds_stream_t stream);
int ds_p2p_progressive_lm_head_select_mxfp8_bf16(
    int my_rank,
    int vocab_off,
    int local_vocab,
    int m,
    int hidden,
    const uint16_t* h_bf16,
    const uint16_t* w_bf16_shard,
    const uint8_t* w_mxfp8_shard,
    const uint8_t* w_sf_shard,
    const float* w_row_meta_shard,
    uint8_t* ws_x_mxfp8,
    uint8_t* ws_x_sf,
    float* ws_x_meta,
    uint16_t* ws_coarse_bf16,
    uint32_t* ws_cand_ids,
    uint32_t* ws_cand_count,
    uint32_t* ws_floor_key,
    int max_cands,
    const float* inv_temps,
    const uint64_t* rng_seeds,
    uint32_t* out_ids,
    ds_stream_t stream);
int ds_p2p_allgather_small_f32(
    int rank,
    const float* local_src,
    float* global_dst,
    const int* rank_elem_counts,
    ds_stream_t stream);
int ds_p2p_allgather_var_bf16(
    int rank,
    const uint16_t* local_src,
    uint16_t* global_dst,
    const int* rank_token_counts,
    int hidden_dim,
    ds_stream_t stream);
int ds_p2p_allgather_var_bytes(
    int rank,
    const uint8_t* local_src,
    uint8_t* global_dst,
    const int* rank_token_counts,
    int row_bytes,
    ds_stream_t stream);
int ds_p2p_allgather_var_bytes_strided(
    int rank,
    const uint8_t* local_src,
    uint8_t* global_dst,
    const int* rank_dst_tok_offsets,
    const int* rank_token_counts,
    int row_bytes,
    ds_stream_t stream);
int ds_p2p_reducescatter_var_add_f32_to_bf16(
    int rank,
    uint16_t* work_bf16,
    const float* src_f32,
    uint16_t* local_dst,
    const int* rank_token_counts,
    int hidden_dim,
    ds_stream_t stream);

int ds_p2p_reducescatter_var_colslice_add_f32_to_bf16(
    int rank,
    uint16_t* work_bf16,
    const float* src_f32,
    uint16_t* local_dst,
    const int* rank_token_counts,
    int hidden_dim,
    int col_off,
    int col_len,
    ds_stream_t stream);

int ds_p2p_reducescatter_var_colslice_add_f32_to_bf16_zero_f32(
    int rank,
    uint16_t* work_bf16,
    float* src_f32,
    uint16_t* local_dst,
    const int32_t* rank_token_counts,
    int hidden_dim,
    int col_off,
    int col_len,
    int zero_src_f32,
    ds_stream_t stream);

int ds_p2p_reducescatter_var_colslice_add_f32_shared_to_bf16_zero(
    int rank,
    uint16_t* work_bf16,
    float* src_f32,
    const uint16_t* local_shared_bf16,
    uint16_t* local_dst,
    const int32_t* rank_token_counts,
    int hidden_dim,
    int col_off,
    int col_len,
    int zero_src_f32,
    ds_stream_t stream);

void ds_p2p_set_rs_mode_override(int ce_mode, int ring_fmt);

int ds_p2p_reducescatter_var_q8_bf16_zero_f32(
    int rank,
    uint16_t* work_bf16,
    float* src_f32,
    uint16_t* local_dst,
    const int32_t* rank_counts,
    int hidden_dim,
    int zero_src_f32,
    ds_stream_t stream);

int ds_p2p_reducescatter_var_bf16_zero_f32(
    int rank,
    uint16_t* work_bf16,
    float* src_f32,
    uint16_t* local_dst,
    const int32_t* rank_counts,
    int hidden_dim,
    int zero_src_f32,
    ds_stream_t stream);

int ds_p2p_reducescatter_var_ring_tiled_add_f32_to_bf16(
    int rank,
    uint16_t* work_bf16,
    float* src_f32,
    uint16_t* local_dst,
    const int32_t* rank_token_counts,
    const int32_t* group_ws,
    int hidden_dim,
    int n_slices,
    int signals_per_tile,
    int zero_src_f32,
    ds_stream_t stream);

int ds_p2p_scatter_mla_mxfp8(
    int rank,
    int owner_rank,
    const int* g_starts,
    const int* g_counts,
    int m,
    int group_in_dim,
    ds_stream_t stream);

int ds_p2p_gather_q_bf16(
    int rank,
    int owner_rank,
    const uint16_t* local_q_bf16,
    uint16_t* owner_q_full_bf16,
    const int* h_starts,
    const int* h_counts,
    int m,
    int total_heads,
    int head_dim,
    ds_stream_t stream);

#ifdef __cplusplus
}
#endif
