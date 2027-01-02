#include "ds_common.cuh"
#include "ds_kernels.h"
#include <cuda_fp8.h>
#include <stddef.h>
#include <stdlib.h>

extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);

static constexpr int MLA_MAX_TOTAL_SPLITS = 768;
static constexpr int MLA_CASCADE_MAX_SCHED = 2560; // 4 * 640 max entries -> guaranteed overflow-free!
static constexpr int MLA_GROUPQ_MAX_PRESCHED_GROUPS = 520; // Covers m <= 2,048 (512 groups + 2-half Attn/AG split, ~5.35 MiB/GPU)

struct alignas(16) MlaGroupQPreSchedEntry {
    uint32_t sched_packed[MLA_CASCADE_MAX_SCHED]; // 10,240 B
    int32_t  q_slot[4];                           //     16 B
    int32_t  q_pos[4];                            //     16 B
    int32_t  n_sched;                             //      4 B
    int32_t  _pad[3];                             //     12 B
};                                                // 10,288 B (16B aligned)

static float* g_mla_split_o_arr[DS_MAX_GPUS] = {};    // [MLA_MAX_TOTAL_SPLITS, 64, 512]
static float2* g_mla_split_ml_arr[DS_MAX_GPUS] = {};  // [MLA_MAX_TOTAL_SPLITS, 64]
static MlaGroupQPreSchedEntry* g_mla_groupq_presched_arr[DS_MAX_GPUS] = {};
#define g_mla_split_o (g_mla_split_o_arr[ds_cur_dev()])
#define g_mla_split_ml (g_mla_split_ml_arr[ds_cur_dev()])
#define g_mla_groupq_presched (g_mla_groupq_presched_arr[ds_cur_dev()])

static inline void ensure_mla_split_ws() {
    int dev = ds_cur_dev();
    if (!g_mla_split_o_arr[dev]) {
        cudaMalloc(&g_mla_split_o_arr[dev], static_cast<size_t>(MLA_MAX_TOTAL_SPLITS) * 64 * 512 * sizeof(float));
        cudaMalloc(&g_mla_split_ml_arr[dev], static_cast<size_t>(MLA_MAX_TOTAL_SPLITS) * 64 * sizeof(float2));
    }
    if (!g_mla_groupq_presched_arr[dev]) {
        cudaMalloc(
            &g_mla_groupq_presched_arr[dev],
            static_cast<size_t>(MLA_GROUPQ_MAX_PRESCHED_GROUPS) * sizeof(MlaGroupQPreSchedEntry));
    }
}

static inline void ensure_mla_smem_attr(const void* kernel_ptr, int max_bytes) {
    static const void* seen[DS_MAX_GPUS][32] = {};
    static int n_seen[DS_MAX_GPUS] = {};
    int dev = ds_cur_dev();
    for (int i = 0; i < n_seen[dev]; ++i) {
        if (seen[dev][i] == kernel_ptr) return;
    }
    cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, max_bytes);
    if (n_seen[dev] < 32) seen[dev][n_seen[dev]++] = kernel_ptr;
}

__device__ __forceinline__ void mla_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t mla_apply_rope_u32(uint32_t u, float c, float s) {
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f = __bfloat1622float2(b2);
    __nv_bfloat162 r = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void mla_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void mla_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void mla_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ float2 attn_fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dc = *reinterpret_cast<const uint64_t*>(&c);
    uint64_t dd;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(dd) : "l"(da), "l"(db), "l"(dc));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 attn_mul_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 attn_add_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("add.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ size_t mla_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int r_in = r & 127;
    int cb = c >> 2;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

// Wave 68B: Tiny 1-CTA helper writing unit scale 0x38 (1.0) into Blackwell 128x4 swizzled
// NVFP4 scale padding rows `m..pad_m` so cuBLASLt never reads stale NaN (0x7F) bytes.
__global__ void __launch_bounds__(256, 4) mla_fill_nvfp4_pad_sf_kernel(
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int pad_m,
    int o_groups,
    int pad_k16) {
    const int pad_rows = pad_m - m;
    const int k4 = pad_k16 >> 2;
    const size_t per_g_sf = static_cast<size_t>(pad_m) * static_cast<size_t>(pad_k16);
    const size_t total =
        static_cast<size_t>(o_groups) * static_cast<size_t>(pad_rows) * static_cast<size_t>(k4);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += stride) {
        const int c4 = static_cast<int>(idx % static_cast<size_t>(k4));
        const size_t rem = idx / static_cast<size_t>(k4);
        const int dr = static_cast<int>(rem % static_cast<size_t>(pad_rows));
        const int g = static_cast<int>(rem / static_cast<size_t>(pad_rows));
        const int r = m + dr;
        uint8_t* dst_sf = o_sf_grouped + static_cast<size_t>(g) * per_g_sf;
        *reinterpret_cast<uint32_t*>(dst_sf + mla_swizzle_sf_idx(r, c4 << 2, pad_k16)) =
            0x38383838u;
    }
}

static inline cudaError_t launch_mla_nvfp4_pad_sf_if_needed(
    uint8_t* dst_sf,
    int m,
    int n_heads,
    int head_dim,
    int o_groups,
    cudaStream_t st) {
    if ((m & 127) == 0 || m <= 0 || o_groups <= 0) return cudaSuccess;
    const int pad_m = ((m + 127) / 128) * 128;
    const int heads_per_g = n_heads / o_groups;
    const int group_in_dim = heads_per_g * head_dim;
    const int k_blks16 = group_in_dim >> 4;
    const int pad_k16 = ((k_blks16 + 3) / 4) * 4;
    mla_fill_nvfp4_pad_sf_kernel<<<1, 256, 0, st>>>(dst_sf, m, pad_m, o_groups, pad_k16);
    return cudaGetLastError();
}

// Wave 68B: Warp-cooperative WHT-16 + UE4M3/E2M1 NVFP4 emit when each lane holds 8 contiguous
// elements (`vv[0..7]`): 2 consecutive lanes (`lane & ~1`, `+1`) form 1 exact 16-element WHT-16
// block (stages 1..3 local, stage 4 via one `__shfl_xor_sync(..., 1)` + `* 0.25f`).
__device__ __forceinline__ void mla_emit_warp_8elem_wht16_nvfp4(
    const float vv[8],
    int half_off,
    int lane,
    int m_idx,
    int h_in_g,
    int head_dim,
    int pad_k16,
    uint8_t* dst_fp4,
    uint8_t* dst_sf) {
    float w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = vv[i];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = w[i], b = w[i + 1];
        w[i] = a + b;
        w[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = w[i], b0 = w[i + 2];
        float a1 = w[i + 1], b1 = w[i + 3];
        w[i] = a0 + b0; w[i + 2] = a0 - b0;
        w[i + 1] = a1 + b1; w[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = w[j], b = w[j + 4];
        w[j] = a + b;
        w[j + 4] = a - b;
    }
    const bool is_odd = (lane & 1) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p = __shfl_xor_sync(0xFFFFFFFFu, w[j], 1);
        w[j] = (is_odd ? (p - w[j]) : (w[j] + p)) * 0.25f;
    }

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(w[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    uint8_t sf_u43 = 0u;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        int base_u8 = static_cast<int>(
            ds_f32_to_fp8_e4m3(fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f)));
        base_u8 = max(1, min(0x7E, base_u8));
        sf_u43 = static_cast<uint8_t>(base_u8);
        float real_s = ds_fp8_e4m3_to_f32(sf_u43);
        inv_s = (real_s > 0.0f) ? (1.0f / real_s) : 0.0f;
    }
    uint32_t q0 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(w[0] * inv_s, w[1] * inv_s));
    uint32_t q1 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(w[2] * inv_s, w[3] * inv_s));
    uint32_t q2 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(w[4] * inv_s, w[5] * inv_s));
    uint32_t q3 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(w[6] * inv_s, w[7] * inv_s));
    uint32_t packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    const int col = h_in_g * head_dim + half_off + lane * 8;
    *reinterpret_cast<uint32_t*>(dst_fp4 + (col >> 1)) = packed;
    if (!is_odd) {
        dst_sf[mla_swizzle_sf_idx(m_idx, col >> 4, pad_k16)] = sf_u43;
    }
}

// SM103 Zero-Barrier Warp-Split FlashAttention for DeepSeek-V4.1 Sparse MLA (H=64, D=512).
// Each of the 8 warps in a block independently holds all D=512 elements (16 elems/lane via 2x uint4!)
// in registers and runs online FlashAttention over 1/8th of topk with ZERO __syncthreads() in the loop!
// Only ONE shared-memory log-sum-exp merge runs across the 8 warps at the end + learned attn_sink.
static constexpr int MLA_WARPS = 8;

__device__ __forceinline__ const uint8_t* ds_attn_comp_row_u8(
    const uint8_t* __restrict__ comp_pool_u8,
    const int32_t* __restrict__ comp_pt_row,
    const uint8_t* __restrict__ comp_contig_seq_u8,
    int comp_idx) {
    if (comp_pt_row == nullptr) {
        return comp_contig_seq_u8 + static_cast<size_t>(comp_idx) * DS_COMP_KV_BYTES;
    }
    int phys_page = __ldg(comp_pt_row + (comp_idx >> DS_KV_PAGE_SHIFT));
    size_t phys_idx =
        (static_cast<size_t>(phys_page) << DS_KV_PAGE_SHIFT) + (comp_idx & DS_KV_PAGE_MASK);
    return comp_pool_u8 + phys_idx * DS_COMP_KV_BYTES;
}

// Wave 46B: Split raw-load + dequant helpers so multi-row QKV tile loaders can issue
// all page-table & GDDR7 `__ldg` loads in flight simultaneously before dequanting (100% bit-exact!).
__device__ __forceinline__ uint4 mla_dequant_win_mxfp8_bf16x8(uint2 p8, uint8_t sf_u8) {
    float sc = ue8m0_to_f32(sf_u8);
    float2 f0 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(p8.x & 0xFFFFu));
    float2 f1 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(p8.x >> 16));
    float2 f2 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(p8.y & 0xFFFFu));
    float2 f3 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(p8.y >> 16));
    __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&b0),
        *reinterpret_cast<const uint32_t*>(&b1),
        *reinterpret_cast<const uint32_t*>(&b2),
        *reinterpret_cast<const uint32_t*>(&b3));
}

__device__ __forceinline__ uint4 mla_dequant_comp_fp4_bf16x8(uint32_t p4, uint8_t sf_u8) {
    float sc = ds_fp8_e4m3_to_f32(sf_u8);
    return make_uint4(
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>(p4 & 0xFFu), sc),
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>((p4 >> 8) & 0xFFu), sc),
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>((p4 >> 16) & 0xFFu), sc),
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>((p4 >> 24) & 0xFFu), sc));
}

template <bool FUSED_ROPE, int OUT_FMT, bool DUAL_KV = false, int N_WARPS = MLA_WARPS, bool QKV = false>
__global__ void sparse_mla_attn_bf16_warp_split_kernel(
    const uint16_t* q_bf16,                    // [M, n_heads, 512]
    const void* __restrict__ kv_bf16_raw,      // BF16 or DeepInfer MXFP8 (528 B/tok)
    const void* __restrict__ comp_kv_base_raw, // BF16 or DeepInfer FP4-E4M3 (288 B/tok)
    const int32_t* __restrict__ seq_slots,     // [M] (when DUAL_KV)
    const float* __restrict__ attn_sink,       // [n_heads]
    const int32_t* __restrict__ topk_idxs,     // [M, topk]
    const float* __restrict__ cos_sin,         // [max_pos, rope_dim] (when FUSED_ROPE)
    const int32_t* __restrict__ pos_ids,       // [M] (when FUSED_ROPE)
    uint16_t* o_bf16,                          // [M, n_heads, 512] (when OUT_FMT == 0; may alias q_bf16)
    uint8_t* __restrict__ o_fp8_grouped,       // [o_groups, M, group_in_dim(/2)] (when OUT_FMT != 0)
    uint8_t* __restrict__ o_sf_grouped,        // [o_groups, pad_M * pad_K] (when OUT_FMT != 0)
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    int m_idx = blockIdx.x;
    int h_idx = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    ds_pdl_wait();

    // Special fast path for DeepSeek-V4.1 head_dim == 512 (16 BF16 = 2 uint4 per lane!)
    const uint4* q4 = reinterpret_cast<const uint4*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;

    // Load 16 Q elements per lane (2 x uint4) into registers
    float q_reg[16];
    float acc_o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

    uint4 qv0 = q4[lane];
    uint4 qv1 = q4[lane + 32];
    const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
    const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);
#pragma unroll
    // Preload RoPE cos/sin into registers for lanes 24..31 (dims 448..511 = last 64 dims!)
    float rc[4], rs[4];
    if constexpr (FUSED_ROPE) {
        if (lane >= 24) {
            int pos = pos_ids[m_idx];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim + (lane - 24) * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rc[j] = cs[j * 2];
                rs[j] = cs[j * 2 + 1];
            }
        }
    }

    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(q2_0[j]);
        float2 f1 = __bfloat1622float2(q2_1[j]);
        q_reg[j * 2] = f0.x;
        q_reg[j * 2 + 1] = f0.y;
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                float x0 = f1.x, x1 = f1.y;
                q_reg[8 + j * 2] = x0 * rc[j] - x1 * rs[j];
                q_reg[8 + j * 2 + 1] = x0 * rs[j] + x1 * rc[j];
            } else {
                q_reg[8 + j * 2] = f1.x;
                q_reg[8 + j * 2 + 1] = f1.y;
            }
        } else {
            q_reg[8 + j * 2] = f1.x;
            q_reg[8 + j * 2 + 1] = f1.y;
        }
    }

    float max_s = -1e30f;
    float sum_exp = 0.0f;

    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * head_dim;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * head_dim;
            comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
            if (comp_page_table != nullptr) {
                comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
            }
        }
    }

    // Each warp strides over topk independently -> ZERO __syncthreads() in loop!
    for (int t = warp; t < topk; t += N_WARPS) {
        int32_t kv_idx = __ldg(idx_row + t);
        if (kv_idx < 0) continue;

        uint4 kvv0, kvv1;
        if constexpr (QKV) {
            if constexpr (DUAL_KV) {
                if (kv_idx < window_size) {
                    const uint8_t* row = win_u8_seq + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                    kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                    kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
                } else {
                    const uint8_t* row = ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_idx - window_size);
                    kvv0 = ds_load_comp_fp4_as_bf16x8(row, lane);
                    kvv1 = ds_load_comp_fp4_as_bf16x8(row, lane + 32);
                }
            } else {
                const uint8_t* row = kv_u8 + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
            }
        } else {
            const uint16_t* kv_ptr;
            if constexpr (DUAL_KV) {
                if (kv_idx < window_size) {
                    kv_ptr = win_kv_seq + static_cast<size_t>(kv_idx) * head_dim;
                } else {
                    kv_ptr = comp_kv_seq + static_cast<size_t>(kv_idx - window_size) * head_dim;
                }
            } else {
                kv_ptr = kv_bf16 + static_cast<size_t>(kv_idx) * head_dim;
            }
            const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
            kvv0 = __ldg(kv4 + lane);
            kvv1 = __ldg(kv4 + lane + 32);
        }
        const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&kvv0);
        const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&kvv1);

        float2 kv_reg[8];
        float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(k2_0[j]);
            float2 f1 = __bfloat1622float2(k2_1[j]);
            kv_reg[j] = f0;
            kv_reg[4 + j] = f1;
            dot0 = attn_fma_f32x2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
            dot1 = attn_fma_f32x2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
        }

        // Warp-only butterfly reduction -> all 32 lanes get exact `sc` in 5 shuffle cycles!
        float2 dsum = attn_add_f32x2(dot0, dot1);
        float dot = dsum.x + dsum.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float sc = dot * softmax_scale;

        float new_max = fmaxf(max_s, sc);
        float scale_prev = expf(max_s - new_max);
        float p = expf(sc - new_max);
        sum_exp = sum_exp * scale_prev + p;
        max_s = new_max;

        float2 p2 = make_float2(p, p);
        float2 sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
            float2 nxt = attn_fma_f32x2(p2, kv_reg[i], attn_mul_f32x2(cur, sp2));
            acc_o[i * 2] = nxt.x;
            acc_o[i * 2 + 1] = nxt.y;
        }
    }

    // Merge the N_WARPS warps via exact online log-sum-exp in shared memory (8 KB for 4w, 16 KB for 8w)
    __shared__ float s_max[N_WARPS];
    __shared__ float s_sum[N_WARPS];
    __shared__ float s_out[N_WARPS][512];

    if (lane == 0) {
        s_max[warp] = max_s;
        s_sum[warp] = sum_exp;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_out[warp][lane * 8 + i] = acc_o[i];
        s_out[warp][(lane + 32) * 8 + i] = acc_o[8 + i];
    }
    __syncthreads();

    // Warp 0 reduces across all N_WARPS warps + adds attn_sink and writes final output
    if (warp == 0) {
        float g_max = -1e30f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            g_max = fmaxf(g_max, s_max[w]);
        }

        float w_scale[N_WARPS];
        float g_sum = expf(attn_sink[h_idx] - g_max);
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            float sc = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
            w_scale[w] = sc;
            g_sum += s_sum[w] * sc;
        }
        float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

        float v0[8], v1[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            int idx0 = lane * 8 + j * 2;
            int idx1 = (lane + 32) * 8 + j * 2;
#pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                float sc = w_scale[w];
                a0 = fmaf(sc, s_out[w][idx0], a0);
                a1 = fmaf(sc, s_out[w][idx0 + 1], a1);
                b0 = fmaf(sc, s_out[w][idx1], b0);
                b1 = fmaf(sc, s_out[w][idx1 + 1], b1);
            }
            v0[j * 2] = a0 * inv_sum;
            v0[j * 2 + 1] = a1 * inv_sum;
            float ob0 = b0 * inv_sum, ob1 = b1 * inv_sum;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    // Inverse RoPE (-s) on output dims 448..511 directly in registers!
                    float r0 = ob0 * rc[j] + ob1 * rs[j];
                    float r1 = -ob0 * rs[j] + ob1 * rc[j];
                    ob0 = r0;
                    ob1 = r1;
                }
            }
            v1[j * 2] = ob0;
            v1[j * 2 + 1] = ob1;
        }

        if constexpr (OUT_FMT == 1) {
            // Direct register-to-MXFP8 grouped output for grouped_wo_a (eliminates 524KB BF16 round-trip!)
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * head_dim;
            int k_blks = group_in_dim >> 5;
            int pad_k = ((k_blks + 3) / 4) * 4;
            int pad_m = ((m + 127) / 128) * 128;
            size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
            size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
            uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim;
            uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

            auto emit_half = [&](const float vv[8], int half_off) {
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vv[i]));
                // 4 consecutive lanes (lane & ~3 .. +3) form 1 exact 32-element MXFP8 block!
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

                uint8_t qbytes[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float q = fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f);
                    qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
                }
                int col = h_in_g * head_dim + half_off + lane * 8;
                *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
                if ((lane & 3) == 0) {
                    int blk = col >> 5;
                    dst_sf[mla_swizzle_sf_idx(m_idx, blk, pad_k)] = ue8m0;
                }
            };
            emit_half(v0, 0);
            emit_half(v1, 256);
        } else if constexpr (OUT_FMT == 2) {
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * head_dim;
            int k_blks16 = group_in_dim >> 4;
            int pad_k16 = ((k_blks16 + 3) / 4) * 4;
            int pad_m = ((m + 127) / 128) * 128;
            size_t per_g_fp4 = static_cast<size_t>(m) * static_cast<size_t>(group_in_dim >> 1);
            size_t per_g_sf = static_cast<size_t>(pad_m) * static_cast<size_t>(pad_k16);
            uint8_t* dst_fp4 = o_fp8_grouped + static_cast<size_t>(g) * per_g_fp4
                + static_cast<size_t>(m_idx) * static_cast<size_t>(group_in_dim >> 1);
            uint8_t* dst_sf = o_sf_grouped + static_cast<size_t>(g) * per_g_sf;
            mla_emit_warp_8elem_wht16_nvfp4(v0, 0, lane, m_idx, h_in_g, head_dim, pad_k16, dst_fp4, dst_sf);
            mla_emit_warp_8elem_wht16_nvfp4(v1, 256, lane, m_idx, h_in_g, head_dim, pad_k16, dst_fp4, dst_sf);
        } else {
            uint4* o4 = reinterpret_cast<uint4*>(
                o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
            uint4 ov0, ov1;
            __nv_bfloat162* o2_0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
            __nv_bfloat162* o2_1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o2_0[j] = __floats2bfloat162_rn(v0[j * 2], v0[j * 2 + 1]);
                o2_1[j] = __floats2bfloat162_rn(v1[j * 2], v1[j * 2 + 1]);
            }
            o4[lane] = ov0;
            o4[lane + 32] = ov1;
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Ultra-fast 1-warp-per-head (4 heads/block = 128 threads, 0B SMEM, 0 __syncthreads(), 8x fewer Q loads!)
// for short-window Sparse MLA (topk <= 16)! Eliminates 16KB SMEM merge + 8x redundant Q loads (~2us vs 9.3us!).
template <bool FUSED_ROPE, int OUT_FMT, bool DUAL_KV = false, bool QKV = false>
__global__ void sparse_mla_attn_bf16_1warp_kernel(
    const uint16_t* q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    int m_idx = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h_idx = blockIdx.y * (blockDim.x >> 5) + warp;
    if (h_idx >= n_heads) return;
    ds_pdl_wait();

    const uint4* q4 = reinterpret_cast<const uint4*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;

    float q_reg[16];
    float acc_o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

    uint4 qv0 = __ldg(q4 + lane);
    uint4 qv1 = __ldg(q4 + lane + 32);
    const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
    const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);

    float rc[4], rs[4];
    if constexpr (FUSED_ROPE) {
        if (lane >= 24) {
            int pos = pos_ids[m_idx];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim + (lane - 24) * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rc[j] = cs[j * 2];
                rs[j] = cs[j * 2 + 1];
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(q2_0[j]);
        float2 f1 = __bfloat1622float2(q2_1[j]);
        q_reg[j * 2] = f0.x;
        q_reg[j * 2 + 1] = f0.y;
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                float x0 = f1.x, x1 = f1.y;
                q_reg[8 + j * 2] = x0 * rc[j] - x1 * rs[j];
                q_reg[8 + j * 2 + 1] = x0 * rs[j] + x1 * rc[j];
            } else {
                q_reg[8 + j * 2] = f1.x;
                q_reg[8 + j * 2 + 1] = f1.y;
            }
        } else {
            q_reg[8 + j * 2] = f1.x;
            q_reg[8 + j * 2 + 1] = f1.y;
        }
    }

    float max_s = -1e30f;
    float sum_exp = 0.0f;

    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * head_dim;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * head_dim;
            comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
            if (comp_page_table != nullptr) {
                comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
            }
        }
    }

    for (int t = 0; t < topk; ++t) {
        int32_t kv_idx = __ldg(idx_row + t);
        if (kv_idx < 0) continue;

        uint4 kvv0, kvv1;
        if constexpr (QKV) {
            if constexpr (DUAL_KV) {
                if (kv_idx < window_size) {
                    const uint8_t* row = win_u8_seq + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                    kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                    kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
                } else {
                    const uint8_t* row = ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_idx - window_size);
                    kvv0 = ds_load_comp_fp4_as_bf16x8(row, lane);
                    kvv1 = ds_load_comp_fp4_as_bf16x8(row, lane + 32);
                }
            } else {
                const uint8_t* row = kv_u8 + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
            }
        } else {
            const uint16_t* kv_ptr;
            if constexpr (DUAL_KV) {
                kv_ptr = (kv_idx < window_size)
                    ? (win_kv_seq + static_cast<size_t>(kv_idx) * head_dim)
                    : (comp_kv_seq + static_cast<size_t>(kv_idx - window_size) * head_dim);
            } else {
                kv_ptr = kv_bf16 + static_cast<size_t>(kv_idx) * head_dim;
            }
            const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
            kvv0 = __ldg(kv4 + lane);
            kvv1 = __ldg(kv4 + lane + 32);
        }
        const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&kvv0);
        const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&kvv1);

        float2 kv_reg[8];
        float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(k2_0[j]);
            float2 f1 = __bfloat1622float2(k2_1[j]);
            kv_reg[j] = f0;
            kv_reg[4 + j] = f1;
            dot0 = attn_fma_f32x2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
            dot1 = attn_fma_f32x2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
        }

        float2 dsum = attn_add_f32x2(dot0, dot1);
        float dot = dsum.x + dsum.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float sc = dot * softmax_scale;

        float new_max = fmaxf(max_s, sc);
        float scale_prev = expf(max_s - new_max);
        float p = expf(sc - new_max);
        sum_exp = sum_exp * scale_prev + p;
        max_s = new_max;
        float2 p2 = make_float2(p, p);
        float2 sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
            float2 nxt = attn_fma_f32x2(p2, kv_reg[i], attn_mul_f32x2(cur, sp2));
            acc_o[i * 2] = nxt.x;
            acc_o[i * 2 + 1] = nxt.y;
        }
    }

    float g_sum = sum_exp + expf(attn_sink[h_idx] - max_s);
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    float v0[8], v1[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v0[j * 2] = acc_o[j * 2] * inv_sum;
        v0[j * 2 + 1] = acc_o[j * 2 + 1] * inv_sum;
        float ob0 = acc_o[8 + j * 2] * inv_sum;
        float ob1 = acc_o[8 + j * 2 + 1] * inv_sum;
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                float r0 = ob0 * rc[j] + ob1 * rs[j];
                float r1 = -ob0 * rs[j] + ob1 * rc[j];
                ob0 = r0;
                ob1 = r1;
            }
        }
        v1[j * 2] = ob0;
        v1[j * 2 + 1] = ob1;
    }

    if constexpr (OUT_FMT == 1) {
        int heads_per_g = n_heads / o_groups;
        int g = h_idx / heads_per_g;
        int h_in_g = h_idx - g * heads_per_g;
        int group_in_dim = heads_per_g * head_dim;
        int k_blks = group_in_dim >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        int pad_m = ((m + 127) / 128) * 128;
        size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
        size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
        uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim;
        uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

        auto emit_half = [&](const float vv[8], int half_off) {
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vv[i]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, 1e-4f);
            float scaled = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(scaled);
            int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
            uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
            float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

            uint8_t qbytes[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float q = fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f);
                qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
            }
            int col = h_in_g * head_dim + half_off + lane * 8;
            *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
            if ((lane & 3) == 0) {
                int blk = col >> 5;
                dst_sf[mla_swizzle_sf_idx(m_idx, blk, pad_k)] = ue8m0;
            }
        };
        emit_half(v0, 0);
        emit_half(v1, 256);
    } else if constexpr (OUT_FMT == 2) {
        int heads_per_g = n_heads / o_groups;
        int g = h_idx / heads_per_g;
        int h_in_g = h_idx - g * heads_per_g;
        int group_in_dim = heads_per_g * head_dim;
        int k_blks16 = group_in_dim >> 4;
        int pad_k16 = ((k_blks16 + 3) / 4) * 4;
        int pad_m = ((m + 127) / 128) * 128;
        size_t per_g_fp4 = static_cast<size_t>(m) * static_cast<size_t>(group_in_dim >> 1);
        size_t per_g_sf = static_cast<size_t>(pad_m) * static_cast<size_t>(pad_k16);
        uint8_t* dst_fp4 = o_fp8_grouped + static_cast<size_t>(g) * per_g_fp4
            + static_cast<size_t>(m_idx) * static_cast<size_t>(group_in_dim >> 1);
        uint8_t* dst_sf = o_sf_grouped + static_cast<size_t>(g) * per_g_sf;
        mla_emit_warp_8elem_wht16_nvfp4(v0, 0, lane, m_idx, h_in_g, head_dim, pad_k16, dst_fp4, dst_sf);
        mla_emit_warp_8elem_wht16_nvfp4(v1, 256, lane, m_idx, h_in_g, head_dim, pad_k16, dst_fp4, dst_sf);
    } else {
        uint4* o4 = reinterpret_cast<uint4*>(
            o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
        uint4 ov0, ov1;
        __nv_bfloat162* o2_0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
        __nv_bfloat162* o2_1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o2_0[j] = __floats2bfloat162_rn(v0[j * 2], v0[j * 2 + 1]);
            o2_1[j] = __floats2bfloat162_rn(v1[j * 2], v1[j * 2 + 1]);
        }
        o4[lane] = ov0;
        o4[lane + 32] = ov1;
    }
    ds_pdl_trigger();
}

__device__ __forceinline__ void mla_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void mla_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

// ============================================================================
// SM103 Tensor Core Split-KV FlashMLA (H=64 in 4x16 head-groups, D=512 split 4x128)
// cp.async double-buffered KV tiles overlap HBM3e loads with Q load and Tensor Core QK^T/PV!
// Wave 46B: `__launch_bounds__(128, 2)` matches SM120's physical 2 CTAs/SM SMEM ceiling (38 KB/CTA)
// while unlocking spill-free register allocation (255 regs/t vs capped 128 regs/t), plus swizzled
// float2 s_scores, 8-row overlapped QKV prefetch MLP, and tile-0 rescale/last-sync skips.
// ============================================================================
template <bool FUSED_ROPE, bool DUAL_KV, bool QKV = false>
__global__ void __launch_bounds__(128, 2) sparse_mla_tc_splitkv_stage1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    float* __restrict__ split_o,
    float2* __restrict__ split_ml,
    int n_heads,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    int num_splits,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    int sp = blockIdx.x;
    int hgrp = blockIdx.y;
    int m_idx = blockIdx.z;
    int h_base = hgrp * 16;

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..3 -> D slices [0..127], [128..255], [256..383], [384..511]
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tid4 = lane & 3;   // 0..3
    int d_warp_base = warp * 128;

    int n_tiles = (topk + 15) >> 4;
    int tiles_per_sp = (n_tiles + num_splits - 1) / num_splits;
    int tile_begin = sp * tiles_per_sp;
    int tile_end = min(n_tiles, tile_begin + tiles_per_sp);

    // Double-buffered (BF16 cp.async) or single-buffered (QKV synchronous __ldg+dequant) bank-conflict-free SMEM:
    // QKV=true uses KV_STAGES=1 (16.64 KiB instead of 33.28 KiB), saving 16.64 KiB SMEM / +16.64 KiB L1/CTA!
    constexpr int KV_STAGES = QKV ? 1 : 2;
    alignas(16) __shared__ uint32_t s_kv[KV_STAGES][16][260];
    alignas(16) __shared__ float2 s_scores[4][16][8];
    __shared__ uint32_t s_p[16][8];
    __shared__ float s_max[16];
    __shared__ float s_sum[16];
    __shared__ float s_scale_prev[16];
    __shared__ int32_t s_kv_idx[KV_STAGES][16];
    __shared__ int s_any_valid[KV_STAGES];

    if (tid < 16) {
        s_max[tid] = -1e30f;
        s_sum[tid] = 0.0f;
    }
    ds_pdl_wait();

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    // Wave 43C-2: Fast-exit completely empty splits BEFORE loading Q/RoPE or writing split_o!
    {
        const int idx_begin = tile_begin << 4;
        const int idx_end = min(topk, tile_end << 4);
        int local_valid = 0;
        for (int i = idx_begin + tid; i < idx_end; i += 128) {
            if (__ldg(idx_row + i) >= 0) {
                local_valid = 1;
                break;
            }
        }
        if (!__syncthreads_or(local_valid)) {
            if (tid < 16) {
                size_t sp_slot = static_cast<size_t>(m_idx) * num_splits + sp;
                split_ml[sp_slot * n_heads + h_base + tid] = make_float2(-1e30f, 0.0f);
            }
            __syncthreads();
            ds_pdl_trigger();
            return;
        }
    }
    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * 512;
            comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
            if (comp_page_table != nullptr) {
                comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
            }
        }
    }

    const int load_r_sub = tid >> 6; // 0 or 1
    const int load_c4 = tid & 63;    // 0..63 (64 uint4 = 512 BF16)
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 4;
        // Warp-level ballot + shuffle across all 4 warps (16 int32s = 64B L1 hit): ZERO __syncthreads() inside prefetch!
        int32_t my_kv = (lane < 16 && (t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0));
        if (tid < 16) {
            s_kv_idx[buf][tid] = my_kv;
        }
        if (tid == 0) {
            s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        }
        if (vmask != 0u) {
            if constexpr (QKV) {
                if constexpr (DUAL_KV) {
                    uint32_t win_mask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0) && (my_kv < window_size));
                    uint32_t comp_mask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= window_size));
                    if (win_mask == 0u) {
                        const uint8_t* ptrs[8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            int r = k * 2 + load_r_sub;
                            int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                            ptrs[k] = (kv_i >= 0)
                                ? ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i - window_size)
                                : nullptr;
                        }
                        uint32_t p4[8];
                        uint8_t sf[8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            if (ptrs[k] != nullptr) {
                                p4[k] = __ldg(reinterpret_cast<const uint32_t*>(ptrs[k] + load_c4 * 4));
                                sf[k] = __ldg(ptrs[k] + 256 + (load_c4 >> 1));
                            }
                        }
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            int r = k * 2 + load_r_sub;
                            uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                            dst4[load_c4] = (ptrs[k] != nullptr)
                                ? mla_dequant_comp_fp4_bf16x8(p4[k], sf[k])
                                : zero4;
                        }
                    } else if (comp_mask == 0u) {
                        const uint8_t* ptrs[8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            int r = k * 2 + load_r_sub;
                            int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                            ptrs[k] = (kv_i >= 0)
                                ? (win_u8_seq + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES)
                                : nullptr;
                        }
                        uint2 p8[8];
                        uint8_t sf[8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            if (ptrs[k] != nullptr) {
                                p8[k] = __ldg(reinterpret_cast<const uint2*>(ptrs[k] + load_c4 * 8));
                                sf[k] = __ldg(ptrs[k] + 512 + (load_c4 >> 2));
                            }
                        }
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            int r = k * 2 + load_r_sub;
                            uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                            dst4[load_c4] = (ptrs[k] != nullptr)
                                ? mla_dequant_win_mxfp8_bf16x8(p8[k], sf[k])
                                : zero4;
                        }
                    } else {
#pragma unroll
                        for (int rb = 0; rb < 16; rb += 2) {
                            int r = rb + load_r_sub;
                            int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                            uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                            if (kv_i >= 0) {
                                if (kv_i < window_size) {
                                    dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                        win_u8_seq + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                                } else {
                                    dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(
                                        ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i - window_size), load_c4);
                                }
                            } else {
                                dst4[load_c4] = zero4;
                            }
                        }
                    }
                } else {
                    const uint8_t* ptrs[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int r = k * 2 + load_r_sub;
                        int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                        ptrs[k] = (kv_i >= 0)
                            ? (kv_u8 + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES)
                            : nullptr;
                    }
                    uint2 p8[8];
                    uint8_t sf[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (ptrs[k] != nullptr) {
                            p8[k] = __ldg(reinterpret_cast<const uint2*>(ptrs[k] + load_c4 * 8));
                            sf[k] = __ldg(ptrs[k] + 512 + (load_c4 >> 2));
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int r = k * 2 + load_r_sub;
                        uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                        dst4[load_c4] = (ptrs[k] != nullptr)
                            ? mla_dequant_win_mxfp8_bf16x8(p8[k], sf[k])
                            : zero4;
                    }
                }
            } else {
#pragma unroll
                for (int rb = 0; rb < 16; rb += 2) {
                    int r = rb + load_r_sub;
                    int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                    uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                    if (kv_i >= 0) {
                        const uint16_t* kv_ptr;
                        if constexpr (DUAL_KV) {
                            kv_ptr = (kv_i < window_size)
                                ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                                : (comp_kv_seq + static_cast<size_t>(kv_i - window_size) * 512);
                        } else {
                            kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                        }
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    } else {
                        dst4[load_c4] = zero4;
                    }
                }
            }
        }
        if constexpr (!QKV) {
            mla_cp_async_commit();
        }
    };

    // Kick off async prefetch of tile 0 BEFORE loading Q so KV latency overlaps Q load!
    if (tile_begin < tile_end) {
        prefetch_tile(tile_begin, 0);
    }

    int h_lo = h_base + gid;
    int h_hi = h_base + gid + 8;

    // Load Q[16, 128] permanently into registers (32 u32 regs/thread) + fused RoPE on dims 448..511
    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    const float* cs_ptr = nullptr;
    if constexpr (FUSED_ROPE) {
        if (warp == 3) {
            int pos = pos_ids[m_idx];
            cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
        }
    }

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
        uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
        uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
        if constexpr (FUSED_ROPE) {
            if (warp == 3 && ks >= 4) {
                int p0 = (ks - 4) * 8 + tid4;
                int p1 = p0 + 4;
                float c0 = __ldg(cs_ptr + p0 * 2);
                float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                float c1 = __ldg(cs_ptr + p1 * 2);
                float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                a0 = mla_apply_rope_u32(a0, c0, s0);
                a1 = mla_apply_rope_u32(a1, c0, s0);
                a2 = mla_apply_rope_u32(a2, c1, s1);
                a3 = mla_apply_rope_u32(a3, c1, s1);
            }
        }
        qa0[ks] = a0;
        qa1[ks] = a1;
        qa2[ks] = a2;
        qa3[ks] = a3;
    }

    float acc_o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_o[dt][0] = 0.0f;
        acc_o[dt][1] = 0.0f;
        acc_o[dt][2] = 0.0f;
        acc_o[dt][3] = 0.0f;
    }

    const int sh = tid >> 3;         // 0..15
    const int sj = (tid & 7) * 2;    // 0,2,..,14
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    int cur_buf = 0;
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        if constexpr (KV_STAGES == 1) {
            // QKV=true loads & dequants synchronously via __ldg (no cp.async), so single-stage SMEM
            // is 100% bit-exact while saving 16.64 KiB SMEM and avoiding tile-0 prefetch+sync overhead!
            if (tile > tile_begin) {
                __syncthreads();
                prefetch_tile(tile, 0);
            }
            __syncthreads();
        } else {
            int nxt_buf = cur_buf ^ 1;
            bool has_next = (tile + 1 < tile_end);
            if (has_next) {
                // Ensure previous iteration finished reading s_kv[nxt_buf] before overwriting it.
                if (tile > tile_begin) __syncthreads();
                prefetch_tile(tile + 1, nxt_buf);
                mla_cp_async_wait<1>();
            } else {
                mla_cp_async_wait<0>();
            }
            __syncthreads();
        }

        if (s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = s_kv[cur_buf];

            // 2. Q @ K^T on SM103 Tensor Cores (16x128 x 128x16 per warp) via hardware ldmatrix.x4!
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            s_scores[warp][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            s_scores[warp][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            s_scores[warp][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            s_scores[warp][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            // 3. Parallel online softmax across all 16 heads (8 threads per head)
            int32_t idx0 = s_kv_idx[cur_buf][sj];
            int32_t idx1 = s_kv_idx[cur_buf][sj + 1];
            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = s_scores[0][sh][c2_swz];
            float2 sv1 = s_scores[1][sh][c2_swz];
            float2 sv2 = s_scores[2][sh][c2_swz];
            float2 sv3 = s_scores[3][sh][c2_swz];
            float sc0 = (idx0 >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = (idx1 >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? s_max[sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0 = (idx0 >= 0) ? __expf(sc0 - new_m) : 0.0f;
            float p1 = (idx1 >= 0) ? __expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            s_p[sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                s_scale_prev[sh] = sp_prev;
                s_max[sh] = new_m;
                s_sum[sh] = s_sum[sh] * sp_prev + tsum;
            }
            __syncthreads();

            // 4. Rescale O + P @ V on SM103 Tensor Cores (16x16 x 16x128 per warp)
            if (tile > tile_begin) {
                float sc_lo = s_scale_prev[gid];
                float sc_hi = s_scale_prev[gid + 8];
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    acc_o[dt][0] *= sc_lo;
                    acc_o[dt][1] *= sc_lo;
                    acc_o[dt][2] *= sc_hi;
                    acc_o[dt][3] *= sc_hi;
                }
            }
            int p_swz = gid & 4;
            uint32_t pa0 = s_p[gid][tid4 ^ p_swz];
            uint32_t pa1 = s_p[gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = s_p[gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = s_p[gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3]);
            }
        }
        if constexpr (KV_STAGES > 1) {
            cur_buf ^= 1;
        }
    }

    // 5. Store partial O and (max, sum) for Stage 2 merge
    size_t sp_slot = static_cast<size_t>(m_idx) * num_splits + sp;
    float* dst_lo = split_o + (sp_slot * n_heads + h_lo) * 512 + d_warp_base;
    float* dst_hi = split_o + (sp_slot * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int off = dt * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(dst_lo + off) = make_float2(acc_o[dt][0], acc_o[dt][1]);
        *reinterpret_cast<float2*>(dst_hi + off) = make_float2(acc_o[dt][2], acc_o[dt][3]);
    }
    if (tid < 16) {
        split_ml[sp_slot * n_heads + h_base + tid] = make_float2(s_max[tid], s_sum[tid]);
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Stage 2 Split-KV Merge: 2 CTAs per head (dim3(m, n_heads, 2) = 128 CTAs at B=1!), 2 warps/CTA = 64t!
// Each CTA handles 256 dims (blockIdx.z * 256), with 4x-unrolled parallel float4 split loads!
// ZERO local memory spills, ZERO SMEM, ZERO __syncthreads()!
template <bool FUSED_ROPE, int OUT_FMT>
__global__ void __launch_bounds__(64, 16) sparse_mla_tc_splitkv_merge_kernel(
    const float* __restrict__ split_o,
    const float2* __restrict__ split_ml,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int m_off,
    int n_heads,
    int rope_dim,
    int o_groups,
    int num_splits) {
    int m_idx = blockIdx.x;
    int global_m = m_off + m_idx;
    int h_idx = blockIdx.y;
    int half_z = blockIdx.z;                  // 0 -> dims 0..255, 1 -> dims 256..511
    int warp_global = half_z * 2 + (threadIdx.x >> 5); // 0..3 -> 128 dims per warp
    int lane = threadIdx.x & 31;              // 4 dims per lane = 1 float4!

    size_t base_slot = static_cast<size_t>(m_idx) * num_splits;
    ds_pdl_wait();
    float2 ml = (lane < num_splits)
        ? __ldg(split_ml + (base_slot + lane) * n_heads + h_idx)
        : make_float2(-1e30f, 0.0f);
    float m_v = (ml.y > 0.0f) ? ml.x : -1e30f;
    float g_max = m_v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, off));
    }

    float my_sc = (lane < num_splits && ml.y > 0.0f) ? expf(ml.x - g_max) : 0.0f;
    float sum_l = (lane < num_splits) ? (ml.y * my_sc) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_l += __shfl_xor_sync(0xFFFFFFFFu, sum_l, off);
    }
    float g_sum = sum_l + expf(__ldg(attn_sink + h_idx) - g_max);
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, my_sc > 0.0f);
    int d_off = warp_global * 128 + lane * 4;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;

    const size_t sp_stride = static_cast<size_t>(n_heads) * 512;
    const float* base_src = split_o + (base_slot * n_heads + h_idx) * 512 + d_off;

    if (__popc(active_mask) == num_splits && (num_splits & 3) == 0) {
        // Fast decode path: 4x-unrolled parallel float4 loads hide L2/HBM latency!
        for (int sp = 0; sp < num_splits; sp += 4) {
            float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, sp);
            float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 1);
            float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 2);
            float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 3);
            float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + sp * sp_stride));
            float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 1) * sp_stride));
            float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 2) * sp_stride));
            float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 3) * sp_stride));
            v0 = fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0))));
            v1 = fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1))));
            v2 = fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2))));
            v3 = fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3))));
        }
    } else if (__popc(active_mask) == num_splits && num_splits == 10) {
        // Wave 52D: Narrow-TP4 `m=8, topk=640, sp=10` fast path (4+4+2 parallel float4 loads, bit-exact ascending fmaf!).
        for (int sp = 0; sp < 8; sp += 4) {
            float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, sp);
            float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 1);
            float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 2);
            float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 3);
            float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + sp * sp_stride));
            float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 1) * sp_stride));
            float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 2) * sp_stride));
            float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 3) * sp_stride));
            v0 = fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0))));
            v1 = fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1))));
            v2 = fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2))));
            v3 = fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3))));
        }
        float sc8 = __shfl_sync(0xFFFFFFFFu, my_sc, 8);
        float sc9 = __shfl_sync(0xFFFFFFFFu, my_sc, 9);
        float4 a8 = __ldg(reinterpret_cast<const float4*>(base_src + 8 * sp_stride));
        float4 a9 = __ldg(reinterpret_cast<const float4*>(base_src + 9 * sp_stride));
        v0 = fmaf(sc9, a9.x, fmaf(sc8, a8.x, v0));
        v1 = fmaf(sc9, a9.y, fmaf(sc8, a8.y, v1));
        v2 = fmaf(sc9, a9.z, fmaf(sc8, a8.z, v2));
        v3 = fmaf(sc9, a9.w, fmaf(sc8, a8.w, v3));
    } else if (__popc(active_mask) == num_splits && num_splits == 7) {
        // B=5 DSpark draft fast path: all 7 float4 loads in flight simultaneously (100% bit-exact fmaf order!)
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, 2);
        float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, 3);
        float sc4 = __shfl_sync(0xFFFFFFFFu, my_sc, 4);
        float sc5 = __shfl_sync(0xFFFFFFFFu, my_sc, 5);
        float sc6 = __shfl_sync(0xFFFFFFFFu, my_sc, 6);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + 2 * sp_stride));
        float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + 3 * sp_stride));
        float4 a4 = __ldg(reinterpret_cast<const float4*>(base_src + 4 * sp_stride));
        float4 a5 = __ldg(reinterpret_cast<const float4*>(base_src + 5 * sp_stride));
        float4 a6 = __ldg(reinterpret_cast<const float4*>(base_src + 6 * sp_stride));
        v0 = fmaf(sc6, a6.x, fmaf(sc5, a5.x, fmaf(sc4, a4.x, fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0)))))));
        v1 = fmaf(sc6, a6.y, fmaf(sc5, a5.y, fmaf(sc4, a4.y, fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1)))))));
        v2 = fmaf(sc6, a6.z, fmaf(sc5, a5.z, fmaf(sc4, a4.z, fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2)))))));
        v3 = fmaf(sc6, a6.w, fmaf(sc5, a5.w, fmaf(sc4, a4.w, fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3)))))));
    } else if (__popc(active_mask) == num_splits && num_splits == 6) {
        // B=6 DSpark verify fast path: all 6 float4 loads in flight simultaneously (100% bit-exact fmaf order!)
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, 2);
        float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, 3);
        float sc4 = __shfl_sync(0xFFFFFFFFu, my_sc, 4);
        float sc5 = __shfl_sync(0xFFFFFFFFu, my_sc, 5);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + 2 * sp_stride));
        float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + 3 * sp_stride));
        float4 a4 = __ldg(reinterpret_cast<const float4*>(base_src + 4 * sp_stride));
        float4 a5 = __ldg(reinterpret_cast<const float4*>(base_src + 5 * sp_stride));
        v0 = fmaf(sc5, a5.x, fmaf(sc4, a4.x, fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0))))));
        v1 = fmaf(sc5, a5.y, fmaf(sc4, a4.y, fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1))))));
        v2 = fmaf(sc5, a5.z, fmaf(sc4, a4.z, fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2))))));
        v3 = fmaf(sc5, a5.w, fmaf(sc4, a4.w, fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3))))));
    } else if (__popc(active_mask) == num_splits && num_splits == 5) {
        // Wave 45A: Wide-DP4 sub_m=32 (1-wave sp=5) fast path: all 5 float4 loads in flight simultaneously!
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, 2);
        float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, 3);
        float sc4 = __shfl_sync(0xFFFFFFFFu, my_sc, 4);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + 2 * sp_stride));
        float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + 3 * sp_stride));
        float4 a4 = __ldg(reinterpret_cast<const float4*>(base_src + 4 * sp_stride));
        v0 = fmaf(sc4, a4.x, fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0)))));
        v1 = fmaf(sc4, a4.y, fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1)))));
        v2 = fmaf(sc4, a4.z, fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2)))));
        v3 = fmaf(sc4, a4.w, fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3)))));
    } else if (__popc(active_mask) == num_splits && num_splits == 3) {
        // Wave 45A: Wide-DP4 sub_m=48 (1-wave sp=3) fast path: all 3 float4 loads in flight simultaneously!
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, 2);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + 2 * sp_stride));
        v0 = fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0)));
        v1 = fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1)));
        v2 = fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2)));
        v3 = fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3)));
    } else if (__popc(active_mask) == num_splits && num_splits == 2) {
        // B=16 fast path: both float4 loads in flight simultaneously (100% bit-exact!)
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        v0 = fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0));
        v1 = fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1));
        v2 = fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2));
        v3 = fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3));
    } else {
        // Wave 43C-2: 2x-unrolled sparse active-split merge (100% bit-exact ascending-sp fmaf order!)
        // issues two float4 loads in flight simultaneously while skipping all empty (-inf) splits.
        while (active_mask) {
            int sp0 = __ffs(active_mask) - 1;
            active_mask &= (active_mask - 1u);
            if (active_mask) {
                int sp1 = __ffs(active_mask) - 1;
                active_mask &= (active_mask - 1u);
                float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, sp0);
                float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, sp1);
                float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + sp0 * sp_stride));
                float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + sp1 * sp_stride));
                v0 = fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0));
                v1 = fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1));
                v2 = fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2));
                v3 = fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3));
            } else {
                float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, sp0);
                float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + sp0 * sp_stride));
                v0 = fmaf(sc0, a0.x, v0);
                v1 = fmaf(sc0, a0.y, v1);
                v2 = fmaf(sc0, a0.z, v2);
                v3 = fmaf(sc0, a0.w, v3);
            }
        }
    }

    v0 *= inv_sum;
    v1 *= inv_sum;
    v2 *= inv_sum;
    v3 *= inv_sum;

    if constexpr (FUSED_ROPE) {
        if (warp_global == 3 && lane >= 16) {
            int pos = pos_ids[m_idx];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim + (lane - 16) * 4;
            float4 cs4 = __ldg(reinterpret_cast<const float4*>(cs));
            float r0 = v0 * cs4.x + v1 * cs4.y;
            float r1 = -v0 * cs4.y + v1 * cs4.x;
            float r2 = v2 * cs4.z + v3 * cs4.w;
            float r3 = -v2 * cs4.w + v3 * cs4.z;
            v0 = r0;
            v1 = r1;
            v2 = r2;
            v3 = r3;
        }
    }

    if constexpr (OUT_FMT == 1) {
        // 8 consecutive lanes x 4 elems = 1 exact 32-element MXFP8 block!
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, 1e-4f);
        float scaled = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(scaled);
        int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
        uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
        float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

        uint8_t qbytes[4];
        qbytes[0] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v0 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        qbytes[1] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v1 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        qbytes[2] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v2 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        qbytes[3] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v3 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));

        int heads_per_g = n_heads / o_groups;
        int g = h_idx / heads_per_g;
        int h_in_g = h_idx - g * heads_per_g;
        int group_in_dim = heads_per_g * 512;
        int k_blks = group_in_dim >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        int pad_m = ((m + 127) / 128) * 128;
        size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
        size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
        uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(global_m) * group_in_dim;
        uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

        int col = h_in_g * 512 + d_off;
        *reinterpret_cast<uint32_t*>(dst_fp8 + col) = *reinterpret_cast<const uint32_t*>(qbytes);
        if ((lane & 7) == 0) {
            int blk = col >> 5;
            dst_sf[mla_swizzle_sf_idx(global_m, blk, pad_k)] = ue8m0;
        }
    } else if constexpr (OUT_FMT == 2) {
        // Wave 68B: 4 consecutive lanes x 4 elems = 1 exact 16-element WHT-16 NVFP4 block!
        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
        const bool hi1 = (lane & 1) != 0;
        const bool hi2 = (lane & 2) != 0;
        {
            float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
            float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
            float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 1);
            float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 1);
            v0 = hi1 ? (p0 - v0) : (v0 + p0);
            v1 = hi1 ? (p1 - v1) : (v1 + p1);
            v2 = hi1 ? (p2 - v2) : (v2 + p2);
            v3 = hi1 ? (p3 - v3) : (v3 + p3);
        }
        {
            float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
            float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
            float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 2);
            float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 2);
            v0 = (hi2 ? (p0 - v0) : (v0 + p0)) * 0.25f;
            v1 = (hi2 ? (p1 - v1) : (v1 + p1)) * 0.25f;
            v2 = (hi2 ? (p2 - v2) : (v2 + p2)) * 0.25f;
            v3 = (hi2 ? (p3 - v3) : (v3 + p3)) * 0.25f;
        }
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        uint8_t sf_u43 = 0u;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            int base_u8 = static_cast<int>(
                ds_f32_to_fp8_e4m3(fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f)));
            base_u8 = max(1, min(0x7E, base_u8));
            sf_u43 = static_cast<uint8_t>(base_u8);
            float real_s = ds_fp8_e4m3_to_f32(sf_u43);
            inv_s = (real_s > 0.0f) ? (1.0f / real_s) : 0.0f;
        }
        uint16_t q0 = static_cast<uint16_t>(ds_f32x2_to_fp4x2(v0 * inv_s, v1 * inv_s));
        uint16_t q1 = static_cast<uint16_t>(ds_f32x2_to_fp4x2(v2 * inv_s, v3 * inv_s));
        uint16_t packed = q0 | (q1 << 8);

        int heads_per_g = n_heads / o_groups;
        int g = h_idx / heads_per_g;
        int h_in_g = h_idx - g * heads_per_g;
        int group_in_dim = heads_per_g * 512;
        int k_blks16 = group_in_dim >> 4;
        int pad_k16 = ((k_blks16 + 3) / 4) * 4;
        int pad_m = ((m + 127) / 128) * 128;
        size_t per_g_fp4 = static_cast<size_t>(m) * static_cast<size_t>(group_in_dim >> 1);
        size_t per_g_sf = static_cast<size_t>(pad_m) * static_cast<size_t>(pad_k16);
        uint8_t* dst_fp4 = o_fp8_grouped + static_cast<size_t>(g) * per_g_fp4
            + static_cast<size_t>(global_m) * static_cast<size_t>(group_in_dim >> 1);
        uint8_t* dst_sf = o_sf_grouped + static_cast<size_t>(g) * per_g_sf;

        int col = h_in_g * 512 + d_off;
        *reinterpret_cast<uint16_t*>(dst_fp4 + (col >> 1)) = packed;
        if ((lane & 3) == 0) {
            dst_sf[mla_swizzle_sf_idx(global_m, col >> 4, pad_k16)] = sf_u43;
        }
    } else {
        uint2 ov;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
        o2[0] = __floats2bfloat162_rn(v0, v1);
        o2[1] = __floats2bfloat162_rn(v2, v3);
        uint16_t* dst = o_bf16 + (static_cast<size_t>(global_m) * n_heads + h_idx) * 512 + d_off;
        *reinterpret_cast<uint2*>(dst) = ov;
    }
    ds_pdl_trigger();
}

// ============================================================================
// Prefill-Optimized SM103 Tensor Core FlashMLA Kernels:
// 1. Q-batched Causal Sliding-Window FlashMLA (L0..1, BQ=16 tokens sharing win_kv,
//    single-pass fused RoPE + online softmax + attn_sink + invRoPE + MXFP8/BF16).
// 2. 64-Head Shared-KV Split-KV Stage 1 (L2..39, m=13..31: all 64 heads in 1 CTA
//    sharing s_kv -> 4x fewer Grace-ATS UVA KV loads!).
// 3. Fused Single-Pass Multi-Head-Group FlashMLA (L2..39, m>=32 up to 1M: zero
//    split_o HBM round-trip, zero Stage-2 merge, 2x-4x fewer Grace-UVA KV loads!).
// ============================================================================

template <int WG_PER_CTA, int KV_STAGES = 2>
struct alignas(16) MlaWgSmem {
    alignas(16) uint32_t s_kv[KV_STAGES][16][260];
    alignas(16) float2   s_scores[WG_PER_CTA][4][16][8];
    uint32_t s_p[WG_PER_CTA][16][8];
    float    s_max[WG_PER_CTA][16];
    float    s_sum[WG_PER_CTA][16];
    float    s_scale_prev[WG_PER_CTA][16];
    int32_t  s_kv_idx[KV_STAGES][16];
    int      s_any_valid[KV_STAGES];
};

struct alignas(16) MlaCausal4hSmem {
    alignas(16) uint32_t s_kv[2][16][260];
    alignas(16) float2   s_scores[4][4][16][8];
    uint32_t s_p[4][16][8];
    float    s_max[4][16];
    float    s_sum[4][16];
    float    s_scale_prev[4][16];
    int32_t  s_pos[16];
    int32_t  s_slot[16];
    int      s_fast_causal;
};

// Emit one 128-dim warp slice (acc_o[16][4] for rows lo & hi) directly as BF16, grouped MXFP8,
// or grouped WHT-16 NVFP4 (`OUT_FMT`: 0=BF16, 1=MXFP8, 2=WHT16_NVFP4).
// Caller must pass warp-convergent masks; global writes are guarded by valid_lo / valid_hi.
template <int OUT_FMT>
__device__ __forceinline__ void mla_emit_warp_128d(
    const float acc_lo[16][2],
    const float acc_hi[16][2],
    bool valid_lo,
    bool valid_hi,
    int m_lo,
    int m_hi,
    int h_lo,
    int h_hi,
    int d_warp_base,
    int tid4,
    int m,
    int n_heads,
    int o_groups,
    uint16_t* o_bf16,
    uint8_t* o_fp8_grouped,
    uint8_t* o_sf_grouped) {
    if constexpr (OUT_FMT == 1) {
        const int heads_per_g = n_heads / o_groups;
        const int group_in_dim = heads_per_g * 512;
        const int k_blks = group_in_dim >> 5;
        const int pad_k = ((k_blks + 3) / 4) * 4;
        const int pad_m = ((m + 127) / 128) * 128;
        const size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
        const size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;

        auto emit_row = [&](const float row_vals[16][2], bool valid, int m_idx, int h_idx) {
            int g = valid ? (h_idx / heads_per_g) : 0;
            int h_in_g = valid ? (h_idx - g * heads_per_g) : 0;
            uint8_t* dst_fp8 = valid
                ? (o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim)
                : nullptr;
            uint8_t* dst_sf = valid ? (o_sf_grouped + g * per_g_sa_bytes) : nullptr;
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int dt_base = blk * 4;
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    amax = fmaxf(amax, fmaxf(fabsf(row_vals[dt_base + j][0]), fabsf(row_vals[dt_base + j][1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                if (valid) {
                    amax = fmaxf(amax, 1e-4f);
                    float scaled = amax * (1.0f / 448.0f);
                    uint32_t bits = __float_as_uint(scaled);
                    int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                    if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                    uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                    float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

                    int blk_col = h_in_g * 512 + d_warp_base + blk * 32;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t q0 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
                            fminf(fmaxf(row_vals[dt_base + j][0] * inv_s, -448.0f), 448.0f),
                            __NV_SATFINITE, __NV_E4M3));
                        uint8_t q1 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
                            fminf(fmaxf(row_vals[dt_base + j][1] * inv_s, -448.0f), 448.0f),
                            __NV_SATFINITE, __NV_E4M3));
                        uint16_t packed = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
                        *reinterpret_cast<uint16_t*>(dst_fp8 + blk_col + j * 8 + tid4 * 2) = packed;
                    }
                    if (tid4 == 0) {
                        dst_sf[mla_swizzle_sf_idx(m_idx, blk_col >> 5, pad_k)] = ue8m0;
                    }
                }
            }
        };
        emit_row(acc_lo, valid_lo, m_lo, h_lo);
        emit_row(acc_hi, valid_hi, m_hi, h_hi);
    } else if constexpr (OUT_FMT == 2) {
        // Wave 68B: Fused WHT-16 + UE4M3/E2M1 NVFP4 + Blackwell 128x4 swizzled scales!
        const int heads_per_g = n_heads / o_groups;
        const int group_in_dim = heads_per_g * 512;
        const int k_blks16 = group_in_dim >> 4;
        const int pad_k16 = ((k_blks16 + 3) / 4) * 4;
        const int pad_m = ((m + 127) / 128) * 128;
        const size_t per_g_fp4 = static_cast<size_t>(m) * static_cast<size_t>(group_in_dim >> 1);
        const size_t per_g_sf = static_cast<size_t>(pad_m) * static_cast<size_t>(pad_k16);

        auto emit_row_nvfp4 = [&](const float row_vals[16][2], bool valid, int m_idx, int h_idx) {
            const int g = valid ? (h_idx / heads_per_g) : 0;
            const int h_in_g = valid ? (h_idx - g * heads_per_g) : 0;
            uint8_t* dst_fp4 = valid
                ? (o_fp8_grouped + static_cast<size_t>(g) * per_g_fp4
                    + static_cast<size_t>(m_idx) * static_cast<size_t>(group_in_dim >> 1))
                : nullptr;
            uint8_t* dst_sf = valid ? (o_sf_grouped + static_cast<size_t>(g) * per_g_sf) : nullptr;
            const bool hi1 = (tid4 & 1) != 0;
            const bool hi2 = (tid4 & 2) != 0;
#pragma unroll
            for (int blk16 = 0; blk16 < 8; ++blk16) {
                const int dt0 = blk16 * 2;
                const int dt1 = dt0 + 1;
                float x0 = row_vals[dt0][0];
                float x1 = row_vals[dt0][1];
                float y0 = row_vals[dt1][0];
                float y1 = row_vals[dt1][1];

                // Step 1 (stride 1, in-register)
                {
                    float tx0 = x0 + x1, tx1 = x0 - x1;
                    float ty0 = y0 + y1, ty1 = y0 - y1;
                    x0 = tx0; x1 = tx1; y0 = ty0; y1 = ty1;
                }
                // Step 2 (stride 2, xor 1)
                {
                    float px0 = __shfl_xor_sync(0xFFFFFFFFu, x0, 1);
                    float px1 = __shfl_xor_sync(0xFFFFFFFFu, x1, 1);
                    float py0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
                    float py1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
                    x0 = hi1 ? (px0 - x0) : (x0 + px0);
                    x1 = hi1 ? (px1 - x1) : (x1 + px1);
                    y0 = hi1 ? (py0 - y0) : (y0 + py0);
                    y1 = hi1 ? (py1 - y1) : (y1 + py1);
                }
                // Step 3 (stride 4, xor 2)
                {
                    float px0 = __shfl_xor_sync(0xFFFFFFFFu, x0, 2);
                    float px1 = __shfl_xor_sync(0xFFFFFFFFu, x1, 2);
                    float py0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 2);
                    float py1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 2);
                    x0 = hi2 ? (px0 - x0) : (x0 + px0);
                    x1 = hi2 ? (px1 - x1) : (x1 + px1);
                    y0 = hi2 ? (py0 - y0) : (y0 + py0);
                    y1 = hi2 ? (py1 - y1) : (y1 + py1);
                }
                // Step 4 (stride 8, in-register + 1/4 orthonormal scale)
                {
                    float fx0 = (x0 + y0) * 0.25f, fy0 = (x0 - y0) * 0.25f;
                    float fx1 = (x1 + y1) * 0.25f, fy1 = (x1 - y1) * 0.25f;
                    x0 = fx0; x1 = fx1; y0 = fy0; y1 = fy1;
                }

                float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(y0), fabsf(y1)));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

                uint8_t sf_u43 = 0u;
                float inv_s = 0.0f;
                if (amax > 0.0f) {
                    int base_u8 = static_cast<int>(
                        ds_f32_to_fp8_e4m3(fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f)));
                    base_u8 = max(1, min(0x7E, base_u8));
                    sf_u43 = static_cast<uint8_t>(base_u8);
                    float real_s = ds_fp8_e4m3_to_f32(sf_u43);
                    inv_s = (real_s > 0.0f) ? (1.0f / real_s) : 0.0f;
                }

                uint32_t b_lo = static_cast<uint32_t>(ds_f32x2_to_fp4x2(x0 * inv_s, x1 * inv_s));
                uint32_t b_hi = static_cast<uint32_t>(ds_f32x2_to_fp4x2(y0 * inv_s, y1 * inv_s));
                uint32_t lo1 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 1);
                uint32_t lo2 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 2);
                uint32_t lo3 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 3);
                uint32_t hi1_b = __shfl_down_sync(0xFFFFFFFFu, b_hi, 1);
                uint32_t hi2_b = __shfl_down_sync(0xFFFFFFFFu, b_hi, 2);
                uint32_t hi3_b = __shfl_down_sync(0xFFFFFFFFu, b_hi, 3);
                if (valid && tid4 == 0) {
                    const int blk_col = h_in_g * 512 + d_warp_base + blk16 * 16;
                    uint2 qfp4 = make_uint2(
                        b_lo | (lo1 << 8) | (lo2 << 16) | (lo3 << 24),
                        b_hi | (hi1_b << 8) | (hi2_b << 16) | (hi3_b << 24));
                    *reinterpret_cast<uint2*>(dst_fp4 + (blk_col >> 1)) = qfp4;
                    dst_sf[mla_swizzle_sf_idx(m_idx, blk_col >> 4, pad_k16)] = sf_u43;
                }
            }
        };
        emit_row_nvfp4(acc_lo, valid_lo, m_lo, h_lo);
        emit_row_nvfp4(acc_hi, valid_hi, m_hi, h_hi);
    } else {
        if (valid_lo) {
            uint16_t* dst = o_bf16 + (static_cast<size_t>(m_lo) * n_heads + h_lo) * 512 + d_warp_base;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc_lo[dt][0], acc_lo[dt][1]);
                *reinterpret_cast<uint32_t*>(dst + dt * 8 + tid4 * 2) = *reinterpret_cast<const uint32_t*>(&o2);
            }
        }
        if (valid_hi) {
            uint16_t* dst = o_bf16 + (static_cast<size_t>(m_hi) * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc_hi[dt][0], acc_hi[dt][1]);
                *reinterpret_cast<uint32_t*>(dst + dt * 8 + tid4 * 2) = *reinterpret_cast<const uint32_t*>(&o2);
            }
        }
    }
}

// Q-batched Causal Sliding-Window SM103 Tensor Core FlashMLA (BQ=16 tokens x 1 head per CTA).
// Shares each window_kv tile across up to 16 consecutive Q tokens (14.3x KV reuse), eliminates
// split_o and Stage-2 merge, and falls back dynamically per-CTA if seq_slots/pos_ids are non-contiguous
// (100% CUDA Graph safe for both prefill and concurrent decode!).
template <bool FUSED_ROPE, int OUT_FMT, bool QKV = false>
__global__ void __launch_bounds__(128, 4) sparse_mla_tc_causal_window_kernel(
    const uint16_t* q_bf16,
    const void* __restrict__ win_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int ring_cap,
    int sw_len,
    float softmax_scale,
    int min_win_pos = 0,
    int num_splits = 1,
    float* __restrict__ split_o = nullptr,
    float2* __restrict__ split_ml = nullptr) {
    const int h_idx = static_cast<int>(blockIdx.x);
    if (h_idx >= n_heads) {
        ds_pdl_trigger();
        return;
    }
    const int sp = (num_splits > 1) ? static_cast<int>(blockIdx.y) : 0;
    const int q_base = (num_splits > 1) ? 0 : (static_cast<int>(blockIdx.y) * 16);
    const int q_count = min(16, m - q_base);
    if (q_count <= 0) {
        ds_pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int d_warp_base = warp * 128;

    alignas(16) __shared__ uint32_t s_kv[2][16][260];
    __shared__ float s_scores[4][16][17];
    __shared__ uint32_t s_p[16][8];
    __shared__ float s_max[16];
    __shared__ float s_sum[16];
    __shared__ float s_scale_prev[16];
    __shared__ int32_t s_pos[16];
    __shared__ int32_t s_slot[16];
    __shared__ int s_fast_causal;

    ds_pdl_wait();
    if (tid < q_count) {
        s_pos[tid] = pos_ids[q_base + tid];
        s_slot[tid] = seq_slots[q_base + tid];
    }
    if (tid < 16) {
        s_max[tid] = -1e30f;
        s_sum[tid] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        int slot0 = s_slot[0];
        int p0 = s_pos[0];
        int ok = (p0 >= 0 && ring_cap >= sw_len + q_count - 1) ? 1 : 0;
        for (int i = 0; i < q_count && ok; ++i) {
            if (s_slot[i] != slot0 || s_pos[i] != p0 + i) ok = 0;
        }
        // Verify `topk_idxs` has no YOCO `d_slot_dec_min_win_pos` mask active on the oldest
        // window slot (`t_oldest = min(p0, sw_len - 1)`).
        if (ok && topk_idxs != nullptr && min_win_pos == 0) {
            int t_oldest = min(p0, sw_len - 1);
            if (__ldg(topk_idxs + static_cast<size_t>(q_base) * sw_len + t_oldest) < 0) {
                ok = 0;
            }
        }
        s_fast_causal = ok;
    }
    __syncthreads();

    if (s_fast_causal != 0) {
        const int p0 = s_pos[0];
        const int slot = s_slot[0];
        const int k_start = max(min_win_pos, p0 - (sw_len - 1));
        const int k_end = p0 + q_count;
        const int n_tiles = (k_end - k_start + 15) >> 4;
        const int base_t = (num_splits > 1) ? (n_tiles / num_splits) : n_tiles;
        const int rem_t = (num_splits > 1) ? (n_tiles - base_t * num_splits) : 0;
        const int tile_start = (num_splits > 1) ? (sp * base_t + min(sp, rem_t)) : 0;
        const int tile_end = (num_splits > 1) ? (tile_start + base_t + (sp < rem_t ? 1 : 0)) : n_tiles;
        if (num_splits > 1 && tile_start >= tile_end) {
            if (tid < q_count) {
                size_t sp_slot = static_cast<size_t>(q_base + tid) * num_splits + sp;
                split_ml[sp_slot * n_heads + h_idx] = make_float2(-1e30f, 0.0f);
            }
            __syncthreads();
            ds_pdl_trigger();
            return;
        }
        const uint16_t* win_kv_seq = reinterpret_cast<const uint16_t*>(win_kv_base_raw)
            + static_cast<size_t>(slot) * ring_cap * 512;
        const uint8_t* win_u8_seq = reinterpret_cast<const uint8_t*>(win_kv_base_raw)
            + static_cast<size_t>(slot) * ring_cap * DS_WIN_KV_BYTES;

        const int load_r_sub = tid >> 6;
        const int load_c4 = tid & 63;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        auto prefetch_tile = [&](int tile, int buf) {
            int t_start = k_start + (tile << 4);
            if constexpr (QKV) {
                const uint8_t* ptrs[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int r = k * 2 + load_r_sub;
                    int kp = t_start + r;
                    ptrs[k] = (kp < k_end)
                        ? (win_u8_seq + static_cast<size_t>(kp % ring_cap) * DS_WIN_KV_BYTES)
                        : nullptr;
                }
                uint2 p8[8];
                uint8_t sf[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (ptrs[k] != nullptr) {
                        p8[k] = __ldg(reinterpret_cast<const uint2*>(ptrs[k] + load_c4 * 8));
                        sf[k] = __ldg(ptrs[k] + 512 + (load_c4 >> 2));
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int r = k * 2 + load_r_sub;
                    uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                    dst4[load_c4] = (ptrs[k] != nullptr)
                        ? mla_dequant_win_mxfp8_bf16x8(p8[k], sf[k])
                        : zero4;
                }
            } else {
#pragma unroll
                for (int rb = 0; rb < 16; rb += 2) {
                    int r = rb + load_r_sub;
                    int kp = t_start + r;
                    uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                    if (kp < k_end) {
                        int kv_slot = kp % ring_cap;
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            win_kv_seq + static_cast<size_t>(kv_slot) * 512);
                        mla_cp_async_16(dst4 + load_c4, src4 + load_c4);
                    } else {
                        dst4[load_c4] = zero4;
                    }
                }
                mla_cp_async_commit();
            }
        };

        if (tile_start < tile_end) prefetch_tile(tile_start, 0);

        const int r_lo = gid;
        const int r_hi = gid + 8;
        const bool valid_lo = (r_lo < q_count);
        const bool valid_hi = (r_hi < q_count);
        const int m_lo = q_base + r_lo;
        const int m_hi = q_base + r_hi;

        const uint32_t* q_lo_row = valid_lo
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_lo) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;
        const uint32_t* q_hi_row = valid_hi
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_hi) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;

        const float* cs_lo_ptr = nullptr;
        const float* cs_hi_ptr = nullptr;
        if constexpr (FUSED_ROPE) {
            if (warp == 3) {
                if (valid_lo) cs_lo_ptr = cos_sin + static_cast<size_t>(p0 + r_lo) * rope_dim;
                if (valid_hi) cs_hi_ptr = cos_sin + static_cast<size_t>(p0 + r_hi) * rope_dim;
            }
        }

        uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a0 = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
            uint32_t a2 = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
            uint32_t a1 = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
            uint32_t a3 = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
            if constexpr (FUSED_ROPE) {
                if (warp == 3 && ks >= 4) {
                    int pr0 = (ks - 4) * 8 + tid4;
                    int pr1 = pr0 + 4;
                    if (valid_lo) {
                        float c0 = __ldg(cs_lo_ptr + pr0 * 2);
                        float s0 = __ldg(cs_lo_ptr + pr0 * 2 + 1);
                        float c1 = __ldg(cs_lo_ptr + pr1 * 2);
                        float s1 = __ldg(cs_lo_ptr + pr1 * 2 + 1);
                        a0 = mla_apply_rope_u32(a0, c0, s0);
                        a2 = mla_apply_rope_u32(a2, c1, s1);
                    }
                    if (valid_hi) {
                        float c0 = __ldg(cs_hi_ptr + pr0 * 2);
                        float s0 = __ldg(cs_hi_ptr + pr0 * 2 + 1);
                        float c1 = __ldg(cs_hi_ptr + pr1 * 2);
                        float s1 = __ldg(cs_hi_ptr + pr1 * 2 + 1);
                        a1 = mla_apply_rope_u32(a1, c0, s0);
                        a3 = mla_apply_rope_u32(a3, c1, s1);
                    }
                }
            }
            qa0[ks] = a0;
            qa1[ks] = a1;
            qa2[ks] = a2;
            qa3[ks] = a3;
        }

        float acc_lo[16][2];
        float acc_hi[16][2];
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            acc_lo[dt][0] = 0.0f;
            acc_lo[dt][1] = 0.0f;
            acc_hi[dt][0] = 0.0f;
            acc_hi[dt][1] = 0.0f;
        }

        const int sh = tid >> 3;
        const int sj = (tid & 7) * 2;
        const int d_u32_base = d_warp_base >> 1;
        const int mat = lane >> 3;
        const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
        const int qk_lcol = (mat & 1) << 2;
        const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
        const int pv_lcol = (mat >> 1) << 2;

        int cur_buf = 0;
        for (int tile = tile_start; tile < tile_end; ++tile) {
            int nxt_buf = cur_buf ^ 1;
            bool has_next = (tile + 1 < tile_end);
            if (has_next) {
                if (tile > tile_start) __syncthreads();
                prefetch_tile(tile + 1, nxt_buf);
                if constexpr (!QKV) mla_cp_async_wait<1>();
            } else {
                if constexpr (!QKV) mla_cp_async_wait<0>();
            }
            __syncthreads();

            const uint32_t (*kv_cur)[260] = s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            s_scores[warp][gid][tid4 * 2] = s0_0;
            s_scores[warp][gid][tid4 * 2 + 1] = s0_1;
            s_scores[warp][gid + 8][tid4 * 2] = s0_2;
            s_scores[warp][gid + 8][tid4 * 2 + 1] = s0_3;
            s_scores[warp][gid][8 + tid4 * 2] = s1_0;
            s_scores[warp][gid][8 + tid4 * 2 + 1] = s1_1;
            s_scores[warp][gid + 8][8 + tid4 * 2] = s1_2;
            s_scores[warp][gid + 8][8 + tid4 * 2 + 1] = s1_3;
            __syncthreads();

            int t_start = k_start + (tile << 4);
            int kp0 = t_start + sj;
            int kp1 = kp0 + 1;
            int q_pos = p0 + sh;
            bool v0 = (sh < q_count) && (kp0 < k_end) && (static_cast<uint32_t>(q_pos - kp0) < static_cast<uint32_t>(sw_len));
            bool v1 = (sh < q_count) && (kp1 < k_end) && (static_cast<uint32_t>(q_pos - kp1) < static_cast<uint32_t>(sw_len));

            float sc0 = v0
                ? ((s_scores[0][sh][sj] + s_scores[1][sh][sj] + s_scores[2][sh][sj] + s_scores[3][sh][sj]) * softmax_scale)
                : -1e30f;
            float sc1 = v1
                ? ((s_scores[0][sh][sj + 1] + s_scores[1][sh][sj + 1] + s_scores[2][sh][sj + 1] + s_scores[3][sh][sj + 1]) * softmax_scale)
                : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? s_max[sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0_v = v0 ? __expf(sc0 - new_m) : 0.0f;
            float p1_v = v1 ? __expf(sc1 - new_m) : 0.0f;
            float tsum = p0_v + p1_v;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0_v, p1_v);
            s_p[sh][tid & 7] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                s_scale_prev[sh] = sp_prev;
                s_max[sh] = new_m;
                s_sum[sh] = s_sum[sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = s_scale_prev[gid];
            float sc_hi = s_scale_prev[gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo;
                acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi;
                acc_hi[dt][1] *= sc_hi;
            }
            uint32_t pa0 = s_p[gid][tid4];
            uint32_t pa1 = s_p[gid + 8][tid4];
            uint32_t pa2 = s_p[gid][4 + tid4];
            uint32_t pa3 = s_p[gid + 8][4 + tid4];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
            cur_buf = nxt_buf;
        }

        if (num_splits > 1) {
            if (valid_lo) {
                size_t sp_slot = static_cast<size_t>(m_lo) * num_splits + sp;
                float* dst_lo = split_o + (sp_slot * n_heads + h_idx) * 512 + d_warp_base;
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    *reinterpret_cast<float2*>(dst_lo + dt * 8 + tid4 * 2) =
                        make_float2(acc_lo[dt][0], acc_lo[dt][1]);
                }
            }
            if (valid_hi) {
                size_t sp_slot = static_cast<size_t>(m_hi) * num_splits + sp;
                float* dst_hi = split_o + (sp_slot * n_heads + h_idx) * 512 + d_warp_base;
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    *reinterpret_cast<float2*>(dst_hi + dt * 8 + tid4 * 2) =
                        make_float2(acc_hi[dt][0], acc_hi[dt][1]);
                }
            }
            if (tid < q_count) {
                size_t sp_slot = static_cast<size_t>(q_base + tid) * num_splits + sp;
                float mv = (s_sum[tid] > 0.0f) ? s_max[tid] : -1e30f;
                split_ml[sp_slot * n_heads + h_idx] = make_float2(mv, s_sum[tid]);
            }
            __syncthreads();
            ds_pdl_trigger();
            return;
        }

        // Normalize + attn_sink + inverse RoPE + emit BF16 / grouped MXFP8 directly!
        const float sink_val = __ldg(attn_sink + h_idx);
        const float sum_lo = s_sum[r_lo];
        const float sum_hi = s_sum[r_hi];
        const float inv_lo = (valid_lo && sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_val - s_max[r_lo]))) : 0.0f;
        const float inv_hi = (valid_hi && sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_val - s_max[r_hi]))) : 0.0f;

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            float l0 = acc_lo[dt][0] * inv_lo;
            float l1 = acc_lo[dt][1] * inv_lo;
            float h0 = acc_hi[dt][0] * inv_hi;
            float h1 = acc_hi[dt][1] * inv_hi;
            if constexpr (FUSED_ROPE) {
                if (warp == 3 && dt >= 8) {
                    int rp = (dt - 8) * 4 + tid4;
                    if (valid_lo) {
                        float c = __ldg(cs_lo_ptr + rp * 2);
                        float s = __ldg(cs_lo_ptr + rp * 2 + 1);
                        float rl0 = l0 * c + l1 * s;
                        float rl1 = -l0 * s + l1 * c;
                        l0 = rl0;
                        l1 = rl1;
                    }
                    if (valid_hi) {
                        float c = __ldg(cs_hi_ptr + rp * 2);
                        float s = __ldg(cs_hi_ptr + rp * 2 + 1);
                        float rh0 = h0 * c + h1 * s;
                        float rh1 = -h0 * s + h1 * c;
                        h0 = rh0;
                        h1 = rh1;
                    }
                }
            }
            acc_lo[dt][0] = l0;
            acc_lo[dt][1] = l1;
            acc_hi[dt][0] = h0;
            acc_hi[dt][1] = h1;
        }

        mla_emit_warp_128d<OUT_FMT>(
            acc_lo, acc_hi, valid_lo, valid_hi, m_lo, m_hi, h_idx, h_idx,
            d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
        __syncthreads();
        ds_pdl_trigger();
        return;
    }

    // Dynamic fallback for non-contiguous / multi-sequence batches (e.g. concurrent decode under CUDA Graph).
    const int base_k = (num_splits > 1) ? (sw_len / num_splits) : sw_len;
    const int rem_k = (num_splits > 1) ? (sw_len - base_k * num_splits) : 0;
    const int t_start = (num_splits > 1) ? (sp * base_k + min(sp, rem_k)) : 0;
    const int t_end = (num_splits > 1) ? (t_start + base_k + (sp < rem_k ? 1 : 0)) : sw_len;
    for (int r = warp; r < q_count; r += 4) {
        int m_idx = q_base + r;
        int seq_slot = s_slot[r];
        const uint4* q4 = reinterpret_cast<const uint4*>(
            q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
        const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * sw_len;

        float q_reg[16];
        float acc_o[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

        uint4 qv0 = __ldg(q4 + lane);
        uint4 qv1 = __ldg(q4 + lane + 32);
        const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
        const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);

        float rc[4], rs[4];
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                const float* cs = cos_sin + static_cast<size_t>(s_pos[r]) * rope_dim + (lane - 24) * 8;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    rc[j] = cs[j * 2];
                    rs[j] = cs[j * 2 + 1];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(q2_0[j]);
            float2 f1 = __bfloat1622float2(q2_1[j]);
            q_reg[j * 2] = f0.x;
            q_reg[j * 2 + 1] = f0.y;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    q_reg[8 + j * 2] = f1.x * rc[j] - f1.y * rs[j];
                    q_reg[8 + j * 2 + 1] = f1.x * rs[j] + f1.y * rc[j];
                } else {
                    q_reg[8 + j * 2] = f1.x;
                    q_reg[8 + j * 2 + 1] = f1.y;
                }
            } else {
                q_reg[8 + j * 2] = f1.x;
                q_reg[8 + j * 2 + 1] = f1.y;
            }
        }

        float max_s = -1e30f;
        float sum_exp = 0.0f;
        const uint16_t* win_kv_seq = reinterpret_cast<const uint16_t*>(win_kv_base_raw)
            + static_cast<size_t>(seq_slot) * ring_cap * 512;
        const uint8_t* win_u8_seq = reinterpret_cast<const uint8_t*>(win_kv_base_raw)
            + static_cast<size_t>(seq_slot) * ring_cap * DS_WIN_KV_BYTES;

        for (int t = t_start; t < t_end; ++t) {
            int32_t kv_idx = __ldg(idx_row + t);
            if (kv_idx < 0) continue;
            uint4 kvv0, kvv1;
            if constexpr (QKV) {
                const uint8_t* row = win_u8_seq + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
            } else {
                const uint4* kv4 = reinterpret_cast<const uint4*>(
                    win_kv_seq + static_cast<size_t>(kv_idx) * 512);
                kvv0 = __ldg(kv4 + lane);
                kvv1 = __ldg(kv4 + lane + 32);
            }
            const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&kvv0);
            const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&kvv1);

            float2 kv_reg[8];
            float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(k2_0[j]);
                float2 f1 = __bfloat1622float2(k2_1[j]);
                kv_reg[j] = f0;
                kv_reg[4 + j] = f1;
                dot0 = attn_fma_f32x2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
                dot1 = attn_fma_f32x2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
            }
            float2 dsum = attn_add_f32x2(dot0, dot1);
            float dot = dsum.x + dsum.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            float sc = dot * softmax_scale;
            float new_max = fmaxf(max_s, sc);
            float scale_prev = (sum_exp > 0.0f) ? __expf(max_s - new_max) : 0.0f;
            float p = __expf(sc - new_max);
            sum_exp = sum_exp * scale_prev + p;
            max_s = new_max;
            float2 p2 = make_float2(p, p);
            float2 sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
                float2 nxt = attn_fma_f32x2(p2, kv_reg[i], attn_mul_f32x2(cur, sp2));
                acc_o[i * 2] = nxt.x;
                acc_o[i * 2 + 1] = nxt.y;
            }
        }

        if (num_splits > 1) {
            size_t sp_slot = static_cast<size_t>(m_idx) * num_splits + sp;
            if (sum_exp > 0.0f) {
                float* dst = split_o + (sp_slot * n_heads + h_idx) * 512;
                *reinterpret_cast<float4*>(dst + lane * 8)           = make_float4(acc_o[0],  acc_o[1],  acc_o[2],  acc_o[3]);
                *reinterpret_cast<float4*>(dst + lane * 8 + 4)       = make_float4(acc_o[4],  acc_o[5],  acc_o[6],  acc_o[7]);
                *reinterpret_cast<float4*>(dst + 256 + lane * 8)     = make_float4(acc_o[8],  acc_o[9],  acc_o[10], acc_o[11]);
                *reinterpret_cast<float4*>(dst + 256 + lane * 8 + 4) = make_float4(acc_o[12], acc_o[13], acc_o[14], acc_o[15]);
            }
            if (lane == 0) {
                split_ml[sp_slot * n_heads + h_idx] = make_float2((sum_exp > 0.0f) ? max_s : -1e30f, sum_exp);
            }
            continue;
        }

        float g_sum = sum_exp + expf(__ldg(attn_sink + h_idx) - max_s);
        float inv_sum = (sum_exp > 0.0f && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        float v0[8], v1[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v0[j * 2] = acc_o[j * 2] * inv_sum;
            v0[j * 2 + 1] = acc_o[j * 2 + 1] * inv_sum;
            float ob0 = acc_o[8 + j * 2] * inv_sum;
            float ob1 = acc_o[8 + j * 2 + 1] * inv_sum;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    float r0 = ob0 * rc[j] + ob1 * rs[j];
                    float r1 = -ob0 * rs[j] + ob1 * rc[j];
                    ob0 = r0;
                    ob1 = r1;
                }
            }
            v1[j * 2] = ob0;
            v1[j * 2 + 1] = ob1;
        }
        if constexpr (OUT_FMT == 1) {
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * 512;
            int k_blks = group_in_dim >> 5;
            int pad_k = ((k_blks + 3) / 4) * 4;
            int pad_m = ((m + 127) / 128) * 128;
            size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
            size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
            uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim;
            uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

            auto emit_half = [&](const float vv[8], int half_off) {
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vv[i]));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);
                alignas(8) uint8_t qbytes[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float q = fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f);
                    qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
                }
                int col = h_in_g * 512 + half_off + lane * 8;
                *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
                if ((lane & 3) == 0) {
                    dst_sf[mla_swizzle_sf_idx(m_idx, col >> 5, pad_k)] = ue8m0;
                }
            };
            emit_half(v0, 0);
            emit_half(v1, 256);
        } else if constexpr (OUT_FMT == 2) {
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * 512;
            int k_blks16 = group_in_dim >> 4;
            int pad_k16 = ((k_blks16 + 3) / 4) * 4;
            int pad_m = ((m + 127) / 128) * 128;
            size_t per_g_fp4 = static_cast<size_t>(m) * static_cast<size_t>(group_in_dim >> 1);
            size_t per_g_sf = static_cast<size_t>(pad_m) * static_cast<size_t>(pad_k16);
            uint8_t* dst_fp4 = o_fp8_grouped + static_cast<size_t>(g) * per_g_fp4
                + static_cast<size_t>(m_idx) * static_cast<size_t>(group_in_dim >> 1);
            uint8_t* dst_sf = o_sf_grouped + static_cast<size_t>(g) * per_g_sf;
            mla_emit_warp_8elem_wht16_nvfp4(v0, 0, lane, m_idx, h_in_g, 512, pad_k16, dst_fp4, dst_sf);
            mla_emit_warp_8elem_wht16_nvfp4(v1, 256, lane, m_idx, h_in_g, 512, pad_k16, dst_fp4, dst_sf);
        } else {
            uint4* o4 = reinterpret_cast<uint4*>(
                o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
            uint4 ov0, ov1;
            __nv_bfloat162* o2_0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
            __nv_bfloat162* o2_1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o2_0[j] = __floats2bfloat162_rn(v0[j * 2], v0[j * 2 + 1]);
                o2_1[j] = __floats2bfloat162_rn(v1[j * 2], v1[j * 2 + 1]);
            }
            o4[lane] = ov0;
            o4[lane + 32] = ov1;
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// 64-Head Shared-KV Split-KV Stage 1 (512 threads = 4 warp-groups = ALL 64 heads in 1 CTA!).
// Loads each 16-key KV tile ONCE from Grace-ATS UVA into shared s_kv[2][16][260] (4x less KV
// traffic than 16-head Stage 1, 2 cp.async instructions per thread!). Feeds existing Stage-2 merge.
template <bool FUSED_ROPE, bool DUAL_KV, bool QKV = false>
__global__ void __launch_bounds__(512, 1) sparse_mla_tc_splitkv_64h_stage1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    float* __restrict__ split_o,
    float2* __restrict__ split_ml,
    int n_heads,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    int num_splits,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr int KV_STAGES = QKV ? 1 : 2;
    auto& sm = *reinterpret_cast<MlaWgSmem<4, KV_STAGES>*>(smem_raw);

    const int sp = blockIdx.x;
    const int m_idx = blockIdx.y;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;         // 0..3 -> 16 heads each (covers all 64 heads!)
    const int w_in_g = (tid >> 5) & 3; // 0..3 -> D slices [0..127], [128..255], [256..383], [384..511]
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = wg * 16;
    const int d_warp_base = w_in_g * 128;

    const int n_tiles = (topk + 15) >> 4;
    const int tiles_per_sp = (n_tiles + num_splits - 1) / num_splits;
    const int tile_begin = sp * tiles_per_sp;
    const int tile_end = min(n_tiles, tile_begin + tiles_per_sp);

    if (tid < 64) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }
    ds_pdl_wait();

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    // Wave 43C-2: Fast-exit completely empty splits BEFORE loading Q/RoPE or writing split_o!
    {
        const int idx_begin = tile_begin << 4;
        const int idx_end = min(topk, tile_end << 4);
        int local_valid = 0;
        for (int i = idx_begin + tid; i < idx_end; i += 512) {
            if (__ldg(idx_row + i) >= 0) {
                local_valid = 1;
                break;
            }
        }
        if (!__syncthreads_or(local_valid)) {
            if (tid < 64) {
                size_t sp_slot = static_cast<size_t>(m_idx) * num_splits + sp;
                split_ml[sp_slot * n_heads + tid] = make_float2(-1e30f, 0.0f);
            }
            __syncthreads();
            ds_pdl_trigger();
            return;
        }
    }
    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * 512;
            comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
            if (comp_page_table != nullptr) {
                comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
            }
        }
    }

    const int load_r_sub = tid >> 6; // 0..7
    const int load_c4 = tid & 63;    // 0..63
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 4;
        int32_t my_kv = (lane < 16 && (t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0));
        if (tid < 16) sm.s_kv_idx[buf][tid] = my_kv;
        if (tid == 0) sm.s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        if (vmask != 0u) {
            if constexpr (QKV) {
                int r0 = load_r_sub;
                int r1 = 8 + load_r_sub;
                int32_t kv0 = __shfl_sync(0xFFFFFFFFu, my_kv, r0);
                int32_t kv1 = __shfl_sync(0xFFFFFFFFu, my_kv, r1);
                uint4* dst4_0 = reinterpret_cast<uint4*>(sm.s_kv[buf][r0]);
                uint4* dst4_1 = reinterpret_cast<uint4*>(sm.s_kv[buf][r1]);
                if constexpr (DUAL_KV) {
                    if (kv0 >= window_size && kv1 >= window_size) {
                        const uint8_t* p0 = ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv0 - window_size);
                        const uint8_t* p1 = ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv1 - window_size);
                        uint32_t d0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + load_c4 * 4));
                        uint8_t s0 = __ldg(p0 + 256 + (load_c4 >> 1));
                        uint32_t d1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + load_c4 * 4));
                        uint8_t s1 = __ldg(p1 + 256 + (load_c4 >> 1));
                        dst4_0[load_c4] = mla_dequant_comp_fp4_bf16x8(d0, s0);
                        dst4_1[load_c4] = mla_dequant_comp_fp4_bf16x8(d1, s1);
                    } else if (kv0 >= 0 && kv0 < window_size && kv1 >= 0 && kv1 < window_size) {
                        const uint8_t* p0 = win_u8_seq + static_cast<size_t>(kv0) * DS_WIN_KV_BYTES;
                        const uint8_t* p1 = win_u8_seq + static_cast<size_t>(kv1) * DS_WIN_KV_BYTES;
                        uint2 d0 = __ldg(reinterpret_cast<const uint2*>(p0 + load_c4 * 8));
                        uint8_t s0 = __ldg(p0 + 512 + (load_c4 >> 2));
                        uint2 d1 = __ldg(reinterpret_cast<const uint2*>(p1 + load_c4 * 8));
                        uint8_t s1 = __ldg(p1 + 512 + (load_c4 >> 2));
                        dst4_0[load_c4] = mla_dequant_win_mxfp8_bf16x8(d0, s0);
                        dst4_1[load_c4] = mla_dequant_win_mxfp8_bf16x8(d1, s1);
                    } else {
                        auto load_one_64h = [&](int32_t kv_i, uint4* dst4) {
                            if (kv_i >= 0) {
                                if (kv_i < window_size) {
                                    dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                        win_u8_seq + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                                } else {
                                    dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(
                                        ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i - window_size), load_c4);
                                }
                            } else {
                                dst4[load_c4] = zero4;
                            }
                        };
                        load_one_64h(kv0, dst4_0);
                        load_one_64h(kv1, dst4_1);
                    }
                } else {
                    if (kv0 >= 0 && kv1 >= 0) {
                        const uint8_t* p0 = kv_u8 + static_cast<size_t>(kv0) * DS_WIN_KV_BYTES;
                        const uint8_t* p1 = kv_u8 + static_cast<size_t>(kv1) * DS_WIN_KV_BYTES;
                        uint2 d0 = __ldg(reinterpret_cast<const uint2*>(p0 + load_c4 * 8));
                        uint8_t s0 = __ldg(p0 + 512 + (load_c4 >> 2));
                        uint2 d1 = __ldg(reinterpret_cast<const uint2*>(p1 + load_c4 * 8));
                        uint8_t s1 = __ldg(p1 + 512 + (load_c4 >> 2));
                        dst4_0[load_c4] = mla_dequant_win_mxfp8_bf16x8(d0, s0);
                        dst4_1[load_c4] = mla_dequant_win_mxfp8_bf16x8(d1, s1);
                    } else {
                        dst4_0[load_c4] = (kv0 >= 0)
                            ? ds_load_win_mxfp8_as_bf16x8(kv_u8 + static_cast<size_t>(kv0) * DS_WIN_KV_BYTES, load_c4)
                            : zero4;
                        dst4_1[load_c4] = (kv1 >= 0)
                            ? ds_load_win_mxfp8_as_bf16x8(kv_u8 + static_cast<size_t>(kv1) * DS_WIN_KV_BYTES, load_c4)
                            : zero4;
                    }
                }
            } else {
#pragma unroll
                for (int rb = 0; rb < 16; rb += 8) {
                    int r = rb + load_r_sub;
                    int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                    uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                    if (kv_i >= 0) {
                        const uint16_t* kv_ptr;
                        if constexpr (DUAL_KV) {
                            kv_ptr = (kv_i < window_size)
                                ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                                : (comp_kv_seq + static_cast<size_t>(kv_i - window_size) * 512);
                        } else {
                            kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                        }
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    } else {
                        dst4[load_c4] = zero4;
                    }
                }
            }
        }
        if constexpr (!QKV) mla_cp_async_commit();
    };

    if (tile_begin < tile_end) prefetch_tile(tile_begin, 0);

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    const float* cs_ptr = nullptr;
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            int pos = pos_ids[m_idx];
            cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
        }
    }

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
        uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
        uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3 && ks >= 4) {
                int p0 = (ks - 4) * 8 + tid4;
                int p1 = p0 + 4;
                float c0 = __ldg(cs_ptr + p0 * 2);
                float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                float c1 = __ldg(cs_ptr + p1 * 2);
                float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                a0 = mla_apply_rope_u32(a0, c0, s0);
                a1 = mla_apply_rope_u32(a1, c0, s0);
                a2 = mla_apply_rope_u32(a2, c1, s1);
                a3 = mla_apply_rope_u32(a3, c1, s1);
            }
        }
        qa0[ks] = a0;
        qa1[ks] = a1;
        qa2[ks] = a2;
        qa3[ks] = a3;
    }

    float acc_o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_o[dt][0] = 0.0f;
        acc_o[dt][1] = 0.0f;
        acc_o[dt][2] = 0.0f;
        acc_o[dt][3] = 0.0f;
    }

    const int sh = (tid >> 3) & 15;
    const int sj = (tid & 7) * 2;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    int cur_buf = 0;
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        int nxt_buf = (KV_STAGES == 1) ? 0 : (cur_buf ^ 1);
        if constexpr (KV_STAGES == 1) {
            if (tile > tile_begin) {
                __syncthreads();
                prefetch_tile(tile, 0);
            }
            if constexpr (!QKV) mla_cp_async_wait<0>();
        } else {
            bool has_next = (tile + 1 < tile_end);
            if (has_next) {
                if (tile > tile_begin) __syncthreads();
                prefetch_tile(tile + 1, nxt_buf);
                if constexpr (!QKV) mla_cp_async_wait<1>();
            } else {
                if constexpr (!QKV) mla_cp_async_wait<0>();
            }
        }
        __syncthreads();

        if (sm.s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            int32_t idx0 = sm.s_kv_idx[cur_buf][sj];
            int32_t idx1 = sm.s_kv_idx[cur_buf][sj + 1];
            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = (idx0 >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = (idx1 >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0 = (idx0 >= 0) ? __expf(sc0 - new_m) : 0.0f;
            float p1 = (idx1 >= 0) ? __expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            if (tile > tile_begin) {
                float sc_lo = sm.s_scale_prev[wg][gid];
                float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    acc_o[dt][0] *= sc_lo;
                    acc_o[dt][1] *= sc_lo;
                    acc_o[dt][2] *= sc_hi;
                    acc_o[dt][3] *= sc_hi;
                }
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3]);
            }
        }
        cur_buf = nxt_buf;
    }

    size_t sp_slot = static_cast<size_t>(m_idx) * num_splits + sp;
    float* dst_lo = split_o + (sp_slot * n_heads + h_lo) * 512 + d_warp_base;
    float* dst_hi = split_o + (sp_slot * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int off = dt * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(dst_lo + off) = make_float2(acc_o[dt][0], acc_o[dt][1]);
        *reinterpret_cast<float2*>(dst_hi + off) = make_float2(acc_o[dt][2], acc_o[dt][3]);
    }
    if (tid < 64) {
        split_ml[sp_slot * n_heads + tid] = make_float2(sm.s_max[tid >> 4][tid & 15], sm.s_sum[tid >> 4][tid & 15]);
    }
    __syncthreads();
    ds_pdl_trigger();
}

__device__ __forceinline__ bool mla_tile16_is_fast_causal(
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ pos_ids,
    int q_base,
    int q_count,
    int ring_cap,
    int sw_len) {
    if (seq_slots == nullptr || pos_ids == nullptr || q_count <= 0 || ring_cap < sw_len + q_count - 1) {
        return false;
    }
    const int slot0 = __ldg(seq_slots + q_base);
    const int p0 = __ldg(pos_ids + q_base);
    if (p0 < 0) return false;
    for (int i = 1; i < q_count; ++i) {
        if (__ldg(seq_slots + q_base + i) != slot0 || __ldg(pos_ids + q_base + i) != p0 + i) {
            return false;
        }
    }
    return true;
}

// 4-Head Q-batched Causal Sliding-Window SM103 Tensor Core FlashMLA (4 heads x 16 Q-tokens = 64 Q-vectors/CTA!).
// Shares each window_kv tile across 64 Q vectors (57x fewer KV loads than per-token, 2 cp.async/thread!).
// When SKIP_NON_CAUSAL == true, non-contiguous / multi-sequence 16-Q tiles return immediately so a
// complementary fused TC launch handles them with zero scalar fallback and zero cross-seq corruption.
template <bool FUSED_ROPE, int OUT_FMT, bool QKV = false, bool SKIP_NON_CAUSAL = false>
__global__ void __launch_bounds__(512, 1) sparse_mla_tc_causal_window_4h_kernel(
    const uint16_t* q_bf16,
    const void* __restrict__ win_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int ring_cap,
    int sw_len,
    float softmax_scale,
    int min_win_pos = 0) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaCausal4hSmem*>(smem_raw);

    const int h_blk = blockIdx.x;
    const int q_base = static_cast<int>(blockIdx.y) * 16;
    const int q_count = min(16, m - q_base);
    if (q_count <= 0) return;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;           // 0..3 -> 4 distinct heads per CTA!
    const int w_in_g = (tid >> 5) & 3; // 0..3 -> D slices [0..127], [128..255], [256..383], [384..511]
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_idx = h_blk * 4 + wg;
    const int d_warp_base = w_in_g * 128;

    if (tid < q_count) {
        sm.s_pos[tid] = pos_ids[q_base + tid];
        sm.s_slot[tid] = seq_slots[q_base + tid];
    }
    if (tid < 64) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        sm.s_fast_causal = mla_tile16_is_fast_causal(seq_slots, pos_ids, q_base, q_count, ring_cap, sw_len) ? 1 : 0;
    }
    __syncthreads();

    if constexpr (SKIP_NON_CAUSAL) {
        if (sm.s_fast_causal == 0) return;
    }

    if (sm.s_fast_causal != 0) {
        const int p0 = sm.s_pos[0];
        const int slot = sm.s_slot[0];
        const int k_start = max(min_win_pos, p0 - (sw_len - 1));
        const int k_end = p0 + q_count;
        const int n_tiles = (k_end - k_start + 15) >> 4;
        const uint16_t* win_kv_seq = reinterpret_cast<const uint16_t*>(win_kv_base_raw)
            + static_cast<size_t>(slot) * ring_cap * 512;
        const uint8_t* win_u8_seq = reinterpret_cast<const uint8_t*>(win_kv_base_raw)
            + static_cast<size_t>(slot) * ring_cap * DS_WIN_KV_BYTES;

        const int load_r_sub = tid >> 6; // 0..7
        const int load_c4 = tid & 63;    // 0..63
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        auto prefetch_tile = [&](int tile, int buf) {
            int t_start = k_start + (tile << 4);
#pragma unroll
            for (int rb = 0; rb < 16; rb += 8) {
                int r = rb + load_r_sub;
                int kp = t_start + r;
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                if (kp < k_end) {
                    int kv_slot = kp % ring_cap;
                    if constexpr (QKV) {
                        dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                            win_u8_seq + static_cast<size_t>(kv_slot) * DS_WIN_KV_BYTES, load_c4);
                    } else {
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            win_kv_seq + static_cast<size_t>(kv_slot) * 512);
                        mla_cp_async_16(dst4 + load_c4, src4 + load_c4);
                    }
                } else {
                    dst4[load_c4] = zero4;
                }
            }
            if constexpr (!QKV) mla_cp_async_commit();
        };

        if (n_tiles > 0) prefetch_tile(0, 0);

        const int r_lo = gid;
        const int r_hi = gid + 8;
        const bool valid_lo = (r_lo < q_count);
        const bool valid_hi = (r_hi < q_count);
        const int m_lo = q_base + r_lo;
        const int m_hi = q_base + r_hi;

        const uint32_t* q_lo_row = valid_lo
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_lo) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;
        const uint32_t* q_hi_row = valid_hi
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_hi) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;

        uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3) {
                const float* cs_lo_ptr = valid_lo ? (cos_sin + static_cast<size_t>(p0 + r_lo) * rope_dim) : nullptr;
                const float* cs_hi_ptr = valid_hi ? (cos_sin + static_cast<size_t>(p0 + r_hi) * rope_dim) : nullptr;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a0 = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
                    uint32_t a2 = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
                    uint32_t a1 = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
                    uint32_t a3 = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
                    if (ks >= 4) {
                        int pr0 = (ks - 4) * 8 + tid4;
                        int pr1 = pr0 + 4;
                        if (valid_lo) {
                            a0 = mla_apply_rope_u32(a0, __ldg(cs_lo_ptr + pr0 * 2), __ldg(cs_lo_ptr + pr0 * 2 + 1));
                            a2 = mla_apply_rope_u32(a2, __ldg(cs_lo_ptr + pr1 * 2), __ldg(cs_lo_ptr + pr1 * 2 + 1));
                        }
                        if (valid_hi) {
                            a1 = mla_apply_rope_u32(a1, __ldg(cs_hi_ptr + pr0 * 2), __ldg(cs_hi_ptr + pr0 * 2 + 1));
                            a3 = mla_apply_rope_u32(a3, __ldg(cs_hi_ptr + pr1 * 2), __ldg(cs_hi_ptr + pr1 * 2 + 1));
                        }
                    }
                    qa0[ks] = a0; qa1[ks] = a1; qa2[ks] = a2; qa3[ks] = a3;
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    qa0[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
                    qa2[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
                    qa1[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
                    qa3[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
                }
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
                qa2[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
                qa1[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
                qa3[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
            }
        }

        float acc_lo[16][2];
        float acc_hi[16][2];
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            acc_lo[dt][0] = 0.0f; acc_lo[dt][1] = 0.0f;
            acc_hi[dt][0] = 0.0f; acc_hi[dt][1] = 0.0f;
        }

        const int sh = (tid >> 3) & 15;
        const int sj = (tid & 7) * 2;
        const int d_u32_base = d_warp_base >> 1;
        const int mat = lane >> 3;
        const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
        const int qk_lcol = (mat & 1) << 2;
        const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
        const int pv_lcol = (mat >> 1) << 2;

        int cur_buf = 0;
        for (int tile = 0; tile < n_tiles; ++tile) {
            int nxt_buf = cur_buf ^ 1;
            bool has_next = (tile + 1 < n_tiles);
            if (has_next) {
                if (tile > 0) __syncthreads();
                prefetch_tile(tile + 1, nxt_buf);
                if constexpr (!QKV) mla_cp_async_wait<1>();
            } else {
                if constexpr (!QKV) mla_cp_async_wait<0>();
            }
            __syncthreads();

            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(kb0_0, kb1_0, kb0_1, kb1_1, &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(s0_0, s0_1, s0_2, s0_3, qa0[ks], qa1[ks], qa2[ks], qa3[ks], kb0_0, kb1_0, s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(s1_0, s1_1, s1_2, s1_3, qa0[ks], qa1[ks], qa2[ks], qa3[ks], kb0_1, kb1_1, s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            int t_start = k_start + (tile << 4);
            int kp0 = t_start + sj;
            int kp1 = kp0 + 1;
            int q_pos = p0 + sh;
            bool v0 = (sh < q_count) && (kp0 < k_end) && (static_cast<uint32_t>(q_pos - kp0) < static_cast<uint32_t>(sw_len));
            bool v1 = (sh < q_count) && (kp1 < k_end) && (static_cast<uint32_t>(q_pos - kp1) < static_cast<uint32_t>(sw_len));

            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = v0 ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = v1 ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
            float p0_v = v0 ? expf(sc0 - new_m) : 0.0f;
            float p1_v = v1 ? expf(sc1 - new_m) : 0.0f;
            float tsum = p0_v + p1_v;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0_v, p1_v);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo; acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi; acc_hi[dt][1] *= sc_hi;
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3, vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3, vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
            cur_buf = nxt_buf;
        }

        const float sink_val = __ldg(attn_sink + h_idx);
        const float sum_lo = sm.s_sum[wg][r_lo];
        const float sum_hi = sm.s_sum[wg][r_hi];
        const float inv_lo = (valid_lo && sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_val - sm.s_max[wg][r_lo]))) : 0.0f;
        const float inv_hi = (valid_hi && sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_val - sm.s_max[wg][r_hi]))) : 0.0f;

        const float* cs_lo_ep = nullptr;
        const float* cs_hi_ep = nullptr;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3) {
                if (valid_lo) cs_lo_ep = cos_sin + static_cast<size_t>(p0 + r_lo) * rope_dim;
                if (valid_hi) cs_hi_ep = cos_sin + static_cast<size_t>(p0 + r_hi) * rope_dim;
            }
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            float l0 = acc_lo[dt][0] * inv_lo;
            float l1 = acc_lo[dt][1] * inv_lo;
            float h0 = acc_hi[dt][0] * inv_hi;
            float h1 = acc_hi[dt][1] * inv_hi;
            if constexpr (FUSED_ROPE) {
                if (w_in_g == 3 && dt >= 8) {
                    int rp = (dt - 8) * 4 + tid4;
                    if (valid_lo) {
                        float c = __ldg(cs_lo_ep + rp * 2);
                        float s = __ldg(cs_lo_ep + rp * 2 + 1);
                        float rl0 = l0 * c + l1 * s;
                        float rl1 = -l0 * s + l1 * c;
                        l0 = rl0; l1 = rl1;
                    }
                    if (valid_hi) {
                        float c = __ldg(cs_hi_ep + rp * 2);
                        float s = __ldg(cs_hi_ep + rp * 2 + 1);
                        float rh0 = h0 * c + h1 * s;
                        float rh1 = -h0 * s + h1 * c;
                        h0 = rh0; h1 = rh1;
                    }
                }
            }
            acc_lo[dt][0] = l0; acc_lo[dt][1] = l1;
            acc_hi[dt][0] = h0; acc_hi[dt][1] = h1;
        }

        mla_emit_warp_128d<OUT_FMT>(
            acc_lo, acc_hi, valid_lo, valid_hi, m_lo, m_hi, h_idx, h_idx,
            d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
        __syncthreads();
        ds_pdl_trigger();
        return;
    }

    // Dynamic fallback for non-contiguous / multi-sequence batches.
    for (int r = w_in_g; r < q_count; r += 4) {
        int m_idx = q_base + r;
        int seq_slot = sm.s_slot[r];
        const uint4* q4 = reinterpret_cast<const uint4*>(
            q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
        const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * sw_len;

        float q_reg[16], acc_o[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

        uint4 qv0 = __ldg(q4 + lane);
        uint4 qv1 = __ldg(q4 + lane + 32);
        const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
        const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);

        float rc[4], rs[4];
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                const float* cs = cos_sin + static_cast<size_t>(sm.s_pos[r]) * rope_dim + (lane - 24) * 8;
#pragma unroll
                for (int j = 0; j < 4; ++j) { rc[j] = cs[j * 2]; rs[j] = cs[j * 2 + 1]; }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(q2_0[j]);
            float2 f1 = __bfloat1622float2(q2_1[j]);
            q_reg[j * 2] = f0.x; q_reg[j * 2 + 1] = f0.y;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    q_reg[8 + j * 2] = f1.x * rc[j] - f1.y * rs[j];
                    q_reg[8 + j * 2 + 1] = f1.x * rs[j] + f1.y * rc[j];
                } else {
                    q_reg[8 + j * 2] = f1.x; q_reg[8 + j * 2 + 1] = f1.y;
                }
            } else {
                q_reg[8 + j * 2] = f1.x; q_reg[8 + j * 2 + 1] = f1.y;
            }
        }

        float max_s = -1e30f, sum_exp = 0.0f;
        const uint16_t* win_kv_seq = reinterpret_cast<const uint16_t*>(win_kv_base_raw)
            + static_cast<size_t>(seq_slot) * ring_cap * 512;
        const uint8_t* win_u8_seq = reinterpret_cast<const uint8_t*>(win_kv_base_raw)
            + static_cast<size_t>(seq_slot) * ring_cap * DS_WIN_KV_BYTES;
        for (int t = 0; t < sw_len; ++t) {
            int32_t kv_idx = __ldg(idx_row + t);
            if (kv_idx < 0) continue;
            uint4 kvv0, kvv1;
            if constexpr (QKV) {
                const uint8_t* row = win_u8_seq + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
            } else {
                const uint4* kv4 = reinterpret_cast<const uint4*>(win_kv_seq + static_cast<size_t>(kv_idx) * 512);
                kvv0 = __ldg(kv4 + lane);
                kvv1 = __ldg(kv4 + lane + 32);
            }
            const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&kvv0);
            const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&kvv1);
            float2 kv_reg[8];
            float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(k2_0[j]);
                float2 f1 = __bfloat1622float2(k2_1[j]);
                kv_reg[j] = f0; kv_reg[4 + j] = f1;
                dot0 = attn_fma_f32x2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
                dot1 = attn_fma_f32x2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
            }
            float2 dsum = attn_add_f32x2(dot0, dot1);
            float dot = dsum.x + dsum.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float sc = dot * softmax_scale;
            float new_max = fmaxf(max_s, sc);
            float scale_prev = expf(max_s - new_max);
            float p = expf(sc - new_max);
            sum_exp = sum_exp * scale_prev + p;
            max_s = new_max;
            float2 p2 = make_float2(p, p), sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
                float2 nxt = attn_fma_f32x2(p2, kv_reg[i], attn_mul_f32x2(cur, sp2));
                acc_o[i * 2] = nxt.x; acc_o[i * 2 + 1] = nxt.y;
            }
        }
        float g_sum = sum_exp + expf(__ldg(attn_sink + h_idx) - max_s);
        float inv_sum = (sum_exp > 0.0f && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        float v0[8], v1[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v0[j * 2] = acc_o[j * 2] * inv_sum;
            v0[j * 2 + 1] = acc_o[j * 2 + 1] * inv_sum;
            float ob0 = acc_o[8 + j * 2] * inv_sum;
            float ob1 = acc_o[8 + j * 2 + 1] * inv_sum;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    float r0 = ob0 * rc[j] + ob1 * rs[j];
                    float r1 = -ob0 * rs[j] + ob1 * rc[j];
                    ob0 = r0; ob1 = r1;
                }
            }
            v1[j * 2] = ob0; v1[j * 2 + 1] = ob1;
        }
        if constexpr (OUT_FMT == 1) {
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * 512;
            int k_blks = group_in_dim >> 5;
            int pad_k = ((k_blks + 3) / 4) * 4;
            int pad_m = ((m + 127) / 128) * 128;
            size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
            size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
            uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim;
            uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;
            auto emit_half = [&](const float vv[8], int half_off) {
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vv[i]));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);
                uint8_t qbytes[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
                        fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
                }
                int col = h_in_g * 512 + half_off + lane * 8;
                *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
                if ((lane & 3) == 0) dst_sf[mla_swizzle_sf_idx(m_idx, col >> 5, pad_k)] = ue8m0;
            };
            emit_half(v0, 0);
            emit_half(v1, 256);
        } else if constexpr (OUT_FMT == 2) {
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * 512;
            int k_blks16 = group_in_dim >> 4;
            int pad_k16 = ((k_blks16 + 3) / 4) * 4;
            int pad_m = ((m + 127) / 128) * 128;
            size_t per_g_fp4 = static_cast<size_t>(m) * static_cast<size_t>(group_in_dim >> 1);
            size_t per_g_sf = static_cast<size_t>(pad_m) * static_cast<size_t>(pad_k16);
            uint8_t* dst_fp4 = o_fp8_grouped + static_cast<size_t>(g) * per_g_fp4
                + static_cast<size_t>(m_idx) * static_cast<size_t>(group_in_dim >> 1);
            uint8_t* dst_sf = o_sf_grouped + static_cast<size_t>(g) * per_g_sf;
            mla_emit_warp_8elem_wht16_nvfp4(v0, 0, lane, m_idx, h_in_g, 512, pad_k16, dst_fp4, dst_sf);
            mla_emit_warp_8elem_wht16_nvfp4(v1, 256, lane, m_idx, h_in_g, 512, pad_k16, dst_fp4, dst_sf);
        } else {
            uint4* o4 = reinterpret_cast<uint4*>(o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
            uint4 ov0, ov1;
            __nv_bfloat162* o2_0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
            __nv_bfloat162* o2_1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o2_0[j] = __floats2bfloat162_rn(v0[j * 2], v0[j * 2 + 1]);
                o2_1[j] = __floats2bfloat162_rn(v1[j * 2], v1[j * 2 + 1]);
            }
            o4[lane] = ov0;
            o4[lane + 32] = ov1;
        }
    }
}

// Single-Pass Fused Multi-Head-Group SM103 Tensor Core FlashMLA (for m >= 32, arbitrary M up to 1M!).
// Eliminates split_o HBM traffic, Stage-2 merge kernel launch, and the MLA_MAX_TOTAL_SPLITS cap while
// sharing each KV tile across WG_PER_CTA * 16 heads (16 / 32 / 64 heads per CTA) with 2- or 4-stage
// cp.async prefetching (4-stage hides Grace-C2C compress_kv latency at 0 occupancy loss on WG=4!).
template <bool FUSED_ROPE, int OUT_FMT, bool DUAL_KV, int WG_PER_CTA, int KV_STAGES = 2, bool QKV = false, bool SKIP_CAUSAL_TILE = false>
__global__ void __launch_bounds__(WG_PER_CTA * 128, (WG_PER_CTA == 1 ? 3 : (WG_PER_CTA == 2 ? 2 : 1)))
sparse_mla_tc_fused_kernel(
    const uint16_t* q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    if constexpr (SKIP_CAUSAL_TILE) {
        __shared__ int s_skip_causal;
        if (threadIdx.x == 0) {
            const int q_base = static_cast<int>(blockIdx.y) & ~15;
            const int q_count = min(16, m - q_base);
            s_skip_causal = mla_tile16_is_fast_causal(seq_slots, pos_ids, q_base, q_count, window_size, topk) ? 1 : 0;
        }
        __syncthreads();
        if (s_skip_causal != 0) return;
    }
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaWgSmem<WG_PER_CTA, KV_STAGES>*>(smem_raw);

    const int hblk = blockIdx.x;
    const int m_idx = blockIdx.y;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;           // 0 .. WG_PER_CTA - 1
    const int w_in_g = (tid >> 5) & 3; // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = (hblk * WG_PER_CTA + wg) * 16;
    const int d_warp_base = w_in_g * 128;

    const int n_tiles = (topk + 15) >> 4;
    const int pos_tok = (DUAL_KV && pos_ids != nullptr) ? pos_ids[m_idx] : -1;
    // Exact valid-tile compaction for DeepSeek-V4.1 DUAL_KV (`SLIDING_WINDOW=128` + `INDEX_TOPK=512`):
    // avoids looping 30+ guaranteed-empty `-1` tiles on short/medium contexts while remaining 100%
    // bit-exact for every `pos` from 0 to 1,048,576!
    int win_tiles = n_tiles;
    int eff_tiles = n_tiles;
    bool split_dual = false;
    if constexpr (DUAL_KV) {
        if (pos_tok >= 0) {
            const int active_p_tiles = (pos_tok + 16) >> 4;
            if (comp_kv_base_raw == nullptr && topk == 128) {
                eff_tiles = max(1, min(n_tiles, active_p_tiles));
                win_tiles = eff_tiles;
            } else if (comp_kv_base_raw != nullptr && topk > 128 && (topk & 15) == 0) {
                win_tiles = min(8, active_p_tiles);
                int comp_tiles = min(n_tiles - 8, active_p_tiles);
                eff_tiles = max(1, win_tiles + comp_tiles);
                split_dual = (win_tiles < 8);
            }
        }
    }
    auto map_tile = [&](int it) -> int {
        return (split_dual && it >= win_tiles) ? (8 + (it - win_tiles)) : it;
    };
    if (tid < WG_PER_CTA * 16) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            if constexpr (QKV) {
                comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
                if (comp_page_table != nullptr) {
                    comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
                }
            } else {
                comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * 512;
            }
        }
    }

    const int load_r_sub = tid >> 6; // 0 .. 2*WG_PER_CTA - 1
    const int load_c4 = tid & 63;    // 0..63
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 4;
        int32_t my_kv = (lane < 16 && (t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0));
        if (tid < 16) sm.s_kv_idx[buf][tid] = my_kv;
        if (tid == 0) sm.s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        if (vmask != 0u) {
            if constexpr (QKV) {
                constexpr int ROWS_PER_T = 8 / WG_PER_CTA;
                if constexpr (DUAL_KV) {
                    uint32_t win_mask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0) && (my_kv < window_size));
                    uint32_t comp_mask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= window_size));
                    if (win_mask == 0u) {
                        const uint8_t* ptrs[ROWS_PER_T];
#pragma unroll
                        for (int k = 0; k < ROWS_PER_T; ++k) {
                            int r = k * (2 * WG_PER_CTA) + load_r_sub;
                            int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                            ptrs[k] = (kv_i >= 0)
                                ? ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i - window_size)
                                : nullptr;
                        }
                        uint32_t p4[ROWS_PER_T];
                        uint8_t sf[ROWS_PER_T];
#pragma unroll
                        for (int k = 0; k < ROWS_PER_T; ++k) {
                            if (ptrs[k] != nullptr) {
                                p4[k] = __ldg(reinterpret_cast<const uint32_t*>(ptrs[k] + load_c4 * 4));
                                sf[k] = __ldg(ptrs[k] + 256 + (load_c4 >> 1));
                            }
                        }
#pragma unroll
                        for (int k = 0; k < ROWS_PER_T; ++k) {
                            int r = k * (2 * WG_PER_CTA) + load_r_sub;
                            uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                            dst4[load_c4] = (ptrs[k] != nullptr)
                                ? mla_dequant_comp_fp4_bf16x8(p4[k], sf[k])
                                : zero4;
                        }
                    } else if (comp_mask == 0u) {
                        const uint8_t* ptrs[ROWS_PER_T];
#pragma unroll
                        for (int k = 0; k < ROWS_PER_T; ++k) {
                            int r = k * (2 * WG_PER_CTA) + load_r_sub;
                            int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                            ptrs[k] = (kv_i >= 0)
                                ? (win_u8_seq + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES)
                                : nullptr;
                        }
                        uint2 p8[ROWS_PER_T];
                        uint8_t sf[ROWS_PER_T];
#pragma unroll
                        for (int k = 0; k < ROWS_PER_T; ++k) {
                            if (ptrs[k] != nullptr) {
                                p8[k] = __ldg(reinterpret_cast<const uint2*>(ptrs[k] + load_c4 * 8));
                                sf[k] = __ldg(ptrs[k] + 512 + (load_c4 >> 2));
                            }
                        }
#pragma unroll
                        for (int k = 0; k < ROWS_PER_T; ++k) {
                            int r = k * (2 * WG_PER_CTA) + load_r_sub;
                            uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                            dst4[load_c4] = (ptrs[k] != nullptr)
                                ? mla_dequant_win_mxfp8_bf16x8(p8[k], sf[k])
                                : zero4;
                        }
                    } else {
#pragma unroll
                        for (int rb = 0; rb < 16; rb += 2 * WG_PER_CTA) {
                            int r = rb + load_r_sub;
                            int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                            uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                            if (kv_i >= 0) {
                                if (kv_i < window_size) {
                                    dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                        win_u8_seq + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                                } else {
                                    dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(
                                        ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i - window_size), load_c4);
                                }
                            } else {
                                dst4[load_c4] = zero4;
                            }
                        }
                    }
                } else {
                    const uint8_t* ptrs[ROWS_PER_T];
#pragma unroll
                    for (int k = 0; k < ROWS_PER_T; ++k) {
                        int r = k * (2 * WG_PER_CTA) + load_r_sub;
                        int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                        ptrs[k] = (kv_i >= 0)
                            ? (kv_u8 + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES)
                            : nullptr;
                    }
                    uint2 p8[ROWS_PER_T];
                    uint8_t sf[ROWS_PER_T];
#pragma unroll
                    for (int k = 0; k < ROWS_PER_T; ++k) {
                        if (ptrs[k] != nullptr) {
                            p8[k] = __ldg(reinterpret_cast<const uint2*>(ptrs[k] + load_c4 * 8));
                            sf[k] = __ldg(ptrs[k] + 512 + (load_c4 >> 2));
                        }
                    }
#pragma unroll
                    for (int k = 0; k < ROWS_PER_T; ++k) {
                        int r = k * (2 * WG_PER_CTA) + load_r_sub;
                        uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                        dst4[load_c4] = (ptrs[k] != nullptr)
                            ? mla_dequant_win_mxfp8_bf16x8(p8[k], sf[k])
                            : zero4;
                    }
                }
            } else {
#pragma unroll
                for (int rb = 0; rb < 16; rb += 2 * WG_PER_CTA) {
                    int r = rb + load_r_sub;
                    int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                    uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                    if (kv_i >= 0) {
                        const uint16_t* kv_ptr;
                        if constexpr (DUAL_KV) {
                            kv_ptr = (kv_i < window_size)
                                ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                                : (comp_kv_seq + static_cast<size_t>(kv_i - window_size) * 512);
                        } else {
                            kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                        }
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    } else {
                        dst4[load_c4] = zero4;
                    }
                }
            }
        }
        if constexpr (!QKV) mla_cp_async_commit();
    };

    if (eff_tiles > 0) prefetch_tile(map_tile(0), 0);
    if constexpr (KV_STAGES == 4) {
        if (eff_tiles > 1) prefetch_tile(map_tile(1), 1);
        if (eff_tiles > 2) prefetch_tile(map_tile(2), 2);
    }

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            int pos = pos_ids[m_idx];
            const float* cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
                uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
                uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
                if (ks >= 4) {
                    int p0 = (ks - 4) * 8 + tid4;
                    int p1 = p0 + 4;
                    float c0 = __ldg(cs_ptr + p0 * 2);
                    float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                    float c1 = __ldg(cs_ptr + p1 * 2);
                    float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                    a0 = mla_apply_rope_u32(a0, c0, s0);
                    a1 = mla_apply_rope_u32(a1, c0, s0);
                    a2 = mla_apply_rope_u32(a2, c1, s1);
                    a3 = mla_apply_rope_u32(a3, c1, s1);
                }
                qa0[ks] = a0;
                qa1[ks] = a1;
                qa2[ks] = a2;
                qa3[ks] = a3;
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
                qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
                qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
            }
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
            qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
            qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
            qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
        }
    }

    float acc_lo[16][2];
    float acc_hi[16][2];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_lo[dt][0] = 0.0f;
        acc_lo[dt][1] = 0.0f;
        acc_hi[dt][0] = 0.0f;
        acc_hi[dt][1] = 0.0f;
    }

    const int sh = (tid >> 3) & 15;
    const int sj = (tid & 7) * 2;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    for (int tile = 0; tile < eff_tiles; ++tile) {
        int cur_buf = (KV_STAGES == 1) ? 0 : (tile & (KV_STAGES - 1));
        if constexpr (KV_STAGES == 1) {
            // QKV=true loads & FP4-dequants synchronously via __ldg (no cp.async), so single-stage
            // SMEM is 100% bit-exact while slashing MlaWgSmem<4,1> to 35,920 B (35.08 KiB <= 36 KiB)!
            if (tile > 0) {
                __syncthreads();
                prefetch_tile(map_tile(tile), 0);
            }
            if constexpr (!QKV) mla_cp_async_wait<0>();
        } else if constexpr (KV_STAGES == 4) {
            if (tile + 3 < eff_tiles) {
                if (tile > 0) __syncthreads();
                prefetch_tile(map_tile(tile + 3), (tile + 3) & 3);
                if constexpr (!QKV) mla_cp_async_wait<3>();
            } else if (tile + 2 < eff_tiles) {
                if constexpr (!QKV) mla_cp_async_wait<2>();
            } else if (tile + 1 < eff_tiles) {
                if constexpr (!QKV) mla_cp_async_wait<1>();
            } else {
                if constexpr (!QKV) mla_cp_async_wait<0>();
            }
        } else {
            int nxt_buf = cur_buf ^ 1;
            bool has_next = (tile + 1 < eff_tiles);
            if (has_next) {
                if (tile > 0) __syncthreads();
                prefetch_tile(map_tile(tile + 1), nxt_buf);
                if constexpr (!QKV) mla_cp_async_wait<1>();
            } else {
                if constexpr (!QKV) mla_cp_async_wait<0>();
            }
        }
        __syncthreads();

        if (sm.s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            int32_t idx0 = sm.s_kv_idx[cur_buf][sj];
            int32_t idx1 = sm.s_kv_idx[cur_buf][sj + 1];
            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = (idx0 >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = (idx1 >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0 = (idx0 >= 0) ? __expf(sc0 - new_m) : 0.0f;
            float p1 = (idx1 >= 0) ? __expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo;
                acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi;
                acc_hi[dt][1] *= sc_hi;
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
        }
    }

    const float sink_lo = __ldg(attn_sink + h_lo);
    const float sink_hi = __ldg(attn_sink + h_hi);
    const float sum_lo = sm.s_sum[wg][gid];
    const float sum_hi = sm.s_sum[wg][gid + 8];
    const float inv_lo = (sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_lo - sm.s_max[wg][gid]))) : 0.0f;
    const float inv_hi = (sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_hi - sm.s_max[wg][gid + 8]))) : 0.0f;

    const float* cs_epilogue = nullptr;
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            cs_epilogue = cos_sin + static_cast<size_t>(pos_ids[m_idx]) * rope_dim;
        }
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        float l0 = acc_lo[dt][0] * inv_lo;
        float l1 = acc_lo[dt][1] * inv_lo;
        float h0 = acc_hi[dt][0] * inv_hi;
        float h1 = acc_hi[dt][1] * inv_hi;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3 && dt >= 8) {
                int rp = (dt - 8) * 4 + tid4;
                float c = __ldg(cs_epilogue + rp * 2);
                float s = __ldg(cs_epilogue + rp * 2 + 1);
                float rl0 = l0 * c + l1 * s;
                float rl1 = -l0 * s + l1 * c;
                float rh0 = h0 * c + h1 * s;
                float rh1 = -h0 * s + h1 * c;
                l0 = rl0;
                l1 = rl1;
                h0 = rh0;
                h1 = rh1;
            }
        }
        acc_lo[dt][0] = l0;
        acc_lo[dt][1] = l1;
        acc_hi[dt][0] = h0;
        acc_hi[dt][1] = h1;
    }

    mla_emit_warp_128d<OUT_FMT>(
        acc_lo, acc_hi, true, true, m_idx, m_idx, h_lo, h_hi,
        d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
}

// =============================================================================
// Wave 35A: Multi-Query Shared-Prefix / Same-Slot Group-Q Cascade MLA (SAGE_MLA_CASCADE=1, opt-in; default OFF)
//   4 queries x 16 heads = 64 Q-vectors/CTA (512 threads, 4 WGs, 1 WG per query):
//   - Same-slot groups (DSpark vlen=6/16/32 verify & prefill): deduplicates BOTH window KV
//     (exact 256-slot bitmap respecting every -1 bounded mask!) AND compressed KV (parallel
//     binary-search deduplication of sorted topk_idxs) -> up to 4x fewer KV loads & FP4 dequants!
//   - Distinct-slot shared-prefix groups (paged KvPark decode): deduplicates all compressed KV
//     entries sharing identical physical pages in `comp_page_table`!
//   - 100% bit-exact: per-query `pos_ids[q]` forward/inverse RoPE & exact per-query `qmask` gating!
// =============================================================================
static inline bool mla_use_cascade() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_MLA_CASCADE");
        cached = (env && env[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

// Wave 45A: Tri-state GroupQ-SplitKV gate (`SAGE_MLA_GROUPQ_SPLITKV`):
//   0 => force OFF everywhere
//   1 => force ON everywhere
//  -1 => AUTO (default when unset):
//        - OFF for `n_heads == 64` (Wide-DP4 `c16`/`c32`/`ctx32k` -> uses 64h single-Q SplitKV
//          with exact 1-wave SM-fit splits, avoiding 3.5-7.0 GB/step `g_mla_split_o` blowup)
//        - OFF for `n_heads < 64` when `sub_m <= 8 && max_comp_len <= 512` (Narrow-TP4 `c1`
//          short context -> uses 16h SplitKV with fast empty-split exit & zero sched overhead)
//        - ON  for `n_heads < 64` when `sub_m > 8 || max_comp_len > 512` (Narrow-TP4 `c8` and
//          long contexts `ctx2k..ctx128k` where 4-Q KV dedup wins)
static inline int mla_groupq_splitkv_mode() {
    static int cached = -2;
    if (cached == -2) {
        const char* env = getenv("SAGE_MLA_GROUPQ_SPLITKV");
        if (env && env[0] == '0') cached = 0;
        else if (env && env[0] == '1') cached = 1;
        else cached = -1;
    }
    return cached;
}

static inline bool mla_use_groupq_splitkv(int sub_m, int n_heads, int max_comp_len) {
    (void)max_comp_len;
    const int mode = mla_groupq_splitkv_mode();
    if (mode >= 0) return mode != 0;
    // Wave 47D: Proven by NARROW_TP_PHASE_PROFILE A/B on 4x RTX PRO 6000:
    // - `sub_m <= 16` (`c1`, `ctx128k`, `ctx32k` b=16): `16h SplitKV` beats `GroupQ-16h` by
    //   0.42–0.89 ms (zero `build_det_sched` + 10x higher SM occupancy + 100% L2 KV sharing).
    // - `sub_m > 16` (`c8` b=48/64, `ctx32k` b=48/64): `GroupQ-16h` wins by 0.70–0.81 ms.
    return (n_heads < 64) && (sub_m > 16);
}

static inline bool mla_decode_causal_win_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_MLA_DECODE_CAUSAL_WIN");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

// Wave 70C-2A: Split-K factor for 16-head decode causal sliding-window kernel (b=2..8, 20 SWA layers).
// Default 4 -> dim3(n_heads, split_k) = 64 CTAs (4x parallelism on both single-seq TC and multi-seq fallback);
// 0 or 1 disables split-K for clean A/B against legacy 16-CTA single-pass.
static inline int mla_causal_splitk() {
    static int cached = -1;
    if (cached < 0) {
        int v = 1;
        if (const char* env = getenv("SAGE_MLA_CAUSAL_SPLITK")) {
            v = atoi(env);
        }
        if (v <= 1) v = 1;
        else if (v > 8) v = 8;
        cached = v;
    }
    return cached;
}

// Wave 70C-2A: Max split-K cap for Narrow-TP4 16-head dual-KV layers at low batch (m=5..8).
// Default 16 (lifts 60..80 CTAs -> 70..112 CTAs on n_tiles=40 and 60..96 CTAs on n_tiles=24);
// 10 restores Wave 52D legacy cap for clean A/B.
static inline int mla_lowm_max_sp() {
    static int cached = -1;
    if (cached < 0) {
        int v = 10;
        if (const char* env = getenv("SAGE_MLA_LOWM_MAX_SP")) {
            v = atoi(env);
        }
        if (v < 1) v = 1;
        else if (v > 32) v = 32;
        cached = v;
    }
    return cached;
}

static inline int mla_16h_max_sp_override() {
    static int cached = -2;
    if (cached == -2) {
        cached = -1;
        if (const char* env = getenv("SAGE_MLA_16H_MAX_SP")) {
            int v = atoi(env);
            if (v >= 1 && v <= 40) cached = v;
        }
    }
    return cached;
}

// Wave 46B: Zero-sched contiguous fast path inside GroupQ schedule builders (default ON; opt-out `=0`).
static inline bool mla_groupq_fast_contig() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_MLA_GROUPQ_FAST_CONTIG");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

// Wave 46B: Opt-in pre-built per-q_group schedule kernel for long-context GroupQ Split-KV (default OFF; `=1` to test).
static inline bool mla_groupq_presched_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_MLA_GROUPQ_PRESCHED");
        cached = (env && env[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

// Wave 56B: Opt-in cross-layer cached presched GroupQ-Cascade / GroupQ-SplitKV dispatch (default OFF; `=1` to enable).
static inline bool mla_presched_cascade_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_MLA_PRESCHED_CASCADE");
        cached = (env && env[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

static inline bool mla_use_fp8() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_MLA_FP8");
        cached = (env && env[0] == '0') ? 0 : 1; // Wave 57: Default ON for m>=160 (verified vok 3/3 PASS, 9,042 tok/s parallel-256x!)
    }
    return cached != 0;
}

// Wave 65C: Opt-in native SM120 FP8 PxV Tensor Core (`m16n8k32.e4m3.e4m3.ue8m0`, KV_TILE=32) inside
// `sparse_mla_tc_fused_mxfp8qk_kernel` (default OFF `0`; set `SAGE_MLA_FP8_PV=1` for A/B testing).
static inline bool mla_use_fp8_pv() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_MLA_FP8_PV");
        cached = (env && env[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

// Wave 64B-2: Extend `sparse_mla_tc_fused_mxfp8qk_kernel` from `m >= 160` (`WG=4`) down to `m >= 32`
// via `WG=1/2` when `SAGE_MLA_FP8` is active (default ON; set `SAGE_MLA_FP8_LOWM=0` to opt out).
static inline bool mla_use_fp8_lowm() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_MLA_FP8_LOWM");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

__device__ __forceinline__ uint32_t mla_pack_sched_entry(int32_t kv, int owner_q, uint8_t qmask) {
    return (static_cast<uint32_t>(kv) & 0x03FFFFFFu)
         | (static_cast<uint32_t>(owner_q & 3) << 26)
         | (static_cast<uint32_t>(qmask & 0xFu) << 28);
}

__device__ __forceinline__ int32_t mla_unpack_sched_kv(uint32_t p) {
    return static_cast<int32_t>(p & 0x03FFFFFFu);
}

__device__ __forceinline__ int mla_unpack_sched_owner(uint32_t p) {
    return static_cast<int>((p >> 26) & 3u);
}

__device__ __forceinline__ uint8_t mla_unpack_sched_qmask(uint32_t p) {
    return static_cast<uint8_t>(p >> 28);
}

template <bool COND, typename T, typename F>
struct MlaTypeCond {
    using type = T;
};

template <typename T, typename F>
struct MlaTypeCond<false, T, F> {
    using type = F;
};

// Wave 56B: Compact 35.06 KiB (<= 36 KiB) SMEM layout when consuming pre-built cross-layer presched!
struct alignas(16) MlaGroupQCascadePreSchedSmem {
    alignas(16) uint32_t s_kv[16][260];         // 16,640 B (tile KV in BF16)
    alignas(16) float2   s_scores[4][4][16][8]; // 16,384 B
    uint32_t s_p[4][16][8];                     //  2,048 B
    float    s_max[4][16];                      //    256 B
    float    s_sum[4][16];                      //    256 B
    float    s_scale_prev[4][16];               //    256 B
    int32_t  s_q_slot[4];                       //     16 B
    int32_t  s_q_pos[4];                        //     16 B
    uint8_t  s_tile_qmask[16];                  //     16 B
    int      s_n_sched;                         //      4 B
    uint32_t s_tile_or_mask;                    //      4 B
};                                              // 35,904 B (35.06 KiB <= 36 KiB -> ZERO carveout lock!)

struct alignas(16) MlaGroupQCascadeSmem {
    union {
        alignas(16) uint32_t s_kv[16][260];   // 16,640 B (tile KV in BF16)
        struct {
            int32_t  s_c[4][512];             //  8,192 B (sorted compressed topk_idxs per query)
            uint32_t s_win_mask_u32[64];      //    256 B (256-slot x 4-bit window query bitmap)
            int      s_c_len[4];
            int      s_sorted;
        } build;
    };
    alignas(16) float2   s_scores[4][4][16][8]; // 16,384 B
    uint32_t s_p[4][16][8];                     //  2,048 B
    int32_t  s_sched_kv[MLA_CASCADE_MAX_SCHED]; // 10,240 B
    uint8_t  s_sched_owner[MLA_CASCADE_MAX_SCHED]; // 2,560 B
    uint8_t  s_sched_qmask[MLA_CASCADE_MAX_SCHED]; // 2,560 B
    float    s_max[4][16];
    float    s_sum[4][16];
    float    s_scale_prev[4][16];
    int32_t  s_q_slot[4];
    int32_t  s_q_pos[4];
    uint8_t  s_tile_qmask[16];
    int      s_same_slot;
    int      s_n_sched;
    uint32_t s_tile_or_mask;
};                                              // Total: ~51.5 KiB (fits SM120 99 KiB via dynamic attr)

__device__ __forceinline__ bool mla_bsearch_sorted_i32(const int32_t* arr, int len, int32_t target) {
    int lo = 0;
    int hi = len;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        int32_t v = arr[mid];
        if (v < target) lo = mid + 1;
        else hi = mid;
    }
    return (lo < len) && (arr[lo] == target);
}

template <bool FUSED_ROPE, int OUT_FMT, bool DUAL_KV, bool QKV = false, bool USE_PRESCHED = false>
__global__ void __launch_bounds__(512, 1)
sparse_mla_tc_groupq_cascade_kernel(
    const uint16_t* q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0,
    const MlaGroupQPreSchedEntry* __restrict__ presched = nullptr) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    using SmemT = typename MlaTypeCond<USE_PRESCHED, MlaGroupQCascadePreSchedSmem, MlaGroupQCascadeSmem>::type;
    auto& sm = *reinterpret_cast<SmemT*>(smem_raw);

    const int hblk = static_cast<int>(blockIdx.x);
    const int qg_idx = static_cast<int>(blockIdx.y);
    const int q_base = qg_idx * 4;
    const int q_count = min(4, m - q_base);
    if (q_count <= 0) return;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;           // 0..3 -> query `q_base + wg`
    const int w_in_g = (tid >> 5) & 3; // 0..3 -> D slice [w_in_g * 128 .. +127]
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = hblk * 16;
    const int d_warp_base = w_in_g * 128;
    const bool q_active = (wg < q_count);
    const int my_m = q_active ? (q_base + wg) : (m - 1);

    if (tid < 64) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }
    ds_pdl_wait();

    const uint32_t* presched_packed = nullptr;
    if constexpr (USE_PRESCHED) {
        const MlaGroupQPreSchedEntry* ps = presched + qg_idx;
        presched_packed = ps->sched_packed;
        if (tid < 4) {
            sm.s_q_slot[tid] = __ldg(&ps->q_slot[tid]);
            sm.s_q_pos[tid] = (pos_ids != nullptr && tid < q_count)
                ? __ldg(pos_ids + q_base + tid)
                : __ldg(&ps->q_pos[tid]);
        }
        if (tid == 0) {
            sm.s_n_sched = __ldg(&ps->n_sched);
        }
        __syncthreads();
    } else {
        if (tid < 64) {
            sm.build.s_win_mask_u32[tid] = 0u;
        }
        if (tid < q_count) {
            sm.s_q_slot[tid] = seq_slots[q_base + tid];
            sm.s_q_pos[tid] = pos_ids[q_base + tid];
        }
        if (tid == 0) {
            sm.s_n_sched = 0;
            sm.build.s_sorted = 1;
            for (int q = 0; q < 4; ++q) sm.build.s_c_len[q] = 0;
        }
        __syncthreads();

        if (tid == 0) {
            int same = 1;
            int s0 = sm.s_q_slot[0];
            for (int q = 1; q < q_count; ++q) {
                if (sm.s_q_slot[q] != s0) same = 0;
            }
            sm.s_same_slot = same;
        }
        __syncthreads();

        // Phase 1: Build exact deduplicated union KV schedule across the q_count (<= 4) queries!
        const bool same_slot = (sm.s_same_slot != 0);
        if (q_active) {
            const int32_t* my_row = topk_idxs + static_cast<size_t>(my_m) * topk;
            const int lid = tid & 127;
            for (int t = lid; t < topk; t += 128) {
                int32_t kv = __ldg(my_row + t);
                if (kv >= 0 && kv < window_size) {
                    if (same_slot) {
                        int widx = kv >> 2;
                        int bshift = (kv & 3) * 8;
                        atomicOr(&sm.build.s_win_mask_u32[widx], (1u << wg) << bshift);
                    } else {
                        int pos_out = atomicAdd(&sm.s_n_sched, 1);
                        if (pos_out < MLA_CASCADE_MAX_SCHED) {
                            sm.s_sched_kv[pos_out] = kv;
                            sm.s_sched_owner[pos_out] = static_cast<uint8_t>(wg);
                            sm.s_sched_qmask[pos_out] = static_cast<uint8_t>(1u << wg);
                        }
                    }
                }
            }
            // Compact compressed indices (>= window_size) into sm.build.s_c[wg] preserving order.
            if (comp_kv_base_raw != nullptr && lid == 0) {
                int c_cnt = 0;
                int32_t prev = -1;
                int sorted_ok = 1;
                for (int t = 0; t < topk; ++t) {
                    int32_t kv = __ldg(my_row + t);
                    if (kv >= window_size) {
                        if (c_cnt > 0 && kv <= prev) sorted_ok = 0;
                        prev = kv;
                        if (c_cnt < 512) sm.build.s_c[wg][c_cnt++] = kv;
                        else sorted_ok = 0;
                    }
                }
                sm.build.s_c_len[wg] = c_cnt;
                if (!sorted_ok) atomicExch(&sm.build.s_sorted, 0);
            }
        }
        __syncthreads();

        // Emit deduplicated same-slot window entries in ascending ring order.
        if (same_slot && tid < window_size) {
            uint32_t word = sm.build.s_win_mask_u32[tid >> 2];
            uint8_t qm = static_cast<uint8_t>((word >> ((tid & 3) * 8)) & 0xFu);
            if (qm != 0u) {
                int pos_out = atomicAdd(&sm.s_n_sched, 1);
                if (pos_out < MLA_CASCADE_MAX_SCHED) {
                    sm.s_sched_kv[pos_out] = tid;
                    sm.s_sched_owner[pos_out] = 0u;
                    sm.s_sched_qmask[pos_out] = qm;
                }
            }
        }

        // Emit deduplicated compressed KV entries via parallel binary-search ownership (~40 cycles!).
        if (comp_kv_base_raw != nullptr && q_active) {
            const int lid = tid & 127;
            const int my_clen = sm.build.s_c_len[wg];
            const bool can_dedup = (sm.build.s_sorted != 0) && (same_slot || (comp_page_table != nullptr && comp_max_pages > 0));
            if (can_dedup) {
                const int my_slot = sm.s_q_slot[wg];
                for (int i = lid; i < my_clen; i += 128) {
                    int32_t kv = sm.build.s_c[wg][i];
                    int c = kv - window_size;
                    int pg = c >> DS_KV_PAGE_SHIFT;
                    int my_phys = (!same_slot)
                        ? __ldg(comp_page_table + static_cast<size_t>(my_slot) * comp_max_pages + pg)
                        : 0;
                    bool dup_earlier = false;
                    for (int p = 0; p < wg; ++p) {
                        if (mla_bsearch_sorted_i32(sm.build.s_c[p], sm.build.s_c_len[p], kv)) {
                            if (same_slot || __ldg(comp_page_table + static_cast<size_t>(sm.s_q_slot[p]) * comp_max_pages + pg) == my_phys) {
                                dup_earlier = true;
                                break;
                            }
                        }
                    }
                    if (!dup_earlier) {
                        uint8_t qm = static_cast<uint8_t>(1u << wg);
                        for (int r = wg + 1; r < q_count; ++r) {
                            if (mla_bsearch_sorted_i32(sm.build.s_c[r], sm.build.s_c_len[r], kv)) {
                                if (same_slot || __ldg(comp_page_table + static_cast<size_t>(sm.s_q_slot[r]) * comp_max_pages + pg) == my_phys) {
                                    qm |= static_cast<uint8_t>(1u << r);
                                }
                            }
                        }
                        int pos_out = atomicAdd(&sm.s_n_sched, 1);
                        if (pos_out < MLA_CASCADE_MAX_SCHED) {
                            sm.s_sched_kv[pos_out] = kv;
                            sm.s_sched_owner[pos_out] = static_cast<uint8_t>(wg);
                            sm.s_sched_qmask[pos_out] = qm;
                        }
                    }
                }
            } else {
                const int32_t* my_row = topk_idxs + static_cast<size_t>(my_m) * topk;
                for (int t = lid; t < topk; t += 128) {
                    int32_t kv = __ldg(my_row + t);
                    if (kv >= window_size) {
                        int pos_out = atomicAdd(&sm.s_n_sched, 1);
                        if (pos_out < MLA_CASCADE_MAX_SCHED) {
                            sm.s_sched_kv[pos_out] = kv;
                            sm.s_sched_owner[pos_out] = static_cast<uint8_t>(wg);
                            sm.s_sched_qmask[pos_out] = static_cast<uint8_t>(1u << wg);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Load Q into registers (16 heads x 128 dims per warp, with per-query pos_ids[my_m] fused RoPE!).
    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;
    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(my_m) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(my_m) * n_heads + h_hi) * 512 + d_warp_base);

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    if (q_active) {
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3) {
                int pos = sm.s_q_pos[wg];
                const float* cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
                    uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                    uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
                    uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
                    if (ks >= 4) {
                        int p0 = (ks - 4) * 8 + tid4;
                        int p1 = p0 + 4;
                        float c0 = __ldg(cs_ptr + p0 * 2);
                        float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                        float c1 = __ldg(cs_ptr + p1 * 2);
                        float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                        a0 = mla_apply_rope_u32(a0, c0, s0);
                        a1 = mla_apply_rope_u32(a1, c0, s0);
                        a2 = mla_apply_rope_u32(a2, c1, s1);
                        a3 = mla_apply_rope_u32(a3, c1, s1);
                    }
                    qa0[ks] = a0; qa1[ks] = a1; qa2[ks] = a2; qa3[ks] = a3;
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
                    qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                    qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
                    qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
                }
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
                qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
                qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
            }
        }
    }

    float acc_lo[16][2], acc_hi[16][2];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_lo[dt][0] = 0.0f; acc_lo[dt][1] = 0.0f;
        acc_hi[dt][0] = 0.0f; acc_hi[dt][1] = 0.0f;
    }

    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const int n_sched = min(sm.s_n_sched, MLA_CASCADE_MAX_SCHED);
    const int n_tiles = (n_sched + 15) >> 4;
    const int load_r_sub = tid >> 6; // 0..7
    const int load_c4 = tid & 63;    // 0..63
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    const int sh = (tid >> 3) & 15;
    const int sj = (tid & 7) * 2;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;
    const uint8_t my_bit = static_cast<uint8_t>(1u << wg);

    for (int tile = 0; tile < n_tiles; ++tile) {
        if (tile > 0) __syncthreads();
        const int t_start = tile << 4;
        if (tid < 32) {
            uint32_t qm = 0u;
            if (tid < 16) {
                int si = t_start + tid;
                if constexpr (USE_PRESCHED) {
                    qm = (si < n_sched) ? static_cast<uint32_t>(mla_unpack_sched_qmask(__ldg(presched_packed + si))) : 0u;
                } else {
                    qm = (si < n_sched) ? static_cast<uint32_t>(sm.s_sched_qmask[si]) : 0u;
                }
                sm.s_tile_qmask[tid] = static_cast<uint8_t>(qm);
            }
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 8);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 4);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 2);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 1);
            if (tid == 0) sm.s_tile_or_mask = qm;
        }
        if constexpr (QKV) {
            int r0 = load_r_sub;
            int r1 = 8 + load_r_sub;
            int si0 = t_start + r0;
            int si1 = t_start + r1;
            uint4* dst4_0 = reinterpret_cast<uint4*>(sm.s_kv[r0]);
            uint4* dst4_1 = reinterpret_cast<uint4*>(sm.s_kv[r1]);
            if (si0 < n_sched && si1 < n_sched) {
                int32_t kv0, kv1;
                int s0, s1;
                if constexpr (USE_PRESCHED) {
                    uint32_t pk0 = __ldg(presched_packed + si0);
                    uint32_t pk1 = __ldg(presched_packed + si1);
                    kv0 = mla_unpack_sched_kv(pk0);
                    kv1 = mla_unpack_sched_kv(pk1);
                    s0 = sm.s_q_slot[mla_unpack_sched_owner(pk0)];
                    s1 = sm.s_q_slot[mla_unpack_sched_owner(pk1)];
                } else {
                    kv0 = sm.s_sched_kv[si0];
                    kv1 = sm.s_sched_kv[si1];
                    s0 = sm.s_q_slot[static_cast<int>(sm.s_sched_owner[si0])];
                    s1 = sm.s_q_slot[static_cast<int>(sm.s_sched_owner[si1])];
                }
                if (kv0 >= window_size && kv1 >= window_size) {
                    int c0 = kv0 - window_size;
                    int c1 = kv1 - window_size;
                    size_t pidx0 = (comp_page_table != nullptr)
                        ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s0) * comp_max_pages + (c0 >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c0 & DS_KV_PAGE_MASK))
                        : (static_cast<size_t>(s0) * max_comp_len + c0);
                    size_t pidx1 = (comp_page_table != nullptr)
                        ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s1) * comp_max_pages + (c1 >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c1 & DS_KV_PAGE_MASK))
                        : (static_cast<size_t>(s1) * max_comp_len + c1);
                    const uint8_t* p0 = comp_u8 + pidx0 * DS_COMP_KV_BYTES;
                    const uint8_t* p1 = comp_u8 + pidx1 * DS_COMP_KV_BYTES;
                    uint32_t d0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + load_c4 * 4));
                    uint8_t sf0 = __ldg(p0 + 256 + (load_c4 >> 1));
                    uint32_t d1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + load_c4 * 4));
                    uint8_t sf1 = __ldg(p1 + 256 + (load_c4 >> 1));
                    dst4_0[load_c4] = mla_dequant_comp_fp4_bf16x8(d0, sf0);
                    dst4_1[load_c4] = mla_dequant_comp_fp4_bf16x8(d1, sf1);
                } else if (kv0 < window_size && kv1 < window_size) {
                    const uint8_t* p0 = kv_u8 + (static_cast<size_t>(s0) * window_size + kv0) * DS_WIN_KV_BYTES;
                    const uint8_t* p1 = kv_u8 + (static_cast<size_t>(s1) * window_size + kv1) * DS_WIN_KV_BYTES;
                    uint2 d0 = __ldg(reinterpret_cast<const uint2*>(p0 + load_c4 * 8));
                    uint8_t sf0 = __ldg(p0 + 512 + (load_c4 >> 2));
                    uint2 d1 = __ldg(reinterpret_cast<const uint2*>(p1 + load_c4 * 8));
                    uint8_t sf1 = __ldg(p1 + 512 + (load_c4 >> 2));
                    dst4_0[load_c4] = mla_dequant_win_mxfp8_bf16x8(d0, sf0);
                    dst4_1[load_c4] = mla_dequant_win_mxfp8_bf16x8(d1, sf1);
                } else {
                    auto load_one_qkv = [&](int32_t kv_i, int s_slot, uint4* dst4) {
                        if (kv_i < window_size) {
                            const uint8_t* win_row = kv_u8 + (static_cast<size_t>(s_slot) * window_size + kv_i) * DS_WIN_KV_BYTES;
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(win_row, load_c4);
                        } else {
                            int c = kv_i - window_size;
                            size_t pidx = (comp_page_table != nullptr)
                                ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages + (c >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c & DS_KV_PAGE_MASK))
                                : (static_cast<size_t>(s_slot) * max_comp_len + c);
                            dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(comp_u8 + pidx * DS_COMP_KV_BYTES, load_c4);
                        }
                    };
                    load_one_qkv(kv0, s0, dst4_0);
                    load_one_qkv(kv1, s1, dst4_1);
                }
            } else {
                auto load_si_qkv = [&](int si, uint4* dst4) {
                    if (si < n_sched) {
                        int32_t kv_i;
                        int s_slot;
                        if constexpr (USE_PRESCHED) {
                            uint32_t pk = __ldg(presched_packed + si);
                            kv_i = mla_unpack_sched_kv(pk);
                            s_slot = sm.s_q_slot[mla_unpack_sched_owner(pk)];
                        } else {
                            kv_i = sm.s_sched_kv[si];
                            s_slot = sm.s_q_slot[static_cast<int>(sm.s_sched_owner[si])];
                        }
                        if (kv_i < window_size) {
                            const uint8_t* win_row = kv_u8 + (static_cast<size_t>(s_slot) * window_size + kv_i) * DS_WIN_KV_BYTES;
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(win_row, load_c4);
                        } else {
                            int c = kv_i - window_size;
                            size_t pidx = (comp_page_table != nullptr)
                                ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages + (c >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c & DS_KV_PAGE_MASK))
                                : (static_cast<size_t>(s_slot) * max_comp_len + c);
                            dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(comp_u8 + pidx * DS_COMP_KV_BYTES, load_c4);
                        }
                    } else {
                        dst4[load_c4] = zero4;
                    }
                };
                load_si_qkv(si0, dst4_0);
                load_si_qkv(si1, dst4_1);
            }
        } else {
#pragma unroll
            for (int rb = 0; rb < 16; rb += 8) {
                int r = rb + load_r_sub;
                int si = t_start + r;
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[r]);
                if (si < n_sched) {
                    int32_t kv_i;
                    int s_slot;
                    if constexpr (USE_PRESCHED) {
                        uint32_t pk = __ldg(presched_packed + si);
                        kv_i = mla_unpack_sched_kv(pk);
                        s_slot = sm.s_q_slot[mla_unpack_sched_owner(pk)];
                    } else {
                        kv_i = sm.s_sched_kv[si];
                        s_slot = sm.s_q_slot[static_cast<int>(sm.s_sched_owner[si])];
                    }
                    const uint16_t* kv_ptr = (kv_i < window_size)
                        ? (kv_bf16 + (static_cast<size_t>(s_slot) * window_size + kv_i) * 512)
                        : (comp_kv_base + (static_cast<size_t>(s_slot) * max_comp_len + (kv_i - window_size)) * 512);
                    dst4[load_c4] = __ldg(reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
        __syncthreads();

        const bool my_tile_active = q_active && ((sm.s_tile_or_mask & static_cast<uint32_t>(my_bit)) != 0u);
        if (my_tile_active) {
            const uint32_t (*kv_cur)[260] = sm.s_kv;
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
        }
        __syncthreads();

        if (my_tile_active) {
            bool v0 = (sm.s_tile_qmask[sj] & my_bit) != 0u;
            bool v1 = (sm.s_tile_qmask[sj + 1] & my_bit) != 0u;
            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = v0 ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = v1 ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0 = v0 ? __expf(sc0 - new_m) : 0.0f;
            float p1 = v1 ? __expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
        }
        __syncthreads();

        if (my_tile_active) {
            const uint32_t (*kv_cur)[260] = sm.s_kv;
            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo; acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi; acc_hi[dt][1] *= sc_hi;
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
        }
    }

    if (q_active) {
        const float sink_lo = __ldg(attn_sink + h_lo);
        const float sink_hi = __ldg(attn_sink + h_hi);
        const float sum_lo = sm.s_sum[wg][gid];
        const float sum_hi = sm.s_sum[wg][gid + 8];
        const float inv_lo = (sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_lo - sm.s_max[wg][gid]))) : 0.0f;
        const float inv_hi = (sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_hi - sm.s_max[wg][gid + 8]))) : 0.0f;

        const float* cs_epilogue = nullptr;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3) {
                cs_epilogue = cos_sin + static_cast<size_t>(sm.s_q_pos[wg]) * rope_dim;
            }
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            float l0 = acc_lo[dt][0] * inv_lo;
            float l1 = acc_lo[dt][1] * inv_lo;
            float h0 = acc_hi[dt][0] * inv_hi;
            float h1 = acc_hi[dt][1] * inv_hi;
            if constexpr (FUSED_ROPE) {
                if (w_in_g == 3 && dt >= 8) {
                    int rp = (dt - 8) * 4 + tid4;
                    float c = __ldg(cs_epilogue + rp * 2);
                    float s = __ldg(cs_epilogue + rp * 2 + 1);
                    float rl0 = l0 * c + l1 * s;
                    float rl1 = -l0 * s + l1 * c;
                    float rh0 = h0 * c + h1 * s;
                    float rh1 = -h0 * s + h1 * c;
                    l0 = rl0; l1 = rl1; h0 = rh0; h1 = rh1;
                }
            }
            acc_lo[dt][0] = l0; acc_lo[dt][1] = l1;
            acc_hi[dt][0] = h0; acc_hi[dt][1] = h1;
        }

        mla_emit_warp_128d<OUT_FMT>(
            acc_lo, acc_hi, true, true, my_m, my_m, h_lo, h_hi,
            d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
    }
    __syncthreads();
    ds_pdl_trigger();
}

// =============================================================================
// Wave 43B-3: Q-Grouped Split-KV Sparse MLA (`SAGE_MLA_GROUPQ_SPLITKV`, default ON; opt-out `=0`)
//   Combines exact multi-query union-KV deduplication (up to 4x fewer scattered paged GDDR7 reads
//   & FP4 dequants across DSpark verify bursts & shared-prefix decode batches) WITH Split-KV
//   parallelism across all 188 SMs, feeding the existing `sparse_mla_tc_splitkv_merge_kernel`:
//   - 100% deterministic Phase-1 schedule builder (zero atomicAdd ordering nondeterminism across
//     splits, zero serial 640-iter loop, handles same-slot, partial same-slot, shared physical
//     prefix pages, and arbitrary unsorted fallback).
//   - `sparse_mla_tc_groupq_splitkv_64h_stage1_kernel` (`n_heads == 64`): caches up to 3 BF16 KV
//     tiles (~49 KiB) in SMEM ONCE for ALL 64 heads x QG queries (`<= 4`), cutting both GDDR7
//     fetches and FP4 dequants by up to 4x vs single-Q `sparse_mla_tc_splitkv_64h_stage1_kernel`.
//   - `sparse_mla_tc_groupq_splitkv_16h_stage1_kernel` (`n_heads == 16 || n_heads == 32`): runs
//     all QG (`<= 4`) queries in parallel across 4 WGs x 16 heads with Split-KV.
// =============================================================================

struct MlaGroupQDetBuild {
    int32_t  s_tmp[4][640];         // 10,240 B (coalesced raw topk_idxs)
    int32_t  s_c[4][512];           //  8,192 B (sorted compressed topk_idxs)
    uint8_t  s_c_qmask[4][512];     //  2,048 B (deterministic dedup qmask)
    uint32_t s_win_mask_u32[4][64]; //  1,024 B (4 canonical slots x 256-slot window bitmap)
    int      s_c_len[4];
    int      s_warp_cnt[4][4];
    int      s_c_warp_cnt[4][4];    // Wave 46B: Step 1 contiguity stats (disjoint from s_warp_cnt!)
    int      s_c_warp_min_t[4][4];
    int      s_c_warp_max_t[4][4];
    int      s_c_warp_min_b[4][4];
    int      s_c_warp_max_b[4][4];
    int      s_scan_warp[16];
    int      s_sorted;
    int      s_win_dup_in_row;
};                                  // ~22.0 KiB

struct alignas(16) MlaGroupQSplitKv64hSmem {
    union {
        alignas(16) uint32_t s_kv[3][16][260];          // 49,920 B (3 cached BF16 KV tiles)
        MlaGroupQDetBuild build;                        // ~22,000 B
    };
    alignas(16) float2 s_scores[4][4][16][8];           // 16,384 B
    uint32_t s_p[4][16][8];                             //  2,048 B
    uint8_t  s_tile_qmask[3][16];                       //     48 B
    uint32_t s_tile_or_mask[3];                         //     12 B
    uint32_t s_split_or_mask;
    float    s_max[4][16];
    float    s_sum[4][16];
    float    s_scale_prev[4][16];
    int32_t  s_q_slot[4];
    int32_t  s_q_pos[4];
    int      s_canon_q[4];
    int      s_same_slot;
    int      s_n_sched;
    // Trailing schedule buffer: omitted from dynamic SMEM when `presched != nullptr`!
    alignas(16) uint32_t s_sched_packed[MLA_CASCADE_MAX_SCHED]; // 10,240 B
};                                                      // ~79.7 KiB (fits SM120 99 KiB opt-in)

struct alignas(16) MlaGroupQSplitKv16hSmem {
    union {
        struct {
            alignas(16) uint32_t s_kv[16][260];         // 16,640 B (1 BF16 KV tile)
            alignas(16) float2 s_scores[4][4][16][8];   // 16,384 B
            uint32_t s_p[4][16][8];                     //  2,048 B
        } work;                                         // 35,072 B (strictly disjoint from `build`!)
        MlaGroupQDetBuild build;                        // ~22,000 B
    };
    uint8_t  s_tile_qmask[16];
    uint32_t s_tile_or_mask;
    float    s_max[4][16];
    float    s_sum[4][16];
    float    s_scale_prev[4][16];
    int32_t  s_q_slot[4];
    int32_t  s_q_pos[4];
    int      s_canon_q[4];
    int      s_same_slot;
    int      s_n_sched;
    // Trailing schedule buffer: omitted from dynamic SMEM when `presched != nullptr`!
    alignas(16) uint32_t s_sched_packed[MLA_CASCADE_MAX_SCHED]; // 10,240 B
};                                                      // ~46.2 KiB (<= 48 KiB -> 0 carveout!)

struct alignas(16) MlaGroupQPreSchedSmem {
    MlaGroupQDetBuild build;                            // ~22,000 B
    alignas(16) uint32_t s_sched_packed[MLA_CASCADE_MAX_SCHED]; // 10,240 B
    int32_t s_q_slot[4];
    int32_t s_q_pos[4];
    int     s_canon_q[4];
    int     s_same_slot;
    int     s_n_sched;
};                                                      // ~32.3 KiB (<= 48 KiB -> 2 CTAs/SM!)

__device__ __forceinline__ int mla_count_nz_bytes_u32(uint32_t w) {
    return ((w & 0x000000FFu) != 0u)
         + ((w & 0x0000FF00u) != 0u)
         + ((w & 0x00FF0000u) != 0u)
         + ((w & 0xFF000000u) != 0u);
}

__device__ __forceinline__ void mla_groupq_build_det_sched(
    MlaGroupQDetBuild& b,
    uint32_t* s_sched_packed,
    int32_t* s_q_slot,
    int32_t* s_q_pos,
    int* s_canon_q,
    int& s_same_slot,
    int& s_n_sched,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ topk_idxs,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ comp_page_table,
    int comp_max_pages,
    int q_base,
    int q_count,
    int window_size,
    int topk,
    bool fast_contig = true) {
    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int w_in_g = (tid >> 5) & 3;
    const int lid = tid & 127;
    const int lane = tid & 31;
    const bool q_active = (wg < q_count);

    // Wave 46B: Single-barrier init (merges seq_slot load + canonicalization into tid == 0!).
    if (tid < 256) {
        b.s_win_mask_u32[tid >> 6][tid & 63] = 0u;
    }
    if (tid < 4) {
        s_q_pos[tid] = (tid < q_count && pos_ids != nullptr) ? __ldg(pos_ids + q_base + tid) : 0;
    }
    if (tid == 0) {
        s_n_sched = 0;
        b.s_sorted = 1;
        b.s_win_dup_in_row = 0;
        int same = 1;
        int s0 = __ldg(seq_slots + q_base);
        for (int q = 0; q < q_count; ++q) {
            int sq = (q == 0) ? s0 : __ldg(seq_slots + q_base + q);
            s_q_slot[q] = sq;
            if (sq != s0) same = 0;
            int cg = q;
            for (int p = 0; p < q; ++p) {
                if (s_q_slot[p] == sq) {
                    cg = p;
                    break;
                }
            }
            s_canon_q[q] = cg;
            b.s_c_len[q] = 0;
        }
        for (int q = q_count; q < 4; ++q) {
            s_q_slot[q] = 0;
            s_canon_q[q] = q;
            b.s_c_len[q] = 0;
        }
        s_same_slot = same;
    }
    __syncthreads();

    // 1. Coalesced parallel read of topk_idxs + per-canonical-slot window bitmap + compressed presence & contiguity stats.
    int my_has_comp = 0;
    int my_comp_cnt = 0;
    int my_min_t = topk;
    int my_max_t = -1;
    int my_min_b = 0x3FFFFFFF;
    int my_max_b = -0x3FFFFFFF;
    if (q_active) {
        const int32_t* my_row = topk_idxs + static_cast<size_t>(q_base + wg) * topk;
        const int my_cg = s_canon_q[wg];
        const uint32_t my_qbit = 1u << wg;
        for (int t = lid; t < topk; t += 128) {
            int32_t kv = __ldg(my_row + t);
            b.s_tmp[wg][t] = kv;
            if (kv >= 0) {
                if (kv < window_size) {
                    uint32_t add_bit = my_qbit << ((kv & 3) * 8);
                    uint32_t old = atomicOr(&b.s_win_mask_u32[my_cg][kv >> 2], add_bit);
                    if ((old & add_bit) != 0u) {
                        atomicExch(&b.s_win_dup_in_row, 1);
                    }
                } else {
                    my_has_comp = 1;
                    if (fast_contig) {
                        ++my_comp_cnt;
                        if (t < my_min_t) my_min_t = t;
                        if (t > my_max_t) my_max_t = t;
                        int c_rel = kv - window_size;
                        int base = (c_rel <= t) ? (t - c_rel) : -1;
                        if (base < my_min_b) my_min_b = base;
                        if (base > my_max_b) my_max_b = base;
                    }
                }
            }
        }
    }
    if (fast_contig) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_comp_cnt += __shfl_xor_sync(0xFFFFFFFFu, my_comp_cnt, off);
            my_min_t = min(my_min_t, __shfl_xor_sync(0xFFFFFFFFu, my_min_t, off));
            my_max_t = max(my_max_t, __shfl_xor_sync(0xFFFFFFFFu, my_max_t, off));
            my_min_b = min(my_min_b, __shfl_xor_sync(0xFFFFFFFFu, my_min_b, off));
            my_max_b = max(my_max_b, __shfl_xor_sync(0xFFFFFFFFu, my_max_b, off));
        }
        if (lane == 0) {
            b.s_c_warp_cnt[wg][w_in_g] = my_comp_cnt;
            b.s_c_warp_min_t[wg][w_in_g] = my_min_t;
            b.s_c_warp_max_t[wg][w_in_g] = my_max_t;
            b.s_c_warp_min_b[wg][w_in_g] = my_min_b;
            b.s_c_warp_max_b[wg][w_in_g] = my_max_b;
        }
    }
    // Wave 43C-2: CTA-wide compressed-entry detection skips Step 2, sort-check, and Step 4 completely
    // on short contexts where `comp_len == 0`.
    const bool has_comp = (comp_kv_base_raw != nullptr) && (__syncthreads_or(my_has_comp) != 0);

    // Wave 46B: O(1) CTA-uniform verification of exact contiguous compressed prefix [window_size .. window_size + c_len[q]).
    // When true (100% of short-context decode & YOCO L20..39 up to pos<2048), skips ALL of Step 2 compaction,
    // sortedness check, Step 4 binary-search dedup, and Step 4 scan512 with 100% bit-exact schedule order!
    bool fast_contig_comp = false;
    int fast_c_len[4] = {0, 0, 0, 0};
    int fast_cg_len[4] = {0, 0, 0, 0};
    int fast_cg_off[4] = {0, 0, 0, 0};
    int fast_tot_c = 0;
    if (fast_contig && has_comp) {
        bool all_ok = true;
        if (s_same_slot == 0) {
            for (int q = 1; q < q_count; ++q) {
                if (s_canon_q[q] < q && s_q_slot[q] != s_q_slot[q - 1]) {
                    all_ok = false;
                    break;
                }
            }
        }
        if (all_ok) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < q_count) {
                    int cnt = 0;
                    int mn_t = topk;
                    int mx_t = -1;
                    int mn_b = 0x3FFFFFFF;
                    int mx_b = -0x3FFFFFFF;
#pragma unroll
                    for (int ww = 0; ww < 4; ++ww) {
                        cnt += b.s_c_warp_cnt[q][ww];
                        mn_t = min(mn_t, b.s_c_warp_min_t[q][ww]);
                        mx_t = max(mx_t, b.s_c_warp_max_t[q][ww]);
                        mn_b = min(mn_b, b.s_c_warp_min_b[q][ww]);
                        mx_b = max(mx_b, b.s_c_warp_max_b[q][ww]);
                    }
                    if (cnt > 512 || (cnt > 0 && (mn_b != mx_b || mn_b != mn_t || (mx_t - mn_t + 1) != cnt))) {
                        all_ok = false;
                    }
                    fast_c_len[q] = cnt;
                    int cg = s_canon_q[q];
                    if (cnt > fast_cg_len[cg]) fast_cg_len[cg] = cnt;
                }
            }
        }
        if (all_ok && s_same_slot == 0 && comp_page_table != nullptr && comp_max_pages > 0) {
            for (int p = 0; p < q_count && all_ok; ++p) {
                if (s_canon_q[p] != p || fast_cg_len[p] == 0) continue;
                for (int r = p + 1; r < q_count && all_ok; ++r) {
                    if (s_canon_q[r] != r || fast_cg_len[r] == 0) continue;
                    int n_pg = (min(fast_cg_len[p], fast_cg_len[r]) + DS_KV_PAGE_MASK) >> DS_KV_PAGE_SHIFT;
                    if (n_pg > comp_max_pages) {
                        all_ok = false;
                        break;
                    }
                    int sp_slot = s_q_slot[p];
                    int sr_slot = s_q_slot[r];
                    for (int pg = 0; pg < n_pg; ++pg) {
                        int pp = __ldg(comp_page_table + static_cast<size_t>(sp_slot) * comp_max_pages + pg);
                        int rp = __ldg(comp_page_table + static_cast<size_t>(sr_slot) * comp_max_pages + pg);
                        if (pp >= 0 && pp == rp) {
                            all_ok = false;
                            break;
                        }
                    }
                }
            }
        }
        if (all_ok) {
            int off = 0;
#pragma unroll
            for (int cg = 0; cg < 4; ++cg) {
                fast_cg_off[cg] = off;
                if (cg < q_count && s_canon_q[cg] == cg) {
                    off += fast_cg_len[cg];
                }
            }
            fast_tot_c = off;
            fast_contig_comp = true;
        }
    }

    // 2. Parallel per-WG compaction of compressed entries (>= window_size) in exact original order.
    int32_t my_cv[5];
    int my_ccnt = 0;
    if (has_comp && !fast_contig_comp) {
        if (q_active) {
            int tb = lid * 5;
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                int t = tb + j;
                if (t < topk) {
                    int32_t kv = b.s_tmp[wg][t];
                    if (kv >= window_size) {
                        my_cv[my_ccnt++] = kv;
                    }
                }
            }
        }
        int w_inc = my_ccnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) b.s_warp_cnt[wg][w_in_g] = w_inc;
        __syncthreads();

        if (q_active) {
            int wg_pre = 0;
#pragma unroll
            for (int ww = 0; ww < 4; ++ww) {
                if (ww < w_in_g) wg_pre += b.s_warp_cnt[wg][ww];
            }
            int my_out = wg_pre + (w_inc - my_ccnt);
            for (int j = 0; j < my_ccnt; ++j) {
                if (my_out + j < 512) b.s_c[wg][my_out + j] = my_cv[j];
            }
            if (lid == 127) {
                int total_c = wg_pre + w_inc;
                b.s_c_len[wg] = min(total_c, 512);
                if (total_c > 512) atomicExch(&b.s_sorted, 0);
            }
        }
        __syncthreads();

        if (q_active) {
            int clen = b.s_c_len[wg];
            for (int i = lid; i + 1 < clen; i += 128) {
                if (b.s_c[wg][i + 1] <= b.s_c[wg][i]) {
                    atomicExch(&b.s_sorted, 0);
                }
            }
        }
        __syncthreads();
    }

    // Helper: deterministic 512-thread exclusive scan across all 16 warps (uniform across all threads!).
    auto scan512 = [&](int val, int& out_total) -> int {
        int inc = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= off) inc += n;
        }
        if (lane == 31) b.s_scan_warp[tid >> 5] = inc;
        __syncthreads();
        int exc_w = 0;
        int tot = 0;
        int my_w = tid >> 5;
#pragma unroll
        for (int ww = 0; ww < 16; ++ww) {
            int wv = b.s_scan_warp[ww];
            if (ww < my_w) exc_w += wv;
            tot += wv;
        }
        __syncthreads();
        out_total = tot;
        return exc_w + (inc - val);
    };

    // 3. Emit deduplicated window entries in deterministic ascending (canon_slot, kv) order.
    int n_out = 0;
    if (fast_contig && s_same_slot != 0 && b.s_win_dup_in_row == 0 && window_size <= 256) {
        // Wave 46B: Zero-barrier single-warp window emission for same-slot groups!
        // Warp 0 scans all 64 u32 words (256 slots) & writes s_sched_packed[0..n_out);
        // warps 1..15 compute exact `n_out` via 5-step warp reduction with ZERO __syncthreads()!
        if (tid < 32) {
            uint32_t w0 = b.s_win_mask_u32[0][lane * 2];
            uint32_t w1 = b.s_win_mask_u32[0][lane * 2 + 1];
            int my_cnt = mla_count_nz_bytes_u32(w0) + mla_count_nz_bytes_u32(w1);
            int w_inc = my_cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
                if (lane >= off) w_inc += n;
            }
            n_out = __shfl_sync(0xFFFFFFFFu, w_inc, 31);
            int pos_out = w_inc - my_cnt;
            int base_slot = lane * 8;
            if (w0 != 0u) {
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    uint8_t qm = static_cast<uint8_t>((w0 >> (bi * 8)) & 0xFu);
                    if (qm != 0u) {
                        if (pos_out < MLA_CASCADE_MAX_SCHED) {
                            s_sched_packed[pos_out] = mla_pack_sched_entry(base_slot + bi, 0, qm);
                        }
                        ++pos_out;
                    }
                }
            }
            if (w1 != 0u) {
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    uint8_t qm = static_cast<uint8_t>((w1 >> (bi * 8)) & 0xFu);
                    if (qm != 0u) {
                        if (pos_out < MLA_CASCADE_MAX_SCHED) {
                            s_sched_packed[pos_out] = mla_pack_sched_entry(base_slot + 4 + bi, 0, qm);
                        }
                        ++pos_out;
                    }
                }
            }
        } else {
            uint32_t w0 = b.s_win_mask_u32[0][lane];
            uint32_t w1 = b.s_win_mask_u32[0][lane + 32];
            int my_cnt = mla_count_nz_bytes_u32(w0) + mla_count_nz_bytes_u32(w1);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                my_cnt += __shfl_xor_sync(0xFFFFFFFFu, my_cnt, off);
            }
            n_out = my_cnt;
        }
    } else if (b.s_win_dup_in_row == 0 && window_size <= 256) {
        // Wave 43C-2: Single-pass 512-thread parallel window emission across all 4 canonical slots!
        // Thread (wg, lid) owns cg = wg and slots (2*lid, 2*lid+1) -> 1 scan512 instead of up to 4
        // (saves up to 6 __syncthreads() per CTA with 100% bit-exact ascending (cg, kv) order!).
        uint8_t qm0 = 0u;
        uint8_t qm1 = 0u;
        const int s0 = lid * 2;
        const int s1 = s0 + 1;
        if (q_active && s_canon_q[wg] == wg) {
            if (s0 < window_size) {
                uint32_t word = b.s_win_mask_u32[wg][s0 >> 2];
                qm0 = static_cast<uint8_t>((word >> ((s0 & 3) * 8)) & 0xFu);
            }
            if (s1 < window_size) {
                uint32_t word = b.s_win_mask_u32[wg][s1 >> 2];
                qm1 = static_cast<uint8_t>((word >> ((s1 & 3) * 8)) & 0xFu);
            }
        }
        int my_wout = (qm0 != 0u ? 1 : 0) + (qm1 != 0u ? 1 : 0);
        int add_tot = 0;
        int exc = scan512(my_wout, add_tot);
        if (my_wout > 0) {
            int pos_out = n_out + exc;
            if (qm0 != 0u) {
                if (pos_out < MLA_CASCADE_MAX_SCHED) {
                    s_sched_packed[pos_out] = mla_pack_sched_entry(s0, wg, qm0);
                }
                ++pos_out;
            }
            if (qm1 != 0u) {
                if (pos_out < MLA_CASCADE_MAX_SCHED) {
                    s_sched_packed[pos_out] = mla_pack_sched_entry(s1, wg, qm1);
                }
            }
        }
        n_out += add_tot;
    } else if (b.s_win_dup_in_row == 0) {
        for (int cg = 0; cg < q_count; ++cg) {
            if (s_canon_q[cg] != cg) continue;
            uint8_t qm = 0u;
            if (tid < window_size) {
                uint32_t word = b.s_win_mask_u32[cg][tid >> 2];
                qm = static_cast<uint8_t>((word >> ((tid & 3) * 8)) & 0xFu);
            }
            int add_tot = 0;
            int exc = scan512((qm != 0u) ? 1 : 0, add_tot);
            if (qm != 0u) {
                int pos_out = n_out + exc;
                if (pos_out < MLA_CASCADE_MAX_SCHED) {
                    s_sched_packed[pos_out] = mla_pack_sched_entry(tid, cg, qm);
                }
            }
            n_out += add_tot;
        }
    } else {
        int32_t my_wv[5];
        int my_wcnt = 0;
        if (q_active) {
            int tb = lid * 5;
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                int t = tb + j;
                if (t < topk) {
                    int32_t kv = b.s_tmp[wg][t];
                    if (kv >= 0 && kv < window_size) my_wv[my_wcnt++] = kv;
                }
            }
        }
        int add_tot = 0;
        int exc = scan512(my_wcnt, add_tot);
        if (q_active) {
            uint8_t qm = static_cast<uint8_t>(1u << wg);
            for (int j = 0; j < my_wcnt; ++j) {
                int pos_out = n_out + exc + j;
                if (pos_out < MLA_CASCADE_MAX_SCHED) {
                    s_sched_packed[pos_out] = mla_pack_sched_entry(my_wv[j], wg, qm);
                }
            }
        }
        n_out += add_tot;
    }

    // 4. Emit deduplicated compressed entries in deterministic (wg, i) order.
    if (has_comp) {
        if (fast_contig_comp) {
            // Wave 46B: Zero-barrier O(1)/entry direct contiguous compressed emission!
            if (s_same_slot != 0) {
                const int max_c = fast_cg_len[0];
                for (int c = tid; c < max_c; c += 512) {
                    uint8_t qm = static_cast<uint8_t>(
                        ((c < fast_c_len[0]) ? 1u : 0u)
                        | ((c < fast_c_len[1]) ? 2u : 0u)
                        | ((c < fast_c_len[2]) ? 4u : 0u)
                        | ((c < fast_c_len[3]) ? 8u : 0u));
                    int pos_out = n_out + c;
                    if (pos_out < MLA_CASCADE_MAX_SCHED) {
                        s_sched_packed[pos_out] = mla_pack_sched_entry(window_size + c, 0, qm);
                    }
                }
                n_out += max_c;
            } else {
                for (int idx = tid; idx < fast_tot_c; idx += 512) {
                    int cg = 0;
#pragma unroll
                    for (int g = 3; g >= 0; --g) {
                        if (g < q_count && s_canon_q[g] == g && fast_cg_len[g] > 0 && idx >= fast_cg_off[g]) {
                            cg = g;
                            break;
                        }
                    }
                    int c = idx - fast_cg_off[cg];
                    uint8_t qm = 0u;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        if (q < q_count && s_canon_q[q] == cg && c < fast_c_len[q]) {
                            qm |= static_cast<uint8_t>(1u << q);
                        }
                    }
                    int pos_out = n_out + idx;
                    if (pos_out < MLA_CASCADE_MAX_SCHED) {
                        s_sched_packed[pos_out] = mla_pack_sched_entry(window_size + c, cg, qm);
                    }
                }
                n_out += fast_tot_c;
            }
        } else if (b.s_sorted != 0 && q_count == 1) {
            const int c0 = b.s_c_len[0];
            for (int i = tid; i < c0; i += 512) {
                int pos_out = n_out + i;
                if (pos_out < MLA_CASCADE_MAX_SCHED) {
                    s_sched_packed[pos_out] = mla_pack_sched_entry(b.s_c[0][i], 0, 1u);
                }
            }
            n_out += c0;
        } else if (b.s_sorted != 0) {
            const bool same_slot = (s_same_slot != 0);
            const bool has_pt = (comp_page_table != nullptr && comp_max_pages > 0);
            if (q_active) {
                const int my_clen = b.s_c_len[wg];
                const int my_slot = s_q_slot[wg];
                for (int i = lid; i < my_clen; i += 128) {
                    int32_t kv = b.s_c[wg][i];
                    int c = kv - window_size;
                    int pg = c >> DS_KV_PAGE_SHIFT;
                    int my_phys = (!same_slot && has_pt)
                        ? __ldg(comp_page_table + static_cast<size_t>(my_slot) * comp_max_pages + pg)
                        : 0;
                    bool dup_earlier = false;
                    for (int p = 0; p < wg; ++p) {
                        bool share = (s_q_slot[p] == my_slot);
                        if (!share && has_pt) {
                            int p_phys = __ldg(comp_page_table + static_cast<size_t>(s_q_slot[p]) * comp_max_pages + pg);
                            share = (p_phys >= 0 && p_phys == my_phys);
                        }
                        if (share && mla_bsearch_sorted_i32(b.s_c[p], b.s_c_len[p], kv)) {
                            dup_earlier = true;
                            break;
                        }
                    }
                    uint8_t qm = 0u;
                    if (!dup_earlier) {
                        qm = static_cast<uint8_t>(1u << wg);
                        for (int r = wg + 1; r < q_count; ++r) {
                            bool share = (s_q_slot[r] == my_slot);
                            if (!share && has_pt) {
                                int r_phys = __ldg(comp_page_table + static_cast<size_t>(s_q_slot[r]) * comp_max_pages + pg);
                                share = (r_phys >= 0 && r_phys == my_phys);
                            }
                            if (share && mla_bsearch_sorted_i32(b.s_c[r], b.s_c_len[r], kv)) {
                                qm |= static_cast<uint8_t>(1u << r);
                            }
                        }
                    }
                    b.s_c_qmask[wg][i] = qm;
                }
            }
            __syncthreads();

            int my_keep = 0;
            const int my_clen_q = q_active ? b.s_c_len[wg] : 0;
            const int ib = lid * 4;
            if (q_active) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (ib + j < my_clen_q && b.s_c_qmask[wg][ib + j] != 0u) ++my_keep;
                }
            }
            int add_tot = 0;
            int exc = scan512(my_keep, add_tot);
            if (q_active && my_keep > 0) {
                int pos_out = n_out + exc;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (ib + j < my_clen_q) {
                        uint8_t qm = b.s_c_qmask[wg][ib + j];
                        if (qm != 0u) {
                            if (pos_out < MLA_CASCADE_MAX_SCHED) {
                                s_sched_packed[pos_out] = mla_pack_sched_entry(b.s_c[wg][ib + j], wg, qm);
                            }
                            ++pos_out;
                        }
                    }
                }
            }
            n_out += add_tot;
        } else {
            int add_tot = 0;
            int exc = scan512(my_ccnt, add_tot);
            if (q_active && my_ccnt > 0) {
                uint8_t qm = static_cast<uint8_t>(1u << wg);
                for (int j = 0; j < my_ccnt; ++j) {
                    int pos_out = n_out + exc + j;
                    if (pos_out < MLA_CASCADE_MAX_SCHED) {
                        s_sched_packed[pos_out] = mla_pack_sched_entry(my_cv[j], wg, qm);
                    }
                }
            }
            n_out += add_tot;
        }
    }

    if (tid == 0) {
        s_n_sched = min(n_out, MLA_CASCADE_MAX_SCHED);
    }
    __syncthreads();
}

// Wave 46B: Pre-built per-q_group schedule kernel for long-context GroupQ Split-KV (`SAGE_MLA_GROUPQ_PRESCHED`).
// Runs ONCE per q_group (e.g. 2 CTAs on ctx128k instead of 16 redundant split CTAs) into L2-resident workspace.
__global__ void __launch_bounds__(512, 2)
mla_groupq_presched_kernel(
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ topk_idxs,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ comp_page_table,
    MlaGroupQPreSchedEntry* __restrict__ out_presched,
    int m,
    int window_size,
    int topk,
    int q_grp_size,
    int comp_max_pages,
    bool fast_contig,
    const int32_t* __restrict__ sm_rank = nullptr) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaGroupQPreSchedSmem*>(smem_raw);

    const int q_groups = (m + q_grp_size - 1) / q_grp_size;
    const int qg_idx = ds_inner_spine_wid(sm_rank, q_groups);
    if (qg_idx < 0) {
        ds_pdl_trigger();
        return;
    }
    const int q_base = qg_idx * q_grp_size;
    const int q_count = min(q_grp_size, m - q_base);
    if (q_count <= 0) {
        ds_pdl_trigger();
        return;
    }

    ds_pdl_wait();

    mla_groupq_build_det_sched(
        sm.build, sm.s_sched_packed, sm.s_q_slot, sm.s_q_pos, sm.s_canon_q,
        sm.s_same_slot, sm.s_n_sched,
        seq_slots, pos_ids, topk_idxs, comp_kv_base_raw,
        comp_page_table, comp_max_pages, q_base, q_count, window_size, topk,
        fast_contig);

    MlaGroupQPreSchedEntry* dst = out_presched + qg_idx;
    const int tid = threadIdx.x;
    const int n_sched = sm.s_n_sched;
    const int n_u4 = (n_sched + 3) >> 2;
    const uint4* src4 = reinterpret_cast<const uint4*>(sm.s_sched_packed);
    uint4* dst4 = reinterpret_cast<uint4*>(dst->sched_packed);
    for (int i = tid; i < n_u4; i += 512) {
        dst4[i] = src4[i];
    }
    if (tid < 4) {
        dst->q_slot[tid] = sm.s_q_slot[tid];
        dst->q_pos[tid] = sm.s_q_pos[tid];
    }
    if (tid == 0) {
        dst->n_sched = n_sched;
    }
    __syncthreads();
    ds_pdl_trigger();
}

template <bool FUSED_ROPE, bool DUAL_KV, bool QKV = false>
__global__ void __launch_bounds__(512, 1)
sparse_mla_tc_groupq_splitkv_64h_stage1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    float* __restrict__ split_o,
    float2* __restrict__ split_ml,
    int m,
    int n_heads,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    int num_splits,
    int q_grp_size,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0,
    const MlaGroupQPreSchedEntry* __restrict__ presched = nullptr,
    bool fast_contig = true) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaGroupQSplitKv64hSmem*>(smem_raw);

    const int sp = static_cast<int>(blockIdx.x);
    const int qg_idx = static_cast<int>(blockIdx.y);
    const int q_base = qg_idx * q_grp_size;
    const int q_count = min(q_grp_size, m - q_base);
    if (q_count <= 0) return;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;           // 0..3 -> 16 heads each (all 64 heads!)
    const int w_in_g = (tid >> 5) & 3; // 0..3 -> D slice [w_in_g * 128 .. +127]
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = wg * 16;
    const int d_warp_base = w_in_g * 128;

    ds_pdl_wait();

    const uint32_t* presched_packed = nullptr;
    if (presched != nullptr) {
        const MlaGroupQPreSchedEntry* ps = presched + qg_idx;
        presched_packed = ps->sched_packed;
        if (tid < 4) {
            sm.s_q_slot[tid] = __ldg(&ps->q_slot[tid]);
            sm.s_q_pos[tid] = (pos_ids != nullptr && tid < q_count)
                ? __ldg(pos_ids + q_base + tid)
                : __ldg(&ps->q_pos[tid]);
        }
        if (tid == 0) {
            sm.s_n_sched = __ldg(&ps->n_sched);
        }
        __syncthreads();
    } else {
        mla_groupq_build_det_sched(
            sm.build, sm.s_sched_packed, sm.s_q_slot, sm.s_q_pos, sm.s_canon_q,
            sm.s_same_slot, sm.s_n_sched,
            seq_slots, pos_ids, topk_idxs, comp_kv_base_raw,
            comp_page_table, comp_max_pages, q_base, q_count, window_size, topk,
            fast_contig);
    }
    auto load_sched = [&](int si) -> uint32_t {
        return (presched_packed != nullptr) ? __ldg(presched_packed + si) : sm.s_sched_packed[si];
    };

    const int n_sched = sm.s_n_sched;
    const int n_tiles = (n_sched + 15) >> 4;
    const int tile_begin = (sp * n_tiles) / num_splits;
    const int tile_end = ((sp + 1) * n_tiles) / num_splits;
    const int my_n_tiles = tile_end - tile_begin;

    if (my_n_tiles <= 0) {
        for (int qi = 0; qi < q_count; ++qi) {
            if (tid < 64) {
                size_t sp_slot = static_cast<size_t>(q_base + qi) * num_splits + sp;
                split_ml[sp_slot * n_heads + tid] = make_float2(-1e30f, 0.0f);
            }
        }
        __syncthreads();
        ds_pdl_trigger();
        return;
    }

    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const int load_r_sub = tid >> 6; // 0..7
    const int load_c4 = tid & 63;    // 0..63
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto load_sched_tile = [&](int t_idx, int buf) {
        const int t_start = t_idx << 4;
        if (tid < 32) {
            uint32_t qm = 0u;
            if (tid < 16) {
                int si = t_start + tid;
                qm = (si < n_sched) ? static_cast<uint32_t>(mla_unpack_sched_qmask(load_sched(si))) : 0u;
                sm.s_tile_qmask[buf][tid] = static_cast<uint8_t>(qm);
            }
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 8);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 4);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 2);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 1);
            if (tid == 0) sm.s_tile_or_mask[buf] = qm;
        }
        if constexpr (QKV) {
            int r0 = load_r_sub;
            int r1 = 8 + load_r_sub;
            int si0 = t_start + r0;
            int si1 = t_start + r1;
            uint4* dst4_0 = reinterpret_cast<uint4*>(sm.s_kv[buf][r0]);
            uint4* dst4_1 = reinterpret_cast<uint4*>(sm.s_kv[buf][r1]);
            if (si0 < n_sched && si1 < n_sched) {
                uint32_t pk0 = load_sched(si0);
                uint32_t pk1 = load_sched(si1);
                int32_t kv0 = mla_unpack_sched_kv(pk0);
                int32_t kv1 = mla_unpack_sched_kv(pk1);
                int s0 = sm.s_q_slot[mla_unpack_sched_owner(pk0)];
                int s1 = sm.s_q_slot[mla_unpack_sched_owner(pk1)];
                if (kv0 >= window_size && kv1 >= window_size) {
                    int c0 = kv0 - window_size;
                    int c1 = kv1 - window_size;
                    size_t pidx0 = (comp_page_table != nullptr)
                        ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s0) * comp_max_pages + (c0 >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c0 & DS_KV_PAGE_MASK))
                        : (static_cast<size_t>(s0) * max_comp_len + c0);
                    size_t pidx1 = (comp_page_table != nullptr)
                        ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s1) * comp_max_pages + (c1 >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c1 & DS_KV_PAGE_MASK))
                        : (static_cast<size_t>(s1) * max_comp_len + c1);
                    const uint8_t* p0 = comp_u8 + pidx0 * DS_COMP_KV_BYTES;
                    const uint8_t* p1 = comp_u8 + pidx1 * DS_COMP_KV_BYTES;
                    uint32_t d0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + load_c4 * 4));
                    uint8_t sf0 = __ldg(p0 + 256 + (load_c4 >> 1));
                    uint32_t d1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + load_c4 * 4));
                    uint8_t sf1 = __ldg(p1 + 256 + (load_c4 >> 1));
                    dst4_0[load_c4] = mla_dequant_comp_fp4_bf16x8(d0, sf0);
                    dst4_1[load_c4] = mla_dequant_comp_fp4_bf16x8(d1, sf1);
                } else if (kv0 < window_size && kv1 < window_size) {
                    const uint8_t* p0 = kv_u8 + (static_cast<size_t>(s0) * window_size + kv0) * DS_WIN_KV_BYTES;
                    const uint8_t* p1 = kv_u8 + (static_cast<size_t>(s1) * window_size + kv1) * DS_WIN_KV_BYTES;
                    uint2 d0 = __ldg(reinterpret_cast<const uint2*>(p0 + load_c4 * 8));
                    uint8_t sf0 = __ldg(p0 + 512 + (load_c4 >> 2));
                    uint2 d1 = __ldg(reinterpret_cast<const uint2*>(p1 + load_c4 * 8));
                    uint8_t sf1 = __ldg(p1 + 512 + (load_c4 >> 2));
                    dst4_0[load_c4] = mla_dequant_win_mxfp8_bf16x8(d0, sf0);
                    dst4_1[load_c4] = mla_dequant_win_mxfp8_bf16x8(d1, sf1);
                } else {
                    auto load_one_qkv = [&](int32_t kv_i, int s_slot, uint4* dst4) {
                        if (kv_i < window_size) {
                            const uint8_t* win_row = kv_u8 + (static_cast<size_t>(s_slot) * window_size + kv_i) * DS_WIN_KV_BYTES;
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(win_row, load_c4);
                        } else {
                            int c = kv_i - window_size;
                            size_t pidx = (comp_page_table != nullptr)
                                ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages + (c >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c & DS_KV_PAGE_MASK))
                                : (static_cast<size_t>(s_slot) * max_comp_len + c);
                            dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(comp_u8 + pidx * DS_COMP_KV_BYTES, load_c4);
                        }
                    };
                    load_one_qkv(kv0, s0, dst4_0);
                    load_one_qkv(kv1, s1, dst4_1);
                }
            } else {
                auto load_si_qkv = [&](int si, uint4* dst4) {
                    if (si < n_sched) {
                        uint32_t pk = load_sched(si);
                        int32_t kv_i = mla_unpack_sched_kv(pk);
                        int s_slot = sm.s_q_slot[mla_unpack_sched_owner(pk)];
                        if (kv_i < window_size) {
                            const uint8_t* win_row = kv_u8 + (static_cast<size_t>(s_slot) * window_size + kv_i) * DS_WIN_KV_BYTES;
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(win_row, load_c4);
                        } else {
                            int c = kv_i - window_size;
                            size_t pidx = (comp_page_table != nullptr)
                                ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages + (c >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c & DS_KV_PAGE_MASK))
                                : (static_cast<size_t>(s_slot) * max_comp_len + c);
                            dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(comp_u8 + pidx * DS_COMP_KV_BYTES, load_c4);
                        }
                    } else {
                        dst4[load_c4] = zero4;
                    }
                };
                load_si_qkv(si0, dst4_0);
                load_si_qkv(si1, dst4_1);
            }
        } else {
#pragma unroll
            for (int rb = 0; rb < 16; rb += 8) {
                int r = rb + load_r_sub;
                int si = t_start + r;
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                if (si < n_sched) {
                    uint32_t pk = load_sched(si);
                    int32_t kv_i = mla_unpack_sched_kv(pk);
                    int owner_q = mla_unpack_sched_owner(pk);
                    int s_slot = sm.s_q_slot[owner_q];
                    const uint16_t* kv_ptr = (kv_i < window_size)
                        ? (kv_bf16 + (static_cast<size_t>(s_slot) * window_size + kv_i) * 512)
                        : (comp_kv_base + (static_cast<size_t>(s_slot) * max_comp_len + (kv_i - window_size)) * 512);
                    dst4[load_c4] = __ldg(reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
    };

    const bool cached_tiles = (my_n_tiles <= 3);
    if (cached_tiles) {
        for (int lt = 0; lt < my_n_tiles; ++lt) {
            load_sched_tile(tile_begin + lt, lt);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t som = 0u;
            for (int lt = 0; lt < my_n_tiles; ++lt) som |= sm.s_tile_or_mask[lt];
            sm.s_split_or_mask = som;
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            uint32_t som = 0u;
            int s_end = min(n_sched, tile_end << 4);
            for (int si = tile_begin << 4; si < s_end; ++si) {
                som |= static_cast<uint32_t>(mla_unpack_sched_qmask(load_sched(si)));
            }
            sm.s_split_or_mask = som;
        }
        __syncthreads();
    }

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;
    const int sh = (tid >> 3) & 15;
    const int sj = (tid & 7) * 2;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    for (int qi = 0; qi < q_count; ++qi) {
        const int my_m = q_base + qi;
        const uint8_t my_bit = static_cast<uint8_t>(1u << qi);
        const size_t sp_slot = static_cast<size_t>(my_m) * num_splits + sp;

        if ((sm.s_split_or_mask & static_cast<uint32_t>(my_bit)) == 0u) {
            if (tid < 64) {
                split_ml[sp_slot * n_heads + tid] = make_float2(-1e30f, 0.0f);
            }
            continue;
        }

        if (tid < 64) {
            sm.s_max[tid >> 4][tid & 15] = -1e30f;
            sm.s_sum[tid >> 4][tid & 15] = 0.0f;
        }

        const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
            q_bf16 + (static_cast<size_t>(my_m) * n_heads + h_lo) * 512 + d_warp_base);
        const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
            q_bf16 + (static_cast<size_t>(my_m) * n_heads + h_hi) * 512 + d_warp_base);
        const float* cs_ptr = nullptr;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3) {
                cs_ptr = cos_sin + static_cast<size_t>(sm.s_q_pos[qi]) * rope_dim;
            }
        }
        uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
            uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
            uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
            uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
            if constexpr (FUSED_ROPE) {
                if (w_in_g == 3 && ks >= 4) {
                    int p0 = (ks - 4) * 8 + tid4;
                    int p1 = p0 + 4;
                    float c0 = __ldg(cs_ptr + p0 * 2);
                    float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                    float c1 = __ldg(cs_ptr + p1 * 2);
                    float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                    a0 = mla_apply_rope_u32(a0, c0, s0);
                    a1 = mla_apply_rope_u32(a1, c0, s0);
                    a2 = mla_apply_rope_u32(a2, c1, s1);
                    a3 = mla_apply_rope_u32(a3, c1, s1);
                }
            }
            qa0[ks] = a0;
            qa1[ks] = a1;
            qa2[ks] = a2;
            qa3[ks] = a3;
        }

        float acc_o[16][4];
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            acc_o[dt][0] = 0.0f;
            acc_o[dt][1] = 0.0f;
            acc_o[dt][2] = 0.0f;
            acc_o[dt][3] = 0.0f;
        }
        __syncthreads();

        for (int lt = 0; lt < my_n_tiles; ++lt) {
            int buf_idx = 0;
            if (cached_tiles) {
                if ((sm.s_tile_or_mask[lt] & static_cast<uint32_t>(my_bit)) == 0u) continue;
                buf_idx = lt;
            } else {
                const int t_idx = tile_begin + lt;
                const int t_start = t_idx << 4;
                if (tid == 0) {
                    uint32_t om = 0u;
                    for (int r = 0; r < 16 && (t_start + r) < n_sched; ++r) {
                        om |= static_cast<uint32_t>(mla_unpack_sched_qmask(load_sched(t_start + r)));
                    }
                    sm.s_tile_or_mask[0] = om;
                }
                __syncthreads();
                uint32_t tile_om = sm.s_tile_or_mask[0];
                __syncthreads();
                if ((tile_om & static_cast<uint32_t>(my_bit)) == 0u) continue;
                load_sched_tile(t_idx, 0);
                __syncthreads();
                buf_idx = 0;
            }

            const uint32_t (*kv_cur)[260] = sm.s_kv[buf_idx];
            const uint8_t* qmask_cur = sm.s_tile_qmask[buf_idx];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            bool v0 = (qmask_cur[sj] & my_bit) != 0u;
            bool v1 = (qmask_cur[sj + 1] & my_bit) != 0u;
            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = v0 ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = v1 ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0 = v0 ? __expf(sc0 - new_m) : 0.0f;
            float p1 = v1 ? __expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            if (lt > 0) {
                float sc_lo = sm.s_scale_prev[wg][gid];
                float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    acc_o[dt][0] *= sc_lo;
                    acc_o[dt][1] *= sc_lo;
                    acc_o[dt][2] *= sc_hi;
                    acc_o[dt][3] *= sc_hi;
                }
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3]);
            }
            if (!cached_tiles && (lt + 1 < my_n_tiles)) __syncthreads();
        }

        float* dst_lo = split_o + (sp_slot * n_heads + h_lo) * 512 + d_warp_base;
        float* dst_hi = split_o + (sp_slot * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int off = dt * 8 + tid4 * 2;
            *reinterpret_cast<float2*>(dst_lo + off) = make_float2(acc_o[dt][0], acc_o[dt][1]);
            *reinterpret_cast<float2*>(dst_hi + off) = make_float2(acc_o[dt][2], acc_o[dt][3]);
        }
        if (tid < 64) {
            split_ml[sp_slot * n_heads + tid] = make_float2(sm.s_max[tid >> 4][tid & 15], sm.s_sum[tid >> 4][tid & 15]);
        }
        if (qi + 1 < q_count) __syncthreads();
    }

    __syncthreads();
    ds_pdl_trigger();
}

template <bool FUSED_ROPE, bool DUAL_KV, bool QKV = false>
__global__ void __launch_bounds__(512, 1)
sparse_mla_tc_groupq_splitkv_16h_stage1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    float* __restrict__ split_o,
    float2* __restrict__ split_ml,
    int m,
    int n_heads,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    int num_splits,
    int q_grp_size,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0,
    const MlaGroupQPreSchedEntry* __restrict__ presched = nullptr,
    bool fast_contig = true) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaGroupQSplitKv16hSmem*>(smem_raw);

    const int sp = static_cast<int>(blockIdx.x);
    const int hblk = static_cast<int>(blockIdx.y);
    const int qg_idx = static_cast<int>(blockIdx.z);
    const int q_base = qg_idx * q_grp_size;
    const int q_count = min(q_grp_size, m - q_base);
    if (q_count <= 0) return;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;           // 0..3 -> query `q_base + wg`
    const int w_in_g = (tid >> 5) & 3; // 0..3 -> D slice [w_in_g * 128 .. +127]
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = hblk * 16;
    const int d_warp_base = w_in_g * 128;
    const bool q_active = (wg < q_count);
    const int my_m = q_active ? (q_base + wg) : (m - 1);

    if (tid < 64) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }
    ds_pdl_wait();

    const uint32_t* presched_packed = nullptr;
    if (presched != nullptr) {
        const MlaGroupQPreSchedEntry* ps = presched + qg_idx;
        presched_packed = ps->sched_packed;
        if (tid < 4) {
            sm.s_q_slot[tid] = __ldg(&ps->q_slot[tid]);
            sm.s_q_pos[tid] = (pos_ids != nullptr && tid < q_count)
                ? __ldg(pos_ids + q_base + tid)
                : __ldg(&ps->q_pos[tid]);
        }
        if (tid == 0) {
            sm.s_n_sched = __ldg(&ps->n_sched);
        }
        __syncthreads();
    } else {
        mla_groupq_build_det_sched(
            sm.build, sm.s_sched_packed, sm.s_q_slot, sm.s_q_pos, sm.s_canon_q,
            sm.s_same_slot, sm.s_n_sched,
            seq_slots, pos_ids, topk_idxs, comp_kv_base_raw,
            comp_page_table, comp_max_pages, q_base, q_count, window_size, topk,
            fast_contig);
    }
    auto load_sched = [&](int si) -> uint32_t {
        return (presched_packed != nullptr) ? __ldg(presched_packed + si) : sm.s_sched_packed[si];
    };

    const int n_sched = sm.s_n_sched;
    const int n_tiles = (n_sched + 15) >> 4;
    const int tile_begin = (sp * n_tiles) / num_splits;
    const int tile_end = ((sp + 1) * n_tiles) / num_splits;

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;

    if (tile_begin >= tile_end) {
        if (q_active && (tid & 127) < 16) {
            size_t sp_slot = static_cast<size_t>(my_m) * num_splits + sp;
            split_ml[sp_slot * n_heads + h_base + (tid & 15)] = make_float2(-1e30f, 0.0f);
        }
        __syncthreads();
        ds_pdl_trigger();
        return;
    }

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(my_m) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(my_m) * n_heads + h_hi) * 512 + d_warp_base);

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    if (q_active) {
        const float* cs_ptr = nullptr;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3) {
                cs_ptr = cos_sin + static_cast<size_t>(sm.s_q_pos[wg]) * rope_dim;
            }
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
            uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
            uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
            uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
            if constexpr (FUSED_ROPE) {
                if (w_in_g == 3 && ks >= 4) {
                    int p0 = (ks - 4) * 8 + tid4;
                    int p1 = p0 + 4;
                    float c0 = __ldg(cs_ptr + p0 * 2);
                    float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                    float c1 = __ldg(cs_ptr + p1 * 2);
                    float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                    a0 = mla_apply_rope_u32(a0, c0, s0);
                    a1 = mla_apply_rope_u32(a1, c0, s0);
                    a2 = mla_apply_rope_u32(a2, c1, s1);
                    a3 = mla_apply_rope_u32(a3, c1, s1);
                }
            }
            qa0[ks] = a0; qa1[ks] = a1; qa2[ks] = a2; qa3[ks] = a3;
        }
    }

    float acc_lo[16][2], acc_hi[16][2];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_lo[dt][0] = 0.0f; acc_lo[dt][1] = 0.0f;
        acc_hi[dt][0] = 0.0f; acc_hi[dt][1] = 0.0f;
    }

    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const int load_r_sub = tid >> 6;
    const int load_c4 = tid & 63;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    const int sh = (tid >> 3) & 15;
    const int sj = (tid & 7) * 2;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;
    const uint8_t my_bit = static_cast<uint8_t>(1u << wg);

    for (int tile = tile_begin; tile < tile_end; ++tile) {
        if (tile > tile_begin) __syncthreads();
        const int t_start = tile << 4;
        if (tid < 32) {
            uint32_t qm = 0u;
            if (tid < 16) {
                int si = t_start + tid;
                qm = (si < n_sched) ? static_cast<uint32_t>(mla_unpack_sched_qmask(load_sched(si))) : 0u;
                sm.s_tile_qmask[tid] = static_cast<uint8_t>(qm);
            }
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 8);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 4);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 2);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 1);
            if (tid == 0) sm.s_tile_or_mask = qm;
        }
        if constexpr (QKV) {
            int r0 = load_r_sub;
            int r1 = 8 + load_r_sub;
            int si0 = t_start + r0;
            int si1 = t_start + r1;
            uint4* dst4_0 = reinterpret_cast<uint4*>(sm.work.s_kv[r0]);
            uint4* dst4_1 = reinterpret_cast<uint4*>(sm.work.s_kv[r1]);
            if (si0 < n_sched && si1 < n_sched) {
                uint32_t pk0 = load_sched(si0);
                uint32_t pk1 = load_sched(si1);
                int32_t kv0 = mla_unpack_sched_kv(pk0);
                int32_t kv1 = mla_unpack_sched_kv(pk1);
                int s0 = sm.s_q_slot[mla_unpack_sched_owner(pk0)];
                int s1 = sm.s_q_slot[mla_unpack_sched_owner(pk1)];
                if (kv0 >= window_size && kv1 >= window_size) {
                    int c0 = kv0 - window_size;
                    int c1 = kv1 - window_size;
                    size_t pidx0 = (comp_page_table != nullptr)
                        ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s0) * comp_max_pages + (c0 >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c0 & DS_KV_PAGE_MASK))
                        : (static_cast<size_t>(s0) * max_comp_len + c0);
                    size_t pidx1 = (comp_page_table != nullptr)
                        ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s1) * comp_max_pages + (c1 >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c1 & DS_KV_PAGE_MASK))
                        : (static_cast<size_t>(s1) * max_comp_len + c1);
                    const uint8_t* p0 = comp_u8 + pidx0 * DS_COMP_KV_BYTES;
                    const uint8_t* p1 = comp_u8 + pidx1 * DS_COMP_KV_BYTES;
                    uint32_t d0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + load_c4 * 4));
                    uint8_t sf0 = __ldg(p0 + 256 + (load_c4 >> 1));
                    uint32_t d1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + load_c4 * 4));
                    uint8_t sf1 = __ldg(p1 + 256 + (load_c4 >> 1));
                    dst4_0[load_c4] = mla_dequant_comp_fp4_bf16x8(d0, sf0);
                    dst4_1[load_c4] = mla_dequant_comp_fp4_bf16x8(d1, sf1);
                } else if (kv0 < window_size && kv1 < window_size) {
                    const uint8_t* p0 = kv_u8 + (static_cast<size_t>(s0) * window_size + kv0) * DS_WIN_KV_BYTES;
                    const uint8_t* p1 = kv_u8 + (static_cast<size_t>(s1) * window_size + kv1) * DS_WIN_KV_BYTES;
                    uint2 d0 = __ldg(reinterpret_cast<const uint2*>(p0 + load_c4 * 8));
                    uint8_t sf0 = __ldg(p0 + 512 + (load_c4 >> 2));
                    uint2 d1 = __ldg(reinterpret_cast<const uint2*>(p1 + load_c4 * 8));
                    uint8_t sf1 = __ldg(p1 + 512 + (load_c4 >> 2));
                    dst4_0[load_c4] = mla_dequant_win_mxfp8_bf16x8(d0, sf0);
                    dst4_1[load_c4] = mla_dequant_win_mxfp8_bf16x8(d1, sf1);
                } else {
                    auto load_one_qkv = [&](int32_t kv_i, int s_slot, uint4* dst4) {
                        if (kv_i < window_size) {
                            const uint8_t* win_row = kv_u8 + (static_cast<size_t>(s_slot) * window_size + kv_i) * DS_WIN_KV_BYTES;
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(win_row, load_c4);
                        } else {
                            int c = kv_i - window_size;
                            size_t pidx = (comp_page_table != nullptr)
                                ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages + (c >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c & DS_KV_PAGE_MASK))
                                : (static_cast<size_t>(s_slot) * max_comp_len + c);
                            dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(comp_u8 + pidx * DS_COMP_KV_BYTES, load_c4);
                        }
                    };
                    load_one_qkv(kv0, s0, dst4_0);
                    load_one_qkv(kv1, s1, dst4_1);
                }
            } else {
                auto load_si_qkv = [&](int si, uint4* dst4) {
                    if (si < n_sched) {
                        uint32_t pk = load_sched(si);
                        int32_t kv_i = mla_unpack_sched_kv(pk);
                        int s_slot = sm.s_q_slot[mla_unpack_sched_owner(pk)];
                        if (kv_i < window_size) {
                            const uint8_t* win_row = kv_u8 + (static_cast<size_t>(s_slot) * window_size + kv_i) * DS_WIN_KV_BYTES;
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(win_row, load_c4);
                        } else {
                            int c = kv_i - window_size;
                            size_t pidx = (comp_page_table != nullptr)
                                ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages + (c >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c & DS_KV_PAGE_MASK))
                                : (static_cast<size_t>(s_slot) * max_comp_len + c);
                            dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(comp_u8 + pidx * DS_COMP_KV_BYTES, load_c4);
                        }
                    } else {
                        dst4[load_c4] = zero4;
                    }
                };
                load_si_qkv(si0, dst4_0);
                load_si_qkv(si1, dst4_1);
            }
        } else {
#pragma unroll
            for (int rb = 0; rb < 16; rb += 8) {
                int r = rb + load_r_sub;
                int si = t_start + r;
                uint4* dst4 = reinterpret_cast<uint4*>(sm.work.s_kv[r]);
                if (si < n_sched) {
                    uint32_t pk = load_sched(si);
                    int32_t kv_i = mla_unpack_sched_kv(pk);
                    int owner_q = mla_unpack_sched_owner(pk);
                    int s_slot = sm.s_q_slot[owner_q];
                    const uint16_t* kv_ptr = (kv_i < window_size)
                        ? (kv_bf16 + (static_cast<size_t>(s_slot) * window_size + kv_i) * 512)
                        : (comp_kv_base + (static_cast<size_t>(s_slot) * max_comp_len + (kv_i - window_size)) * 512);
                    dst4[load_c4] = __ldg(reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
        __syncthreads();

        const bool my_tile_active = q_active && ((sm.s_tile_or_mask & static_cast<uint32_t>(my_bit)) != 0u);
        if (my_tile_active) {
            const uint32_t (*kv_cur)[260] = sm.work.s_kv;
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            sm.work.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.work.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.work.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.work.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
        }
        __syncthreads();

        if (my_tile_active) {
            bool v0 = (sm.s_tile_qmask[sj] & my_bit) != 0u;
            bool v1 = (sm.s_tile_qmask[sj + 1] & my_bit) != 0u;
            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.work.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.work.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.work.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.work.s_scores[wg][3][sh][c2_swz];
            float sc0 = v0 ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = v1 ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0 = v0 ? __expf(sc0 - new_m) : 0.0f;
            float p1 = v1 ? __expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            sm.work.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
        }
        __syncthreads();

        if (my_tile_active) {
            const uint32_t (*kv_cur)[260] = sm.work.s_kv;
            if (tile > tile_begin) {
                float sc_lo = sm.s_scale_prev[wg][gid];
                float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    acc_lo[dt][0] *= sc_lo; acc_lo[dt][1] *= sc_lo;
                    acc_hi[dt][0] *= sc_hi; acc_hi[dt][1] *= sc_hi;
                }
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.work.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.work.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.work.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.work.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
        }
    }

    if (q_active) {
        size_t sp_slot = static_cast<size_t>(my_m) * num_splits + sp;
        if (sm.s_sum[wg][gid] > 0.0f || sm.s_sum[wg][gid + 8] > 0.0f) {
            float* dst_lo = split_o + (sp_slot * n_heads + h_lo) * 512 + d_warp_base;
            float* dst_hi = split_o + (sp_slot * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int off = dt * 8 + tid4 * 2;
                *reinterpret_cast<float2*>(dst_lo + off) = make_float2(acc_lo[dt][0], acc_lo[dt][1]);
                *reinterpret_cast<float2*>(dst_hi + off) = make_float2(acc_hi[dt][0], acc_hi[dt][1]);
            }
        }
        if ((tid & 127) < 16) {
            int hh = tid & 15;
            split_ml[sp_slot * n_heads + h_base + hh] = make_float2(sm.s_max[wg][hh], sm.s_sum[wg][hh]);
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Wave 44B: Opt-in zero-spill 4-tile-SMEM-cached 8-Query Narrow-TP `16h` GroupQ Split-KV (`SAGE_MLA_GROUPQ_16H_8Q=1`).
// Packs 21-bit `kv` (up to 2M ctx) + 3-bit `owner_q` + 8-bit `qmask`, caches <=4 full BF16 KV tiles in SMEM once for
// all 8 queries (2 passes of 4 queries, 0 register spills), and reuses the dead 20 KiB schedule region for `s_scores`/`s_p`!
static constexpr int MLA_GROUPQ_8Q_MAX_SCHED = 5120; // 8 * 640 max entries -> 100% overflow-free!

__device__ __forceinline__ uint32_t mla_pack_sched_entry_8q(int32_t kv, int owner_q, uint8_t qmask) {
    return (static_cast<uint32_t>(kv) & 0x001FFFFFu)
         | (static_cast<uint32_t>(owner_q & 7) << 21)
         | (static_cast<uint32_t>(qmask) << 24);
}

__device__ __forceinline__ int32_t mla_unpack_sched_kv_8q(uint32_t p) {
    return static_cast<int32_t>(p & 0x001FFFFFu);
}

__device__ __forceinline__ int mla_unpack_sched_owner_8q(uint32_t p) {
    return static_cast<int>((p >> 21) & 7u);
}

__device__ __forceinline__ uint8_t mla_unpack_sched_qmask_8q(uint32_t p) {
    return static_cast<uint8_t>(p >> 24);
}

struct MlaGroupQDetBuild8 {
    int32_t  s_tmp[8][640];         // 20,480 B
    int32_t  s_c[8][512];           // 16,384 B
    uint8_t  s_c_qmask[8][512];     //  4,096 B
    uint32_t s_win_mask_u32[8][64]; //  2,048 B (8 canonical slots x 256 window slots x 8-bit qmask)
    int      s_c_len[8];
    int      s_warp_cnt[4][4];
    int      s_c_warp_cnt[8][4];    // Wave 46B: Step 1 contiguity stats (disjoint from s_warp_cnt!)
    int      s_c_warp_min_t[8][4];
    int      s_c_warp_max_t[8][4];
    int      s_c_warp_min_b[8][4];
    int      s_c_warp_max_b[8][4];
    int      s_scan_warp[16];
    int      s_sorted;
    int      s_win_dup_in_row;
};                                  // ~43.9 KiB

struct alignas(16) MlaGroupQSplitKv16h8qSmem {
    union {
        MlaGroupQDetBuild8 build;                           // 43,904 B (Phase 1 only)
        struct {
            alignas(16) uint32_t s_kv[4][16][260];          // 66,560 B (Cached mode: <=4 tiles!)
        } cached;
        struct {
            alignas(16) uint32_t s_kv[16][260];             // 16,640 B (Streaming mode: >4 tiles!)
            alignas(16) float2   s_scores[4][4][16][8];     // 16,384 B
            uint32_t s_p[4][16][8];                         //  2,048 B
        } stream;                                           // 35,072 B
    };
    union {
        uint32_t s_sched_packed[MLA_GROUPQ_8Q_MAX_SCHED];   // 20,480 B (Phase 1, Phase 2 load, & Streaming)
        struct {
            alignas(16) float2   s_scores[4][4][16][8];     // 16,384 B (Cached Phase 3 ONLY!)
            uint32_t s_p[4][16][8];                         //  2,048 B
        } cached_sp;                                        // 18,432 B <= 20,480 B
    };
    uint8_t  s_tile_qmask[4][16];                           //     64 B
    uint32_t s_tile_or_mask[4];                             //     16 B
    uint32_t s_split_or_mask;
    float    s_max[4][16];
    float    s_sum[4][16];
    float    s_scale_prev[4][16];
    int32_t  s_q_slot[8];
    int32_t  s_q_pos[8];
    int      s_canon_q[8];
    int      s_same_slot;
    int      s_n_sched;
};                                                          // ~88.0 KiB (<= 99 KiB SM120 opt-in)

__device__ __forceinline__ void mla_groupq_build_det_sched_8q(
    MlaGroupQDetBuild8& b,
    uint32_t* s_sched_packed,
    int32_t* s_q_slot,
    int32_t* s_q_pos,
    int* s_canon_q,
    int& s_same_slot,
    int& s_n_sched,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ topk_idxs,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ comp_page_table,
    int comp_max_pages,
    int q_base,
    int q_count,
    int window_size,
    int topk,
    bool fast_contig = true) {
    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int w_in_g = (tid >> 5) & 3;
    const int lid = tid & 127;
    const int lane = tid & 31;

    // Wave 46B: Single-barrier init (merges seq_slot load + canonicalization into tid == 0!).
    b.s_win_mask_u32[tid >> 6][tid & 63] = 0u;
    if (tid < 8) {
        s_q_pos[tid] = (tid < q_count) ? __ldg(pos_ids + q_base + tid) : 0;
    }
    if (tid == 0) {
        s_n_sched = 0;
        b.s_sorted = 1;
        b.s_win_dup_in_row = 0;
        int same = 1;
        int s0 = __ldg(seq_slots + q_base);
        for (int q = 0; q < q_count; ++q) {
            int sq = (q == 0) ? s0 : __ldg(seq_slots + q_base + q);
            s_q_slot[q] = sq;
            if (sq != s0) same = 0;
            int cg = q;
            for (int p = 0; p < q; ++p) {
                if (s_q_slot[p] == sq) {
                    cg = p;
                    break;
                }
            }
            s_canon_q[q] = cg;
            b.s_c_len[q] = 0;
        }
        for (int q = q_count; q < 8; ++q) {
            s_q_slot[q] = 0;
            s_canon_q[q] = q;
            b.s_c_len[q] = 0;
        }
        s_same_slot = same;
    }
    __syncthreads();

    int my_has_comp = 0;
    for (int qb = 0; qb < 2; ++qb) {
        const int q = qb * 4 + wg;
        int my_comp_cnt = 0;
        int my_min_t = topk;
        int my_max_t = -1;
        int my_min_b = 0x3FFFFFFF;
        int my_max_b = -0x3FFFFFFF;
        if (q < q_count) {
            const int32_t* my_row = topk_idxs + static_cast<size_t>(q_base + q) * topk;
            const int my_cg = s_canon_q[q];
            const uint32_t my_qbit = 1u << q;
            for (int t = lid; t < topk; t += 128) {
                int32_t kv = __ldg(my_row + t);
                b.s_tmp[q][t] = kv;
                if (kv >= 0) {
                    if (kv < window_size) {
                        uint32_t add_bit = my_qbit << ((kv & 3) * 8);
                        uint32_t old = atomicOr(&b.s_win_mask_u32[my_cg][kv >> 2], add_bit);
                        if ((old & add_bit) != 0u) {
                            atomicExch(&b.s_win_dup_in_row, 1);
                        }
                    } else {
                        my_has_comp = 1;
                        if (fast_contig) {
                            ++my_comp_cnt;
                            if (t < my_min_t) my_min_t = t;
                            if (t > my_max_t) my_max_t = t;
                            int c_rel = kv - window_size;
                            int base = (c_rel <= t) ? (t - c_rel) : -1;
                            if (base < my_min_b) my_min_b = base;
                            if (base > my_max_b) my_max_b = base;
                        }
                    }
                }
            }
        }
        if (fast_contig) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                my_comp_cnt += __shfl_xor_sync(0xFFFFFFFFu, my_comp_cnt, off);
                my_min_t = min(my_min_t, __shfl_xor_sync(0xFFFFFFFFu, my_min_t, off));
                my_max_t = max(my_max_t, __shfl_xor_sync(0xFFFFFFFFu, my_max_t, off));
                my_min_b = min(my_min_b, __shfl_xor_sync(0xFFFFFFFFu, my_min_b, off));
                my_max_b = max(my_max_b, __shfl_xor_sync(0xFFFFFFFFu, my_max_b, off));
            }
            if (lane == 0) {
                b.s_c_warp_cnt[q][w_in_g] = my_comp_cnt;
                b.s_c_warp_min_t[q][w_in_g] = my_min_t;
                b.s_c_warp_max_t[q][w_in_g] = my_max_t;
                b.s_c_warp_min_b[q][w_in_g] = my_min_b;
                b.s_c_warp_max_b[q][w_in_g] = my_max_b;
            }
        }
    }
    const bool has_comp = (comp_kv_base_raw != nullptr) && (__syncthreads_or(my_has_comp) != 0);

    bool fast_contig_comp = false;
    int fast_c_len[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int fast_cg_len[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int fast_cg_off[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int fast_tot_c = 0;
    if (fast_contig && has_comp) {
        bool all_ok = true;
        if (s_same_slot == 0) {
            for (int q = 1; q < q_count; ++q) {
                if (s_canon_q[q] < q && s_q_slot[q] != s_q_slot[q - 1]) {
                    all_ok = false;
                    break;
                }
            }
        }
        if (all_ok) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (q < q_count) {
                    int cnt = 0;
                    int mn_t = topk;
                    int mx_t = -1;
                    int mn_b = 0x3FFFFFFF;
                    int mx_b = -0x3FFFFFFF;
#pragma unroll
                    for (int ww = 0; ww < 4; ++ww) {
                        cnt += b.s_c_warp_cnt[q][ww];
                        mn_t = min(mn_t, b.s_c_warp_min_t[q][ww]);
                        mx_t = max(mx_t, b.s_c_warp_max_t[q][ww]);
                        mn_b = min(mn_b, b.s_c_warp_min_b[q][ww]);
                        mx_b = max(mx_b, b.s_c_warp_max_b[q][ww]);
                    }
                    if (cnt > 512 || (cnt > 0 && (mn_b != mx_b || mn_b != mn_t || (mx_t - mn_t + 1) != cnt))) {
                        all_ok = false;
                    }
                    fast_c_len[q] = cnt;
                    int cg = s_canon_q[q];
                    if (cnt > fast_cg_len[cg]) fast_cg_len[cg] = cnt;
                }
            }
        }
        if (all_ok && s_same_slot == 0 && comp_page_table != nullptr && comp_max_pages > 0) {
            for (int p = 0; p < q_count && all_ok; ++p) {
                if (s_canon_q[p] != p || fast_cg_len[p] == 0) continue;
                for (int r = p + 1; r < q_count && all_ok; ++r) {
                    if (s_canon_q[r] != r || fast_cg_len[r] == 0) continue;
                    int n_pg = (min(fast_cg_len[p], fast_cg_len[r]) + DS_KV_PAGE_MASK) >> DS_KV_PAGE_SHIFT;
                    if (n_pg > comp_max_pages) {
                        all_ok = false;
                        break;
                    }
                    int sp_slot = s_q_slot[p];
                    int sr_slot = s_q_slot[r];
                    for (int pg = 0; pg < n_pg; ++pg) {
                        int pp = __ldg(comp_page_table + static_cast<size_t>(sp_slot) * comp_max_pages + pg);
                        int rp = __ldg(comp_page_table + static_cast<size_t>(sr_slot) * comp_max_pages + pg);
                        if (pp >= 0 && pp == rp) {
                            all_ok = false;
                            break;
                        }
                    }
                }
            }
        }
        if (all_ok) {
            int off = 0;
#pragma unroll
            for (int cg = 0; cg < 8; ++cg) {
                fast_cg_off[cg] = off;
                if (cg < q_count && s_canon_q[cg] == cg) {
                    off += fast_cg_len[cg];
                }
            }
            fast_tot_c = off;
            fast_contig_comp = true;
        }
    }

    if (has_comp && !fast_contig_comp) {
        for (int qb = 0; qb < 2; ++qb) {
            const int q = qb * 4 + wg;
            const bool qa = (q < q_count);
            int32_t my_cv[5];
            int my_ccnt = 0;
            if (qa) {
                int tb = lid * 5;
#pragma unroll
                for (int j = 0; j < 5; ++j) {
                    int t = tb + j;
                    if (t < topk) {
                        int32_t kv = b.s_tmp[q][t];
                        if (kv >= window_size) my_cv[my_ccnt++] = kv;
                    }
                }
            }
            int w_inc = my_ccnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
                if (lane >= off) w_inc += n;
            }
            if (lane == 31) b.s_warp_cnt[wg][w_in_g] = w_inc;
            __syncthreads();

            if (qa) {
                int wg_pre = 0;
#pragma unroll
                for (int ww = 0; ww < 4; ++ww) {
                    if (ww < w_in_g) wg_pre += b.s_warp_cnt[wg][ww];
                }
                int my_out = wg_pre + (w_inc - my_ccnt);
                for (int j = 0; j < my_ccnt; ++j) {
                    if (my_out + j < 512) b.s_c[q][my_out + j] = my_cv[j];
                }
                if (lid == 127) {
                    int total_c = wg_pre + w_inc;
                    b.s_c_len[q] = min(total_c, 512);
                    if (total_c > 512) atomicExch(&b.s_sorted, 0);
                }
            }
            __syncthreads();

            if (qa) {
                int clen = b.s_c_len[q];
                for (int i = lid; i + 1 < clen; i += 128) {
                    if (b.s_c[q][i + 1] <= b.s_c[q][i]) {
                        atomicExch(&b.s_sorted, 0);
                    }
                }
            }
            __syncthreads();
        }
    }

    auto scan512 = [&](int val, int& out_total) -> int {
        int inc = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= off) inc += n;
        }
        if (lane == 31) b.s_scan_warp[tid >> 5] = inc;
        __syncthreads();
        int exc_w = 0;
        int tot = 0;
        int my_w = tid >> 5;
#pragma unroll
        for (int ww = 0; ww < 16; ++ww) {
            int wv = b.s_scan_warp[ww];
            if (ww < my_w) exc_w += wv;
            tot += wv;
        }
        __syncthreads();
        out_total = tot;
        return exc_w + (inc - val);
    };

    int n_out = 0;
    if (fast_contig && s_same_slot != 0 && b.s_win_dup_in_row == 0 && window_size <= 256) {
        if (tid < 32) {
            uint32_t w0 = b.s_win_mask_u32[0][lane * 2];
            uint32_t w1 = b.s_win_mask_u32[0][lane * 2 + 1];
            int my_cnt = mla_count_nz_bytes_u32(w0) + mla_count_nz_bytes_u32(w1);
            int w_inc = my_cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
                if (lane >= off) w_inc += n;
            }
            n_out = __shfl_sync(0xFFFFFFFFu, w_inc, 31);
            int pos_out = w_inc - my_cnt;
            int base_slot = lane * 8;
            if (w0 != 0u) {
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    uint8_t qm = static_cast<uint8_t>((w0 >> (bi * 8)) & 0xFFu);
                    if (qm != 0u) {
                        if (pos_out < MLA_GROUPQ_8Q_MAX_SCHED) {
                            s_sched_packed[pos_out] = mla_pack_sched_entry_8q(base_slot + bi, 0, qm);
                        }
                        ++pos_out;
                    }
                }
            }
            if (w1 != 0u) {
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    uint8_t qm = static_cast<uint8_t>((w1 >> (bi * 8)) & 0xFFu);
                    if (qm != 0u) {
                        if (pos_out < MLA_GROUPQ_8Q_MAX_SCHED) {
                            s_sched_packed[pos_out] = mla_pack_sched_entry_8q(base_slot + 4 + bi, 0, qm);
                        }
                        ++pos_out;
                    }
                }
            }
        } else {
            uint32_t w0 = b.s_win_mask_u32[0][lane];
            uint32_t w1 = b.s_win_mask_u32[0][lane + 32];
            int my_cnt = mla_count_nz_bytes_u32(w0) + mla_count_nz_bytes_u32(w1);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                my_cnt += __shfl_xor_sync(0xFFFFFFFFu, my_cnt, off);
            }
            n_out = my_cnt;
        }
    } else if (b.s_win_dup_in_row == 0 && window_size <= 256) {
        const int n_win_qb = (s_same_slot != 0 || q_count <= 4) ? 1 : 2;
        for (int qb = 0; qb < n_win_qb; ++qb) {
            const int cg = qb * 4 + wg;
            uint8_t qm0 = 0u;
            uint8_t qm1 = 0u;
            const int s0 = lid * 2;
            const int s1 = s0 + 1;
            if (cg < q_count && s_canon_q[cg] == cg) {
                if (s0 < window_size) {
                    uint32_t word = b.s_win_mask_u32[cg][s0 >> 2];
                    qm0 = static_cast<uint8_t>((word >> ((s0 & 3) * 8)) & 0xFFu);
                }
                if (s1 < window_size) {
                    uint32_t word = b.s_win_mask_u32[cg][s1 >> 2];
                    qm1 = static_cast<uint8_t>((word >> ((s1 & 3) * 8)) & 0xFFu);
                }
            }
            int my_wout = (qm0 != 0u ? 1 : 0) + (qm1 != 0u ? 1 : 0);
            int add_tot = 0;
            int exc = scan512(my_wout, add_tot);
            if (my_wout > 0) {
                int pos_out = n_out + exc;
                if (qm0 != 0u) {
                    if (pos_out < MLA_GROUPQ_8Q_MAX_SCHED) {
                        s_sched_packed[pos_out] = mla_pack_sched_entry_8q(s0, cg, qm0);
                    }
                    ++pos_out;
                }
                if (qm1 != 0u) {
                    if (pos_out < MLA_GROUPQ_8Q_MAX_SCHED) {
                        s_sched_packed[pos_out] = mla_pack_sched_entry_8q(s1, cg, qm1);
                    }
                }
            }
            n_out += add_tot;
        }
    } else {
        for (int qb = 0; qb < 2; ++qb) {
            const int q = qb * 4 + wg;
            const bool qa = (q < q_count);
            int32_t my_wv[5];
            int my_wcnt = 0;
            if (qa) {
                int tb = lid * 5;
#pragma unroll
                for (int j = 0; j < 5; ++j) {
                    int t = tb + j;
                    if (t < topk) {
                        int32_t kv = b.s_tmp[q][t];
                        if (kv >= 0 && kv < window_size) my_wv[my_wcnt++] = kv;
                    }
                }
            }
            int add_tot = 0;
            int exc = scan512(my_wcnt, add_tot);
            if (qa) {
                uint8_t qm = static_cast<uint8_t>(1u << q);
                for (int j = 0; j < my_wcnt; ++j) {
                    int pos_out = n_out + exc + j;
                    if (pos_out < MLA_GROUPQ_8Q_MAX_SCHED) {
                        s_sched_packed[pos_out] = mla_pack_sched_entry_8q(my_wv[j], q, qm);
                    }
                }
            }
            n_out += add_tot;
        }
    }

    if (has_comp) {
        if (fast_contig_comp) {
            if (s_same_slot != 0) {
                const int max_c = fast_cg_len[0];
                for (int c = tid; c < max_c; c += 512) {
                    uint8_t qm = static_cast<uint8_t>(
                        ((c < fast_c_len[0]) ? 1u : 0u)
                        | ((c < fast_c_len[1]) ? 2u : 0u)
                        | ((c < fast_c_len[2]) ? 4u : 0u)
                        | ((c < fast_c_len[3]) ? 8u : 0u)
                        | ((c < fast_c_len[4]) ? 16u : 0u)
                        | ((c < fast_c_len[5]) ? 32u : 0u)
                        | ((c < fast_c_len[6]) ? 64u : 0u)
                        | ((c < fast_c_len[7]) ? 128u : 0u));
                    int pos_out = n_out + c;
                    if (pos_out < MLA_GROUPQ_8Q_MAX_SCHED) {
                        s_sched_packed[pos_out] = mla_pack_sched_entry_8q(window_size + c, 0, qm);
                    }
                }
                n_out += max_c;
            } else {
                for (int idx = tid; idx < fast_tot_c; idx += 512) {
                    int cg = 0;
#pragma unroll
                    for (int g = 7; g >= 0; --g) {
                        if (g < q_count && s_canon_q[g] == g && fast_cg_len[g] > 0 && idx >= fast_cg_off[g]) {
                            cg = g;
                            break;
                        }
                    }
                    int c = idx - fast_cg_off[cg];
                    uint8_t qm = 0u;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        if (q < q_count && s_canon_q[q] == cg && c < fast_c_len[q]) {
                            qm |= static_cast<uint8_t>(1u << q);
                        }
                    }
                    int pos_out = n_out + idx;
                    if (pos_out < MLA_GROUPQ_8Q_MAX_SCHED) {
                        s_sched_packed[pos_out] = mla_pack_sched_entry_8q(window_size + c, cg, qm);
                    }
                }
                n_out += fast_tot_c;
            }
        } else if (b.s_sorted != 0) {
            const bool same_slot = (s_same_slot != 0);
            const bool has_pt = (comp_page_table != nullptr && comp_max_pages > 0);
            for (int qb = 0; qb < 2; ++qb) {
                const int q = qb * 4 + wg;
                if (q < q_count) {
                    const int my_clen = b.s_c_len[q];
                    const int my_slot = s_q_slot[q];
                    for (int i = lid; i < my_clen; i += 128) {
                        int32_t kv = b.s_c[q][i];
                        int c = kv - window_size;
                        int pg = c >> DS_KV_PAGE_SHIFT;
                        int my_phys = (!same_slot && has_pt)
                            ? __ldg(comp_page_table + static_cast<size_t>(my_slot) * comp_max_pages + pg)
                            : 0;
                        bool dup_earlier = false;
                        for (int p = 0; p < q; ++p) {
                            bool share = (s_q_slot[p] == my_slot);
                            if (!share && has_pt) {
                                int p_phys = __ldg(comp_page_table + static_cast<size_t>(s_q_slot[p]) * comp_max_pages + pg);
                                share = (p_phys >= 0 && p_phys == my_phys);
                            }
                            if (share && mla_bsearch_sorted_i32(b.s_c[p], b.s_c_len[p], kv)) {
                                dup_earlier = true;
                                break;
                            }
                        }
                        uint8_t qm = 0u;
                        if (!dup_earlier) {
                            qm = static_cast<uint8_t>(1u << q);
                            for (int r = q + 1; r < q_count; ++r) {
                                bool share = (s_q_slot[r] == my_slot);
                                if (!share && has_pt) {
                                    int r_phys = __ldg(comp_page_table + static_cast<size_t>(s_q_slot[r]) * comp_max_pages + pg);
                                    share = (r_phys >= 0 && r_phys == my_phys);
                                }
                                if (share && mla_bsearch_sorted_i32(b.s_c[r], b.s_c_len[r], kv)) {
                                    qm |= static_cast<uint8_t>(1u << r);
                                }
                            }
                        }
                        b.s_c_qmask[q][i] = qm;
                    }
                }
            }
            __syncthreads();

            for (int qb = 0; qb < 2; ++qb) {
                const int q = qb * 4 + wg;
                const bool qa = (q < q_count);
                int my_keep = 0;
                const int my_clen_q = qa ? b.s_c_len[q] : 0;
                const int ib = lid * 4;
                if (qa) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (ib + j < my_clen_q && b.s_c_qmask[q][ib + j] != 0u) ++my_keep;
                    }
                }
                int add_tot = 0;
                int exc = scan512(my_keep, add_tot);
                if (qa && my_keep > 0) {
                    int pos_out = n_out + exc;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (ib + j < my_clen_q) {
                            uint8_t qm = b.s_c_qmask[q][ib + j];
                            if (qm != 0u) {
                                if (pos_out < MLA_GROUPQ_8Q_MAX_SCHED) {
                                    s_sched_packed[pos_out] = mla_pack_sched_entry_8q(b.s_c[q][ib + j], q, qm);
                                }
                                ++pos_out;
                            }
                        }
                    }
                }
                n_out += add_tot;
            }
        } else {
            for (int qb = 0; qb < 2; ++qb) {
                const int q = qb * 4 + wg;
                const bool qa = (q < q_count);
                int32_t my_cv[5];
                int my_ccnt = 0;
                if (qa) {
                    int tb = lid * 5;
#pragma unroll
                    for (int j = 0; j < 5; ++j) {
                        int t = tb + j;
                        if (t < topk) {
                            int32_t kv = b.s_tmp[q][t];
                            if (kv >= window_size) my_cv[my_ccnt++] = kv;
                        }
                    }
                }
                int add_tot = 0;
                int exc = scan512(my_ccnt, add_tot);
                if (qa && my_ccnt > 0) {
                    uint8_t qm = static_cast<uint8_t>(1u << q);
                    for (int j = 0; j < my_ccnt; ++j) {
                        int pos_out = n_out + exc + j;
                        if (pos_out < MLA_GROUPQ_8Q_MAX_SCHED) {
                            s_sched_packed[pos_out] = mla_pack_sched_entry_8q(my_cv[j], q, qm);
                        }
                    }
                }
                n_out += add_tot;
            }
        }
    }

    if (tid == 0) {
        s_n_sched = min(n_out, MLA_GROUPQ_8Q_MAX_SCHED);
    }
    __syncthreads();
}

template <bool FUSED_ROPE, bool DUAL_KV, bool QKV = false>
__global__ void __launch_bounds__(512, 1)
sparse_mla_tc_groupq_splitkv_16h_8q_stage1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    float* __restrict__ split_o,
    float2* __restrict__ split_ml,
    int m,
    int n_heads,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    int num_splits,
    int q_grp_size,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0,
    bool fast_contig = true) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaGroupQSplitKv16h8qSmem*>(smem_raw);

    const int sp = static_cast<int>(blockIdx.x);
    const int hblk = static_cast<int>(blockIdx.y);
    const int q_base = static_cast<int>(blockIdx.z) * q_grp_size;
    const int q_count = min(q_grp_size, m - q_base);
    if (q_count <= 0) return;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;           // 0..3 -> query `q_base + qb * 4 + wg`
    const int w_in_g = (tid >> 5) & 3; // 0..3 -> D slice [w_in_g * 128 .. +127]
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = hblk * 16;
    const int d_warp_base = w_in_g * 128;

    ds_pdl_wait();

    mla_groupq_build_det_sched_8q(
        sm.build, sm.s_sched_packed, sm.s_q_slot, sm.s_q_pos, sm.s_canon_q,
        sm.s_same_slot, sm.s_n_sched,
        seq_slots, pos_ids, topk_idxs, comp_kv_base_raw,
        comp_page_table, comp_max_pages, q_base, q_count, window_size, topk,
        fast_contig);

    const int n_sched = sm.s_n_sched;
    const int n_tiles = (n_sched + 15) >> 4;
    const int tile_begin = (sp * n_tiles) / num_splits;
    const int tile_end = ((sp + 1) * n_tiles) / num_splits;
    const int my_n_tiles = tile_end - tile_begin;

    if (my_n_tiles <= 0) {
        for (int qb = 0; qb < 2; ++qb) {
            const int q = qb * 4 + wg;
            if (q < q_count && (tid & 127) < 16) {
                size_t sp_slot = static_cast<size_t>(q_base + q) * num_splits + sp;
                split_ml[sp_slot * n_heads + h_base + (tid & 15)] = make_float2(-1e30f, 0.0f);
            }
        }
        __syncthreads();
        ds_pdl_trigger();
        return;
    }

    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const int load_r_sub = tid >> 6;
    const int load_c4 = tid & 63;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto load_sched_tile_8q = [&](int t_idx, int buf, uint32_t (*kv_dst)[260]) {
        const int t_start = t_idx << 4;
        if (tid < 32) {
            uint32_t qm = 0u;
            if (tid < 16) {
                int si = t_start + tid;
                qm = (si < n_sched) ? static_cast<uint32_t>(mla_unpack_sched_qmask_8q(sm.s_sched_packed[si])) : 0u;
                sm.s_tile_qmask[buf][tid] = static_cast<uint8_t>(qm);
            }
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 8);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 4);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 2);
            qm |= __shfl_xor_sync(0xFFFFFFFFu, qm, 1);
            if (tid == 0) sm.s_tile_or_mask[buf] = qm;
        }
        if constexpr (QKV) {
            int r0 = load_r_sub;
            int r1 = 8 + load_r_sub;
            int si0 = t_start + r0;
            int si1 = t_start + r1;
            uint4* dst4_0 = reinterpret_cast<uint4*>(kv_dst[r0]);
            uint4* dst4_1 = reinterpret_cast<uint4*>(kv_dst[r1]);
            if (si0 < n_sched && si1 < n_sched) {
                uint32_t pk0 = sm.s_sched_packed[si0];
                uint32_t pk1 = sm.s_sched_packed[si1];
                int32_t kv0 = mla_unpack_sched_kv_8q(pk0);
                int32_t kv1 = mla_unpack_sched_kv_8q(pk1);
                int s0 = sm.s_q_slot[mla_unpack_sched_owner_8q(pk0)];
                int s1 = sm.s_q_slot[mla_unpack_sched_owner_8q(pk1)];
                if (kv0 >= window_size && kv1 >= window_size) {
                    int c0 = kv0 - window_size;
                    int c1 = kv1 - window_size;
                    size_t pidx0 = (comp_page_table != nullptr)
                        ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s0) * comp_max_pages + (c0 >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c0 & DS_KV_PAGE_MASK))
                        : (static_cast<size_t>(s0) * max_comp_len + c0);
                    size_t pidx1 = (comp_page_table != nullptr)
                        ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s1) * comp_max_pages + (c1 >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c1 & DS_KV_PAGE_MASK))
                        : (static_cast<size_t>(s1) * max_comp_len + c1);
                    const uint8_t* p0 = comp_u8 + pidx0 * DS_COMP_KV_BYTES;
                    const uint8_t* p1 = comp_u8 + pidx1 * DS_COMP_KV_BYTES;
                    uint32_t d0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + load_c4 * 4));
                    uint8_t sf0 = __ldg(p0 + 256 + (load_c4 >> 1));
                    uint32_t d1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + load_c4 * 4));
                    uint8_t sf1 = __ldg(p1 + 256 + (load_c4 >> 1));
                    dst4_0[load_c4] = mla_dequant_comp_fp4_bf16x8(d0, sf0);
                    dst4_1[load_c4] = mla_dequant_comp_fp4_bf16x8(d1, sf1);
                } else if (kv0 < window_size && kv1 < window_size) {
                    const uint8_t* p0 = kv_u8 + (static_cast<size_t>(s0) * window_size + kv0) * DS_WIN_KV_BYTES;
                    const uint8_t* p1 = kv_u8 + (static_cast<size_t>(s1) * window_size + kv1) * DS_WIN_KV_BYTES;
                    uint2 d0 = __ldg(reinterpret_cast<const uint2*>(p0 + load_c4 * 8));
                    uint8_t sf0 = __ldg(p0 + 512 + (load_c4 >> 2));
                    uint2 d1 = __ldg(reinterpret_cast<const uint2*>(p1 + load_c4 * 8));
                    uint8_t sf1 = __ldg(p1 + 512 + (load_c4 >> 2));
                    dst4_0[load_c4] = mla_dequant_win_mxfp8_bf16x8(d0, sf0);
                    dst4_1[load_c4] = mla_dequant_win_mxfp8_bf16x8(d1, sf1);
                } else {
                    auto load_one_8q = [&](int32_t kv_i, int s_slot, uint4* dst4) {
                        if (kv_i < window_size) {
                            const uint8_t* win_row = kv_u8 + (static_cast<size_t>(s_slot) * window_size + kv_i) * DS_WIN_KV_BYTES;
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(win_row, load_c4);
                        } else {
                            int c = kv_i - window_size;
                            size_t pidx = (comp_page_table != nullptr)
                                ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages + (c >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c & DS_KV_PAGE_MASK))
                                : (static_cast<size_t>(s_slot) * max_comp_len + c);
                            dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(comp_u8 + pidx * DS_COMP_KV_BYTES, load_c4);
                        }
                    };
                    load_one_8q(kv0, s0, dst4_0);
                    load_one_8q(kv1, s1, dst4_1);
                }
            } else {
                auto load_si_8q = [&](int si, uint4* dst4) {
                    if (si < n_sched) {
                        uint32_t pk = sm.s_sched_packed[si];
                        int32_t kv_i = mla_unpack_sched_kv_8q(pk);
                        int s_slot = sm.s_q_slot[mla_unpack_sched_owner_8q(pk)];
                        if (kv_i < window_size) {
                            const uint8_t* win_row = kv_u8 + (static_cast<size_t>(s_slot) * window_size + kv_i) * DS_WIN_KV_BYTES;
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(win_row, load_c4);
                        } else {
                            int c = kv_i - window_size;
                            size_t pidx = (comp_page_table != nullptr)
                                ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages + (c >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c & DS_KV_PAGE_MASK))
                                : (static_cast<size_t>(s_slot) * max_comp_len + c);
                            dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(comp_u8 + pidx * DS_COMP_KV_BYTES, load_c4);
                        }
                    } else {
                        dst4[load_c4] = zero4;
                    }
                };
                load_si_8q(si0, dst4_0);
                load_si_8q(si1, dst4_1);
            }
        } else {
#pragma unroll
            for (int rb = 0; rb < 16; rb += 8) {
                int r = rb + load_r_sub;
                int si = t_start + r;
                uint4* dst4 = reinterpret_cast<uint4*>(kv_dst[r]);
                if (si < n_sched) {
                    uint32_t pk = sm.s_sched_packed[si];
                    int32_t kv_i = mla_unpack_sched_kv_8q(pk);
                    int owner_q = mla_unpack_sched_owner_8q(pk);
                    int s_slot = sm.s_q_slot[owner_q];
                    const uint16_t* kv_ptr = (kv_i < window_size)
                        ? (kv_bf16 + (static_cast<size_t>(s_slot) * window_size + kv_i) * 512)
                        : (comp_kv_base + (static_cast<size_t>(s_slot) * max_comp_len + (kv_i - window_size)) * 512);
                    dst4[load_c4] = __ldg(reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
    };

    const bool cached_tiles = (my_n_tiles <= 4);
    if (cached_tiles) {
        for (int lt = 0; lt < my_n_tiles; ++lt) {
            load_sched_tile_8q(tile_begin + lt, lt, sm.cached.s_kv[lt]);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t som = 0u;
            for (int lt = 0; lt < my_n_tiles; ++lt) som |= sm.s_tile_or_mask[lt];
            sm.s_split_or_mask = som;
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            uint32_t som = 0u;
            int s_end = min(n_sched, tile_end << 4);
            for (int si = tile_begin << 4; si < s_end; ++si) {
                som |= static_cast<uint32_t>(mla_unpack_sched_qmask_8q(sm.s_sched_packed[si]));
            }
            sm.s_split_or_mask = som;
        }
        __syncthreads();
    }

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;
    const int sh = (tid >> 3) & 15;
    const int sj = (tid & 7) * 2;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    auto s_scores_ptr = cached_tiles ? sm.cached_sp.s_scores : sm.stream.s_scores;
    auto s_p_ptr      = cached_tiles ? sm.cached_sp.s_p      : sm.stream.s_p;

    const int n_qb = (q_count > 4) ? 2 : 1;
    for (int qb = 0; qb < n_qb; ++qb) {
        if (qb > 0) __syncthreads();
        const int my_q = qb * 4 + wg;
        const bool q_active = (my_q < q_count);
        const int my_m = q_active ? (q_base + my_q) : (m - 1);
        const uint8_t my_bit = static_cast<uint8_t>(1u << my_q);
        const bool q_has_work = q_active && ((sm.s_split_or_mask & static_cast<uint32_t>(my_bit)) != 0u);

        if (tid < 64) {
            sm.s_max[tid >> 4][tid & 15] = -1e30f;
            sm.s_sum[tid >> 4][tid & 15] = 0.0f;
        }

        uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
        if (q_has_work) {
            const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
                q_bf16 + (static_cast<size_t>(my_m) * n_heads + h_lo) * 512 + d_warp_base);
            const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
                q_bf16 + (static_cast<size_t>(my_m) * n_heads + h_hi) * 512 + d_warp_base);
            const float* cs_ptr = nullptr;
            if constexpr (FUSED_ROPE) {
                if (w_in_g == 3) {
                    cs_ptr = cos_sin + static_cast<size_t>(sm.s_q_pos[my_q]) * rope_dim;
                }
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
                uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
                uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
                if constexpr (FUSED_ROPE) {
                    if (w_in_g == 3 && ks >= 4) {
                        int p0 = (ks - 4) * 8 + tid4;
                        int p1 = p0 + 4;
                        float c0 = __ldg(cs_ptr + p0 * 2);
                        float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                        float c1 = __ldg(cs_ptr + p1 * 2);
                        float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                        a0 = mla_apply_rope_u32(a0, c0, s0);
                        a1 = mla_apply_rope_u32(a1, c0, s0);
                        a2 = mla_apply_rope_u32(a2, c1, s1);
                        a3 = mla_apply_rope_u32(a3, c1, s1);
                    }
                }
                qa0[ks] = a0; qa1[ks] = a1; qa2[ks] = a2; qa3[ks] = a3;
            }
        }

        float acc_lo[16][2], acc_hi[16][2];
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            acc_lo[dt][0] = 0.0f; acc_lo[dt][1] = 0.0f;
            acc_hi[dt][0] = 0.0f; acc_hi[dt][1] = 0.0f;
        }
        __syncthreads();

        const uint32_t qb_mask = 0xFu << (qb * 4);
        if ((sm.s_split_or_mask & qb_mask) != 0u) {
            for (int lt = 0; lt < my_n_tiles; ++lt) {
                int buf_idx = 0;
                const uint32_t (*kv_cur)[260] = nullptr;
                if (cached_tiles) {
                    if ((sm.s_tile_or_mask[lt] & qb_mask) == 0u) continue;
                    buf_idx = lt;
                    kv_cur = sm.cached.s_kv[lt];
                } else {
                    if (lt > 0) __syncthreads();
                    load_sched_tile_8q(tile_begin + lt, 0, sm.stream.s_kv);
                    __syncthreads();
                    if ((sm.s_tile_or_mask[0] & qb_mask) == 0u) continue;
                    buf_idx = 0;
                    kv_cur = sm.stream.s_kv;
                }

                const bool my_tile_active = q_has_work && ((sm.s_tile_or_mask[buf_idx] & static_cast<uint32_t>(my_bit)) != 0u);
                if (my_tile_active) {
                    float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                    float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                        mla_ldmatrix_x4(
                            kb0_0, kb1_0, kb0_1, kb1_1,
                            &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                        mla_mma_m16n8k16_bf16_f32(
                            s0_0, s0_1, s0_2, s0_3,
                            qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                            kb0_0, kb1_0,
                            s0_0, s0_1, s0_2, s0_3);
                        mla_mma_m16n8k16_bf16_f32(
                            s1_0, s1_1, s1_2, s1_3,
                            qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                            kb0_1, kb1_1,
                            s1_0, s1_1, s1_2, s1_3);
                    }
                    int swz_st = (gid & 2) << 1;
                    s_scores_ptr[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
                    s_scores_ptr[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
                    s_scores_ptr[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
                    s_scores_ptr[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
                }
                __syncthreads();

                if (my_tile_active) {
                    const uint8_t* qmask_cur = sm.s_tile_qmask[buf_idx];
                    bool v0 = (qmask_cur[sj] & my_bit) != 0u;
                    bool v1 = (qmask_cur[sj + 1] & my_bit) != 0u;
                    int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
                    float2 sv0 = s_scores_ptr[wg][0][sh][c2_swz];
                    float2 sv1 = s_scores_ptr[wg][1][sh][c2_swz];
                    float2 sv2 = s_scores_ptr[wg][2][sh][c2_swz];
                    float2 sv3 = s_scores_ptr[wg][3][sh][c2_swz];
                    float sc0 = v0 ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
                    float sc1 = v1 ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
                    float tmax = fmaxf(sc0, sc1);
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

                    float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
                    old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
                    float new_m = fmaxf(old_m, tmax);
                    float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
                    float p0 = v0 ? __expf(sc0 - new_m) : 0.0f;
                    float p1 = v1 ? __expf(sc1 - new_m) : 0.0f;
                    float tsum = p0 + p1;
                    tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
                    tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
                    tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

                    __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
                    s_p_ptr[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
                    if ((tid & 7) == 0) {
                        sm.s_scale_prev[wg][sh] = sp_prev;
                        sm.s_max[wg][sh] = new_m;
                        sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
                    }
                }
                __syncthreads();

                if (my_tile_active) {
                    if (lt > 0) {
                        float sc_lo = sm.s_scale_prev[wg][gid];
                        float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            acc_lo[dt][0] *= sc_lo; acc_lo[dt][1] *= sc_lo;
                            acc_hi[dt][0] *= sc_hi; acc_hi[dt][1] *= sc_hi;
                        }
                    }
                    int p_swz = gid & 4;
                    uint32_t pa0 = s_p_ptr[wg][gid][tid4 ^ p_swz];
                    uint32_t pa1 = s_p_ptr[wg][gid + 8][tid4 ^ p_swz];
                    uint32_t pa2 = s_p_ptr[wg][gid][(4 + tid4) ^ p_swz];
                    uint32_t pa3 = s_p_ptr[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        int dt0 = dp * 2;
                        int dt1 = dt0 + 1;
                        uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                        mla_ldmatrix_x4_trans(
                            vb0_0, vb1_0, vb0_1, vb1_1,
                            &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                        mla_mma_m16n8k16_bf16_f32(
                            acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                            pa0, pa1, pa2, pa3,
                            vb0_0, vb1_0,
                            acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                        mla_mma_m16n8k16_bf16_f32(
                            acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                            pa0, pa1, pa2, pa3,
                            vb0_1, vb1_1,
                            acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
                    }
                }
                if (cached_tiles && (lt + 1 < my_n_tiles)) __syncthreads();
            }
        }

        if (q_active) {
            size_t sp_slot = static_cast<size_t>(my_m) * num_splits + sp;
            if (sm.s_sum[wg][gid] > 0.0f || sm.s_sum[wg][gid + 8] > 0.0f) {
                float* dst_lo = split_o + (sp_slot * n_heads + h_lo) * 512 + d_warp_base;
                float* dst_hi = split_o + (sp_slot * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int off = dt * 8 + tid4 * 2;
                    *reinterpret_cast<float2*>(dst_lo + off) = make_float2(acc_lo[dt][0], acc_lo[dt][1]);
                    *reinterpret_cast<float2*>(dst_hi + off) = make_float2(acc_hi[dt][0], acc_hi[dt][1]);
                }
            }
            if ((tid & 127) < 16) {
                int hh = tid & 15;
                split_ml[sp_slot * n_heads + h_base + hh] = make_float2(sm.s_max[wg][hh], sm.s_sum[wg][hh]);
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

static inline int mla_groupq_max_sp_override() {
    static int cached = -2;
    if (cached == -2) {
        cached = -1;
        if (const char* env = getenv("SAGE_MLA_GROUPQ_MAX_SP")) {
            int v = atoi(env);
            if (v >= 1 && v <= 32) cached = v;
        }
    }
    return cached;
}

static inline bool mla_groupq_16h_use_8q() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_MLA_GROUPQ_16H_8Q");
        cached = (env && env[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

static inline int choose_mla_groupq_splits_8q(int sub_m, int topk) {
    const int n_tiles = (topk + 15) >> 4;
    const int split_budget = (sub_m <= 32) ? 512 : MLA_MAX_TOTAL_SPLITS;
    int max_sp = min(32, split_budget / max(1, sub_m));
    const int sp_override = mla_groupq_max_sp_override();
    if (sp_override > 0) {
        return max(1, min(max_sp, sp_override));
    }
    // Keep <= 4 tiles/CTA so all KV tiles stay cached in SMEM across both 4-query passes;
    // prefer multiple-of-4 (`12` at topk=640) so `merge` hits the 4x-unrolled float4 fast path!
    const int min_cache_sp = max(1, (n_tiles + 3) >> 2);
    int sp = min(max_sp, min_cache_sp);
    if (sp > 8 && (sp & 3) != 0) {
        int sp_up = (sp + 3) & ~3;
        if (sp_up <= max_sp) sp = sp_up;
    }
    return max(1, sp);
}

static inline int choose_mla_groupq_splits(int sub_m, int n_heads, int topk, int& out_q_grp) {
    const int n_tiles = (topk + 15) >> 4;
    out_q_grp = (sub_m % 3 == 0 && (sub_m % 8) != 0 && sub_m <= 24) ? 3 : 4;
    const int q_groups = (sub_m + out_q_grp - 1) / out_q_grp;
    const int h_groups = (n_heads == 64) ? 1 : max(1, n_heads >> 4);
    const int split_budget = (sub_m <= 32) ? 512 : MLA_MAX_TOTAL_SPLITS;
    int max_sp = min(32, split_budget / max(1, sub_m));
    const int sp_override = mla_groupq_max_sp_override();
    if (sp_override > 0) {
        max_sp = min(max_sp, sp_override);
    } else if (n_heads < 64) {
        // Wave 44B: Narrow-TP (16h/32h) GroupQ has no 3-tile SMEM cache (`min_cache_sp = 1`);
        // launching sp=32 spawns 64 CTAs that each run 512-thread `build_det_sched` for 1.25 tiles
        // and dump 336 MB/step into `g_mla_split_o`! Cap `sp <= max(1, n_tiles / 4)` (`sp = 8` at topk=640)
        // for 4x less `split_o` traffic (100% L2-resident), 4x fewer `build_det_sched`, and 4x faster `merge`!
        const int tile_cap_sp = max(1, n_tiles >> 2);
        max_sp = min(max_sp, tile_cap_sp);
    }
    const int base_ctas = q_groups * h_groups;
    const int min_cache_sp = (n_heads == 64) ? ((n_tiles + 2) / 3) : 1;
    int target_sp = max(min_cache_sp, (188 + base_ctas - 1) / base_ctas);
    int sp = max(1, min(max_sp, target_sp));
    if (sp_override <= 0 && sp >= 8 && (sp & 3) != 0) {
        int sp4 = sp & ~3;
        if (sp4 >= min_cache_sp) sp = sp4;
    }
    return sp;
}

// =============================================================================
// Wave 35A: Opt-In Native SM120 MXFP8 QxK + Exact BF16 PxV Fused 64-Head MLA (`SAGE_MLA_FP8=1`)
//   Uses `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`
//   for 2x QxK Tensor Core throughput (8 MMAs/warp vs 16 BF16 MMAs/warp) & 2x smaller Q register file
//   (16 regs vs 32 regs), while keeping PxV in 100% exact BF16 m16n8k16!
// =============================================================================
__device__ __forceinline__ void mla_sm120_mma_m16n8k32_e4m3_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid) {
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"(bid), "h"(z),
          "r"(sfb), "h"(bid), "h"(z));
}

__device__ __forceinline__ uint32_t mla_pos_f32_to_ue8m0_ceil(float val) {
    // Branchless ceiling UE8M0 for strictly positive finite floats (clamped to [1, 253] so 254 - exp is normal!).
    uint32_t bits = __float_as_uint(val);
    uint32_t exp = (bits >> 23) & 0xFFu;
    exp += ((bits & 0x7FFFFFu) != 0u) ? 1u : 0u;
    if (exp < 1u) exp = 1u;
    if (exp > 253u) exp = 253u;
    return exp;
}

__device__ __forceinline__ int mla_fp8pv_score_swz(int h) {
    // 0-bank-conflict swizzle across QxK float2 stores, softmax float2 reads/in-place writes, and PxV float4 reads.
    return ((h & 1) << 3) | ((h & 2) << 1);
}

template <int WG_PER_CTA = 4>
struct alignas(16) MlaWgFp8QkSmem {
    alignas(16) uint32_t s_kv[16][260];                 // 16,640 B (BF16 V for exact PxV)
    alignas(16) uint8_t  s_k_fp8[16][528];              //  8,448 B (MXFP8 K for 2x SM120 QxK, 0 bank conflicts!)
    alignas(16) uint8_t  s_k_sf[16][16];                //    256 B (UE8M0 scales for 16 x 32-elem K blocks)
    alignas(16) float2   s_scores[WG_PER_CTA][4][16][8];// WG * 4,096 B
    uint32_t s_p[WG_PER_CTA][16][8];                    // WG *   512 B
    float    s_max[WG_PER_CTA][16];
    float    s_sum[WG_PER_CTA][16];
    float    s_scale_prev[WG_PER_CTA][16];
    int32_t  s_kv_idx[16];
    int      s_any_valid;
};                                                      // WG=4: 44,612 B (43.6 KiB <= 48 KiB static SMEM!)

// Wave 65C: Compact KV_TILE=32 SMEM for native SM120 FP8 PxV (`m16n8k32.e4m3.e4m3.ue8m0`).
// `s_scores` aliases `k` (`s_k_fp8` + `s_k_sf`) after QxK finishes, and `s_scores[wg][0]` is reused
// in-place for FP32 `P` during softmax (0 extra barriers, 0 bank conflicts!).
// Sizes: WG=4 -> 50,564 B (49.4 KiB <= 64 KiB carveout), WG=2 -> 34,820 B, WG=1 -> 34,628 B.
template <int WG_PER_CTA = 4>
struct alignas(16) MlaWgFp8PvSmem {
    alignas(16) uint32_t s_v_t[8][512];   // 16,384 B: transposed FP8 V[k4][d ^ ((k4 & 3) << 3)] (0 bank conflicts!)
    alignas(16) uint8_t  s_k_sf_t[16][32];//    512 B: transposed UE8M0 scales [d_blk][k] for PxV
    union {
        struct {
            alignas(16) uint8_t s_k_fp8[32][528]; // 16,896 B: row-major FP8 K[k][d] for QxK (0 bank conflicts!)
            alignas(16) uint8_t s_k_sf[32][16];   //    512 B: row-major UE8M0 scales [k][d_blk] for QxK
        } k;
        alignas(16) float2 s_scores[WG_PER_CTA][4][16][16]; // WG * 8,192 B (s_scores[wg][0] reused in-place for P!)
    } u;
    float    s_max[WG_PER_CTA][16];
    float    s_sum[WG_PER_CTA][16];
    float    s_scale_prev[WG_PER_CTA][16];
    int32_t  s_kv_idx[32];
    int      s_any_valid;
};

template <bool FUSED_ROPE, int OUT_FMT, bool DUAL_KV, bool SKIP_CAUSAL_TILE = false, int WG_PER_CTA = 4, bool FP8_PV = false>
__global__ void __launch_bounds__(
    WG_PER_CTA * 128,
    (FP8_PV ? (WG_PER_CTA == 4 ? 1 : 2) : (WG_PER_CTA == 1 ? 3 : (WG_PER_CTA == 2 ? 2 : 1))))
sparse_mla_tc_fused_mxfp8qk_kernel(
    const uint16_t* q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    if constexpr (SKIP_CAUSAL_TILE) {
        __shared__ int s_skip_causal;
        if (threadIdx.x == 0) {
            const int q_base = static_cast<int>(blockIdx.y) & ~15;
            const int q_count = min(16, m - q_base);
            s_skip_causal = mla_tile16_is_fast_causal(seq_slots, pos_ids, q_base, q_count, window_size, topk) ? 1 : 0;
        }
        __syncthreads();
        if (s_skip_causal != 0) return;
    }
    extern __shared__ __align__(16) uint8_t smem_raw[];
    using SmemT = typename MlaTypeCond<FP8_PV, MlaWgFp8PvSmem<WG_PER_CTA>, MlaWgFp8QkSmem<WG_PER_CTA>>::type;
    auto& sm = *reinterpret_cast<SmemT*>(smem_raw);

    const int hblk = blockIdx.x;
    const int m_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int w_in_g = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = (hblk * WG_PER_CTA + wg) * 16;
    const int d_warp_base = w_in_g * 128;

    constexpr int KV_TILE = FP8_PV ? 32 : 16;
    constexpr int KV_SHIFT = FP8_PV ? 5 : 4;
    constexpr int WIN_FULL_TILES = FP8_PV ? 4 : 8;
    const int n_tiles = (topk + (KV_TILE - 1)) >> KV_SHIFT;
    const int pos_tok = (DUAL_KV && pos_ids != nullptr) ? pos_ids[m_idx] : -1;
    int win_tiles = n_tiles;
    int eff_tiles = n_tiles;
    bool split_dual = false;
    if constexpr (DUAL_KV) {
        if (pos_tok >= 0) {
            const int active_p_tiles = (pos_tok + KV_TILE) >> KV_SHIFT;
            if (comp_kv_base_raw == nullptr && topk == 128) {
                eff_tiles = max(1, min(n_tiles, active_p_tiles));
                win_tiles = eff_tiles;
            } else if (comp_kv_base_raw != nullptr && topk > 128 && (topk & (KV_TILE - 1)) == 0) {
                win_tiles = min(WIN_FULL_TILES, active_p_tiles);
                int comp_tiles = min(n_tiles - WIN_FULL_TILES, active_p_tiles);
                eff_tiles = max(1, win_tiles + comp_tiles);
                split_dual = (win_tiles < WIN_FULL_TILES);
            }
        }
    }
    auto map_tile = [&](int it) -> int {
        return (split_dual && it >= win_tiles) ? (WIN_FULL_TILES + (it - win_tiles)) : it;
    };
    if (tid < WG_PER_CTA * 16) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const int s_slot = DUAL_KV ? seq_slots[m_idx] : 0;
    const uint8_t* win_u8_seq = kv_u8 + static_cast<size_t>(s_slot) * window_size * DS_WIN_KV_BYTES;
    const uint8_t* comp_u8_seq = (DUAL_KV && comp_u8 != nullptr)
        ? (comp_u8 + static_cast<size_t>(s_slot) * max_comp_len * DS_COMP_KV_BYTES)
        : comp_u8;
    const int32_t* comp_pt_row = (DUAL_KV && comp_page_table != nullptr)
        ? (comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages)
        : nullptr;

    // Quantize 16 heads x 128 dims of BF16 Q (post-RoPE!) -> MXFP8 registers (16 regs + 1 sfa reg!).
    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;
    const uint2* q_lo2 = reinterpret_cast<const uint2*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint2* q_hi2 = reinterpret_cast<const uint2*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);
    const float* cs_q = (FUSED_ROPE && w_in_g == 3)
        ? (cos_sin + static_cast<size_t>(pos_ids[m_idx]) * rope_dim)
        : nullptr;

    uint32_t qa0[4], qa1[4], qa2[4], qa3[4];
    uint32_t sfa = 0u;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        uint2 u0 = __ldg(q_lo2 + kb * 8 + tid4);
        uint2 u1 = __ldg(q_lo2 + kb * 8 + 4 + tid4);
        uint2 v0 = __ldg(q_hi2 + kb * 8 + tid4);
        uint2 v1 = __ldg(q_hi2 + kb * 8 + 4 + tid4);
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3 && kb >= 2) {
                int pr0 = (kb - 2) * 16 + tid4 * 2;
                int pr1 = pr0 + 8;
                float c00 = __ldg(cs_q + pr0 * 2),     s00 = __ldg(cs_q + pr0 * 2 + 1);
                float c01 = __ldg(cs_q + (pr0 + 1) * 2), s01 = __ldg(cs_q + (pr0 + 1) * 2 + 1);
                float c10 = __ldg(cs_q + pr1 * 2),     s10 = __ldg(cs_q + pr1 * 2 + 1);
                float c11 = __ldg(cs_q + (pr1 + 1) * 2), s11 = __ldg(cs_q + (pr1 + 1) * 2 + 1);
                u0.x = mla_apply_rope_u32(u0.x, c00, s00);
                u0.y = mla_apply_rope_u32(u0.y, c01, s01);
                u1.x = mla_apply_rope_u32(u1.x, c10, s10);
                u1.y = mla_apply_rope_u32(u1.y, c11, s11);
                v0.x = mla_apply_rope_u32(v0.x, c00, s00);
                v0.y = mla_apply_rope_u32(v0.y, c01, s01);
                v1.x = mla_apply_rope_u32(v1.x, c10, s10);
                v1.y = mla_apply_rope_u32(v1.y, c11, s11);
            }
        }
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
        float amax_lo = fmaxf(
            fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
            fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 1));
        amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 2));
        uint32_t u8_lo = ds_f32_to_ue8m0_ceil(fmaxf(amax_lo, 1e-4f) * (1.0f / 448.0f));
        float inv_lo = __uint_as_float((254u - u8_lo) << 23);
        uint16_t q01 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_lo, f0.y * inv_lo), __NV_SATFINITE, __NV_E4M3);
        uint16_t q23 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_lo, f1.y * inv_lo), __NV_SATFINITE, __NV_E4M3);
        uint16_t q45 = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_lo, f2.y * inv_lo), __NV_SATFINITE, __NV_E4M3);
        uint16_t q67 = __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_lo, f3.y * inv_lo), __NV_SATFINITE, __NV_E4M3);
        qa0[kb] = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
        qa2[kb] = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);

        float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
        float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
        float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
        float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
        float amax_hi = fmaxf(
            fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))),
            fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y))));
        amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
        amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));
        uint32_t u8_hi = ds_f32_to_ue8m0_ceil(fmaxf(amax_hi, 1e-4f) * (1.0f / 448.0f));
        float inv_hi = __uint_as_float((254u - u8_hi) << 23);
        uint16_t r01 = __nv_cvt_float2_to_fp8x2(make_float2(g0.x * inv_hi, g0.y * inv_hi), __NV_SATFINITE, __NV_E4M3);
        uint16_t r23 = __nv_cvt_float2_to_fp8x2(make_float2(g1.x * inv_hi, g1.y * inv_hi), __NV_SATFINITE, __NV_E4M3);
        uint16_t r45 = __nv_cvt_float2_to_fp8x2(make_float2(g2.x * inv_hi, g2.y * inv_hi), __NV_SATFINITE, __NV_E4M3);
        uint16_t r67 = __nv_cvt_float2_to_fp8x2(make_float2(g3.x * inv_hi, g3.y * inv_hi), __NV_SATFINITE, __NV_E4M3);
        qa1[kb] = static_cast<uint32_t>(r01) | (static_cast<uint32_t>(r23) << 16);
        qa3[kb] = static_cast<uint32_t>(r45) | (static_cast<uint32_t>(r67) << 16);

        uint32_t my_u8 = (tid4 & 1) ? u8_hi : u8_lo;
        sfa |= (my_u8 << (kb * 8));
    }

    float acc_lo[16][2], acc_hi[16][2];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_lo[dt][0] = 0.0f; acc_lo[dt][1] = 0.0f;
        acc_hi[dt][0] = 0.0f; acc_hi[dt][1] = 0.0f;
    }

    const int load_r_sub = tid >> 6; // 0 .. 2*WG_PER_CTA - 1
    const int load_c4 = tid & 63;    // 0..63 (each 4 consecutive threads = 32 elements = 1 MX block!)
    const uint2 zero2 = make_uint2(0u, 0u);
    const int sh = (tid >> 3) & 15;

    if constexpr (FP8_PV) {
        // Wave 65C: Native SM120 FP8 QxK + FP8 PxV (`m16n8k32.e4m3.e4m3.ue8m0`, KV_TILE = 32).
        // Per-32 V block scales S_V[k, d_blk] are folded into P_eff[h, k] = P[h, k] * S_V[k, d_blk]
        // once per 32-dim block (reused across all 4 N=8 MMAs), halving PxV MMAs (32 -> 16 per 32 KV)
        // and completely eliminating BF16 V dequantization on Window KV!
        constexpr int K4_STRIDE = 2 * WG_PER_CTA;
        for (int it = 0; it < eff_tiles; ++it) {
            if (it > 0) __syncthreads();
            const int tile = map_tile(it);
            const int t_start = tile << 5;
            int32_t my_kv = ((t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
            uint32_t vmask = __ballot_sync(0xFFFFFFFFu, my_kv >= 0);
            if (tid < 32) sm.s_kv_idx[tid] = my_kv;
            if (tid == 0) sm.s_any_valid = (vmask != 0u) ? 1 : 0;
            if (vmask != 0u) {
#pragma unroll
                for (int k4_b = 0; k4_b < 8; k4_b += K4_STRIDE) {
                    const int k4 = k4_b + load_r_sub;
                    const int r_base = k4 << 2;
                    int32_t kv_i[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        kv_i[j] = __shfl_sync(0xFFFFFFFFu, my_kv, r_base + j);
                    }
                    bool any_win = false, any_comp = false;
                    if constexpr (DUAL_KV) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (kv_i[j] >= 0) {
                                if (kv_i[j] < window_size) any_win = true;
                                else any_comp = true;
                            }
                        }
                    } else {
                        any_win = true;
                    }

                    uint2 p8_arr[4];
                    uint8_t sf_arr[4];
                    if (!DUAL_KV || !any_comp) {
                        // Pure Window KV (or all-invalid): direct FP8 load, ZERO FP32 dequant, ZERO BF16 cvt!
                        const uint8_t* ptrs[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            ptrs[j] = (kv_i[j] >= 0)
                                ? ((DUAL_KV ? win_u8_seq : kv_u8) + static_cast<size_t>(kv_i[j]) * DS_WIN_KV_BYTES)
                                : nullptr;
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (ptrs[j] != nullptr) {
                                p8_arr[j] = __ldg(reinterpret_cast<const uint2*>(ptrs[j] + load_c4 * 8));
                                uint8_t u8 = __ldg(ptrs[j] + 512 + (load_c4 >> 2));
                                sf_arr[j] = (u8 == 0xFFu) ? 0u : u8;
                            } else {
                                p8_arr[j] = zero2;
                                sf_arr[j] = 0x7Fu;
                            }
                        }
                    } else if (!any_win) {
                        // Pure Compressed KV: issue all 4 FP4+SF loads in flight, then dequant -> MXFP8 (no BF16 cvt!)
                        const uint8_t* ptrs[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            ptrs[j] = (kv_i[j] >= 0)
                                ? ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i[j] - window_size)
                                : nullptr;
                        }
                        uint32_t p4_arr[4];
                        uint8_t csf_arr[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (ptrs[j] != nullptr) {
                                p4_arr[j] = __ldg(reinterpret_cast<const uint32_t*>(ptrs[j] + load_c4 * 4));
                                csf_arr[j] = __ldg(ptrs[j] + 256 + (load_c4 >> 1));
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (ptrs[j] != nullptr) {
                                float sc = ds_fp8_e4m3_to_f32(csf_arr[j]);
                                float2 f0 = fp4x2_e2m1_to_float2(static_cast<uint8_t>(p4_arr[j] & 0xFFu));
                                float2 f1 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p4_arr[j] >> 8) & 0xFFu));
                                float2 f2 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p4_arr[j] >> 16) & 0xFFu));
                                float2 f3 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p4_arr[j] >> 24) & 0xFFu));
                                f0.x *= sc; f0.y *= sc; f1.x *= sc; f1.y *= sc;
                                f2.x *= sc; f2.y *= sc; f3.x *= sc; f3.y *= sc;
                                float amax = fmaxf(
                                    fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                    fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                                uint32_t u8 = ds_f32_to_ue8m0_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                                float inv_s = __uint_as_float((254u - u8) << 23);
                                uint16_t e01 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                                uint16_t e23 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                                uint16_t e45 = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                                uint16_t e67 = __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                                p8_arr[j] = make_uint2(
                                    static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16),
                                    static_cast<uint32_t>(e45) | (static_cast<uint32_t>(e67) << 16));
                                sf_arr[j] = static_cast<uint8_t>(u8);
                            } else {
                                p8_arr[j] = zero2;
                                sf_arr[j] = 0x7Fu;
                            }
                        }
                    } else {
                        // Mixed Window + Compressed straddle group (warp-uniform per j).
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (kv_i[j] >= 0) {
                                if (kv_i[j] < window_size) {
                                    const uint8_t* row = win_u8_seq + static_cast<size_t>(kv_i[j]) * DS_WIN_KV_BYTES;
                                    p8_arr[j] = __ldg(reinterpret_cast<const uint2*>(row + load_c4 * 8));
                                    uint8_t u8 = __ldg(row + 512 + (load_c4 >> 2));
                                    sf_arr[j] = (u8 == 0xFFu) ? 0u : u8;
                                } else {
                                    const uint8_t* row = ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i[j] - window_size);
                                    uint32_t p4 = __ldg(reinterpret_cast<const uint32_t*>(row + load_c4 * 4));
                                    float sc = ds_fp8_e4m3_to_f32(__ldg(row + 256 + (load_c4 >> 1)));
                                    float2 f0 = fp4x2_e2m1_to_float2(static_cast<uint8_t>(p4 & 0xFFu));
                                    float2 f1 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p4 >> 8) & 0xFFu));
                                    float2 f2 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p4 >> 16) & 0xFFu));
                                    float2 f3 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p4 >> 24) & 0xFFu));
                                    f0.x *= sc; f0.y *= sc; f1.x *= sc; f1.y *= sc;
                                    f2.x *= sc; f2.y *= sc; f3.x *= sc; f3.y *= sc;
                                    float amax = fmaxf(
                                        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                                    uint32_t u8 = ds_f32_to_ue8m0_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                                    float inv_s = __uint_as_float((254u - u8) << 23);
                                    uint16_t e01 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                                    uint16_t e23 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                                    uint16_t e45 = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                                    uint16_t e67 = __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                                    p8_arr[j] = make_uint2(
                                        static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16),
                                        static_cast<uint32_t>(e45) | (static_cast<uint32_t>(e67) << 16));
                                    sf_arr[j] = static_cast<uint8_t>(u8);
                                }
                            } else {
                                p8_arr[j] = zero2;
                                sf_arr[j] = 0x7Fu;
                            }
                        }
                    }

                    // Store row-major K + scales for QxK, and transposed scales for PxV.
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int r = r_base + j;
                        reinterpret_cast<uint2*>(sm.u.k.s_k_fp8[r])[load_c4] = p8_arr[j];
                        if ((load_c4 & 3) == 0) {
                            sm.u.k.s_k_sf[r][load_c4 >> 2] = sf_arr[j];
                        }
                    }
                    if ((load_c4 & 3) == 0) {
                        uint32_t sf4 = static_cast<uint32_t>(sf_arr[0])
                                     | (static_cast<uint32_t>(sf_arr[1]) << 8)
                                     | (static_cast<uint32_t>(sf_arr[2]) << 16)
                                     | (static_cast<uint32_t>(sf_arr[3]) << 24);
                        reinterpret_cast<uint32_t*>(sm.s_k_sf_t[load_c4 >> 2])[k4] = sf4;
                    }

                    // In-register 4x4 byte transpose (x2 for 8 dims) -> swizzled s_v_t[k4][d] (0 bank conflicts on PxV read!).
                    const int d_swz_base = (load_c4 * 8) ^ ((k4 & 3) << 3);
                    {
                        uint32_t a01 = __byte_perm(p8_arr[0].x, p8_arr[1].x, 0x5140u);
                        uint32_t a23 = __byte_perm(p8_arr[0].x, p8_arr[1].x, 0x7362u);
                        uint32_t b01 = __byte_perm(p8_arr[2].x, p8_arr[3].x, 0x5140u);
                        uint32_t b23 = __byte_perm(p8_arr[2].x, p8_arr[3].x, 0x7362u);
                        uint32_t vd0 = __byte_perm(a01, b01, 0x5410u);
                        uint32_t vd1 = __byte_perm(a01, b01, 0x7632u);
                        uint32_t vd2 = __byte_perm(a23, b23, 0x5410u);
                        uint32_t vd3 = __byte_perm(a23, b23, 0x7632u);
                        *reinterpret_cast<uint4*>(&sm.s_v_t[k4][d_swz_base]) = make_uint4(vd0, vd1, vd2, vd3);
                    }
                    {
                        uint32_t a01 = __byte_perm(p8_arr[0].y, p8_arr[1].y, 0x5140u);
                        uint32_t a23 = __byte_perm(p8_arr[0].y, p8_arr[1].y, 0x7362u);
                        uint32_t b01 = __byte_perm(p8_arr[2].y, p8_arr[3].y, 0x5140u);
                        uint32_t b23 = __byte_perm(p8_arr[2].y, p8_arr[3].y, 0x7362u);
                        uint32_t vd4 = __byte_perm(a01, b01, 0x5410u);
                        uint32_t vd5 = __byte_perm(a01, b01, 0x7632u);
                        uint32_t vd6 = __byte_perm(a23, b23, 0x5410u);
                        uint32_t vd7 = __byte_perm(a23, b23, 0x7632u);
                        *reinterpret_cast<uint4*>(&sm.s_v_t[k4][d_swz_base + 4]) = make_uint4(vd4, vd5, vd6, vd7);
                    }
                }
            }
            __syncthreads();

            if (sm.s_any_valid != 0) {
                // Phase 2: 2x Tensor Core QxK over 32 KV tokens (4 n8 tiles x 4 kb iters).
                uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_sf[gid][w_in_g * 4]);
                uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_sf[8 + gid][w_in_g * 4]);
                uint32_t sfb2 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_sf[16 + gid][w_in_g * 4]);
                uint32_t sfb3 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_sf[24 + gid][w_in_g * 4]);
                float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
                float s2_0 = 0.0f, s2_1 = 0.0f, s2_2 = 0.0f, s2_3 = 0.0f;
                float s3_0 = 0.0f, s3_1 = 0.0f, s3_2 = 0.0f, s3_3 = 0.0f;
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const int k_off = d_warp_base + kb * 32 + tid4 * 4;
                    const uint16_t bid = static_cast<uint16_t>(kb);
                    uint32_t kb0, kb1;
                    kb0 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_fp8[gid][k_off]);
                    kb1 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_fp8[gid][k_off + 16]);
                    mla_sm120_mma_m16n8k32_e4m3_bid(s0_0, s0_1, s0_2, s0_3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], kb0, kb1, sfa, sfb0, bid);
                    kb0 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_fp8[8 + gid][k_off]);
                    kb1 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_fp8[8 + gid][k_off + 16]);
                    mla_sm120_mma_m16n8k32_e4m3_bid(s1_0, s1_1, s1_2, s1_3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], kb0, kb1, sfa, sfb1, bid);
                    kb0 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_fp8[16 + gid][k_off]);
                    kb1 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_fp8[16 + gid][k_off + 16]);
                    mla_sm120_mma_m16n8k32_e4m3_bid(s2_0, s2_1, s2_2, s2_3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], kb0, kb1, sfa, sfb2, bid);
                    kb0 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_fp8[24 + gid][k_off]);
                    kb1 = *reinterpret_cast<const uint32_t*>(&sm.u.k.s_k_fp8[24 + gid][k_off + 16]);
                    mla_sm120_mma_m16n8k32_e4m3_bid(s3_0, s3_1, s3_2, s3_3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], kb0, kb1, sfa, sfb3, bid);
                }
                // `sm.u.s_scores` aliases `sm.u.k`; sync so all warps finish reading `s_k_fp8` before writing scores.
                __syncthreads();

                const int swz_st = mla_fp8pv_score_swz(gid);
                sm.u.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
                sm.u.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
                sm.u.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
                sm.u.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
                sm.u.s_scores[wg][w_in_g][gid][(8 + tid4) ^ swz_st] = make_float2(s2_0, s2_1);
                sm.u.s_scores[wg][w_in_g][gid + 8][(8 + tid4) ^ swz_st] = make_float2(s2_2, s2_3);
                sm.u.s_scores[wg][w_in_g][gid][(12 + tid4) ^ swz_st] = make_float2(s3_0, s3_1);
                sm.u.s_scores[wg][w_in_g][gid + 8][(12 + tid4) ^ swz_st] = make_float2(s3_2, s3_3);
                __syncthreads();

                // Phase 3: Online softmax across all 32 keys; writes FP32 P in-place to `sm.u.s_scores[wg][0]`.
                const int lane8 = tid & 7;
                const int k0 = lane8 * 2;
                const int k2 = 16 + k0;
                const int swz_sm = mla_fp8pv_score_swz(sh);
                const int idx_a = lane8 ^ swz_sm;
                const int idx_b = (8 + lane8) ^ swz_sm;

                const int32_t i0 = sm.s_kv_idx[k0];
                const int32_t i1 = sm.s_kv_idx[k0 + 1];
                const int32_t i2 = sm.s_kv_idx[k2];
                const int32_t i3 = sm.s_kv_idx[k2 + 1];

                float2 sva0 = sm.u.s_scores[wg][0][sh][idx_a];
                float2 sva1 = sm.u.s_scores[wg][1][sh][idx_a];
                float2 sva2 = sm.u.s_scores[wg][2][sh][idx_a];
                float2 sva3 = sm.u.s_scores[wg][3][sh][idx_a];
                float2 svb0 = sm.u.s_scores[wg][0][sh][idx_b];
                float2 svb1 = sm.u.s_scores[wg][1][sh][idx_b];
                float2 svb2 = sm.u.s_scores[wg][2][sh][idx_b];
                float2 svb3 = sm.u.s_scores[wg][3][sh][idx_b];

                float sc0 = (i0 >= 0) ? ((sva0.x + sva1.x + sva2.x + sva3.x) * softmax_scale) : -1e30f;
                float sc1 = (i1 >= 0) ? ((sva0.y + sva1.y + sva2.y + sva3.y) * softmax_scale) : -1e30f;
                float sc2 = (i2 >= 0) ? ((svb0.x + svb1.x + svb2.x + svb3.x) * softmax_scale) : -1e30f;
                float sc3 = (i3 >= 0) ? ((svb0.y + svb1.y + svb2.y + svb3.y) * softmax_scale) : -1e30f;

                float tmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

                float old_m = (lane8 == 0) ? sm.s_max[wg][sh] : 0.0f;
                old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
                float new_m = fmaxf(old_m, tmax);
                float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
                float p0 = (i0 >= 0) ? __expf(sc0 - new_m) : 0.0f;
                float p1 = (i1 >= 0) ? __expf(sc1 - new_m) : 0.0f;
                float p2 = (i2 >= 0) ? __expf(sc2 - new_m) : 0.0f;
                float p3 = (i3 >= 0) ? __expf(sc3 - new_m) : 0.0f;
                float tsum = (p0 + p1) + (p2 + p3);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

                sm.u.s_scores[wg][0][sh][idx_a] = make_float2(p0, p1);
                sm.u.s_scores[wg][0][sh][idx_b] = make_float2(p2, p3);
                if (lane8 == 0) {
                    sm.s_scale_prev[wg][sh] = sp_prev;
                    sm.s_max[wg][sh] = new_m;
                    sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
                }
                __syncthreads();

                // Phase 4: Native SM120 FP8 PxV (`m16n8k32.e4m3.e4m3.ue8m0`, 16 MMAs per 32 KV tokens!).
                float sc_lo = sm.s_scale_prev[wg][gid];
                float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    acc_lo[dt][0] *= sc_lo; acc_lo[dt][1] *= sc_lo;
                    acc_hi[dt][0] *= sc_hi; acc_hi[dt][1] *= sc_hi;
                }

                const int swz_p = mla_fp8pv_score_swz(gid);
                const int p_c2_lo = (tid4 * 2) ^ swz_p;
                const int p_c2_hi = (8 + tid4 * 2) ^ swz_p;
                const float4 p_lo0 = *reinterpret_cast<const float4*>(&sm.u.s_scores[wg][0][gid][p_c2_lo]);
                const float4 p_lo1 = *reinterpret_cast<const float4*>(&sm.u.s_scores[wg][0][gid][p_c2_hi]);
                const float4 p_hi0 = *reinterpret_cast<const float4*>(&sm.u.s_scores[wg][0][gid + 8][p_c2_lo]);
                const float4 p_hi1 = *reinterpret_cast<const float4*>(&sm.u.s_scores[wg][0][gid + 8][p_c2_hi]);

#pragma unroll
                for (int b_loc = 0; b_loc < 4; ++b_loc) {
                    const int d_blk = w_in_g * 4 + b_loc;
                    const uint32_t sf0 = reinterpret_cast<const uint32_t*>(sm.s_k_sf_t[d_blk])[tid4];
                    const uint32_t sf1 = reinterpret_cast<const uint32_t*>(sm.s_k_sf_t[d_blk])[4 + tid4];

                    // Compute P_eff_lo = P_lo * S_V[k, d_blk] >= 0 and quantize to MXFP8 once for 4 N=8 tiles!
                    float q0 = p_lo0.x * __uint_as_float((sf0 << 23) & 0x7F800000u);
                    float q1 = p_lo0.y * __uint_as_float((sf0 << 15) & 0x7F800000u);
                    float q2 = p_lo0.z * __uint_as_float((sf0 <<  7) & 0x7F800000u);
                    float q3 = p_lo0.w * __uint_as_float((sf0 >>  1) & 0x7F800000u);
                    float q4 = p_lo1.x * __uint_as_float((sf1 << 23) & 0x7F800000u);
                    float q5 = p_lo1.y * __uint_as_float((sf1 << 15) & 0x7F800000u);
                    float q6 = p_lo1.z * __uint_as_float((sf1 <<  7) & 0x7F800000u);
                    float q7 = p_lo1.w * __uint_as_float((sf1 >>  1) & 0x7F800000u);
                    float amax_lo = fmaxf(
                        fmaxf(fmaxf(q0, q1), fmaxf(q2, q3)),
                        fmaxf(fmaxf(q4, q5), fmaxf(q6, q7)));
                    amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 1));
                    amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 2));
                    uint32_t u8_lo = mla_pos_f32_to_ue8m0_ceil(fmaxf(amax_lo, 1e-30f) * (1.0f / 448.0f));
                    float inv_lo = __uint_as_float((254u - u8_lo) << 23);
                    uint16_t pl01 = __nv_cvt_float2_to_fp8x2(make_float2(q0 * inv_lo, q1 * inv_lo), __NV_SATFINITE, __NV_E4M3);
                    uint16_t pl23 = __nv_cvt_float2_to_fp8x2(make_float2(q2 * inv_lo, q3 * inv_lo), __NV_SATFINITE, __NV_E4M3);
                    uint16_t pl45 = __nv_cvt_float2_to_fp8x2(make_float2(q4 * inv_lo, q5 * inv_lo), __NV_SATFINITE, __NV_E4M3);
                    uint16_t pl67 = __nv_cvt_float2_to_fp8x2(make_float2(q6 * inv_lo, q7 * inv_lo), __NV_SATFINITE, __NV_E4M3);
                    uint32_t pa0 = static_cast<uint32_t>(pl01) | (static_cast<uint32_t>(pl23) << 16);
                    uint32_t pa2 = static_cast<uint32_t>(pl45) | (static_cast<uint32_t>(pl67) << 16);

                    // Reuse q0..q7 registers for P_eff_hi to stay within the 128-reg/thread zero-spill budget!
                    q0 = p_hi0.x * __uint_as_float((sf0 << 23) & 0x7F800000u);
                    q1 = p_hi0.y * __uint_as_float((sf0 << 15) & 0x7F800000u);
                    q2 = p_hi0.z * __uint_as_float((sf0 <<  7) & 0x7F800000u);
                    q3 = p_hi0.w * __uint_as_float((sf0 >>  1) & 0x7F800000u);
                    q4 = p_hi1.x * __uint_as_float((sf1 << 23) & 0x7F800000u);
                    q5 = p_hi1.y * __uint_as_float((sf1 << 15) & 0x7F800000u);
                    q6 = p_hi1.z * __uint_as_float((sf1 <<  7) & 0x7F800000u);
                    q7 = p_hi1.w * __uint_as_float((sf1 >>  1) & 0x7F800000u);
                    float amax_hi = fmaxf(
                        fmaxf(fmaxf(q0, q1), fmaxf(q2, q3)),
                        fmaxf(fmaxf(q4, q5), fmaxf(q6, q7)));
                    amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
                    amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));
                    uint32_t u8_hi = mla_pos_f32_to_ue8m0_ceil(fmaxf(amax_hi, 1e-30f) * (1.0f / 448.0f));
                    float inv_hi = __uint_as_float((254u - u8_hi) << 23);
                    uint16_t ph01 = __nv_cvt_float2_to_fp8x2(make_float2(q0 * inv_hi, q1 * inv_hi), __NV_SATFINITE, __NV_E4M3);
                    uint16_t ph23 = __nv_cvt_float2_to_fp8x2(make_float2(q2 * inv_hi, q3 * inv_hi), __NV_SATFINITE, __NV_E4M3);
                    uint16_t ph45 = __nv_cvt_float2_to_fp8x2(make_float2(q4 * inv_hi, q5 * inv_hi), __NV_SATFINITE, __NV_E4M3);
                    uint16_t ph67 = __nv_cvt_float2_to_fp8x2(make_float2(q6 * inv_hi, q7 * inv_hi), __NV_SATFINITE, __NV_E4M3);
                    uint32_t pa1 = static_cast<uint32_t>(ph01) | (static_cast<uint32_t>(ph23) << 16);
                    uint32_t pa3 = static_cast<uint32_t>(ph45) | (static_cast<uint32_t>(ph67) << 16);

                    const uint32_t sfa_p = (tid4 & 1) ? u8_hi : u8_lo;
                    constexpr uint32_t SFB_ONE = 0x7F7F7F7Fu;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int dt = b_loc * 4 + nt;
                        const int d_tile_base = d_warp_base + dt * 8;
                        const int d_swz = (d_tile_base ^ (tid4 << 3)) + gid;
                        const uint32_t vb0 = sm.s_v_t[tid4][d_swz];
                        const uint32_t vb1 = sm.s_v_t[4 + tid4][d_swz];
                        mla_sm120_mma_m16n8k32_e4m3_bid(
                            acc_lo[dt][0], acc_lo[dt][1], acc_hi[dt][0], acc_hi[dt][1],
                            pa0, pa1, pa2, pa3, vb0, vb1, sfa_p, SFB_ONE, 0);
                    }
                }
            }
        }
    } else {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        const int sj = (tid & 7) * 2;
        const int d_u32_base = d_warp_base >> 1;
        const int mat = lane >> 3;
        const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
        const int pv_lcol = (mat >> 1) << 2;
        constexpr int ROW_STRIDE = 2 * WG_PER_CTA;
        for (int it = 0; it < eff_tiles; ++it) {
            if (it > 0) __syncthreads();
            const int tile = map_tile(it);
            const int t_start = tile << 4;
            int32_t my_kv = (lane < 16 && (t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
            uint32_t vmask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0));
            if (tid < 16) sm.s_kv_idx[tid] = my_kv;
            if (tid == 0) sm.s_any_valid = (vmask != 0u) ? 1 : 0;
            if (vmask != 0u) {
#pragma unroll
                for (int rb = 0; rb < 16; rb += ROW_STRIDE) {
                    int r = rb + load_r_sub;
                    int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                    uint4* v_dst4 = reinterpret_cast<uint4*>(sm.s_kv[r]);
                    uint2* k_dst2 = reinterpret_cast<uint2*>(sm.s_k_fp8[r]);
                    if (kv_i >= 0) {
                        if (!DUAL_KV || kv_i < window_size) {
                            const uint8_t* row = (DUAL_KV ? win_u8_seq : kv_u8) + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES;
                            uint2 p8 = __ldg(reinterpret_cast<const uint2*>(row + load_c4 * 8));
                            uint8_t u8 = __ldg(row + 512 + (load_c4 >> 2));
                            k_dst2[load_c4] = p8;
                            if ((load_c4 & 3) == 0) sm.s_k_sf[r][load_c4 >> 2] = u8;
                            float sc = ue8m0_to_f32(u8);
                            float2 f0 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(p8.x & 0xFFFFu));
                            float2 f1 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(p8.x >> 16));
                            float2 f2 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(p8.y & 0xFFFFu));
                            float2 f3 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(p8.y >> 16));
                            __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                            __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                            __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
                            __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
                            v_dst4[load_c4] = make_uint4(
                                *reinterpret_cast<const uint32_t*>(&b0),
                                *reinterpret_cast<const uint32_t*>(&b1),
                                *reinterpret_cast<const uint32_t*>(&b2),
                                *reinterpret_cast<const uint32_t*>(&b3));
                        } else {
                            int c = kv_i - window_size;
                            size_t pidx = (comp_page_table != nullptr)
                                ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages + (c >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c & DS_KV_PAGE_MASK))
                                : (static_cast<size_t>(s_slot) * max_comp_len + c);
                            const uint8_t* row = comp_u8 + pidx * DS_COMP_KV_BYTES;
                            uint32_t p4 = __ldg(reinterpret_cast<const uint32_t*>(row + load_c4 * 4));
                            float sc = ds_fp8_e4m3_to_f32(__ldg(row + 256 + (load_c4 >> 1)));
                            float2 f0 = fp4x2_e2m1_to_float2(static_cast<uint8_t>(p4 & 0xFFu));
                            float2 f1 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p4 >> 8) & 0xFFu));
                            float2 f2 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p4 >> 16) & 0xFFu));
                            float2 f3 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p4 >> 24) & 0xFFu));
                            f0.x *= sc; f0.y *= sc; f1.x *= sc; f1.y *= sc;
                            f2.x *= sc; f2.y *= sc; f3.x *= sc; f3.y *= sc;
                            __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                            __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
                            __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
                            __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x, f3.y);
                            v_dst4[load_c4] = make_uint4(
                                *reinterpret_cast<const uint32_t*>(&b0),
                                *reinterpret_cast<const uint32_t*>(&b1),
                                *reinterpret_cast<const uint32_t*>(&b2),
                                *reinterpret_cast<const uint32_t*>(&b3));
                            float amax = fmaxf(
                                fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                            uint32_t u8 = ds_f32_to_ue8m0_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                            float inv_s = __uint_as_float((254u - u8) << 23);
                            uint16_t e01 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                            uint16_t e23 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                            uint16_t e45 = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                            uint16_t e67 = __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3);
                            k_dst2[load_c4] = make_uint2(
                                static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16),
                                static_cast<uint32_t>(e45) | (static_cast<uint32_t>(e67) << 16));
                            if ((load_c4 & 3) == 0) sm.s_k_sf[r][load_c4 >> 2] = static_cast<uint8_t>(u8);
                        }
                    } else {
                        v_dst4[load_c4] = zero4;
                        k_dst2[load_c4] = zero2;
                        if ((load_c4 & 3) == 0) sm.s_k_sf[r][load_c4 >> 2] = 0x7Fu;
                    }
                }
            }
            __syncthreads();

            if (sm.s_any_valid != 0) {
                // 2x Tensor Core QxK via native SM120 MXFP8 m16n8k32.e4m3.e4m3.ue8m0 (only 4 kb iters!)
                uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(&sm.s_k_sf[gid][w_in_g * 4]);
                uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(&sm.s_k_sf[8 + gid][w_in_g * 4]);
                float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    int k_off = d_warp_base + kb * 32 + tid4 * 4;
                    uint32_t kb0_0 = *reinterpret_cast<const uint32_t*>(&sm.s_k_fp8[gid][k_off]);
                    uint32_t kb1_0 = *reinterpret_cast<const uint32_t*>(&sm.s_k_fp8[gid][k_off + 16]);
                    uint32_t kb0_1 = *reinterpret_cast<const uint32_t*>(&sm.s_k_fp8[8 + gid][k_off]);
                    uint32_t kb1_1 = *reinterpret_cast<const uint32_t*>(&sm.s_k_fp8[8 + gid][k_off + 16]);
                    uint16_t bid = static_cast<uint16_t>(kb);
                    mla_sm120_mma_m16n8k32_e4m3_bid(
                        s0_0, s0_1, s0_2, s0_3,
                        qa0[kb], qa1[kb], qa2[kb], qa3[kb], kb0_0, kb1_0, sfa, sfb0, bid);
                    mla_sm120_mma_m16n8k32_e4m3_bid(
                        s1_0, s1_1, s1_2, s1_3,
                        qa0[kb], qa1[kb], qa2[kb], qa3[kb], kb0_1, kb1_1, sfa, sfb1, bid);
                }
                int swz_st = (gid & 2) << 1;
                sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
                sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
                sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
                sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
                __syncthreads();

                int32_t idx0 = sm.s_kv_idx[sj];
                int32_t idx1 = sm.s_kv_idx[sj + 1];
                int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
                float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
                float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
                float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
                float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
                float sc0 = (idx0 >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
                float sc1 = (idx1 >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
                float tmax = fmaxf(sc0, sc1);
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

                float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
                old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
                float new_m = fmaxf(old_m, tmax);
                float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
                float p0 = (idx0 >= 0) ? __expf(sc0 - new_m) : 0.0f;
                float p1 = (idx1 >= 0) ? __expf(sc1 - new_m) : 0.0f;
                float tsum = p0 + p1;
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

                __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
                sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
                if ((tid & 7) == 0) {
                    sm.s_scale_prev[wg][sh] = sp_prev;
                    sm.s_max[wg][sh] = new_m;
                    sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
                }
                __syncthreads();

                // Exact BF16 PxV!
                const uint32_t (*kv_cur)[260] = sm.s_kv;
                float sc_lo = sm.s_scale_prev[wg][gid];
                float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    acc_lo[dt][0] *= sc_lo; acc_lo[dt][1] *= sc_lo;
                    acc_hi[dt][0] *= sc_hi; acc_hi[dt][1] *= sc_hi;
                }
                int p_swz = gid & 4;
                uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
                uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
                uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
                uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    int dt0 = dp * 2;
                    int dt1 = dt0 + 1;
                    uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                    mla_ldmatrix_x4_trans(
                        vb0_0, vb1_0, vb0_1, vb1_1,
                        &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                    mla_mma_m16n8k16_bf16_f32(
                        acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                        pa0, pa1, pa2, pa3,
                        vb0_0, vb1_0,
                        acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                    mla_mma_m16n8k16_bf16_f32(
                        acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                        pa0, pa1, pa2, pa3,
                        vb0_1, vb1_1,
                        acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
                }
            }
        }
    }

    const float sink_lo = __ldg(attn_sink + h_lo);
    const float sink_hi = __ldg(attn_sink + h_hi);
    const float sum_lo = sm.s_sum[wg][gid];
    const float sum_hi = sm.s_sum[wg][gid + 8];
    const float inv_lo = (sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_lo - sm.s_max[wg][gid]))) : 0.0f;
    const float inv_hi = (sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_hi - sm.s_max[wg][gid + 8]))) : 0.0f;

    const float* cs_epilogue = nullptr;
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            cs_epilogue = cos_sin + static_cast<size_t>(pos_ids[m_idx]) * rope_dim;
        }
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        float l0 = acc_lo[dt][0] * inv_lo;
        float l1 = acc_lo[dt][1] * inv_lo;
        float h0 = acc_hi[dt][0] * inv_hi;
        float h1 = acc_hi[dt][1] * inv_hi;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3 && dt >= 8) {
                int rp = (dt - 8) * 4 + tid4;
                float c = __ldg(cs_epilogue + rp * 2);
                float s = __ldg(cs_epilogue + rp * 2 + 1);
                float rl0 = l0 * c + l1 * s;
                float rl1 = -l0 * s + l1 * c;
                float rh0 = h0 * c + h1 * s;
                float rh1 = -h0 * s + h1 * c;
                l0 = rl0; l1 = rl1; h0 = rh0; h1 = rh1;
            }
        }
        acc_lo[dt][0] = l0; acc_lo[dt][1] = l1;
        acc_hi[dt][0] = h0; acc_hi[dt][1] = h1;
    }

    mla_emit_warp_128d<OUT_FMT>(
        acc_lo, acc_hi, true, true, m_idx, m_idx, h_lo, h_hi,
        d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
}

struct alignas(16) MlaWgKv32Smem {
    alignas(16) uint32_t s_kv[3][32][260];
    alignas(16) float2   s_scores[4][4][16][16];
    uint32_t s_p[4][16][16];
    float    s_max[4][16];
    float    s_sum[4][16];
    float    s_scale_prev[4][16];
    int32_t  s_kv_idx[3][32];
    int      s_any_valid[3];
};

template <bool FUSED_ROPE, int OUT_FMT, bool DUAL_KV, bool QKV = false>
__global__ void __launch_bounds__(512, 1)
sparse_mla_tc_fused_kv32_kernel(
    const uint16_t* q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaWgKv32Smem*>(smem_raw);

    const int hblk = blockIdx.x;
    const int m_idx = blockIdx.y;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int w_in_g = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = (hblk * 4 + wg) * 16;
    const int d_warp_base = w_in_g * 128;

    const int n_tiles = (topk + 31) >> 5;
    if (tid < 64) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * 512;
            comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
            if (comp_page_table != nullptr) {
                comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
            }
        }
    }

    const int load_r_sub = tid >> 6; // 0..7
    const int load_c4 = tid & 63;    // 0..63
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 5;
        int32_t my_kv = ((t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, my_kv >= 0);
        if (tid < 32) sm.s_kv_idx[buf][tid] = my_kv;
        if (tid == 0) sm.s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        if (vmask != 0u) {
#pragma unroll
            for (int rb = 0; rb < 32; rb += 8) {
                int r = rb + load_r_sub;
                int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                if (kv_i >= 0) {
                    if constexpr (QKV) {
                        if constexpr (DUAL_KV) {
                            if (kv_i < window_size) {
                                dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                    win_u8_seq + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                            } else {
                                dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(
                                    ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i - window_size), load_c4);
                            }
                        } else {
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                kv_u8 + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                        }
                    } else {
                        const uint16_t* kv_ptr;
                        if constexpr (DUAL_KV) {
                            kv_ptr = (kv_i < window_size)
                                ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                                : (comp_kv_seq + static_cast<size_t>(kv_i - window_size) * 512);
                        } else {
                            kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                        }
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    }
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
        if constexpr (!QKV) mla_cp_async_commit();
    };

    if (n_tiles > 0) prefetch_tile(0, 0);
    if (n_tiles > 1) prefetch_tile(1, 1);

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            int pos = pos_ids[m_idx];
            const float* cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
                uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
                uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
                if (ks >= 4) {
                    int p0 = (ks - 4) * 8 + tid4;
                    int p1 = p0 + 4;
                    float c0 = __ldg(cs_ptr + p0 * 2);
                    float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                    float c1 = __ldg(cs_ptr + p1 * 2);
                    float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                    a0 = mla_apply_rope_u32(a0, c0, s0);
                    a1 = mla_apply_rope_u32(a1, c0, s0);
                    a2 = mla_apply_rope_u32(a2, c1, s1);
                    a3 = mla_apply_rope_u32(a3, c1, s1);
                }
                qa0[ks] = a0; qa1[ks] = a1; qa2[ks] = a2; qa3[ks] = a3;
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
                qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
                qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
            }
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
            qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
            qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
            qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
        }
    }

    float acc_lo[16][2];
    float acc_hi[16][2];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_lo[dt][0] = 0.0f; acc_lo[dt][1] = 0.0f;
        acc_hi[dt][0] = 0.0f; acc_hi[dt][1] = 0.0f;
    }

    const int sh = (tid >> 3) & 15;
    const int c2 = tid & 7;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    for (int tile = 0; tile < n_tiles; ++tile) {
        int cur_buf = tile % 3;
        if (tile + 2 < n_tiles) {
            if (tile > 0) __syncthreads();
            prefetch_tile(tile + 2, (tile + 2) % 3);
            if constexpr (!QKV) mla_cp_async_wait<2>();
        } else if (tile + 1 < n_tiles) {
            if constexpr (!QKV) mla_cp_async_wait<1>();
        } else {
            if constexpr (!QKV) mla_cp_async_wait<0>();
        }
        __syncthreads();

        if (sm.s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

#pragma unroll 1
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                const uint32_t (*kv_sub)[260] = kv_cur + k_sub * 16;
                float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                    mla_ldmatrix_x4(
                        kb0_0, kb1_0, kb0_1, kb1_1,
                        &kv_sub[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                    mla_mma_m16n8k16_bf16_f32(
                        s0_0, s0_1, s0_2, s0_3,
                        qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                        kb0_0, kb1_0,
                        s0_0, s0_1, s0_2, s0_3);
                    mla_mma_m16n8k16_bf16_f32(
                        s1_0, s1_1, s1_2, s1_3,
                        qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                        kb0_1, kb1_1,
                        s1_0, s1_1, s1_2, s1_3);
                }
                int cb = k_sub * 8;
                int swz_st = ((gid & 1) << 3) | ((gid & 2) << 1);
                sm.s_scores[wg][w_in_g][gid][(cb + tid4) ^ swz_st] = make_float2(s0_0, s0_1);
                sm.s_scores[wg][w_in_g][gid + 8][(cb + tid4) ^ swz_st] = make_float2(s0_2, s0_3);
                sm.s_scores[wg][w_in_g][gid][(cb + 4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
                sm.s_scores[wg][w_in_g][gid + 8][(cb + 4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            }
            __syncthreads();

            int sj = c2 * 2;
            int swz_ld = ((sh & 1) << 3) | ((sh & 2) << 1);
            int c2_swz0 = c2 ^ swz_ld;
            int c2_swz1 = (8 + c2) ^ swz_ld;
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz0];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz0];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz0];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz0];
            float sc0 = (sm.s_kv_idx[cur_buf][sj] >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = (sm.s_kv_idx[cur_buf][sj + 1] >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            sv0 = sm.s_scores[wg][0][sh][c2_swz1];
            sv1 = sm.s_scores[wg][1][sh][c2_swz1];
            sv2 = sm.s_scores[wg][2][sh][c2_swz1];
            sv3 = sm.s_scores[wg][3][sh][c2_swz1];
            float sc2 = (sm.s_kv_idx[cur_buf][16 + sj] >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc3 = (sm.s_kv_idx[cur_buf][16 + sj + 1] >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = (c2 == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0 = (sc0 > -1e29f) ? __expf(sc0 - new_m) : 0.0f;
            float p1 = (sc1 > -1e29f) ? __expf(sc1 - new_m) : 0.0f;
            float p2_v = (sc2 > -1e29f) ? __expf(sc2 - new_m) : 0.0f;
            float p3 = (sc3 > -1e29f) ? __expf(sc3 - new_m) : 0.0f;
            float tsum = (p0 + p1) + (p2_v + p3);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 pk0 = __floats2bfloat162_rn(p0, p1);
            __nv_bfloat162 pk1 = __floats2bfloat162_rn(p2_v, p3);
            int p_st_swz = ((sh & 2) << 2) | (sh & 4);
            sm.s_p[wg][sh][c2 ^ p_st_swz] = *reinterpret_cast<const uint32_t*>(&pk0);
            sm.s_p[wg][sh][(8 + c2) ^ p_st_swz] = *reinterpret_cast<const uint32_t*>(&pk1);
            if (c2 == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo;
                acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi;
                acc_hi[dt][1] *= sc_hi;
            }

            int p_ld_swz = ((gid & 2) << 2) | (gid & 4);
#pragma unroll 1
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                int pb = k_sub * 8;
                uint32_t pa0 = sm.s_p[wg][gid][(pb + tid4) ^ p_ld_swz];
                uint32_t pa1 = sm.s_p[wg][gid + 8][(pb + tid4) ^ p_ld_swz];
                uint32_t pa2 = sm.s_p[wg][gid][(pb + 4 + tid4) ^ p_ld_swz];
                uint32_t pa3 = sm.s_p[wg][gid + 8][(pb + 4 + tid4) ^ p_ld_swz];
                const uint32_t (*kv_sub)[260] = kv_cur + k_sub * 16;
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    int dt0 = dp * 2;
                    int dt1 = dt0 + 1;
                    uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                    mla_ldmatrix_x4_trans(
                        vb0_0, vb1_0, vb0_1, vb1_1,
                        &kv_sub[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                    mla_mma_m16n8k16_bf16_f32(
                        acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                        pa0, pa1, pa2, pa3,
                        vb0_0, vb1_0,
                        acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                    mla_mma_m16n8k16_bf16_f32(
                        acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                        pa0, pa1, pa2, pa3,
                        vb0_1, vb1_1,
                        acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
                }
            }
        }
    }

    const float sink_lo = __ldg(attn_sink + h_lo);
    const float sink_hi = __ldg(attn_sink + h_hi);
    const float sum_lo = sm.s_sum[wg][gid];
    const float sum_hi = sm.s_sum[wg][gid + 8];
    const float inv_lo = (sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_lo - sm.s_max[wg][gid]))) : 0.0f;
    const float inv_hi = (sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_hi - sm.s_max[wg][gid + 8]))) : 0.0f;

    const float* cs_epilogue = nullptr;
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            cs_epilogue = cos_sin + static_cast<size_t>(pos_ids[m_idx]) * rope_dim;
        }
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        float l0 = acc_lo[dt][0] * inv_lo;
        float l1 = acc_lo[dt][1] * inv_lo;
        float h0 = acc_hi[dt][0] * inv_hi;
        float h1 = acc_hi[dt][1] * inv_hi;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3 && dt >= 8) {
                int rp = (dt - 8) * 4 + tid4;
                float c = __ldg(cs_epilogue + rp * 2);
                float s = __ldg(cs_epilogue + rp * 2 + 1);
                float rl0 = l0 * c + l1 * s;
                float rl1 = -l0 * s + l1 * c;
                float rh0 = h0 * c + h1 * s;
                float rh1 = -h0 * s + h1 * c;
                l0 = rl0; l1 = rl1; h0 = rh0; h1 = rh1;
            }
        }
        acc_lo[dt][0] = l0; acc_lo[dt][1] = l1;
        acc_hi[dt][0] = h0; acc_hi[dt][1] = h1;
    }

    mla_emit_warp_128d<OUT_FMT>(
        acc_lo, acc_hi, true, true, m_idx, m_idx, h_lo, h_hi,
        d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
}


static inline int choose_mla_64h_splits(int sub_m, int topk) {
    const int n_tiles = (topk + 15) >> 4;
    const int max_sp = min(32, MLA_MAX_TOTAL_SPLITS / max(1, sub_m));
    // Wave 45A / Wave 56B: `sparse_mla_tc_splitkv_64h_stage1_kernel` runs strictly 1 CTA/SM (512t, ~96 regs/t).
    // Fit `sp * sub_m <= 188` (floor, not ceil!) to eliminate the 192-CTA wave-2 straggler tail at
    // `sub_m in {12, 16, 24, 32, 48}`, keep >= 3 tiles/split when `n_tiles >= 6` to avoid 1-2 tile
    // `split_o` blowup, and shrink `sp` to the smallest split count with identical `tiles_per_sp`.
    const int max_useful_sp = (n_tiles >= 6) ? max(1, n_tiles / 3) : n_tiles;
    const int sm_fit_sp = max(1, 188 / max(1, sub_m));
    const int sp_fit = max(1, min(max_useful_sp, min(max_sp, sm_fit_sp)));
    const int tiles_per_sp = (n_tiles + sp_fit - 1) / sp_fit;
    return max(1, (n_tiles + tiles_per_sp - 1) / tiles_per_sp);
}

static inline int choose_mla_splits(int m, int n_heads, int topk) {
    int n_tiles = (topk + 15) >> 4;
    int n_hgrp = max(1, n_heads >> 4);
    int max_sp = min(32, MLA_MAX_TOTAL_SPLITS / max(1, m));
    if (n_hgrp == 1 && m >= 2 && m <= 16) {
        int ov = mla_16h_max_sp_override();
        if (ov > 0) {
            max_sp = min(max_sp, ov);
        } else if (m >= 5 && m <= 8) {
            // Wave 70C-2A: Lift `m=5..8` max_sp from 10 to `mla_lowm_max_sp()` (default 16; 10 = legacy)
            // so `b=5..8` dual-KV layers saturate 60..112+ SMs instead of 50..80 SMs.
            // Capacity check: `m * 16 * 16 * 512 * 4 <= 4 MiB` vs `MLA_MAX_TOTAL_SPLITS=768` (`96 MiB`).
            max_sp = min(max_sp, mla_lowm_max_sp());
        } else if (m >= 9) {
            // Wave 52D: Keep `sp <= 10` on `m=9..16`.
            max_sp = min(max_sp, 10);
        }
    }
    int base_ctas = max(1, m) * n_hgrp;
    if (n_hgrp == 1 || m <= 2) {
        if (n_tiles == 40) {
            static constexpr int kDivs40[] = {40, 20, 14, 10, 8, 5, 4, 2, 1};
            for (int d : kDivs40) {
                if (d <= max_sp && d * base_ctas <= 188) return d;
            }
            return 1;
        }
        if (n_tiles == 24) {
            // Wave 45A: Short-context `topk = 384` (24 tiles on L2..L19 in ctx_bucket 0):
            // start at `12` (exact 2 tiles/CTA, 4x-unrolled merge) to avoid 1-tile `split_o` overhead.
            static constexpr int kDivs24[] = {12, 8, 6, 4, 3, 2, 1};
            for (int d : kDivs24) {
                if (d <= max_sp && d * base_ctas <= 188) return d;
            }
            return 1;
        }
        if (n_tiles == 8) {
            static constexpr int kDivs8[] = {8, 4, 2, 1};
            for (int d : kDivs8) {
                if (d <= max_sp && d * base_ctas <= 188) return d;
            }
            return 1;
        }
    }
    int want_sp = (188 + base_ctas - 1) / base_ctas;
    int max_useful_sp = (n_tiles >= 16) ? (n_tiles >> 1) : n_tiles;
    int sp = max(1, min(max_useful_sp, min(max_sp, want_sp)));
    int tiles_per_sp = (n_tiles + sp - 1) / sp;
    return max(1, (n_tiles + tiles_per_sp - 1) / tiles_per_sp);
}

#ifdef DS_ENABLE_TCGEN05
// =============================================================================
// Blackwell SM103 native tcgen05 BF16 FlashMLA (KV_TILE=128, M=128 QK & PV)
//
// Transposes QK^T into S^T[128 keys, 64 heads] = K[128, 512] @ Q[64, 512]^T
// and PV into O[512 dims, 64 heads] += V[512, 128] @ P[128, 64] so BOTH QK
// and PV run at full M=128 Blackwell tcgen05.mma.cta_group::1.kind::f16
// throughput (5 tiles for topk=640 vs 20 tiles in kv32). Overlaps next-tile
// KV pointer precomputation behind QK MMA and next-tile half0 cp.async behind
// PV half1, with zero-BSSY batched softmax and hardware cvt.e4m3x2 epilogue.
// =============================================================================

__device__ __forceinline__ uint32_t mla_tc5_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mla_tc5_cp16(void* s, const void* g) {
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(mla_tc5_u32(s)), "l"(g));
}

__device__ __forceinline__ uint64_t mla_tc5_sdesc(uint32_t a, uint32_t lbo, uint32_t sbo) {
    return ((uint64_t)((a & 0x3FFFFu) >> 4))
         | (((uint64_t)((lbo & 0x3FFFFu) >> 4)) << 16)
         | (((uint64_t)((sbo & 0x3FFFFu) >> 4)) << 32)
         | (1ULL << 46);
}

__device__ __forceinline__ uint32_t mla_tc5_idesc(int m_dim, int n_dim, int tA, int tB) {
    return (1u << 4) | (1u << 7) | (1u << 10)
         | ((uint32_t)(tA & 1) << 15)
         | ((uint32_t)(tB & 1) << 16)
         | ((uint32_t)((n_dim >> 3) & 63) << 17)
         | ((uint32_t)((m_dim >> 4) & 31) << 24);
}

__device__ __forceinline__ void mla_tc5_mbar_init(uint32_t a, uint32_t c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c));
}

__device__ __forceinline__ void mla_tc5_mbar_wait(uint32_t a, uint32_t ph) {
    asm volatile(
        "{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
        :: "r"(a), "r"(ph) : "memory");
}

__device__ __forceinline__ void mla_tc5_mma(uint32_t d, uint64_t da, uint64_t db, uint32_t id, int en) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
        :: "r"(d), "l"(da), "l"(db), "r"(id), "r"(en));
}

__device__ __forceinline__ void mla_tc5_commit(uint32_t a) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void mla_tc5_ld16(float o[16], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3]),
          "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7]),
          "=f"(o[8]), "=f"(o[9]), "=f"(o[10]), "=f"(o[11]),
          "=f"(o[12]), "=f"(o[13]), "=f"(o[14]), "=f"(o[15])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void mla_tc5_ld32(float o[32], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3]),
          "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7]),
          "=f"(o[8]), "=f"(o[9]), "=f"(o[10]), "=f"(o[11]),
          "=f"(o[12]), "=f"(o[13]), "=f"(o[14]), "=f"(o[15]),
          "=f"(o[16]), "=f"(o[17]), "=f"(o[18]), "=f"(o[19]),
          "=f"(o[20]), "=f"(o[21]), "=f"(o[22]), "=f"(o[23]),
          "=f"(o[24]), "=f"(o[25]), "=f"(o[26]), "=f"(o[27]),
          "=f"(o[28]), "=f"(o[29]), "=f"(o[30]), "=f"(o[31])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void mla_tc5_st16(const float in[16], uint32_t a) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};\n"
        :: "r"(a),
           "f"(in[0]), "f"(in[1]), "f"(in[2]), "f"(in[3]),
           "f"(in[4]), "f"(in[5]), "f"(in[6]), "f"(in[7]),
           "f"(in[8]), "f"(in[9]), "f"(in[10]), "f"(in[11]),
           "f"(in[12]), "f"(in[13]), "f"(in[14]), "f"(in[15]));
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ float mla_tc5_redux_max(float v) {
    float r;
    asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;\n" : "=f"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ float mla_tc5_redux_maxabs(float v) {
    float r;
    asm volatile("redux.sync.max.abs.f32 %0, %1, 0xffffffff;\n" : "=f"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ float mla_tc5_ex2_ftz(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint16_t mla_tc5_cvt_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(b), "f"(a));
    return out;
}

__device__ __forceinline__ uint32_t mla_tc5_apply_rope_u32(uint32_t u, float c, float s) {
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f = __bfloat1622float2(b);
    __nv_bfloat162 o = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
    return *reinterpret_cast<const uint32_t*>(&o);
}

static constexpr uint32_t MLA_TC5_Q64_LBO = 65 * 16;    // 1040 B
static constexpr uint32_t MLA_TC5_KV128_LBO = 129 * 16; // 2064 B
static constexpr float MLA_TC5_LOG2E = 1.44269504088896340736f;

struct alignas(128) MlaTc5Kv128Smem {
    uint16_t s_q[64][65][8];       // 66,560 B
    uint16_t s_kv[64][129][8];     // 132,096 B
    uint16_t s_p[16][65][8];       // 16,640 B
    const void* s_ptr[128];        // 1,024 B
    uint8_t  s_valid[2][128];      // 256 B (0=invalid, 1=win_kv, 2=comp_kv; double-buffered)
    float    s_lw_max[4][64];      // 1,024 B
    float    s_lw_sum[4][64];      // 1,024 B
    float    s_max[64];            // 256 B
    float    s_new_max[64];        // 256 B
    float    s_sum[64];            // 256 B
    float    s_sp_prev[64];        // 256 B
    float    s_inv_sum[64];        // 256 B
    uint32_t s_any_valid[2][4];    // 32 B (double-buffered, race-free)
    uint64_t mbar_qk;
    uint64_t mbar_dc[4];
    uint32_t tmem_base;
};

template <bool QKV = false>
__global__ void __launch_bounds__(512, 1)
sparse_mla_tc5_kv128_m128_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m, int n_heads, int rope_dim, int o_groups,
    int window_size, int max_comp_len, int topk, float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& sm = *reinterpret_cast<MlaTc5Kv128Smem*>(raw);
    const int hblk = blockIdx.x, m_idx = blockIdx.y, h_base = hblk * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, lw = warp & 3;

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(mla_tc5_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        mla_tc5_mbar_init(mla_tc5_u32(&sm.mbar_qk), 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) mla_tc5_mbar_init(mla_tc5_u32(&sm.mbar_dc[i]), 1);
    }
    if (tid < 64) { sm.s_max[tid] = -1e30f; sm.s_sum[tid] = 0.0f; }

    int seq_slot = seq_slots[m_idx];
    const uint16_t* win_seq = reinterpret_cast<const uint16_t*>(kv_bf16_raw) + (size_t)seq_slot * window_size * 512;
    const uint16_t* comp_seq = comp_kv_base_raw ? (reinterpret_cast<const uint16_t*>(comp_kv_base_raw) + (size_t)seq_slot * max_comp_len * 512) : nullptr;
    const uint8_t* win_u8_seq = reinterpret_cast<const uint8_t*>(kv_bf16_raw) + (size_t)seq_slot * window_size * DS_WIN_KV_BYTES;
    const uint8_t* comp_u8_base = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint8_t* comp_u8_seq = comp_kv_base_raw ? (comp_u8_base + (size_t)seq_slot * max_comp_len * DS_COMP_KV_BYTES) : nullptr;
    const int32_t* comp_pt_row = (comp_kv_base_raw && comp_page_table)
        ? (comp_page_table + (size_t)seq_slot * comp_max_pages)
        : nullptr;
    const int32_t* idx_row = topk_idxs + (size_t)m_idx * topk;
    const int n_tiles = (topk + 127) >> 7;

    auto resolve_kv_ptr = [&](int32_t kv_i, const void*& out_p, uint8_t& out_tag) {
        if (kv_i < 0) {
            out_p = nullptr;
            out_tag = 0;
        } else if (kv_i < window_size) {
            out_p = QKV
                ? static_cast<const void*>(win_u8_seq + (size_t)kv_i * DS_WIN_KV_BYTES)
                : static_cast<const void*>(win_seq + (size_t)kv_i * 512);
            out_tag = 1;
        } else {
            out_p = QKV
                ? static_cast<const void*>(ds_attn_comp_row_u8(comp_u8_base, comp_pt_row, comp_u8_seq, kv_i - window_size))
                : static_cast<const void*>(comp_seq + (size_t)(kv_i - window_size) * 512);
            out_tag = 2;
        }
    };

    if (tid < 128) {
        int32_t kv_i = (tid < topk) ? __ldg(idx_row + tid) : -1;
        const void* p = nullptr;
        uint8_t tag = 0;
        resolve_kv_ptr(kv_i, p, tag);
        sm.s_ptr[tid] = p;
        sm.s_valid[0][tid] = tag;
        uint32_t any_w = __any_sync(0xFFFFFFFFu, kv_i >= 0);
        if (lane == 0) sm.s_any_valid[0][warp] = any_w;
    }

    // Issue ALL 64 d_blks of Q via non-blocking cp.async FIRST (including RoPE dims 56..63!),
    // sync s_ptr immediately (zero synchronous __ldg stalls!), then issue Tile 0 KV quarters
    // in parallel and apply Q RoPE in SMEM while Tile 0 KV streams from HBM/L2!
    const int r_sub = tid >> 6; // 0..7
    const int d_blk = tid & 63; // 0..63
    const int d_off = d_blk * 8;
    const float* cs_ptr = cos_sin + (size_t)pos_ids[m_idx] * rope_dim;
    const uint16_t* q_tok = q_bf16 + ((size_t)m_idx * n_heads + h_base) * 512;
    #pragma unroll
    for (int rb = 0; rb < 64; rb += 8) {
        mla_tc5_cp16(&sm.s_q[d_blk][rb + r_sub][0], q_tok + (rb + r_sub) * 512 + d_off);
    }
    mla_cp_async_commit();
    __syncthreads();

    // 4-quarter D-dimension KV loader: 512 threads load 16 d_blks x 128 rows = 32 KiB (128B coalesced)
    const int q_d = tid & 15;
    const int q_r = tid >> 4;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    auto load_dc = [&](int dc, int buf_idx) {
        int db = dc * 16 + q_d;
        int dof = db * 8;
        #pragma unroll
        for (int rb = 0; rb < 128; rb += 32) {
            int r = rb + q_r;
            const void* p = sm.s_ptr[r];
            if (p != nullptr) {
                if constexpr (QKV) {
                    uint8_t tag = sm.s_valid[buf_idx][r];
                    const uint8_t* pu8 = reinterpret_cast<const uint8_t*>(p);
                    *reinterpret_cast<uint4*>(&sm.s_kv[db][r][0]) = (tag == 1)
                        ? ds_load_win_mxfp8_as_bf16x8(pu8, db)
                        : ds_load_comp_fp4_as_bf16x8(pu8, db);
                } else {
                    mla_tc5_cp16(&sm.s_kv[db][r][0], reinterpret_cast<const uint16_t*>(p) + dof);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.s_kv[db][r][0]) = zero4;
            }
        }
        if constexpr (!QKV) mla_cp_async_commit();
    };

    uint32_t cur_any = (n_tiles > 0)
        ? (sm.s_any_valid[0][0] | sm.s_any_valid[0][1] | sm.s_any_valid[0][2] | sm.s_any_valid[0][3])
        : 0u;
    if (cur_any) {
        load_dc(0, 0);
        load_dc(1, 0);
        load_dc(2, 0);
        load_dc(3, 0);
    }
    if constexpr (QKV) {
        mla_cp_async_wait<0>(); // wait for s_q cp.async
    } else if (cur_any) {
        mla_cp_async_wait<4>();
    } else {
        mla_cp_async_wait<0>();
    }
    if (d_blk >= 56) {
        int rp_base = (d_blk - 56) * 4;
        float c0 = __ldg(cs_ptr + (rp_base + 0) * 2), s0 = __ldg(cs_ptr + (rp_base + 0) * 2 + 1);
        float c1 = __ldg(cs_ptr + (rp_base + 1) * 2), s1 = __ldg(cs_ptr + (rp_base + 1) * 2 + 1);
        float c2 = __ldg(cs_ptr + (rp_base + 2) * 2), s2 = __ldg(cs_ptr + (rp_base + 2) * 2 + 1);
        float c3 = __ldg(cs_ptr + (rp_base + 3) * 2), s3 = __ldg(cs_ptr + (rp_base + 3) * 2 + 1);
        #pragma unroll
        for (int rb = 0; rb < 64; rb += 8) {
            int h = rb + r_sub;
            uint4 qv = *reinterpret_cast<const uint4*>(&sm.s_q[d_blk][h][0]);
            qv.x = mla_tc5_apply_rope_u32(qv.x, c0, s0);
            qv.y = mla_tc5_apply_rope_u32(qv.y, c1, s1);
            qv.z = mla_tc5_apply_rope_u32(qv.z, c2, s2);
            qv.w = mla_tc5_apply_rope_u32(qv.w, c3, s3);
            *reinterpret_cast<uint4*>(&sm.s_q[d_blk][h][0]) = qv;
        }
    }
    __syncthreads();

    const uint32_t tmem = sm.tmem_base;
    const uint32_t warp_row_tmem = tmem + ((uint32_t)(lw * 32) << 16);
    const uint32_t my_o_tmem = warp_row_tmem + (uint32_t)(wg * 64);
    const uint32_t id_qk = mla_tc5_idesc(128, 64, 0, 0);
    const uint32_t id_pv = mla_tc5_idesc(128, 64, 1, 0);
    const float scale_log2 = softmax_scale * MLA_TC5_LOG2E;

    uint32_t ph_qk = 0, ph_dc[4] = {0, 0, 0, 0};
    bool has_accum = false;

    const int r_key = lw * 32 + lane;
    const int p_kblk = r_key >> 3;
    const int p_e2 = (r_key & 7) >> 1;
    const bool is_even = ((lane & 1) == 0);
    // Exact butterfly reduce-scatter head index for lane 0..15:
    // bit3=(lane&1), bit2=(lane&2)>>1, bit1=(lane&4)>>2, bit0=(lane&8)>>3
    const int bfly_h = ((lane & 1) << 3) | ((lane & 2) << 1) | ((lane & 4) >> 1) | ((lane & 8) >> 3);
    const int h_half = wg * 16 + (is_even ? 0 : 8);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int cur_b = tile & 1;
        const int nxt_b = cur_b ^ 1;
        if (!cur_any) {
            if (tile + 1 < n_tiles) {
                if (tid < 128) {
                    int nt = ((tile + 1) << 7) + tid;
                    int32_t kv_i = (nt < topk) ? __ldg(idx_row + nt) : -1;
                    const void* p = nullptr;
                    uint8_t tag = 0;
                    resolve_kv_ptr(kv_i, p, tag);
                    sm.s_ptr[tid] = p;
                    sm.s_valid[nxt_b][tid] = tag;
                    uint32_t any_w = __any_sync(0xFFFFFFFFu, kv_i >= 0);
                    if (lane == 0) sm.s_any_valid[nxt_b][warp] = any_w;
                }
                __syncthreads();
                cur_any = sm.s_any_valid[nxt_b][0] | sm.s_any_valid[nxt_b][1]
                        | sm.s_any_valid[nxt_b][2] | sm.s_any_valid[nxt_b][3];
                if (cur_any) {
                    load_dc(0, nxt_b);
                    load_dc(1, nxt_b);
                    load_dc(2, nxt_b);
                    load_dc(3, nxt_b);
                }
            }
            continue;
        }
        if constexpr (!QKV) mla_cp_async_wait<0>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        const bool cur_r_valid = (sm.s_valid[cur_b][r_key] != 0);

        if (tid == 0) {
            #pragma unroll
            for (int ks = 0; ks < 32; ++ks) {
                mla_tc5_mma(tmem + 256u,
                    mla_tc5_sdesc(mla_tc5_u32(sm.s_kv[ks * 2]), MLA_TC5_KV128_LBO, 128),
                    mla_tc5_sdesc(mla_tc5_u32(sm.s_q[ks * 2]), MLA_TC5_Q64_LBO, 128),
                    id_qk, (ks > 0) ? 1 : 0);
            }
            mla_tc5_commit(mla_tc5_u32(&sm.mbar_qk));
        }
        if (tile + 1 < n_tiles && warp >= 4 && warp < 8) {
            int k_i = (warp - 4) * 32 + lane;
            int nt = ((tile + 1) << 7) + k_i;
            int32_t kv_i = (nt < topk) ? __ldg(idx_row + nt) : -1;
            const void* p = nullptr;
            uint8_t tag = 0;
            resolve_kv_ptr(kv_i, p, tag);
            sm.s_ptr[k_i] = p;
            sm.s_valid[nxt_b][k_i] = tag;
            uint32_t any_w = __any_sync(0xFFFFFFFFu, kv_i >= 0);
            if (lane == 0) sm.s_any_valid[nxt_b][warp - 4] = any_w;
        }
        mla_tc5_mbar_wait(mla_tc5_u32(&sm.mbar_qk), ph_qk);
        ph_qk ^= 1u;
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // Unscaled redux_max + FMA ex2 + symmetric 16-SHFL butterfly softmax (5x fewer SHFLs, 2x fewer STS.32!)
        float sv[16];
        mla_tc5_ld16(sv, warp_row_tmem + 256u + (uint32_t)(wg * 16));
        float wmax[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = cur_r_valid ? sv[j] : -1e34f;
            sv[j] = v;
            wmax[j] = mla_tc5_redux_max(v);
        }
        if (lane == 0) {
            #pragma unroll
            for (int g = 0; g < 16; g += 4) {
                *reinterpret_cast<float4*>(&sm.s_lw_max[lw][wg * 16 + g]) = make_float4(
                    fmaxf(-1e30f, wmax[g + 0] * scale_log2),
                    fmaxf(-1e30f, wmax[g + 1] * scale_log2),
                    fmaxf(-1e30f, wmax[g + 2] * scale_log2),
                    fmaxf(-1e30f, wmax[g + 3] * scale_log2));
            }
        }
        asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1));

        float nm[16];
        #pragma unroll
        for (int g4 = 0; g4 < 16; g4 += 4) {
            int h = wg * 16 + g4;
            float4 a0 = *reinterpret_cast<const float4*>(&sm.s_lw_max[0][h]);
            float4 a1 = *reinterpret_cast<const float4*>(&sm.s_lw_max[1][h]);
            float4 a2 = *reinterpret_cast<const float4*>(&sm.s_lw_max[2][h]);
            float4 a3 = *reinterpret_cast<const float4*>(&sm.s_lw_max[3][h]);
            float4 om = *reinterpret_cast<const float4*>(&sm.s_max[h]);
            nm[g4 + 0] = fmaxf(om.x, fmaxf(fmaxf(a0.x, a1.x), fmaxf(a2.x, a3.x)));
            nm[g4 + 1] = fmaxf(om.y, fmaxf(fmaxf(a0.y, a1.y), fmaxf(a2.y, a3.y)));
            nm[g4 + 2] = fmaxf(om.z, fmaxf(fmaxf(a0.z, a1.z), fmaxf(a2.z, a3.z)));
            nm[g4 + 3] = fmaxf(om.w, fmaxf(fmaxf(a0.w, a1.w), fmaxf(a2.w, a3.w)));
        }
        if (lw == 0 && lane < 16) {
            int h = wg * 16 + lane;
            float tmax = fmaxf(fmaxf(sm.s_lw_max[0][h], sm.s_lw_max[1][h]),
                               fmaxf(sm.s_lw_max[2][h], sm.s_lw_max[3][h]));
            float old_m = sm.s_max[h];
            float new_m = fmaxf(old_m, tmax);
            sm.s_new_max[h] = new_m;
            sm.s_sp_prev[h] = (old_m <= -1e29f) ? 0.0f : ((new_m == old_m) ? 1.0f : mla_tc5_ex2_ftz(old_m - new_m));
        }

        float p[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            p[j] = cur_r_valid ? mla_tc5_ex2_ftz(fmaf(sv[j], scale_log2, -nm[j])) : 0.0f;
        }
        // Symmetric 32-lane active exchange: 8 SHFLs (vs 16), 8 BF16 packs & 8 STS.32 (vs 16), zero branch divergence
        float s8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, is_even ? p[8 + j] : p[j], 1);
            float v_lo = is_even ? p[j] : peer;
            float v_hi = is_even ? peer : p[8 + j];
            __nv_bfloat162 pb = __floats2bfloat162_rn(v_lo, v_hi);
            *reinterpret_cast<uint32_t*>(&sm.s_p[p_kblk][h_half + j][p_e2 * 2]) = *reinterpret_cast<const uint32_t*>(&pb);
            s8[j] = v_lo + v_hi;
        }
        // 8-SHFL butterfly reduce-scatter across 32 lanes (vs 64 SHFLs!)
        float s4[4];
        bool b1 = (lane & 2) != 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s4[j] = (b1 ? s8[4 + j] : s8[j]) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? s8[j] : s8[4 + j], 2);
        }
        float s2[2];
        bool b2 = (lane & 4) != 0;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            s2[j] = (b2 ? s4[2 + j] : s4[j]) + __shfl_xor_sync(0xFFFFFFFFu, b2 ? s4[j] : s4[2 + j], 4);
        }
        bool b3 = (lane & 8) != 0;
        float s1 = (b3 ? s2[1] : s2[0]) + __shfl_xor_sync(0xFFFFFFFFu, b3 ? s2[0] : s2[1], 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
        if (lane < 16) sm.s_lw_sum[lw][wg * 16 + bfly_h] = s1;

        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (tid < 64) {
            float tsum = (sm.s_lw_sum[0][tid] + sm.s_lw_sum[1][tid]) + (sm.s_lw_sum[2][tid] + sm.s_lw_sum[3][tid]);
            sm.s_max[tid] = sm.s_new_max[tid];
            sm.s_sum[tid] = sm.s_sum[tid] * sm.s_sp_prev[tid] + tsum;
        }
        uint32_t next_any = (tile + 1 < n_tiles)
            ? (sm.s_any_valid[nxt_b][0] | sm.s_any_valid[nxt_b][1]
             | sm.s_any_valid[nxt_b][2] | sm.s_any_valid[nxt_b][3])
            : 0u;
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        if (has_accum) {
            bool any_r = false;
            #pragma unroll
            for (int h0 = 0; h0 < 64; h0 += 16) {
                float4 sp0 = *reinterpret_cast<const float4*>(&sm.s_sp_prev[h0 + 0]);
                float4 sp1 = *reinterpret_cast<const float4*>(&sm.s_sp_prev[h0 + 4]);
                float4 sp2 = *reinterpret_cast<const float4*>(&sm.s_sp_prev[h0 + 8]);
                float4 sp3 = *reinterpret_cast<const float4*>(&sm.s_sp_prev[h0 + 12]);
                bool ns = (sp0.x != 1.f) | (sp0.y != 1.f) | (sp0.z != 1.f) | (sp0.w != 1.f)
                        | (sp1.x != 1.f) | (sp1.y != 1.f) | (sp1.z != 1.f) | (sp1.w != 1.f)
                        | (sp2.x != 1.f) | (sp2.y != 1.f) | (sp2.z != 1.f) | (sp2.w != 1.f)
                        | (sp3.x != 1.f) | (sp3.y != 1.f) | (sp3.z != 1.f) | (sp3.w != 1.f);
                if (ns) {
                    any_r = true;
                    float ov[16];
                    mla_tc5_ld16(ov, my_o_tmem + (uint32_t)h0);
                    ov[0] *= sp0.x;  ov[1] *= sp0.y;  ov[2] *= sp0.z;  ov[3] *= sp0.w;
                    ov[4] *= sp1.x;  ov[5] *= sp1.y;  ov[6] *= sp1.z;  ov[7] *= sp1.w;
                    ov[8] *= sp2.x;  ov[9] *= sp2.y;  ov[10] *= sp2.z; ov[11] *= sp2.w;
                    ov[12] *= sp3.x; ov[13] *= sp3.y; ov[14] *= sp3.z; ov[15] *= sp3.w;
                    mla_tc5_st16(ov, my_o_tmem + (uint32_t)h0);
                }
            }
            if (any_r) {
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                __syncthreads();
            }
        }

        // 4-quarter D-outer PV: overlaps 75% (96 KiB) of next tile's KV loads directly behind PV dc=1,2,3!
        if (tid == 0) {
            #pragma unroll
            for (int dc = 0; dc < 4; ++dc) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint64_t dp = mla_tc5_sdesc(mla_tc5_u32(sm.s_p[ks * 2]), MLA_TC5_Q64_LBO, 128);
                    int en = (has_accum || ks > 0) ? 1 : 0;
                    uint64_t dv = mla_tc5_sdesc(mla_tc5_u32(&sm.s_kv[dc * 16][ks * 16][0]), 128, MLA_TC5_KV128_LBO);
                    mla_tc5_mma(tmem + dc * 64u, dv, dp, id_pv, en);
                }
                if (next_any || dc == 3) mla_tc5_commit(mla_tc5_u32(&sm.mbar_dc[dc]));
            }
        }
        if (next_any) {
            #pragma unroll
            for (int dc = 0; dc < 4; ++dc) {
                mla_tc5_mbar_wait(mla_tc5_u32(&sm.mbar_dc[dc]), ph_dc[dc]);
                ph_dc[dc] ^= 1u;
                load_dc(dc, nxt_b);
            }
        } else {
            mla_tc5_mbar_wait(mla_tc5_u32(&sm.mbar_dc[3]), ph_dc[3]);
            ph_dc[3] ^= 1u;
        }
        cur_any = next_any;
        has_accum = true;
    }

    if (tid < 64) {
        float sum_v = sm.s_sum[tid];
        float sink_v = __ldg(attn_sink + h_base + tid) * MLA_TC5_LOG2E;
        sm.s_inv_sum[tid] = (sum_v > 0.0f) ? (1.0f / (sum_v + mla_tc5_ex2_ftz(sink_v - sm.s_max[tid]))) : 0.0f;
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    // Fast ld.x32 epilogue for heads_per_g == 8 (DeepSeek-V4.1-Flash: n_heads=64, o_groups=8)
    const int d_out = wg * 128 + lw * 32 + lane;
    const bool is_rope = (d_out >= 448);
    float rc = 1.0f, rs = 0.0f;
    if (is_rope) {
        int rp = (d_out - 448) >> 1;
        rc = __ldg(cs_ptr + rp * 2);
        rs = __ldg(cs_ptr + rp * 2 + 1);
    }
    const int group_in_dim = 8 * 512;
    const int pad_k = (((group_in_dim >> 5) + 3) / 4) * 4;
    const int pad_m = ((m + 127) / 128) * 128;
    const size_t per_g_a_bytes = (size_t)m * group_in_dim;
    const size_t per_g_sa_bytes = (size_t)pad_m * pad_k;
    const size_t row_a_off = (size_t)m_idx * group_in_dim + d_out;
    const size_t sf_m_base = (size_t)(m_idx >> 7) * (pad_k >> 2) * 512
                           + (m_idx & 31) * 16 + ((m_idx & 127) >> 5) * 4;

    const float rs_s = (((lane & 1) == 0) ? 1.0f : -1.0f) * rs;
    uint8_t* a_g = o_fp8_grouped + (size_t)(h_base >> 3) * per_g_a_bytes + row_a_off;
    uint8_t* sf_g = o_sf_grouped + (size_t)(h_base >> 3) * per_g_sa_bytes + sf_m_base + (size_t)wg * 512 + lw;

    #pragma unroll
    for (int h0 = 0; h0 < 64; h0 += 32) {
        float ov32[32];
        if (has_accum) {
            mla_tc5_ld32(ov32, my_o_tmem + (uint32_t)h0);
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) ov32[j] = 0.0f;
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float* ov = ov32 + half * 16;
            int hb = h0 + half * 16;
            #pragma unroll
            for (int g4 = 0; g4 < 16; g4 += 4) {
                float4 inv4 = *reinterpret_cast<const float4*>(&sm.s_inv_sum[hb + g4]);
                ov[g4 + 0] *= inv4.x;
                ov[g4 + 1] *= inv4.y;
                ov[g4 + 2] *= inv4.z;
                ov[g4 + 3] *= inv4.w;
            }
            if (is_rope) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float partner = __shfl_xor_sync(0xFFFFFFFFu, ov[j], 1);
                    ov[j] = fmaf(partner, rs_s, ov[j] * rc);
                }
            }
            uint8_t ue[16];
            float v_scaled[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float amax = fmaxf(mla_tc5_redux_maxabs(ov[j]), 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = (int)((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
                uint32_t u = min(254u, max(1u, (uint32_t)exp_u));
                ue[j] = (uint8_t)u;
                float inv_s = __uint_as_float((254u - u) << 23);
                v_scaled[j] = ov[j] * inv_s;
            }
            uint16_t p8[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) p8[j] = mla_tc5_cvt_e4m3x2(v_scaled[2 * j], v_scaled[2 * j + 1]);

            uint8_t* a_g1 = a_g + per_g_a_bytes;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a_g[(2 * j + 0) * 512] = (uint8_t)(p8[j] & 0xFFu);
                a_g[(2 * j + 1) * 512] = (uint8_t)(p8[j] >> 8);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a_g1[(2 * j + 0) * 512] = (uint8_t)(p8[4 + j] & 0xFFu);
                a_g1[(2 * j + 1) * 512] = (uint8_t)(p8[4 + j] >> 8);
            }
            if (lane == 0) {
                uint8_t* sf_g1 = sf_g + per_g_sa_bytes;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sf_g[(size_t)j * 2048] = ue[j];
                #pragma unroll
                for (int j = 0; j < 8; ++j) sf_g1[(size_t)j * 2048] = ue[8 + j];
            }
            a_g += 2 * per_g_a_bytes;
            sf_g += 2 * per_g_sa_bytes;
        }
    }
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
    }
}
#endif // DS_ENABLE_TCGEN05

template <bool FUSED_ROPE, int OUT_FMT, bool DUAL_KV, int WG_PER_CTA, bool SKIP_CAUSAL_TILE = false>
static inline int launch_mla_mxfp8qk(
    const uint16_t* q_bf16,
    const void* kv_bf16,
    const void* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    uint8_t* o_fp8_grouped,
    uint8_t* o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    cudaStream_t st,
    const int32_t* comp_page_table = nullptr,
    int comp_max_pages = 0) {
    constexpr int HEAD_SHIFT = (WG_PER_CTA == 4) ? 6 : ((WG_PER_CTA == 2) ? 5 : 4);
    dim3 g(n_heads >> HEAD_SHIFT, m);
    if (mla_use_fp8_pv()) {
        auto k = sparse_mla_tc_fused_mxfp8qk_kernel<FUSED_ROPE, OUT_FMT, DUAL_KV, SKIP_CAUSAL_TILE, WG_PER_CTA, true>;
        if constexpr (sizeof(MlaWgFp8PvSmem<WG_PER_CTA>) > 49152) {
            ensure_mla_smem_attr(reinterpret_cast<const void*>(k), sizeof(MlaWgFp8PvSmem<WG_PER_CTA>));
        }
        k<<<g, WG_PER_CTA * 128, sizeof(MlaWgFp8PvSmem<WG_PER_CTA>), st>>>(
            q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
            o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
            window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
    } else {
        auto k = sparse_mla_tc_fused_mxfp8qk_kernel<FUSED_ROPE, OUT_FMT, DUAL_KV, SKIP_CAUSAL_TILE, WG_PER_CTA, false>;
        if constexpr (sizeof(MlaWgFp8QkSmem<WG_PER_CTA>) > 49152) {
            ensure_mla_smem_attr(reinterpret_cast<const void*>(k), sizeof(MlaWgFp8QkSmem<WG_PER_CTA>));
        }
        k<<<g, WG_PER_CTA * 128, sizeof(MlaWgFp8QkSmem<WG_PER_CTA>), st>>>(
            q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
            o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
            window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
    }
    return static_cast<int>(cudaGetLastError());
}

template <bool FUSED_ROPE, int OUT_FMT, bool DUAL_KV, bool QKV = false, bool SKIP_CAUSAL_TILE = false>
static inline int launch_mla_fused_dispatch(
    const uint16_t* q_bf16,
    const void* kv_bf16,
    const void* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    uint8_t* o_fp8_grouped,
    uint8_t* o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    cudaStream_t st,
    const int32_t* comp_page_table = nullptr,
    int comp_max_pages = 0) {
#ifdef DS_ENABLE_TCGEN05
    if constexpr (FUSED_ROPE && (OUT_FMT == 1) && DUAL_KV && !SKIP_CAUSAL_TILE) {
        if (m >= 128 && (n_heads & 63) == 0 && o_groups * 8 == n_heads && rope_dim == 64 && topk >= 128) {
            auto ktc5 = sparse_mla_tc5_kv128_m128_kernel<QKV>;
            ensure_mla_smem_attr(reinterpret_cast<const void*>(ktc5), sizeof(MlaTc5Kv128Smem));
            dim3 g(n_heads >> 6, m);
            ktc5<<<g, 512, sizeof(MlaTc5Kv128Smem), st>>>(
                q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
            return static_cast<int>(cudaGetLastError());
        }
    }
#endif
    constexpr int KV_STAGES = QKV ? 1 : 2;
    if (m >= 160 && (n_heads & 63) == 0) {
#ifdef DS_ENABLE_TCGEN05
        if constexpr (!SKIP_CAUSAL_TILE) {
            auto k = sparse_mla_tc_fused_kv32_kernel<FUSED_ROPE, OUT_FMT, DUAL_KV, QKV>;
            ensure_mla_smem_attr(reinterpret_cast<const void*>(k), sizeof(MlaWgKv32Smem));
            dim3 g(n_heads >> 6, m);
            k<<<g, 512, sizeof(MlaWgKv32Smem), st>>>(
                q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
            return static_cast<int>(cudaGetLastError());
        }
#endif
        if constexpr (QKV) {
            if (mla_use_fp8()) {
                return launch_mla_mxfp8qk<FUSED_ROPE, OUT_FMT, DUAL_KV, 4, SKIP_CAUSAL_TILE>(
                    q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                    o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                    window_size, max_comp_len, topk, softmax_scale, st, comp_page_table, comp_max_pages);
            }
        }
        // SM120: QKV=true uses KV_STAGES=1 -> MlaWgSmem<4, 1> = 35,920 B (35.08 KiB <= 36 KiB),
        // eliminating dynamic SMEM carveout lock and freeing +16.3 KiB L1/SM while fitting all
        // 64 heads in ONE 512t CTA (1x KV fetch & FP4 dequant). Require m >= 160 so WG=4 saturates
        // 188 SMs while 64 <= m < 160 (e.g. WARM 128x71k) uses WG=2 (2*m = 256 CTAs -> 100% SMs!).
        auto k4 = sparse_mla_tc_fused_kernel<FUSED_ROPE, OUT_FMT, DUAL_KV, 4, KV_STAGES, QKV, SKIP_CAUSAL_TILE>;
        if constexpr (sizeof(MlaWgSmem<4, KV_STAGES>) > 49152) {
            ensure_mla_smem_attr(reinterpret_cast<const void*>(k4), sizeof(MlaWgSmem<4, KV_STAGES>));
        }
        dim3 g(n_heads >> 6, m);
        k4<<<g, 512, sizeof(MlaWgSmem<4, KV_STAGES>), st>>>(
            q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
            o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
            window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
    } else if (m >= 64 && (n_heads & 31) == 0) {
        if constexpr (QKV) {
            if (mla_use_fp8() && mla_use_fp8_lowm()) {
                return launch_mla_mxfp8qk<FUSED_ROPE, OUT_FMT, DUAL_KV, 2, SKIP_CAUSAL_TILE>(
                    q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                    o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                    window_size, max_comp_len, topk, softmax_scale, st, comp_page_table, comp_max_pages);
            }
        }
        // MlaWgSmem<2, 1> = 26,320 B (25.70 KiB): 2 CTAs/SM, +33.4 KiB L1/SM vs KV_STAGES=2!
        dim3 g(n_heads >> 5, m);
        sparse_mla_tc_fused_kernel<FUSED_ROPE, OUT_FMT, DUAL_KV, 2, KV_STAGES, QKV, SKIP_CAUSAL_TILE>
            <<<g, 256, sizeof(MlaWgSmem<2, KV_STAGES>), st>>>(
                q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
    } else {
        if constexpr (QKV) {
            if (m >= 32 && mla_use_fp8() && mla_use_fp8_lowm()) {
                return launch_mla_mxfp8qk<FUSED_ROPE, OUT_FMT, DUAL_KV, 1, SKIP_CAUSAL_TILE>(
                    q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                    o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                    window_size, max_comp_len, topk, softmax_scale, st, comp_page_table, comp_max_pages);
            }
        }
        // MlaWgSmem<1, 1> = 21,520 B (21.02 KiB): unlocks 3 CTAs/SM (63.1 KiB <= 100 KiB SMEM)!
        dim3 g(n_heads >> 4, m);
        sparse_mla_tc_fused_kernel<FUSED_ROPE, OUT_FMT, DUAL_KV, 1, KV_STAGES, QKV, SKIP_CAUSAL_TILE>
            <<<g, 128, sizeof(MlaWgSmem<1, KV_STAGES>), st>>>(
                q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
    }
    return static_cast<int>(cudaGetLastError());
}

template <bool QKV, int OUT_FMT>
static inline int sparse_mla_attn_rope_dual_impl(
    const uint16_t* q_bf16,
    const void* win_kv_base,
    const void* comp_kv_base,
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
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream,
    int min_win_pos = 0,
    const int32_t* comp_page_table = nullptr,
    int comp_max_pages = 0,
    bool is_bounded = false,
    int use_cached_presched = 0,
    int presched_group_off = 0) {
    if (m <= 0 || n_heads <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    if constexpr (OUT_FMT != 0) {
        ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    }
    uint16_t* out_bf16 = (OUT_FMT != 0) ? nullptr : o_bf16;
    const int eff_o_groups = (OUT_FMT != 0) ? o_groups : max(1, n_heads >> 3);
    if constexpr (OUT_FMT == 2) {
        cudaError_t perr = launch_mla_nvfp4_pad_sf_if_needed(
            dst_sf, m, n_heads, head_dim, eff_o_groups, st);
        if (perr != cudaSuccess) return static_cast<int>(perr);
    }
    if (head_dim == 512 && rope_dim == 64 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        // SWA-only prefill chunks (contiguous single-seq, PREFILL_WIN_RING=8448 / bounded replay):
        // dispatch 16-Q shared-window Tensor Core kernels BEFORE launch_mla_fused_dispatch (fixing
        // the dead-code bug), while keeping multi-seq decode (WINDOW_RING_CAP=256) on fused TC!
        const bool is_swa_prefill = (comp_kv_base == nullptr) && (is_bounded || window_size > 256);
        if (is_swa_prefill && m >= 128 && (n_heads & 3) == 0) {
            auto k = sparse_mla_tc_causal_window_4h_kernel<true, OUT_FMT, QKV>;
            ensure_mla_smem_attr(reinterpret_cast<const void*>(k), 65536);
            dim3 g(n_heads >> 2, (m + 15) / 16);
            k<<<g, 512, sizeof(MlaCausal4hSmem), st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, topk, softmax_scale, min_win_pos);
            return static_cast<int>(cudaGetLastError());
        }
        if (is_swa_prefill && m >= 16) {
            dim3 g(n_heads, (m + 15) / 16);
            sparse_mla_tc_causal_window_kernel<true, OUT_FMT, QKV><<<g, 128, 0, st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, topk, softmax_scale, min_win_pos);
            return static_cast<int>(cudaGetLastError());
        }
        // Wave 47D / Wave 70C-2A: 16-head shared-KV causal sliding-window kernel for Narrow-TP4
        // decode (`m in 2..=8`, `n_heads == 16`, 20 window-only layers).
        // With `SAGE_MLA_CAUSAL_SPLITK=4` (default), launches `dim3(n_heads, split_k)` = 64 CTAs
        // (`h_idx = blockIdx.x`, `sp = blockIdx.y`) followed by Stage-2 merge, giving 4x parallelism
        // for both single-seq TC and multi-seq fallback (`=1` restores 16-CTA single-pass).
        if (mla_decode_causal_win_enabled() && comp_kv_base == nullptr && !is_bounded
            && m >= 2 && m <= 8 && n_heads == 16 && topk == 128 && window_size >= topk + 15
            && seq_slots != nullptr && pos_ids != nullptr) {
            const int split_k = mla_causal_splitk();
            if (split_k > 1) ensure_mla_split_ws();
            dim3 g(n_heads, split_k);
            ds_launch_pdl(
                sparse_mla_tc_causal_window_kernel<true, OUT_FMT, QKV>, g, 128, 0, st,
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, topk, softmax_scale, min_win_pos,
                split_k,
                (split_k > 1) ? g_mla_split_o : static_cast<float*>(nullptr),
                (split_k > 1) ? g_mla_split_ml : static_cast<float2*>(nullptr));
            if (split_k > 1) {
                dim3 g2(m, n_heads, 2);
                ds_launch_pdl(
                    sparse_mla_tc_splitkv_merge_kernel<true, OUT_FMT>, g2, 64, 0, st,
                    g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids, out_bf16,
                    dst_fp8, dst_sf, m, 0, n_heads, rope_dim, eff_o_groups, split_k);
            }
            return static_cast<int>(cudaGetLastError());
        }
        // Wave 34A / Wave 49: Packed 2-Wave YOCO SWA prefill (`m >= 256`).
        if (comp_kv_base == nullptr && !is_bounded && m >= 256 && (n_heads & 63) == 0 &&
            eff_o_groups * 8 == n_heads && topk >= 32 && window_size >= topk + 15 &&
            seq_slots != nullptr && pos_ids != nullptr) {
            auto k4h = sparse_mla_tc_causal_window_4h_kernel<true, OUT_FMT, QKV, true>;
            ensure_mla_smem_attr(reinterpret_cast<const void*>(k4h), 65536);
            dim3 g(n_heads >> 2, (m + 15) / 16);
            k4h<<<g, 512, sizeof(MlaCausal4hSmem), st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, topk, softmax_scale, min_win_pos);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
            return launch_mla_fused_dispatch<true, OUT_FMT, true, QKV, true>(
                q_bf16, win_kv_base, nullptr, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, max_comp_len, topk, softmax_scale, st);
        }
        if (comp_kv_base == nullptr && m >= 32 && (n_heads & 63) == 0 && eff_o_groups * 8 == n_heads && topk >= 128) {
            return launch_mla_fused_dispatch<true, OUT_FMT, true, QKV>(
                q_bf16, win_kv_base, nullptr, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, max_comp_len, topk, softmax_scale, st);
        }
        if (mla_use_cascade() && m >= 2 && (n_heads == 16 || n_heads == 32 || n_heads == 64)
            && topk <= 640 && window_size <= 256 && seq_slots != nullptr && pos_ids != nullptr) {
            auto kgq = sparse_mla_tc_groupq_cascade_kernel<true, OUT_FMT, true, QKV>;
            ensure_mla_smem_attr(reinterpret_cast<const void*>(kgq), sizeof(MlaGroupQCascadeSmem));
            dim3 g(n_heads >> 4, (m + 3) >> 2);
            kgq<<<g, 512, sizeof(MlaGroupQCascadeSmem), st>>>(
                q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, max_comp_len, topk, softmax_scale,
                comp_page_table, comp_max_pages, nullptr);
            return static_cast<int>(cudaGetLastError());
        }
        // Wave 56B: Short-topk 64h fast path (DSpark `topk=135`, `n_tiles=9` at `c16..c1024`).
        if (n_heads == 64 && m >= 32 && m < 160 && ((topk + 15) >> 4) <= 9 && comp_kv_base != nullptr) {
            if constexpr (QKV) {
                if (mla_use_fp8() && mla_use_fp8_lowm()) {
                    return launch_mla_mxfp8qk<true, OUT_FMT, true, 2, false>(
                        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                        out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, max_comp_len, topk,
                        softmax_scale, st, comp_page_table, comp_max_pages);
                }
            }
            constexpr int KV_STAGES = QKV ? 1 : 2;
            dim3 g(n_heads >> 5, m);
            sparse_mla_tc_fused_kernel<true, OUT_FMT, true, 2, KV_STAGES, QKV, false>
                <<<g, 256, sizeof(MlaWgSmem<2, KV_STAGES>), st>>>(
                    q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                    out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, max_comp_len, topk,
                    softmax_scale, comp_page_table, comp_max_pages);
            return static_cast<int>(cudaGetLastError());
        }
        // Wave 56B: Cross-layer cached presched `GroupQ-Cascade` + `GroupQ-SplitKV-16h` dispatch!
        if (use_cached_presched != 0 && mla_presched_cascade_enabled()
            && comp_kv_base != nullptr && topk <= 640 && window_size <= 256
            && (window_size + max_comp_len) < (1 << 26)
            && seq_slots != nullptr && pos_ids != nullptr) {
            const int q_groups_4 = (m + 3) >> 2;
            const int n_tiles_ps = (topk + 15) >> 4;
            const bool presched_ok = (presched_group_off >= 0)
                && (presched_group_off + q_groups_4 <= MLA_GROUPQ_MAX_PRESCHED_GROUPS);
            if (presched_ok) {
                if (n_heads == 64 && m >= 96 && m <= 2048 && !(QKV && m >= 160 && mla_use_fp8())) {
                    ensure_mla_split_ws();
                    const MlaGroupQPreSchedEntry* ps_ptr = g_mla_groupq_presched + presched_group_off;
                    auto kgq = sparse_mla_tc_groupq_cascade_kernel<true, OUT_FMT, true, QKV, true>;
                    dim3 g(n_heads >> 4, q_groups_4);
                    ds_launch_pdl(
                        kgq, g, 512, sizeof(MlaGroupQCascadePreSchedSmem), st,
                        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                        out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, max_comp_len,
                        topk, softmax_scale, comp_page_table, comp_max_pages, ps_ptr);
                    return static_cast<int>(cudaGetLastError());
                }
                if (n_heads == 64 && m == 64 && n_tiles_ps >= 8) {
                    ensure_mla_split_ws();
                    const int q_grp = 4;
                    const int sp_ps = 2;
                    const int h_groups = 4;
                    const MlaGroupQPreSchedEntry* ps_ptr = g_mla_groupq_presched + presched_group_off;
                    auto kgq16 = sparse_mla_tc_groupq_splitkv_16h_stage1_kernel<true, true, QKV>;
                    const size_t smem_16h = offsetof(MlaGroupQSplitKv16hSmem, s_sched_packed);
                    dim3 g1(sp_ps, h_groups, q_groups_4);
                    ds_launch_pdl(
                        kgq16, g1, 512, smem_16h, st,
                        q_bf16, win_kv_base, comp_kv_base, seq_slots, topk_idxs, cos_sin, pos_ids,
                        g_mla_split_o, g_mla_split_ml, m, n_heads, rope_dim, window_size, max_comp_len,
                        topk, sp_ps, q_grp, softmax_scale, comp_page_table, comp_max_pages, ps_ptr, true);
                    dim3 g2(m, n_heads, 2);
                    ds_launch_pdl(
                        sparse_mla_tc_splitkv_merge_kernel<true, OUT_FMT>, g2, 64, 0, st,
                        g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids, out_bf16,
                        dst_fp8, dst_sf, m, 0, n_heads, rope_dim, eff_o_groups, sp_ps);
                    return static_cast<int>(cudaGetLastError());
                }
                if (n_heads == 16 && m >= 8 && m <= 64 && n_tiles_ps >= 8) {
                    ensure_mla_split_ws();
                    const int q_grp = 4;
                    const int h_groups = 1;
                    int max_sp = min(10, MLA_MAX_TOTAL_SPLITS / max(1, m));
                    const int sp_override = mla_groupq_max_sp_override();
                    if (sp_override > 0) max_sp = min(max_sp, sp_override);
                    int sp_ps;
                    if (m <= 16) {
                        sp_ps = max(1, min(max_sp, n_tiles_ps / 3));
                    } else if (m <= 32) {
                        sp_ps = max(1, min(min(max_sp, 8), n_tiles_ps / 4));
                    } else {
                        sp_ps = max(1, min(min(max_sp, 4), max(2, n_tiles_ps / 10)));
                    }
                    const MlaGroupQPreSchedEntry* ps_ptr = g_mla_groupq_presched + presched_group_off;
                    auto kgq16 = sparse_mla_tc_groupq_splitkv_16h_stage1_kernel<true, true, QKV>;
                    const size_t smem_16h = offsetof(MlaGroupQSplitKv16hSmem, s_sched_packed);
                    dim3 g1(sp_ps, h_groups, q_groups_4);
                    ds_launch_pdl(
                        kgq16, g1, 512, smem_16h, st,
                        q_bf16, win_kv_base, comp_kv_base, seq_slots, topk_idxs, cos_sin, pos_ids,
                        g_mla_split_o, g_mla_split_ml, m, n_heads, rope_dim, window_size, max_comp_len,
                        topk, sp_ps, q_grp, softmax_scale, comp_page_table, comp_max_pages, ps_ptr, true);
                    dim3 g2(m, n_heads, 2);
                    ds_launch_pdl(
                        sparse_mla_tc_splitkv_merge_kernel<true, OUT_FMT>, g2, 64, 0, st,
                        g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids, out_bf16,
                        dst_fp8, dst_sf, m, 0, n_heads, rope_dim, eff_o_groups, sp_ps);
                    return static_cast<int>(cudaGetLastError());
                }
            }
        }
        if (m > 64 || (m == 64 && n_heads >= 64)) {
            return launch_mla_fused_dispatch<true, OUT_FMT, true, QKV>(
                q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                out_bf16, dst_fp8, dst_sf, m, n_heads, rope_dim, eff_o_groups, window_size, max_comp_len, topk, softmax_scale, st,
                comp_page_table, comp_max_pages);
        }
        ensure_mla_split_ws();
        for (int m0 = 0; m0 < m; m0 += MLA_MAX_TOTAL_SPLITS) {
            int sub_m = min(MLA_MAX_TOTAL_SPLITS, m - m0);
            int n_tiles = (topk + 15) >> 4;
            int sp;
            const bool can_groupq_split = mla_use_groupq_splitkv(sub_m, n_heads, max_comp_len)
                && sub_m >= 2 && (sub_m < 64 || (sub_m == 64 && n_heads < 64))
                && comp_kv_base != nullptr && n_tiles >= 8
                && topk <= 640 && window_size <= 256
                && (window_size + max_comp_len) < (1 << 26)
                && seq_slots != nullptr && pos_ids != nullptr
                && (n_heads == 64 || n_heads == 32 || n_heads == 16);
            if (can_groupq_split && n_heads == 64) {
                int q_grp = 4;
                sp = choose_mla_groupq_splits(sub_m, n_heads, topk, q_grp);
                int q_groups = (sub_m + q_grp - 1) / q_grp;
                const bool fast_contig = mla_groupq_fast_contig();
                const MlaGroupQPreSchedEntry* ps_ptr = nullptr;
                if (mla_groupq_presched_enabled() && sp >= 4 && max_comp_len > 512
                    && q_groups <= MLA_GROUPQ_MAX_PRESCHED_GROUPS) {
                    ps_ptr = g_mla_groupq_presched;
                    if constexpr (sizeof(MlaGroupQPreSchedSmem) > 49152) {
                        ensure_mla_smem_attr(reinterpret_cast<const void*>(mla_groupq_presched_kernel), sizeof(MlaGroupQPreSchedSmem));
                    }
                    int ps_gx = q_groups;
                    int ps_smem = static_cast<int>(sizeof(MlaGroupQPreSchedSmem));
                    const int32_t* ps_rank = nullptr;
                    ds_inner_spine_launch_cfg(
                        ds_cur_dev(), q_groups, 64, static_cast<int>(sizeof(MlaGroupQPreSchedSmem)),
                        &ps_gx, &ps_smem, &ps_rank);
                    ds_launch_pdl(
                        mla_groupq_presched_kernel, dim3(ps_gx), 512, ps_smem, st,
                        seq_slots + m0, pos_ids + m0,
                        topk_idxs + static_cast<size_t>(m0) * topk,
                        comp_kv_base, comp_page_table,
                        g_mla_groupq_presched, sub_m, window_size, topk, q_grp, comp_max_pages, fast_contig, ps_rank);
                }
                auto kgq64 = sparse_mla_tc_groupq_splitkv_64h_stage1_kernel<true, true, QKV>;
                ensure_mla_smem_attr(reinterpret_cast<const void*>(kgq64), sizeof(MlaGroupQSplitKv64hSmem));
                const size_t smem_64h = (ps_ptr != nullptr)
                    ? offsetof(MlaGroupQSplitKv64hSmem, s_sched_packed)
                    : sizeof(MlaGroupQSplitKv64hSmem);
                dim3 g1(sp, q_groups);
                ds_launch_pdl(
                    kgq64, g1, 512, smem_64h, st,
                    q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                    win_kv_base, comp_kv_base, seq_slots + m0,
                    topk_idxs + static_cast<size_t>(m0) * topk,
                    cos_sin, pos_ids + m0,
                    g_mla_split_o, g_mla_split_ml, sub_m, n_heads, rope_dim, window_size, max_comp_len,
                    topk, sp, q_grp, softmax_scale, comp_page_table, comp_max_pages, ps_ptr, fast_contig);
                dim3 g2(sub_m, n_heads, 2);
                ds_launch_pdl(
                    sparse_mla_tc_splitkv_merge_kernel<true, OUT_FMT>, g2, 64, 0, st,
                    g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, out_bf16,
                    dst_fp8, dst_sf, m, m0, n_heads, rope_dim, eff_o_groups, sp);
            } else if (can_groupq_split && n_heads == 16 && mla_groupq_16h_use_8q()
                       && ((sub_m >= 5 && sub_m <= 8) || (sub_m <= 32 && (sub_m & 7) == 0))
                       && (window_size + max_comp_len) < (1 << 21)) {
                int q_grp = 8;
                sp = choose_mla_groupq_splits_8q(sub_m, topk);
                int q_groups = (sub_m + q_grp - 1) / q_grp;
                const bool fast_contig = mla_groupq_fast_contig();
                auto kgq16_8q = sparse_mla_tc_groupq_splitkv_16h_8q_stage1_kernel<true, true, QKV>;
                ensure_mla_smem_attr(reinterpret_cast<const void*>(kgq16_8q), sizeof(MlaGroupQSplitKv16h8qSmem));
                dim3 g1(sp, n_heads >> 4, q_groups);
                ds_launch_pdl(
                    kgq16_8q, g1, 512, sizeof(MlaGroupQSplitKv16h8qSmem), st,
                    q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                    win_kv_base, comp_kv_base, seq_slots + m0,
                    topk_idxs + static_cast<size_t>(m0) * topk,
                    cos_sin, pos_ids + m0,
                    g_mla_split_o, g_mla_split_ml, sub_m, n_heads, rope_dim, window_size, max_comp_len,
                    topk, sp, q_grp, softmax_scale, comp_page_table, comp_max_pages, fast_contig);
                dim3 g2(sub_m, n_heads, 2);
                ds_launch_pdl(
                    sparse_mla_tc_splitkv_merge_kernel<true, OUT_FMT>, g2, 64, 0, st,
                    g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, out_bf16,
                    dst_fp8, dst_sf, m, m0, n_heads, rope_dim, eff_o_groups, sp);
            } else if (can_groupq_split) {
                int q_grp = 4;
                sp = choose_mla_groupq_splits(sub_m, n_heads, topk, q_grp);
                int q_groups = (sub_m + q_grp - 1) / q_grp;
                const int h_groups = max(1, n_heads >> 4);
                const bool fast_contig = mla_groupq_fast_contig();
                const MlaGroupQPreSchedEntry* ps_ptr = nullptr;
                if (mla_groupq_presched_enabled() && (sp * h_groups) >= 4 && max_comp_len > 512
                    && q_groups <= MLA_GROUPQ_MAX_PRESCHED_GROUPS) {
                    ps_ptr = g_mla_groupq_presched;
                    if constexpr (sizeof(MlaGroupQPreSchedSmem) > 49152) {
                        ensure_mla_smem_attr(reinterpret_cast<const void*>(mla_groupq_presched_kernel), sizeof(MlaGroupQPreSchedSmem));
                    }
                    int ps_gx = q_groups;
                    int ps_smem = static_cast<int>(sizeof(MlaGroupQPreSchedSmem));
                    const int32_t* ps_rank = nullptr;
                    ds_inner_spine_launch_cfg(
                        ds_cur_dev(), q_groups, 64, static_cast<int>(sizeof(MlaGroupQPreSchedSmem)),
                        &ps_gx, &ps_smem, &ps_rank);
                    ds_launch_pdl(
                        mla_groupq_presched_kernel, dim3(ps_gx), 512, ps_smem, st,
                        seq_slots + m0, pos_ids + m0,
                        topk_idxs + static_cast<size_t>(m0) * topk,
                        comp_kv_base, comp_page_table,
                        g_mla_groupq_presched, sub_m, window_size, topk, q_grp, comp_max_pages, fast_contig, ps_rank);
                }
                auto kgq16 = sparse_mla_tc_groupq_splitkv_16h_stage1_kernel<true, true, QKV>;
                if constexpr (sizeof(MlaGroupQSplitKv16hSmem) > 49152) {
                    ensure_mla_smem_attr(reinterpret_cast<const void*>(kgq16), sizeof(MlaGroupQSplitKv16hSmem));
                }
                const size_t smem_16h = (ps_ptr != nullptr)
                    ? offsetof(MlaGroupQSplitKv16hSmem, s_sched_packed)
                    : sizeof(MlaGroupQSplitKv16hSmem);
                dim3 g1(sp, h_groups, q_groups);
                ds_launch_pdl(
                    kgq16, g1, 512, smem_16h, st,
                    q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                    win_kv_base, comp_kv_base, seq_slots + m0,
                    topk_idxs + static_cast<size_t>(m0) * topk,
                    cos_sin, pos_ids + m0,
                    g_mla_split_o, g_mla_split_ml, sub_m, n_heads, rope_dim, window_size, max_comp_len,
                    topk, sp, q_grp, softmax_scale, comp_page_table, comp_max_pages, ps_ptr, fast_contig);
                dim3 g2(sub_m, n_heads, 2);
                ds_launch_pdl(
                    sparse_mla_tc_splitkv_merge_kernel<true, OUT_FMT>, g2, 64, 0, st,
                    g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, out_bf16,
                    dst_fp8, dst_sf, m, m0, n_heads, rope_dim, eff_o_groups, sp);
            } else if (n_heads == 64 && sub_m < 64 && comp_kv_base != nullptr && n_tiles >= 8) {
                sp = choose_mla_64h_splits(sub_m, topk);
                constexpr size_t SMEM_64H = sizeof(MlaWgSmem<4, QKV ? 1 : 2>);
                auto k64 = sparse_mla_tc_splitkv_64h_stage1_kernel<true, true, QKV>;
                if constexpr (SMEM_64H > 49152) {
                    ensure_mla_smem_attr(reinterpret_cast<const void*>(k64), SMEM_64H);
                }
                dim3 g1(sp, sub_m);
                ds_launch_pdl(
                    k64, g1, 512, SMEM_64H, st,
                    q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                    win_kv_base, comp_kv_base, seq_slots + m0,
                    topk_idxs + static_cast<size_t>(m0) * topk,
                    cos_sin, pos_ids + m0,
                    g_mla_split_o, g_mla_split_ml, n_heads, rope_dim, window_size, max_comp_len, topk, sp, softmax_scale,
                    comp_page_table, comp_max_pages);
                dim3 g2(sub_m, n_heads, 2);
                ds_launch_pdl(
                    sparse_mla_tc_splitkv_merge_kernel<true, OUT_FMT>, g2, 64, 0, st,
                    g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, out_bf16,
                    dst_fp8, dst_sf, m, m0, n_heads, rope_dim, eff_o_groups, sp);
            } else {
                sp = choose_mla_splits(sub_m, n_heads, topk);
                dim3 g1(sp, n_heads >> 4, sub_m);
                dim3 g2(sub_m, n_heads, 2);
                if (sub_m <= 16) {
                    ds_launch_pdl(
                        sparse_mla_tc_splitkv_stage1_kernel<true, true, QKV>, g1, 128, 0, st,
                        q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                        win_kv_base, comp_kv_base, seq_slots + m0,
                        topk_idxs + static_cast<size_t>(m0) * topk,
                        cos_sin, pos_ids + m0,
                        g_mla_split_o, g_mla_split_ml, n_heads, rope_dim, window_size, max_comp_len, topk, sp, softmax_scale,
                        comp_page_table, comp_max_pages);
                    ds_launch_pdl(
                        sparse_mla_tc_splitkv_merge_kernel<true, OUT_FMT>, g2, 64, 0, st,
                        g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, out_bf16,
                        dst_fp8, dst_sf, m, m0, n_heads, rope_dim, eff_o_groups, sp);
                } else {
                    sparse_mla_tc_splitkv_stage1_kernel<true, true, QKV><<<g1, 128, 0, st>>>(
                        q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                        win_kv_base, comp_kv_base, seq_slots + m0,
                        topk_idxs + static_cast<size_t>(m0) * topk,
                        cos_sin, pos_ids + m0,
                        g_mla_split_o, g_mla_split_ml, n_heads, rope_dim, window_size, max_comp_len, topk, sp, softmax_scale,
                        comp_page_table, comp_max_pages);
                    sparse_mla_tc_splitkv_merge_kernel<true, OUT_FMT><<<g2, 64, 0, st>>>(
                        g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, out_bf16,
                        dst_fp8, dst_sf, m, m0, n_heads, rope_dim, eff_o_groups, sp);
                }
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        ds_launch_pdl(
            sparse_mla_attn_bf16_1warp_kernel<true, OUT_FMT, true, QKV>, grid, 4 * 32, 0, st,
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, out_bf16,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, eff_o_groups, window_size, max_comp_len, topk, softmax_scale,
            comp_page_table, comp_max_pages);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        ds_launch_pdl(
            sparse_mla_attn_bf16_warp_split_kernel<true, OUT_FMT, true, 4, QKV>, grid, 4 * 32, 0, st,
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, out_bf16,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, eff_o_groups, window_size, max_comp_len, topk, softmax_scale,
            comp_page_table, comp_max_pages);
    } else {
        dim3 grid(m, n_heads);
        ds_launch_pdl(
            sparse_mla_attn_bf16_warp_split_kernel<true, OUT_FMT, true, MLA_WARPS, QKV>, grid, MLA_WARPS * 32, 0, st,
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, out_bf16,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, eff_o_groups, window_size, max_comp_len, topk, softmax_scale,
            comp_page_table, comp_max_pages);
    }
    return static_cast<int>(cudaGetLastError());
}

template <bool QKV>
static inline int sparse_mla_attn_rope_dual_bf16_impl(
    const uint16_t* q_bf16,
    const void* win_kv_base,
    const void* comp_kv_base,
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
    ds_stream_t stream,
    int min_win_pos = 0,
    const int32_t* comp_page_table = nullptr,
    int comp_max_pages = 0,
    bool is_bounded = false,
    int use_cached_presched = 0,
    int presched_group_off = 0) {
    return sparse_mla_attn_rope_dual_impl<QKV, 0>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        m, n_heads, head_dim, rope_dim, 1, window_size, max_comp_len, topk, softmax_scale, stream,
        min_win_pos, comp_page_table, comp_max_pages, is_bounded, use_cached_presched, presched_group_off);
}

template <bool QKV>
static inline int sparse_mla_attn_rope_dual_mxfp8_impl(
    const uint16_t* q_bf16,
    const void* win_kv_base,
    const void* comp_kv_base,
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
    ds_stream_t stream,
    int min_win_pos = 0,
    const int32_t* comp_page_table = nullptr,
    int comp_max_pages = 0,
    bool is_bounded = false,
    int use_cached_presched = 0,
    int presched_group_off = 0) {
    return sparse_mla_attn_rope_dual_impl<QKV, 1>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream,
        min_win_pos, comp_page_table, comp_max_pages, is_bounded, use_cached_presched, presched_group_off);
}

template <bool QKV>
static inline int sparse_mla_attn_rope_dual_nvfp4_impl(
    const uint16_t* q_bf16,
    const void* win_kv_base,
    const void* comp_kv_base,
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
    ds_stream_t stream,
    int min_win_pos = 0,
    const int32_t* comp_page_table = nullptr,
    int comp_max_pages = 0,
    bool is_bounded = false,
    int use_cached_presched = 0,
    int presched_group_off = 0) {
    return sparse_mla_attn_rope_dual_impl<QKV, 2>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream,
        min_win_pos, comp_page_table, comp_max_pages, is_bounded, use_cached_presched, presched_group_off);
}

extern "C" {

int ds_sparse_mla_attn_bf16(
    const uint16_t* q_bf16,
    const uint16_t* kv_bf16,
    const float* attn_sink,
    const int32_t* topk_idxs,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (head_dim == 512 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        if (m >= 32) {
            return launch_mla_fused_dispatch<false, 0, false>(
                q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, nullptr, nullptr,
                o_bf16, nullptr, nullptr, m, n_heads, 0, 1, 0, 0, topk, softmax_scale, st);
        }
        ensure_mla_split_ws();
        int sp = choose_mla_splits(m, n_heads, topk);
        dim3 g1(sp, n_heads >> 4, m);
        sparse_mla_tc_splitkv_stage1_kernel<false, false><<<g1, 128, 0, st>>>(
            q_bf16, kv_bf16, nullptr, nullptr, topk_idxs, nullptr, nullptr,
            g_mla_split_o, g_mla_split_ml, n_heads, 0, 0, 0, topk, sp, softmax_scale);
        dim3 g2(m, n_heads, 2);
        sparse_mla_tc_splitkv_merge_kernel<false, 0><<<g2, 64, 0, st>>>(
            g_mla_split_o, g_mla_split_ml, attn_sink, nullptr, nullptr, o_bf16,
            nullptr, nullptr, m, 0, n_heads, 0, 1, sp);
        return static_cast<int>(cudaGetLastError());
    }
    dim3 grid(m, n_heads);
    sparse_mla_attn_bf16_warp_split_kernel<false, 0, false><<<grid, MLA_WARPS * 32, 0, st>>>(
        q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, nullptr, nullptr, o_bf16,
        nullptr, nullptr, m, n_heads, head_dim, 0, 1, 0, 0, topk, softmax_scale);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    dim3 grid(m, n_heads);
    sparse_mla_attn_bf16_warp_split_kernel<true, 0, false><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        nullptr, nullptr, m, n_heads, head_dim, rope_dim, 1, 0, 0, topk, softmax_scale);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, 1, false><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, 1, false, 4><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, 1, false, MLA_WARPS><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, 0, false, true><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
            nullptr, nullptr, m, n_heads, head_dim, rope_dim, 1, 0, 0, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, 0, false, 4, true><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
            nullptr, nullptr, m, n_heads, head_dim, rope_dim, 1, 0, 0, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, 0, false, MLA_WARPS, true><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
            nullptr, nullptr, m, n_heads, head_dim, rope_dim, 1, 0, 0, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, 1, false, true><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, 1, false, 4, true><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, 1, false, MLA_WARPS, true><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    cudaError_t perr = launch_mla_nvfp4_pad_sf_if_needed(
        dst_sf, m, n_heads, head_dim, o_groups, st);
    if (perr != cudaSuccess) return static_cast<int>(perr);

    if (head_dim == 512 && rope_dim == 64 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        if (m >= 32) {
            return launch_mla_fused_dispatch<true, 2, false, true>(
                q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids,
                nullptr, dst_fp8, dst_sf, m, n_heads, rope_dim, o_groups, 0, 0, topk, softmax_scale, st);
        }
        ensure_mla_split_ws();
        int sp = choose_mla_splits(m, n_heads, topk);
        dim3 g1(sp, n_heads >> 4, m);
        sparse_mla_tc_splitkv_stage1_kernel<true, false, true><<<g1, 128, 0, st>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, topk_idxs, cos_sin, pos_ids,
            g_mla_split_o, g_mla_split_ml, n_heads, rope_dim, 0, 0, topk, sp, softmax_scale);
        dim3 g2(m, n_heads, 2);
        sparse_mla_tc_splitkv_merge_kernel<true, 2><<<g2, 64, 0, st>>>(
            g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, 0, n_heads, rope_dim, o_groups, sp);
        return static_cast<int>(cudaGetLastError());
    }
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, 2, false, true><<<grid, 4 * 32, 0, st>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, 2, false, 4, true><<<grid, 4 * 32, 0, st>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, 2, false, MLA_WARPS, true><<<grid, MLA_WARPS * 32, 0, st>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_bf16_impl<false>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        m, n_heads, head_dim, rope_dim, window_size, max_comp_len, topk, softmax_scale, stream);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_bf16_impl<true>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        m, n_heads, head_dim, rope_dim, window_size, max_comp_len, topk, softmax_scale, stream);
}

int ds_sparse_mla_attn_rope_dual_mxfp8(
    const uint16_t* q_bf16,
    const uint16_t* win_kv_base,
    const uint16_t* comp_kv_base,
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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<false>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<true>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream, 0);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_nvfp4_impl<true>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream, 0);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<true>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream,
        min_win_pos, nullptr, 0, true);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_bf16_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        m, n_heads, head_dim, rope_dim, window_size, max_comp_len, topk, softmax_scale, stream,
        0, comp_page_table, comp_max_pages);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_bf16_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        m, n_heads, head_dim, rope_dim, window_size, max_comp_len, topk, softmax_scale, stream,
        0, comp_page_table, comp_max_pages, false, use_cached_presched, presched_group_off);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_bf16_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        m, n_heads, head_dim, rope_dim, window_size, max_comp_len, topk, softmax_scale, stream,
        min_win_pos, comp_page_table, comp_max_pages, true);
}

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
    ds_stream_t stream) {
    if (!mla_presched_cascade_enabled()) return 0;
    if (m <= 0 || q_grp <= 0 || q_grp > 4 || window_size <= 0 || window_size > 256 || topk <= 0 || topk > 640) {
        return 0;
    }
    if (seq_slots == nullptr || topk_idxs == nullptr) return 0;
    const int q_groups = (m + q_grp - 1) / q_grp;
    if (group_offset < 0 || group_offset + q_groups > MLA_GROUPQ_MAX_PRESCHED_GROUPS) return 0;
    ensure_mla_split_ws();
    auto st = static_cast<cudaStream_t>(stream);
    const bool fc = (fast_contig != 0) && mla_groupq_fast_contig();
    if constexpr (sizeof(MlaGroupQPreSchedSmem) > 49152) {
        ensure_mla_smem_attr(
            reinterpret_cast<const void*>(mla_groupq_presched_kernel),
            sizeof(MlaGroupQPreSchedSmem));
    }
    int ps_gx = q_groups;
    int ps_smem = static_cast<int>(sizeof(MlaGroupQPreSchedSmem));
    const int32_t* ps_rank = nullptr;
    ds_inner_spine_launch_cfg(
        ds_cur_dev(), q_groups, 64, static_cast<int>(sizeof(MlaGroupQPreSchedSmem)),
        &ps_gx, &ps_smem, &ps_rank);
    ds_launch_pdl(
        mla_groupq_presched_kernel, dim3(ps_gx), 512, ps_smem, st,
        seq_slots, pos_ids, topk_idxs,
        reinterpret_cast<const void*>(topk_idxs),
        comp_page_table,
        g_mla_groupq_presched + group_offset,
        m, window_size, topk, q_grp, comp_max_pages, fc, ps_rank);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream, 0,
        comp_page_table, comp_max_pages, false, use_cached_presched, presched_group_off);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream, 0,
        comp_page_table, comp_max_pages);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream,
        min_win_pos, comp_page_table, comp_max_pages, true);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_nvfp4_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream, 0,
        comp_page_table, comp_max_pages, false, use_cached_presched, presched_group_off);
}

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
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_nvfp4_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream,
        min_win_pos, comp_page_table, comp_max_pages, true);
}

void ds_attention_prealloc_current_dev() {
    ensure_mla_split_ws();
}

void ds_attention_init_inner_spine_smem_attrs(void) {
    const int presched_max = max(
        DS_INNER_SPINE_MAX_DYN_SMEM,
        static_cast<int>(sizeof(MlaGroupQPreSchedSmem)));
    (void)cudaFuncSetAttribute(
        mla_groupq_presched_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        presched_max);
    // sparse_mla_tc_causal_window_kernel has ~38.4 KiB static SMEM; 24 KiB opt-in dyn SMEM stays well within 99 KiB.
    constexpr int CAUSAL_WIN_DYN_MAX = 24 * 1024;
    (void)cudaFuncSetAttribute(sparse_mla_tc_causal_window_kernel<true, 0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, CAUSAL_WIN_DYN_MAX);
    (void)cudaFuncSetAttribute(sparse_mla_tc_causal_window_kernel<true, 0, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, CAUSAL_WIN_DYN_MAX);
    (void)cudaFuncSetAttribute(sparse_mla_tc_causal_window_kernel<true, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, CAUSAL_WIN_DYN_MAX);
    (void)cudaFuncSetAttribute(sparse_mla_tc_causal_window_kernel<true, 1, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, CAUSAL_WIN_DYN_MAX);
    (void)cudaFuncSetAttribute(sparse_mla_tc_causal_window_kernel<true, 2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, CAUSAL_WIN_DYN_MAX);
    (void)cudaFuncSetAttribute(sparse_mla_tc_causal_window_kernel<true, 2, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, CAUSAL_WIN_DYN_MAX);
}

} // extern "C"
