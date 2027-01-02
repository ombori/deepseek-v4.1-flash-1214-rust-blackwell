#pragma once

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ds_pdl.cuh"

// Maximum GPUs supported in a single sage-infer P2P mesh (scales cleanly across 4, 7, 9, ... 16 GPUs).
static constexpr int DS_MAX_GPUS = 16;

// Fast current CUDA device index clamped to [0, DS_MAX_GPUS - 1] for thread-safe per-GPU tables.
static inline int ds_cur_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= DS_MAX_GPUS) dev = 0;
    return dev;
}

// Fast UE8M0 (float8_e8m0fnu) -> float via single integer shift
__device__ __forceinline__ float ue8m0_to_f32(uint8_t b) {
    if (b == 0xFF) return 0.0f;
    if (b == 0) return __uint_as_float(1u << 23) * 0.5f;
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

// Native Blackwell SM103 hardware FP8x2 E4M3 -> float2 (single cvt.rn.f16x2.e4m3x2 instruction!)
__device__ __forceinline__ float2 fp8x2_e4m3_to_float2(uint16_t packed) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h2));
}

// Native Blackwell SM103 hardware FP4x2 E2M1 -> float2 (single cvt.rn.f16x2.e2m1x2 instruction!)
// Low nibble -> .x (even k), high nibble -> .y (odd k), matching PyTorch float4_e2m1fn_x2.
__device__ __forceinline__ float2 fp4x2_e2m1_to_float2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&h2));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(&bits);
    return __bfloat162float(v);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 v = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&v);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

static constexpr uint32_t DS_INVALID_TOKEN_ID = 0xFFFFFFFFu;

// DeepInfer-native low-precision KV cache byte widths per token:
// - SWA window KV (V41_FORMAT):        512 x FP8 E4M3FN + 16 x UE8M0 (per-32) = 528 B/tok
// - Main compressed KV (V41_FP4_FORMAT): 512 x FP4 E2M1  + 32 x E4M3FN (per-16) = 288 B/tok
// - Indexer K (FP4_INDEX_KV_FORMAT):   128 x FP4 E2M1   +  4 x UE8M0 (per-32) =  68 B/tok
static constexpr int DS_WIN_KV_BYTES = 528;
static constexpr int DS_COMP_KV_BYTES = 288;
static constexpr int DS_INDEX_K_BYTES = 68;

__device__ __forceinline__ float ds_fp8_e4m3_to_f32(uint8_t sf) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(sf, __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&h));
}

__device__ __forceinline__ uint8_t ds_f32_to_fp8_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

// Exact ceiling power-of-two UE8M0 scale byte for MXFP8 / MXFP4 block quantization.
__device__ __forceinline__ uint8_t ds_f32_to_ue8m0_ceil(float val) {
    if (!(val > 0.0f) || !isfinite(val)) {
        return 127u;
    }
    uint32_t bits = __float_as_uint(val);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) {
        exp += 1;
    }
    if (exp < 1) exp = 1;
    if (exp > 254) exp = 254;
    return static_cast<uint8_t>(exp);
}

// Exact reciprocal of ue8m0_to_f32(sf): 2^(127 - sf) = ue8m0_to_f32(254 - sf).
__device__ __forceinline__ float ds_ue8m0_inv_f32(uint8_t sf) {
    int inv_exp = 254 - static_cast<int>(sf);
    if (inv_exp < 1) inv_exp = 1;
    if (inv_exp > 254) inv_exp = 254;
    return __uint_as_float(static_cast<uint32_t>(inv_exp) << 23);
}

// Native SM103 hardware FP32x2 -> packed FP4 E2M1x2 (low nibble = a, high nibble = b).
__device__ __forceinline__ uint8_t ds_f32x2_to_fp4x2(float a, float b) {
    return static_cast<uint8_t>(
        __nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest));
}

// Decode 2 packed FP4 E2M1 nibbles * scale -> packed BF16x2 (uint32_t).
__device__ __forceinline__ uint32_t ds_fp4x2_to_bf16x2_scaled(uint8_t packed, float scale) {
    float2 f = fp4x2_e2m1_to_float2(packed);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f.x * scale, f.y * scale);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

// Load 8 consecutive elements (d_blk in 0..63) of a 528-byte MXFP8 SWA KV row -> uint4 (8 BF16).
__device__ __forceinline__ uint4 ds_load_win_mxfp8_as_bf16x8(const uint8_t* row, int d_blk) {
    uint2 p8 = __ldg(reinterpret_cast<const uint2*>(row + d_blk * 8));
    float sc = ue8m0_to_f32(__ldg(row + 512 + (d_blk >> 2)));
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

// Load 8 consecutive elements (d_blk in 0..63) of a 288-byte FP4-E4M3 main KV row -> uint4 (8 BF16).
__device__ __forceinline__ uint4 ds_load_comp_fp4_as_bf16x8(const uint8_t* row, int d_blk) {
    uint32_t p4 = __ldg(reinterpret_cast<const uint32_t*>(row + d_blk * 4));
    float sc = ds_fp8_e4m3_to_f32(__ldg(row + 256 + (d_blk >> 1)));
    return make_uint4(
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>(p4 & 0xFFu), sc),
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>((p4 >> 8) & 0xFFu), sc),
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>((p4 >> 16) & 0xFFu), sc),
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>((p4 >> 24) & 0xFFu), sc));
}

// Load 8 consecutive elements (d_blk in 0..15) of a 68-byte MXFP4 indexer K row -> uint4 (8 BF16).
__device__ __forceinline__ uint4 ds_load_index_mxfp4_as_bf16x8(const uint8_t* row, int d_blk) {
    uint32_t p4 = __ldg(reinterpret_cast<const uint32_t*>(row + d_blk * 4));
    float sc = ue8m0_to_f32(__ldg(row + 64 + (d_blk >> 2)));
    return make_uint4(
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>(p4 & 0xFFu), sc),
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>((p4 >> 8) & 0xFFu), sc),
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>((p4 >> 16) & 0xFFu), sc),
        ds_fp4x2_to_bf16x2_scaled(static_cast<uint8_t>((p4 >> 24) & 0xFFu), sc));
}

// Wave 23C: Zero-ABI-change hot-expert replica ownership check packed into `DsMxfp4ExpertPtrs.is_hbm`:
//   bit 0:      HBM residency flag (`1` = GDDR7/HBM, `0` = UVA)
//   bits 8..15: `replica_cnt` (`0` or `1` = single owner; `2..16` = replicated across `replica_cnt` ranks)
//   bits 16..23: `replica_idx` (`0 .. replica_cnt - 1`; `0` = primary Cov-EPLB owner)
__device__ __forceinline__ bool ds_replica_owns_tok(int meta, int tok) {
    int rcnt = (meta >> 8) & 0xFF;
    if (rcnt <= 1) return true;
    int ridx = (meta >> 16) & 0xFF;
    int rem = ((rcnt & (rcnt - 1)) == 0) ? (tok & (rcnt - 1)) : (tok % rcnt);
    return rem == ridx;
}

__device__ __forceinline__ bool ds_argmax_better(
    float cand_v, uint32_t cand_i, float cur_v, uint32_t cur_i) {
    if (cand_i == DS_INVALID_TOKEN_ID || !isfinite(cand_v)) return false;
    if (cur_i == DS_INVALID_TOKEN_ID) return true;
    return (cand_v > cur_v) || (cand_v == cur_v && cand_i < cur_i);
}

// =============================================================================
// Wave 70B: Spatial %smid Inner-Spine 1-CTA/SM Pigeonhole Placement Helpers
// =============================================================================
extern "C" {
const int32_t* ds_cuda_get_sm_rank_by_smid(int dev_id);
int ds_cuda_get_sm_count(int dev_id);
}

static constexpr int DS_INNER_SPINE_TARGET_SMEM = 52 * 1024;
static constexpr int DS_INNER_SPINE_MAX_DYN_SMEM = 65536;

// Runtime A/B toggle: SAGE_SMID_INNER_SPINE (default OFF — software SMEM pigeonhole with early exit
// drops inner CTAs during GigaThread dispatch stagger / aux_stream overlap; keep opt-in for experiments).
static inline bool ds_smid_inner_spine_enabled() {
    static bool enabled = []() {
        const char* v = getenv("SAGE_SMID_INNER_SPINE");
        if (!v || !*v) return false;
        return (strcmp(v, "1") == 0 || strcmp(v, "true") == 0 || strcmp(v, "on") == 0);
    }();
    return enabled;
}

// Maps executing CTA's physical %smid to work index 0..n_work-1 via boot-calibrated L2 rank LUT.
// When sm_rank == nullptr (fallback / disabled), returns blockIdx.x directly.
// Returns -1 on outer-ring idle CTAs (caller exits immediately after ds_pdl_trigger()).
__device__ __forceinline__ int ds_inner_spine_wid(
    const int32_t* __restrict__ sm_rank, int n_work) {
    if (!sm_rank) return static_cast<int>(blockIdx.x);
    uint32_t smid = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    int wid = __ldg(sm_rank + (smid & 255u));
    return (wid < n_work) ? wid : -1;
}

// Computes 1-CTA/SM pigeonhole launch parameters for non-overlapped <=max_n_work main-stream kernels.
// On SM120 (100 KiB SMEM/SM), total_smem >= 52 KiB forces strictly <= 1 CTA/SM, guaranteeing
// exact 1-to-1 placement of sm_count CTAs across all physical SMs with 0 atomics and 100%
// CUDA-Graph safety. Only activates after boot-time ds_cuda_calibrate_sm_l2_order() has set
// cudaFuncAttributeMaxDynamicSharedMemorySize and published sm_rank.
static inline void ds_inner_spine_launch_cfg(
    int dev_id,
    int n_work,
    int max_n_work,
    int base_smem_bytes,
    int* out_grid_x,
    int* out_smem_bytes,
    const int32_t** out_sm_rank,
    int static_smem_bytes = 0) {
    const int32_t* sm_rank = ds_cuda_get_sm_rank_by_smid(dev_id);
    const int sm_count = ds_cuda_get_sm_count(dev_id);
    const int total_base = base_smem_bytes + static_smem_bytes;
    if (ds_smid_inner_spine_enabled()
        && n_work > 0 && n_work <= max_n_work
        && sm_count >= 128
        && total_base <= DS_INNER_SPINE_TARGET_SMEM
        && sm_rank != nullptr) {
        *out_grid_x = sm_count;
        int req_dyn = DS_INNER_SPINE_TARGET_SMEM - static_smem_bytes;
        if (req_dyn < base_smem_bytes) req_dyn = base_smem_bytes;
        *out_smem_bytes = req_dyn;
        *out_sm_rank = sm_rank;
    } else {
        *out_grid_x = n_work;
        *out_smem_bytes = base_smem_bytes;
        *out_sm_rank = nullptr;
    }
}
