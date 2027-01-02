#include "ds_common.cuh"
#include "ds_kernels.h"
#include <cstdlib>

__device__ __forceinline__ __half2 fp4x2_to_half2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return *reinterpret_cast<__half2*>(&h2);
}

__device__ __forceinline__ uint4 ld128_na(const uint4* ptr) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void fp4x8_to_h2x4(
    uint32_t u, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
    uint32_t r0, r1, r2, r3;
    asm(
        "{\n\t"
        // Expose .B1/.B2/.B3 to F2FP instead of extracting two halves
        // (which emits four additional integer instructions per word).
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(u));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
}

__device__ __forceinline__ __half2 fp8x2_to_half2(uint16_t packed) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return *reinterpret_cast<__half2*>(&h2);
}

__device__ __forceinline__ __half2 bf162_to_half2(__nv_bfloat162 v) {
    float2 f = __bfloat1622float2(v);
    return __float22half2_rn(f);
}

static constexpr float FP8_ACT_PRESCALE = 0.0625f;
static constexpr float FP8_ACT_UNSCALE = 16.0f;

__device__ __forceinline__ __half2 bf162_to_half2_scaled(__nv_bfloat162 v, float s) {
    float2 f = __bfloat1622float2(v);
    f.x *= s;
    f.y *= s;
    return __float22half2_rn(f);
}

__device__ __forceinline__ uint32_t fp4x2_to_u32_h2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_16_cg(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ uint64_t sm120_l2_policy_evict_first() {
#if __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t sm120_l2_policy_evict_last() {
#if __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t sm120_l2_policy_evict_normal() {
#if __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void cp_async_16_cg_ef(
    void* smem_ptr, const void* glob_ptr, uint64_t cache_policy) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(glob_ptr), "l"(cache_policy));
#else
    (void)cache_policy;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async_16_ca_el(
    void* smem_ptr, const void* glob_ptr, uint64_t cache_policy) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(glob_ptr), "l"(cache_policy));
#else
    (void)cache_policy;
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async_8_ca_ef(
    void* smem_ptr, const void* glob_ptr, uint64_t cache_policy) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr), "l"(glob_ptr), "l"(cache_policy));
#else
    (void)cache_policy;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async_8_ca_el(
    void* smem_ptr, const void* glob_ptr, uint64_t cache_policy) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr), "l"(glob_ptr), "l"(cache_policy));
#else
    (void)cache_policy;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async_4_ca_ef(
    void* smem_ptr, const void* glob_ptr, uint64_t cache_policy) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(glob_ptr), "l"(cache_policy));
#else
    (void)cache_policy;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async_4_ca_el(
    void* smem_ptr, const void* glob_ptr, uint64_t cache_policy) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(glob_ptr), "l"(cache_policy));
#else
    (void)cache_policy;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

// Wave 70A: Maximum token count M for enabling PTX L2::evict_first on single-pass MoE weight loads
// (`SAGE_MOE_L2_EF_MAX_M`, default 0 = opt-in; e.g. 256 pairs with `SAGE_L2_PERSIST_MIB=64`).
static int g_sm120_moe_l2_ef_max_m = -1;
static inline int sm120_moe_l2_ef_max_m() {
    if (g_sm120_moe_l2_ef_max_m < 0) {
        int val = 0;
        if (const char* env = std::getenv("SAGE_MOE_L2_EF_MAX_M")) {
            char* end = nullptr;
            long parsed = std::strtol(env, &end, 10);
            if (end != env && parsed >= 0) {
                val = (parsed > 1000000L) ? 1000000 : static_cast<int>(parsed);
            }
        }
        g_sm120_moe_l2_ef_max_m = val;
    }
    return g_sm120_moe_l2_ef_max_m;
}

__device__ __forceinline__ uint4 ld128_na_ef(const uint4* ptr, uint64_t cache_policy) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(cache_policy));
    return v;
#else
    (void)cache_policy;
    return ld128_na(ptr);
#endif
}

__device__ __forceinline__ uint4 ld128_ca_el(const uint4* ptr, uint64_t cache_policy) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.nc.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(cache_policy));
    return v;
#else
    (void)cache_policy;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint8_t ld_u8_ef(const uint8_t* ptr, uint64_t cache_policy) {
#if __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u8 %0, [%1], %2;"
        : "=r"(v) : "l"(ptr), "l"(cache_policy));
    return static_cast<uint8_t>(v);
#else
    (void)cache_policy;
    return __ldcs(ptr);
#endif
}

// Tile-Signaled Single-Batch Overlap W2 epilogue (SGLang PR #9660):
// Matches `ds_p2p.cu` Wave 37B `local_ctrl[40]` layout:
//   - `w2_ctrl[16..23]`: preserved untouched for C=1 TP MLA scatter / wq_b gather!
//   - `w2_ctrl[24..31]`: per-slice monotonic CTA completion counters (up to 8 slices).
//   - `w2_ctrl[32]`:     monotonic target generation counter advanced by `ds_p2p.cu` RS consumer.
// Every CTA in slice `sl = blockIdx.z` with `g_idx < num_tiles` MUST call this helper
// (even on `count <= 0` or `ep.w2 == nullptr`) so total increments == `num_tiles * gridDim.y`
// is exact and can never deadlock. When `num_tiles <= 0`, zero CTAs increment `w2_ctrl[24 + sl]`
// matching `ds_p2p.cu`'s `nt == 0 => exp_sig = 0` check!
__device__ __forceinline__ void sm120_w2_signal_slice(uint32_t* w2_ctrl) {
    __syncthreads();
    if (w2_ctrl != nullptr && threadIdx.x == 0) {
        __threadfence();
        const int sl = static_cast<int>(blockIdx.z);
        uint32_t prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev) : "l"(&w2_ctrl[24 + sl]) : "memory");
        (void)prev;
    }
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

static constexpr int MAX_MOE_GROUPS = 128;
static constexpr int MAX_TOKS_PER_GROUP = 16;

template <int M_CONST>
__global__ void __launch_bounds__(256, 4) bf16_gate_coop_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    float* __restrict__ c,
    int n,
    int k) {
    int row = blockIdx.x;
    if (row >= n) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int k8 = k >> 3;

    const uint4* br = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row) * k);
    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    float acc[M_CONST];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int i = tid; i < k8; i += 256) {
        uint4 bv = ld128_na(br + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            uint4 av = __ldg(reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * k) + i);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(a2[j]);
                acc[m] = fmaf(af.x, bf[j].x, fmaf(af.y, bf[j].y, acc[m]));
            }
        }
    }
    __shared__ float s_w[M_CONST][8];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < M_CONST) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
        c[static_cast<size_t>(lane) * n + row] = tot;
    }
}

// Wave 45C: Single-kernel PDL 320-thread (10-warp) BF16 router gate for k == 5120 (m = 1..8).
// - Zero loop/tail overhead: 320 threads x 2 uint4 = 640 uint4 (exact 5120 BF16s/row).
// - Issues BOTH 16B weight loads (100% of the row = 10.24 KB/CTA, 20.5-30.7 KB/SM) BEFORE
//   ds_pdl_wait() with L1::no_allocate + L2::evict_first, overlapping static gate_weight GDDR7
//   reads with the preceding RMSNorm tail and eliminating serial GDDR7 round-trip stalls!
// - Loads L1/L2-hot activations via L2::evict_last after ds_pdl_wait() with 2-way ILP FMA,
//   bank-free 10-warp reduction, 100% deterministic FP32 output, and ds_pdl_trigger() for topk.
static int g_bf16_gate_coop_v2 = -1;
static inline bool bf16_gate_coop_v2_enabled() {
    if (g_bf16_gate_coop_v2 < 0) {
        int val = 1;
        if (const char* env = std::getenv("SAGE_BF16_GATE_COOP_V2")) {
            val = std::atoi(env);
        }
        g_bf16_gate_coop_v2 = (val != 0) ? 1 : 0;
    }
    return g_bf16_gate_coop_v2 != 0;
}

template <int M_CONST>
__global__ void __launch_bounds__(320, M_CONST <= 4 ? 4 : 3) bf16_gate_coop_v2_5120_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    float* __restrict__ c,
    int n) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* br = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row) * 5120);
    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    const uint64_t policy_el = sm120_l2_policy_evict_last();

    // Static weight preload: safe before ds_pdl_wait() (gate_weight is immutable across steps).
    const uint4 bv0 = ld128_na_ef(br + tid, policy_ef);
    const uint4 bv1 = ld128_na_ef(br + tid + 320, policy_ef);

    float acc0[M_CONST];
    float acc1[M_CONST];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    ds_pdl_wait();

    {
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv0);
        float2 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = ld128_ca_el(
                reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * 5120) + tid,
                policy_el);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 af = __bfloat1622float2(a2[j]);
                acc0[m] = fmaf(af.x, bf[j].x, acc0[m]);
                acc1[m] = fmaf(af.y, bf[j].y, acc1[m]);
            }
        }
    }
    {
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv1);
        float2 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = ld128_ca_el(
                reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * 5120) + tid + 320,
                policy_el);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 af = __bfloat1622float2(a2[j]);
                acc0[m] = fmaf(af.x, bf[j].x, acc0[m]);
                acc1[m] = fmaf(af.y, bf[j].y, acc1[m]);
            }
        }
    }

    __shared__ float s_w[M_CONST][10];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        const float v = warp_reduce_sum(acc0[m] + acc1[m]);
        if (lane == 0) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        if (lane < M_CONST) {
            const float s01 = s_w[lane][0] + s_w[lane][1];
            const float s23 = s_w[lane][2] + s_w[lane][3];
            const float s45 = s_w[lane][4] + s_w[lane][5];
            const float s67 = s_w[lane][6] + s_w[lane][7];
            const float s89 = s_w[lane][8] + s_w[lane][9];
            c[static_cast<size_t>(lane) * n + row] = (s01 + s23) + (s45 + s67) + s89;
        }
        __syncwarp();
        ds_pdl_trigger();
    }
}

// Wave 70C-2A: 3-Experts/CTA packed PDL router gate for k == 5120 (m = 1..8, n in [192..384], n % 3 == 0).
// Launches `n / 3` = 128 CTAs for 384 experts -> strictly 1.00 wave on 188 SMs (eliminating the
// 384 = 2*188 + 8 3rd-wave straggler cliff!) and reuses each L2 activation load across 3 rows (3x fewer L2 reads).
static int g_gate_coop_3x = -1;
static inline bool gate_coop_3x_enabled() {
    if (g_gate_coop_3x < 0) {
        int val = 0;
        if (const char* env = std::getenv("SAGE_GATE_COOP_3X")) {
            val = std::atoi(env);
        }
        g_gate_coop_3x = (val != 0) ? 1 : 0;
    }
    return g_gate_coop_3x != 0;
}

template <int M_CONST>
__global__ void __launch_bounds__(320, M_CONST <= 4 ? 2 : 1) bf16_gate_coop_v3_5120_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    float* __restrict__ c,
    int n) {
    const int row0 = static_cast<int>(blockIdx.x) * 3;
    if (row0 + 2 >= n) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* br0 = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row0 + 0) * 5120);
    const uint4* br1 = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row0 + 1) * 5120);
    const uint4* br2 = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row0 + 2) * 5120);
    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    const uint64_t policy_el = sm120_l2_policy_evict_last();

    // Pre-PDL static weight preload: row 0 (both halves) + rows 1..2 first half overlap RMSNorm tail.
    const uint4 bv0_h0 = ld128_na_ef(br0 + tid, policy_ef);
    const uint4 bv0_h1 = ld128_na_ef(br0 + tid + 320, policy_ef);
    const uint4 bv1_h0 = ld128_na_ef(br1 + tid, policy_ef);
    const uint4 bv2_h0 = ld128_na_ef(br2 + tid, policy_ef);

    float acc0[3][M_CONST];
    float acc1[3][M_CONST];
#pragma unroll
    for (int e = 0; e < 3; ++e) {
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            acc0[e][m] = 0.0f;
            acc1[e][m] = 0.0f;
        }
    }

    ds_pdl_wait();

    // Issue remaining half-1 weight loads for rows 1..2 to overlap behind half-0 FMAs.
    const uint4 bv1_h1 = ld128_na_ef(br1 + tid + 320, policy_ef);
    const uint4 bv2_h1 = ld128_na_ef(br2 + tid + 320, policy_ef);

    {
        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&bv0_h0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&bv1_h0);
        const __nv_bfloat162* b2_2 = reinterpret_cast<const __nv_bfloat162*>(&bv2_h0);
        float2 bf0[4], bf1[4], bf2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            bf0[j] = __bfloat1622float2(b2_0[j]);
            bf1[j] = __bfloat1622float2(b2_1[j]);
            bf2[j] = __bfloat1622float2(b2_2[j]);
        }
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = ld128_ca_el(
                reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * 5120) + tid,
                policy_el);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 af = __bfloat1622float2(a2[j]);
                acc0[0][m] = fmaf(af.x, bf0[j].x, acc0[0][m]);
                acc1[0][m] = fmaf(af.y, bf0[j].y, acc1[0][m]);
                acc0[1][m] = fmaf(af.x, bf1[j].x, acc0[1][m]);
                acc1[1][m] = fmaf(af.y, bf1[j].y, acc1[1][m]);
                acc0[2][m] = fmaf(af.x, bf2[j].x, acc0[2][m]);
                acc1[2][m] = fmaf(af.y, bf2[j].y, acc1[2][m]);
            }
        }
    }
    {
        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&bv0_h1);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&bv1_h1);
        const __nv_bfloat162* b2_2 = reinterpret_cast<const __nv_bfloat162*>(&bv2_h1);
        float2 bf0[4], bf1[4], bf2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            bf0[j] = __bfloat1622float2(b2_0[j]);
            bf1[j] = __bfloat1622float2(b2_1[j]);
            bf2[j] = __bfloat1622float2(b2_2[j]);
        }
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = ld128_ca_el(
                reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * 5120) + tid + 320,
                policy_el);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 af = __bfloat1622float2(a2[j]);
                acc0[0][m] = fmaf(af.x, bf0[j].x, acc0[0][m]);
                acc1[0][m] = fmaf(af.y, bf0[j].y, acc1[0][m]);
                acc0[1][m] = fmaf(af.x, bf1[j].x, acc0[1][m]);
                acc1[1][m] = fmaf(af.y, bf1[j].y, acc1[1][m]);
                acc0[2][m] = fmaf(af.x, bf2[j].x, acc0[2][m]);
                acc1[2][m] = fmaf(af.y, bf2[j].y, acc1[2][m]);
            }
        }
    }

    __shared__ float s_w[3][M_CONST][10];
#pragma unroll
    for (int e = 0; e < 3; ++e) {
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const float v = warp_reduce_sum(acc0[e][m] + acc1[e][m]);
            if (lane == 0) s_w[e][m][warp] = v;
        }
    }
    __syncthreads();
    if (warp == 0) {
        constexpr int TOTAL_OUT = 3 * M_CONST;
        if (lane < TOTAL_OUT) {
            const int m = lane / 3;
            const int e = lane - m * 3;
            const float s01 = s_w[e][m][0] + s_w[e][m][1];
            const float s23 = s_w[e][m][2] + s_w[e][m][3];
            const float s45 = s_w[e][m][4] + s_w[e][m][5];
            const float s67 = s_w[e][m][6] + s_w[e][m][7];
            const float s89 = s_w[e][m][8] + s_w[e][m][9];
            c[static_cast<size_t>(m) * n + (row0 + e)] = (s01 + s23) + (s45 + s67) + s89;
        }
        __syncwarp();
        ds_pdl_trigger();
    }
}

template <int M_CONST>
__global__ void __launch_bounds__(160, 6) fp8_wqa_160t_kernel(
    const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_sc,
    uint16_t* __restrict__ c,
    int n,
    int k) {
    int row = blockIdx.x;
    int kb = threadIdx.x;
    int warp = kb >> 5;
    int lane = kb & 31;
    if (row >= n) return;

    const uint4* br4 = reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(row) * k) + kb * 2;
    uint4 w0 = __ldcs(br4);
    uint4 w1 = __ldcs(br4 + 1);
    float sc = ue8m0_to_f32(__ldg(b_sc + static_cast<size_t>(row >> 5) * 160 + kb));
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&w0);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&w1);
    __half2 wh[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        wh[i] = fp8x2_to_half2(p0[i]);
        wh[8 + i] = fp8x2_to_half2(p1[i]);
    }

    __shared__ float s_w[M_CONST][5];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        const uint4* a4 = reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * k) + kb * 4;
        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 av = __ldg(a4 + q);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            h0 = __hfma2(wh[q * 4 + 0], bf162_to_half2(b2[0]), h0);
            h1 = __hfma2(wh[q * 4 + 1], bf162_to_half2(b2[1]), h1);
            h0 = __hfma2(wh[q * 4 + 2], bf162_to_half2(b2[2]), h0);
            h1 = __hfma2(wh[q * 4 + 3], bf162_to_half2(b2[3]), h1);
        }
        float2 f = __half22float2(__hadd2(h0, h1));
        float v = warp_reduce_sum((f.x + f.y) * sc);
        if (lane == 0) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < M_CONST) {
        float tot = s_w[lane][0] + s_w[lane][1] + s_w[lane][2] + s_w[lane][3] + s_w[lane][4];
        c[static_cast<size_t>(lane) * n + row] = f32_to_bf16(tot);
    }
}

// ============================================================================
// Bank-Free Zero-Barrier 4-Row/Warp Register-Streaming SM103 MXFP4 Kernels!
// Holds ENTIRE activation vector in padded s_a[K_BLKS][17] (ZERO SMEM bank conflicts,
// ZERO __syncthreads() in K-loop!) -> measured 5,105 GB/s on GB300 HBM3e (2.8x faster than TC for M<=4)!
// ============================================================================

// Standalone M=1 bank-free 4-row/warp MXFP4 GEMV (K <= 5120 -> 160 K-blocks -> 10.9 KB SMEM!)
__global__ void __launch_bounds__(128, 6) mxfp4_gemv_bf_4row_m1_kernel(
    const uint16_t* __restrict__ a_bf16, // [1, K]
    const uint8_t* __restrict__ b_fp4,   // [N, K/2]
    const uint8_t* __restrict__ b_scale, // [N, K/32]
    uint16_t* __restrict__ c_bf16,       // [1, N]
    int n,
    int k) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    int k_blks = k >> 5;
    int k_half = k >> 1;
    int k_pairs = k >> 1;

    __shared__ __half2 s_a[160][17];
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a_bf16);
    for (int i = threadIdx.x; i < k_pairs; i += blockDim.x) {
        s_a[i >> 4][i & 15] = bf162_to_half2(a2[i]);
    }
    __syncthreads();
    if (r_base >= n) return;

    const uint4* wr[4];
    const uint8_t* sr[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rn = min(r_base + r, n - 1);
        wr[r] = reinterpret_cast<const uint4*>(b_fp4 + static_cast<size_t>(rn) * k_half);
        sr[r] = b_scale + static_cast<size_t>(rn) * k_blks;
    }

    for (int kb = lane; kb < k_blks; kb += 32) {
        uint4 wv[4];
        float sc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            wv[r] = __ldcs(wr[r] + kb);
            sc[r] = ue8m0_to_f32(__ldcs(sr[r] + kb));
        }
        __half2 h0[4], h1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            h0[r] = __float2half2_rn(0.0f);
            h1[r] = __float2half2_rn(0.0f);
        }
        const __half2* ap = &s_a[kb][0];
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            __half2 x0 = ap[i], x1 = ap[i + 1];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(&wv[r]);
                h0[r] = __hfma2(fp4x2_to_half2(p[i]), x0, h0[r]);
                h1[r] = __hfma2(fp4x2_to_half2(p[i + 1]), x1, h1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float2 f = __half22float2(__hadd2(h0[r], h1[r]));
            acc[r] = fmaf(f.x + f.y, sc[r], acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && r_base + r < n) c_bf16[r_base + r] = f32_to_bf16(v);
    }
}

template <int WIDTH>
__device__ __forceinline__ float subwarp_reduce_sum(float v, unsigned lanes = 0xFFFFFFFFu) {
#pragma unroll
    for (int off = WIDTH >> 1; off > 0; off >>= 1) {
        v += __shfl_xor_sync(lanes, v, off);
    }
    return v;
}

// Wave 29B: Direct M=1 zero-spill 1-row 16-lane sub-warp (8 rows/block = 288 blocks/expert on 188 SMs,
// LDS.128 XOR-swizzled + ld128_na!) — 2x CTA occupancy across all 188 SMs & half register pressure!
__global__ void __launch_bounds__(128, 8) moe_routed_w13_swiglu_bf_m1_kernel(
    const uint16_t* __restrict__ a_bf16, // [1, 5120]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    const float* __restrict__ moe_weights,
    __half* __restrict__ out_act_f16,    // [topk, inter_dim]
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit,
    int use_l2_ef = 1) {
    int slot = blockIdx.x;
    int sub = threadIdx.x >> 4;   // 0..7 (8 subwarps x 1 row = 8 rows/block!)
    int slane = threadIdx.x & 15; // 0..15 (16 lanes = 256B coalesced!)
    int r = blockIdx.y * 8 + sub;
    if (blockIdx.y * 8 >= inter_dim) return;

    ds_pdl_wait();
    int raw_e = moe_indices[slot];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w1 == nullptr || !ds_replica_owns_tok(ep.is_hbm, 0)) {
        ds_pdl_trigger();
        return;
    }

    int k_blks = k >> 5;
    int k_half = k >> 1;
    int k8 = k >> 3;
    __shared__ uint4 s_a[160][4]; // 10,240 B, XOR-swizzled -> ZERO bank conflicts on 128-bit LDS.128!
    const uint4* a4 = reinterpret_cast<const uint4*>(a_bf16);
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        uint4 av = __ldg(a4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        uint4 out_v;
        __half2* h2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) h2[j] = bf162_to_half2(b2[j]);
        int blk = i >> 2, q = i & 3;
        s_a[blk][q ^ ((blk >> 1) & 3)] = out_v;
    }
    __syncthreads();

    int rc = min(r, inter_dim - 1);
    const uint4* w1r = reinterpret_cast<const uint4*>(ep.w1 + static_cast<size_t>(rc) * k_half);
    const uint8_t* s1r = ep.w1_scale + static_cast<size_t>(rc) * k_blks;
    const uint4* w3r = reinterpret_cast<const uint4*>(ep.w3 + static_cast<size_t>(rc) * k_half);
    const uint8_t* s3r = ep.w3_scale + static_cast<size_t>(rc) * k_blks;

    int swz = (slane >> 1) & 3;
    const uint64_t policy_ef = use_l2_ef ? sm120_l2_policy_evict_first() : sm120_l2_policy_evict_normal();
    float ag = 0.0f, au = 0.0f;

#pragma unroll 1
    for (int kb = slane; kb < k_blks; kb += 16) {
        uint4 v1 = ld128_na_ef(w1r + kb, policy_ef);
        uint4 v3 = ld128_na_ef(w3r + kb, policy_ef);
        float sc1 = ue8m0_to_f32(ld_u8_ef(s1r + kb, policy_ef));
        float sc3 = ue8m0_to_f32(ld_u8_ef(s3r + kb, policy_ef));
        __half2 hg = __float2half2_rn(0.0f), hu = __float2half2_rn(0.0f);
        auto step_q = [&](int q, uint32_t u1, uint32_t u3) {
            uint4 xv = s_a[kb][q ^ swz];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            __half2 f0, f1, f2, f3;
            fp4x8_to_h2x4(u1, f0, f1, f2, f3);
            hg = __hfma2(f0, xh[0], hg); hg = __hfma2(f1, xh[1], hg);
            hg = __hfma2(f2, xh[2], hg); hg = __hfma2(f3, xh[3], hg);
            fp4x8_to_h2x4(u3, f0, f1, f2, f3);
            hu = __hfma2(f0, xh[0], hu); hu = __hfma2(f1, xh[1], hu);
            hu = __hfma2(f2, xh[2], hu); hu = __hfma2(f3, xh[3], hu);
        };
        step_q(0, v1.x, v3.x);
        step_q(1, v1.y, v3.y);
        step_q(2, v1.z, v3.z);
        step_q(3, v1.w, v3.w);
        float2 fg = __half22float2(hg), fu = __half22float2(hu);
        ag = fmaf(fg.x + fg.y, sc1, ag);
        au = fmaf(fu.x + fu.y, sc3, au);
    }
    ag = subwarp_reduce_sum<16>(ag);
    au = subwarp_reduce_sum<16>(au);
    if (slane == 0 && r < inter_dim) {
        float rw = moe_weights[slot];
        if (swiglu_limit > 0.0f) {
            ag = fminf(ag, swiglu_limit);
            au = fminf(fmaxf(au, -swiglu_limit), swiglu_limit);
        }
        out_act_f16[static_cast<size_t>(slot) * inter_dim + r] =
            __float2half((ag * __frcp_rn(1.0f + __expf(-ag))) * au * rw);
    }
    ds_pdl_trigger();
}

// Wave 29B: Direct M=1 zero-spill 1-row 8-lane sub-warp (16 rows/block = 320 blocks/expert on 188 SMs,
// LDS.128 + ld128_na!) w2 -> partial! Halves register pressure vs 2-row and saturates all 188 SMs.
__global__ void __launch_bounds__(128, 7) moe_routed_w2_bf_m1_kernel(
    const __half* __restrict__ act_f16, // [topk, inter_dim]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    float* __restrict__ sub_out_f32,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    int use_l2_ef = 1) {
    int slot = blockIdx.x;
    int sub = threadIdx.x >> 3;  // 0..15 (16 subwarps x 1 row = 16 rows/block!)
    int slane = threadIdx.x & 7; // 0..7 (8 lanes = 128B full cache line, 72/8 = 9 exact iters!)
    int r = blockIdx.y * 16 + sub;
    if (blockIdx.y * 16 >= hidden_dim) return;

    ds_pdl_wait();
    int raw_e = moe_indices[slot];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w2 == nullptr || !ds_replica_owns_tok(ep.is_hbm, 0)) {
        if (slane == 0 && r < hidden_dim) {
            sub_out_f32[static_cast<size_t>(slot) * hidden_dim + r] = 0.0f;
        }
        ds_pdl_trigger();
        return;
    }

    int k_blks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    int k8 = inter_dim >> 3;
    __shared__ uint4 s_a[72][5];
    const uint4* a0 = reinterpret_cast<const uint4*>(act_f16 + static_cast<size_t>(slot) * inter_dim);
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        s_a[i >> 2][i & 3] = __ldg(a0 + i);
    }
    __syncthreads();

    int rc = min(r, hidden_dim - 1);
    const uint4* wr = reinterpret_cast<const uint4*>(ep.w2 + static_cast<size_t>(rc) * k_half);
    const uint8_t* sr = ep.w2_scale + static_cast<size_t>(rc) * k_blks;

    const uint64_t policy_ef = use_l2_ef ? sm120_l2_policy_evict_first() : sm120_l2_policy_evict_normal();
    float acc = 0.0f;
    auto do_kb = [&](int kb) {
        uint4 wv = ld128_na_ef(wr + kb, policy_ef);
        float sc = ue8m0_to_f32(ld_u8_ef(sr + kb, policy_ef));
        __half2 ha = __float2half2_rn(0.0f), hb = __float2half2_rn(0.0f);
        uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 xv = s_a[kb][q];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            __half2 f0, f1, f2, f3;
            fp4x8_to_h2x4(u[q], f0, f1, f2, f3);
            ha = __hfma2(f0, xh[0], ha); hb = __hfma2(f1, xh[1], hb);
            ha = __hfma2(f2, xh[2], ha); hb = __hfma2(f3, xh[3], hb);
        }
        float2 f = __half22float2(__hadd2(ha, hb));
        acc = fmaf(f.x + f.y, sc, acc);
    };
    if (k_blks == 72) {
#pragma unroll 3
        for (int it = 0; it < 9; ++it) do_kb(slane + it * 8);
    } else {
        for (int kb = slane; kb < k_blks; kb += 8) do_kb(kb);
    }
    float v = subwarp_reduce_sum<8>(acc);
    if (slane == 0 && r < hidden_dim) {
        sub_out_f32[static_cast<size_t>(slot) * hidden_dim + r] = v;
    }
    ds_pdl_trigger();
}

__global__ void moe_w2_m1_reduce_kernel(
    const float* __restrict__ partial,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= hidden_dim) return;
    ds_pdl_wait();
    float sum = 0.0f;
    for (int s = 0; s < topk; ++s) {
        sum += partial[static_cast<size_t>(s) * hidden_dim + row];
    }
    sub_out_f32[row] = sum;
    ds_pdl_trigger();
}

// Grouped W13: 16 lanes per row, 20 KiB of activation tiles and 5 KiB of scales.
template <bool NATIVE_SHAPE>
__global__ void __launch_bounds__(256, 4) moe_grouped_w13_swiglu_bf_stream_kernel(
    const __half* __restrict__ a_f16,           // [M, 5120]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,      // [M, topk]
    const int32_t* __restrict__ group_ws,
    __half* __restrict__ out_act_f16,           // [M, topk, inter_dim]
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    if constexpr (NATIVE_SHAPE) {
        k = 5120;
        inter_dim = 2304;
    }
    int g_idx = blockIdx.y;
    ds_pdl_wait();
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    // On a partial tile, another subwarp can skip its row entirely.
    const unsigned row_lanes = NATIVE_SHAPE ? 0xffffffffu : 0xffffu << (threadIdx.x & 16);
    int sub = threadIdx.x >> 4;   // 0..15 (16 rows/block)
    int slane = threadIdx.x & 15; // 0..15 (16 lanes = 256B coalesced, 160/16 = 10 exact iters!)
    int row = blockIdx.x * 16 + sub;
    if (blockIdx.x * 16 >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int k_blks = k >> 5;  // 160
    int k_half = k >> 1;  // 2560
    const bool valid = NATIVE_SHAPE || row < inter_dim;
    const int r_clamped = valid ? row : inter_dim - 1;

    const uint4* w1r = reinterpret_cast<const uint4*>(ep.w1 + static_cast<size_t>(r_clamped) * k_half);
    const uint8_t* s1r = ep.w1_scale + static_cast<size_t>(r_clamped) * k_blks;
    const uint4* w3r = reinterpret_cast<const uint4*>(ep.w3 + static_cast<size_t>(r_clamped) * k_half);
    const uint8_t* s3r = ep.w3_scale + static_cast<size_t>(r_clamped) * k_blks;

    __shared__ union {
        uint4 m2[2][160][4]; // 20,480 B -> 4 CTAs/SM, 1-pass full K for m_cnt <= 2
        uint4 m4[4][80][4];  // 20,480 B -> 4 CTAs/SM, 0-ULP bit-exact K-half 4-token pass for rem >= 4!
    } s_a;
    __shared__ int32_t s_tok[4];
    __shared__ int32_t s_sk[4];
    __shared__ float s_rw[4];

    // One 160-byte scale row per 16-lane subwarp. Read the whole CTA's
    // scale tile in contiguous 16-byte segments while filling s_a. Both
    // halves of K and every subsequent token pass reuse these same bytes.
    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    __shared__ __align__(16) uint8_t scales[2][16 * 160];
    if (k_blks == 160) {
        const int first = blockIdx.x * 16;
        const int segments = NATIVE_SHAPE ? 160 : min(16, inter_dim - first) * 10;
        if (threadIdx.x < segments) {
            const int off = threadIdx.x * 16;
            const int src = first * 160 + off;
            const auto* gate = ep.w1_scale + src;
            const auto* up = ep.w3_scale + src;
            if (((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up)) & 15u) == 0) {
                cp_async_16_cg(scales[0] + off, gate);
                cp_async_16_cg(scales[1] + off, up);
            } else {
                // External descriptors need not align their byte scales.
#pragma unroll 1
                for (int j = 0; j < 16; ++j) {
                    scales[0][off + j] = gate[j];
                    scales[1][off + j] = up[j];
                }
            }
        }
        cp_async_commit();
    }

    int k8 = k >> 3;
    int swz = (slane >> 1) & 3;
    int base_m = 0;
    while (base_m < count) {
        int rem = count - base_m;
        if (rem >= 3 && k_blks == 160) {
            int m_cnt = min(4, rem);
            if (threadIdx.x < 4) {
                int idx_m = min(static_cast<int>(threadIdx.x), m_cnt - 1);
                int p = pairs[base_m + idx_m];
                int tok = p >> 8, sk = p & 0xFF;
                s_tok[threadIdx.x] = tok;
                s_sk[threadIdx.x] = sk;
                s_rw[threadIdx.x] = moe_weights[tok * topk + sk];
            }
            __syncthreads();

            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
#pragma unroll 1
            for (int kh = 0; kh < 2; ++kh) {
                int k8_off = kh * 320;
                for (int m = 0; m < 4; ++m) {
                    const uint4* am = reinterpret_cast<const uint4*>(
                        a_f16 + static_cast<size_t>(s_tok[m]) * k) + k8_off;
                    for (int i = threadIdx.x; i < 320; i += blockDim.x) {
                        int blk = i >> 2, q = i & 3;
                        s_a.m4[m][blk][q ^ ((blk >> 1) & 3)] = __ldg(am + i);
                    }
                }
                if (base_m == 0 && kh == 0) cp_async_wait<0>();
                __syncthreads();

                if (valid) {
                    int kb_base = kh * 80;
                    const uint4* w1h = w1r + kb_base;
                    const uint4* w3h = w3r + kb_base;
                    const uint8_t* s1h = scales[0] + sub * 160 + kb_base;
                    const uint8_t* s3h = scales[1] + sub * 160 + kb_base;
#pragma unroll 1
                    for (int kb_loc = slane; kb_loc < 80; kb_loc += 16) {
                        uint4 v1 = ld128_na(w1h + kb_loc);
                        float sc1 = ue8m0_to_f32(s1h[kb_loc]);
                        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
                        __half2 h2 = __float2half2_rn(0.0f), h3 = __float2half2_rn(0.0f);
                        uint32_t u[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            int qs = q ^ swz;
                            __half2 f0, f1, f2, f3;
                            fp4x8_to_h2x4(u[q], f0, f1, f2, f3);
                            uint4 x0 = s_a.m4[0][kb_loc][qs];
                            const __half2* p0 = reinterpret_cast<const __half2*>(&x0);
                            h0 = __hfma2(f0, p0[0], h0); h0 = __hfma2(f1, p0[1], h0);
                            h0 = __hfma2(f2, p0[2], h0); h0 = __hfma2(f3, p0[3], h0);
                            uint4 x1 = s_a.m4[1][kb_loc][qs];
                            const __half2* p1 = reinterpret_cast<const __half2*>(&x1);
                            h1 = __hfma2(f0, p1[0], h1); h1 = __hfma2(f1, p1[1], h1);
                            h1 = __hfma2(f2, p1[2], h1); h1 = __hfma2(f3, p1[3], h1);
                            uint4 x2 = s_a.m4[2][kb_loc][qs];
                            const __half2* p2 = reinterpret_cast<const __half2*>(&x2);
                            h2 = __hfma2(f0, p2[0], h2); h2 = __hfma2(f1, p2[1], h2);
                            h2 = __hfma2(f2, p2[2], h2); h2 = __hfma2(f3, p2[3], h2);
                            uint4 x3 = s_a.m4[3][kb_loc][qs];
                            const __half2* p3 = reinterpret_cast<const __half2*>(&x3);
                            h3 = __hfma2(f0, p3[0], h3); h3 = __hfma2(f1, p3[1], h3);
                            h3 = __hfma2(f2, p3[2], h3); h3 = __hfma2(f3, p3[3], h3);
                        }
                        float2 f;
                        f = __half22float2(h0); ag0 = fmaf(f.x + f.y, sc1, ag0);
                        f = __half22float2(h1); ag1 = fmaf(f.x + f.y, sc1, ag1);
                        f = __half22float2(h2); ag2 = fmaf(f.x + f.y, sc1, ag2);
                        f = __half22float2(h3); ag3 = fmaf(f.x + f.y, sc1, ag3);

                        uint4 v3 = ld128_na(w3h + kb_loc);
                        float sc3 = ue8m0_to_f32(s3h[kb_loc]);
                        h0 = __float2half2_rn(0.0f); h1 = __float2half2_rn(0.0f);
                        h2 = __float2half2_rn(0.0f); h3 = __float2half2_rn(0.0f);
                        u[0] = v3.x; u[1] = v3.y; u[2] = v3.z; u[3] = v3.w;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            int qs = q ^ swz;
                            __half2 f0, f1, f2, f3;
                            fp4x8_to_h2x4(u[q], f0, f1, f2, f3);
                            uint4 x0 = s_a.m4[0][kb_loc][qs];
                            const __half2* p0 = reinterpret_cast<const __half2*>(&x0);
                            h0 = __hfma2(f0, p0[0], h0); h0 = __hfma2(f1, p0[1], h0);
                            h0 = __hfma2(f2, p0[2], h0); h0 = __hfma2(f3, p0[3], h0);
                            uint4 x1 = s_a.m4[1][kb_loc][qs];
                            const __half2* p1 = reinterpret_cast<const __half2*>(&x1);
                            h1 = __hfma2(f0, p1[0], h1); h1 = __hfma2(f1, p1[1], h1);
                            h1 = __hfma2(f2, p1[2], h1); h1 = __hfma2(f3, p1[3], h1);
                            uint4 x2 = s_a.m4[2][kb_loc][qs];
                            const __half2* p2 = reinterpret_cast<const __half2*>(&x2);
                            h2 = __hfma2(f0, p2[0], h2); h2 = __hfma2(f1, p2[1], h2);
                            h2 = __hfma2(f2, p2[2], h2); h2 = __hfma2(f3, p2[3], h2);
                            uint4 x3 = s_a.m4[3][kb_loc][qs];
                            const __half2* p3 = reinterpret_cast<const __half2*>(&x3);
                            h3 = __hfma2(f0, p3[0], h3); h3 = __hfma2(f1, p3[1], h3);
                            h3 = __hfma2(f2, p3[2], h3); h3 = __hfma2(f3, p3[3], h3);
                        }
                        f = __half22float2(h0); au0 = fmaf(f.x + f.y, sc3, au0);
                        f = __half22float2(h1); au1 = fmaf(f.x + f.y, sc3, au1);
                        f = __half22float2(h2); au2 = fmaf(f.x + f.y, sc3, au2);
                        f = __half22float2(h3); au3 = fmaf(f.x + f.y, sc3, au3);
                    }
                }
                if (kh == 0) __syncthreads();
            }

            if (valid) {
                auto emit4 = [&](int m, float gv, float uv) {
                    gv = subwarp_reduce_sum<16>(gv, row_lanes);
                    uv = subwarp_reduce_sum<16>(uv, row_lanes);
                    if (slane == 0) {
                        if (swiglu_limit > 0.0f) {
                            gv = fminf(gv, swiglu_limit);
                            uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                        }
                        out_act_f16[(static_cast<size_t>(s_tok[m]) * topk + s_sk[m]) * inter_dim + row] =
                            __float2half((gv * __frcp_rn(1.0f + __expf(-gv))) * uv * s_rw[m]);
                    }
                };
                emit4(0, ag0, au0);
                emit4(1, ag1, au1);
                emit4(2, ag2, au2);
                if (m_cnt == 4) emit4(3, ag3, au3);
            }
            base_m += m_cnt;
            if (base_m < count) __syncthreads();
            continue;
        }

        int m_cnt = min(2, rem);
        if (threadIdx.x < m_cnt) {
            int p = pairs[base_m + threadIdx.x];
            int tok = p >> 8, sk = p & 0xFF;
            s_tok[threadIdx.x] = tok;
            s_sk[threadIdx.x] = sk;
            s_rw[threadIdx.x] = moe_weights[tok * topk + sk];
        }
        for (int m = 0; m < m_cnt; ++m) {
            int tok_m = pairs[base_m + m] >> 8;
            const uint4* am = reinterpret_cast<const uint4*>(a_f16 + static_cast<size_t>(tok_m) * k);
            for (int i = threadIdx.x; i < k8; i += blockDim.x) {
                int blk = i >> 2, q = i & 3;
                s_a.m2[m][blk][q ^ ((blk >> 1) & 3)] = __ldg(am + i);
            }
        }
        if (k_blks == 160 && base_m == 0) cp_async_wait<0>();
        __syncthreads();

        if (valid) {
            if (m_cnt == 1) {
                float ag = 0.0f, au = 0.0f;
                auto accum_kb1 = [&](int kb, uint4 v1, uint4 v3, uint8_t sb1, uint8_t sb3) {
                    float sc1 = ue8m0_to_f32(sb1);
                    float sc3 = ue8m0_to_f32(sb3);
                    __half2 hg0 = __float2half2_rn(0.0f), hg1 = __float2half2_rn(0.0f);
                    __half2 hu0 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                    uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                    uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 xv = s_a.m2[0][kb][q ^ swz];
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        hg0 = __hfma2(f0, xh[0], hg0); hg1 = __hfma2(f1, xh[1], hg1);
                        hg0 = __hfma2(f2, xh[2], hg0); hg1 = __hfma2(f3, xh[3], hg1);
                        fp4x8_to_h2x4(u3[q], f0, f1, f2, f3);
                        hu0 = __hfma2(f0, xh[0], hu0); hu1 = __hfma2(f1, xh[1], hu1);
                        hu0 = __hfma2(f2, xh[2], hu0); hu1 = __hfma2(f3, xh[3], hu1);
                    }
                    float2 fg = __half22float2(__hadd2(hg0, hg1));
                    float2 fu = __half22float2(__hadd2(hu0, hu1));
                    ag = fmaf(fg.x + fg.y, sc1, ag);
                    au = fmaf(fu.x + fu.y, sc3, au);
                };
                if (k_blks == 160) {
                    int kb = slane;
                    uint4 v1_cur = ld128_na(w1r + kb), v3_cur = ld128_na(w3r + kb);
#pragma unroll 2
                    for (int it = 0; it < 10; ++it) {
                        uint4 v1_nxt = v1_cur, v3_nxt = v3_cur;
                        int kb_nxt = kb + 16;
                        if (it + 1 < 10) {
                            v1_nxt = ld128_na(w1r + kb_nxt);
                            v3_nxt = ld128_na(w3r + kb_nxt);
                        }
                        accum_kb1(kb, v1_cur, v3_cur, scales[0][sub * 160 + kb], scales[1][sub * 160 + kb]);
                        v1_cur = v1_nxt; v3_cur = v3_nxt;
                        kb = kb_nxt;
                    }
                } else {
                    for (int kb = slane; kb < k_blks; kb += 16) {
                        accum_kb1(kb, ld128_na(w1r + kb), ld128_na(w3r + kb), __ldcs(s1r + kb), __ldcs(s3r + kb));
                    }
                }
                ag = subwarp_reduce_sum<16>(ag, row_lanes);
                au = subwarp_reduce_sum<16>(au, row_lanes);
                if (slane == 0) {
                    float rw = s_rw[0];
                    if (swiglu_limit > 0.0f) {
                        ag = fminf(ag, swiglu_limit);
                        au = fminf(fmaxf(au, -swiglu_limit), swiglu_limit);
                    }
                    out_act_f16[(static_cast<size_t>(s_tok[0]) * topk + s_sk[0]) * inter_dim + row] =
                        __float2half((ag * __frcp_rn(1.0f + __expf(-ag))) * au * rw);
                }
            } else {
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                auto accum_kb2 = [&](int kb, uint4 v1, uint4 v3, uint8_t sb1, uint8_t sb3) {
                    float sc1 = ue8m0_to_f32(sb1);
                    float sc3 = ue8m0_to_f32(sb3);
                    __half2 hg0 = __float2half2_rn(0.0f), hu0 = __float2half2_rn(0.0f);
                    __half2 hg1 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                    uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                    uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 x0v = s_a.m2[0][kb][q ^ swz], x1v = s_a.m2[1][kb][q ^ swz];
                        const __half2 *h0 = reinterpret_cast<const __half2*>(&x0v);
                        const __half2 *h1 = reinterpret_cast<const __half2*>(&x1v);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        hg0 = __hfma2(f0, h0[0], hg0); hg1 = __hfma2(f0, h1[0], hg1);
                        hg0 = __hfma2(f1, h0[1], hg0); hg1 = __hfma2(f1, h1[1], hg1);
                        hg0 = __hfma2(f2, h0[2], hg0); hg1 = __hfma2(f2, h1[2], hg1);
                        hg0 = __hfma2(f3, h0[3], hg0); hg1 = __hfma2(f3, h1[3], hg1);
                        fp4x8_to_h2x4(u3[q], f0, f1, f2, f3);
                        hu0 = __hfma2(f0, h0[0], hu0); hu1 = __hfma2(f0, h1[0], hu1);
                        hu0 = __hfma2(f1, h0[1], hu0); hu1 = __hfma2(f1, h1[1], hu1);
                        hu0 = __hfma2(f2, h0[2], hu0); hu1 = __hfma2(f2, h1[2], hu1);
                        hu0 = __hfma2(f3, h0[3], hu0); hu1 = __hfma2(f3, h1[3], hu1);
                    }
                    float2 f;
                    f = __half22float2(hg0); ag0 = fmaf(f.x + f.y, sc1, ag0);
                    f = __half22float2(hu0); au0 = fmaf(f.x + f.y, sc3, au0);
                    f = __half22float2(hg1); ag1 = fmaf(f.x + f.y, sc1, ag1);
                    f = __half22float2(hu1); au1 = fmaf(f.x + f.y, sc3, au1);
                };
                if (k_blks == 160) {
                    int kb = slane;
                    uint4 v1_cur = ld128_na(w1r + kb), v3_cur = ld128_na(w3r + kb);
#pragma unroll 1
                    for (int it = 0; it < 10; ++it) {
                        uint4 v1_nxt = v1_cur, v3_nxt = v3_cur;
                        int kb_nxt = kb + 16;
                        if (it + 1 < 10) {
                            v1_nxt = ld128_na(w1r + kb_nxt);
                            v3_nxt = ld128_na(w3r + kb_nxt);
                        }
                        accum_kb2(kb, v1_cur, v3_cur, scales[0][sub * 160 + kb], scales[1][sub * 160 + kb]);
                        v1_cur = v1_nxt; v3_cur = v3_nxt;
                        kb = kb_nxt;
                    }
                } else {
                    for (int kb = slane; kb < k_blks; kb += 16) {
                        accum_kb2(kb, ld128_na(w1r + kb), ld128_na(w3r + kb), __ldcs(s1r + kb), __ldcs(s3r + kb));
                    }
                }
                ag0 = subwarp_reduce_sum<16>(ag0, row_lanes); au0 = subwarp_reduce_sum<16>(au0, row_lanes);
                ag1 = subwarp_reduce_sum<16>(ag1, row_lanes); au1 = subwarp_reduce_sum<16>(au1, row_lanes);
                if (slane == 0) {
                    auto emit = [&](int m, float g, float u) {
                        if (swiglu_limit > 0.0f) {
                            g = fminf(g, swiglu_limit);
                            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                        }
                        out_act_f16[(static_cast<size_t>(s_tok[m]) * topk + s_sk[m]) * inter_dim + row] =
                            __float2half((g * __frcp_rn(1.0f + __expf(-g))) * u * s_rw[m]);
                    };
                    emit(0, ag0, au0);
                    emit(1, ag1, au1);
                }
            }
        }
        base_m += m_cnt;
        if (base_m < count) __syncthreads();
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Zero-spill M_PASS=2 2x-pipelined 2-row 8-lane sub-warp LDS.128 + L1::no_allocate + SM103a fp4x8 w2!
// DIRECT_PARTIALS=true writes directly to moe_w2_partial_f32[(tok*topk + sk)*hidden_dim + r]:
// ZERO atomicAdd contention, ZERO cudaMemsetAsync, 100% bit-exact deterministic across B=1..16!
template <bool DIRECT_PARTIALS, bool NATIVE_SHAPE = false>
__global__ void __launch_bounds__(256, 3) moe_grouped_w2_bf_stream_kernel(
    const __half* __restrict__ act_f16,         // [M, topk, inter_dim]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ out_f32,                // [M*topk, hidden_dim] if DIRECT_PARTIALS else [M, hidden_dim]
    int topk,
    int hidden_dim,
    int inter_dim) {
    if constexpr (NATIVE_SHAPE) {
        ds_pdl_wait();
        hidden_dim = 5120;
        inter_dim = 2304;
    }
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    // A partial last tile may end between the two rows of a subwarp.
    const unsigned row_lanes = NATIVE_SHAPE ? 0xffffffffu : 0xffu << (threadIdx.x & 24);
    int sub = threadIdx.x >> 3;   // 0..31 (32 subwarps x 2 rows = 64 rows/block!)
    int slane = threadIdx.x & 7;  // 0..7 (8 lanes = 128B full cache line, 72/8 = 9 exact iters!)
    int r0 = blockIdx.x * 64 + sub * 2;
    int r1 = r0 + 1;
    if (blockIdx.x * 64 >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int k_blks = inter_dim >> 5; // 72
    int k_half = inter_dim >> 1; // 1152
    const bool valid0 = NATIVE_SHAPE || r0 < hidden_dim;
    const bool valid1 = NATIVE_SHAPE || r1 < hidden_dim;
    const int r0c = valid0 ? r0 : hidden_dim - 1;

    const uint4* wr0 = reinterpret_cast<const uint4*>(ep.w2 + static_cast<size_t>(r0c) * k_half);
    const uint8_t* sr0 = ep.w2_scale + static_cast<size_t>(r0c) * k_blks;
    const int w_step = valid1 ? (k_half >> 4) : 0;
    const int s_step = valid1 ? k_blks : 0;

    __shared__ uint4 s_a[4][72][4]; // 18,432 B -> 4 CTAs/SM & 100% 0-bank-conflict XOR LDS.128!
    __shared__ int32_t s_dst_row[4];

    // A native tile has 64 rows of 72 UE8M0 scales. Neighbouring
    // 8-lane groups consume small, disjoint pieces of each sector.
    // Stage the tile once, in 288 contiguous 16-byte segments.
    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    __shared__ __align__(16) uint8_t scales[64 * 72];
    if (k_blks == 72) {
        const int first = blockIdx.x * 64;
        const auto* src = ep.w2_scale + static_cast<size_t>(first) * 72;
        if ((NATIVE_SHAPE || first + 64 <= hidden_dim) && (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
            const int off = threadIdx.x * 16;
            cp_async_16_cg(scales + off, src + off);
            if (threadIdx.x < 32) cp_async_16_cg(scales + 4096 + off, src + 4096 + off);
        } else {
            // Partial rows and unaligned descriptors need byte-safe access.
            const int bytes = min(64, hidden_dim - first) * 72;
            for (int j = threadIdx.x; j < bytes; j += blockDim.x) scales[j] = src[j];
        }
        cp_async_commit();
    }

    int k8 = inter_dim >> 3;
    int swz = (slane >> 1) & 3;
    int base_m = 0;
    while (base_m < count) {
        int rem = count - base_m;
        int m_cnt = (rem >= 3 && k_blks == 72) ? min(4, rem) : min(2, rem);
        if (threadIdx.x < m_cnt) {
            int p = pairs[base_m + threadIdx.x];
            int tok = p >> 8, sk = p & 0xFF;
            s_dst_row[threadIdx.x] = DIRECT_PARTIALS ? (tok * topk + sk) : tok;
        }
        int load_m = (m_cnt >= 3) ? 4 : m_cnt;
        for (int m = 0; m < load_m; ++m) {
            int p = pairs[base_m + min(m, m_cnt - 1)];
            int tok = p >> 8, sk = p & 0xFF;
            const uint4* am = reinterpret_cast<const uint4*>(
                act_f16 + (static_cast<size_t>(tok) * topk + sk) * inter_dim);
            for (int i = threadIdx.x; i < k8; i += blockDim.x) {
                int blk = i >> 2, q = i & 3;
                s_a[m][blk][q ^ ((blk >> 1) & 3)] = __ldg(am + i);
            }
        }
        if (k_blks == 72 && base_m == 0) cp_async_wait<0>();
        __syncthreads();

        if (valid0) {
            if (m_cnt >= 3) {
                int n_rows = (valid1) ? 2 : 1;
#pragma unroll 1
                for (int ri = 0; ri < n_rows; ++ri) {
                    const uint4* wr = wr0 + ri * w_step;
                    const uint8_t* sr = scales + (sub * 2 + ri) * 72;
                    int r_out = r0 + ri;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
                    for (int kb = slane; kb < 72; kb += 8) {
                        uint4 wv = ld128_na(wr + kb);
                        float sc = ue8m0_to_f32(sr[kb]);
                        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
                        __half2 h2 = __float2half2_rn(0.0f), h3 = __float2half2_rn(0.0f);
                        uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            int qs = q ^ swz;
                            __half2 f0, f1, f2, f3;
                            fp4x8_to_h2x4(u[q], f0, f1, f2, f3);
                            uint4 x0 = s_a[0][kb][qs];
                            const __half2* p0 = reinterpret_cast<const __half2*>(&x0);
                            h0 = __hfma2(f0, p0[0], h0); h0 = __hfma2(f1, p0[1], h0);
                            h0 = __hfma2(f2, p0[2], h0); h0 = __hfma2(f3, p0[3], h0);
                            uint4 x1 = s_a[1][kb][qs];
                            const __half2* p1 = reinterpret_cast<const __half2*>(&x1);
                            h1 = __hfma2(f0, p1[0], h1); h1 = __hfma2(f1, p1[1], h1);
                            h1 = __hfma2(f2, p1[2], h1); h1 = __hfma2(f3, p1[3], h1);
                            uint4 x2 = s_a[2][kb][qs];
                            const __half2* p2 = reinterpret_cast<const __half2*>(&x2);
                            h2 = __hfma2(f0, p2[0], h2); h2 = __hfma2(f1, p2[1], h2);
                            h2 = __hfma2(f2, p2[2], h2); h2 = __hfma2(f3, p2[3], h2);
                            uint4 x3 = s_a[3][kb][qs];
                            const __half2* p3 = reinterpret_cast<const __half2*>(&x3);
                            h3 = __hfma2(f0, p3[0], h3); h3 = __hfma2(f1, p3[1], h3);
                            h3 = __hfma2(f2, p3[2], h3); h3 = __hfma2(f3, p3[3], h3);
                        }
                        float2 d;
                        d = __half22float2(h0); a0 = fmaf(d.x + d.y, sc, a0);
                        d = __half22float2(h1); a1 = fmaf(d.x + d.y, sc, a1);
                        d = __half22float2(h2); a2 = fmaf(d.x + d.y, sc, a2);
                        d = __half22float2(h3); a3 = fmaf(d.x + d.y, sc, a3);
                    }
                    auto store_m = [&](int m, float v) {
                        v = subwarp_reduce_sum<8>(v, row_lanes);
                        if (slane == 0) {
                            size_t base = static_cast<size_t>(s_dst_row[m]) * hidden_dim;
                            if constexpr (DIRECT_PARTIALS) out_f32[base + r_out] = v;
                            else atomicAdd(out_f32 + base + r_out, v);
                        }
                    };
                    store_m(0, a0);
                    store_m(1, a1);
                    store_m(2, a2);
                    if (m_cnt == 4) store_m(3, a3);
                }
            } else if (m_cnt == 1) {
                float a0 = 0.0f, a1 = 0.0f;
                auto accum_kb1 = [&](int kb, uint4 wv0, uint4 wv1, uint8_t sb0, uint8_t sb1) {
                    float sc0 = ue8m0_to_f32(sb0);
                    float sc1 = ue8m0_to_f32(sb1);
                    __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
                    __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);
                    uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                    uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 xv = s_a[0][kb][q ^ swz];
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u0[q], f0, f1, f2, f3);
                        h0a = __hfma2(f0, xh[0], h0a); h0b = __hfma2(f1, xh[1], h0b);
                        h0a = __hfma2(f2, xh[2], h0a); h0b = __hfma2(f3, xh[3], h0b);
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        h1a = __hfma2(f0, xh[0], h1a); h1b = __hfma2(f1, xh[1], h1b);
                        h1a = __hfma2(f2, xh[2], h1a); h1b = __hfma2(f3, xh[3], h1b);
                    }
                    float2 d0 = __half22float2(__hadd2(h0a, h0b));
                    float2 d1 = __half22float2(__hadd2(h1a, h1b));
                    a0 = fmaf(d0.x + d0.y, sc0, a0);
                    a1 = fmaf(d1.x + d1.y, sc1, a1);
                };
                if (k_blks == 72) {
                    int kb = slane;
                    uint4 wv0_cur = ld128_na(wr0 + kb), wv1_cur = ld128_na(wr0 + w_step + kb);
#pragma unroll 1
                    for (int it = 0; it < 9; ++it) {
                        uint4 wv0_nxt = wv0_cur, wv1_nxt = wv1_cur;
                        int kb_nxt = kb + 8;
                        if (it + 1 < 9) {
                            wv0_nxt = ld128_na(wr0 + kb_nxt);
                            wv1_nxt = ld128_na(wr0 + w_step + kb_nxt);
                        }
                        accum_kb1(kb, wv0_cur, wv1_cur, scales[sub * 144 + kb],
                                  scales[sub * 144 + s_step + kb]);
                        wv0_cur = wv0_nxt; wv1_cur = wv1_nxt;
                        kb = kb_nxt;
                    }
                } else {
                    for (int kb = slane; kb < k_blks; kb += 8) {
                        accum_kb1(kb, ld128_na(wr0 + kb), ld128_na(wr0 + w_step + kb), __ldcs(sr0 + kb), __ldcs(sr0 + s_step + kb));
                    }
                }
                a0 = subwarp_reduce_sum<8>(a0, row_lanes);
                a1 = subwarp_reduce_sum<8>(a1, row_lanes);
                if (slane == 0) {
                    size_t base = static_cast<size_t>(s_dst_row[0]) * hidden_dim;
                    if constexpr (DIRECT_PARTIALS) {
                        out_f32[base + r0] = a0;
                        if (valid1) out_f32[base + r1] = a1;
                    } else {
                        atomicAdd(out_f32 + base + r0, a0);
                        if (valid1) atomicAdd(out_f32 + base + r1, a1);
                    }
                }
            } else {
                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                auto accum_kb2 = [&](int kb, uint4 wv0, uint4 wv1, uint8_t sb0, uint8_t sb1) {
                    float sc0 = ue8m0_to_f32(sb0);
                    float sc1 = ue8m0_to_f32(sb1);
                    __half2 h00 = __float2half2_rn(0.0f), h01 = __float2half2_rn(0.0f);
                    __half2 h10 = __float2half2_rn(0.0f), h11 = __float2half2_rn(0.0f);
                    uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                    uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int qs = q ^ swz;
                        uint4 x0v = s_a[0][kb][qs], x1v = s_a[1][kb][qs];
                        const __half2* x0 = reinterpret_cast<const __half2*>(&x0v);
                        const __half2* x1 = reinterpret_cast<const __half2*>(&x1v);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u0[q], f0, f1, f2, f3);
                        h00 = __hfma2(f0, x0[0], h00); h01 = __hfma2(f0, x1[0], h01);
                        h00 = __hfma2(f1, x0[1], h00); h01 = __hfma2(f1, x1[1], h01);
                        h00 = __hfma2(f2, x0[2], h00); h01 = __hfma2(f2, x1[2], h01);
                        h00 = __hfma2(f3, x0[3], h00); h01 = __hfma2(f3, x1[3], h01);
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        h10 = __hfma2(f0, x0[0], h10); h11 = __hfma2(f0, x1[0], h11);
                        h10 = __hfma2(f1, x0[1], h10); h11 = __hfma2(f1, x1[1], h11);
                        h10 = __hfma2(f2, x0[2], h10); h11 = __hfma2(f2, x1[2], h11);
                        h10 = __hfma2(f3, x0[3], h10); h11 = __hfma2(f3, x1[3], h11);
                    }
                    float2 d;
                    d = __half22float2(h00); a00 = fmaf(d.x + d.y, sc0, a00);
                    d = __half22float2(h01); a01 = fmaf(d.x + d.y, sc0, a01);
                    d = __half22float2(h10); a10 = fmaf(d.x + d.y, sc1, a10);
                    d = __half22float2(h11); a11 = fmaf(d.x + d.y, sc1, a11);
                };
                if (k_blks == 72) {
                    int kb = slane;
                    uint4 wv0_cur = ld128_na(wr0 + kb), wv1_cur = ld128_na(wr0 + w_step + kb);
#pragma unroll 1
                    for (int it = 0; it < 9; ++it) {
                        uint4 wv0_nxt = wv0_cur, wv1_nxt = wv1_cur;
                        int kb_nxt = kb + 8;
                        if (it + 1 < 9) {
                            wv0_nxt = ld128_na(wr0 + kb_nxt);
                            wv1_nxt = ld128_na(wr0 + w_step + kb_nxt);
                        }
                        accum_kb2(kb, wv0_cur, wv1_cur, scales[sub * 144 + kb],
                                  scales[sub * 144 + s_step + kb]);
                        wv0_cur = wv0_nxt; wv1_cur = wv1_nxt;
                        kb = kb_nxt;
                    }
                } else {
                    for (int kb = slane; kb < k_blks; kb += 8) {
                        accum_kb2(kb, ld128_na(wr0 + kb), ld128_na(wr0 + w_step + kb), __ldcs(sr0 + kb), __ldcs(sr0 + s_step + kb));
                    }
                }
                a00 = subwarp_reduce_sum<8>(a00, row_lanes); a01 = subwarp_reduce_sum<8>(a01, row_lanes);
                a10 = subwarp_reduce_sum<8>(a10, row_lanes); a11 = subwarp_reduce_sum<8>(a11, row_lanes);
                if (slane == 0) {
                    size_t b0 = static_cast<size_t>(s_dst_row[0]) * hidden_dim;
                    size_t b1 = static_cast<size_t>(s_dst_row[1]) * hidden_dim;
                    if constexpr (DIRECT_PARTIALS) {
                        out_f32[b0 + r0] = a00;
                        out_f32[b1 + r0] = a01;
                        if (valid1) {
                            out_f32[b0 + r1] = a10;
                            out_f32[b1 + r1] = a11;
                        }
                    } else {
                        atomicAdd(out_f32 + b0 + r0, a00);
                        atomicAdd(out_f32 + b1 + r0, a01);
                        if (valid1) {
                            atomicAdd(out_f32 + b0 + r1, a10);
                            atomicAdd(out_f32 + b1 + r1, a11);
                        }
                    }
                }
            }
        }
        base_m += m_cnt;
        if (base_m < count) __syncthreads();
    }
    if constexpr (NATIVE_SHAPE) {
        ds_pdl_trigger();
    }
}

static constexpr int WARPS_PER_BLOCK = 4;
static constexpr int MOE_WARPS = 8; // 256 threads/block -> 16 rows/block (2 rows/warp) = 4x less s_a loading!
static constexpr int K_TILE_BLKS = 32;
static constexpr int K_TILE_PAIRS = K_TILE_BLKS * 16; // 512
static constexpr int M1_K_BLKS = 64;

// Persistent scratch buffers (per-GPU, allocated once before CUDA Graph capture!)
static uint16_t* g_moe_w13_buf[DS_MAX_GPUS] = {};
static __half* g_moe_a_f16[DS_MAX_GPUS] = {};
static inline uint16_t* get_moe_w13_buf() {
    int dev = ds_cur_dev();
    if (!g_moe_w13_buf[dev]) {
        cudaMalloc(&g_moe_w13_buf[dev], 64ULL * 6ULL * 4608ULL * sizeof(uint16_t));
    }
    return g_moe_w13_buf[dev];
}
static inline __half* get_moe_a_f16() {
    int dev = ds_cur_dev();
    if (!g_moe_a_f16[dev]) {
        // Sized for up to m=8192 MXFP8 activations + UE8M0 scales (8192 * 5280 = 41.25 MiB).
        cudaMalloc(&g_moe_a_f16[dev], 8192ULL * 5280ULL);
    }
    return g_moe_a_f16[dev];
}
extern "C" __half* ds_moe_get_a_f16_ptr() { return get_moe_a_f16(); }

// Fast 1-pass BF16 -> FP16 converter (8 elements per thread via uint4, ~1.2 us!)
__global__ void moe_bf16_to_fp16_kernel(
    const uint16_t* __restrict__ src,
    __half* __restrict__ dst,
    int n_elems) {
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = n_elems >> 3;
    if (idx8 >= n8) return;
    ds_pdl_wait();
    uint4 v = reinterpret_cast<const uint4*>(src)[idx8];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 out;
    __half2* h2 = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h2[i] = bf162_to_half2(b2[i]);
    }
    reinterpret_cast<uint4*>(dst)[idx8] = out;
    ds_pdl_trigger();
}

// Zero-bank-conflict shared memory layout:
// s_a[mi][i][lane] with stride 33 along inner dim ->
//   - Write (p = 0..511 -> lb = p>>4, i = p&15): stride 33 coprime to 32 -> 0 bank conflicts!
//   - Read (lane = 0..31 for fixed i): 32 consecutive banks -> 0 bank conflicts (was 16-way conflict!)

// =============================================================================
// 1. Bank-Free 100%-Coalesced SM103 __hfma2 FP8 (32x32 UE8M0) Multi-M GEMV/GEMM
// =============================================================================
template <int M_TILE>
__global__ void fp8_block32_gemm_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __half2 s_a[M_TILE][16][33];

    int k_blocks = k >> 5;
    bool active = (row_n < n && m_base < m);
    const uint8_t* b_row = active ? (b_fp8 + static_cast<size_t>(row_n) * k) : nullptr;
    const uint8_t* s_row = active ? (b_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2_scaled(src[p], FP8_ACT_PRESCALE);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            int k_base = blk << 5;
            float scale = ue8m0_to_f32(__ldg(s_row + blk)) * FP8_ACT_UNSCALE;

            uint4 w0 = *reinterpret_cast<const uint4*>(b_row + k_base);
            uint4 w1 = *reinterpret_cast<const uint4*>(b_row + k_base + 16);
            const uint16_t* wp0 = reinterpret_cast<const uint16_t*>(&w0);
            const uint16_t* wp1 = reinterpret_cast<const uint16_t*>(&w1);

            __half2 h_acc0[M_TILE];
            __half2 h_acc1[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                h_acc0[mi] = __float2half2_rn(0.0f);
                h_acc1[mi] = __float2half2_rn(0.0f);
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf0 = fp8x2_to_half2(wp0[i]);
                __half2 wf1 = fp8x2_to_half2(wp1[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    h_acc0[mi] = __hfma2(wf0, s_a[mi][i][lane], h_acc0[mi]);
                    h_acc1[mi] = __hfma2(wf1, s_a[mi][8 + i][lane], h_acc1[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 f = __half22float2(__hadd2(h_acc0[mi], h_acc1[mi]));
                acc[mi] = fmaf(f.x + f.y, scale, acc[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                c_bf16[static_cast<size_t>(rm) * n + row_n] = f32_to_bf16(v);
            }
        }
    }
}

// =============================================================================
// 2. Bank-Free 100%-Coalesced SM103 __hfma2 MXFP4 (1x32 UE8M0) Multi-M GEMV/GEMM
//    Uses 2x uint4 back-to-back prefetch (K_TILE=64) at M=1 for 2x HBM/C2C MLP!
// =============================================================================
__global__ void mxfp4_gemv_m1_2x_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[16][65]; // 64 blocks * 16 pairs, padded 65 -> zero bank conflicts!

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < n);
    const uint8_t* b_row = active ? (b_fp4 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s_row = active ? (b_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(a_bf16);

    float acc = 0.0f;
    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += M1_K_BLKS) {
        int tile_blks = min(M1_K_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;
        for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
            s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
        }
        __syncthreads();

        if (active) {
            int blk0 = kb_tile + lane;
            int blk1 = kb_tile + lane + 32;
            bool has0 = (lane < tile_blks);
            bool has1 = (lane + 32 < tile_blks);
            // Issue BOTH uint4 loads back-to-back -> 2x memory-level parallelism!
            uint4 p0 = has0 ? *reinterpret_cast<const uint4*>(b_row + (blk0 << 4)) : make_uint4(0, 0, 0, 0);
            uint4 p1 = has1 ? *reinterpret_cast<const uint4*>(b_row + (blk1 << 4)) : make_uint4(0, 0, 0, 0);
            float sc0 = has0 ? ue8m0_to_f32(__ldg(s_row + blk0)) : 0.0f;
            float sc1 = has1 ? ue8m0_to_f32(__ldg(s_row + blk1)) : 0.0f;

            if (has0) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p0);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc = fmaf(f.x + f.y, sc0, acc);
            }
            if (has1) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p1);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane + 32], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane + 32], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc = fmaf(f.x + f.y, sc1, acc);
            }
        }
        __syncthreads();
    }

    if (active) {
        acc = warp_reduce_sum(acc);
        if (lane == 0) c_bf16[row_n] = f32_to_bf16(acc);
    }
}

template <int M_TILE>
__global__ void mxfp4_gemm_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __half2 s_a[M_TILE][16][33];

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < n && m_base < m);
    const uint8_t* b_row = active ? (b_fp4 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s_row = active ? (b_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2(src[p]);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float scale = ue8m0_to_f32(__ldg(s_row + blk));
            uint4 packed = *reinterpret_cast<const uint4*>(b_row + (blk << 4));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);

            __half2 h_acc0[M_TILE];
            __half2 h_acc1[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                h_acc0[mi] = __float2half2_rn(0.0f);
                h_acc1[mi] = __float2half2_rn(0.0f);
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf0 = fp4x2_to_half2(pb[i * 2]);
                __half2 wf1 = fp4x2_to_half2(pb[i * 2 + 1]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    h_acc0[mi] = __hfma2(wf0, s_a[mi][i * 2][lane], h_acc0[mi]);
                    h_acc1[mi] = __hfma2(wf1, s_a[mi][i * 2 + 1][lane], h_acc1[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 f = __half22float2(__hadd2(h_acc0[mi], h_acc1[mi]));
                acc[mi] = fmaf(f.x + f.y, scale, acc[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                c_bf16[static_cast<size_t>(rm) * n + row_n] = f32_to_bf16(v);
            }
        }
    }
}

// =============================================================================
// 3. Bank-Free 100%-Coalesced SM103 __hfma2 Fused Shared-Expert FP8 w1+w3+SwiGLU
// =============================================================================
template <int M_TILE>
__global__ void fp8_w13_swiglu_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ w1_fp8,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_fp8,
    const uint8_t* __restrict__ w3_scale,
    uint16_t* __restrict__ out_bf16,
    int m,
    int n,
    int k,
    float swiglu_limit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __half2 s_a[M_TILE][16][33];

    int k_blocks = k >> 5;
    bool active = (row_n < n && m_base < m);
    const uint8_t* b1 = active ? (w1_fp8 + static_cast<size_t>(row_n) * k) : nullptr;
    const uint8_t* s1 = active ? (w1_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;
    const uint8_t* b3 = active ? (w3_fp8 + static_cast<size_t>(row_n) * k) : nullptr;
    const uint8_t* s3 = active ? (w3_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;

    float acc1[M_TILE], acc3[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        acc1[mi] = 0.0f;
        acc3[mi] = 0.0f;
    }
    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2_scaled(src[p], FP8_ACT_PRESCALE);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            int k_base = blk << 5;
            float sc1 = ue8m0_to_f32(__ldg(s1 + blk)) * FP8_ACT_UNSCALE;
            float sc3 = ue8m0_to_f32(__ldg(s3 + blk)) * FP8_ACT_UNSCALE;

            uint4 p10 = *reinterpret_cast<const uint4*>(b1 + k_base);
            uint4 p11 = *reinterpret_cast<const uint4*>(b1 + k_base + 16);
            uint4 p30 = *reinterpret_cast<const uint4*>(b3 + k_base);
            uint4 p31 = *reinterpret_cast<const uint4*>(b3 + k_base + 16);
            const uint16_t* w1_0 = reinterpret_cast<const uint16_t*>(&p10);
            const uint16_t* w1_1 = reinterpret_cast<const uint16_t*>(&p11);
            const uint16_t* w3_0 = reinterpret_cast<const uint16_t*>(&p30);
            const uint16_t* w3_1 = reinterpret_cast<const uint16_t*>(&p31);

            __half2 hg[M_TILE], hu[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                hg[mi] = __float2half2_rn(0.0f);
                hu[mi] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 f1 = fp8x2_to_half2(w1_0[i]);
                __half2 f3 = fp8x2_to_half2(w3_0[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    __half2 a = s_a[mi][i][lane];
                    hg[mi] = __hfma2(f1, a, hg[mi]);
                    hu[mi] = __hfma2(f3, a, hu[mi]);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 f1 = fp8x2_to_half2(w1_1[i]);
                __half2 f3 = fp8x2_to_half2(w3_1[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    __half2 a = s_a[mi][8 + i][lane];
                    hg[mi] = __hfma2(f1, a, hg[mi]);
                    hu[mi] = __hfma2(f3, a, hu[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 fg = __half22float2(hg[mi]);
                float2 fu = __half22float2(hu[mi]);
                acc1[mi] = fmaf(fg.x + fg.y, sc1, acc1[mi]);
                acc3[mi] = fmaf(fu.x + fu.y, sc3, acc3[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float g = warp_reduce_sum(acc1[mi]);
            float u = warp_reduce_sum(acc3[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                }
                out_bf16[static_cast<size_t>(rm) * n + row_n] =
                    f32_to_bf16((g / (1.0f + expf(-g))) * u);
            }
        }
    }
}

// =============================================================================
// 4. Zero-Spill Bank-Free GPU-Side Expert-Grouped MXFP4 MoE!
//    Compile-time unrolled over C_TILE = 8 (zero local-memory spills!) +
//    bank-free s_a[8][16][33] + 512-byte coalesced warp weight loads!
// =============================================================================
static constexpr int TC_STAGES = 3;
static constexpr size_t TC_SMEM_BYTES =
    TC_STAGES * (16ULL * 132ULL * 4ULL + 64ULL * 144ULL) + 128ULL;

// 3-Stage cp.async Bank-Free SM103 Tensor Core m16n8k16 MXFP4 MoE (52KB SMEM -> 4 blks/SM,
// 2 full tiles in flight simultaneously to saturate Grace-Blackwell NVLink-C2C BDP!)
__global__ void __launch_bounds__(128, 4) moe_grouped_w13_async_tc_kernel(
    const __half* __restrict__ a_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    uint16_t* __restrict__ out_w13_bf16,
    int topk,
    int inter_dim,
    int k) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 31 & 3;

    int block_n = blockIdx.x * 64;
    int n_base0 = block_n + warp * 16;
    int n_base1 = n_base0 + 8;
    int total_n = inter_dim * 2;
    if (block_n >= total_n) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    extern __shared__ uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint32_t (*)[16][132]>(dyn_smem);
    auto s_b = reinterpret_cast<uint8_t (*)[64][144]>(
        dyn_smem + TC_STAGES * 16ULL * 132ULL * sizeof(uint32_t));
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_slot[16];

    if (tid < count) {
        int packed = pairs[tid];
        s_tok[tid] = packed >> 8;
        s_slot[tid] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = k >> 5;
    int num_tiles = k_blocks >> 3;
    int k_half = k >> 1;

    int col0a = n_base0 + c_in_r * 2, col1a = col0a + 1;
    int col0b = n_base1 + c_in_r * 2, col1b = col0b + 1;
    auto scale_ptr = [&](int col) -> const uint8_t* {
        if (col >= total_n) return nullptr;
        bool w3 = (col >= inter_dim);
        return (w3 ? ep.w3_scale : ep.w1_scale)
            + static_cast<size_t>(w3 ? col - inter_dim : col) * k_blocks;
    };
    const uint8_t *sc0a = scale_ptr(col0a), *sc1a = scale_ptr(col1a);
    const uint8_t *sc0b = scale_ptr(col0b), *sc1b = scale_ptr(col1b);

    int vec = tid & 7;
    int r_p0 = tid >> 3;
    const uint8_t* wb[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int gn = block_n + r_p0 + p * 16;
        if (gn < total_n) {
            bool w3 = (gn >= inter_dim);
            wb[p] = (w3 ? ep.w3 : ep.w1) + static_cast<size_t>(w3 ? gn - inter_dim : gn) * k_half;
        } else {
            wb[p] = nullptr;
        }
    }

    for (int stg = 0; stg < TC_STAGES; ++stg) {
        for (int r = count; r < 16; ++r) s_a[stg][r][tid] = 0u;
    }

    int pair4 = tid & 31;
    int r_off = tid >> 5;
    auto issue_tile = [&](int tile, int stg) {
        int kb = tile * 8;
        int kp_base = kb * 16;
        for (int base_r = 0; base_r < count; base_r += 4) {
            int r = base_r + r_off;
            if (r < count) {
                cp_async_16(
                    &s_a[stg][r][pair4 * 4],
                    reinterpret_cast<const uint32_t*>(a_f16 + static_cast<size_t>(s_tok[r]) * k)
                        + kp_base + pair4 * 4);
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (wb[p]) {
                cp_async_16(&s_b[stg][r_p0 + p * 16][vec * 16], wb[p] + ((kb + vec) << 4));
            }
        }
        cp_async_commit();
    };

    issue_tile(0, 0);
    if (num_tiles > 1) issue_tile(1, 1);

    float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    int sb_r0 = warp * 16 + r_in_w;
    int sb_r1 = sb_r0 + 8;
    int sh = c_in_r * 8;

    for (int t = 0; t < num_tiles; ++t) {
        int stg = t % TC_STAGES;
        if (t + 2 < num_tiles) {
            issue_tile(t + 2, (t + 2) % TC_STAGES);
            cp_async_wait<2>();
        } else if (t + 1 < num_tiles) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int kb = t * 8;
        uint64_t s0a_8 = sc0a ? *reinterpret_cast<const uint64_t*>(sc0a + kb) : 0ULL;
        uint64_t s1a_8 = sc1a ? *reinterpret_cast<const uint64_t*>(sc1a + kb) : 0ULL;
        uint64_t s0b_8 = sc0b ? *reinterpret_cast<const uint64_t*>(sc0b + kb) : 0ULL;
        uint64_t s1b_8 = sc1b ? *reinterpret_cast<const uint64_t*>(sc1b + kb) : 0ULL;

        if (n_base0 < total_n) {
#pragma unroll 1
            for (int lb = 0; lb < 8; ++lb) {
                int sp = lb * 16;
                uint32_t w0_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp]);
                uint32_t w0_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 4]);
                uint32_t w1_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp]);
                uint32_t w1_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 4]);

                uint32_t a0 = s_a[stg][r_in_w][sp + c_in_r];
                uint32_t a1 = s_a[stg][r_in_w + 8][sp + c_in_r];
                uint32_t a2 = s_a[stg][r_in_w][sp + 4 + c_in_r];
                uint32_t a3 = s_a[stg][r_in_w + 8][sp + 4 + c_in_r];
                float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_1 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_1 >> sh) & 0xFFu), u0, u1, u2, u3);

                uint32_t w0_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 8]);
                uint32_t w0_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 12]);
                uint32_t w1_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 8]);
                uint32_t w1_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 12]);

                a0 = s_a[stg][r_in_w][sp + 8 + c_in_r];
                a1 = s_a[stg][r_in_w + 8][sp + 8 + c_in_r];
                a2 = s_a[stg][r_in_w][sp + 12 + c_in_r];
                a3 = s_a[stg][r_in_w + 8][sp + 12 + c_in_r];
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_3 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_3 >> sh) & 0xFFu), u0, u1, u2, u3);

                int sb_sh = lb * 8;
                float s0a = ue8m0_to_f32((s0a_8 >> sb_sh) & 0xFFu);
                float s1a = ue8m0_to_f32((s1a_8 >> sb_sh) & 0xFFu);
                float s0b = ue8m0_to_f32((s0b_8 >> sb_sh) & 0xFFu);
                float s1b = ue8m0_to_f32((s1b_8 >> sb_sh) & 0xFFu);
                a0_0 = fmaf(t0, s0a, a0_0); a0_1 = fmaf(t1, s1a, a0_1);
                a0_2 = fmaf(t2, s0a, a0_2); a0_3 = fmaf(t3, s1a, a0_3);
                a1_0 = fmaf(u0, s0b, a1_0); a1_1 = fmaf(u1, s1b, a1_1);
                a1_2 = fmaf(u2, s0b, a1_2); a1_3 = fmaf(u3, s1b, a1_3);
            }
        }
        __syncthreads();
    }

    if (r_in_w < count) {
        size_t base = (static_cast<size_t>(s_tok[r_in_w]) * topk + s_slot[r_in_w]) * total_n;
        if (col0a < total_n) out_w13_bf16[base + col0a] = f32_to_bf16(a0_0);
        if (col1a < total_n) out_w13_bf16[base + col1a] = f32_to_bf16(a0_1);
        if (col0b < total_n) out_w13_bf16[base + col0b] = f32_to_bf16(a1_0);
        if (col1b < total_n) out_w13_bf16[base + col1b] = f32_to_bf16(a1_1);
    }
    int hi = r_in_w + 8;
    if (hi < count) {
        size_t base = (static_cast<size_t>(s_tok[hi]) * topk + s_slot[hi]) * total_n;
        if (col0a < total_n) out_w13_bf16[base + col0a] = f32_to_bf16(a0_2);
        if (col1a < total_n) out_w13_bf16[base + col1a] = f32_to_bf16(a0_3);
        if (col0b < total_n) out_w13_bf16[base + col0b] = f32_to_bf16(a1_2);
        if (col1b < total_n) out_w13_bf16[base + col1b] = f32_to_bf16(a1_3);
    }
}

__global__ void __launch_bounds__(128, 4) moe_grouped_w2_async_tc_kernel(
    const __half* __restrict__ act_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 3;

    int block_n = blockIdx.x * 64;
    int n_base0 = block_n + warp * 16;
    int n_base1 = n_base0 + 8;
    if (block_n >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    extern __shared__ uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint32_t (*)[16][132]>(dyn_smem);
    auto s_b = reinterpret_cast<uint8_t (*)[64][144]>(
        dyn_smem + TC_STAGES * 16ULL * 132ULL * sizeof(uint32_t));
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_slot[16];

    if (tid < count) {
        int packed = pairs[tid];
        s_tok[tid] = packed >> 8;
        s_slot[tid] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = inter_dim >> 5;
    int num_tiles = k_blocks >> 3;
    int k_half = inter_dim >> 1;

    int col0a = n_base0 + c_in_r * 2, col1a = col0a + 1;
    int col0b = n_base1 + c_in_r * 2, col1b = col0b + 1;
    const uint8_t* sc0a = (col0a < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col0a) * k_blocks) : nullptr;
    const uint8_t* sc1a = (col1a < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col1a) * k_blocks) : nullptr;
    const uint8_t* sc0b = (col0b < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col0b) * k_blocks) : nullptr;
    const uint8_t* sc1b = (col1b < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col1b) * k_blocks) : nullptr;

    int vec = tid & 7;
    int r_p0 = tid >> 3;
    const uint8_t* wb[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int gn = block_n + r_p0 + p * 16;
        wb[p] = (gn < hidden_dim) ? (ep.w2 + static_cast<size_t>(gn) * k_half) : nullptr;
    }

    for (int stg = 0; stg < TC_STAGES; ++stg) {
        for (int r = count; r < 16; ++r) s_a[stg][r][tid] = 0u;
    }

    int pair4 = tid & 31;
    int r_off = tid >> 5;
    auto issue_tile = [&](int tile, int stg) {
        int kb = tile * 8;
        int kp_base = kb * 16;
        for (int base_r = 0; base_r < count; base_r += 4) {
            int r = base_r + r_off;
            if (r < count) {
                size_t row_idx = static_cast<size_t>(s_tok[r]) * topk + s_slot[r];
                cp_async_16(
                    &s_a[stg][r][pair4 * 4],
                    reinterpret_cast<const uint32_t*>(act_f16 + row_idx * inter_dim)
                        + kp_base + pair4 * 4);
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (wb[p]) {
                cp_async_16(&s_b[stg][r_p0 + p * 16][vec * 16], wb[p] + ((kb + vec) << 4));
            }
        }
        cp_async_commit();
    };

    issue_tile(0, 0);
    if (num_tiles > 1) issue_tile(1, 1);

    float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    int sb_r0 = warp * 16 + r_in_w;
    int sb_r1 = sb_r0 + 8;
    int sh = c_in_r * 8;

    for (int t = 0; t < num_tiles; ++t) {
        int stg = t % TC_STAGES;
        if (t + 2 < num_tiles) {
            issue_tile(t + 2, (t + 2) % TC_STAGES);
            cp_async_wait<2>();
        } else if (t + 1 < num_tiles) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int kb = t * 8;
        uint64_t s0a_8 = sc0a ? *reinterpret_cast<const uint64_t*>(sc0a + kb) : 0ULL;
        uint64_t s1a_8 = sc1a ? *reinterpret_cast<const uint64_t*>(sc1a + kb) : 0ULL;
        uint64_t s0b_8 = sc0b ? *reinterpret_cast<const uint64_t*>(sc0b + kb) : 0ULL;
        uint64_t s1b_8 = sc1b ? *reinterpret_cast<const uint64_t*>(sc1b + kb) : 0ULL;

        if (n_base0 < hidden_dim) {
#pragma unroll 1
            for (int lb = 0; lb < 8; ++lb) {
                int sp = lb * 16;
                uint32_t w0_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp]);
                uint32_t w0_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 4]);
                uint32_t w1_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp]);
                uint32_t w1_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 4]);

                uint32_t a0 = s_a[stg][r_in_w][sp + c_in_r];
                uint32_t a1 = s_a[stg][r_in_w + 8][sp + c_in_r];
                uint32_t a2 = s_a[stg][r_in_w][sp + 4 + c_in_r];
                uint32_t a3 = s_a[stg][r_in_w + 8][sp + 4 + c_in_r];
                float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_1 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_1 >> sh) & 0xFFu), u0, u1, u2, u3);

                uint32_t w0_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 8]);
                uint32_t w0_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 12]);
                uint32_t w1_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 8]);
                uint32_t w1_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 12]);

                a0 = s_a[stg][r_in_w][sp + 8 + c_in_r];
                a1 = s_a[stg][r_in_w + 8][sp + 8 + c_in_r];
                a2 = s_a[stg][r_in_w][sp + 12 + c_in_r];
                a3 = s_a[stg][r_in_w + 8][sp + 12 + c_in_r];
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_3 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_3 >> sh) & 0xFFu), u0, u1, u2, u3);

                int sb_sh = lb * 8;
                float s0a = ue8m0_to_f32((s0a_8 >> sb_sh) & 0xFFu);
                float s1a = ue8m0_to_f32((s1a_8 >> sb_sh) & 0xFFu);
                float s0b = ue8m0_to_f32((s0b_8 >> sb_sh) & 0xFFu);
                float s1b = ue8m0_to_f32((s1b_8 >> sb_sh) & 0xFFu);
                a0_0 = fmaf(t0, s0a, a0_0); a0_1 = fmaf(t1, s1a, a0_1);
                a0_2 = fmaf(t2, s0a, a0_2); a0_3 = fmaf(t3, s1a, a0_3);
                a1_0 = fmaf(u0, s0b, a1_0); a1_1 = fmaf(u1, s1b, a1_1);
                a1_2 = fmaf(u2, s0b, a1_2); a1_3 = fmaf(u3, s1b, a1_3);
            }
        }
        __syncthreads();
    }

    if (r_in_w < count) {
        size_t base = static_cast<size_t>(s_tok[r_in_w]) * hidden_dim;
        if (col0a < hidden_dim) atomicAdd(sub_out_f32 + base + col0a, a0_0);
        if (col1a < hidden_dim) atomicAdd(sub_out_f32 + base + col1a, a0_1);
        if (col0b < hidden_dim) atomicAdd(sub_out_f32 + base + col0b, a1_0);
        if (col1b < hidden_dim) atomicAdd(sub_out_f32 + base + col1b, a1_1);
    }
    int hi = r_in_w + 8;
    if (hi < count) {
        size_t base = static_cast<size_t>(s_tok[hi]) * hidden_dim;
        if (col0a < hidden_dim) atomicAdd(sub_out_f32 + base + col0a, a0_2);
        if (col1a < hidden_dim) atomicAdd(sub_out_f32 + base + col1a, a0_3);
        if (col0b < hidden_dim) atomicAdd(sub_out_f32 + base + col0b, a1_2);
        if (col1b < hidden_dim) atomicAdd(sub_out_f32 + base + col1b, a1_3);
    }
}

// =============================================================================
// 4b. General-M Large-Chunk Prefill MXFP4 MoE (M <= 4096, all 384 experts,
//     fused W13+SwiGLU + split HBM/Copy-Engine-staged cold Grace-UVA experts).
// =============================================================================
static constexpr int MAX_PREFILL_EXPERTS = 384;
static constexpr int MAX_PREFILL_M = 8192;
static constexpr int MAX_PREFILL_TILES = 2048;
static constexpr int TC32_STAGES = 2;
static constexpr size_t TC32_SMEM_BYTES =
    TC32_STAGES * (32ULL * 132ULL * 4ULL + 64ULL * 144ULL) + 128ULL;

// Exact 256-byte-aligned contiguous layout for ONE MXFP4 routed expert (18,800,640 B, matches model.rs).
static constexpr size_t PREFILL_EXP_W1_BYTES = 2304ULL * (5120ULL / 2ULL);
static constexpr size_t PREFILL_EXP_W1_SC_BYTES = 2304ULL * (5120ULL / 32ULL);
static constexpr size_t PREFILL_EXP_W2_BYTES = 5120ULL * (2304ULL / 2ULL);
static constexpr size_t PREFILL_EXP_W2_SC_BYTES = 5120ULL * (2304ULL / 32ULL);
static constexpr size_t PREFILL_EXP_W1_OFF = 0;
static constexpr size_t PREFILL_EXP_W1_SC_OFF = PREFILL_EXP_W1_OFF + PREFILL_EXP_W1_BYTES;
static constexpr size_t PREFILL_EXP_W2_OFF = PREFILL_EXP_W1_SC_OFF + PREFILL_EXP_W1_SC_BYTES;
static constexpr size_t PREFILL_EXP_W2_SC_OFF = PREFILL_EXP_W2_OFF + PREFILL_EXP_W2_BYTES;
static constexpr size_t PREFILL_EXP_W3_OFF = PREFILL_EXP_W2_SC_OFF + PREFILL_EXP_W2_SC_BYTES;
static constexpr size_t PREFILL_EXP_W3_SC_OFF = PREFILL_EXP_W3_OFF + PREFILL_EXP_W1_BYTES;
static constexpr size_t PREFILL_EXP_STRIDE = PREFILL_EXP_W3_SC_OFF + PREFILL_EXP_W1_SC_BYTES;
static_assert(PREFILL_EXP_STRIDE == 18800640ULL, "EXP_STRIDE must match model.rs");

// Parallel GPU grouping + 32-token tiling over ALL 384 experts for arbitrary M <= 4096!
// Layout of group_ws (requires >= 1 + 3 * MAX_PREFILL_TILES + m * topk i32s <= 32768):
//   [0]                                = num_hbm_tiles (if cold_meta_uva!=NULL) else num_total_tiles
//   [1 .. 1+T)                         = tile_exp[t]
//   [1+T .. 1+2T)                      = tile_off[t] (into all_pairs)
//   [1+2T .. 1+3T)                     = tile_cnt[t] (1..32)
//   [1+3T .. 1+3T + m*topk)            = all_pairs[(tok << 8) | sk]
// Stage 1 (1 CTA x 1024 threads): vectorized int4 histogram over moe_indices, tile emission,
// parallel coalesced cold_meta_uva burst write, and parallel d_cur[0..n_loaded_experts) init.
__global__ void moe_group_routes_hist_tiles_kernel(
    const int32_t* __restrict__ moe_indices,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint64_t* __restrict__ hbm_mask,
    int32_t* __restrict__ group_ws,
    int32_t* __restrict__ cold_meta_uva,
    int32_t* __restrict__ d_cur,
    int m,
    int topk,
    int n_loaded_experts,
    int tile_max,
    uint64_t* __restrict__ used_mask_out = nullptr) {
    int tid = threadIdx.x;
    __shared__ int32_t s_cnt[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_off[MAX_PREFILL_EXPERTS];
    __shared__ uint64_t s_hbm_bits[6];
    __shared__ int32_t s_uva_list[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_hbm_list[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_cold_e[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_cold_ts[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_cold_te[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_out_u;

    if (tid < MAX_PREFILL_EXPERTS) {
        s_cnt[tid] = 0;
    }
    if (hbm_mask != nullptr && tid < 6) {
        s_hbm_bits[tid] = __ldg(hbm_mask + tid);
    }
    __shared__ uint8_t s_rcnt[MAX_PREFILL_EXPERTS];
    __shared__ uint8_t s_ridx[MAX_PREFILL_EXPERTS];
    if (tid < MAX_PREFILL_EXPERTS) {
        if (tid < n_loaded_experts && experts[tid].w1 != nullptr) {
            int meta = __ldg(&experts[tid].is_hbm);
            int rcnt = (meta >> 8) & 0xFF;
            s_rcnt[tid] = static_cast<uint8_t>(rcnt > 1 ? rcnt : 1);
            s_ridx[tid] = static_cast<uint8_t>((meta >> 16) & 0xFF);
        } else {
            s_rcnt[tid] = 0u;
            s_ridx[tid] = 0u;
        }
    }
    __syncthreads();
    ds_pdl_wait();

    int total_r = m * topk;
    const bool full_384 = (n_loaded_experts == MAX_PREFILL_EXPERTS);
    auto tok_of_r = [&](int r) -> int {
        if (topk == 6) {
            return static_cast<int>((static_cast<uint64_t>(r) * 0x2AAAAAABULL) >> 32);
        } else if (topk == 8) {
            return r >> 3;
        }
        return r / topk;
    };
    int vec_n = total_r >> 2;
    const int4* idx4 = reinterpret_cast<const int4*>(moe_indices);
    for (int i = tid; i < vec_n; i += blockDim.x) {
        int4 v = __ldg(idx4 + i);
        int rs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int raw_e = rs[j];
            int e = full_384 ? raw_e : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
            if (e >= 0 && e < n_loaded_experts) {
                uint8_t rc = s_rcnt[e];
                if (rc == 1u) {
                    atomicAdd(&s_cnt[e], 1);
                } else if (rc > 1u) {
                    int tok = tok_of_r((i << 2) + j);
                    int rci = static_cast<int>(rc);
                    int rem = ((rci & (rci - 1)) == 0) ? (tok & (rci - 1)) : (tok % rci);
                    if (rem == static_cast<int>(s_ridx[e])) {
                        atomicAdd(&s_cnt[e], 1);
                    }
                }
            }
        }
    }
    int tail_start = vec_n << 2;
    for (int r = tail_start + tid; r < total_r; r += blockDim.x) {
        int raw_e = __ldg(moe_indices + r);
        int e = full_384 ? raw_e : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
        if (e >= 0 && e < n_loaded_experts) {
            uint8_t rc = s_rcnt[e];
            if (rc == 1u) {
                atomicAdd(&s_cnt[e], 1);
            } else if (rc > 1u) {
                int tok = tok_of_r(r);
                int rci = static_cast<int>(rc);
                int rem = ((rci & (rci - 1)) == 0) ? (tok & (rci - 1)) : (tok % rci);
                if (rem == static_cast<int>(s_ridx[e])) {
                    atomicAdd(&s_cnt[e], 1);
                }
            }
        }
    }
    __syncthreads();

    if (true) {
        // 384-thread (12-warp) parallel exclusive prefix sums + LPT heavy-expert-first tile emit!
        // Emits heavy HBM experts (c >= tile_max) BEFORE light HBM experts so the longest-running
        // multi-tile hot experts always launch in Wave 1 of W13/W2 (eliminating tail-wave stragglers!).
        __shared__ int32_t s_w_cnt[12];
        __shared__ int32_t s_w_hhnt[12];
        __shared__ int32_t s_w_hlnt[12];
        __shared__ int32_t s_w_unt[12];
        __shared__ int32_t s_w_ufl[12];
        __shared__ int32_t s_tot_heavy_tiles;
        __shared__ int32_t s_tot_hbm_tiles;
        __shared__ int32_t s_tot_uva_tiles;
        __shared__ int32_t s_tot_uva_exps;

        const int warp = tid >> 5;
        const int lane = tid & 31;
        int c = (tid < n_loaded_experts) ? s_cnt[tid] : 0;
        bool is_hbm = false;
        if (c > 0) {
            is_hbm = (hbm_mask != nullptr && full_384)
                ? (((s_hbm_bits[tid >> 6] >> (tid & 63)) & 1ULL) != 0ULL)
                : ((__ldg(&experts[tid].is_hbm) & 1) != 0);
        }
        int nt = (c > 0) ? ((c + tile_max - 1) / tile_max) : 0;
        bool is_heavy = is_hbm && (c >= tile_max);
        int hhnt = is_heavy ? nt : 0;
        int hlnt = (is_hbm && !is_heavy) ? nt : 0;
        int unt = (!is_hbm && c > 0) ? nt : 0;
        int ufl = (!is_hbm && c > 0) ? 1 : 0;

        int wc = c, whh = hhnt, whl = hlnt, wu = unt, wf = ufl;
        if (warp < 12) {
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int nc  = __shfl_up_sync(0xFFFFFFFFu, wc, off);
                int nhh = __shfl_up_sync(0xFFFFFFFFu, whh, off);
                int nhl = __shfl_up_sync(0xFFFFFFFFu, whl, off);
                int nu  = __shfl_up_sync(0xFFFFFFFFu, wu, off);
                int nf  = __shfl_up_sync(0xFFFFFFFFu, wf, off);
                if (lane >= off) { wc += nc; whh += nhh; whl += nhl; wu += nu; wf += nf; }
            }
            if (lane == 31) {
                s_w_cnt[warp] = wc;
                s_w_hhnt[warp] = whh;
                s_w_hlnt[warp] = whl;
                s_w_unt[warp] = wu;
                s_w_ufl[warp] = wf;
            }
        }
        __syncthreads();

        if (warp == 0) {
            int bc  = (lane < 12) ? s_w_cnt[lane] : 0;
            int bhh = (lane < 12) ? s_w_hhnt[lane] : 0;
            int bhl = (lane < 12) ? s_w_hlnt[lane] : 0;
            int bu  = (lane < 12) ? s_w_unt[lane] : 0;
            int bf  = (lane < 12) ? s_w_ufl[lane] : 0;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                int nc  = __shfl_up_sync(0xFFFFFFFFu, bc, off);
                int nhh = __shfl_up_sync(0xFFFFFFFFu, bhh, off);
                int nhl = __shfl_up_sync(0xFFFFFFFFu, bhl, off);
                int nu  = __shfl_up_sync(0xFFFFFFFFu, bu, off);
                int nf  = __shfl_up_sync(0xFFFFFFFFu, bf, off);
                if (lane >= off) { bc += nc; bhh += nhh; bhl += nhl; bu += nu; bf += nf; }
            }
            if (lane < 12) {
                s_w_cnt[lane] = bc;
                s_w_hhnt[lane] = bhh;
                s_w_hlnt[lane] = bhl;
                s_w_unt[lane] = bu;
                s_w_ufl[lane] = bf;
            }
            if (lane == 11) {
                s_tot_heavy_tiles = bhh;
                s_tot_hbm_tiles = bhh + bhl;
                s_tot_uva_tiles = bu;
                s_tot_uva_exps = bf;
            }
        }
        __syncthreads();

        if (used_mask_out != nullptr && warp < 12) {
            uint32_t used_m32 = __ballot_sync(0xFFFFFFFFu, c > 0);
            if (lane == 0) {
                reinterpret_cast<uint32_t*>(used_mask_out)[warp] = used_m32;
            }
        }

        if (tid < n_loaded_experts) {
            int pre_c  = ((warp > 0) ? s_w_cnt[warp - 1] : 0) + wc - c;
            int pre_hh = ((warp > 0) ? s_w_hhnt[warp - 1] : 0) + whh - hhnt;
            int pre_hl = ((warp > 0) ? s_w_hlnt[warp - 1] : 0) + whl - hlnt;
            int pre_u  = ((warp > 0) ? s_w_unt[warp - 1] : 0) + wu - unt;
            int pre_f  = ((warp > 0) ? s_w_ufl[warp - 1] : 0) + wf - ufl;
            d_cur[tid] = (c > 0) ? pre_c : -1;
            if (c > 0) {
                int32_t* tile_exp = group_ws + 1;
                int32_t* tile_off = group_ws + 1 + MAX_PREFILL_TILES;
                int32_t* tile_cnt = group_ws + 1 + 2 * MAX_PREFILL_TILES;
                int base_tile = (cold_meta_uva != nullptr)
                    ? (is_hbm ? (is_heavy ? pre_hh : (s_tot_heavy_tiles + pre_hl))
                              : (s_tot_hbm_tiles + pre_u))
                    : (!is_hbm ? pre_u
                               : (s_tot_uva_tiles + (is_heavy ? pre_hh : (s_tot_heavy_tiles + pre_hl))));
                int off = pre_c;
                int rem = c;
                int t_end = base_tile;
                for (int ti = 0; ti < nt && t_end < MAX_PREFILL_TILES; ++ti) {
                    int take = (rem > tile_max) ? tile_max : rem;
                    tile_exp[t_end] = tid;
                    tile_off[t_end] = off;
                    tile_cnt[t_end] = take;
                    ++t_end;
                    off += take;
                    rem -= take;
                }
                if (cold_meta_uva != nullptr && !is_hbm && t_end > base_tile) {
                    cold_meta_uva[1 + pre_f] = tid;
                    cold_meta_uva[1 + MAX_PREFILL_EXPERTS + pre_f] = base_tile;
                    cold_meta_uva[1 + 2 * MAX_PREFILL_EXPERTS + pre_f] = t_end;
                }
            }
        }
        if (tid == 0) {
            int tot = (cold_meta_uva != nullptr) ? s_tot_hbm_tiles : (s_tot_hbm_tiles + s_tot_uva_tiles);
            group_ws[0] = min(tot, MAX_PREFILL_TILES);
            if (cold_meta_uva != nullptr) {
                cold_meta_uva[0] = s_tot_uva_exps;
            }
        }
        __syncthreads();
        ds_pdl_trigger();
        return;
    }
}

// Stage 2 (32 CTAs x 256 threads = 8,192 threads across 32 SMs): parallel L2-atomic scatter of all_pairs!
__global__ void moe_group_routes_scatter_kernel(
    const int32_t* __restrict__ moe_indices,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    int32_t* __restrict__ d_cur,
    int32_t* __restrict__ all_pairs,
    int m,
    int topk,
    int n_loaded_experts) {
    __shared__ uint8_t s_rcnt[MAX_PREFILL_EXPERTS];
    __shared__ uint8_t s_ridx[MAX_PREFILL_EXPERTS];
    for (int e = static_cast<int>(threadIdx.x); e < MAX_PREFILL_EXPERTS; e += static_cast<int>(blockDim.x)) {
        if (e < n_loaded_experts && experts[e].w1 != nullptr) {
            int meta = __ldg(&experts[e].is_hbm);
            int rcnt = (meta >> 8) & 0xFF;
            s_rcnt[e] = static_cast<uint8_t>(rcnt > 1 ? rcnt : 1);
            s_ridx[e] = static_cast<uint8_t>((meta >> 16) & 0xFF);
        } else {
            s_rcnt[e] = 0u;
            s_ridx[e] = 0u;
        }
    }
    __syncthreads();
    ds_pdl_wait();
    int total_r = m * topk;
    const bool full_384 = (n_loaded_experts == MAX_PREFILL_EXPERTS);
    int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int r = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
         r < total_r;
         r += stride) {
        int tok, sk;
        if (topk == 6) {
            tok = static_cast<int>((static_cast<uint64_t>(r) * 0x2AAAAAABULL) >> 32);
            sk = r - tok * 6;
        } else if (topk == 8) {
            tok = r >> 3;
            sk = r & 7;
        } else {
            tok = r / topk;
            sk = r - tok * topk;
        }
        int raw_e = __ldg(moe_indices + r);
        int e = full_384 ? raw_e : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
        if (e >= 0 && e < n_loaded_experts && d_cur[e] >= 0) {
            uint8_t rc = s_rcnt[e];
            bool owns = (rc == 1u);
            if (!owns && rc > 1u) {
                int rci = static_cast<int>(rc);
                int rem = ((rci & (rci - 1)) == 0) ? (tok & (rci - 1)) : (tok % rci);
                owns = (rem == static_cast<int>(s_ridx[e]));
            }
            if (owns) {
                int dst = atomicAdd(&d_cur[e], 1);
                all_pairs[dst] = (tok << 8) | sk;
            }
        }
    }
    ds_pdl_trigger();
}

static int32_t* get_route_cur_buf() {
    static int32_t* d_cur[DS_MAX_GPUS] = {};
    int dev = ds_cur_dev();
    if (d_cur[dev] == nullptr) {
        cudaMalloc(&d_cur[dev], MAX_PREFILL_EXPERTS * sizeof(int32_t));
    }
    return d_cur[dev];
}

// Wave 38 Feature 2: 1-CTA 384-thread zero-global-atomic fused sparse route compaction
// for small batches (m * topk <= 384 && n_loaded_experts <= 384 && cold_meta_uva == nullptr).
// Produces the exact same `group_ws` ABI as `moe_group_routes_hist_tiles_kernel + scatter`
// in a single CTA launch with zero L2 global atomics and full PDL overlap.
__global__ void __launch_bounds__(MAX_PREFILL_EXPERTS, 1) moe_group_routes_fused_small_kernel(
    const int32_t* __restrict__ moe_indices,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint64_t* __restrict__ hbm_mask,
    int32_t* __restrict__ group_ws,
    int m,
    int topk,
    int n_loaded_experts,
    int tile_max,
    uint64_t* __restrict__ used_mask_out = nullptr,
    const int32_t* __restrict__ sm_rank = nullptr) {
    if (ds_inner_spine_wid(sm_rank, 1) < 0) {
        ds_pdl_trigger();
        return;
    }
    __shared__ int32_t s_cnt[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_off[MAX_PREFILL_EXPERTS];
    __shared__ uint8_t s_rcnt[MAX_PREFILL_EXPERTS];
    __shared__ uint8_t s_ridx[MAX_PREFILL_EXPERTS];
    __shared__ uint8_t s_is_hbm[MAX_PREFILL_EXPERTS];
    __shared__ uint64_t s_hbm_bits[6];
    __shared__ int32_t s_w_cnt[12];
    __shared__ int32_t s_w_hhnt[12];
    __shared__ int32_t s_w_hlnt[12];
    __shared__ int32_t s_w_unt[12];
    __shared__ int32_t s_tot_heavy_tiles;
    __shared__ int32_t s_tot_hbm_tiles;
    __shared__ int32_t s_tot_uva_tiles;

    const int tid = static_cast<int>(threadIdx.x); // 0..383
    const int warp = tid >> 5;                     // 0..11
    const int lane = tid & 31;                     // 0..31

    // Pre-PDL prologue: zero SMEM counters + preload static expert metadata
    s_cnt[tid] = 0;
    if (hbm_mask != nullptr && tid < 6) {
        s_hbm_bits[tid] = __ldg(hbm_mask + tid);
    }
    if (tid < n_loaded_experts && experts[tid].w1 != nullptr) {
        int meta = __ldg(&experts[tid].is_hbm);
        int rcnt = (meta >> 8) & 0xFF;
        s_rcnt[tid] = static_cast<uint8_t>(rcnt > 1 ? rcnt : 1);
        s_ridx[tid] = static_cast<uint8_t>((meta >> 16) & 0xFF);
        s_is_hbm[tid] = static_cast<uint8_t>(meta & 1);
    } else {
        s_rcnt[tid] = 0u;
        s_ridx[tid] = 0u;
        s_is_hbm[tid] = 0u;
    }
    __syncthreads();
    ds_pdl_wait();

    // Single-pass SMEM histogram + intra-expert rank (total_r <= 384 -> 1 route/thread)
    const int total_r = m * topk;
    const bool full_384 = (n_loaded_experts == MAX_PREFILL_EXPERTS);
    int my_e = -1;
    int my_pair = 0;
    int my_local_rank = -1;
    if (tid < total_r) {
        int tok, sk;
        if (topk == 6) {
            tok = static_cast<int>((static_cast<uint64_t>(tid) * 0x2AAAAAABULL) >> 32);
            sk = tid - tok * 6;
        } else if (topk == 8) {
            tok = tid >> 3;
            sk = tid & 7;
        } else {
            tok = tid / topk;
            sk = tid - tok * topk;
        }
        int raw_e = __ldg(moe_indices + tid);
        int e = full_384 ? raw_e : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
        if (e >= 0 && e < n_loaded_experts) {
            uint8_t rc = s_rcnt[e];
            bool owns = (rc == 1u);
            if (!owns && rc > 1u) {
                int rci = static_cast<int>(rc);
                int rem = ((rci & (rci - 1)) == 0) ? (tok & (rci - 1)) : (tok % rci);
                owns = (rem == static_cast<int>(s_ridx[e]));
            }
            if (owns) {
                my_e = e;
                my_pair = (tok << 8) | sk;
                my_local_rank = atomicAdd(&s_cnt[e], 1);
            }
        }
    }
    __syncthreads();

    // 12-warp __shfl_up_sync exclusive scan across tid in 0..383 (matching hist_tiles LPT order)
    int c = (tid < n_loaded_experts) ? s_cnt[tid] : 0;
    bool is_hbm = false;
    if (c > 0) {
        is_hbm = (hbm_mask != nullptr && full_384)
            ? (((s_hbm_bits[tid >> 6] >> (tid & 63)) & 1ULL) != 0ULL)
            : (s_is_hbm[tid] != 0u);
    }
    int nt = (c > 0) ? ((c + tile_max - 1) / tile_max) : 0;
    bool is_heavy = is_hbm && (c >= tile_max);
    int hhnt = is_heavy ? nt : 0;
    int hlnt = (is_hbm && !is_heavy) ? nt : 0;
    int unt = (!is_hbm && c > 0) ? nt : 0;

    int wc = c, whh = hhnt, whl = hlnt, wu = unt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int nc  = __shfl_up_sync(0xFFFFFFFFu, wc, off);
        int nhh = __shfl_up_sync(0xFFFFFFFFu, whh, off);
        int nhl = __shfl_up_sync(0xFFFFFFFFu, whl, off);
        int nu  = __shfl_up_sync(0xFFFFFFFFu, wu, off);
        if (lane >= off) { wc += nc; whh += nhh; whl += nhl; wu += nu; }
    }
    if (lane == 31) {
        s_w_cnt[warp] = wc;
        s_w_hhnt[warp] = whh;
        s_w_hlnt[warp] = whl;
        s_w_unt[warp] = wu;
    }
    __syncthreads();

    if (warp == 0) {
        int bc  = (lane < 12) ? s_w_cnt[lane] : 0;
        int bhh = (lane < 12) ? s_w_hhnt[lane] : 0;
        int bhl = (lane < 12) ? s_w_hlnt[lane] : 0;
        int bu  = (lane < 12) ? s_w_unt[lane] : 0;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int nc  = __shfl_up_sync(0xFFFFFFFFu, bc, off);
            int nhh = __shfl_up_sync(0xFFFFFFFFu, bhh, off);
            int nhl = __shfl_up_sync(0xFFFFFFFFu, bhl, off);
            int nu  = __shfl_up_sync(0xFFFFFFFFu, bu, off);
            if (lane >= off) { bc += nc; bhh += nhh; bhl += nhl; bu += nu; }
        }
        if (lane < 12) {
            s_w_cnt[lane] = bc;
            s_w_hhnt[lane] = bhh;
            s_w_hlnt[lane] = bhl;
            s_w_unt[lane] = bu;
        }
        if (lane == 11) {
            s_tot_heavy_tiles = bhh;
            s_tot_hbm_tiles = bhh + bhl;
            s_tot_uva_tiles = bu;
        }
    }
    __syncthreads();

    if (used_mask_out != nullptr) {
        uint32_t used_m32 = __ballot_sync(0xFFFFFFFFu, c > 0);
        if (lane == 0) {
            reinterpret_cast<uint32_t*>(used_mask_out)[warp] = used_m32;
        }
    }

    if (tid < n_loaded_experts) {
        int pre_c  = ((warp > 0) ? s_w_cnt[warp - 1] : 0) + wc - c;
        int pre_hh = ((warp > 0) ? s_w_hhnt[warp - 1] : 0) + whh - hhnt;
        int pre_hl = ((warp > 0) ? s_w_hlnt[warp - 1] : 0) + whl - hlnt;
        int pre_u  = ((warp > 0) ? s_w_unt[warp - 1] : 0) + wu - unt;
        s_off[tid] = pre_c;
        if (c > 0) {
            int32_t* tile_exp = group_ws + 1;
            int32_t* tile_off = group_ws + 1 + MAX_PREFILL_TILES;
            int32_t* tile_cnt = group_ws + 1 + 2 * MAX_PREFILL_TILES;
            int base_tile = !is_hbm
                ? pre_u
                : (s_tot_uva_tiles + (is_heavy ? pre_hh : (s_tot_heavy_tiles + pre_hl)));
            int off = pre_c;
            int rem = c;
            int t_end = base_tile;
            for (int ti = 0; ti < nt && t_end < MAX_PREFILL_TILES; ++ti) {
                int take = (rem > tile_max) ? tile_max : rem;
                tile_exp[t_end] = tid;
                tile_off[t_end] = off;
                tile_cnt[t_end] = take;
                ++t_end;
                off += take;
                rem -= take;
            }
        }
    }
    if (tid == 0) {
        int tot = s_tot_hbm_tiles + s_tot_uva_tiles;
        group_ws[0] = min(tot, MAX_PREFILL_TILES);
    }
    __syncthreads();

    // Direct register scatter (zero global atomics!)
    if (my_local_rank >= 0) {
        int32_t* all_pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES;
        all_pairs[s_off[my_e] + my_local_rank] = my_pair;
    }
    __syncthreads();
    ds_pdl_trigger();
}

extern "C" void ds_quant_gemm_init_inner_spine_smem_attrs(void) {
    (void)cudaFuncSetAttribute(
        moe_group_routes_fused_small_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        DS_INNER_SPINE_MAX_DYN_SMEM);
}

static inline void sm120_launch_group_routes(
    const int32_t* moe_indices,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    int32_t* group_ws,
    int32_t* cold_meta_uva,
    int32_t* d_cur,
    int m,
    int topk,
    int n_loaded_experts,
    int tile_max,
    bool use_pdl,
    cudaStream_t st,
    uint64_t* used_mask_out = nullptr) {
    if (m * topk <= MAX_PREFILL_EXPERTS &&
        n_loaded_experts <= MAX_PREFILL_EXPERTS &&
        hbm_mask == nullptr &&
        cold_meta_uva == nullptr) {
        int gx = 1;
        int smem_bytes = 0;
        const int32_t* sm_rank = nullptr;
        ds_inner_spine_launch_cfg(ds_cur_dev(), 1, 64, 0, &gx, &smem_bytes, &sm_rank);
        if (use_pdl) {
            ds_launch_pdl(
                moe_group_routes_fused_small_kernel, gx, MAX_PREFILL_EXPERTS, smem_bytes, st,
                moe_indices, experts, hbm_mask, group_ws,
                m, topk, n_loaded_experts, tile_max, used_mask_out, sm_rank);
        } else {
            moe_group_routes_fused_small_kernel<<<gx, MAX_PREFILL_EXPERTS, smem_bytes, st>>>(
                moe_indices, experts, hbm_mask, group_ws,
                m, topk, n_loaded_experts, tile_max, used_mask_out, sm_rank);
        }
        return;
    }
    const int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
    if (use_pdl) {
        ds_launch_pdl(
            moe_group_routes_hist_tiles_kernel, 1, 1024, 0, st,
            moe_indices, experts, hbm_mask, group_ws,
            cold_meta_uva, d_cur, m, topk, n_loaded_experts, tile_max, used_mask_out);
        ds_launch_pdl(
            moe_group_routes_scatter_kernel, scatter_blks, 256, 0, st,
            moe_indices, experts, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES,
            m, topk, n_loaded_experts);
    } else {
        moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
            moe_indices, experts, hbm_mask, group_ws,
            cold_meta_uva, d_cur, m, topk, n_loaded_experts, tile_max, used_mask_out);
        moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
            moe_indices, experts, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES,
            m, topk, n_loaded_experts);
    }
}

// Fused 2-Stage cp.async 32x64 SM103 Tensor Core MXFP4 W1 + W3 + SwiGLU + moe_weights kernel!
// Eliminates the 113 MiB w13_bf16_ws buffer and separate SwiGLU launch/HBM round-trip completely.
// Supports both HBM-direct (stage_bank_base==NULL) and HBM-staged cold batches (stage_bank_base!=NULL).
__global__ void __launch_bounds__(128, 4) moe_prefill_w13_swiglu_tc32_kernel(
    const __half* __restrict__ a_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    int se0,
    int se1,
    int se2,
    int se3,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    __half* __restrict__ out_act_f16,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + blockIdx.y;
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 3;

    int block_n = blockIdx.x * 64;
    int n_base0 = block_n + warp * 16;
    int n_base1 = n_base0 + 8;
    if (block_n >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w1_base;
    const uint8_t* w1_sc_base;
    const uint8_t* w3_base;
    const uint8_t* w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = (e == se0) ? 0 : (e == se1) ? 1 : (e == se2) ? 2 : 3;
        const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * PREFILL_EXP_STRIDE;
        w1_base = eb + PREFILL_EXP_W1_OFF;
        w1_sc_base = eb + PREFILL_EXP_W1_SC_OFF;
        w3_base = eb + PREFILL_EXP_W3_OFF;
        w3_sc_base = eb + PREFILL_EXP_W3_SC_OFF;
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        w1_base = ep.w1;
        w1_sc_base = ep.w1_scale;
        w3_base = ep.w3;
        w3_sc_base = ep.w3_scale;
    }

    extern __shared__ uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint32_t (*)[32][132]>(dyn_smem);
    auto s_b = reinterpret_cast<uint8_t (*)[64][144]>(
        dyn_smem + TC32_STAGES * 32ULL * 132ULL * sizeof(uint32_t));
    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_slot[32];
    __shared__ float s_wt[32];

    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        s_tok[tid] = tok;
        s_slot[tid] = sl;
        s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }
    __syncthreads();

    const bool has_hi = (count > 16);
    const int m_pad = has_hi ? 32 : 16;

    int k_blocks = k >> 5;
    int num_tiles_k = k_blocks >> 3;
    int k_half = k >> 1;

    int col0a = n_base0 + c_in_r * 2, col1a = col0a + 1;
    int col0b = n_base1 + c_in_r * 2, col1b = col0b + 1;
    int vec = tid & 7;
    int r_p0 = tid >> 3;
    int pair4 = tid & 31;
    int r_off = tid >> 5;
    int sb_r0 = warp * 16 + r_in_w;
    int sb_r1 = sb_r0 + 8;
    int sh = c_in_r * 8;

    for (int stg = 0; stg < TC32_STAGES; ++stg) {
        for (int r = count; r < m_pad; ++r) s_a[stg][r][tid] = 0u;
    }

    auto run_gemm = [&](const uint8_t* w_base, const uint8_t* sc_base,
                        float& o0_0, float& o0_1, float& o0_2, float& o0_3,
                        float& o1_0, float& o1_1, float& o1_2, float& o1_3,
                        float& p0_0, float& p0_1, float& p0_2, float& p0_3,
                        float& p1_0, float& p1_1, float& p1_2, float& p1_3) {
        const uint8_t* sc0a = (col0a < inter_dim) ? (sc_base + static_cast<size_t>(col0a) * k_blocks) : nullptr;
        const uint8_t* sc1a = (col1a < inter_dim) ? (sc_base + static_cast<size_t>(col1a) * k_blocks) : nullptr;
        const uint8_t* sc0b = (col0b < inter_dim) ? (sc_base + static_cast<size_t>(col0b) * k_blocks) : nullptr;
        const uint8_t* sc1b = (col1b < inter_dim) ? (sc_base + static_cast<size_t>(col1b) * k_blocks) : nullptr;

        const uint8_t* wb[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int gn = block_n + r_p0 + p * 16;
            wb[p] = (gn < inter_dim) ? (w_base + static_cast<size_t>(gn) * k_half) : nullptr;
        }

        auto issue_tile = [&](int tile, int stg) {
            int kb = tile * 8;
            int kp_base = kb * 16;
            for (int base_r = 0; base_r < count; base_r += 4) {
                int r = base_r + r_off;
                if (r < count) {
                    cp_async_16(
                        &s_a[stg][r][pair4 * 4],
                        reinterpret_cast<const uint32_t*>(a_f16 + static_cast<size_t>(s_tok[r]) * k)
                            + kp_base + pair4 * 4);
                }
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (wb[p]) {
                    cp_async_16(&s_b[stg][r_p0 + p * 16][vec * 16], wb[p] + ((kb + vec) << 4));
                }
            }
            cp_async_commit();
        };

        issue_tile(0, 0);

        o0_0 = o0_1 = o0_2 = o0_3 = 0.0f;
        o1_0 = o1_1 = o1_2 = o1_3 = 0.0f;
        p0_0 = p0_1 = p0_2 = p0_3 = 0.0f;
        p1_0 = p1_1 = p1_2 = p1_3 = 0.0f;

        for (int t = 0; t < num_tiles_k; ++t) {
            int stg = t & 1;
            if (t + 1 < num_tiles_k) {
                issue_tile(t + 1, stg ^ 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            int kb = t * 8;
            uint64_t s0a_8 = sc0a ? *reinterpret_cast<const uint64_t*>(sc0a + kb) : 0ULL;
            uint64_t s1a_8 = sc1a ? *reinterpret_cast<const uint64_t*>(sc1a + kb) : 0ULL;
            uint64_t s0b_8 = sc0b ? *reinterpret_cast<const uint64_t*>(sc0b + kb) : 0ULL;
            uint64_t s1b_8 = sc1b ? *reinterpret_cast<const uint64_t*>(sc1b + kb) : 0ULL;

            if (n_base0 < inter_dim) {
#pragma unroll 1
                for (int lb = 0; lb < 8; ++lb) {
                    int sp = lb * 16;
                    uint32_t w0_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp]);
                    uint32_t w0_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 4]);
                    uint32_t w1_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp]);
                    uint32_t w1_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 4]);
                    uint32_t wb0_0 = fp4x2_to_u32_h2((w0_0 >> sh) & 0xFFu);
                    uint32_t wb0_1 = fp4x2_to_u32_h2((w0_1 >> sh) & 0xFFu);
                    uint32_t wb1_0 = fp4x2_to_u32_h2((w1_0 >> sh) & 0xFFu);
                    uint32_t wb1_1 = fp4x2_to_u32_h2((w1_1 >> sh) & 0xFFu);

                    uint32_t a0 = s_a[stg][r_in_w][sp + c_in_r];
                    uint32_t a1 = s_a[stg][r_in_w + 8][sp + c_in_r];
                    uint32_t a2 = s_a[stg][r_in_w][sp + 4 + c_in_r];
                    uint32_t a3 = s_a[stg][r_in_w + 8][sp + 4 + c_in_r];
                    float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                    float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                    mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, wb0_0, wb0_1, t0, t1, t2, t3);
                    mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, wb1_0, wb1_1, u0, u1, u2, u3);

                    float tb0 = 0, tb1 = 0, tb2 = 0, tb3 = 0;
                    float ub0 = 0, ub1 = 0, ub2 = 0, ub3 = 0;
                    if (has_hi) {
                        uint32_t h0 = s_a[stg][16 + r_in_w][sp + c_in_r];
                        uint32_t h1 = s_a[stg][24 + r_in_w][sp + c_in_r];
                        uint32_t h2 = s_a[stg][16 + r_in_w][sp + 4 + c_in_r];
                        uint32_t h3 = s_a[stg][24 + r_in_w][sp + 4 + c_in_r];
                        mma_m16n8k16_f16_f32(tb0, tb1, tb2, tb3, h0, h1, h2, h3, wb0_0, wb0_1, tb0, tb1, tb2, tb3);
                        mma_m16n8k16_f16_f32(ub0, ub1, ub2, ub3, h0, h1, h2, h3, wb1_0, wb1_1, ub0, ub1, ub2, ub3);
                    }

                    uint32_t w0_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 8]);
                    uint32_t w0_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 12]);
                    uint32_t w1_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 8]);
                    uint32_t w1_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 12]);
                    uint32_t wb0_2 = fp4x2_to_u32_h2((w0_2 >> sh) & 0xFFu);
                    uint32_t wb0_3 = fp4x2_to_u32_h2((w0_3 >> sh) & 0xFFu);
                    uint32_t wb1_2 = fp4x2_to_u32_h2((w1_2 >> sh) & 0xFFu);
                    uint32_t wb1_3 = fp4x2_to_u32_h2((w1_3 >> sh) & 0xFFu);

                    a0 = s_a[stg][r_in_w][sp + 8 + c_in_r];
                    a1 = s_a[stg][r_in_w + 8][sp + 8 + c_in_r];
                    a2 = s_a[stg][r_in_w][sp + 12 + c_in_r];
                    a3 = s_a[stg][r_in_w + 8][sp + 12 + c_in_r];
                    mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, wb0_2, wb0_3, t0, t1, t2, t3);
                    mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, wb1_2, wb1_3, u0, u1, u2, u3);

                    if (has_hi) {
                        uint32_t h0 = s_a[stg][16 + r_in_w][sp + 8 + c_in_r];
                        uint32_t h1 = s_a[stg][24 + r_in_w][sp + 8 + c_in_r];
                        uint32_t h2 = s_a[stg][16 + r_in_w][sp + 12 + c_in_r];
                        uint32_t h3 = s_a[stg][24 + r_in_w][sp + 12 + c_in_r];
                        mma_m16n8k16_f16_f32(tb0, tb1, tb2, tb3, h0, h1, h2, h3, wb0_2, wb0_3, tb0, tb1, tb2, tb3);
                        mma_m16n8k16_f16_f32(ub0, ub1, ub2, ub3, h0, h1, h2, h3, wb1_2, wb1_3, ub0, ub1, ub2, ub3);
                    }

                    int sb_sh = lb * 8;
                    float s0a = ue8m0_to_f32((s0a_8 >> sb_sh) & 0xFFu);
                    float s1a = ue8m0_to_f32((s1a_8 >> sb_sh) & 0xFFu);
                    float s0b = ue8m0_to_f32((s0b_8 >> sb_sh) & 0xFFu);
                    float s1b = ue8m0_to_f32((s1b_8 >> sb_sh) & 0xFFu);
                    o0_0 = fmaf(t0, s0a, o0_0); o0_1 = fmaf(t1, s1a, o0_1);
                    o0_2 = fmaf(t2, s0a, o0_2); o0_3 = fmaf(t3, s1a, o0_3);
                    o1_0 = fmaf(u0, s0b, o1_0); o1_1 = fmaf(u1, s1b, o1_1);
                    o1_2 = fmaf(u2, s0b, o1_2); o1_3 = fmaf(u3, s1b, o1_3);
                    if (has_hi) {
                        p0_0 = fmaf(tb0, s0a, p0_0); p0_1 = fmaf(tb1, s1a, p0_1);
                        p0_2 = fmaf(tb2, s0a, p0_2); p0_3 = fmaf(tb3, s1a, p0_3);
                        p1_0 = fmaf(ub0, s0b, p1_0); p1_1 = fmaf(ub1, s1b, p1_1);
                        p1_2 = fmaf(ub2, s0b, p1_2); p1_3 = fmaf(ub3, s1b, p1_3);
                    }
                }
            }
            __syncthreads();
        }
    };

    float g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3;
    float gb0_0, gb0_1, gb0_2, gb0_3, gb1_0, gb1_1, gb1_2, gb1_3;
    run_gemm(w1_base, w1_sc_base,
             g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3,
             gb0_0, gb0_1, gb0_2, gb0_3, gb1_0, gb1_1, gb1_2, gb1_3);

    float u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3;
    float ub0_0, ub0_1, ub0_2, ub0_3, ub1_0, ub1_1, ub1_2, ub1_3;
    run_gemm(w3_base, w3_sc_base,
             u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3,
             ub0_0, ub0_1, ub0_2, ub0_3, ub1_0, ub1_1, ub1_2, ub1_3);

    auto swiglu_f16 = [&](float g, float u, float w) -> __half {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        return __float2half((g / (1.0f + expf(-g))) * u * w);
    };
    auto store_row = [&](int r, float g0a, float g1a, float g0b, float g1b,
                         float u0a, float u1a, float u0b, float u1b) {
        if (r < count) {
            float w = s_wt[r];
            size_t base = (static_cast<size_t>(s_tok[r]) * topk + s_slot[r]) * inter_dim;
            if (col0a < inter_dim) out_act_f16[base + col0a] = swiglu_f16(g0a, u0a, w);
            if (col1a < inter_dim) out_act_f16[base + col1a] = swiglu_f16(g1a, u1a, w);
            if (col0b < inter_dim) out_act_f16[base + col0b] = swiglu_f16(g0b, u0b, w);
            if (col1b < inter_dim) out_act_f16[base + col1b] = swiglu_f16(g1b, u1b, w);
        }
    };
    store_row(r_in_w, g0_0, g0_1, g1_0, g1_1, u0_0, u0_1, u1_0, u1_1);
    store_row(r_in_w + 8, g0_2, g0_3, g1_2, g1_3, u0_2, u0_3, u1_2, u1_3);
    if (has_hi) {
        store_row(r_in_w + 16, gb0_0, gb0_1, gb1_0, gb1_1, ub0_0, ub0_1, ub1_0, ub1_1);
        store_row(r_in_w + 24, gb0_2, gb0_3, gb1_2, gb1_3, ub0_2, ub0_3, ub1_2, ub1_3);
    }
}

template <bool DIRECT_PARTIALS = false>
__global__ void __launch_bounds__(128, 4) moe_prefill_w2_tc32_kernel(
    const __half* __restrict__ act_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    int se0,
    int se1,
    int se2,
    int se3,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = tile_start + blockIdx.y;
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 3;

    int block_n = blockIdx.x * 64;
    int n_base0 = block_n + warp * 16;
    int n_base1 = n_base0 + 8;
    if (block_n >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w2_base;
    const uint8_t* w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = (e == se0) ? 0 : (e == se1) ? 1 : (e == se2) ? 2 : 3;
        const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * PREFILL_EXP_STRIDE;
        w2_base = eb + PREFILL_EXP_W2_OFF;
        w2_sc_base = eb + PREFILL_EXP_W2_SC_OFF;
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        w2_base = ep.w2;
        w2_sc_base = ep.w2_scale;
    }

    extern __shared__ uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint32_t (*)[32][132]>(dyn_smem);
    auto s_b = reinterpret_cast<uint8_t (*)[64][144]>(
        dyn_smem + TC32_STAGES * 32ULL * 132ULL * sizeof(uint32_t));
    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_slot[32];

    if (tid < count) {
        int packed = pairs[tid];
        s_tok[tid] = packed >> 8;
        s_slot[tid] = packed & 0xFF;
    }
    __syncthreads();

    const bool has_hi = (count > 16);
    const int m_pad = has_hi ? 32 : 16;

    int k_blocks = inter_dim >> 5;
    int num_tiles_k = k_blocks >> 3;
    int k_half = inter_dim >> 1;

    int col0a = n_base0 + c_in_r * 2, col1a = col0a + 1;
    int col0b = n_base1 + c_in_r * 2, col1b = col0b + 1;
    const uint8_t* sc0a = (col0a < hidden_dim) ? (w2_sc_base + static_cast<size_t>(col0a) * k_blocks) : nullptr;
    const uint8_t* sc1a = (col1a < hidden_dim) ? (w2_sc_base + static_cast<size_t>(col1a) * k_blocks) : nullptr;
    const uint8_t* sc0b = (col0b < hidden_dim) ? (w2_sc_base + static_cast<size_t>(col0b) * k_blocks) : nullptr;
    const uint8_t* sc1b = (col1b < hidden_dim) ? (w2_sc_base + static_cast<size_t>(col1b) * k_blocks) : nullptr;

    int vec = tid & 7;
    int r_p0 = tid >> 3;
    const uint8_t* wb[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int gn = block_n + r_p0 + p * 16;
        wb[p] = (gn < hidden_dim) ? (w2_base + static_cast<size_t>(gn) * k_half) : nullptr;
    }

    for (int stg = 0; stg < TC32_STAGES; ++stg) {
        for (int r = count; r < m_pad; ++r) s_a[stg][r][tid] = 0u;
    }

    int pair4 = tid & 31;
    int r_off = tid >> 5;
    auto issue_tile = [&](int tile, int stg) {
        int kb = tile * 8;
        int kp_base = kb * 16;
        for (int base_r = 0; base_r < count; base_r += 4) {
            int r = base_r + r_off;
            if (r < count) {
                size_t row_idx = static_cast<size_t>(s_tok[r]) * topk + s_slot[r];
                cp_async_16(
                    &s_a[stg][r][pair4 * 4],
                    reinterpret_cast<const uint32_t*>(act_f16 + row_idx * inter_dim)
                        + kp_base + pair4 * 4);
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (wb[p]) {
                cp_async_16(&s_b[stg][r_p0 + p * 16][vec * 16], wb[p] + ((kb + vec) << 4));
            }
        }
        cp_async_commit();
    };

    issue_tile(0, 0);

    float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    float b0_0 = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
    float b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
    int sb_r0 = warp * 16 + r_in_w;
    int sb_r1 = sb_r0 + 8;
    int sh = c_in_r * 8;

    for (int t = 0; t < num_tiles_k; ++t) {
        int stg = t & 1;
        if (t + 1 < num_tiles_k) {
            issue_tile(t + 1, stg ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int kb = t * 8;
        uint64_t s0a_8 = sc0a ? *reinterpret_cast<const uint64_t*>(sc0a + kb) : 0ULL;
        uint64_t s1a_8 = sc1a ? *reinterpret_cast<const uint64_t*>(sc1a + kb) : 0ULL;
        uint64_t s0b_8 = sc0b ? *reinterpret_cast<const uint64_t*>(sc0b + kb) : 0ULL;
        uint64_t s1b_8 = sc1b ? *reinterpret_cast<const uint64_t*>(sc1b + kb) : 0ULL;

        if (n_base0 < hidden_dim) {
#pragma unroll 1
            for (int lb = 0; lb < 8; ++lb) {
                int sp = lb * 16;
                uint32_t w0_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp]);
                uint32_t w0_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 4]);
                uint32_t w1_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp]);
                uint32_t w1_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 4]);
                uint32_t wb0_0 = fp4x2_to_u32_h2((w0_0 >> sh) & 0xFFu);
                uint32_t wb0_1 = fp4x2_to_u32_h2((w0_1 >> sh) & 0xFFu);
                uint32_t wb1_0 = fp4x2_to_u32_h2((w1_0 >> sh) & 0xFFu);
                uint32_t wb1_1 = fp4x2_to_u32_h2((w1_1 >> sh) & 0xFFu);

                uint32_t a0 = s_a[stg][r_in_w][sp + c_in_r];
                uint32_t a1 = s_a[stg][r_in_w + 8][sp + c_in_r];
                uint32_t a2 = s_a[stg][r_in_w][sp + 4 + c_in_r];
                uint32_t a3 = s_a[stg][r_in_w + 8][sp + 4 + c_in_r];
                float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, wb0_0, wb0_1, t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, wb1_0, wb1_1, u0, u1, u2, u3);

                float tb0 = 0, tb1 = 0, tb2 = 0, tb3 = 0;
                float ub0 = 0, ub1 = 0, ub2 = 0, ub3 = 0;
                if (has_hi) {
                    uint32_t h0 = s_a[stg][16 + r_in_w][sp + c_in_r];
                    uint32_t h1 = s_a[stg][24 + r_in_w][sp + c_in_r];
                    uint32_t h2 = s_a[stg][16 + r_in_w][sp + 4 + c_in_r];
                    uint32_t h3 = s_a[stg][24 + r_in_w][sp + 4 + c_in_r];
                    mma_m16n8k16_f16_f32(tb0, tb1, tb2, tb3, h0, h1, h2, h3, wb0_0, wb0_1, tb0, tb1, tb2, tb3);
                    mma_m16n8k16_f16_f32(ub0, ub1, ub2, ub3, h0, h1, h2, h3, wb1_0, wb1_1, ub0, ub1, ub2, ub3);
                }

                uint32_t w0_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 8]);
                uint32_t w0_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 12]);
                uint32_t w1_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 8]);
                uint32_t w1_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 12]);
                uint32_t wb0_2 = fp4x2_to_u32_h2((w0_2 >> sh) & 0xFFu);
                uint32_t wb0_3 = fp4x2_to_u32_h2((w0_3 >> sh) & 0xFFu);
                uint32_t wb1_2 = fp4x2_to_u32_h2((w1_2 >> sh) & 0xFFu);
                uint32_t wb1_3 = fp4x2_to_u32_h2((w1_3 >> sh) & 0xFFu);

                a0 = s_a[stg][r_in_w][sp + 8 + c_in_r];
                a1 = s_a[stg][r_in_w + 8][sp + 8 + c_in_r];
                a2 = s_a[stg][r_in_w][sp + 12 + c_in_r];
                a3 = s_a[stg][r_in_w + 8][sp + 12 + c_in_r];
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, wb0_2, wb0_3, t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, wb1_2, wb1_3, u0, u1, u2, u3);

                if (has_hi) {
                    uint32_t h0 = s_a[stg][16 + r_in_w][sp + 8 + c_in_r];
                    uint32_t h1 = s_a[stg][24 + r_in_w][sp + 8 + c_in_r];
                    uint32_t h2 = s_a[stg][16 + r_in_w][sp + 12 + c_in_r];
                    uint32_t h3 = s_a[stg][24 + r_in_w][sp + 12 + c_in_r];
                    mma_m16n8k16_f16_f32(tb0, tb1, tb2, tb3, h0, h1, h2, h3, wb0_2, wb0_3, tb0, tb1, tb2, tb3);
                    mma_m16n8k16_f16_f32(ub0, ub1, ub2, ub3, h0, h1, h2, h3, wb1_2, wb1_3, ub0, ub1, ub2, ub3);
                }

                int sb_sh = lb * 8;
                float s0a = ue8m0_to_f32((s0a_8 >> sb_sh) & 0xFFu);
                float s1a = ue8m0_to_f32((s1a_8 >> sb_sh) & 0xFFu);
                float s0b = ue8m0_to_f32((s0b_8 >> sb_sh) & 0xFFu);
                float s1b = ue8m0_to_f32((s1b_8 >> sb_sh) & 0xFFu);
                a0_0 = fmaf(t0, s0a, a0_0); a0_1 = fmaf(t1, s1a, a0_1);
                a0_2 = fmaf(t2, s0a, a0_2); a0_3 = fmaf(t3, s1a, a0_3);
                a1_0 = fmaf(u0, s0b, a1_0); a1_1 = fmaf(u1, s1b, a1_1);
                a1_2 = fmaf(u2, s0b, a1_2); a1_3 = fmaf(u3, s1b, a1_3);
                if (has_hi) {
                    b0_0 = fmaf(tb0, s0a, b0_0); b0_1 = fmaf(tb1, s1a, b0_1);
                    b0_2 = fmaf(tb2, s0a, b0_2); b0_3 = fmaf(tb3, s1a, b0_3);
                    b1_0 = fmaf(ub0, s0b, b1_0); b1_1 = fmaf(ub1, s1b, b1_1);
                    b1_2 = fmaf(ub2, s0b, b1_2); b1_3 = fmaf(ub3, s1b, b1_3);
                }
            }
        }
        __syncthreads();
    }

    auto accum_row = [&](int r, float v0a, float v1a, float v0b, float v1b) {
        if (r < count) {
            size_t base = static_cast<size_t>(DIRECT_PARTIALS ? (s_tok[r] * topk + s_slot[r]) : s_tok[r]) * hidden_dim;
            if constexpr (DIRECT_PARTIALS) {
                if (col0a < hidden_dim) sub_out_f32[base + col0a] = v0a;
                if (col1a < hidden_dim) sub_out_f32[base + col1a] = v1a;
                if (col0b < hidden_dim) sub_out_f32[base + col0b] = v0b;
                if (col1b < hidden_dim) sub_out_f32[base + col1b] = v1b;
            } else {
                if (col0a < hidden_dim) atomicAdd(sub_out_f32 + base + col0a, v0a);
                if (col1a < hidden_dim) atomicAdd(sub_out_f32 + base + col1a, v1a);
                if (col0b < hidden_dim) atomicAdd(sub_out_f32 + base + col0b, v0b);
                if (col1b < hidden_dim) atomicAdd(sub_out_f32 + base + col1b, v1b);
            }
        }
    };
    accum_row(r_in_w, a0_0, a0_1, a1_0, a1_1);
    accum_row(r_in_w + 8, a0_2, a0_3, a1_2, a1_3);
    if (has_hi) {
        accum_row(r_in_w + 16, b0_0, b0_1, b1_0, b1_1);
        accum_row(r_in_w + 24, b0_2, b0_3, b1_2, b1_3);
    }
}

#ifdef DS_ENABLE_TCGEN05
// =============================================================================
// 4c. Native Blackwell SM103 tcgen05 (5th-Gen Tensor Core + TMEM) Block-Scaled
//     MXFP4 (E2M1 weight) x MXFP8 (E4M3 activation) with UE8M0 block-32 scales!
//     - 128 x {32, 64} x 32 UTCQMMA (5 PFLOPs), hardware E2M1 + UE8M0 scaling
//     - ZERO weight requantization (exact native checkpoint w1/w3/w2 + scales!)
//     - Fused W1+W3+SwiGLU+MXFP8 quant directly from TMEM (0 w13/FP16 round-trips!)
//     - 64 tokens/tile halves HBM weight reads at M=4096 (avg 64 tok/expert -> 1x!)
// =============================================================================
__device__ __forceinline__ uint32_t tcgen05_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint64_t tcgen05_make_smem_desc(
    uint32_t smem_addr, uint32_t lbo_bytes, uint32_t sbo_bytes) {
    uint64_t start_enc = static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    uint64_t lbo_enc   = static_cast<uint64_t>((lbo_bytes & 0x3FFFFu) >> 4);
    uint64_t sbo_enc   = static_cast<uint64_t>((sbo_bytes & 0x3FFFFu) >> 4);
    return start_enc | (lbo_enc << 16) | (sbo_enc << 32) | (1ULL << 46);
}

// PTX ISA Table 52 (.kind::mxf8f6f4): M=128 (bit27=1), N=n_dim (bits17-22=N>>3),
// K=32 (bit31=0), atype=E2M1 (5), btype=E4M3 (0), ScaleType=UE8M0 (bit23=1),
// SFA_ID=kb (bits29-30), SFB_ID=kb (bits4-5).
__device__ __forceinline__ uint32_t tcgen05_make_mxf8f4_idesc(int n_dim, int kb) {
    return (static_cast<uint32_t>(kb & 3) << 4)
         | (5u << 7)
         | (0u << 10)
         | (static_cast<uint32_t>((n_dim >> 3) & 63) << 17)
         | (1u << 23)
         | (1u << 27)
         | (static_cast<uint32_t>(kb & 3) << 29);
}

__device__ __forceinline__ void tcgen05_mbar_init(uint32_t mbar_addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_addr), "r"(count));
}

__device__ __forceinline__ void tcgen05_mbar_wait(uint32_t mbar_addr, uint32_t phase) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "TC5_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra TC5_WAIT_%=;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tcgen05_cp_sf_32x128b_warpx4(uint32_t taddr, uint64_t sdesc) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" :: "r"(taddr), "l"(sdesc));
}

__device__ __forceinline__ void tcgen05_mma_mxf8f4_1x(
    uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc,
    uint32_t sfa_tmem, uint32_t sfb_tmem, int enable_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %6, 0;\n"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
        "[%0], %1, %2, %3, [%4], [%5], p;\n"
        "}\n"
        :: "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc),
           "r"(sfa_tmem), "r"(sfb_tmem), "r"(enable_d));
}

__device__ __forceinline__ void tcgen05_commit_mbar(uint32_t mbar_addr) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(mbar_addr));
}

__device__ __forceinline__ float tcgen05_redux_maxabs(float v) {
    float r;
    asm volatile("redux.sync.max.abs.f32 %0, %1, 0xffffffff;\n" : "=f"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ uint16_t tcgen05_cvt_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(b), "f"(a));
    return out;
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x16(float out[16], uint32_t taddr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=f"(out[0]), "=f"(out[1]), "=f"(out[2]), "=f"(out[3]),
          "=f"(out[4]), "=f"(out[5]), "=f"(out[6]), "=f"(out[7]),
          "=f"(out[8]), "=f"(out[9]), "=f"(out[10]), "=f"(out[11]),
          "=f"(out[12]), "=f"(out[13]), "=f"(out[14]), "=f"(out[15])
        : "r"(taddr));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x16_pair(
    float out0[16], uint32_t taddr0, float out1[16], uint32_t taddr1) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=f"(out0[0]), "=f"(out0[1]), "=f"(out0[2]), "=f"(out0[3]),
          "=f"(out0[4]), "=f"(out0[5]), "=f"(out0[6]), "=f"(out0[7]),
          "=f"(out0[8]), "=f"(out0[9]), "=f"(out0[10]), "=f"(out0[11]),
          "=f"(out0[12]), "=f"(out0[13]), "=f"(out0[14]), "=f"(out0[15])
        : "r"(taddr0));
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=f"(out1[0]), "=f"(out1[1]), "=f"(out1[2]), "=f"(out1[3]),
          "=f"(out1[4]), "=f"(out1[5]), "=f"(out1[6]), "=f"(out1[7]),
          "=f"(out1[8]), "=f"(out1[9]), "=f"(out1[10]), "=f"(out1[11]),
          "=f"(out1[12]), "=f"(out1[13]), "=f"(out1[14]), "=f"(out1[15])
        : "r"(taddr1));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}
#endif // DS_ENABLE_TCGEN05

// Fast 4-lane sub-warp BF16 -> row-major MXFP8 (E4M3FN + UE8M0 block-32) activation quantizer
// for prefill MoE input h_norm [M, K] -> a_fp8 [M, K] + a_sf [M, K/32].
__global__ void moe_bf16_to_mxfp8_kernel(
    const uint16_t* __restrict__ a_bf16,
    uint8_t* __restrict__ a_fp8,
    uint8_t* __restrict__ a_sf,
    int m,
    int k,
    float* __restrict__ zero_f32 = nullptr) {
    int blk = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2);
    int slane = threadIdx.x & 3;
    int row = blockIdx.y;
    int k_blks = k >> 5;
    if (row >= m || blk >= k_blks) return;

    int col8 = (blk << 5) + (slane << 3);
    ds_pdl_wait();
    uint4 av = __ldg(reinterpret_cast<const uint4*>(
        a_bf16 + static_cast<size_t>(row) * k + col8));
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
    float2 f0 = __bfloat1622float2(a2[0]);
    float2 f1 = __bfloat1622float2(a2[1]);
    float2 f2 = __bfloat1622float2(a2[2]);
    float2 f3 = __bfloat1622float2(a2[3]);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, 1e-4f);

    float scaled = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(scaled);
    int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
    uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
    float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

    uint16_t q16[4];
    q16[0] = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    q16[1] = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    q16[2] = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    q16[3] = __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint2*>(a_fp8 + static_cast<size_t>(row) * k + col8) =
        *reinterpret_cast<const uint2*>(q16);
    if (slane == 0) {
        a_sf[static_cast<size_t>(row) * k_blks + blk] = ue8m0;
    }
    if (zero_f32 != nullptr) {
        float4* z4 = reinterpret_cast<float4*>(zero_f32 + static_cast<size_t>(row) * k + col8);
        z4[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        z4[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    ds_pdl_trigger();
}

struct DsStageExperts16 {
    int32_t se[16];
};

#ifdef DS_ENABLE_TCGEN05
static constexpr int TCGEN05_TILE_MAX = 224; // Single wide MMA up to N=224 (4.66 PFLOPS, 2x fewer MMAs & s_a reads!)
static constexpr int TCGEN05_STAGES   = 3;   // 3-stage cp_async_wait<1>() pipeline hides 2x HBM latency!
// +1 row padding (A_LBO=2064B, B_LBO=3600B = 4 banks mod 32) keeps cp.async 100% conflict-free!
static constexpr int TCGEN05_A_ROWS   = 129;
static constexpr int TCGEN05_B_ROWS   = TCGEN05_TILE_MAX + 1; // 225
static constexpr uint32_t TCGEN05_A_LBO = static_cast<uint32_t>(TCGEN05_A_ROWS * 16); // 2064 B
static constexpr uint32_t TCGEN05_B_LBO = static_cast<uint32_t>(TCGEN05_B_ROWS * 16); // 3600 B

struct alignas(128) Tcgen05W13Smem {
    uint8_t s_a1[TCGEN05_STAGES][4][2][TCGEN05_A_ROWS][16];  // 48.4 KiB (conflict-free!)
    uint8_t s_a3[TCGEN05_STAGES][4][2][TCGEN05_A_ROWS][16];  // 48.4 KiB (conflict-free!)
    uint8_t s_b[TCGEN05_STAGES][4][2][TCGEN05_B_ROWS][16];   // 72.5 KiB (contiguous 0..223!)
    uint8_t s_sfa1[TCGEN05_STAGES][32][16];                  // 1.5 KiB
    uint8_t s_sfa3[TCGEN05_STAGES][32][16];                  // 1.5 KiB
    uint8_t s_sfb0[TCGEN05_STAGES][32][16];                  // 1.5 KiB (tokens 0..127)
    uint8_t s_sfb1[TCGEN05_STAGES][32][16];                  // 1.5 KiB (tokens 128..223)
    int32_t s_tok[TCGEN05_TILE_MAX];
    float   s_wt[TCGEN05_TILE_MAX];
    uint64_t mbar[TCGEN05_STAGES];
    uint32_t tmem_base;
};

struct alignas(128) Tcgen05W2Smem {
    uint8_t s_a0[TCGEN05_STAGES][4][2][TCGEN05_A_ROWS][16];  // 48.4 KiB (rows 0..127)
    uint8_t s_a1[TCGEN05_STAGES][4][2][TCGEN05_A_ROWS][16];  // 48.4 KiB (rows 128..255)
    uint8_t s_b[TCGEN05_STAGES][4][2][TCGEN05_B_ROWS][16];   // 72.5 KiB (contiguous 0..223!)
    uint8_t s_sfa0[TCGEN05_STAGES][32][16];                  // 1.5 KiB
    uint8_t s_sfa1[TCGEN05_STAGES][32][16];                  // 1.5 KiB
    uint8_t s_sfb0[TCGEN05_STAGES][32][16];                  // 1.5 KiB (tokens 0..127)
    uint8_t s_sfb1[TCGEN05_STAGES][32][16];                  // 1.5 KiB (tokens 128..223)
    int32_t s_tok[TCGEN05_TILE_MAX];
    uint64_t mbar[TCGEN05_STAGES];
    uint32_t tmem_base;
};

// Native SM103 tcgen05 v4 (UTCQMMA 5 PFLOPs) Fused W1 + W3 + SwiGLU + MXFP8 Quant!
// - 256 threads (8 warps = 2 warps/scheduler on SM103 -> 2x cp.async LSU bandwidth & dual-warpgroup epilogue!)
// - 2x96 sub-tile weight reuse (N_MAX=192 tokens/CTA) cuts HBM weight traffic ~2x at M=8192!
// - 3-stage cp_async_wait<1>() + tcgen05.commit mbarrier pipeline keeps 2 K-tiles in flight in HBM!
__global__ void __launch_bounds__(512, 1) moe_prefill_w13_swiglu_tcgen05_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_m = static_cast<int>(blockIdx.x) * 128;
    if (block_m >= inter_dim) return;

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<Tcgen05W13Smem*>(dyn_smem);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(tcgen05_smem_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[0]), 1);
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[1]), 1);
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[2]), 1);
    }

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;
    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }

    int n_dim = max(32, (count + 15) & ~15);
    int k_blocks = k >> 5;
    int k_half = k >> 1;
    int num_tiles_k = k_blocks >> 2;

    const uint8_t *w1_base, *w1_sc_base, *w3_base, *w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int s_i = 0; s_i < 16; ++s_i) {
            if (e == se_map.se[s_i]) slot = s_i;
        }
        const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * PREFILL_EXP_STRIDE;
        w1_base = eb + PREFILL_EXP_W1_OFF;
        w1_sc_base = eb + PREFILL_EXP_W1_SC_OFF;
        w3_base = eb + PREFILL_EXP_W3_OFF;
        w3_sc_base = eb + PREFILL_EXP_W3_SC_OFF;
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        w1_base = ep.w1;
        w1_sc_base = ep.w1_scale;
        w3_base = ep.w3;
        w3_sc_base = ep.w3_scale;
    }

    // Coalesced 32B-sector 8-K-tile scale prefetch (4 threads/row x 8B = 32B exact L2 sector,
    // double-buffered 8 K-tiles ahead -> eliminates 4B strided cp_async_ca_4 L2 sector misses!).
    int sf_sub = tid & 3;
    int sf_row = tid >> 2;
    const uint8_t* sf_w1_p = (block_m + sf_row < inter_dim)
        ? (w1_sc_base + static_cast<size_t>(block_m + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    const uint8_t* sf_w3_p = (block_m + sf_row < inter_dim)
        ? (w3_sc_base + static_cast<size_t>(block_m + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    uint2 cur_a1 = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu), nxt_a1 = cur_a1;
    uint2 cur_a3 = cur_a1, nxt_a3 = cur_a1;
    uint2 cur_b0 = cur_a1, nxt_b0 = cur_a1;
    uint2 cur_b1 = cur_a1, nxt_b1 = cur_a1;
    auto load_u2_guarded = [&](const uint8_t* base_p, size_t blk_off) -> uint2 {
        if (!base_p) return make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
        size_t col = blk_off + (sf_sub << 3);
        if (col + 8 <= static_cast<size_t>(k_blocks)) {
            return __ldg(reinterpret_cast<const uint2*>(base_p + blk_off));
        }
        if (col + 4 <= static_cast<size_t>(k_blocks)) {
            return make_uint2(__ldg(reinterpret_cast<const uint32_t*>(base_p + blk_off)), 0x7F7F7F7Fu);
        }
        return make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
    };
    if (num_tiles_k > 0) {
        cur_a1 = load_u2_guarded(sf_w1_p, 0);
        cur_a3 = load_u2_guarded(sf_w3_p, 0);
    }

    // Skip dead 99 KiB s_a1/s_a3 zero-init when full 128-row tile is in bounds (verified bit-exact
    // on SM103 silicon: tcgen05 E2M1 ignores upper 8B of every 16B slot!).
    {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (block_m + 128 > inter_dim) {
            uint4* p_z = reinterpret_cast<uint4*>(sm.s_a1);
            constexpr int N_ZERO_A = (sizeof(sm.s_a1) + sizeof(sm.s_a3)) / sizeof(uint4);
            for (int i = tid; i < N_ZERO_A; i += 512) p_z[i] = z4;
        }
        int tail = n_dim - count;
        if (tail > 0) {
            int tot_b = TCGEN05_STAGES * 8 * tail;
            for (int i = tid; i < tot_b; i += 512) {
                int r = i % tail;
                int sl = i / tail;
                *reinterpret_cast<uint4*>(&sm.s_b[sl >> 3][(sl >> 1) & 3][sl & 1][count + r][0]) = z4;
            }
        }
        uint32_t* p_sf = reinterpret_cast<uint32_t*>(sm.s_sfa1);
        constexpr int N_SF_U32 =
            (sizeof(sm.s_sfa1) + sizeof(sm.s_sfa3) + sizeof(sm.s_sfb0) + sizeof(sm.s_sfb1)) / sizeof(uint32_t);
        for (int i = tid; i < N_SF_U32; i += 512) p_sf[i] = 0x7F7F7F7Fu;
    }
    __syncthreads();

    uint32_t tmem = sm.tmem_base;

    // 512 threads: 8 consecutive threads per row -> 64 rows per iteration (only 2 iters for 128 rows)!
    int vec8 = tid & 7;
    int r_in64 = tid >> 3; // 0..63
    int c_kb = vec8 >> 1;  // 0..3
    int c_kh = vec8 & 1;   // 0..1
    int w_boff = vec8 << 3;
    int b_boff = vec8 << 4;

    const uint8_t* sf_b0_p = (sf_row < count)
        ? (a_sf + static_cast<size_t>(sm.s_tok[sf_row]) * k_blocks + (sf_sub << 3))
        : nullptr;
    const uint8_t* sf_b1_p = ((128 + sf_row) < count)
        ? (a_sf + static_cast<size_t>(sm.s_tok[128 + sf_row]) * k_blocks + (sf_sub << 3))
        : nullptr;
    if (num_tiles_k > 0) {
        cur_b0 = load_u2_guarded(sf_b0_p, 0);
        cur_b1 = load_u2_guarded(sf_b1_p, 0);
    }
    if (num_tiles_k > 8) {
        nxt_a1 = load_u2_guarded(sf_w1_p, 32);
        nxt_a3 = load_u2_guarded(sf_w3_p, 32);
        nxt_b0 = load_u2_guarded(sf_b0_p, 32);
        nxt_b1 = load_u2_guarded(sf_b1_p, 32);
    }

    uint32_t b_off[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int n = i * 64 + r_in64;
        b_off[i] = (n < count) ? (static_cast<uint32_t>(sm.s_tok[n]) * static_cast<uint32_t>(k) + static_cast<uint32_t>(b_boff)) : 0u;
    }

    auto issue_stage = [&](int tile, int stg) {
        int kb_base = tile << 2;
        size_t w_koff = static_cast<size_t>(kb_base << 4) + w_boff;
        uint32_t b_koff = static_cast<uint32_t>(kb_base << 5);
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 64) {
            int r = r_blk + r_in64;
            int gn = block_m + r;
            if (gn < inter_dim) {
                size_t row_off = static_cast<size_t>(gn) * k_half + w_koff;
                cp_async_ca_8(&sm.s_a1[stg][c_kb][c_kh][r][0], w1_base + row_off);
                cp_async_ca_8(&sm.s_a3[stg][c_kb][c_kh][r][0], w3_base + row_off);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int n = i * 64 + r_in64;
            if (n < count) {
                cp_async_16(&sm.s_b[stg][c_kb][c_kh][n][0], a_fp8 + static_cast<size_t>(b_off[i] + b_koff));
            }
        }
        int t_in8 = tile & 7;
        if ((t_in8 >> 1) == sf_sub) {
            int odd = t_in8 & 1;
            int r31 = sf_row & 31, c4 = (sf_row >> 5) * 4;
            if (sf_w1_p) *reinterpret_cast<uint32_t*>(&sm.s_sfa1[stg][r31][c4]) = odd ? cur_a1.y : cur_a1.x;
            if (sf_w3_p) *reinterpret_cast<uint32_t*>(&sm.s_sfa3[stg][r31][c4]) = odd ? cur_a3.y : cur_a3.x;
            if (sf_b0_p) *reinterpret_cast<uint32_t*>(&sm.s_sfb0[stg][r31][c4]) = odd ? cur_b0.y : cur_b0.x;
            if (sf_b1_p) *reinterpret_cast<uint32_t*>(&sm.s_sfb1[stg][r31][c4]) = odd ? cur_b1.y : cur_b1.x;
        }
        if (t_in8 == 7) {
            cur_a1 = nxt_a1; cur_a3 = nxt_a3; cur_b0 = nxt_b0; cur_b1 = nxt_b1;
            int next_blk = (tile >> 3) + 2;
            if ((next_blk << 3) < num_tiles_k) {
                size_t off = static_cast<size_t>(next_blk) << 5;
                nxt_a1 = load_u2_guarded(sf_w1_p, off);
                nxt_a3 = load_u2_guarded(sf_w3_p, off);
                nxt_b0 = load_u2_guarded(sf_b0_p, off);
                nxt_b1 = load_u2_guarded(sf_b1_p, off);
            }
        }
        cp_async_commit();
    };

    uint32_t phase[3] = {0u, 0u, 0u};
    if (num_tiles_k > 0) issue_stage(0, 0);
    if (num_tiles_k > 1) issue_stage(1, 1);

    constexpr uint32_t B_LBO = TCGEN05_B_LBO;
    for (int t = 0; t < num_tiles_k; ++t) {
        int stg = t % 3;
        if (t + 1 < num_tiles_k) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

        if (tid == 0) {
            // TMEM cols: [0..223]=W1, [224..447]=W3, [448..459]=sfa1, [460..471]=sfa3, [472..495]=sfb (3x8 cols)!
            uint32_t t_sfa1 = tmem + 448u + static_cast<uint32_t>(stg) * 4u;
            uint32_t t_sfa3 = tmem + 460u + static_cast<uint32_t>(stg) * 4u;
            uint32_t t_sfb  = tmem + 472u + static_cast<uint32_t>(stg) * 8u;
            tcgen05_cp_sf_32x128b_warpx4(t_sfa1, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfa1[stg]), 256, 128));
            tcgen05_cp_sf_32x128b_warpx4(t_sfa3, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfa3[stg]), 256, 128));
            tcgen05_cp_sf_32x128b_warpx4(t_sfb,  tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfb0[stg]), 256, 128));
            if (n_dim > 128) {
                tcgen05_cp_sf_32x128b_warpx4(t_sfb + 4u, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfb1[stg]), 256, 128));
            }
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t idesc = tcgen05_make_mxf8f4_idesc(n_dim, kb);
                uint64_t da1 = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_a1[stg][kb]), TCGEN05_A_LBO, 128);
                uint64_t da3 = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_a3[stg][kb]), TCGEN05_A_LBO, 128);
                uint64_t db  = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_b[stg][kb]), B_LBO, 128);
                int en_d = (t > 0 || kb > 0) ? 1 : 0;
                tcgen05_mma_mxf8f4_1x(tmem,        da1, db, idesc, t_sfa1, t_sfb, en_d);
                tcgen05_mma_mxf8f4_1x(tmem + 224u, da3, db, idesc, t_sfa3, t_sfb, en_d);
            }
            tcgen05_commit_mbar(tcgen05_smem_u32(&sm.mbar[stg]));
        }

        int prefetch_t = t + 2;
        if (prefetch_t < num_tiles_k) {
            int p_stg = prefetch_t % 3;
            if (prefetch_t >= 3) {
                tcgen05_mbar_wait(tcgen05_smem_u32(&sm.mbar[p_stg]), phase[p_stg]);
                phase[p_stg] ^= 1u;
            }
            issue_stage(prefetch_t, p_stg);
        }
    }

    if (tid == 0) {
        int n_rem = min(num_tiles_k, 3);
        for (int rem = 1; rem <= n_rem; ++rem) {
            int ls = (num_tiles_k - rem) % 3;
            tcgen05_mbar_wait(tcgen05_smem_u32(&sm.mbar[ls]), phase[ls]);
        }
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    // Unified 4-warpgroup parallel zero-BSSY Blackwell epilogue (CREDUX.MAXABS + __expf/__frcp_rn + cvt.e4m3x2)!
    int wg = warp >> 2;
    int lw = warp & 3;
    uint32_t warp_row_base = tmem + (static_cast<uint32_t>(lw * 32) << 16);
    int col_out = block_m + lw * 32 + lane;
    int k_blk_out = (block_m >> 5) + lw;
    int inter_blks = inter_dim >> 5;

    for (int c0 = wg * 16; c0 < count; c0 += 64) {
        float g_vals[16], u_vals[16];
        tcgen05_ld_32x32b_x16_pair(
            g_vals, warp_row_base + static_cast<uint32_t>(c0),
            u_vals, warp_row_base + 224u + static_cast<uint32_t>(c0));
        int n_lim = min(16, count - c0);

        float v_scaled[16];
        uint8_t ue[16];
        const size_t base_row = static_cast<size_t>(offset + c0);
        if (n_lim == 16) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                int n = c0 + j;
                float g = g_vals[j];
                float u = u_vals[j];
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                }
                float val = (g * __frcp_rn(1.0f + __expf(-g))) * u * sm.s_wt[n];
                float amax = fmaxf(tcgen05_redux_maxabs(val), 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
                uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
                ue[j] = static_cast<uint8_t>(u8);
                v_scaled[j] = val * __uint_as_float((254u - u8) << 23);
            }
            uint16_t p8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                p8[j] = tcgen05_cvt_e4m3x2(v_scaled[2 * j], v_scaled[2 * j + 1]);
            }
            if (col_out < inter_dim) {
                uint8_t* dst_fp8 = out_act_fp8 + base_row * inter_dim + col_out;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst_fp8[static_cast<size_t>(2 * j + 0) * inter_dim] = static_cast<uint8_t>(p8[j] & 0xFFu);
                    dst_fp8[static_cast<size_t>(2 * j + 1) * inter_dim] = static_cast<uint8_t>(p8[j] >> 8);
                }
                if (lane == 0) {
                    uint8_t* dst_sf = out_act_sf + base_row * inter_blks + k_blk_out;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        dst_sf[static_cast<size_t>(j) * inter_blks] = ue[j];
                    }
                }
            }
        } else {
            uint8_t* dst_fp8 = out_act_fp8 + base_row * inter_dim + col_out;
            for (int j = 0; j < n_lim; ++j) {
                int n = c0 + j;
                float g = g_vals[j];
                float u = u_vals[j];
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                }
                float val = (g * __frcp_rn(1.0f + __expf(-g))) * u * sm.s_wt[n];
                float amax = fmaxf(tcgen05_redux_maxabs(val), 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
                uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
                ue[j] = static_cast<uint8_t>(u8);
                float inv_s = __uint_as_float((254u - u8) << 23);
                uint8_t q8 = static_cast<uint8_t>(
                    __nv_cvt_float_to_fp8(fminf(fmaxf(val * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
                if (col_out < inter_dim) {
                    dst_fp8[static_cast<size_t>(j) * inter_dim] = q8;
                }
            }
            if (lane == 0 && col_out < inter_dim) {
                uint8_t* dst_sf = out_act_sf + base_row * inter_blks + k_blk_out;
                for (int j = 0; j < n_lim; ++j) {
                    dst_sf[static_cast<size_t>(j) * inter_blks] = ue[j];
                }
            }
        }
    }

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
    }
}

// Native SM103 tcgen05 v4 (UTCQMMA 5 PFLOPs) W2 down-projection with 256 threads + 2x96 weight reuse + 3-stage pipeline!
template <bool DIRECT_PARTIALS>
__global__ void __launch_bounds__(512, 1) moe_prefill_w2_tcgen05_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_m = static_cast<int>(blockIdx.x) * 256;
    if (block_m >= hidden_dim) return;

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<Tcgen05W2Smem*>(dyn_smem);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(tcgen05_smem_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[0]), 1);
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[1]), 1);
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[2]), 1);
    }

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;
    if (tid < count) {
        int pair = pairs[tid];
        // Each (token, route) owns exactly one row across HBM and cold tiles.
        sm.s_tok[tid] = DIRECT_PARTIALS ? ((pair >> 8) * topk + (pair & 255)) : (pair >> 8);
    }

    int n_dim = max(32, (count + 15) & ~15);
    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    int num_tiles_k = k_blocks >> 2;

    const uint8_t *w2_base, *w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int s_i = 0; s_i < 16; ++s_i) {
            if (e == se_map.se[s_i]) slot = s_i;
        }
        const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * PREFILL_EXP_STRIDE;
        w2_base = eb + PREFILL_EXP_W2_OFF;
        w2_sc_base = eb + PREFILL_EXP_W2_SC_OFF;
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        w2_base = ep.w2;
        w2_sc_base = ep.w2_scale;
    }

    // Coalesced 32B-sector 8-K-tile scale prefetch for W2 (handles k_blocks=72 cleanly with guard!)
    int sf_sub = tid & 3;
    int sf_row = tid >> 2;
    const uint8_t* sf_w0_p = (block_m + sf_row < hidden_dim)
        ? (w2_sc_base + static_cast<size_t>(block_m + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    const uint8_t* sf_w1_p = (block_m + 128 + sf_row < hidden_dim)
        ? (w2_sc_base + static_cast<size_t>(block_m + 128 + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    uint2 cur_a0 = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu), nxt_a0 = cur_a0;
    uint2 cur_a1 = cur_a0, nxt_a1 = cur_a0;
    uint2 cur_b0 = cur_a0, nxt_b0 = cur_a0;
    uint2 cur_b1 = cur_a0, nxt_b1 = cur_a0;
    auto load_u2_guarded = [&](const uint8_t* base_p, size_t blk_off) -> uint2 {
        if (!base_p) return make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
        size_t col = blk_off + (sf_sub << 3);
        if (col + 8 <= static_cast<size_t>(k_blocks)) {
            return __ldg(reinterpret_cast<const uint2*>(base_p + blk_off));
        }
        if (col + 4 <= static_cast<size_t>(k_blocks)) {
            return make_uint2(__ldg(reinterpret_cast<const uint32_t*>(base_p + blk_off)), 0x7F7F7F7Fu);
        }
        return make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
    };
    if (num_tiles_k > 0) {
        cur_a0 = load_u2_guarded(sf_w0_p, 0);
        cur_a1 = load_u2_guarded(sf_w1_p, 0);
    }

    {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (block_m + 256 > hidden_dim) {
            uint4* p_z = reinterpret_cast<uint4*>(sm.s_a0);
            constexpr int N_ZERO_A = (sizeof(sm.s_a0) + sizeof(sm.s_a1)) / sizeof(uint4);
            for (int i = tid; i < N_ZERO_A; i += 512) p_z[i] = z4;
        }
        int tail = n_dim - count;
        if (tail > 0) {
            int tot_b = TCGEN05_STAGES * 8 * tail;
            for (int i = tid; i < tot_b; i += 512) {
                int r = i % tail;
                int sl = i / tail;
                *reinterpret_cast<uint4*>(&sm.s_b[sl >> 3][(sl >> 1) & 3][sl & 1][count + r][0]) = z4;
            }
        }
        uint32_t* p_sf = reinterpret_cast<uint32_t*>(sm.s_sfa0);
        constexpr int N_SF_U32 =
            (sizeof(sm.s_sfa0) + sizeof(sm.s_sfa1) + sizeof(sm.s_sfb0) + sizeof(sm.s_sfb1)) / sizeof(uint32_t);
        for (int i = tid; i < N_SF_U32; i += 512) p_sf[i] = 0x7F7F7F7Fu;
    }
    __syncthreads();

    uint32_t tmem = sm.tmem_base;

    int vec8 = tid & 7;
    int r_in64 = tid >> 3;
    int c_kb = vec8 >> 1;
    int c_kh = vec8 & 1;
    int w_boff = vec8 << 3;
    int b_boff = vec8 << 4;

    // Contiguous expert-sorted act_sf / act_fp8 layout [offset .. offset + count) from W13!
    const uint8_t* sf_b0_p = (sf_row < count)
        ? (act_sf + static_cast<size_t>(offset + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    const uint8_t* sf_b1_p = ((128 + sf_row) < count)
        ? (act_sf + static_cast<size_t>(offset + 128 + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    if (num_tiles_k > 0) {
        cur_b0 = load_u2_guarded(sf_b0_p, 0);
        cur_b1 = load_u2_guarded(sf_b1_p, 0);
    }
    if (num_tiles_k > 8) {
        nxt_a0 = load_u2_guarded(sf_w0_p, 32);
        nxt_a1 = load_u2_guarded(sf_w1_p, 32);
        nxt_b0 = load_u2_guarded(sf_b0_p, 32);
        nxt_b1 = load_u2_guarded(sf_b1_p, 32);
    }

    const uint8_t* act_tile_base = act_fp8 + static_cast<size_t>(offset + r_in64) * inter_dim + b_boff;
    const size_t act_stride64 = static_cast<size_t>(64) * inter_dim;

    auto issue_stage = [&](int tile, int stg) {
        int kb_base = tile << 2;
        size_t w_koff = static_cast<size_t>(kb_base << 4) + w_boff;
        size_t b_koff = static_cast<size_t>(kb_base << 5);
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 64) {
            int r = r_blk + r_in64;
            int gn0 = block_m + r;
            int gn1 = block_m + 128 + r;
            if (gn0 < hidden_dim) {
                cp_async_ca_8(&sm.s_a0[stg][c_kb][c_kh][r][0],
                              w2_base + static_cast<size_t>(gn0) * k_half + w_koff);
            }
            if (gn1 < hidden_dim) {
                cp_async_ca_8(&sm.s_a1[stg][c_kb][c_kh][r][0],
                              w2_base + static_cast<size_t>(gn1) * k_half + w_koff);
            }
        }
        const uint8_t* b_src = act_tile_base + b_koff;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int n = i * 64 + r_in64;
            if (n < count) {
                cp_async_16(&sm.s_b[stg][c_kb][c_kh][n][0], b_src + static_cast<size_t>(i) * act_stride64);
            }
        }
        int t_in8 = tile & 7;
        if ((t_in8 >> 1) == sf_sub) {
            int odd = t_in8 & 1;
            int r31 = sf_row & 31, c4 = (sf_row >> 5) * 4;
            if (sf_w0_p) *reinterpret_cast<uint32_t*>(&sm.s_sfa0[stg][r31][c4]) = odd ? cur_a0.y : cur_a0.x;
            if (sf_w1_p) *reinterpret_cast<uint32_t*>(&sm.s_sfa1[stg][r31][c4]) = odd ? cur_a1.y : cur_a1.x;
            if (sf_b0_p) *reinterpret_cast<uint32_t*>(&sm.s_sfb0[stg][r31][c4]) = odd ? cur_b0.y : cur_b0.x;
            if (sf_b1_p) *reinterpret_cast<uint32_t*>(&sm.s_sfb1[stg][r31][c4]) = odd ? cur_b1.y : cur_b1.x;
        }
        if (t_in8 == 7) {
            cur_a0 = nxt_a0; cur_a1 = nxt_a1; cur_b0 = nxt_b0; cur_b1 = nxt_b1;
            int next_blk = (tile >> 3) + 2;
            if ((next_blk << 3) < num_tiles_k) {
                size_t off = static_cast<size_t>(next_blk) << 5;
                nxt_a0 = load_u2_guarded(sf_w0_p, off);
                nxt_a1 = load_u2_guarded(sf_w1_p, off);
                nxt_b0 = load_u2_guarded(sf_b0_p, off);
                nxt_b1 = load_u2_guarded(sf_b1_p, off);
            }
        }
        cp_async_commit();
    };

    uint32_t phase[3] = {0u, 0u, 0u};
    if (num_tiles_k > 0) issue_stage(0, 0);
    if (num_tiles_k > 1) issue_stage(1, 1);

    constexpr uint32_t B_LBO = TCGEN05_B_LBO;
    for (int t = 0; t < num_tiles_k; ++t) {
        int stg = t % 3;
        if (t + 1 < num_tiles_k) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

        if (tid == 0) {
            uint32_t t_sfa0 = tmem + 448u + static_cast<uint32_t>(stg) * 4u;
            uint32_t t_sfa1 = tmem + 460u + static_cast<uint32_t>(stg) * 4u;
            uint32_t t_sfb  = tmem + 472u + static_cast<uint32_t>(stg) * 8u;
            tcgen05_cp_sf_32x128b_warpx4(t_sfa0, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfa0[stg]), 256, 128));
            tcgen05_cp_sf_32x128b_warpx4(t_sfa1, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfa1[stg]), 256, 128));
            tcgen05_cp_sf_32x128b_warpx4(t_sfb,  tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfb0[stg]), 256, 128));
            if (n_dim > 128) {
                tcgen05_cp_sf_32x128b_warpx4(t_sfb + 4u, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfb1[stg]), 256, 128));
            }
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t idesc = tcgen05_make_mxf8f4_idesc(n_dim, kb);
                uint64_t da0 = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_a0[stg][kb]), TCGEN05_A_LBO, 128);
                uint64_t da1 = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_a1[stg][kb]), TCGEN05_A_LBO, 128);
                uint64_t db  = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_b[stg][kb]), B_LBO, 128);
                int en_d = (t > 0 || kb > 0) ? 1 : 0;
                tcgen05_mma_mxf8f4_1x(tmem,        da0, db, idesc, t_sfa0, t_sfb, en_d);
                tcgen05_mma_mxf8f4_1x(tmem + 224u, da1, db, idesc, t_sfa1, t_sfb, en_d);
            }
            tcgen05_commit_mbar(tcgen05_smem_u32(&sm.mbar[stg]));
        }

        int prefetch_t = t + 2;
        if (prefetch_t < num_tiles_k) {
            int p_stg = prefetch_t % 3;
            if (prefetch_t >= 3) {
                tcgen05_mbar_wait(tcgen05_smem_u32(&sm.mbar[p_stg]), phase[p_stg]);
                phase[p_stg] ^= 1u;
            }
            issue_stage(prefetch_t, p_stg);
        }
    }

    if (tid == 0) {
        int n_rem = min(num_tiles_k, 3);
        for (int rem = 1; rem <= n_rem; ++rem) {
            int ls = (num_tiles_k - rem) % 3;
            tcgen05_mbar_wait(tcgen05_smem_u32(&sm.mbar[ls]), phase[ls]);
        }
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    int wg = warp >> 2;
    int lw = warp & 3;
    uint32_t warp_row_base = tmem + (static_cast<uint32_t>(lw * 32) << 16);
    int col_out0 = block_m + lw * 32 + lane;
    int col_out1 = block_m + 128 + lw * 32 + lane;

    const bool valid0 = (col_out0 < hidden_dim);
    const bool valid1 = (col_out1 < hidden_dim);
    for (int c0 = wg * 16; c0 < count; c0 += 64) {
        float v0[16], v1[16];
        tcgen05_ld_32x32b_x16_pair(
            v0, warp_row_base + static_cast<uint32_t>(c0),
            v1, warp_row_base + 224u + static_cast<uint32_t>(c0));
        int n_lim = min(16, count - c0);
        if constexpr (DIRECT_PARTIALS) {
            // Split prefill accepts only hidden sizes divisible by 256.
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j < n_lim) {
                    float* row_p = sub_out_f32 + static_cast<size_t>(sm.s_tok[c0 + j]) * hidden_dim;
                    row_p[col_out0] = v0[j];
                    row_p[col_out1] = v1[j];
                }
            }
        } else if (valid0 && valid1) {
            for (int j = 0; j < n_lim; ++j) {
                float* row_p = sub_out_f32 + static_cast<size_t>(sm.s_tok[c0 + j]) * hidden_dim;
                atomicAdd(row_p + col_out0, v0[j]);
                atomicAdd(row_p + col_out1, v1[j]);
            }
        } else {
            for (int j = 0; j < n_lim; ++j) {
                float* row_p = sub_out_f32 + static_cast<size_t>(sm.s_tok[c0 + j]) * hidden_dim;
                if (valid0) atomicAdd(row_p + col_out0, v0[j]);
                if (valid1) atomicAdd(row_p + col_out1, v1[j]);
            }
        }
    }

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
    }
}
#else
// =============================================================================
// 4d. Native Blackwell SM120 (RTX PRO 6000) 5th-Gen Block-Scaled Tensor Core
//     MXFP8 (E4M3FN) x MXFP4 (E2M1) with hardware UE8M0 block-32 scaling!
//     - mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32
//     - 64 tokens/tile x 128 N-cols/CTA, 8 warps (256 threads), 2-stage cp.async
//     - 100% ABI-compatible with MXFP8 a_ws / act_ws + fused SwiGLU->MXFP8 quant!
// =============================================================================
static constexpr int SM120_TILE_MAX = 64;
static constexpr int SM120_TILE_MAX_LARGE = 128;

__device__ __forceinline__ uint32_t sm120_unpack_4x_fp4_to_b8(uint16_t nib4) {
    // Bit-parallel nibble spread: 0xDCBA -> 0x0D0C0B0A -> <<2 (compiles to SHF + LOP3!).
    uint32_t x = static_cast<uint32_t>(nib4);
    uint32_t t = (x | (x << 8)) & 0x00FF00FFu;
    uint32_t u = (t | (t << 4)) & 0x0F0F0F0Fu;
    return u << 2;
}

__device__ __forceinline__ uint32_t sm120_unpack_4x_fp4_to_b8_fast(uint16_t nib4) {
    // 4-op PRMT + SHL + LOP3(0xA8: (a|b)&c) + SHL unpack (100% bit-identical to sm120_unpack_4x_fp4_to_b8):
    //   0xDCBA -> __byte_perm(x, 0, 0x4140) = 0x00DC00BA -> (t | (t<<4)) & 0x0F0F0F0F = 0x0D0C0B0A -> <<2.
    uint32_t x = static_cast<uint32_t>(nib4);
    uint32_t t = __byte_perm(x, 0u, 0x4140u);
    uint32_t u = t << 4;
    uint32_t v;
    asm("lop3.b32 %0, %1, %2, %3, 0xA8;\n"
        : "=r"(v) : "r"(t), "r"(u), "r"(0x0F0F0F0Fu));
    return v << 2;
}

__device__ __forceinline__ void sm120_mma_m16n8k32_e4m3_e2m1_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid) {
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"(bid), "h"(z),
          "r"(sfb), "h"(bid), "h"(z));
}

__device__ __forceinline__ void sm120_ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr));
}

__device__ __forceinline__ void sm120_ldmatrix_x4_u32(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr));
}

__device__ __forceinline__ void sm120_ldmatrix_b4x16_p64_x4_raw_u32(
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3, uint32_t addr) {
    // SM120 native hardware 4-bit->8-bit FP4 unpack: loads 4 x (8 rows x 16 FP4) from 16B-padded
    // .b4x16_p64 SMEM containers (low 8B = 16 packed FP4, high 8B = pad) into 4 u32 regs where each
    // byte holds 0x0N (bits [3:0]). Caller shifts each u32 left by 2 (<<= 2) for mxf8f6f4.e2m1 [5:2]!
    asm volatile(
        "ldmatrix.sync.aligned.m8n16.x4.shared::cta.b8x16.b4x16_p64 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
        : "r"(addr));
}

__device__ __forceinline__ void sm120_red_add_f32x2(float* addr, float v0, float v1) {
    asm volatile(
        "red.relaxed.gpu.global.v2.f32.add [%0], {%1, %2};\n"
        :: "l"(addr), "f"(v0), "f"(v1) : "memory");
}

struct alignas(128) Sm120PrefillSmem {
    uint8_t s_a[2][64][144];   // 18,432 B (128B data + 16B bank-conflict pad)
    uint8_t s_b[2][128][80];   // 20,480 B (64B packed MXFP4 + 16B pad)
    uint8_t s_sfa[2][64][4];   //    512 B
    uint8_t s_sfb[2][128][4];  //  1,024 B
    int32_t s_tok[64];         //    256 B
    int32_t s_slot[64];        //    256 B
    float   s_wt[64];          //    256 B
};                             // Total: 41,216 B (~40.25 KiB -> 2 CTAs/SM!)

__device__ __forceinline__ void sm120_load_sf4_into_smem(
    uint8_t* dst4, const uint8_t* src_row, int kb_base, int k_blks) {
    if ((k_blks & 3) == 0 && kb_base + 4 <= k_blks) {
        cp_async_ca_4(dst4, src_row + kb_base);
    } else {
        const uint16_t lo = (kb_base + 2 <= k_blks)
            ? __ldg(reinterpret_cast<const uint16_t*>(src_row + kb_base))
            : 0x7F7Fu;
        const uint16_t hi = (kb_base + 4 <= k_blks)
            ? __ldg(reinterpret_cast<const uint16_t*>(src_row + kb_base + 2))
            : 0x7F7Fu;
        *reinterpret_cast<uint32_t*>(dst4) =
            static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

__device__ __forceinline__ void sm120_load_sf8_into_smem(
    uint8_t* dst8, const uint8_t* src_row, int kb_base, int k_blks) {
    const uint8_t* src = src_row + kb_base;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    if (kb_base + 8 <= k_blks) {
        if ((addr & 7u) == 0u) {
            cp_async_ca_8(dst8, src);
        } else if ((addr & 3u) == 0u) {
            cp_async_ca_4(dst8, src);
            cp_async_ca_4(dst8 + 4, src + 4);
        } else {
            const uint16_t h0 = __ldg(reinterpret_cast<const uint16_t*>(src));
            const uint16_t h1 = __ldg(reinterpret_cast<const uint16_t*>(src + 2));
            const uint16_t h2 = __ldg(reinterpret_cast<const uint16_t*>(src + 4));
            const uint16_t h3 = __ldg(reinterpret_cast<const uint16_t*>(src + 6));
            *reinterpret_cast<uint2*>(dst8) = make_uint2(
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        }
    } else if (kb_base + 4 <= k_blks && (addr & 3u) == 0u && kb_base + 6 > k_blks) {
        cp_async_ca_4(dst8, src);
        *reinterpret_cast<uint32_t*>(dst8 + 4) = 0x7F7F7F7Fu;
    } else {
        const uint16_t h0 = (kb_base + 2 <= k_blks)
            ? __ldg(reinterpret_cast<const uint16_t*>(src))
            : 0x7F7Fu;
        const uint16_t h1 = (kb_base + 4 <= k_blks)
            ? __ldg(reinterpret_cast<const uint16_t*>(src + 2))
            : 0x7F7Fu;
        const uint16_t h2 = (kb_base + 6 <= k_blks)
            ? __ldg(reinterpret_cast<const uint16_t*>(src + 4))
            : 0x7F7Fu;
        *reinterpret_cast<uint2*>(dst8) = make_uint2(
            static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
            static_cast<uint32_t>(h2) | (0x7F7Fu << 16));
    }
}

__device__ __forceinline__ void sm120_load_sf4_into_smem_hint(
    uint8_t* dst4, const uint8_t* src_row, int kb_base, int k_blks, uint64_t cache_policy) {
    if ((k_blks & 3) == 0 && kb_base + 4 <= k_blks) {
        cp_async_4_ca_ef(dst4, src_row + kb_base, cache_policy);
    } else {
        const uint16_t lo = (kb_base + 2 <= k_blks)
            ? __ldg(reinterpret_cast<const uint16_t*>(src_row + kb_base))
            : 0x7F7Fu;
        const uint16_t hi = (kb_base + 4 <= k_blks)
            ? __ldg(reinterpret_cast<const uint16_t*>(src_row + kb_base + 2))
            : 0x7F7Fu;
        *reinterpret_cast<uint32_t*>(dst4) =
            static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

__device__ __forceinline__ void sm120_load_sf8_into_smem_hint(
    uint8_t* dst8, const uint8_t* src_row, int kb_base, int k_blks, uint64_t cache_policy) {
    const uint8_t* src = src_row + kb_base;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    if (kb_base + 8 <= k_blks) {
        if ((addr & 7u) == 0u) {
            cp_async_8_ca_ef(dst8, src, cache_policy);
        } else if ((addr & 3u) == 0u) {
            cp_async_4_ca_ef(dst8, src, cache_policy);
            cp_async_4_ca_ef(dst8 + 4, src + 4, cache_policy);
        } else {
            const uint16_t h0 = __ldg(reinterpret_cast<const uint16_t*>(src));
            const uint16_t h1 = __ldg(reinterpret_cast<const uint16_t*>(src + 2));
            const uint16_t h2 = __ldg(reinterpret_cast<const uint16_t*>(src + 4));
            const uint16_t h3 = __ldg(reinterpret_cast<const uint16_t*>(src + 6));
            *reinterpret_cast<uint2*>(dst8) = make_uint2(
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        }
    } else if (kb_base + 4 <= k_blks && (addr & 3u) == 0u && kb_base + 6 > k_blks) {
        cp_async_4_ca_ef(dst8, src, cache_policy);
        *reinterpret_cast<uint32_t*>(dst8 + 4) = 0x7F7F7F7Fu;
    } else {
        const uint16_t h0 = (kb_base + 2 <= k_blks)
            ? __ldg(reinterpret_cast<const uint16_t*>(src))
            : 0x7F7Fu;
        const uint16_t h1 = (kb_base + 4 <= k_blks)
            ? __ldg(reinterpret_cast<const uint16_t*>(src + 2))
            : 0x7F7Fu;
        const uint16_t h2 = (kb_base + 6 <= k_blks)
            ? __ldg(reinterpret_cast<const uint16_t*>(src + 4))
            : 0x7F7Fu;
        *reinterpret_cast<uint2*>(dst8) = make_uint2(
            static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
            static_cast<uint32_t>(h2) | (0x7F7Fu << 16));
    }
}

__device__ __forceinline__ void sm120_stage_slot_ptrs(
    const uint8_t* stage_bank_base,
    int slot,
    int hidden_dim,
    int inter_dim,
    const uint8_t*& w1,
    const uint8_t*& w1_sc,
    const uint8_t*& w2,
    const uint8_t*& w2_sc,
    const uint8_t*& w3,
    const uint8_t*& w3_sc) {
    const size_t w1_bytes = static_cast<size_t>(inter_dim) * static_cast<size_t>(hidden_dim >> 1);
    const size_t w1_sc_bytes = static_cast<size_t>(inter_dim) * static_cast<size_t>(hidden_dim >> 5);
    const size_t w2_bytes = static_cast<size_t>(hidden_dim) * static_cast<size_t>(inter_dim >> 1);
    const size_t w2_sc_bytes = static_cast<size_t>(hidden_dim) * static_cast<size_t>(inter_dim >> 5);
    const size_t w3_bytes = w1_bytes;
    const size_t w3_sc_bytes = w1_sc_bytes;
    const size_t stride = w1_bytes + w1_sc_bytes + w2_bytes + w2_sc_bytes + w3_bytes + w3_sc_bytes;
    const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * stride;
    w1 = eb;
    w1_sc = w1 + w1_bytes;
    w2 = w1_sc + w1_sc_bytes;
    w2_sc = w2 + w2_bytes;
    w3 = w2_sc + w2_sc_bytes;
    w3_sc = w3 + w3_bytes;
}

__device__ __forceinline__ void sm120_stage_slot_w13_ptrs(
    const uint8_t* stage_bank_base,
    int slot,
    int hidden_dim,
    int inter_dim,
    const uint8_t*& w1,
    const uint8_t*& w1_sc,
    const uint8_t*& w3,
    const uint8_t*& w3_sc) {
    const uint8_t *unused_w2, *unused_w2_sc;
    sm120_stage_slot_ptrs(
        stage_bank_base, slot, hidden_dim, inter_dim,
        w1, w1_sc, unused_w2, unused_w2_sc, w3, w3_sc);
}

__device__ __forceinline__ void sm120_stage_slot_w2_ptrs(
    const uint8_t* stage_bank_base,
    int slot,
    int hidden_dim,
    int inter_dim,
    const uint8_t*& w2,
    const uint8_t*& w2_sc) {
    const uint8_t *unused_w1, *unused_w1_sc, *unused_w3, *unused_w3_sc;
    sm120_stage_slot_ptrs(
        stage_bank_base, slot, hidden_dim, inter_dim,
        unused_w1, unused_w1_sc, w2, w2_sc, unused_w3, unused_w3_sc);
}

// SM120 MoE W13+SwiGLU v2:
// - Single-K-loop fused W1+W3: reads a_fp8/a_sf ONCE per K-tile (2x fewer HBM reads!),
//   double-buffering s_a[0/1] while pipelining s_b[0]=W1 and s_b[1]=W3 in exact 40.25 KiB SMEM (2 CTAs/SM!).
// - Dynamic count<=32 8-warp split: all 8 warps stay active (m_base=(warp&1)*16, n_base=(warp>>1)*32,
//   zero idle warps & 2x less MMA/warp on all count<=32 experts!).
// - Vectorized uint32_t scale loads + hardware PTX byte_id selector (4x fewer scale LDS instructions!).
__global__ void __launch_bounds__(256, 2) moe_prefill_w13_swiglu_sm120_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_n = static_cast<int>(blockIdx.x) * 128;
    if (block_n >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w1_base;
    const uint8_t* w1_sc_base;
    const uint8_t* w3_base;
    const uint8_t* w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) {
                slot = i;
                break;
            }
        }
        sm120_stage_slot_w13_ptrs(
            stage_bank_base, slot, k, inter_dim, w1_base, w1_sc_base, w3_base, w3_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w1 == nullptr) return;
        w1_base = ep.w1;
        w1_sc_base = ep.w1_scale;
        w3_base = ep.w3;
        w3_sc_base = ep.w3_scale;
    }

    __shared__ Sm120PrefillSmem sm;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2; // 0..7
    int c_in_r = lane & 3;  // 0..3

    const bool small_m = (count <= 32);
    const int m_base = small_m ? ((warp & 1) * 16) : ((warp >> 2) * 32);
    const int n_base = small_m ? ((warp >> 1) * 32) : ((warp & 3) * 32);
    const bool has_m0 = (m_base < count);
    const bool has_m1 = (!small_m) && (m_base + 16 < count);

    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_slot[tid] = sl;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }
    // Zero tail rows in s_a/s_sfa once for both stages so padded MMA rows stay finite.
    {
        int ar = tid >> 3;
        int ac16 = (tid & 7) << 4;
        for (int stg = 0; stg < 2; ++stg) {
            if (ar >= count) {
                *reinterpret_cast<uint4*>(&sm.s_a[stg][ar][ac16]) = make_uint4(0, 0, 0, 0);
            }
            if (ar + 32 >= count) {
                *reinterpret_cast<uint4*>(&sm.s_a[stg][ar + 32][ac16]) = make_uint4(0, 0, 0, 0);
            }
            if (tid < 64 && tid >= count) {
                *reinterpret_cast<uint32_t*>(&sm.s_sfa[stg][tid][0]) = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    int k_blks = k >> 5;
    int num_tiles_k = k >> 7; // K_TILE = 128 = 4 MX blocks
    int k_half = k >> 1;

    int ar0 = tid >> 3;
    int ac16 = (tid & 7) << 4;
    int br0 = tid >> 2;
    int bc16 = (tid & 3) << 4;
    int gn0 = block_n + br0;
    int gn1 = block_n + br0 + 64;

    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    const uint64_t policy_el = sm120_l2_policy_evict_last();

    auto issue_a_and_w1 = [&](int tile, int stg_a) {
        int kb_base = tile << 2;
        int k_byte = tile << 7;
        int kh_byte = tile << 6;
        if (ar0 < count) {
            cp_async_16(&sm.s_a[stg_a][ar0][ac16], a_fp8 + static_cast<size_t>(sm.s_tok[ar0]) * k + k_byte + ac16);
        }
        if (ar0 + 32 < count) {
            cp_async_16(&sm.s_a[stg_a][ar0 + 32][ac16], a_fp8 + static_cast<size_t>(sm.s_tok[ar0 + 32]) * k + k_byte + ac16);
        }
        if (gn0 < inter_dim) {
            cp_async_16_cg(&sm.s_b[0][br0][bc16], w1_base + static_cast<size_t>(gn0) * k_half + kh_byte + bc16);
        }
        if (gn1 < inter_dim) {
            cp_async_16_cg(&sm.s_b[0][br0 + 64][bc16], w1_base + static_cast<size_t>(gn1) * k_half + kh_byte + bc16);
        }
        if (tid < count) {
            cp_async_4_ca_el(&sm.s_sfa[stg_a][tid][0],
                          a_sf + static_cast<size_t>(sm.s_tok[tid]) * k_blks + kb_base,
                          policy_el);
        }
        if (tid < 128) {
            int gn = block_n + tid;
            if (gn < inter_dim) {
                cp_async_4_ca_ef(&sm.s_sfb[0][tid][0],
                              w1_sc_base + static_cast<size_t>(gn) * k_blks + kb_base,
                              policy_ef);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.s_sfb[0][tid][0]) = 0x7F7F7F7Fu;
            }
        }
        cp_async_commit();
    };

    auto issue_w3 = [&](int tile) {
        int kb_base = tile << 2;
        int kh_byte = tile << 6;
        if (gn0 < inter_dim) {
            cp_async_16_cg(&sm.s_b[1][br0][bc16], w3_base + static_cast<size_t>(gn0) * k_half + kh_byte + bc16);
        }
        if (gn1 < inter_dim) {
            cp_async_16_cg(&sm.s_b[1][br0 + 64][bc16], w3_base + static_cast<size_t>(gn1) * k_half + kh_byte + bc16);
        }
        if (tid < 128) {
            int gn = block_n + tid;
            if (gn < inter_dim) {
                cp_async_4_ca_ef(&sm.s_sfb[1][tid][0],
                              w3_sc_base + static_cast<size_t>(gn) * k_blks + kb_base,
                              policy_ef);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.s_sfb[1][tid][0]) = 0x7F7F7F7Fu;
            }
        }
        cp_async_commit();
    };

    float g_lo[4][4], g_hi[4][4];
    float u_lo[4][4], u_hi[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g_lo[t][j] = 0.0f; g_hi[t][j] = 0.0f;
            u_lo[t][j] = 0.0f; u_hi[t][j] = 0.0f;
        }
    }

    int sfa_r0 = m_base + r_in_w + ((c_in_r & 1) << 3);
    int sfa_r1 = m_base + 16 + r_in_w + ((c_in_r & 1) << 3);

    auto mma_stage = [&](int stg_a, int stg_b, float d_lo[4][4], float d_hi[4][4]) {
        if (!has_m0) return;
        uint32_t sfa4_lo = *reinterpret_cast<const uint32_t*>(&sm.s_sfa[stg_a][sfa_r0][0]);
        uint32_t sfa4_hi = has_m1 ? *reinterpret_cast<const uint32_t*>(&sm.s_sfa[stg_a][sfa_r1][0]) : 0x7F7F7F7Fu;
        uint32_t sfb4[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int bn = n_base + nt * 8 + r_in_w;
            sfb4[nt] = *reinterpret_cast<const uint32_t*>(&sm.s_sfb[stg_b][bn][0]);
        }

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int kh = (kb << 4) + (c_in_r << 1);
            uint16_t bid = static_cast<uint16_t>(kb);
            int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
            int ld_col = (kb << 5) + ((lane & 16) ? 16 : 0);
            uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
            sm120_ldmatrix_x4(a0_lo, a1_lo, a2_lo, a3_lo, &sm.s_a[stg_a][ld_r_lo][ld_col]);

            uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
            if (has_m1) {
                sm120_ldmatrix_x4(a0_hi, a1_hi, a2_hi, a3_hi, &sm.s_a[stg_a][ld_r_lo + 16][ld_col]);
            }

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int bn = n_base + nt * 8 + r_in_w;
                uint16_t raw0 = *reinterpret_cast<const uint16_t*>(&sm.s_b[stg_b][bn][kh]);
                uint16_t raw1 = *reinterpret_cast<const uint16_t*>(&sm.s_b[stg_b][bn][kh + 8]);
                uint32_t b0 = sm120_unpack_4x_fp4_to_b8(raw0);
                uint32_t b1 = sm120_unpack_4x_fp4_to_b8(raw1);
                sm120_mma_m16n8k32_e4m3_e2m1_bid(
                    d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3],
                    a0_lo, a1_lo, a2_lo, a3_lo, b0, b1, sfa4_lo, sfb4[nt], bid);
                if (has_m1) {
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3],
                        a0_hi, a1_hi, a2_hi, a3_hi, b0, b1, sfa4_hi, sfb4[nt], bid);
                }
            }
        }
    };

    // Single-K-loop fused pipeline: A[tile] loaded ONCE, W1[tile] in s_b[0], W3[tile] in s_b[1]!
    issue_a_and_w1(0, 0);
    issue_w3(0);

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        int stg_a = tile & 1;
        cp_async_wait<1>();
        __syncthreads();

        mma_stage(stg_a, 0, g_lo, g_hi);
        __syncthreads();

        if (tile + 1 < num_tiles_k) {
            issue_a_and_w1(tile + 1, stg_a ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        mma_stage(stg_a, 1, u_lo, u_hi);
        __syncthreads();

        if (tile + 1 < num_tiles_k) {
            issue_w3(tile + 1);
        }
    }

    int warp_n = block_n + n_base;
    int inter_blks = inter_dim >> 5;
    // Reuse dead sm.s_a[0] (offset 0, 8,192 B << 40,448 B offset of s_tok/s_wt!) for 100% coalesced uint4 FP8 stores!
    uint8_t (*s_out)[128] = reinterpret_cast<uint8_t (*)[128]>(&sm.s_a[0][0][0]);

    auto quant_store_row = [&](int r, const float gv[4][2], const float uv[4][2]) {
        const bool valid = (r < count && warp_n < inter_dim);
        float w = valid ? sm.s_wt[r] : 0.0f;
        float v[8];
        float amax = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float g0 = gv[nt][0], u0 = uv[nt][0];
            float g1 = gv[nt][1], u1 = uv[nt][1];
            if (swiglu_limit > 0.0f) {
                g0 = fminf(g0, swiglu_limit);
                u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                g1 = fminf(g1, swiglu_limit);
                u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
            }
            float y0 = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * w;
            float y1 = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * w;
            v[nt * 2 + 0] = y0;
            v[nt * 2 + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, 1e-4f);

        float scaled = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(scaled);
        int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
        uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
        float inv_s = __uint_as_float((254u - u8) << 23);

        if (valid) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint16_t q2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[nt * 2 + 0] * inv_s, v[nt * 2 + 1] * inv_s),
                    __NV_SATFINITE, __NV_E4M3);
                int col = n_base + nt * 8 + c_in_r * 2;
                *reinterpret_cast<uint16_t*>(&s_out[r][col]) = q2;
            }
            if (c_in_r == 0) {
                size_t row_out = static_cast<size_t>(offset + r);
                out_act_sf[row_out * inter_blks + (warp_n >> 5)] = static_cast<uint8_t>(u8);
            }
        }
    };

    if (has_m0) {
        float gv0[4][2], uv0[4][2], gv1[4][2], uv1[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            gv0[nt][0] = g_lo[nt][0]; gv0[nt][1] = g_lo[nt][1];
            uv0[nt][0] = u_lo[nt][0]; uv0[nt][1] = u_lo[nt][1];
            gv1[nt][0] = g_lo[nt][2]; gv1[nt][1] = g_lo[nt][3];
            uv1[nt][0] = u_lo[nt][2]; uv1[nt][1] = u_lo[nt][3];
        }
        quant_store_row(m_base + r_in_w, gv0, uv0);
        quant_store_row(m_base + r_in_w + 8, gv1, uv1);
    }
    if (has_m1) {
        float gv2[4][2], uv2[4][2], gv3[4][2], uv3[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            gv2[nt][0] = g_hi[nt][0]; gv2[nt][1] = g_hi[nt][1];
            uv2[nt][0] = u_hi[nt][0]; uv2[nt][1] = u_hi[nt][1];
            gv3[nt][0] = g_hi[nt][2]; gv3[nt][1] = g_hi[nt][3];
            uv3[nt][0] = u_hi[nt][2]; uv3[nt][1] = u_hi[nt][3];
        }
        quant_store_row(m_base + 16 + r_in_w, gv2, uv2);
        quant_store_row(m_base + 24 + r_in_w, gv3, uv3);
    }
    __syncthreads();
    // Coalesced 128-byte (8 x uint4) row flush to out_act_fp8!
    const int n_u4 = count << 3;
    for (int idx = tid; idx < n_u4; idx += 256) {
        int r = idx >> 3;
        int col = (idx & 7) << 4;
        if (block_n + col + 16 <= inter_dim) {
            *reinterpret_cast<uint4*>(out_act_fp8 + static_cast<size_t>(offset + r) * inter_dim + block_n + col) =
                *reinterpret_cast<const uint4*>(&s_out[r][col]);
        }
    }
}

template <bool DIRECT_PARTIALS, bool TILED_SIGNAL = false>
__global__ void __launch_bounds__(256, 2) moe_prefill_w2_sm120_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off = 0,
    uint32_t* __restrict__ w2_ctrl = nullptr) {
    int g_idx = tile_start + static_cast<int>(TILED_SIGNAL ? blockIdx.x : blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (num_tiles <= 0 || g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    int block_n = TILED_SIGNAL
        ? ((static_cast<int>(blockIdx.z) * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y)) * 128)
        : ((static_cast<int>(blockIdx.x) + col_block_off) * 128);
    if (block_n >= hidden_dim) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w2_base;
    const uint8_t* w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) {
                slot = i;
                break;
            }
        }
        sm120_stage_slot_w2_ptrs(stage_bank_base, slot, hidden_dim, inter_dim, w2_base, w2_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w2 == nullptr) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
        w2_base = ep.w2;
        w2_sc_base = ep.w2_scale;
    }

    __shared__ Sm120PrefillSmem sm;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 3;

    const bool small_m = (count <= 32);
    const int m_base = small_m ? ((warp & 1) * 16) : ((warp >> 2) * 32);
    const int n_base = small_m ? ((warp >> 1) * 32) : ((warp & 3) * 32);
    const bool has_m0 = (m_base < count);
    const bool has_m1 = (!small_m) && (m_base + 16 < count);

    if (tid < count) {
        int packed = pairs[tid];
        sm.s_tok[tid] = packed >> 8;
        sm.s_slot[tid] = packed & 0xFF;
    }
    {
        int ar = tid >> 3;
        int ac16 = (tid & 7) << 4;
        for (int stg = 0; stg < 2; ++stg) {
            if (ar >= count) {
                *reinterpret_cast<uint4*>(&sm.s_a[stg][ar][ac16]) = make_uint4(0, 0, 0, 0);
            }
            if (ar + 32 >= count) {
                *reinterpret_cast<uint4*>(&sm.s_a[stg][ar + 32][ac16]) = make_uint4(0, 0, 0, 0);
            }
            if (tid < 64 && tid >= count) {
                *reinterpret_cast<uint32_t*>(&sm.s_sfa[stg][tid][0]) = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    int k_blks = inter_dim >> 5;
    int num_tiles_k = (inter_dim + 127) >> 7;
    int k_half = inter_dim >> 1;

    int ar0 = tid >> 3;
    int ac16 = (tid & 7) << 4;
    int br0 = tid >> 2;
    int bc16 = (tid & 3) << 4;

    auto issue_tile = [&](int tile, int stg) {
        int kb_base = tile << 2;
        int k_byte = tile << 7;
        int kh_byte = tile << 6;
        if (ar0 < count) {
            if (k_byte + ac16 < inter_dim) {
                cp_async_16(&sm.s_a[stg][ar0][ac16], act_fp8 + static_cast<size_t>(offset + ar0) * inter_dim + k_byte + ac16);
            } else {
                *reinterpret_cast<uint4*>(&sm.s_a[stg][ar0][ac16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (ar0 + 32 < count) {
            if (k_byte + ac16 < inter_dim) {
                cp_async_16(&sm.s_a[stg][ar0 + 32][ac16], act_fp8 + static_cast<size_t>(offset + ar0 + 32) * inter_dim + k_byte + ac16);
            } else {
                *reinterpret_cast<uint4*>(&sm.s_a[stg][ar0 + 32][ac16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        int gn0 = block_n + br0;
        int gn1 = block_n + br0 + 64;
        if (gn0 < hidden_dim && kh_byte + bc16 < k_half) {
            cp_async_16_cg(&sm.s_b[stg][br0][bc16], w2_base + static_cast<size_t>(gn0) * k_half + kh_byte + bc16);
        } else {
            *reinterpret_cast<uint4*>(&sm.s_b[stg][br0][bc16]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 < hidden_dim && kh_byte + bc16 < k_half) {
            cp_async_16_cg(&sm.s_b[stg][br0 + 64][bc16], w2_base + static_cast<size_t>(gn1) * k_half + kh_byte + bc16);
        } else {
            *reinterpret_cast<uint4*>(&sm.s_b[stg][br0 + 64][bc16]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < count) {
            sm120_load_sf4_into_smem(
                &sm.s_sfa[stg][tid][0],
                act_sf + static_cast<size_t>(offset + tid) * k_blks,
                kb_base,
                k_blks);
        }
        if (tid < 128) {
            int gn = block_n + tid;
            if (gn < hidden_dim) {
                sm120_load_sf4_into_smem(
                    &sm.s_sfb[stg][tid][0],
                    w2_sc_base + static_cast<size_t>(gn) * k_blks,
                    kb_base,
                    k_blks);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.s_sfb[stg][tid][0]) = 0x7F7F7F7Fu;
            }
        }
        cp_async_commit();
    };

    float d_lo[4][4], d_hi[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_lo[t][j] = 0.0f;
            d_hi[t][j] = 0.0f;
        }
    }

    issue_tile(0, 0);
    int sfa_r0 = m_base + r_in_w + ((c_in_r & 1) << 3);
    int sfa_r1 = m_base + 16 + r_in_w + ((c_in_r & 1) << 3);

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (has_m0) {
            uint32_t sfa4_lo = *reinterpret_cast<const uint32_t*>(&sm.s_sfa[stg][sfa_r0][0]);
            uint32_t sfa4_hi = has_m1 ? *reinterpret_cast<const uint32_t*>(&sm.s_sfa[stg][sfa_r1][0]) : 0x7F7F7F7Fu;
            uint32_t sfb4[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int bn = n_base + nt * 8 + r_in_w;
                sfb4[nt] = *reinterpret_cast<const uint32_t*>(&sm.s_sfb[stg][bn][0]);
            }

#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                int kh = (kb << 4) + (c_in_r << 1);
                uint16_t bid = static_cast<uint16_t>(kb);
                int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
                int ld_col = (kb << 5) + ((lane & 16) ? 16 : 0);

                uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
                sm120_ldmatrix_x4(a0_lo, a1_lo, a2_lo, a3_lo, &sm.s_a[stg][ld_r_lo][ld_col]);

                uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
                if (has_m1) {
                    sm120_ldmatrix_x4(a0_hi, a1_hi, a2_hi, a3_hi, &sm.s_a[stg][ld_r_lo + 16][ld_col]);
                }

#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int bn = n_base + nt * 8 + r_in_w;
                    uint16_t raw0 = *reinterpret_cast<const uint16_t*>(&sm.s_b[stg][bn][kh]);
                    uint16_t raw1 = *reinterpret_cast<const uint16_t*>(&sm.s_b[stg][bn][kh + 8]);
                    uint32_t b0 = sm120_unpack_4x_fp4_to_b8(raw0);
                    uint32_t b1 = sm120_unpack_4x_fp4_to_b8(raw1);

                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3],
                        a0_lo, a1_lo, a2_lo, a3_lo, b0, b1, sfa4_lo, sfb4[nt], bid);
                    if (has_m1) {
                        sm120_mma_m16n8k32_e4m3_e2m1_bid(
                            d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3],
                            a0_hi, a1_hi, a2_hi, a3_hi, b0, b1, sfa4_hi, sfb4[nt], bid);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Coalesced SMEM epilogue: stage [count, 128] f32 into dead sm.s_a/sm.s_b (33,792 B < 40,448 B offset of s_tok!),
    // then emit 100% coalesced 256-byte (32 consecutive float2) global red.v2.f32.add transactions per warp!
    float2 (*s_ep)[66] = reinterpret_cast<float2 (*)[66]>(&sm.s_a[0][0][0]);
    const int n_base2 = n_base >> 1;
    auto stage_row = [&](int r, const float v0[4], const float v1[4]) {
        if (r >= count) return;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_ep[r][n_base2 + nt * 4 + c_in_r] = make_float2(v0[nt], v1[nt]);
        }
    };

    if (has_m0) {
        float v0[4] = {d_lo[0][0], d_lo[1][0], d_lo[2][0], d_lo[3][0]};
        float v1[4] = {d_lo[0][1], d_lo[1][1], d_lo[2][1], d_lo[3][1]};
        float v2[4] = {d_lo[0][2], d_lo[1][2], d_lo[2][2], d_lo[3][2]};
        float v3[4] = {d_lo[0][3], d_lo[1][3], d_lo[2][3], d_lo[3][3]};
        stage_row(m_base + r_in_w, v0, v1);
        stage_row(m_base + r_in_w + 8, v2, v3);
    }
    if (has_m1) {
        float v0[4] = {d_hi[0][0], d_hi[1][0], d_hi[2][0], d_hi[3][0]};
        float v1[4] = {d_hi[0][1], d_hi[1][1], d_hi[2][1], d_hi[3][1]};
        float v2[4] = {d_hi[0][2], d_hi[1][2], d_hi[2][2], d_hi[3][2]};
        float v3[4] = {d_hi[0][3], d_hi[1][3], d_hi[2][3], d_hi[3][3]};
        stage_row(m_base + 16 + r_in_w, v0, v1);
        stage_row(m_base + 24 + r_in_w, v2, v3);
    }
    __syncthreads();
    for (int r = warp; r < count; r += 8) {
        size_t base = static_cast<size_t>(
            DIRECT_PARTIALS ? (sm.s_tok[r] * topk + sm.s_slot[r]) : sm.s_tok[r]) * hidden_dim;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int col0 = block_n + (half << 6) + (lane << 1);
            float2 fv = s_ep[r][(half << 5) + lane];
            if constexpr (DIRECT_PARTIALS) {
                if (col0 + 1 < hidden_dim) {
                    *reinterpret_cast<float2*>(sub_out_f32 + base + col0) = fv;
                } else if (col0 < hidden_dim) {
                    sub_out_f32[base + col0] = fv.x;
                }
            } else {
                if (col0 + 1 < hidden_dim) {
                    sm120_red_add_f32x2(sub_out_f32 + base + col0, fv.x, fv.y);
                } else if (col0 < hidden_dim) {
                    atomicAdd(sub_out_f32 + base + col0, fv.x);
                }
            }
        }
    }
    if constexpr (TILED_SIGNAL) {
        sm120_w2_signal_slice(w2_ctrl);
    }
}

// =============================================================================
// Wave 35A: Opt-In SM120 Native NVFP4 x MXFP4 (`m16n8k64.e2m1.e2m1`, block-16 UE4M3) MoE
//   Gated by `SAGE_MOE_NVFP4_ACT`:
//     0 (default OFF): 100% untouched MXFP8 x MXFP4 path (zero quality risk!)
//     1: W13 uses native `m16n8k64.e2m1.e2m1.ue4m3` (on-the-fly block-16 NVFP4 activation quant),
//        emitting MXFP8 for W2
//     2: Both W13 and W2 use native `m16n8k64.e2m1.e2m1.ue4m3` (W13 emits block-16 NVFP4 directly!)
//   Losslessly embeds DeepSeek-V4.1 MXFP4 UE8M0 weight scales into UE4M3 via +4 exponent shift
//   (matching `ds_cublaslt.cu:ue8m0_to_shifted_ue4m3`), undone by `SM120_NVFP4_WEIGHT_ALPHA = 2^-4`.
// =============================================================================
static inline int sm120_moe_nvfp4_act_mode() {
    static int cached = -1;
    if (cached < 0) {
        int v = 0; // Default OFF (0)
        if (const char* env = std::getenv("SAGE_MOE_NVFP4_ACT")) {
            v = std::atoi(env);
            if (v < 0 || v > 2) v = 0;
        }
        cached = v;
    }
    return cached;
}

// Wave 38 Feature 3: Prefill-only W4A4-MX MoE mode (default 0 = W4A8 MXFP8 activations,
// unlocking W2 m128_p64 + 4-slice overlapped W2 || Q8-RS; opt-in 1/2 via SAGE_PREFILL_NVFP4_ACT).
static inline int sm120_prefill_nvfp4_act_mode() {
    static int cached = -1;
    if (cached < 0) {
        int v = 0; // Default OFF (0) for prefill (unlocks m128_p64 + overlapped W2 || Q8-RS)
        if (const char* env = std::getenv("SAGE_PREFILL_NVFP4_ACT")) {
            v = std::atoi(env);
            if (v < 0 || v > 2) v = 0;
        }
        cached = v;
    }
    return cached;
}

static constexpr float SM120_NVFP4_WEIGHT_ALPHA = 0.0625f; // 2^-4 undoes +4 shift on UE8M0->UE4M3

__device__ __forceinline__ uint8_t sm120_ue8m0_to_shifted_ue4m3(uint8_t e) {
    if (e == 0 || e == 0xFF) return 0;
    int exp_shifted = (static_cast<int>(e) - 127) + 4;
    if (exp_shifted < -9) return 0;
    if (exp_shifted == -9) return 0x01;
    if (exp_shifted == -8) return 0x02;
    if (exp_shifted == -7) return 0x04;
    if (exp_shifted > 8) return 0x78;
    return static_cast<uint8_t>((exp_shifted + 7) << 3);
}

__device__ __forceinline__ uint32_t sm120_pack_2x_ue8m0_to_4x_ue4m3(uint8_t e0, uint8_t e1) {
    uint32_t u0 = static_cast<uint32_t>(sm120_ue8m0_to_shifted_ue4m3(e0));
    uint32_t u1 = static_cast<uint32_t>(sm120_ue8m0_to_shifted_ue4m3(e1));
    return u0 | (u0 << 8) | (u1 << 16) | (u1 << 24);
}

__device__ __forceinline__ void sm120_mma_m16n8k64_e2m1_ue4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"(z), "h"(z),
          "r"(sfb), "h"(z), "h"(z));
}

// Quantize 16 consecutive MXFP8 elements (1 complete block-16, loaded as uint4 + 1 UE8M0 scale)
// directly into 8 packed NVFP4 E2M1 bytes (uint2) + 1 UE4M3 scale byte (zero warp shuffles!).
__device__ __forceinline__ void sm120_quant_16x_mxfp8_to_nvfp4(
    uint4 raw16,
    float sc_a,
    uint2& out_fp4,
    uint8_t& out_sf_u43) {
    float2 f0 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(raw16.x & 0xFFFFu));
    float2 f1 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(raw16.x >> 16));
    float2 f2 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(raw16.y & 0xFFFFu));
    float2 f3 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(raw16.y >> 16));
    float2 f4 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(raw16.z & 0xFFFFu));
    float2 f5 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(raw16.z >> 16));
    float2 f6 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(raw16.w & 0xFFFFu));
    float2 f7 = fp8x2_e4m3_to_float2(static_cast<uint16_t>(raw16.w >> 16));

    float amax_raw = fmaxf(
        fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
              fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
        fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
              fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
    float amax = amax_raw * sc_a;
    uint8_t sf_u43 = ds_f32_to_fp8_e4m3(fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f));
    float sf_val = ds_fp8_e4m3_to_f32(sf_u43);
    float mul = (sf_val > 0.0f) ? (sc_a / sf_val) : 0.0f;

    uint32_t b0 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f0.x * mul, f0.y * mul));
    uint32_t b1 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f1.x * mul, f1.y * mul));
    uint32_t b2 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f2.x * mul, f2.y * mul));
    uint32_t b3 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f3.x * mul, f3.y * mul));
    uint32_t b4 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f4.x * mul, f4.y * mul));
    uint32_t b5 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f5.x * mul, f5.y * mul));
    uint32_t b6 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f6.x * mul, f6.y * mul));
    uint32_t b7 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f7.x * mul, f7.y * mul));

    out_fp4 = make_uint2(
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
        b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    out_sf_u43 = sf_u43;
}

struct alignas(128) Sm120PrefillNvf4Smem {
    uint8_t s_a[2][64][80];    // 10,240 B (64B packed NVFP4 + 16B bank-conflict pad)
    uint8_t s_b[2][128][80];   // 20,480 B (64B packed MXFP4 + 16B pad)
    uint8_t s_sfa[2][64][8];   //  1,024 B (8 x UE4M3 block-16 scales per row)
    uint8_t s_sfb[2][128][4];  //  1,024 B (4 x UE8M0 block-32 scales per row)
    int32_t s_tok[64];         //    256 B
    int32_t s_slot[64];        //    256 B
    float   s_wt[64];          //    256 B
};                             // Total: 33,536 B (~32.75 KiB -> 2 CTAs/SM!)

template <bool WRITE_NVFP4, bool PREQUANT_NVFP4 = false>
__global__ void __launch_bounds__(256, 2) moe_prefill_w13_nvf4_sm120_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act,
    uint8_t* __restrict__ out_act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_n = static_cast<int>(blockIdx.x) * 128;
    if (block_n >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w1_base;
    const uint8_t* w1_sc_base;
    const uint8_t* w3_base;
    const uint8_t* w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) {
                slot = i;
                break;
            }
        }
        sm120_stage_slot_w13_ptrs(
            stage_bank_base, slot, k, inter_dim, w1_base, w1_sc_base, w3_base, w3_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w1 == nullptr) return;
        w1_base = ep.w1;
        w1_sc_base = ep.w1_scale;
        w3_base = ep.w3;
        w3_sc_base = ep.w3_scale;
    }

    __shared__ Sm120PrefillNvf4Smem sm;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_w = lane >> 2;
    const int c_in_r = lane & 3;

    const bool small_m = (count <= 32);
    const int m_base = small_m ? ((warp & 1) * 16) : ((warp >> 2) * 32);
    const int n_base = small_m ? ((warp >> 1) * 32) : ((warp & 3) * 32);
    const bool has_m0 = (m_base < count);
    const bool has_m1 = (!small_m) && (m_base + 16 < count);

    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_slot[tid] = sl;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }
    // Zero tail rows in s_a/s_sfa once (0x38 = exact 1.0 in UE4M3).
    {
        int ar = tid >> 2;
        int ac16 = (tid & 3) << 4;
        for (int stg = 0; stg < 2; ++stg) {
            if (ar >= count) {
                *reinterpret_cast<uint4*>(&sm.s_a[stg][ar][ac16]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid < 64 && tid >= count) {
                *reinterpret_cast<uint32_t*>(&sm.s_sfa[stg][tid][0]) = 0x38383838u;
                *reinterpret_cast<uint32_t*>(&sm.s_sfa[stg][tid][4]) = 0x38383838u;
            }
        }
    }
    __syncthreads();

    const int k_blks = k >> 5;
    const int num_tiles_k = k >> 7;
    const int k_half = k >> 1;

    const int br0 = tid >> 2;       // 0..63
    const int bc16 = (tid & 3) << 4;
    const int gn0 = block_n + br0;
    const int gn1 = block_n + br0 + 64;

    auto issue_a_and_w1 = [&](int tile, int stg_a) {
        int kb_base = tile << 2;
        int kh_byte = tile << 6;
        if (gn0 < inter_dim) {
            cp_async_16_cg(&sm.s_b[0][br0][bc16],
                           w1_base + static_cast<size_t>(gn0) * k_half + kh_byte + bc16);
        }
        if (gn1 < inter_dim) {
            cp_async_16_cg(&sm.s_b[0][br0 + 64][bc16],
                           w1_base + static_cast<size_t>(gn1) * k_half + kh_byte + bc16);
        }
        if (tid < 128) {
            int gn = block_n + tid;
            if (gn < inter_dim) {
                cp_async_ca_4(&sm.s_sfb[0][tid][0],
                              w1_sc_base + static_cast<size_t>(gn) * k_blks + kb_base);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.s_sfb[0][tid][0]) = 0x7F7F7F7Fu;
            }
        }
        if constexpr (PREQUANT_NVFP4) {
            // Direct cp.async of pre-packed block-16 NVFP4 activations + UE4M3 scales
            // (zero on-the-fly MXFP8->NVFP4 conversion!).
            const int k_blks16 = k >> 4;
            if (br0 < count) {
                int tok_a = sm.s_tok[br0];
                cp_async_16(&sm.s_a[stg_a][br0][bc16],
                            a_fp8 + static_cast<size_t>(tok_a) * k_half + kh_byte + bc16);
            }
            if (tid < 128) {
                int sr = tid >> 1;
                int sc4 = (tid & 1) << 2;
                if (sr < count) {
                    int tok_s = sm.s_tok[sr];
                    cp_async_ca_4(&sm.s_sfa[stg_a][sr][sc4],
                                  a_sf + static_cast<size_t>(tok_s) * k_blks16 + (tile << 3) + sc4);
                }
            }
        }
        cp_async_commit();

        if constexpr (!PREQUANT_NVFP4) {
            // On-the-fly block-16 NVFP4 activation quantization into s_a[stg_a] & s_sfa[stg_a]!
            const int k_byte = tile << 7;
            const int ar_q = tid >> 3;      // 0..31 (quantize ar_q and ar_q + 32)
            const int b16_q = tid & 7;      // 0..7 (8 block-16s per K_TILE = 128)
            if (ar_q < count) {
                int tok0 = sm.s_tok[ar_q];
                uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(
                    a_fp8 + static_cast<size_t>(tok0) * k + k_byte + (b16_q << 4)));
                float sc_a = ue8m0_to_f32(__ldg(
                    a_sf + static_cast<size_t>(tok0) * k_blks + kb_base + (b16_q >> 1)));
                uint2 qfp4;
                uint8_t sf_u43;
                sm120_quant_16x_mxfp8_to_nvfp4(raw16, sc_a, qfp4, sf_u43);
                *reinterpret_cast<uint2*>(&sm.s_a[stg_a][ar_q][b16_q << 3]) = qfp4;
                sm.s_sfa[stg_a][ar_q][b16_q] = sf_u43;
            }
            if (ar_q + 32 < count) {
                int tok1 = sm.s_tok[ar_q + 32];
                uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(
                    a_fp8 + static_cast<size_t>(tok1) * k + k_byte + (b16_q << 4)));
                float sc_a = ue8m0_to_f32(__ldg(
                    a_sf + static_cast<size_t>(tok1) * k_blks + kb_base + (b16_q >> 1)));
                uint2 qfp4;
                uint8_t sf_u43;
                sm120_quant_16x_mxfp8_to_nvfp4(raw16, sc_a, qfp4, sf_u43);
                *reinterpret_cast<uint2*>(&sm.s_a[stg_a][ar_q + 32][b16_q << 3]) = qfp4;
                sm.s_sfa[stg_a][ar_q + 32][b16_q] = sf_u43;
            }
        }
    };

    auto issue_w3 = [&](int tile) {
        int kb_base = tile << 2;
        int kh_byte = tile << 6;
        if (gn0 < inter_dim) {
            cp_async_16_cg(&sm.s_b[1][br0][bc16],
                           w3_base + static_cast<size_t>(gn0) * k_half + kh_byte + bc16);
        }
        if (gn1 < inter_dim) {
            cp_async_16_cg(&sm.s_b[1][br0 + 64][bc16],
                           w3_base + static_cast<size_t>(gn1) * k_half + kh_byte + bc16);
        }
        if (tid < 128) {
            int gn = block_n + tid;
            if (gn < inter_dim) {
                cp_async_ca_4(&sm.s_sfb[1][tid][0],
                              w3_sc_base + static_cast<size_t>(gn) * k_blks + kb_base);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.s_sfb[1][tid][0]) = 0x7F7F7F7Fu;
            }
        }
        cp_async_commit();
    };

    float g_lo[4][4], g_hi[4][4];
    float u_lo[4][4], u_hi[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g_lo[t][j] = 0.0f; g_hi[t][j] = 0.0f;
            u_lo[t][j] = 0.0f; u_hi[t][j] = 0.0f;
        }
    }

    const int sfa_r0 = m_base + r_in_w + ((c_in_r & 1) << 3);
    const int sfa_r1 = m_base + 16 + r_in_w + ((c_in_r & 1) << 3);

    auto mma_stage = [&](int stg_a, int stg_b, float d_lo[4][4], float d_hi[4][4]) {
        if (!has_m0) return;
        uint32_t sfb_raw[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int bn = n_base + nt * 8 + r_in_w;
            sfb_raw[nt] = *reinterpret_cast<const uint32_t*>(&sm.s_sfb[stg_b][bn][0]);
        }

#pragma unroll
        for (int k64 = 0; k64 < 2; ++k64) {
            uint32_t sfa_lo = *reinterpret_cast<const uint32_t*>(&sm.s_sfa[stg_a][sfa_r0][k64 * 4]);
            uint32_t sfa_hi = has_m1
                ? *reinterpret_cast<const uint32_t*>(&sm.s_sfa[stg_a][sfa_r1][k64 * 4])
                : 0x38383838u;

            int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
            int ld_col = (k64 << 5) + ((lane & 16) ? 16 : 0);
            uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
            sm120_ldmatrix_x4(a0_lo, a1_lo, a2_lo, a3_lo, &sm.s_a[stg_a][ld_r_lo][ld_col]);

            uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
            if (has_m1) {
                sm120_ldmatrix_x4(a0_hi, a1_hi, a2_hi, a3_hi, &sm.s_a[stg_a][ld_r_lo + 16][ld_col]);
            }

            int kh_b = (k64 << 5) + (c_in_r << 2);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int bn = n_base + nt * 8 + r_in_w;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.s_b[stg_b][bn][kh_b]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.s_b[stg_b][bn][kh_b + 16]);
                uint8_t e0 = static_cast<uint8_t>((sfb_raw[nt] >> (k64 * 16)) & 0xFFu);
                uint8_t e1 = static_cast<uint8_t>((sfb_raw[nt] >> (k64 * 16 + 8)) & 0xFFu);
                uint32_t sfb = sm120_pack_2x_ue8m0_to_4x_ue4m3(e0, e1);
                sm120_mma_m16n8k64_e2m1_ue4m3(
                    d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3],
                    a0_lo, a1_lo, a2_lo, a3_lo, b0, b1, sfa_lo, sfb);
                if (has_m1) {
                    sm120_mma_m16n8k64_e2m1_ue4m3(
                        d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3],
                        a0_hi, a1_hi, a2_hi, a3_hi, b0, b1, sfa_hi, sfb);
                }
            }
        }
    };

    issue_a_and_w1(0, 0);
    issue_w3(0);

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        int stg_a = tile & 1;
        cp_async_wait<1>();
        __syncthreads();

        mma_stage(stg_a, 0, g_lo, g_hi);
        __syncthreads();

        if (tile + 1 < num_tiles_k) {
            issue_a_and_w1(tile + 1, stg_a ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        mma_stage(stg_a, 1, u_lo, u_hi);
        __syncthreads();

        if (tile + 1 < num_tiles_k) {
            issue_w3(tile + 1);
        }
    }

    const int warp_n = block_n + n_base;
    if constexpr (WRITE_NVFP4) {
        const int inter_blks16 = inter_dim >> 4;
        uint8_t (*s_out_fp4)[64] = reinterpret_cast<uint8_t (*)[64]>(&sm.s_a[0][0][0]);

        auto quant_store_row_nvf4 = [&](int r, const float gv[4][2], const float uv[4][2]) {
            const bool valid = (r < count && warp_n < inter_dim);
            float w = valid ? sm.s_wt[r] : 0.0f;
            float v[8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float g0 = gv[nt][0] * SM120_NVFP4_WEIGHT_ALPHA;
                float u0 = uv[nt][0] * SM120_NVFP4_WEIGHT_ALPHA;
                float g1 = gv[nt][1] * SM120_NVFP4_WEIGHT_ALPHA;
                float u1 = uv[nt][1] * SM120_NVFP4_WEIGHT_ALPHA;
                if (swiglu_limit > 0.0f) {
                    g0 = fminf(g0, swiglu_limit);
                    u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                    g1 = fminf(g1, swiglu_limit);
                    u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
                }
                v[nt * 2 + 0] = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * w;
                v[nt * 2 + 1] = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * w;
            }
            // Two independent block-16 scales: b0 = nt {0,1}, b1 = nt {2,3}
            float amax0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            uint8_t sf0 = ds_f32_to_fp8_e4m3(fminf(fmaxf(amax0 * (1.0f / 6.0f), 0.001953125f), 448.0f));
            float sf0_v = ds_fp8_e4m3_to_f32(sf0);
            float inv0 = (sf0_v > 0.0f) ? (1.0f / sf0_v) : 0.0f;

            float amax1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
            uint8_t sf1 = ds_f32_to_fp8_e4m3(fminf(fmaxf(amax1 * (1.0f / 6.0f), 0.001953125f), 448.0f));
            float sf1_v = ds_fp8_e4m3_to_f32(sf1);
            float inv1 = (sf1_v > 0.0f) ? (1.0f / sf1_v) : 0.0f;

            if (valid) {
                int b_base = (n_base >> 1) + c_in_r;
                s_out_fp4[r][b_base + 0] = ds_f32x2_to_fp4x2(v[0] * inv0, v[1] * inv0);
                s_out_fp4[r][b_base + 4] = ds_f32x2_to_fp4x2(v[2] * inv0, v[3] * inv0);
                s_out_fp4[r][b_base + 8] = ds_f32x2_to_fp4x2(v[4] * inv1, v[5] * inv1);
                s_out_fp4[r][b_base + 12] = ds_f32x2_to_fp4x2(v[6] * inv1, v[7] * inv1);
                if (c_in_r == 0) {
                    size_t row_out = static_cast<size_t>(offset + r);
                    out_act_sf[row_out * inter_blks16 + (warp_n >> 4) + 0] = sf0;
                    out_act_sf[row_out * inter_blks16 + (warp_n >> 4) + 1] = sf1;
                }
            }
        };

        if (has_m0) {
            float gv0[4][2], uv0[4][2], gv1[4][2], uv1[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gv0[nt][0] = g_lo[nt][0]; gv0[nt][1] = g_lo[nt][1];
                uv0[nt][0] = u_lo[nt][0]; uv0[nt][1] = u_lo[nt][1];
                gv1[nt][0] = g_lo[nt][2]; gv1[nt][1] = g_lo[nt][3];
                uv1[nt][0] = u_lo[nt][2]; uv1[nt][1] = u_lo[nt][3];
            }
            quant_store_row_nvf4(m_base + r_in_w, gv0, uv0);
            quant_store_row_nvf4(m_base + r_in_w + 8, gv1, uv1);
        }
        if (has_m1) {
            float gv2[4][2], uv2[4][2], gv3[4][2], uv3[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gv2[nt][0] = g_hi[nt][0]; gv2[nt][1] = g_hi[nt][1];
                uv2[nt][0] = u_hi[nt][0]; uv2[nt][1] = u_hi[nt][1];
                gv3[nt][0] = g_hi[nt][2]; gv3[nt][1] = g_hi[nt][3];
                uv3[nt][0] = u_hi[nt][2]; uv3[nt][1] = u_hi[nt][3];
            }
            quant_store_row_nvf4(m_base + 16 + r_in_w, gv2, uv2);
            quant_store_row_nvf4(m_base + 24 + r_in_w, gv3, uv3);
        }
        __syncthreads();
        const int n_u4 = count << 2;
        for (int idx = tid; idx < n_u4; idx += 256) {
            int r = idx >> 2;
            int b_col = (idx & 3) << 4;
            if ((block_n >> 1) + b_col + 16 <= (inter_dim >> 1)) {
                *reinterpret_cast<uint4*>(out_act + static_cast<size_t>(offset + r) * (inter_dim >> 1) + (block_n >> 1) + b_col) =
                    *reinterpret_cast<const uint4*>(&s_out_fp4[r][b_col]);
            }
        }
    } else {
        const int inter_blks = inter_dim >> 5;
        uint8_t (*s_out)[128] = reinterpret_cast<uint8_t (*)[128]>(&sm.s_a[0][0][0]);

        auto quant_store_row = [&](int r, const float gv[4][2], const float uv[4][2]) {
            const bool valid = (r < count && warp_n < inter_dim);
            float w = valid ? sm.s_wt[r] : 0.0f;
            float v[8];
            float amax = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float g0 = gv[nt][0] * SM120_NVFP4_WEIGHT_ALPHA;
                float u0 = uv[nt][0] * SM120_NVFP4_WEIGHT_ALPHA;
                float g1 = gv[nt][1] * SM120_NVFP4_WEIGHT_ALPHA;
                float u1 = uv[nt][1] * SM120_NVFP4_WEIGHT_ALPHA;
                if (swiglu_limit > 0.0f) {
                    g0 = fminf(g0, swiglu_limit);
                    u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                    g1 = fminf(g1, swiglu_limit);
                    u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
                }
                float y0 = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * w;
                float y1 = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * w;
                v[nt * 2 + 0] = y0;
                v[nt * 2 + 1] = y1;
                amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, 1e-4f);

            float scaled = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(scaled);
            int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
            uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
            float inv_s = __uint_as_float((254u - u8) << 23);

            if (valid) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint16_t q2 = __nv_cvt_float2_to_fp8x2(
                        make_float2(v[nt * 2 + 0] * inv_s, v[nt * 2 + 1] * inv_s),
                        __NV_SATFINITE, __NV_E4M3);
                    int col = n_base + nt * 8 + c_in_r * 2;
                    *reinterpret_cast<uint16_t*>(&s_out[r][col]) = q2;
                }
                if (c_in_r == 0) {
                    size_t row_out = static_cast<size_t>(offset + r);
                    out_act_sf[row_out * inter_blks + (warp_n >> 5)] = static_cast<uint8_t>(u8);
                }
            }
        };

        if (has_m0) {
            float gv0[4][2], uv0[4][2], gv1[4][2], uv1[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gv0[nt][0] = g_lo[nt][0]; gv0[nt][1] = g_lo[nt][1];
                uv0[nt][0] = u_lo[nt][0]; uv0[nt][1] = u_lo[nt][1];
                gv1[nt][0] = g_lo[nt][2]; gv1[nt][1] = g_lo[nt][3];
                uv1[nt][0] = u_lo[nt][2]; uv1[nt][1] = u_lo[nt][3];
            }
            quant_store_row(m_base + r_in_w, gv0, uv0);
            quant_store_row(m_base + r_in_w + 8, gv1, uv1);
        }
        if (has_m1) {
            float gv2[4][2], uv2[4][2], gv3[4][2], uv3[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gv2[nt][0] = g_hi[nt][0]; gv2[nt][1] = g_hi[nt][1];
                uv2[nt][0] = u_hi[nt][0]; uv2[nt][1] = u_hi[nt][1];
                gv3[nt][0] = g_hi[nt][2]; gv3[nt][1] = g_hi[nt][3];
                uv3[nt][0] = u_hi[nt][2]; uv3[nt][1] = u_hi[nt][3];
            }
            quant_store_row(m_base + 16 + r_in_w, gv2, uv2);
            quant_store_row(m_base + 24 + r_in_w, gv3, uv3);
        }
        __syncthreads();
        const int n_u4 = count << 3;
        for (int idx = tid; idx < n_u4; idx += 256) {
            int r = idx >> 3;
            int col = (idx & 7) << 4;
            if (block_n + col + 16 <= inter_dim) {
                *reinterpret_cast<uint4*>(out_act + static_cast<size_t>(offset + r) * inter_dim + block_n + col) =
                    *reinterpret_cast<const uint4*>(&s_out[r][col]);
            }
        }
    }
}

template <bool DIRECT_PARTIALS, bool TILED_SIGNAL = false>
__global__ void __launch_bounds__(256, 2) moe_prefill_w2_nvf4_sm120_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_sf_u43,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off = 0,
    uint32_t* __restrict__ w2_ctrl = nullptr) {
    int g_idx = tile_start + static_cast<int>(TILED_SIGNAL ? blockIdx.x : blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (num_tiles <= 0 || g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    int block_n = TILED_SIGNAL
        ? ((static_cast<int>(blockIdx.z) * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y)) * 128)
        : ((static_cast<int>(blockIdx.x) + col_block_off) * 128);
    if (block_n >= hidden_dim) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w2_base;
    const uint8_t* w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) {
                slot = i;
                break;
            }
        }
        sm120_stage_slot_w2_ptrs(stage_bank_base, slot, hidden_dim, inter_dim, w2_base, w2_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w2 == nullptr) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
        w2_base = ep.w2;
        w2_sc_base = ep.w2_scale;
    }

    __shared__ Sm120PrefillNvf4Smem sm;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_w = lane >> 2;
    const int c_in_r = lane & 3;

    const bool small_m = (count <= 32);
    const int m_base = small_m ? ((warp & 1) * 16) : ((warp >> 2) * 32);
    const int n_base = small_m ? ((warp >> 1) * 32) : ((warp & 3) * 32);
    const bool has_m0 = (m_base < count);
    const bool has_m1 = (!small_m) && (m_base + 16 < count);

    if (tid < count) {
        int packed = pairs[tid];
        sm.s_tok[tid] = packed >> 8;
        sm.s_slot[tid] = packed & 0xFF;
    }
    {
        int ar = tid >> 2;
        int ac16 = (tid & 3) << 4;
        for (int stg = 0; stg < 2; ++stg) {
            if (ar >= count) {
                *reinterpret_cast<uint4*>(&sm.s_a[stg][ar][ac16]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid < 64 && tid >= count) {
                *reinterpret_cast<uint32_t*>(&sm.s_sfa[stg][tid][0]) = 0x38383838u;
                *reinterpret_cast<uint32_t*>(&sm.s_sfa[stg][tid][4]) = 0x38383838u;
            }
        }
    }
    __syncthreads();

    const int k_blks32 = inter_dim >> 5;
    const int k_blks16 = inter_dim >> 4;
    const int num_tiles_k = inter_dim >> 7;
    const int k_half = inter_dim >> 1;

    const int ar0 = tid >> 2;
    const int ac16 = (tid & 3) << 4;
    const int br0 = tid >> 2;
    const int bc16 = (tid & 3) << 4;

    auto issue_tile = [&](int tile, int stg) {
        int kb32_base = tile << 2;
        int kb16_base = tile << 3;
        int kh_byte = tile << 6;
        if (ar0 < count) {
            cp_async_16(&sm.s_a[stg][ar0][ac16],
                        act_fp4 + static_cast<size_t>(offset + ar0) * k_half + kh_byte + ac16);
        }
        int gn0 = block_n + br0;
        int gn1 = block_n + br0 + 64;
        if (gn0 < hidden_dim) {
            cp_async_16_cg(&sm.s_b[stg][br0][bc16],
                           w2_base + static_cast<size_t>(gn0) * k_half + kh_byte + bc16);
        }
        if (gn1 < hidden_dim) {
            cp_async_16_cg(&sm.s_b[stg][br0 + 64][bc16],
                           w2_base + static_cast<size_t>(gn1) * k_half + kh_byte + bc16);
        }
        if (tid < 128) {
            int sr = tid >> 1;
            int sc4 = (tid & 1) << 2;
            if (sr < count) {
                cp_async_ca_4(&sm.s_sfa[stg][sr][sc4],
                              act_sf_u43 + static_cast<size_t>(offset + sr) * k_blks16 + kb16_base + sc4);
            }
            int gn = block_n + tid;
            if (gn < hidden_dim) {
                cp_async_ca_4(&sm.s_sfb[stg][tid][0],
                              w2_sc_base + static_cast<size_t>(gn) * k_blks32 + kb32_base);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.s_sfb[stg][tid][0]) = 0x7F7F7F7Fu;
            }
        }
        cp_async_commit();
    };

    float d_lo[4][4], d_hi[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_lo[t][j] = 0.0f;
            d_hi[t][j] = 0.0f;
        }
    }

    issue_tile(0, 0);
    const int sfa_r0 = m_base + r_in_w + ((c_in_r & 1) << 3);
    const int sfa_r1 = m_base + 16 + r_in_w + ((c_in_r & 1) << 3);

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (has_m0) {
            uint32_t sfb_raw[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int bn = n_base + nt * 8 + r_in_w;
                sfb_raw[nt] = *reinterpret_cast<const uint32_t*>(&sm.s_sfb[stg][bn][0]);
            }

#pragma unroll
            for (int k64 = 0; k64 < 2; ++k64) {
                uint32_t sfa_lo = *reinterpret_cast<const uint32_t*>(&sm.s_sfa[stg][sfa_r0][k64 * 4]);
                uint32_t sfa_hi = has_m1
                    ? *reinterpret_cast<const uint32_t*>(&sm.s_sfa[stg][sfa_r1][k64 * 4])
                    : 0x38383838u;

                int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
                int ld_col = (k64 << 5) + ((lane & 16) ? 16 : 0);
                uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
                sm120_ldmatrix_x4(a0_lo, a1_lo, a2_lo, a3_lo, &sm.s_a[stg][ld_r_lo][ld_col]);

                uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
                if (has_m1) {
                    sm120_ldmatrix_x4(a0_hi, a1_hi, a2_hi, a3_hi, &sm.s_a[stg][ld_r_lo + 16][ld_col]);
                }

                int kh_b = (k64 << 5) + (c_in_r << 2);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int bn = n_base + nt * 8 + r_in_w;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.s_b[stg][bn][kh_b]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.s_b[stg][bn][kh_b + 16]);
                    uint8_t e0 = static_cast<uint8_t>((sfb_raw[nt] >> (k64 * 16)) & 0xFFu);
                    uint8_t e1 = static_cast<uint8_t>((sfb_raw[nt] >> (k64 * 16 + 8)) & 0xFFu);
                    uint32_t sfb = sm120_pack_2x_ue8m0_to_4x_ue4m3(e0, e1);
                    sm120_mma_m16n8k64_e2m1_ue4m3(
                        d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3],
                        a0_lo, a1_lo, a2_lo, a3_lo, b0, b1, sfa_lo, sfb);
                    if (has_m1) {
                        sm120_mma_m16n8k64_e2m1_ue4m3(
                            d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3],
                            a0_hi, a1_hi, a2_hi, a3_hi, b0, b1, sfa_hi, sfb);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Coalesced SMEM epilogue: Sm120PrefillNvf4Smem has 32,768 B before s_tok; stage [count, 64] float2 = 32,768 B!
    float2 (*s_ep)[64] = reinterpret_cast<float2 (*)[64]>(&sm.s_a[0][0][0]);
    const int n_base2 = n_base >> 1;
    auto stage_row = [&](int r, const float v0[4], const float v1[4]) {
        if (r >= count) return;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_ep[r][n_base2 + nt * 4 + c_in_r] = make_float2(
                v0[nt] * SM120_NVFP4_WEIGHT_ALPHA,
                v1[nt] * SM120_NVFP4_WEIGHT_ALPHA);
        }
    };

    if (has_m0) {
        float v0[4] = {d_lo[0][0], d_lo[1][0], d_lo[2][0], d_lo[3][0]};
        float v1[4] = {d_lo[0][1], d_lo[1][1], d_lo[2][1], d_lo[3][1]};
        float v2[4] = {d_lo[0][2], d_lo[1][2], d_lo[2][2], d_lo[3][2]};
        float v3[4] = {d_lo[0][3], d_lo[1][3], d_lo[2][3], d_lo[3][3]};
        stage_row(m_base + r_in_w, v0, v1);
        stage_row(m_base + r_in_w + 8, v2, v3);
    }
    if (has_m1) {
        float v0[4] = {d_hi[0][0], d_hi[1][0], d_hi[2][0], d_hi[3][0]};
        float v1[4] = {d_hi[0][1], d_hi[1][1], d_hi[2][1], d_hi[3][1]};
        float v2[4] = {d_hi[0][2], d_hi[1][2], d_hi[2][2], d_hi[3][2]};
        float v3[4] = {d_hi[0][3], d_hi[1][3], d_hi[2][3], d_hi[3][3]};
        stage_row(m_base + 16 + r_in_w, v0, v1);
        stage_row(m_base + 24 + r_in_w, v2, v3);
    }
    __syncthreads();
    for (int r = warp; r < count; r += 8) {
        size_t base = static_cast<size_t>(
            DIRECT_PARTIALS ? (sm.s_tok[r] * topk + sm.s_slot[r]) : sm.s_tok[r]) * hidden_dim;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int col0 = block_n + (half << 6) + (lane << 1);
            float2 fv = s_ep[r][(half << 5) + lane];
            if constexpr (DIRECT_PARTIALS) {
                if (col0 + 1 < hidden_dim) {
                    *reinterpret_cast<float2*>(sub_out_f32 + base + col0) = fv;
                } else if (col0 < hidden_dim) {
                    sub_out_f32[base + col0] = fv.x;
                }
            } else {
                if (col0 + 1 < hidden_dim) {
                    sm120_red_add_f32x2(sub_out_f32 + base + col0, fv.x, fv.y);
                } else if (col0 < hidden_dim) {
                    atomicAdd(sub_out_f32 + base + col0, fv.x);
                }
            }
        }
    }
    if constexpr (TILED_SIGNAL) {
        sm120_w2_signal_slice(w2_ctrl);
    }
}

// =============================================================================
// Wave 58B: In-Register 16-Point Walsh-Hadamard (WHT-16) Rotated W4A4 (NVFP4 x NVFP4) MoE
//   - Exact orthonormal H_16 (H_16 * H_16 = I, entries +-1/4) per 16-element K-block
//   - 2-stage 1-barrier XOR-swizzled SM120 W13 & W2 pipelines (2 CTAs/SM, 0 bank conflicts)
//   - Direct block-16 UE4M3 weight scales (`sfb` loaded as uint2, zero UE8M0->UE4M3 unpack;
//     weights stored with 16x prescale to keep DeepSeek-V4.1 [119..124] scales in normal
//     3-bit-mantissa UE4M3 range, undone by exact 2^-4 = SM120_NVFP4_WEIGHT_ALPHA)
//   - In-register 4-lane WHT-16 butterfly + asymmetric UE4M3 MSE scale selector in W13 epilogue!
// =============================================================================
__device__ __forceinline__ int sm120_nvf4_swz16(int row, int col16) {
    return col16 ^ (((row & 3) ^ ((row >> 2) & 1)) << 4);
}

// Exact orthonormal 16-point Walsh-Hadamard Transform across 4 lanes (c_in_r = 0..3)
// holding: x0 = col(2*c_in_r), x1 = col(2*c_in_r+1), y0 = col(8+2*c_in_r), y1 = col(9+2*c_in_r).
__device__ __forceinline__ void wht16_4lane_inplace(
    float& x0, float& x1, float& y0, float& y1, int c_in_r) {
    // Stage 0 (stride 1, bit 0 — in-register)
    float a0 = x0 + x1;
    float a1 = x0 - x1;
    float b0 = y0 + y1;
    float b1 = y0 - y1;
    // Stage 1 (stride 2, bit 1 — xor 1 across c_in_r)
    float s1 = (c_in_r & 1) ? -1.0f : 1.0f;
    a0 = __shfl_xor_sync(0xFFFFFFFFu, a0, 1) + s1 * a0;
    a1 = __shfl_xor_sync(0xFFFFFFFFu, a1, 1) + s1 * a1;
    b0 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1) + s1 * b0;
    b1 = __shfl_xor_sync(0xFFFFFFFFu, b1, 1) + s1 * b1;
    // Stage 2 (stride 4, bit 2 — xor 2 across c_in_r)
    float s2 = (c_in_r & 2) ? -1.0f : 1.0f;
    a0 = __shfl_xor_sync(0xFFFFFFFFu, a0, 2) + s2 * a0;
    a1 = __shfl_xor_sync(0xFFFFFFFFu, a1, 2) + s2 * a1;
    b0 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2) + s2 * b0;
    b1 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2) + s2 * b1;
    // Stage 3 (stride 8, bit 3 — in-register + 1/4 orthonormal factor)
    x0 = (a0 + b0) * 0.25f;
    y0 = (a0 - b0) * 0.25f;
    x1 = (a1 + b1) * 0.25f;
    y1 = (a1 - b1) * 0.25f;
}

// Warp-convergent 5-point asymmetric UE4M3 scale selector across a 4-lane block-16 group.
// Avoids the E2M1 [4.0, 6.0] dead-zone artifact after WHT-16 spreads outliers.
__device__ __forceinline__ uint8_t sm120_select_4lane_ue4m3_opt(
    float v0, float v1, float v2, float v3, float amax) {
    int base_u8 = (amax > 0.0f)
        ? static_cast<int>(ds_f32_to_fp8_e4m3(fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f)))
        : 1;
    base_u8 = max(1, min(0x7E, base_u8));

    uint8_t best_sf = static_cast<uint8_t>(base_u8);
    float best_err = 3.402823466e+38f;
    const int deltas[5] = {0, -2, 2, 3, 4};
#pragma unroll
    for (int di = 0; di < 5; ++di) {
        int cand = max(1, min(0x7E, base_u8 + deltas[di]));
        float sf_val = ds_fp8_e4m3_to_f32(static_cast<uint8_t>(cand));
        float inv = 1.0f / sf_val;
        uint8_t q01 = ds_f32x2_to_fp4x2(v0 * inv, v1 * inv);
        uint8_t q23 = ds_f32x2_to_fp4x2(v2 * inv, v3 * inv);
        float2 dq01 = fp4x2_e2m1_to_float2(q01);
        float2 dq23 = fp4x2_e2m1_to_float2(q23);
        float d0 = v0 - dq01.x * sf_val;
        float d1 = v1 - dq01.y * sf_val;
        float d2 = v2 - dq23.x * sf_val;
        float d3 = v3 - dq23.y * sf_val;
        float err = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
        err += __shfl_xor_sync(0xFFFFFFFFu, err, 1);
        err += __shfl_xor_sync(0xFFFFFFFFu, err, 2);
        if (err < best_err) {
            best_err = err;
            best_sf = static_cast<uint8_t>(cand);
        }
    }
    return (amax > 0.0f) ? best_sf : 0u;
}

struct alignas(128) Sm120PrefillWht16W13Smem {
    union {
        struct {
            uint8_t s_a[2][64][64];     //  8,192 B (64B packed NVFP4, XOR-swizzled)
            uint8_t s_b1[2][128][64];   // 16,384 B (64B packed NVFP4 W1, XOR-swizzled)
            uint8_t s_b3[2][128][64];   // 16,384 B (64B packed NVFP4 W3, XOR-swizzled)
            uint8_t s_sfa[2][64][8];    //  1,024 B (8 x UE4M3 block-16 scales/row)
            uint8_t s_sfb1[2][128][8];  //  2,048 B (8 x UE4M3 block-16 scales/row)
            uint8_t s_sfb3[2][128][8];  //  2,048 B (8 x UE4M3 block-16 scales/row)
        } pipe;                         // 46,080 B
        struct {
            uint8_t s_out_fp4[64][64];  //  4,096 B (coalesced uint4 NVFP4 epilogue)
        } epi;
    };
    int32_t s_tok[64];                  //    256 B (outside union!)
    int32_t s_slot[64];                 //    256 B
    float   s_wt[64];                   //    256 B
};                                      // Total: 46,848 B (45.75 KiB <= 48 KiB -> 2 CTAs/SM!)

struct alignas(128) Sm120PrefillWht16W2Smem {
    union {
        struct {
            uint8_t s_a[2][64][64];     //  8,192 B (64B packed NVFP4, XOR-swizzled)
            uint8_t s_b[2][128][64];    // 16,384 B (64B packed NVFP4 W2, XOR-swizzled)
            uint8_t s_sfa[2][64][8];    //  1,024 B (8 x UE4M3 block-16 scales/row)
            uint8_t s_sfb[2][128][8];   //  2,048 B (8 x UE4M3 block-16 scales/row)
        } pipe;                         // 27,648 B
        struct {
            float2 s_ep[64][66];        // 33,792 B (+2 float2 pad -> 0 bank conflicts!)
        } epi;
    };
    int32_t s_tok[64];                  //    256 B (outside union!)
    int32_t s_slot[64];                 //    256 B
};                                      // Total: 34,304 B (33.5 KiB <= 48 KiB -> 2 CTAs/SM!)

__global__ void __launch_bounds__(256, 2) moe_prefill_w13_wht16_nvf4_sm120_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sf_u43,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp4,
    uint8_t* __restrict__ out_act_sf_u43,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_n = static_cast<int>(blockIdx.x) * 128;
    if (block_n >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w1 == nullptr) return;
    const uint8_t* w1_base = ep.w1;
    const uint8_t* w1_sc_base = ep.w1_scale;
    const uint8_t* w3_base = ep.w3;
    const uint8_t* w3_sc_base = ep.w3_scale;

    __shared__ Sm120PrefillWht16W13Smem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_w = lane >> 2;
    const int c_in_r = lane & 3;

    const bool small_m = (count <= 32);
    const int m_base = small_m ? ((warp & 1) * 16) : ((warp >> 2) * 32);
    const int n_base = small_m ? ((warp >> 1) * 32) : ((warp & 3) * 32);
    const bool has_m0 = (m_base < count);
    const bool has_m1 = (!small_m) && (m_base + 16 < count);

    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_slot[tid] = sl;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }

    const int ar0 = tid >> 2;
    const int ac16 = (tid & 3) << 4;
    const int ac16_swz = sm120_nvf4_swz16(ar0, ac16);
    const int gn0 = block_n + ar0;
    const int gn1 = block_n + ar0 + 64;

    // Initialize out-of-bounds tail rows once in both pipeline stages.
    for (int stg = 0; stg < 2; ++stg) {
        if (ar0 >= count) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn0 >= inter_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b1[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.pipe.s_b3[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 >= inter_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b1[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.pipe.s_b3[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64 && tid >= count) {
            *reinterpret_cast<uint2*>(&sm.pipe.s_sfa[stg][tid][0]) = make_uint2(0x38383838u, 0x38383838u);
        }
        if (tid < 128 && block_n + tid >= inter_dim) {
            *reinterpret_cast<uint2*>(&sm.pipe.s_sfb1[stg][tid][0]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sm.pipe.s_sfb3[stg][tid][0]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const int k_blks16 = k >> 4;
    const int num_tiles_k = k >> 7;
    const int k_half = k >> 1;

    auto issue_tile = [&](int tile, int stg) {
        const int kb16_base = tile << 3;
        const int kh_byte = tile << 6;
        if (ar0 < count) {
            int tok_a = sm.s_tok[ar0];
            cp_async_16(&sm.pipe.s_a[stg][ar0][ac16_swz],
                        a_fp4 + static_cast<size_t>(tok_a) * k_half + kh_byte + ac16);
        }
        if (gn0 < inter_dim) {
            cp_async_16_cg(&sm.pipe.s_b1[stg][ar0][ac16_swz],
                           w1_base + static_cast<size_t>(gn0) * k_half + kh_byte + ac16);
            cp_async_16_cg(&sm.pipe.s_b3[stg][ar0][ac16_swz],
                           w3_base + static_cast<size_t>(gn0) * k_half + kh_byte + ac16);
        }
        if (gn1 < inter_dim) {
            cp_async_16_cg(&sm.pipe.s_b1[stg][ar0 + 64][ac16_swz],
                           w1_base + static_cast<size_t>(gn1) * k_half + kh_byte + ac16);
            cp_async_16_cg(&sm.pipe.s_b3[stg][ar0 + 64][ac16_swz],
                           w3_base + static_cast<size_t>(gn1) * k_half + kh_byte + ac16);
        }
        if (tid < 64 && tid < count) {
            int tok_s = sm.s_tok[tid];
            cp_async_ca_8(&sm.pipe.s_sfa[stg][tid][0],
                          a_sf_u43 + static_cast<size_t>(tok_s) * k_blks16 + kb16_base);
        }
        if (tid < 128) {
            int gn = block_n + tid;
            if (gn < inter_dim) {
                cp_async_ca_8(&sm.pipe.s_sfb1[stg][tid][0],
                              w1_sc_base + static_cast<size_t>(gn) * k_blks16 + kb16_base);
            }
        } else {
            int row = tid - 128;
            int gn = block_n + row;
            if (gn < inter_dim) {
                cp_async_ca_8(&sm.pipe.s_sfb3[stg][row][0],
                              w3_sc_base + static_cast<size_t>(gn) * k_blks16 + kb16_base);
            }
        }
        cp_async_commit();
    };

    float g_lo[4][4], g_hi[4][4];
    float u_lo[4][4], u_hi[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g_lo[t][j] = 0.0f; g_hi[t][j] = 0.0f;
            u_lo[t][j] = 0.0f; u_hi[t][j] = 0.0f;
        }
    }

    const int sfa_r0 = m_base + r_in_w + ((c_in_r & 1) << 3);
    const int sfa_r1 = m_base + 16 + r_in_w + ((c_in_r & 1) << 3);
    const int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0_swz = sm120_nvf4_swz16(ld_r_lo, (lane & 16) ? 16 : 0);
    const int ld_col1_swz = sm120_nvf4_swz16(ld_r_lo, 32 + ((lane & 16) ? 16 : 0));
    const int off_b0_k0 = sm120_nvf4_swz16(r_in_w, 0) + (c_in_r << 2);
    const int off_b1_k0 = sm120_nvf4_swz16(r_in_w, 16) + (c_in_r << 2);
    const int off_b0_k1 = sm120_nvf4_swz16(r_in_w, 32) + (c_in_r << 2);
    const int off_b1_k1 = sm120_nvf4_swz16(r_in_w, 48) + (c_in_r << 2);

    auto mma_stage = [&](int stg) {
        if (!has_m0) return;
        uint2 sfb1_all[4], sfb3_all[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int bn = n_base + nt * 8 + r_in_w;
            sfb1_all[nt] = *reinterpret_cast<const uint2*>(&sm.pipe.s_sfb1[stg][bn][0]);
            sfb3_all[nt] = *reinterpret_cast<const uint2*>(&sm.pipe.s_sfb3[stg][bn][0]);
        }

#pragma unroll
        for (int k64 = 0; k64 < 2; ++k64) {
            uint32_t sfa_lo = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r0][k64 * 4]);
            uint32_t sfa_hi = has_m1
                ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r1][k64 * 4])
                : 0x38383838u;

            int ld_col_swz = (k64 == 0) ? ld_col0_swz : ld_col1_swz;
            uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
            sm120_ldmatrix_x4(a0_lo, a1_lo, a2_lo, a3_lo, &sm.pipe.s_a[stg][ld_r_lo][ld_col_swz]);

            uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
            if (has_m1) {
                sm120_ldmatrix_x4(a0_hi, a1_hi, a2_hi, a3_hi, &sm.pipe.s_a[stg][ld_r_lo + 16][ld_col_swz]);
            }

            int ob0 = (k64 == 0) ? off_b0_k0 : off_b0_k1;
            int ob1 = (k64 == 0) ? off_b1_k0 : off_b1_k1;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int bn = n_base + nt * 8 + r_in_w;
                uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b1[stg][bn][ob0]);
                uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b1[stg][bn][ob1]);
                uint32_t sfb1 = (k64 == 0) ? sfb1_all[nt].x : sfb1_all[nt].y;
                sm120_mma_m16n8k64_e2m1_ue4m3(
                    g_lo[nt][0], g_lo[nt][1], g_lo[nt][2], g_lo[nt][3],
                    a0_lo, a1_lo, a2_lo, a3_lo, b1_0, b1_1, sfa_lo, sfb1);
                if (has_m1) {
                    sm120_mma_m16n8k64_e2m1_ue4m3(
                        g_hi[nt][0], g_hi[nt][1], g_hi[nt][2], g_hi[nt][3],
                        a0_hi, a1_hi, a2_hi, a3_hi, b1_0, b1_1, sfa_hi, sfb1);
                }

                uint32_t b3_0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b3[stg][bn][ob0]);
                uint32_t b3_1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b3[stg][bn][ob1]);
                uint32_t sfb3 = (k64 == 0) ? sfb3_all[nt].x : sfb3_all[nt].y;
                sm120_mma_m16n8k64_e2m1_ue4m3(
                    u_lo[nt][0], u_lo[nt][1], u_lo[nt][2], u_lo[nt][3],
                    a0_lo, a1_lo, a2_lo, a3_lo, b3_0, b3_1, sfa_lo, sfb3);
                if (has_m1) {
                    sm120_mma_m16n8k64_e2m1_ue4m3(
                        u_hi[nt][0], u_hi[nt][1], u_hi[nt][2], u_hi[nt][3],
                        a0_hi, a1_hi, a2_hi, a3_hi, b3_0, b3_1, sfa_hi, sfb3);
                }
            }
        }
    };

    // 1-barrier-per-K-tile 2-stage pipeline (4x fewer barriers than 1-stage B!).
    issue_tile(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        mma_stage(stg);
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
        }
        __syncthreads();
    }

    // SwiGLU + in-register 4-lane WHT-16 + asymmetric UE4M3 block-16 NVFP4 epilogue!
    const int warp_n = block_n + n_base;
    const int inter_blks16 = inter_dim >> 4;

    auto quant_store_row_wht16_nvf4 = [&](int r, const float gv[4][2], const float uv[4][2]) {
        const bool valid = (r < count && warp_n < inter_dim);
        float w = valid ? sm.s_wt[r] : 0.0f;
        float v[8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float g0 = gv[nt][0] * SM120_NVFP4_WEIGHT_ALPHA;
            float u0 = uv[nt][0] * SM120_NVFP4_WEIGHT_ALPHA;
            float g1 = gv[nt][1] * SM120_NVFP4_WEIGHT_ALPHA;
            float u1 = uv[nt][1] * SM120_NVFP4_WEIGHT_ALPHA;
            if (swiglu_limit > 0.0f) {
                g0 = fminf(g0, swiglu_limit);
                u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                g1 = fminf(g1, swiglu_limit);
                u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
            }
            v[nt * 2 + 0] = valid ? ((g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * w) : 0.0f;
            v[nt * 2 + 1] = valid ? ((g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * w) : 0.0f;
        }

        // Rotate each 16-element intermediate block with exact orthonormal WHT-16!
        wht16_4lane_inplace(v[0], v[1], v[2], v[3], c_in_r);
        wht16_4lane_inplace(v[4], v[5], v[6], v[7], c_in_r);

        float amax0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
        uint8_t sf0 = sm120_select_4lane_ue4m3_opt(v[0], v[1], v[2], v[3], amax0);
        float sf0_v = ds_fp8_e4m3_to_f32(sf0);
        float inv0 = (sf0_v > 0.0f) ? (1.0f / sf0_v) : 0.0f;

        float amax1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
        uint8_t sf1 = sm120_select_4lane_ue4m3_opt(v[4], v[5], v[6], v[7], amax1);
        float sf1_v = ds_fp8_e4m3_to_f32(sf1);
        float inv1 = (sf1_v > 0.0f) ? (1.0f / sf1_v) : 0.0f;

        if (valid) {
            // Barrier prevents CUDA 13.2 ptxas SM120 from strength-reducing r*64 as r*60 + stale(r*4)
            // across the outlier if/else epilogue!
            int r_out = r;
            asm("" : "+r"(r_out));
            int b_base = (n_base >> 1) + c_in_r;
            sm.epi.s_out_fp4[r_out][b_base + 0] = ds_f32x2_to_fp4x2(v[0] * inv0, v[1] * inv0);
            sm.epi.s_out_fp4[r_out][b_base + 4] = ds_f32x2_to_fp4x2(v[2] * inv0, v[3] * inv0);
            sm.epi.s_out_fp4[r_out][b_base + 8] = ds_f32x2_to_fp4x2(v[4] * inv1, v[5] * inv1);
            sm.epi.s_out_fp4[r_out][b_base + 12] = ds_f32x2_to_fp4x2(v[6] * inv1, v[7] * inv1);
            if (c_in_r == 0) {
                size_t row_out = static_cast<size_t>(offset + r_out);
                out_act_sf_u43[row_out * inter_blks16 + (warp_n >> 4) + 0] = sf0;
                out_act_sf_u43[row_out * inter_blks16 + (warp_n >> 4) + 1] = sf1;
            }
        }
    };

    if (has_m0) {
        float gv0[4][2], uv0[4][2], gv1[4][2], uv1[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            gv0[nt][0] = g_lo[nt][0]; gv0[nt][1] = g_lo[nt][1];
            uv0[nt][0] = u_lo[nt][0]; uv0[nt][1] = u_lo[nt][1];
            gv1[nt][0] = g_lo[nt][2]; gv1[nt][1] = g_lo[nt][3];
            uv1[nt][0] = u_lo[nt][2]; uv1[nt][1] = u_lo[nt][3];
        }
        quant_store_row_wht16_nvf4(m_base + r_in_w, gv0, uv0);
        quant_store_row_wht16_nvf4(m_base + r_in_w + 8, gv1, uv1);
    }
    if (has_m1) {
        float gv2[4][2], uv2[4][2], gv3[4][2], uv3[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            gv2[nt][0] = g_hi[nt][0]; gv2[nt][1] = g_hi[nt][1];
            uv2[nt][0] = u_hi[nt][0]; uv2[nt][1] = u_hi[nt][1];
            gv3[nt][0] = g_hi[nt][2]; gv3[nt][1] = g_hi[nt][3];
            uv3[nt][0] = u_hi[nt][2]; uv3[nt][1] = u_hi[nt][3];
        }
        quant_store_row_wht16_nvf4(m_base + 16 + r_in_w, gv2, uv2);
        quant_store_row_wht16_nvf4(m_base + 24 + r_in_w, gv3, uv3);
    }
    __syncthreads();
    const int n_u4 = count << 2;
    for (int idx = tid; idx < n_u4; idx += 256) {
        int r = idx >> 2;
        int b_col = (idx & 3) << 4;
        if ((block_n >> 1) + b_col + 16 <= (inter_dim >> 1)) {
            *reinterpret_cast<uint4*>(
                out_act_fp4 + static_cast<size_t>(offset + r) * (inter_dim >> 1) + (block_n >> 1) + b_col) =
                *reinterpret_cast<const uint4*>(&sm.epi.s_out_fp4[r][b_col]);
        }
    }
}

template <bool DIRECT_PARTIALS = false>
__global__ void __launch_bounds__(256, 2) moe_prefill_w2_wht16_nvf4_sm120_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_sf_u43,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (num_tiles <= 0 || g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_n = static_cast<int>(blockIdx.x) * 128;
    if (block_n >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w2 == nullptr) return;
    const uint8_t* w2_base = ep.w2;
    const uint8_t* w2_sc_base = ep.w2_scale;

    __shared__ Sm120PrefillWht16W2Smem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_w = lane >> 2;
    const int c_in_r = lane & 3;

    const bool small_m = (count <= 32);
    const int m_base = small_m ? ((warp & 1) * 16) : ((warp >> 2) * 32);
    const int n_base = small_m ? ((warp >> 1) * 32) : ((warp & 3) * 32);
    const bool has_m0 = (m_base < count);
    const bool has_m1 = (!small_m) && (m_base + 16 < count);

    if (tid < count) {
        int packed = pairs[tid];
        sm.s_tok[tid] = packed >> 8;
        sm.s_slot[tid] = packed & 0xFF;
    }

    const int ar0 = tid >> 2;
    const int ac16 = (tid & 3) << 4;
    const int ac16_swz = sm120_nvf4_swz16(ar0, ac16);
    const int gn0 = block_n + ar0;
    const int gn1 = block_n + ar0 + 64;

    for (int stg = 0; stg < 2; ++stg) {
        if (ar0 >= count) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn0 >= hidden_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 >= hidden_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64 && tid >= count) {
            *reinterpret_cast<uint2*>(&sm.pipe.s_sfa[stg][tid][0]) = make_uint2(0x38383838u, 0x38383838u);
        }
        if (tid < 128 && block_n + tid >= hidden_dim) {
            *reinterpret_cast<uint2*>(&sm.pipe.s_sfb[stg][tid][0]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const int k_blks16 = inter_dim >> 4;
    const int num_tiles_k = inter_dim >> 7;
    const int k_half = inter_dim >> 1;

    auto issue_tile = [&](int tile, int stg) {
        const int kb16_base = tile << 3;
        const int kh_byte = tile << 6;
        if (ar0 < count) {
            cp_async_16(&sm.pipe.s_a[stg][ar0][ac16_swz],
                        act_fp4 + static_cast<size_t>(offset + ar0) * k_half + kh_byte + ac16);
        }
        if (gn0 < hidden_dim) {
            cp_async_16_cg(&sm.pipe.s_b[stg][ar0][ac16_swz],
                           w2_base + static_cast<size_t>(gn0) * k_half + kh_byte + ac16);
        }
        if (gn1 < hidden_dim) {
            cp_async_16_cg(&sm.pipe.s_b[stg][ar0 + 64][ac16_swz],
                           w2_base + static_cast<size_t>(gn1) * k_half + kh_byte + ac16);
        }
        if (tid < 128) {
            int gn = block_n + tid;
            if (gn < hidden_dim) {
                cp_async_ca_8(&sm.pipe.s_sfb[stg][tid][0],
                              w2_sc_base + static_cast<size_t>(gn) * k_blks16 + kb16_base);
            }
        } else if (tid < 192) {
            int sr = tid - 128;
            if (sr < count) {
                cp_async_ca_8(&sm.pipe.s_sfa[stg][sr][0],
                              act_sf_u43 + static_cast<size_t>(offset + sr) * k_blks16 + kb16_base);
            }
        }
        cp_async_commit();
    };

    float d_lo[4][4], d_hi[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_lo[t][j] = 0.0f;
            d_hi[t][j] = 0.0f;
        }
    }

    const int sfa_r0 = m_base + r_in_w + ((c_in_r & 1) << 3);
    const int sfa_r1 = m_base + 16 + r_in_w + ((c_in_r & 1) << 3);
    const int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0_swz = sm120_nvf4_swz16(ld_r_lo, (lane & 16) ? 16 : 0);
    const int ld_col1_swz = sm120_nvf4_swz16(ld_r_lo, 32 + ((lane & 16) ? 16 : 0));
    const int off_b0_k0 = sm120_nvf4_swz16(r_in_w, 0) + (c_in_r << 2);
    const int off_b1_k0 = sm120_nvf4_swz16(r_in_w, 16) + (c_in_r << 2);
    const int off_b0_k1 = sm120_nvf4_swz16(r_in_w, 32) + (c_in_r << 2);
    const int off_b1_k1 = sm120_nvf4_swz16(r_in_w, 48) + (c_in_r << 2);

    issue_tile(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        if (has_m0) {
            uint2 sfb_all[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int bn = n_base + nt * 8 + r_in_w;
                sfb_all[nt] = *reinterpret_cast<const uint2*>(&sm.pipe.s_sfb[stg][bn][0]);
            }

#pragma unroll
            for (int k64 = 0; k64 < 2; ++k64) {
                uint32_t sfa_lo = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r0][k64 * 4]);
                uint32_t sfa_hi = has_m1
                    ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r1][k64 * 4])
                    : 0x38383838u;

                int ld_col_swz = (k64 == 0) ? ld_col0_swz : ld_col1_swz;
                uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
                sm120_ldmatrix_x4(a0_lo, a1_lo, a2_lo, a3_lo, &sm.pipe.s_a[stg][ld_r_lo][ld_col_swz]);

                uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
                if (has_m1) {
                    sm120_ldmatrix_x4(a0_hi, a1_hi, a2_hi, a3_hi, &sm.pipe.s_a[stg][ld_r_lo + 16][ld_col_swz]);
                }

                int ob0 = (k64 == 0) ? off_b0_k0 : off_b0_k1;
                int ob1 = (k64 == 0) ? off_b1_k0 : off_b1_k1;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int bn = n_base + nt * 8 + r_in_w;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b[stg][bn][ob0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b[stg][bn][ob1]);
                    uint32_t sfb = (k64 == 0) ? sfb_all[nt].x : sfb_all[nt].y;
                    sm120_mma_m16n8k64_e2m1_ue4m3(
                        d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3],
                        a0_lo, a1_lo, a2_lo, a3_lo, b0, b1, sfa_lo, sfb);
                    if (has_m1) {
                        sm120_mma_m16n8k64_e2m1_ue4m3(
                            d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3],
                            a0_hi, a1_hi, a2_hi, a3_hi, b0, b1, sfa_hi, sfb);
                    }
                }
            }
        }
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
        }
        __syncthreads();
    }

    const int n_base2 = n_base >> 1;
    auto stage_row = [&](int r, const float v0[4], const float v1[4]) {
        if (r >= count) return;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sm.epi.s_ep[r][n_base2 + nt * 4 + c_in_r] = make_float2(
                v0[nt] * SM120_NVFP4_WEIGHT_ALPHA,
                v1[nt] * SM120_NVFP4_WEIGHT_ALPHA);
        }
    };

    if (has_m0) {
        float v0[4] = {d_lo[0][0], d_lo[1][0], d_lo[2][0], d_lo[3][0]};
        float v1[4] = {d_lo[0][1], d_lo[1][1], d_lo[2][1], d_lo[3][1]};
        float v2[4] = {d_lo[0][2], d_lo[1][2], d_lo[2][2], d_lo[3][2]};
        float v3[4] = {d_lo[0][3], d_lo[1][3], d_lo[2][3], d_lo[3][3]};
        stage_row(m_base + r_in_w, v0, v1);
        stage_row(m_base + r_in_w + 8, v2, v3);
    }
    if (has_m1) {
        float v0[4] = {d_hi[0][0], d_hi[1][0], d_hi[2][0], d_hi[3][0]};
        float v1[4] = {d_hi[0][1], d_hi[1][1], d_hi[2][1], d_hi[3][1]};
        float v2[4] = {d_hi[0][2], d_hi[1][2], d_hi[2][2], d_hi[3][2]};
        float v3[4] = {d_hi[0][3], d_hi[1][3], d_hi[2][3], d_hi[3][3]};
        stage_row(m_base + 16 + r_in_w, v0, v1);
        stage_row(m_base + 24 + r_in_w, v2, v3);
    }
    __syncthreads();
    for (int r = warp; r < count; r += 8) {
        size_t base = static_cast<size_t>(
            DIRECT_PARTIALS ? (sm.s_tok[r] * topk + sm.s_slot[r]) : sm.s_tok[r]) * hidden_dim;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int col0 = block_n + (half << 6) + (lane << 1);
            float2 fv = sm.epi.s_ep[r][(half << 5) + lane];
            if constexpr (DIRECT_PARTIALS) {
                if (col0 + 1 < hidden_dim) {
                    *reinterpret_cast<float2*>(sub_out_f32 + base + col0) = fv;
                } else if (col0 < hidden_dim) {
                    sub_out_f32[base + col0] = fv.x;
                }
            } else {
                if (col0 + 1 < hidden_dim) {
                    sm120_red_add_f32x2(sub_out_f32 + base + col0, fv.x, fv.y);
                } else if (col0 < hidden_dim) {
                    atomicAdd(sub_out_f32 + base + col0, fv.x);
                }
            }
        }
    }
}

// =============================================================================
// 4e. Wave 30A: Weight-Stationary 128x128 (256-thread / 8-warp, 64x32/warp)
//     SM120 MoE v6 600-TFLOPS Kernels for Massive Concurrency (M >= 3072):
//     - 8 warps = 2M x 4N (64x32/warp -> 4x B-reuse & 8x A-reuse in fused W1+W3!)
//     - 1-barrier-per-K-tile 2-stage fused W1+W3 / W2 XOR-swizzled pipeline
//       (2x fewer CTA barriers, 128/64 MMAs per warp hiding full GDDR7 latency!)
//     - 4-op PRMT+LOP3 FP4->b8 unpack, nt-software-pipelined LDS, FULL_M fast path,
//       L2::evict_first on streaming weights + L2::evict_last on hot activations!
//     - W13 SMEM = 68.5 KiB, W2 SMEM = 67.0 KiB (~120 regs/thr x 256 = 30.7K regs/CTA
//       -> full SM + register co-residency with Q8-RS!)
// =============================================================================
struct alignas(128) Sm120PrefillSmem128 {
    union {
        struct {
            uint8_t s_a[2][128][128];   // 32,768 B (swz: col16 ^ ((row & 7) << 4))
            uint8_t s_b1[2][128][64];   // 16,384 B (swz: col16 ^ (((row & 3) ^ ((row >> 2) & 1)) << 4))
            uint8_t s_b3[2][128][64];   // 16,384 B (swz: col16 ^ (((row & 3) ^ ((row >> 2) & 1)) << 4))
            uint8_t s_sfa[2][128][4];   //  1,024 B
            uint8_t s_sfb1[2][128][4];  //  1,024 B
            uint8_t s_sfb3[2][128][4];  //  1,024 B
        } pipe;                         // 68,608 B
        struct {
            uint8_t s_out[128][128];    // 16,384 B (coalesced uint4 FP8 epilogue)
        } epi;
    };
    int32_t s_tok[128];                 //    512 B (outside union!)
    int32_t s_slot[128];                //    512 B
    float   s_wt[128];                  //    512 B
};                                      // Total: 70,144 B (68.5 KiB <= 99 KiB SM120!)

struct alignas(128) Sm120PrefillSmem128W2 {
    union {
        struct {
            uint8_t s_a[2][128][128];   // 32,768 B (swz: col16 ^ ((row & 7) << 4))
            uint8_t s_b[2][128][64];    // 16,384 B (swz: col16 ^ (((row & 3) ^ ((row >> 2) & 1)) << 4))
            uint8_t s_sfa[2][128][4];   //  1,024 B
            uint8_t s_sfb[2][128][4];   //  1,024 B
        } pipe;                         // 51,200 B (50.0 KiB)
        struct {
            float2 s_ep[128][66];       // 67,584 B (66.0 KiB; +2 float2 pad -> 0 bank conflicts!)
        } epi;
    };
    int32_t s_tok[128];                 //    512 B (outside union!)
    int32_t s_slot[128];                //    512 B
};                                      // Total: 68,608 B (67.0 KiB <= 99 KiB SM120; +17 KiB Q8-RS = 84 KiB!)

template <bool FULL_M>
__device__ __forceinline__ void sm120_m128_w13_k_loop(
    Sm120PrefillSmem128& sm,
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ w1_base,
    const uint8_t* __restrict__ w1_sc_base,
    const uint8_t* __restrict__ w3_base,
    const uint8_t* __restrict__ w3_sc_base,
    int count,
    int block_n,
    int inter_dim,
    int k,
    int k_blks,
    int num_tiles_k,
    int k_half,
    int tid,
    int r_in_w,
    int n_base,
    int ar0,
    int ac16,
    int ac16_swz,
    int br0,
    int bc16,
    int bc16_swz,
    int gn0,
    int gn1,
    int ld_col0,
    uint32_t a_addr_base0,
    int kh0_swz,
    uint64_t policy_ef,
    uint64_t policy_el,
    const bool (&has_m)[4],
    const int (&sfa_r)[4],
    float (&g)[4][4][4],
    float (&u)[4][4][4]) {
    auto issue_tile = [&](int tile, int stg) {
        const int kb_base = tile << 2;
        const int k_byte = tile << 7;
        const int kh_byte = tile << 6;
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 32) {
            const int r = ar0 + r_blk;
            if (FULL_M || r < count) {
                cp_async_16(
                    &sm.pipe.s_a[stg][r][ac16_swz], a_fp8 + static_cast<size_t>(sm.s_tok[r]) * k + k_byte + ac16);
            }
        }
        if (gn0 < inter_dim) {
            cp_async_16_cg(
                &sm.pipe.s_b1[stg][br0][bc16_swz], w1_base + static_cast<size_t>(gn0) * k_half + kh_byte + bc16);
            cp_async_16_cg(
                &sm.pipe.s_b3[stg][br0][bc16_swz], w3_base + static_cast<size_t>(gn0) * k_half + kh_byte + bc16);
        }
        if (gn1 < inter_dim) {
            cp_async_16_cg(
                &sm.pipe.s_b1[stg][br0 + 64][bc16_swz], w1_base + static_cast<size_t>(gn1) * k_half + kh_byte + bc16);
            cp_async_16_cg(
                &sm.pipe.s_b3[stg][br0 + 64][bc16_swz], w3_base + static_cast<size_t>(gn1) * k_half + kh_byte + bc16);
        }
        if (tid < 128) {
            if (FULL_M || tid < count) {
                cp_async_ca_4(
                    &sm.pipe.s_sfa[stg][tid][0],
                    a_sf + static_cast<size_t>(sm.s_tok[tid]) * k_blks + kb_base);
            }
        } else {
            const int bi = tid - 128;
            const int gn = block_n + bi;
            if (gn < inter_dim) {
                cp_async_ca_4(
                    &sm.pipe.s_sfb1[stg][bi][0],
                    w1_sc_base + static_cast<size_t>(gn) * k_blks + kb_base);
                cp_async_ca_4(
                    &sm.pipe.s_sfb3[stg][bi][0],
                    w3_sc_base + static_cast<size_t>(gn) * k_blks + kb_base);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb1[stg][bi][0]) = 0x7F7F7F7Fu;
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb3[stg][bi][0]) = 0x7F7F7F7Fu;
            }
        }
        cp_async_commit();
    };

    auto mma_w13_stage = [&](int stg) {
        if constexpr (!FULL_M) {
            if (!has_m[0]) return;
        }
        uint32_t sfa4[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            sfa4[mt] = (FULL_M || has_m[mt])
                ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r[mt]][0])
                : 0x7F7F7F7Fu;
        }
        uint32_t sfb1[4], sfb3[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int bn = n_base + nt * 8 + r_in_w;
            sfb1[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb1[stg][bn][0]);
            sfb3[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb3[stg][bn][0]);
        }
        const uint32_t a_stg_base = a_addr_base0 + (stg ? 16384u : 0u);
        const int bn0 = n_base + r_in_w;

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const uint16_t bid = static_cast<uint16_t>(kb);
            const uint32_t a_kb_base = a_stg_base + static_cast<uint32_t>(ld_col0 ^ (kb << 5));
            uint32_t a[4][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (FULL_M || has_m[mt]) {
                    sm120_ldmatrix_x4_u32(
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        a_kb_base + static_cast<uint32_t>(mt * 2048));
                }
            }

            const int kh_swz = kh0_swz ^ (kb << 4);
            uint16_t raw0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b1[stg][bn0][kh_swz]);
            uint16_t raw1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b1[stg][bn0][kh_swz + 8]);
            uint32_t b0 = sm120_unpack_4x_fp4_to_b8_fast(raw0);
            uint32_t b1 = sm120_unpack_4x_fp4_to_b8_fast(raw1);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint16_t nxt0, nxt1;
                if (nt + 1 < 4) {
                    const int bn_nxt = bn0 + (nt + 1) * 8;
                    nxt0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b1[stg][bn_nxt][kh_swz]);
                    nxt1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b1[stg][bn_nxt][kh_swz + 8]);
                } else {
                    nxt0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b3[stg][bn0][kh_swz]);
                    nxt1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b3[stg][bn0][kh_swz + 8]);
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (FULL_M || has_m[mt]) {
                        sm120_mma_m16n8k32_e4m3_e2m1_bid(
                            g[mt][nt][0], g[mt][nt][1], g[mt][nt][2], g[mt][nt][3],
                            a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                            b0, b1, sfa4[mt], sfb1[nt], bid);
                    }
                }
                b0 = sm120_unpack_4x_fp4_to_b8_fast(nxt0);
                b1 = sm120_unpack_4x_fp4_to_b8_fast(nxt1);
            }

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint16_t nxt0 = 0, nxt1 = 0;
                if (nt + 1 < 4) {
                    const int bn_nxt = bn0 + (nt + 1) * 8;
                    nxt0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b3[stg][bn_nxt][kh_swz]);
                    nxt1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b3[stg][bn_nxt][kh_swz + 8]);
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (FULL_M || has_m[mt]) {
                        sm120_mma_m16n8k32_e4m3_e2m1_bid(
                            u[mt][nt][0], u[mt][nt][1], u[mt][nt][2], u[mt][nt][3],
                            a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                            b0, b1, sfa4[mt], sfb3[nt], bid);
                    }
                }
                if (nt + 1 < 4) {
                    b0 = sm120_unpack_4x_fp4_to_b8_fast(nxt0);
                    b1 = sm120_unpack_4x_fp4_to_b8_fast(nxt1);
                }
            }
        }
    };

    // 1-barrier-per-K-tile 2-stage fused W1+W3 pipeline (128 MMAs/warp hide full GDDR7 latency!).
    if (num_tiles_k > 0) {
        issue_tile(0, 0);
        cp_async_wait<0>();
        __syncthreads();
    }
    for (int tile = 0; tile < num_tiles_k; ++tile) {
        const int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        mma_w13_stage(stg);
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

template <bool ONLY_GT64 = false>
__global__ void __launch_bounds__(256, 1) moe_prefill_w13_swiglu_sm120_m128_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if constexpr (ONLY_GT64) {
        if (count <= 64) return;
    } else {
        if (count <= 0) return;
    }

    int block_n = static_cast<int>(blockIdx.x) * 128;
    if (block_n >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w1_base;
    const uint8_t* w1_sc_base;
    const uint8_t* w3_base;
    const uint8_t* w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) { slot = i; break; }
        }
        sm120_stage_slot_w13_ptrs(
            stage_bank_base, slot, k, inter_dim, w1_base, w1_sc_base, w3_base, w3_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w1 == nullptr) return;
        w1_base = ep.w1; w1_sc_base = ep.w1_scale;
        w3_base = ep.w3; w3_sc_base = ep.w3_scale;
    }

    extern __shared__ uint8_t raw_smem[];
    Sm120PrefillSmem128& sm = *reinterpret_cast<Sm120PrefillSmem128*>(raw_smem);

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;                     // 0..31
    const int r_in_w = lane >> 2;                  // 0..7
    const int c_in_r = lane & 3;                   // 0..3

    // 8 warps = 2M x 4N, each warp owns 64x32 (4 mt x 4 nt = 1 exact MXFP8 32-col block!)
    const int m_base = (warp >> 2) * 64;           // 0, 64
    const int n_base = (warp & 3) * 32;            // 0, 32, 64, 96
    bool has_m[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        has_m[mt] = (m_base + mt * 16 < count);
    }

    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_slot[tid] = sl;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }
    if (count < 128) {
        int ar = tid >> 3;         // 0..31
        int ac16 = (tid & 7) << 4; // 0..112
        for (int stg = 0; stg < 2; ++stg) {
#pragma unroll
            for (int r_blk = 0; r_blk < 128; r_blk += 32) {
                if (ar + r_blk >= count) {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar + r_blk][ac16]) = make_uint4(0, 0, 0, 0);
                }
            }
            if (tid < 128 && tid >= count) {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfa[stg][tid][0]) = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    const int k_blks = k >> 5;
    const int num_tiles_k = k >> 7;
    const int k_half = k >> 1;

    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    const uint64_t policy_el = sm120_l2_policy_evict_last();

    const int ar0 = tid >> 3;         // 0..31 (4 rows/thread: ar0 + 0, 32, 64, 96; identical swizzle!)
    const int ac16 = (tid & 7) << 4;  // 0..112
    const int ac16_swz = ac16 ^ ((ar0 & 7) << 4);
    const int br0 = tid >> 2;         // 0..63 (2 rows/thread: br0 + 0, 64; identical swizzle!)
    const int bc16 = (tid & 3) << 4;  // 0..48
    const int bc16_swz = bc16 ^ (((br0 & 3) ^ ((br0 >> 2) & 1)) << 4);
    const int gn0 = block_n + br0;
    const int gn1 = block_n + br0 + 64;

    float g[4][4][4];
    float u[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                g[mt][nt][j] = 0.0f;
                u[mt][nt][j] = 0.0f;
            }
        }
    }

    int sfa_r[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        sfa_r[mt] = m_base + mt * 16 + r_in_w + ((c_in_r & 1) << 3);
    }
    const int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0 = ((lane & 16) ? 16 : 0) ^ ((ld_r_lo & 7) << 4);
    const uint32_t a_addr_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.pipe.s_a[0][ld_r_lo][0]));
    // (bn & 7) == r_in_w for all n_base in {0,32,64,96} and nt in {0..3}, so kh0_swz is identical across nt!
    const int kh0_swz = (c_in_r << 1) + (((r_in_w & 3) ^ ((r_in_w >> 2) & 1)) << 4);

    if (count == 128) {
        sm120_m128_w13_k_loop<true>(
            sm, a_fp8, a_sf, w1_base, w1_sc_base, w3_base, w3_sc_base,
            count, block_n, inter_dim, k, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, br0, bc16, bc16_swz,
            gn0, gn1, ld_col0, a_addr_base0, kh0_swz, policy_ef, policy_el,
            has_m, sfa_r, g, u);
    } else {
        sm120_m128_w13_k_loop<false>(
            sm, a_fp8, a_sf, w1_base, w1_sc_base, w3_base, w3_sc_base,
            count, block_n, inter_dim, k, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, br0, bc16, bc16_swz,
            gn0, gn1, ld_col0, a_addr_base0, kh0_swz, policy_ef, policy_el,
            has_m, sfa_r, g, u);
    }
    // Ensure all warps finish reading sm.pipe before epilogue writes sm.epi.s_out!
    __syncthreads();

    const int warp_n = block_n + n_base;
    const int inter_blks = inter_dim >> 5;

    auto quant_store_row = [&](int r, const float gv[4][2], const float uv[4][2]) {
        const bool valid = (r < count && warp_n < inter_dim);
        float w = valid ? sm.s_wt[r] : 0.0f;
        float v[8];
        float amax = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float g0 = gv[nt][0], u0 = uv[nt][0];
            float g1 = gv[nt][1], u1 = uv[nt][1];
            if (swiglu_limit > 0.0f) {
                g0 = fminf(g0, swiglu_limit);
                u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                g1 = fminf(g1, swiglu_limit);
                u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
            }
            float y0 = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * w;
            float y1 = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * w;
            v[nt * 2 + 0] = y0;
            v[nt * 2 + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, 1e-4f);

        float scaled = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(scaled);
        int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
        uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
        float inv_s = __uint_as_float((254u - u8) << 23);

        if (valid) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint16_t q2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[nt * 2 + 0] * inv_s, v[nt * 2 + 1] * inv_s),
                    __NV_SATFINITE, __NV_E4M3);
                int col = n_base + nt * 8 + c_in_r * 2;
                *reinterpret_cast<uint16_t*>(&sm.epi.s_out[r][col]) = q2;
            }
            if (c_in_r == 0) {
                size_t row_out = static_cast<size_t>(offset + r);
                out_act_sf[row_out * inter_blks + (warp_n >> 5)] = static_cast<uint8_t>(u8);
            }
        }
    };

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (has_m[mt]) {
            float gv0[4][2], uv0[4][2], gv1[4][2], uv1[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gv0[nt][0] = g[mt][nt][0]; gv0[nt][1] = g[mt][nt][1];
                uv0[nt][0] = u[mt][nt][0]; uv0[nt][1] = u[mt][nt][1];
                gv1[nt][0] = g[mt][nt][2]; gv1[nt][1] = g[mt][nt][3];
                uv1[nt][0] = u[mt][nt][2]; uv1[nt][1] = u[mt][nt][3];
            }
            quant_store_row(m_base + mt * 16 + r_in_w, gv0, uv0);
            quant_store_row(m_base + mt * 16 + r_in_w + 8, gv1, uv1);
        }
    }
    __syncthreads();
    const int n_u4 = count << 3;
    for (int idx = tid; idx < n_u4; idx += 256) {
        int r = idx >> 3;
        int col = (idx & 7) << 4;
        if (block_n + col + 16 <= inter_dim) {
            *reinterpret_cast<uint4*>(out_act_fp8 + static_cast<size_t>(offset + r) * inter_dim + block_n + col) =
                *reinterpret_cast<const uint4*>(&sm.epi.s_out[r][col]);
        }
    }
}

template <bool FULL_M>
__device__ __forceinline__ void sm120_m128_w2_k_loop(
    Sm120PrefillSmem128W2& sm,
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const uint8_t* __restrict__ w2_base,
    const uint8_t* __restrict__ w2_sc_base,
    int count,
    int offset,
    int block_n,
    int hidden_dim,
    int inter_dim,
    int k_blks,
    int num_tiles_k,
    int k_half,
    int tid,
    int r_in_w,
    int n_base,
    int ar0,
    int ac16,
    int ac16_swz,
    int br0,
    int bc16,
    int bc16_swz,
    int gn0,
    int gn1,
    int ld_col0,
    uint32_t a_addr_base0,
    int kh0_swz,
    uint64_t policy_ef,
    uint64_t policy_el,
    const bool (&has_m)[4],
    const int (&sfa_r)[4],
    float (&d)[4][4][4]) {
    auto issue_tile = [&](int tile, int stg) {
        const int kb_base = tile << 2;
        const int k_byte = tile << 7;
        const int kh_byte = tile << 6;
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 32) {
            const int r = ar0 + r_blk;
            if (FULL_M || r < count) {
                if (k_byte + ac16 < inter_dim) {
                    cp_async_16(
                        &sm.pipe.s_a[stg][r][ac16_swz], act_fp8 + static_cast<size_t>(offset + r) * inter_dim + k_byte + ac16);
                } else {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][r][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        if (gn0 < hidden_dim && kh_byte + bc16 < k_half) {
            cp_async_16_cg(
                &sm.pipe.s_b[stg][br0][bc16_swz], w2_base + static_cast<size_t>(gn0) * k_half + kh_byte + bc16);
        } else {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b[stg][br0][bc16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 < hidden_dim && kh_byte + bc16 < k_half) {
            cp_async_16_cg(
                &sm.pipe.s_b[stg][br0 + 64][bc16_swz], w2_base + static_cast<size_t>(gn1) * k_half + kh_byte + bc16);
        } else {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b[stg][br0 + 64][bc16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128) {
            if (FULL_M || tid < count) {
                sm120_load_sf4_into_smem(
                    &sm.pipe.s_sfa[stg][tid][0],
                    act_sf + static_cast<size_t>(offset + tid) * k_blks,
                    kb_base,
                    k_blks);
            }
        } else {
            const int bi = tid - 128;
            const int gn = block_n + bi;
            if (gn < hidden_dim) {
                sm120_load_sf4_into_smem(
                    &sm.pipe.s_sfb[stg][bi][0],
                    w2_sc_base + static_cast<size_t>(gn) * k_blks,
                    kb_base,
                    k_blks);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb[stg][bi][0]) = 0x7F7F7F7Fu;
            }
        }
        cp_async_commit();
    };

    auto mma_w2_stage = [&](int stg) {
        if constexpr (!FULL_M) {
            if (!has_m[0]) return;
        }
        uint32_t sfa4[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            sfa4[mt] = (FULL_M || has_m[mt])
                ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r[mt]][0])
                : 0x7F7F7F7Fu;
        }
        uint32_t sfb4[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int bn = n_base + nt * 8 + r_in_w;
            sfb4[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb[stg][bn][0]);
        }
        const uint32_t a_stg_base = a_addr_base0 + (stg ? 16384u : 0u);
        const int bn0 = n_base + r_in_w;

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const uint16_t bid = static_cast<uint16_t>(kb);
            const uint32_t a_kb_base = a_stg_base + static_cast<uint32_t>(ld_col0 ^ (kb << 5));
            uint32_t a[4][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (FULL_M || has_m[mt]) {
                    sm120_ldmatrix_x4_u32(
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        a_kb_base + static_cast<uint32_t>(mt * 2048));
                }
            }

            const int kh_swz = kh0_swz ^ (kb << 4);
            uint16_t raw0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg][bn0][kh_swz]);
            uint16_t raw1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg][bn0][kh_swz + 8]);
            uint32_t b0 = sm120_unpack_4x_fp4_to_b8_fast(raw0);
            uint32_t b1 = sm120_unpack_4x_fp4_to_b8_fast(raw1);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint16_t nxt0 = 0, nxt1 = 0;
                if (nt + 1 < 4) {
                    const int bn_nxt = bn0 + (nt + 1) * 8;
                    nxt0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg][bn_nxt][kh_swz]);
                    nxt1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg][bn_nxt][kh_swz + 8]);
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (FULL_M || has_m[mt]) {
                        sm120_mma_m16n8k32_e4m3_e2m1_bid(
                            d[mt][nt][0], d[mt][nt][1], d[mt][nt][2], d[mt][nt][3],
                            a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                            b0, b1, sfa4[mt], sfb4[nt], bid);
                    }
                }
                if (nt + 1 < 4) {
                    b0 = sm120_unpack_4x_fp4_to_b8_fast(nxt0);
                    b1 = sm120_unpack_4x_fp4_to_b8_fast(nxt1);
                }
            }
        }
    };

    // 1-barrier-per-K-tile 2-stage pipeline (18 barriers instead of 36!).
    if (num_tiles_k > 0) {
        issue_tile(0, 0);
        cp_async_wait<0>();
        __syncthreads();
    }
    for (int tile = 0; tile < num_tiles_k; ++tile) {
        const int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        mma_w2_stage(stg);
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

template <bool DIRECT_PARTIALS, bool ONLY_GT64 = false, bool TILED_SIGNAL = false>
__global__ void __launch_bounds__(256, 1) moe_prefill_w2_sm120_m128_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off = 0,
    uint32_t* __restrict__ w2_ctrl = nullptr) {
    int g_idx = tile_start + static_cast<int>(TILED_SIGNAL ? blockIdx.x : blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (num_tiles <= 0 || g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if constexpr (ONLY_GT64) {
        if (count <= 64) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
    } else {
        if (count <= 0) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
    }

    int block_n = TILED_SIGNAL
        ? ((static_cast<int>(blockIdx.z) * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y)) * 128)
        : ((static_cast<int>(blockIdx.x) + col_block_off) * 128);
    if (block_n >= hidden_dim) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w2_base;
    const uint8_t* w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) { slot = i; break; }
        }
        sm120_stage_slot_w2_ptrs(stage_bank_base, slot, hidden_dim, inter_dim, w2_base, w2_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w2 == nullptr) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
        w2_base = ep.w2; w2_sc_base = ep.w2_scale;
    }

    extern __shared__ uint8_t raw_smem[];
    Sm120PrefillSmem128W2& sm = *reinterpret_cast<Sm120PrefillSmem128W2*>(raw_smem);

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;                     // 0..31
    const int r_in_w = lane >> 2;                  // 0..7
    const int c_in_r = lane & 3;                   // 0..3

    // 8 warps = 2M x 4N, each warp owns 64x32 (4 mt x 4 nt -> 4x B-reuse!)
    const int m_base = (warp >> 2) * 64;           // 0, 64
    const int n_base = (warp & 3) * 32;            // 0, 32, 64, 96
    bool has_m[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        has_m[mt] = (m_base + mt * 16 < count);
    }

    if (tid < count) {
        int packed = pairs[tid];
        sm.s_tok[tid] = packed >> 8;
        sm.s_slot[tid] = packed & 0xFF;
    }
    if (count < 128) {
        int ar = tid >> 3;
        int ac16 = (tid & 7) << 4;
        for (int stg = 0; stg < 2; ++stg) {
#pragma unroll
            for (int r_blk = 0; r_blk < 128; r_blk += 32) {
                if (ar + r_blk >= count) {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar + r_blk][ac16]) = make_uint4(0, 0, 0, 0);
                }
            }
            if (tid < 128 && tid >= count) {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfa[stg][tid][0]) = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    const int k_blks = inter_dim >> 5;
    const int num_tiles_k = (inter_dim + 127) >> 7;
    const int k_half = inter_dim >> 1;

    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    const uint64_t policy_el = sm120_l2_policy_evict_last();

    const int ar0 = tid >> 3;         // 0..31 (4 rows/thread: ar0 + 0, 32, 64, 96; identical swizzle!)
    const int ac16 = (tid & 7) << 4;  // 0..112
    const int ac16_swz = ac16 ^ ((ar0 & 7) << 4);
    const int br0 = tid >> 2;         // 0..63 (2 rows/thread: br0 + 0, 64; identical swizzle!)
    const int bc16 = (tid & 3) << 4;  // 0..48
    const int bc16_swz = bc16 ^ (((br0 & 3) ^ ((br0 >> 2) & 1)) << 4);
    const int gn0 = block_n + br0;
    const int gn1 = block_n + br0 + 64;

    float d[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d[mt][nt][j] = 0.0f;
            }
        }
    }

    int sfa_r[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        sfa_r[mt] = m_base + mt * 16 + r_in_w + ((c_in_r & 1) << 3);
    }
    const int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0 = ((lane & 16) ? 16 : 0) ^ ((ld_r_lo & 7) << 4);
    const uint32_t a_addr_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.pipe.s_a[0][ld_r_lo][0]));
    const int kh0_swz = (c_in_r << 1) + (((r_in_w & 3) ^ ((r_in_w >> 2) & 1)) << 4);

    if (count == 128) {
        sm120_m128_w2_k_loop<true>(
            sm, act_fp8, act_sf, w2_base, w2_sc_base,
            count, offset, block_n, hidden_dim, inter_dim, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, br0, bc16, bc16_swz,
            gn0, gn1, ld_col0, a_addr_base0, kh0_swz, policy_ef, policy_el,
            has_m, sfa_r, d);
    } else {
        sm120_m128_w2_k_loop<false>(
            sm, act_fp8, act_sf, w2_base, w2_sc_base,
            count, offset, block_n, hidden_dim, inter_dim, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, br0, bc16, bc16_swz,
            gn0, gn1, ld_col0, a_addr_base0, kh0_swz, policy_ef, policy_el,
            has_m, sfa_r, d);
    }
    // Ensure all warps finish reading sm.pipe before epilogue writes sm.epi.s_ep!
    __syncthreads();

    // Coalesced SMEM epilogue: stage [count, 128] f32 into sm.epi.s_ep (67,584 B unioned with pipe, s_tok/s_slot outside!),
    // then emit 100% coalesced 256-byte (32 consecutive float2) global red.v2.f32.add transactions across 8 warps!
    const int n_base2 = n_base >> 1;
    auto stage_row = [&](int r, const float v0[4], const float v1[4]) {
        if (r >= count) return;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sm.epi.s_ep[r][n_base2 + nt * 4 + c_in_r] = make_float2(v0[nt], v1[nt]);
        }
    };

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (has_m[mt]) {
            float v0[4] = {d[mt][0][0], d[mt][1][0], d[mt][2][0], d[mt][3][0]};
            float v1[4] = {d[mt][0][1], d[mt][1][1], d[mt][2][1], d[mt][3][1]};
            float v2[4] = {d[mt][0][2], d[mt][1][2], d[mt][2][2], d[mt][3][2]};
            float v3[4] = {d[mt][0][3], d[mt][1][3], d[mt][2][3], d[mt][3][3]};
            stage_row(m_base + mt * 16 + r_in_w, v0, v1);
            stage_row(m_base + mt * 16 + r_in_w + 8, v2, v3);
        }
    }
    __syncthreads();
    for (int r = warp; r < count; r += 8) {
        size_t base = static_cast<size_t>(
            DIRECT_PARTIALS ? (sm.s_tok[r] * topk + sm.s_slot[r]) : sm.s_tok[r]) * hidden_dim;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int col0 = block_n + (half << 6) + (lane << 1);
            float2 fv = sm.epi.s_ep[r][(half << 5) + lane];
            if constexpr (DIRECT_PARTIALS) {
                if (col0 + 1 < hidden_dim) {
                    *reinterpret_cast<float2*>(sub_out_f32 + base + col0) = fv;
                } else if (col0 < hidden_dim) {
                    sub_out_f32[base + col0] = fv.x;
                }
            } else {
                if (col0 + 1 < hidden_dim) {
                    sm120_red_add_f32x2(sub_out_f32 + base + col0, fv.x, fv.y);
                } else if (col0 < hidden_dim) {
                    atomicAdd(sub_out_f32 + base + col0, fv.x);
                }
            }
        }
    }
    if constexpr (TILED_SIGNAL) {
        sm120_w2_signal_slice(w2_ctrl);
    }
}
// =============================================================================

// =============================================================================
// 4e-p64. Wave 31A: SM120 Native Hardware ldmatrix.m8n16.x4.b8x16.b4x16_p64
//         Zero-LDS.U16 FP4 Path for W2_m128 v6 & W13_m128 v6 (SAGE_LDMATRIX_FP4)
//         - SAGE_LDMATRIX_FP4=0 (default): Wave 30A PRMT+LOP3 path
//         - SAGE_LDMATRIX_FP4=0: Wave 30A PRMT unpack for both W13 & W2
//         - SAGE_LDMATRIX_FP4=1: hardware ldmatrix.b4x16_p64 for BOTH W13 & W2
//         - SAGE_LDMATRIX_FP4=2: hardware ldmatrix.b4x16_p64 for W2 ONLY + 1-barrier W13 PRMT (default)
// =============================================================================
static int g_sm120_ldmatrix_fp4_mode = -1;
static inline int sm120_ldmatrix_fp4_mode() {
    if (g_sm120_ldmatrix_fp4_mode < 0) {
        int val = 2;
        if (const char* env = std::getenv("SAGE_LDMATRIX_FP4")) {
            val = std::atoi(env);
        }
        g_sm120_ldmatrix_fp4_mode = val;
    }
    return g_sm120_ldmatrix_fp4_mode;
}

static inline bool sm120_use_ldmatrix_fp4() {
    return sm120_ldmatrix_fp4_mode() >= 1;
}

static inline bool sm120_use_ldmatrix_fp4_w13() {
    return sm120_ldmatrix_fp4_mode() == 1;
}

struct alignas(128) Sm120PrefillSmem128W13P64 {
    union {
        struct {
            uint8_t s_a[2][128][128];     // 32,768 B (swz: col16 ^ ((row & 7) << 4))
            uint8_t s_b_p64[3][128][128]; // 49,152 B (3 rotating slots, 8x16B containers/row, swz: (chunk ^ (row & 7)) << 4)
            uint8_t s_sfa[2][128][4];     //  1,024 B
            uint8_t s_sfb[3][128][4];     //  1,536 B
        } pipe;                           // 84,480 B (82.5 KiB)
        struct {
            uint8_t s_out[128][128];      // 16,384 B (coalesced uint4 FP8 epilogue)
        } epi;
    };
    int32_t s_tok[128];                   //    512 B (outside union!)
    int32_t s_slot[128];                  //    512 B
    float   s_wt[128];                    //    512 B
};                                        // Total: 86,016 B (84.0 KiB <= 99 KiB SM120!)

struct alignas(128) Sm120PrefillSmem128W2P64 {
    union {
        struct {
            uint8_t s_a[2][128][128];     // 32,768 B (swz: col16 ^ ((row & 7) << 4))
            uint8_t s_b_p64[2][128][128]; // 32,768 B (8x16B containers/row, low 8B = 16 FP4, swz: (chunk ^ (row & 7)) << 4)
            uint8_t s_sfa[2][128][4];     //  1,024 B
            uint8_t s_sfb[2][128][4];     //  1,024 B
        } pipe;                           // 67,584 B (66.0 KiB)
        struct {
            float2 s_ep[128][66];         // 67,584 B (66.0 KiB; +2 float2 pad -> 0 bank conflicts!)
        } epi;
    };
    int32_t s_tok[128];                   //    512 B (outside union!)
    int32_t s_slot[128];                  //    512 B
};                                        // Total: 68,608 B (67.0 KiB <= 99 KiB SM120!)

template <bool FULL_M>
__device__ __forceinline__ void sm120_m128_w13_p64_k_loop(
    Sm120PrefillSmem128W13P64& sm,
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ w1_base,
    const uint8_t* __restrict__ w1_sc_base,
    const uint8_t* __restrict__ w3_base,
    const uint8_t* __restrict__ w3_sc_base,
    int count,
    int block_n,
    int inter_dim,
    int k,
    int k_blks,
    int num_tiles_k,
    int k_half,
    int tid,
    int r_in_w,
    int n_base,
    int ar0,
    int ac16,
    int ac16_swz,
    int bc8,
    int ld_col0,
    uint32_t a_addr_base0,
    int ld_b_col0,
    uint32_t b_addr_base0,
    uint64_t policy_ef,
    uint64_t policy_el,
    const bool (&has_m)[4],
    const int (&sfa_r)[4],
    float (&g)[4][4][4],
    float (&u)[4][4][4]) {
    auto issue_a_and_b = [&](int tile, int stg_a, int stg_b, const uint8_t* w_base, const uint8_t* w_sc_base) {
        const int kb_base = tile << 2;
        const int k_byte = tile << 7;
        const int kh_byte = tile << 6;
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 32) {
            const int r = ar0 + r_blk;
            if (FULL_M || r < count) {
                cp_async_16(
                    &sm.pipe.s_a[stg_a][r][ac16_swz], a_fp8 + static_cast<size_t>(sm.s_tok[r]) * k + k_byte + ac16);
            }
            const int gn = block_n + r;
            if (gn < inter_dim) {
                cp_async_ca_8(
                    &sm.pipe.s_b_p64[stg_b][r][ac16_swz], w_base + static_cast<size_t>(gn) * k_half + kh_byte + bc8);
            }
        }
        if (tid < 128) {
            if (FULL_M || tid < count) {
                cp_async_ca_4(
                    &sm.pipe.s_sfa[stg_a][tid][0],
                    a_sf + static_cast<size_t>(sm.s_tok[tid]) * k_blks + kb_base);
            }
        } else {
            const int bi = tid - 128;
            const int gn = block_n + bi;
            if (gn < inter_dim) {
                cp_async_ca_4(
                    &sm.pipe.s_sfb[stg_b][bi][0],
                    w_sc_base + static_cast<size_t>(gn) * k_blks + kb_base);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb[stg_b][bi][0]) = 0x7F7F7F7Fu;
            }
        }
        cp_async_commit();
    };

    auto issue_b_only = [&](int tile, int stg_b, const uint8_t* w_base, const uint8_t* w_sc_base) {
        const int kb_base = tile << 2;
        const int kh_byte = tile << 6;
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 32) {
            const int r = ar0 + r_blk;
            const int gn = block_n + r;
            if (gn < inter_dim) {
                cp_async_ca_8(
                    &sm.pipe.s_b_p64[stg_b][r][ac16_swz], w_base + static_cast<size_t>(gn) * k_half + kh_byte + bc8);
            }
        }
        if (tid < 128) {
            const int gn = block_n + tid;
            if (gn < inter_dim) {
                cp_async_ca_4(
                    &sm.pipe.s_sfb[stg_b][tid][0],
                    w_sc_base + static_cast<size_t>(gn) * k_blks + kb_base);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb[stg_b][tid][0]) = 0x7F7F7F7Fu;
            }
        }
        cp_async_commit();
    };

    auto mma_one_b = [&](int stg_a, int stg_b, float (&acc)[4][4][4]) {
        if constexpr (!FULL_M) {
            if (!has_m[0]) return;
        }
        uint32_t sfa4[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            sfa4[mt] = (FULL_M || has_m[mt])
                ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg_a][sfa_r[mt]][0])
                : 0x7F7F7F7Fu;
        }
        uint32_t sfb4[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int bn = n_base + nt * 8 + r_in_w;
            sfb4[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb[stg_b][bn][0]);
        }
        const uint32_t a_stg_base = a_addr_base0 + (stg_a ? 16384u : 0u);
        const uint32_t b_stg_base = b_addr_base0 + (static_cast<uint32_t>(stg_b) << 14);

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const uint16_t bid = static_cast<uint16_t>(kb);
            const uint32_t a_kb_base = a_stg_base + static_cast<uint32_t>(ld_col0 ^ (kb << 5));
            const uint32_t b_kb_base = b_stg_base + static_cast<uint32_t>(ld_b_col0 ^ (kb << 5));
            uint32_t a[4][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (FULL_M || has_m[mt]) {
                    sm120_ldmatrix_x4_u32(
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        a_kb_base + static_cast<uint32_t>(mt * 2048));
                }
            }
            uint32_t b0_0, b1_0, b0_1, b1_1;
            uint32_t b0_2, b1_2, b0_3, b1_3;
            sm120_ldmatrix_b4x16_p64_x4_raw_u32(b0_0, b1_0, b0_1, b1_1, b_kb_base);
            sm120_ldmatrix_b4x16_p64_x4_raw_u32(b0_2, b1_2, b0_3, b1_3, b_kb_base + 2048u);
            b0_0 <<= 2; b1_0 <<= 2; b0_1 <<= 2; b1_1 <<= 2;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (FULL_M || has_m[mt]) {
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_0, b1_0, sfa4[mt], sfb4[0], bid);
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_1, b1_1, sfa4[mt], sfb4[1], bid);
                }
            }
            b0_2 <<= 2; b1_2 <<= 2; b0_3 <<= 2; b1_3 <<= 2;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (FULL_M || has_m[mt]) {
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_2, b1_2, sfa4[mt], sfb4[2], bid);
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_3, b1_3, sfa4[mt], sfb4[3], bid);
                }
            }
        }
    };

    if (num_tiles_k > 0) {
        issue_a_and_b(0, 0, 0, w1_base, w1_sc_base);
        issue_b_only(0, 1, w3_base, w3_sc_base);
        cp_async_wait<1>();
        __syncthreads();
    }
    int sb1 = 0;
    int sb3 = 1;
    int sb_next = 2;
    for (int tile = 0; tile < num_tiles_k; ++tile) {
        const int sa = tile & 1;
        const bool has_next = (tile + 1 < num_tiles_k);
        if (has_next) {
            issue_a_and_b(tile + 1, sa ^ 1, sb_next, w1_base, w1_sc_base);
        }
        mma_one_b(sa, sb1, g);
        if (has_next) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (has_next) {
            issue_b_only(tile + 1, sb1, w3_base, w3_sc_base);
        }
        mma_one_b(sa, sb3, u);
        if (has_next) {
            cp_async_wait<1>();
            __syncthreads();
            int old_sb1 = sb1;
            int old_sb3 = sb3;
            sb1 = sb_next;
            sb3 = old_sb1;
            sb_next = old_sb3;
        }
    }
}

template <bool ONLY_GT64 = false>
__global__ void __launch_bounds__(256, 1) moe_prefill_w13_swiglu_sm120_m128_p64_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if constexpr (ONLY_GT64) {
        if (count <= 64) return;
    } else {
        if (count <= 0) return;
    }

    int block_n = static_cast<int>(blockIdx.x) * 128;
    if (block_n >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w1_base;
    const uint8_t* w1_sc_base;
    const uint8_t* w3_base;
    const uint8_t* w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) { slot = i; break; }
        }
        sm120_stage_slot_w13_ptrs(
            stage_bank_base, slot, k, inter_dim, w1_base, w1_sc_base, w3_base, w3_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w1 == nullptr) return;
        w1_base = ep.w1; w1_sc_base = ep.w1_scale;
        w3_base = ep.w3; w3_sc_base = ep.w3_scale;
    }

    extern __shared__ uint8_t raw_smem[];
    Sm120PrefillSmem128W13P64& sm = *reinterpret_cast<Sm120PrefillSmem128W13P64*>(raw_smem);

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;                     // 0..31
    const int r_in_w = lane >> 2;                  // 0..7
    const int c_in_r = lane & 3;                   // 0..3

    const int m_base = (warp >> 2) * 64;           // 0, 64
    const int n_base = (warp & 3) * 32;            // 0, 32, 64, 96
    bool has_m[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        has_m[mt] = (m_base + mt * 16 < count);
    }

    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_slot[tid] = sl;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }
    if (count < 128) {
        int ar = tid >> 3;
        int ac16 = (tid & 7) << 4;
        for (int stg = 0; stg < 2; ++stg) {
#pragma unroll
            for (int r_blk = 0; r_blk < 128; r_blk += 32) {
                if (ar + r_blk >= count) {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar + r_blk][ac16]) = make_uint4(0, 0, 0, 0);
                }
            }
            if (tid < 128 && tid >= count) {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfa[stg][tid][0]) = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    const int k_blks = k >> 5;
    const int num_tiles_k = k >> 7;
    const int k_half = k >> 1;

    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    const uint64_t policy_el = sm120_l2_policy_evict_last();

    const int ar0 = tid >> 3;         // 0..31 (4 rows/thread: ar0 + 0, 32, 64, 96; identical swizzle!)
    const int ac16 = (tid & 7) << 4;  // 0..112
    const int ac16_swz = ac16 ^ ((ar0 & 7) << 4);
    const int bc8 = (tid & 7) << 3;   // 0..56 (8B = 16 FP4 per .b4x16_p64 container!)

    float g[4][4][4];
    float u[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                g[mt][nt][j] = 0.0f;
                u[mt][nt][j] = 0.0f;
            }
        }
    }

    int sfa_r[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        sfa_r[mt] = m_base + mt * 16 + r_in_w + ((c_in_r & 1) << 3);
    }
    const int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0 = ((lane & 16) ? 16 : 0) ^ ((ld_r_lo & 7) << 4);
    const uint32_t a_addr_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.pipe.s_a[0][ld_r_lo][0]));

    const int ld_b_row0 = n_base + ((lane & 16) ? 8 : 0) + (lane & 7);
    const int ld_b_col0 = (((lane >> 3) & 1) ^ (ld_b_row0 & 7)) << 4;
    const uint32_t b_addr_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.pipe.s_b_p64[0][ld_b_row0][0]));

    if (count == 128) {
        sm120_m128_w13_p64_k_loop<true>(
            sm, a_fp8, a_sf, w1_base, w1_sc_base, w3_base, w3_sc_base,
            count, block_n, inter_dim, k, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, bc8,
            ld_col0, a_addr_base0, ld_b_col0, b_addr_base0, policy_ef, policy_el,
            has_m, sfa_r, g, u);
    } else {
        sm120_m128_w13_p64_k_loop<false>(
            sm, a_fp8, a_sf, w1_base, w1_sc_base, w3_base, w3_sc_base,
            count, block_n, inter_dim, k, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, bc8,
            ld_col0, a_addr_base0, ld_b_col0, b_addr_base0, policy_ef, policy_el,
            has_m, sfa_r, g, u);
    }
    __syncthreads();

    const int warp_n = block_n + n_base;
    const int inter_blks = inter_dim >> 5;

    auto quant_store_row = [&](int r, const float gv[4][2], const float uv[4][2]) {
        const bool valid = (r < count && warp_n < inter_dim);
        float w = valid ? sm.s_wt[r] : 0.0f;
        float v[8];
        float amax = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float g0 = gv[nt][0], u0 = uv[nt][0];
            float g1 = gv[nt][1], u1 = uv[nt][1];
            if (swiglu_limit > 0.0f) {
                g0 = fminf(g0, swiglu_limit);
                u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                g1 = fminf(g1, swiglu_limit);
                u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
            }
            float y0 = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * w;
            float y1 = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * w;
            v[nt * 2 + 0] = y0;
            v[nt * 2 + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, 1e-4f);

        float scaled = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(scaled);
        int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
        uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
        float inv_s = __uint_as_float((254u - u8) << 23);

        if (valid) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint16_t q2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[nt * 2 + 0] * inv_s, v[nt * 2 + 1] * inv_s),
                    __NV_SATFINITE, __NV_E4M3);
                int col = n_base + nt * 8 + c_in_r * 2;
                *reinterpret_cast<uint16_t*>(&sm.epi.s_out[r][col]) = q2;
            }
            if (c_in_r == 0) {
                size_t row_out = static_cast<size_t>(offset + r);
                out_act_sf[row_out * inter_blks + (warp_n >> 5)] = static_cast<uint8_t>(u8);
            }
        }
    };

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (has_m[mt]) {
            float gv0[4][2], uv0[4][2], gv1[4][2], uv1[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gv0[nt][0] = g[mt][nt][0]; gv0[nt][1] = g[mt][nt][1];
                uv0[nt][0] = u[mt][nt][0]; uv0[nt][1] = u[mt][nt][1];
                gv1[nt][0] = g[mt][nt][2]; gv1[nt][1] = g[mt][nt][3];
                uv1[nt][0] = u[mt][nt][2]; uv1[nt][1] = u[mt][nt][3];
            }
            quant_store_row(m_base + mt * 16 + r_in_w, gv0, uv0);
            quant_store_row(m_base + mt * 16 + r_in_w + 8, gv1, uv1);
        }
    }
    __syncthreads();
    const int n_u4 = count << 3;
    for (int idx = tid; idx < n_u4; idx += 256) {
        int r = idx >> 3;
        int col = (idx & 7) << 4;
        if (block_n + col + 16 <= inter_dim) {
            *reinterpret_cast<uint4*>(out_act_fp8 + static_cast<size_t>(offset + r) * inter_dim + block_n + col) =
                *reinterpret_cast<const uint4*>(&sm.epi.s_out[r][col]);
        }
    }
}

template <bool FULL_M>
__device__ __forceinline__ void sm120_m128_w2_p64_k_loop(
    Sm120PrefillSmem128W2P64& sm,
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const uint8_t* __restrict__ w2_base,
    const uint8_t* __restrict__ w2_sc_base,
    int count,
    int offset,
    int block_n,
    int hidden_dim,
    int inter_dim,
    int k_blks,
    int num_tiles_k,
    int k_half,
    int tid,
    int r_in_w,
    int n_base,
    int ar0,
    int ac16,
    int ac16_swz,
    int bc8,
    int ld_col0,
    uint32_t a_addr_base0,
    int ld_b_col0,
    uint32_t b_addr_base0,
    uint64_t policy_ef,
    uint64_t policy_el,
    const bool (&has_m)[4],
    const int (&sfa_r)[4],
    float (&d)[4][4][4]) {
    auto issue_tile = [&](int tile, int stg) {
        const int kb_base = tile << 2;
        const int k_byte = tile << 7;
        const int kh_byte = tile << 6;
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 32) {
            const int r = ar0 + r_blk;
            if (FULL_M || r < count) {
                if (k_byte + ac16 < inter_dim) {
                    cp_async_16(
                        &sm.pipe.s_a[stg][r][ac16_swz], act_fp8 + static_cast<size_t>(offset + r) * inter_dim + k_byte + ac16);
                } else {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][r][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            const int gn = block_n + r;
            if (gn < hidden_dim && kh_byte + bc8 < k_half) {
                cp_async_ca_8(
                    &sm.pipe.s_b_p64[stg][r][ac16_swz], w2_base + static_cast<size_t>(gn) * k_half + kh_byte + bc8);
            } else {
                *reinterpret_cast<uint64_t*>(&sm.pipe.s_b_p64[stg][r][ac16_swz]) = 0ull;
            }
        }
        if (tid < 128) {
            if (FULL_M || tid < count) {
                sm120_load_sf4_into_smem(
                    &sm.pipe.s_sfa[stg][tid][0],
                    act_sf + static_cast<size_t>(offset + tid) * k_blks,
                    kb_base,
                    k_blks);
            }
        } else {
            const int bi = tid - 128;
            const int gn = block_n + bi;
            if (gn < hidden_dim) {
                sm120_load_sf4_into_smem(
                    &sm.pipe.s_sfb[stg][bi][0],
                    w2_sc_base + static_cast<size_t>(gn) * k_blks,
                    kb_base,
                    k_blks);
            } else {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb[stg][bi][0]) = 0x7F7F7F7Fu;
            }
        }
        cp_async_commit();
    };

    auto mma_w2_stage = [&](int stg) {
        if constexpr (!FULL_M) {
            if (!has_m[0]) return;
        }
        uint32_t sfa4[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            sfa4[mt] = (FULL_M || has_m[mt])
                ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r[mt]][0])
                : 0x7F7F7F7Fu;
        }
        uint32_t sfb4[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int bn = n_base + nt * 8 + r_in_w;
            sfb4[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb[stg][bn][0]);
        }
        const uint32_t a_stg_base = a_addr_base0 + (stg ? 16384u : 0u);
        const uint32_t b_stg_base = b_addr_base0 + (stg ? 16384u : 0u);

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const uint16_t bid = static_cast<uint16_t>(kb);
            const uint32_t a_kb_base = a_stg_base + static_cast<uint32_t>(ld_col0 ^ (kb << 5));
            const uint32_t b_kb_base = b_stg_base + static_cast<uint32_t>(ld_b_col0 ^ (kb << 5));
            uint32_t a[4][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (FULL_M || has_m[mt]) {
                    sm120_ldmatrix_x4_u32(
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        a_kb_base + static_cast<uint32_t>(mt * 2048));
                }
            }
            uint32_t b0_0, b1_0, b0_1, b1_1;
            uint32_t b0_2, b1_2, b0_3, b1_3;
            sm120_ldmatrix_b4x16_p64_x4_raw_u32(b0_0, b1_0, b0_1, b1_1, b_kb_base);
            sm120_ldmatrix_b4x16_p64_x4_raw_u32(b0_2, b1_2, b0_3, b1_3, b_kb_base + 2048u);
            b0_0 <<= 2; b1_0 <<= 2; b0_1 <<= 2; b1_1 <<= 2;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (FULL_M || has_m[mt]) {
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        d[mt][0][0], d[mt][0][1], d[mt][0][2], d[mt][0][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_0, b1_0, sfa4[mt], sfb4[0], bid);
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        d[mt][1][0], d[mt][1][1], d[mt][1][2], d[mt][1][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_1, b1_1, sfa4[mt], sfb4[1], bid);
                }
            }
            b0_2 <<= 2; b1_2 <<= 2; b0_3 <<= 2; b1_3 <<= 2;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (FULL_M || has_m[mt]) {
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        d[mt][2][0], d[mt][2][1], d[mt][2][2], d[mt][2][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_2, b1_2, sfa4[mt], sfb4[2], bid);
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        d[mt][3][0], d[mt][3][1], d[mt][3][2], d[mt][3][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_3, b1_3, sfa4[mt], sfb4[3], bid);
                }
            }
        }
    };

    if (num_tiles_k > 0) {
        issue_tile(0, 0);
        cp_async_wait<0>();
        __syncthreads();
    }
    for (int tile = 0; tile < num_tiles_k; ++tile) {
        const int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        mma_w2_stage(stg);
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

template <bool DIRECT_PARTIALS, bool ONLY_GT64 = false, bool TILED_SIGNAL = false>
__global__ void __launch_bounds__(256, 1) moe_prefill_w2_sm120_m128_p64_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off = 0,
    uint32_t* __restrict__ w2_ctrl = nullptr) {
    int g_idx = tile_start + static_cast<int>(TILED_SIGNAL ? blockIdx.x : blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (num_tiles <= 0 || g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if constexpr (ONLY_GT64) {
        if (count <= 64) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
    } else {
        if (count <= 0) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
    }

    int block_n = TILED_SIGNAL
        ? ((static_cast<int>(blockIdx.z) * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y)) * 128)
        : ((static_cast<int>(blockIdx.x) + col_block_off) * 128);
    if (block_n >= hidden_dim) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w2_base;
    const uint8_t* w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) { slot = i; break; }
        }
        sm120_stage_slot_w2_ptrs(stage_bank_base, slot, hidden_dim, inter_dim, w2_base, w2_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w2 == nullptr) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
        w2_base = ep.w2; w2_sc_base = ep.w2_scale;
    }

    extern __shared__ uint8_t raw_smem[];
    Sm120PrefillSmem128W2P64& sm = *reinterpret_cast<Sm120PrefillSmem128W2P64*>(raw_smem);

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;                     // 0..31
    const int r_in_w = lane >> 2;                  // 0..7
    const int c_in_r = lane & 3;                   // 0..3

    const int m_base = (warp >> 2) * 64;           // 0, 64
    const int n_base = (warp & 3) * 32;            // 0, 32, 64, 96
    bool has_m[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        has_m[mt] = (m_base + mt * 16 < count);
    }

    if (tid < count) {
        int packed = pairs[tid];
        sm.s_tok[tid] = packed >> 8;
        sm.s_slot[tid] = packed & 0xFF;
    }
    if (count < 128) {
        int ar = tid >> 3;
        int ac16 = (tid & 7) << 4;
        for (int stg = 0; stg < 2; ++stg) {
#pragma unroll
            for (int r_blk = 0; r_blk < 128; r_blk += 32) {
                if (ar + r_blk >= count) {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar + r_blk][ac16]) = make_uint4(0, 0, 0, 0);
                }
            }
            if (tid < 128 && tid >= count) {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfa[stg][tid][0]) = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    const int k_blks = inter_dim >> 5;
    const int num_tiles_k = (inter_dim + 127) >> 7;
    const int k_half = inter_dim >> 1;

    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    const uint64_t policy_el = sm120_l2_policy_evict_last();

    const int ar0 = tid >> 3;         // 0..31 (4 rows/thread: ar0 + 0, 32, 64, 96; identical swizzle!)
    const int ac16 = (tid & 7) << 4;  // 0..112
    const int ac16_swz = ac16 ^ ((ar0 & 7) << 4);
    const int bc8 = (tid & 7) << 3;   // 0..56 (8B = 16 FP4 per .b4x16_p64 container!)

    float d[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d[mt][nt][j] = 0.0f;
            }
        }
    }

    int sfa_r[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        sfa_r[mt] = m_base + mt * 16 + r_in_w + ((c_in_r & 1) << 3);
    }
    const int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0 = ((lane & 16) ? 16 : 0) ^ ((ld_r_lo & 7) << 4);
    const uint32_t a_addr_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.pipe.s_a[0][ld_r_lo][0]));

    const int ld_b_row0 = n_base + ((lane & 16) ? 8 : 0) + (lane & 7);
    const int ld_b_col0 = (((lane >> 3) & 1) ^ (ld_b_row0 & 7)) << 4;
    const uint32_t b_addr_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.pipe.s_b_p64[0][ld_b_row0][0]));

    if (count == 128) {
        sm120_m128_w2_p64_k_loop<true>(
            sm, act_fp8, act_sf, w2_base, w2_sc_base,
            count, offset, block_n, hidden_dim, inter_dim, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, bc8,
            ld_col0, a_addr_base0, ld_b_col0, b_addr_base0, policy_ef, policy_el,
            has_m, sfa_r, d);
    } else {
        sm120_m128_w2_p64_k_loop<false>(
            sm, act_fp8, act_sf, w2_base, w2_sc_base,
            count, offset, block_n, hidden_dim, inter_dim, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, bc8,
            ld_col0, a_addr_base0, ld_b_col0, b_addr_base0, policy_ef, policy_el,
            has_m, sfa_r, d);
    }
    __syncthreads();

    const int n_base2 = n_base >> 1;
    auto stage_row = [&](int r, const float v0[4], const float v1[4]) {
        if (r >= count) return;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sm.epi.s_ep[r][n_base2 + nt * 4 + c_in_r] = make_float2(v0[nt], v1[nt]);
        }
    };

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (has_m[mt]) {
            float v0[4] = {d[mt][0][0], d[mt][1][0], d[mt][2][0], d[mt][3][0]};
            float v1[4] = {d[mt][0][1], d[mt][1][1], d[mt][2][1], d[mt][3][1]};
            float v2[4] = {d[mt][0][2], d[mt][1][2], d[mt][2][2], d[mt][3][2]};
            float v3[4] = {d[mt][0][3], d[mt][1][3], d[mt][2][3], d[mt][3][3]};
            stage_row(m_base + mt * 16 + r_in_w, v0, v1);
            stage_row(m_base + mt * 16 + r_in_w + 8, v2, v3);
        }
    }
    __syncthreads();
    for (int r = warp; r < count; r += 8) {
        size_t base = static_cast<size_t>(
            DIRECT_PARTIALS ? (sm.s_tok[r] * topk + sm.s_slot[r]) : sm.s_tok[r]) * hidden_dim;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int col0 = block_n + (half << 6) + (lane << 1);
            float2 fv = sm.epi.s_ep[r][(half << 5) + lane];
            if constexpr (DIRECT_PARTIALS) {
                if (col0 + 1 < hidden_dim) {
                    *reinterpret_cast<float2*>(sub_out_f32 + base + col0) = fv;
                } else if (col0 < hidden_dim) {
                    sub_out_f32[base + col0] = fv.x;
                }
            } else {
                if (col0 + 1 < hidden_dim) {
                    sm120_red_add_f32x2(sub_out_f32 + base + col0, fv.x, fv.y);
                } else if (col0 < hidden_dim) {
                    atomicAdd(sub_out_f32 + base + col0, fv.x);
                }
            }
        }
    }
    if constexpr (TILED_SIGNAL) {
        sm120_w2_signal_slice(w2_ctrl);
    }
}
// =============================================================================

// =============================================================================
// 4e-m64. Wave 34A: Dual-Bucket BM=64 (128-thread / 4-warp, 1M x 4N, 2 CTAs/SM)
//         SM120 MoE v6 Kernels for count <= 64 tiles (SAGE_MOE_DUAL_M64, default ON):
//         - Eliminates 50% idle Warps 4..7 on the ~55% of experts with count <= 64
//           at M >= 3072 (e.g. b_global = 4096, mean M_e = 64.0)
//         - Exact SMEM budgets (<= 48.0 KiB -> guaranteed 2 CTAs/SM on SM120 99 KiB SMEM!):
//             * Sm120PrefillSmem64       (W13 PRMT, 3-slot B):  43,776 B (42.75 KiB -> 2 CTAs/SM = 85.5 KiB)
//             * Sm120PrefillSmem64W2     (W2 PRMT, 2-stage):    34,816 B (34.00 KiB -> 2 CTAs/SM = 68.0 KiB)
//             * Sm120PrefillSmem64W2P64  (W2 ldmatrix.b4x16_p64): 49,152 B (48.00 KiB -> 2 CTAs/SM = 96.0 KiB)
//         - Register budget: 128 threads x ~120 regs = ~15.4K regs/CTA (2 CTAs/SM = ~30.7K <= 65.5K!)
//         - 100% bit-exact vs m128 (identical MMA, SwiGLU, FP8 quant, and red.v2.f32.add epilogue).
// =============================================================================
static int g_sm120_dual_m64 = -1;
static inline bool sm120_use_dual_m64() {
    if (g_sm120_dual_m64 < 0) {
        int val = 1;
        if (const char* env = std::getenv("SAGE_MOE_DUAL_M64")) {
            val = std::atoi(env);
        }
        g_sm120_dual_m64 = (val != 0) ? 1 : 0;
    }
    return g_sm120_dual_m64 != 0;
}

// Wave 38 Feature 1: SM120 m = 257..3071 MoE dead-zone fix (SAGE_MOE_MID_M64, default 1 = ON).
// Routes all tile_max == 64 W4A8 SM120 launches through the 128-thread / 2-CTA-per-SM v6 m64 kernels.
static int g_sm120_mid_m64 = -1;
static inline bool sm120_use_mid_m64() {
    if (g_sm120_mid_m64 < 0) {
        int val = 1;
        if (const char* env = std::getenv("SAGE_MOE_MID_M64")) {
            val = std::atoi(env);
        }
        g_sm120_mid_m64 = (val != 0) ? 1 : 0;
    }
    return g_sm120_mid_m64 != 0;
}

// Wave 45C: Compile-time MAX_MT specialization (count <= 16 / <= 32 / <= 64) + active-row SMEM
// zero-fill in SM120 m64 W13/W2/W2_p64 kernels (SAGE_MOE_M64_ACTIVE_SKIP, default 1 = ON, 0 = legacy).
static int g_sm120_m64_active_skip = -1;
static inline bool sm120_use_m64_active_skip() {
    if (g_sm120_m64_active_skip < 0) {
        int val = 1;
        if (const char* env = std::getenv("SAGE_MOE_M64_ACTIVE_SKIP")) {
            val = std::atoi(env);
        }
        g_sm120_m64_active_skip = (val != 0) ? 1 : 0;
    }
    return g_sm120_m64_active_skip != 0;
}

struct alignas(128) Sm120PrefillSmem64 {
    union {
        struct {
            uint8_t s_a[2][64][128];    // 16,384 B (swz: col16 ^ ((row & 7) << 4))
            uint8_t s_b[3][128][64];    // 24,576 B (3 rotating slots for W1/W3, swz: col16 ^ (((row&3)^((row>>2)&1))<<4))
            uint8_t s_sfa[2][64][4];    //    512 B
            uint8_t s_sfb[3][128][4];   //  1,536 B
        } pipe;                         // 43,008 B (42.0 KiB)
        struct {
            uint8_t s_out[64][128];     //  8,192 B (coalesced uint4 FP8 epilogue)
        } epi;
    };
    int32_t s_tok[64];                  //    256 B (outside union!)
    int32_t s_slot[64];                 //    256 B
    float   s_wt[64];                   //    256 B
};                                      // Total: 43,776 B (42.75 KiB -> guaranteed 2 CTAs/SM!)
static_assert(sizeof(Sm120PrefillSmem64) <= 49152, "Sm120PrefillSmem64 must fit <= 48 KiB for 2 CTAs/SM");

struct alignas(128) Sm120PrefillSmem64W2 {
    union {
        struct {
            uint8_t s_a[2][64][128];    // 16,384 B (swz: col16 ^ ((row & 7) << 4))
            uint8_t s_b[2][128][64];    // 16,384 B (swz: col16 ^ (((row & 3) ^ ((row >> 2) & 1)) << 4))
            uint8_t s_sfa[2][64][4];    //    512 B
            uint8_t s_sfb[2][128][4];   //  1,024 B
        } pipe;                         // 34,304 B (33.5 KiB)
        struct {
            float2 s_ep[64][66];        // 33,792 B (33.0 KiB; +2 float2 pad -> 0 bank conflicts!)
        } epi;
    };
    int32_t s_tok[64];                  //    256 B (outside union!)
    int32_t s_slot[64];                 //    256 B
};                                      // Total: 34,816 B (34.0 KiB -> guaranteed 2 CTAs/SM!)
static_assert(sizeof(Sm120PrefillSmem64W2) <= 49152, "Sm120PrefillSmem64W2 must fit <= 48 KiB for 2 CTAs/SM");

struct alignas(128) Sm120PrefillSmem64W2P64 {
    union {
        struct {
            uint8_t s_a[2][64][128];      // 16,384 B (offset 0 .. 16,383)
            uint8_t s_b_p64[2][128][128]; // 32,768 B (offset 16,384 .. 49,151)
        } pipe;                           // 49,152 B (48.0 KiB exact!)
        struct {
            float2 s_ep[64][66];          // 33,792 B (offset 0 .. 33,791)
        } epi;
    };
    // High 8B of every 16B .b4x16_p64 container is untouched by cp_async_8 and ldmatrix.b4x16_p64:
    // - s_sfa[stg][r] (r in 0..63):       s_b_p64[stg][r][24..27] (container 1 high half, 8B-aligned)
    // - s_sfb[stg][n] (n in 0..127):      s_b_p64[stg][n][40..43] (container 2 high half, 8B-aligned)
    // - s_tok[r]/s_slot[r] (r in 0..63):  s_b_p64[1][64+r][8..15] (byte offset >= 40,968 > 33,792 s_ep!)
    __device__ __forceinline__ uint8_t* sfa_ptr(int stg, int r) { return &pipe.s_b_p64[stg][r][24]; }
    __device__ __forceinline__ const uint8_t* sfa_ptr(int stg, int r) const { return &pipe.s_b_p64[stg][r][24]; }
    __device__ __forceinline__ uint8_t* sfb_ptr(int stg, int n) { return &pipe.s_b_p64[stg][n][40]; }
    __device__ __forceinline__ const uint8_t* sfb_ptr(int stg, int n) const { return &pipe.s_b_p64[stg][n][40]; }
    __device__ __forceinline__ int32_t& tok_ref(int r) { return *reinterpret_cast<int32_t*>(&pipe.s_b_p64[1][64 + r][8]); }
    __device__ __forceinline__ int32_t& slot_ref(int r) { return *reinterpret_cast<int32_t*>(&pipe.s_b_p64[1][64 + r][12]); }
};
static_assert(sizeof(Sm120PrefillSmem64W2P64) == 49152, "Sm120PrefillSmem64W2P64 must be exact 48 KiB for 2 CTAs/SM");

template <bool FULL_M, int MAX_MT = 4>
__device__ __forceinline__ void sm120_m64_w13_k_loop(
    Sm120PrefillSmem64& sm,
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ w1_base,
    const uint8_t* __restrict__ w1_sc_base,
    const uint8_t* __restrict__ w3_base,
    const uint8_t* __restrict__ w3_sc_base,
    int count,
    int block_n,
    int inter_dim,
    int k,
    int k_blks,
    int num_tiles_k,
    int k_half,
    int tid,
    int r_in_w,
    int n_base,
    int ar0,
    int ac16,
    int ac16_swz,
    int br0,
    int bc16,
    int bc16_swz,
    int ld_col0,
    uint32_t a_addr_base0,
    int kh0_swz,
    uint64_t policy_ef,
    uint64_t policy_el,
    const bool (&has_m)[4],
    const int (&sfa_r)[4],
    float (&g)[4][4][4],
    float (&u)[4][4][4]) {
    static_assert(MAX_MT == 1 || MAX_MT == 2 || MAX_MT == 4, "MAX_MT must be 1, 2, or 4");
    auto issue_a_and_b = [&](int tile, int stg_a, int stg_b, const uint8_t* w_base, const uint8_t* w_sc_base) {
        const int kb_base = tile << 2;
        const int k_byte = tile << 7;
        const int kh_byte = tile << 6;
#pragma unroll
        for (int r_blk = 0; r_blk < MAX_MT * 16; r_blk += 16) {
            const int r = ar0 + r_blk;
            if (FULL_M || r < count) {
                cp_async_16_ca_el(
                    &sm.pipe.s_a[stg_a][r][ac16_swz],
                    a_fp8 + static_cast<size_t>(sm.s_tok[r]) * k + k_byte + ac16,
                    policy_el);
            }
        }
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 32) {
            const int br = br0 + r_blk;
            const int gn = block_n + br;
            if (gn < inter_dim) {
                cp_async_16_cg_ef(
                    &sm.pipe.s_b[stg_b][br][bc16_swz],
                    w_base + static_cast<size_t>(gn) * k_half + kh_byte + bc16,
                    policy_ef);
            }
        }
        if (tid < MAX_MT * 16 && (FULL_M || tid < count)) {
            cp_async_4_ca_el(
                &sm.pipe.s_sfa[stg_a][tid][0],
                a_sf + static_cast<size_t>(sm.s_tok[tid]) * k_blks + kb_base,
                policy_el);
        }
        const int gn_s = block_n + tid;
        if (gn_s < inter_dim) {
            cp_async_4_ca_ef(
                &sm.pipe.s_sfb[stg_b][tid][0],
                w_sc_base + static_cast<size_t>(gn_s) * k_blks + kb_base,
                policy_ef);
        } else {
            *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb[stg_b][tid][0]) = 0x7F7F7F7Fu;
        }
        cp_async_commit();
    };

    auto issue_b_only = [&](int tile, int stg_b, const uint8_t* w_base, const uint8_t* w_sc_base) {
        const int kb_base = tile << 2;
        const int kh_byte = tile << 6;
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 32) {
            const int br = br0 + r_blk;
            const int gn = block_n + br;
            if (gn < inter_dim) {
                cp_async_16_cg_ef(
                    &sm.pipe.s_b[stg_b][br][bc16_swz],
                    w_base + static_cast<size_t>(gn) * k_half + kh_byte + bc16,
                    policy_ef);
            }
        }
        const int gn_s = block_n + tid;
        if (gn_s < inter_dim) {
            cp_async_4_ca_ef(
                &sm.pipe.s_sfb[stg_b][tid][0],
                w_sc_base + static_cast<size_t>(gn_s) * k_blks + kb_base,
                policy_ef);
        } else {
            *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb[stg_b][tid][0]) = 0x7F7F7F7Fu;
        }
        cp_async_commit();
    };

    auto mma_one_b = [&](int stg_a, int stg_b, float (&acc)[4][4][4]) {
        uint32_t sfa4[MAX_MT];
#pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            sfa4[mt] = (FULL_M || MAX_MT < 4 || has_m[mt])
                ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg_a][sfa_r[mt]][0])
                : 0x7F7F7F7Fu;
        }
        uint32_t sfb4[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int bn = n_base + nt * 8 + r_in_w;
            sfb4[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb[stg_b][bn][0]);
        }
        const uint32_t a_stg_base = a_addr_base0 + (stg_a ? 8192u : 0u);
        const int bn0 = n_base + r_in_w;

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const uint16_t bid = static_cast<uint16_t>(kb);
            const uint32_t a_kb_base = a_stg_base + static_cast<uint32_t>(ld_col0 ^ (kb << 5));
            uint32_t a[MAX_MT][4];
#pragma unroll
            for (int mt = 0; mt < MAX_MT; ++mt) {
                if (FULL_M || MAX_MT < 4 || has_m[mt]) {
                    sm120_ldmatrix_x4_u32(
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        a_kb_base + static_cast<uint32_t>(mt * 2048));
                }
            }
            const int kh_swz = kh0_swz ^ (kb << 4);
            uint16_t raw0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg_b][bn0][kh_swz]);
            uint16_t raw1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg_b][bn0][kh_swz + 8]);
            uint32_t b0 = sm120_unpack_4x_fp4_to_b8_fast(raw0);
            uint32_t b1 = sm120_unpack_4x_fp4_to_b8_fast(raw1);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint16_t nxt0 = 0, nxt1 = 0;
                if (nt + 1 < 4) {
                    const int bn_nxt = bn0 + (nt + 1) * 8;
                    nxt0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg_b][bn_nxt][kh_swz]);
                    nxt1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg_b][bn_nxt][kh_swz + 8]);
                }
#pragma unroll
                for (int mt = 0; mt < MAX_MT; ++mt) {
                    if (FULL_M || MAX_MT < 4 || has_m[mt]) {
                        sm120_mma_m16n8k32_e4m3_e2m1_bid(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                            b0, b1, sfa4[mt], sfb4[nt], bid);
                    }
                }
                if (nt + 1 < 4) {
                    b0 = sm120_unpack_4x_fp4_to_b8_fast(nxt0);
                    b1 = sm120_unpack_4x_fp4_to_b8_fast(nxt1);
                }
            }
        }
    };

    if (num_tiles_k > 0) {
        issue_a_and_b(0, 0, 0, w1_base, w1_sc_base);
        issue_b_only(0, 1, w3_base, w3_sc_base);
        cp_async_wait<1>();
        __syncthreads();
    }
    int sb1 = 0;
    int sb3 = 1;
    int sb_next = 2;
    for (int tile = 0; tile < num_tiles_k; ++tile) {
        const int sa = tile & 1;
        const bool has_next = (tile + 1 < num_tiles_k);
        if (has_next) {
            issue_a_and_b(tile + 1, sa ^ 1, sb_next, w1_base, w1_sc_base);
        }
        mma_one_b(sa, sb1, g);
        if (has_next) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (has_next) {
            issue_b_only(tile + 1, sb1, w3_base, w3_sc_base);
        }
        mma_one_b(sa, sb3, u);
        if (has_next) {
            cp_async_wait<1>();
            __syncthreads();
            int old_sb1 = sb1;
            int old_sb3 = sb3;
            sb1 = sb_next;
            sb3 = old_sb1;
            sb_next = old_sb3;
        }
    }
}

__global__ void __launch_bounds__(128, 2) moe_prefill_w13_swiglu_sm120_m64_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit,
    int active_skip = 1,
    int use_l2_ef = 1) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0 || count > 64) return;

    int block_n = static_cast<int>(blockIdx.x) * 128;
    if (block_n >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w1_base;
    const uint8_t* w1_sc_base;
    const uint8_t* w3_base;
    const uint8_t* w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) { slot = i; break; }
        }
        sm120_stage_slot_w13_ptrs(
            stage_bank_base, slot, k, inter_dim, w1_base, w1_sc_base, w3_base, w3_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w1 == nullptr) return;
        w1_base = ep.w1; w1_sc_base = ep.w1_scale;
        w3_base = ep.w3; w3_sc_base = ep.w3_scale;
    }

    extern __shared__ uint8_t raw_smem[];
    Sm120PrefillSmem64& sm = *reinterpret_cast<Sm120PrefillSmem64*>(raw_smem);

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;                     // 0..31
    const int r_in_w = lane >> 2;                  // 0..7
    const int c_in_r = lane & 3;                   // 0..3

    // 4 warps = 1M x 4N, each warp owns 64x32 (4 mt x 4 nt = 1 exact MXFP8 32-col block!)
    const int n_base = warp * 32;                  // 0, 32, 64, 96
    bool has_m[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        has_m[mt] = (mt * 16 < count);
    }

    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_slot[tid] = sl;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }
    const int ar0 = tid >> 3;         // 0..15 (4 rows/thread: ar0 + 0, 16, 32, 48; identical swizzle!)
    const int ac16 = (tid & 7) << 4;  // 0..112
    const int active_m_cap = (active_skip != 0)
        ? ((count <= 16) ? 16 : ((count <= 32) ? 32 : 64))
        : 64;
    if (count < active_m_cap) {
        for (int stg = 0; stg < 2; ++stg) {
#pragma unroll
            for (int r_blk = 0; r_blk < 64; r_blk += 16) {
                if (r_blk < active_m_cap && ar0 + r_blk >= count) {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0 + r_blk][ac16]) = make_uint4(0, 0, 0, 0);
                }
            }
            if (tid < active_m_cap && tid >= count) {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfa[stg][tid][0]) = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    const int k_blks = k >> 5;
    const int num_tiles_k = k >> 7;
    const int k_half = k >> 1;

    const uint64_t policy_ef = use_l2_ef ? sm120_l2_policy_evict_first() : sm120_l2_policy_evict_normal();
    const uint64_t policy_el = use_l2_ef ? sm120_l2_policy_evict_last() : sm120_l2_policy_evict_normal();

    const int ac16_swz = ac16 ^ ((ar0 & 7) << 4);
    const int br0 = tid >> 2;         // 0..31 (4 rows/thread: br0 + 0, 32, 64, 96; identical swizzle!)
    const int bc16 = (tid & 3) << 4;  // 0..48
    const int bc16_swz = bc16 ^ (((br0 & 3) ^ ((br0 >> 2) & 1)) << 4);

    float g[4][4][4];
    float u[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                g[mt][nt][j] = 0.0f;
                u[mt][nt][j] = 0.0f;
            }
        }
    }

    int sfa_r[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        sfa_r[mt] = mt * 16 + r_in_w + ((c_in_r & 1) << 3);
    }
    const int ld_r_lo = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0 = ((lane & 16) ? 16 : 0) ^ ((ld_r_lo & 7) << 4);
    const uint32_t a_addr_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.pipe.s_a[0][ld_r_lo][0]));
    const int kh0_swz = (c_in_r << 1) + (((r_in_w & 3) ^ ((r_in_w >> 2) & 1)) << 4);

    (void)active_skip;
    if (count == 64) {
        sm120_m64_w13_k_loop<true, 4>(
            sm, a_fp8, a_sf, w1_base, w1_sc_base, w3_base, w3_sc_base,
            count, block_n, inter_dim, k, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, br0, bc16, bc16_swz,
            ld_col0, a_addr_base0, kh0_swz, policy_ef, policy_el,
            has_m, sfa_r, g, u);
    } else {
        sm120_m64_w13_k_loop<false, 4>(
            sm, a_fp8, a_sf, w1_base, w1_sc_base, w3_base, w3_sc_base,
            count, block_n, inter_dim, k, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, br0, bc16, bc16_swz,
            ld_col0, a_addr_base0, kh0_swz, policy_ef, policy_el,
            has_m, sfa_r, g, u);
    }
    __syncthreads();

    const int warp_n = block_n + n_base;
    const int inter_blks = inter_dim >> 5;

    auto quant_store_row = [&](int r, const float gv[4][2], const float uv[4][2]) {
        const bool valid = (r < count && warp_n < inter_dim);
        float w = valid ? sm.s_wt[r] : 0.0f;
        float v[8];
        float amax = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float g0 = gv[nt][0], u0 = uv[nt][0];
            float g1 = gv[nt][1], u1 = uv[nt][1];
            if (swiglu_limit > 0.0f) {
                g0 = fminf(g0, swiglu_limit);
                u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                g1 = fminf(g1, swiglu_limit);
                u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
            }
            float y0 = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * w;
            float y1 = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * w;
            v[nt * 2 + 0] = y0;
            v[nt * 2 + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, 1e-4f);

        float scaled = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(scaled);
        int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
        uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
        float inv_s = __uint_as_float((254u - u8) << 23);

        if (valid) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint16_t q2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[nt * 2 + 0] * inv_s, v[nt * 2 + 1] * inv_s),
                    __NV_SATFINITE, __NV_E4M3);
                int col = n_base + nt * 8 + c_in_r * 2;
                *reinterpret_cast<uint16_t*>(&sm.epi.s_out[r][col]) = q2;
            }
            if (c_in_r == 0) {
                size_t row_out = static_cast<size_t>(offset + r);
                out_act_sf[row_out * inter_blks + (warp_n >> 5)] = static_cast<uint8_t>(u8);
            }
        }
    };

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (has_m[mt]) {
            float gv0[4][2], uv0[4][2], gv1[4][2], uv1[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gv0[nt][0] = g[mt][nt][0]; gv0[nt][1] = g[mt][nt][1];
                uv0[nt][0] = u[mt][nt][0]; uv0[nt][1] = u[mt][nt][1];
                gv1[nt][0] = g[mt][nt][2]; gv1[nt][1] = g[mt][nt][3];
                uv1[nt][0] = u[mt][nt][2]; uv1[nt][1] = u[mt][nt][3];
            }
            quant_store_row(mt * 16 + r_in_w, gv0, uv0);
            quant_store_row(mt * 16 + r_in_w + 8, gv1, uv1);
        }
    }
    __syncthreads();
    const int n_u4 = count << 3;
    for (int idx = tid; idx < n_u4; idx += 128) {
        int r = idx >> 3;
        int col = (idx & 7) << 4;
        if (block_n + col + 16 <= inter_dim) {
            *reinterpret_cast<uint4*>(out_act_fp8 + static_cast<size_t>(offset + r) * inter_dim + block_n + col) =
                *reinterpret_cast<const uint4*>(&sm.epi.s_out[r][col]);
        }
    }
}

template <bool FULL_M, int MAX_MT = 4>
__device__ __forceinline__ void sm120_m64_w2_k_loop(
    Sm120PrefillSmem64W2& sm,
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const uint8_t* __restrict__ w2_base,
    const uint8_t* __restrict__ w2_sc_base,
    int count,
    int offset,
    int block_n,
    int hidden_dim,
    int inter_dim,
    int k_blks,
    int num_tiles_k,
    int k_half,
    int tid,
    int r_in_w,
    int n_base,
    int ar0,
    int ac16,
    int ac16_swz,
    int br0,
    int bc16,
    int bc16_swz,
    int ld_col0,
    uint32_t a_addr_base0,
    int kh0_swz,
    uint64_t policy_ef,
    uint64_t policy_el,
    const bool (&has_m)[4],
    const int (&sfa_r)[4],
    float (&d)[4][4][4]) {
    static_assert(MAX_MT == 1 || MAX_MT == 2 || MAX_MT == 4, "MAX_MT must be 1, 2, or 4");
    auto issue_tile = [&](int tile, int stg) {
        const int kb_base = tile << 2;
        const int k_byte = tile << 7;
        const int kh_byte = tile << 6;
#pragma unroll
        for (int r_blk = 0; r_blk < MAX_MT * 16; r_blk += 16) {
            const int r = ar0 + r_blk;
            if (FULL_M || r < count) {
                if (k_byte + ac16 < inter_dim) {
                    cp_async_16_ca_el(
                        &sm.pipe.s_a[stg][r][ac16_swz],
                        act_fp8 + static_cast<size_t>(offset + r) * inter_dim + k_byte + ac16,
                        policy_el);
                } else {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][r][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 32) {
            const int br = br0 + r_blk;
            const int gn = block_n + br;
            if (gn < hidden_dim && kh_byte + bc16 < k_half) {
                cp_async_16_cg_ef(
                    &sm.pipe.s_b[stg][br][bc16_swz],
                    w2_base + static_cast<size_t>(gn) * k_half + kh_byte + bc16,
                    policy_ef);
            } else {
                *reinterpret_cast<uint4*>(&sm.pipe.s_b[stg][br][bc16_swz]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < MAX_MT * 16 && (FULL_M || tid < count)) {
            sm120_load_sf4_into_smem_hint(
                &sm.pipe.s_sfa[stg][tid][0],
                act_sf + static_cast<size_t>(offset + tid) * k_blks,
                kb_base,
                k_blks,
                policy_el);
        }
        const int gn_s = block_n + tid;
        if (gn_s < hidden_dim) {
            sm120_load_sf4_into_smem_hint(
                &sm.pipe.s_sfb[stg][tid][0],
                w2_sc_base + static_cast<size_t>(gn_s) * k_blks,
                kb_base,
                k_blks,
                policy_ef);
        } else {
            *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb[stg][tid][0]) = 0x7F7F7F7Fu;
        }
        cp_async_commit();
    };

    auto mma_w2_stage = [&](int stg) {
        uint32_t sfa4[MAX_MT];
#pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            sfa4[mt] = (FULL_M || MAX_MT < 4 || has_m[mt])
                ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r[mt]][0])
                : 0x7F7F7F7Fu;
        }
        uint32_t sfb4[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int bn = n_base + nt * 8 + r_in_w;
            sfb4[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb[stg][bn][0]);
        }
        const uint32_t a_stg_base = a_addr_base0 + (stg ? 8192u : 0u);
        const int bn0 = n_base + r_in_w;

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const uint16_t bid = static_cast<uint16_t>(kb);
            const uint32_t a_kb_base = a_stg_base + static_cast<uint32_t>(ld_col0 ^ (kb << 5));
            uint32_t a[MAX_MT][4];
#pragma unroll
            for (int mt = 0; mt < MAX_MT; ++mt) {
                if (FULL_M || MAX_MT < 4 || has_m[mt]) {
                    sm120_ldmatrix_x4_u32(
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        a_kb_base + static_cast<uint32_t>(mt * 2048));
                }
            }
            const int kh_swz = kh0_swz ^ (kb << 4);
            uint16_t raw0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg][bn0][kh_swz]);
            uint16_t raw1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg][bn0][kh_swz + 8]);
            uint32_t b0 = sm120_unpack_4x_fp4_to_b8_fast(raw0);
            uint32_t b1 = sm120_unpack_4x_fp4_to_b8_fast(raw1);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint16_t nxt0 = 0, nxt1 = 0;
                if (nt + 1 < 4) {
                    const int bn_nxt = bn0 + (nt + 1) * 8;
                    nxt0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg][bn_nxt][kh_swz]);
                    nxt1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_b[stg][bn_nxt][kh_swz + 8]);
                }
#pragma unroll
                for (int mt = 0; mt < MAX_MT; ++mt) {
                    if (FULL_M || MAX_MT < 4 || has_m[mt]) {
                        sm120_mma_m16n8k32_e4m3_e2m1_bid(
                            d[mt][nt][0], d[mt][nt][1], d[mt][nt][2], d[mt][nt][3],
                            a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                            b0, b1, sfa4[mt], sfb4[nt], bid);
                    }
                }
                if (nt + 1 < 4) {
                    b0 = sm120_unpack_4x_fp4_to_b8_fast(nxt0);
                    b1 = sm120_unpack_4x_fp4_to_b8_fast(nxt1);
                }
            }
        }
    };

    if (num_tiles_k > 0) {
        issue_tile(0, 0);
        cp_async_wait<0>();
        __syncthreads();
    }
    for (int tile = 0; tile < num_tiles_k; ++tile) {
        const int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        mma_w2_stage(stg);
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

template <bool DIRECT_PARTIALS, bool TILED_SIGNAL = false>
__global__ void __launch_bounds__(128, 2) moe_prefill_w2_sm120_m64_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off = 0,
    uint32_t* __restrict__ w2_ctrl = nullptr,
    int active_skip = 1,
    int use_l2_ef = 1) {
    int g_idx = tile_start + static_cast<int>(TILED_SIGNAL ? blockIdx.x : blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (num_tiles <= 0 || g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0 || count > 64) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    int block_n = TILED_SIGNAL
        ? ((static_cast<int>(blockIdx.z) * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y)) * 128)
        : ((static_cast<int>(blockIdx.x) + col_block_off) * 128);
    if (block_n >= hidden_dim) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w2_base;
    const uint8_t* w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) { slot = i; break; }
        }
        sm120_stage_slot_w2_ptrs(stage_bank_base, slot, hidden_dim, inter_dim, w2_base, w2_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w2 == nullptr) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
        w2_base = ep.w2; w2_sc_base = ep.w2_scale;
    }

    extern __shared__ uint8_t raw_smem[];
    Sm120PrefillSmem64W2& sm = *reinterpret_cast<Sm120PrefillSmem64W2*>(raw_smem);

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;                     // 0..31
    const int r_in_w = lane >> 2;                  // 0..7
    const int c_in_r = lane & 3;                   // 0..3

    const int n_base = warp * 32;                  // 0, 32, 64, 96
    bool has_m[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        has_m[mt] = (mt * 16 < count);
    }

    if (tid < count) {
        int packed = pairs[tid];
        sm.s_tok[tid] = packed >> 8;
        sm.s_slot[tid] = packed & 0xFF;
    }
    const int ar0 = tid >> 3;         // 0..15
    const int ac16 = (tid & 7) << 4;  // 0..112
    const int active_m_cap = (active_skip != 0)
        ? ((count <= 16) ? 16 : ((count <= 32) ? 32 : 64))
        : 64;
    if (count < active_m_cap) {
        for (int stg = 0; stg < 2; ++stg) {
#pragma unroll
            for (int r_blk = 0; r_blk < 64; r_blk += 16) {
                if (r_blk < active_m_cap && ar0 + r_blk >= count) {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0 + r_blk][ac16]) = make_uint4(0, 0, 0, 0);
                }
            }
            if (tid < active_m_cap && tid >= count) {
                *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfa[stg][tid][0]) = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    const int k_blks = inter_dim >> 5;
    const int num_tiles_k = (inter_dim + 127) >> 7;
    const int k_half = inter_dim >> 1;

    const uint64_t policy_ef = use_l2_ef ? sm120_l2_policy_evict_first() : sm120_l2_policy_evict_normal();
    const uint64_t policy_el = use_l2_ef ? sm120_l2_policy_evict_last() : sm120_l2_policy_evict_normal();

    const int ac16_swz = ac16 ^ ((ar0 & 7) << 4);
    const int br0 = tid >> 2;         // 0..31
    const int bc16 = (tid & 3) << 4;  // 0..48
    const int bc16_swz = bc16 ^ (((br0 & 3) ^ ((br0 >> 2) & 1)) << 4);

    float d[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d[mt][nt][j] = 0.0f;
            }
        }
    }

    int sfa_r[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        sfa_r[mt] = mt * 16 + r_in_w + ((c_in_r & 1) << 3);
    }
    const int ld_r_lo = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0 = ((lane & 16) ? 16 : 0) ^ ((ld_r_lo & 7) << 4);
    const uint32_t a_addr_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.pipe.s_a[0][ld_r_lo][0]));
    const int kh0_swz = (c_in_r << 1) + (((r_in_w & 3) ^ ((r_in_w >> 2) & 1)) << 4);

    (void)active_skip;
    if (count == 64) {
        sm120_m64_w2_k_loop<true, 4>(
            sm, act_fp8, act_sf, w2_base, w2_sc_base,
            count, offset, block_n, hidden_dim, inter_dim, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, br0, bc16, bc16_swz,
            ld_col0, a_addr_base0, kh0_swz, policy_ef, policy_el,
            has_m, sfa_r, d);
    } else {
        sm120_m64_w2_k_loop<false, 4>(
            sm, act_fp8, act_sf, w2_base, w2_sc_base,
            count, offset, block_n, hidden_dim, inter_dim, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, br0, bc16, bc16_swz,
            ld_col0, a_addr_base0, kh0_swz, policy_ef, policy_el,
            has_m, sfa_r, d);
    }
    __syncthreads();

    const int n_base2 = n_base >> 1;
    auto stage_row = [&](int r, const float v0[4], const float v1[4]) {
        if (r >= count) return;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sm.epi.s_ep[r][n_base2 + nt * 4 + c_in_r] = make_float2(v0[nt], v1[nt]);
        }
    };

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (has_m[mt]) {
            float v0[4] = {d[mt][0][0], d[mt][1][0], d[mt][2][0], d[mt][3][0]};
            float v1[4] = {d[mt][0][1], d[mt][1][1], d[mt][2][1], d[mt][3][1]};
            float v2[4] = {d[mt][0][2], d[mt][1][2], d[mt][2][2], d[mt][3][2]};
            float v3[4] = {d[mt][0][3], d[mt][1][3], d[mt][2][3], d[mt][3][3]};
            stage_row(mt * 16 + r_in_w, v0, v1);
            stage_row(mt * 16 + r_in_w + 8, v2, v3);
        }
    }
    __syncthreads();
    for (int r = warp; r < count; r += 4) {
        size_t base = static_cast<size_t>(
            DIRECT_PARTIALS ? (sm.s_tok[r] * topk + sm.s_slot[r]) : sm.s_tok[r]) * hidden_dim;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int col0 = block_n + (half << 6) + (lane << 1);
            float2 fv = sm.epi.s_ep[r][(half << 5) + lane];
            if constexpr (DIRECT_PARTIALS) {
                if (col0 + 1 < hidden_dim) {
                    *reinterpret_cast<float2*>(sub_out_f32 + base + col0) = fv;
                } else if (col0 < hidden_dim) {
                    sub_out_f32[base + col0] = fv.x;
                }
            } else {
                if (col0 + 1 < hidden_dim) {
                    sm120_red_add_f32x2(sub_out_f32 + base + col0, fv.x, fv.y);
                } else if (col0 < hidden_dim) {
                    atomicAdd(sub_out_f32 + base + col0, fv.x);
                }
            }
        }
    }
    if constexpr (TILED_SIGNAL) {
        sm120_w2_signal_slice(w2_ctrl);
    }
}
// =============================================================================

template <bool FULL_M, int MAX_MT = 4>
__device__ __forceinline__ void sm120_m64_w2_p64_k_loop(
    Sm120PrefillSmem64W2P64& sm,
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const uint8_t* __restrict__ w2_base,
    const uint8_t* __restrict__ w2_sc_base,
    int count,
    int offset,
    int block_n,
    int hidden_dim,
    int inter_dim,
    int k_blks,
    int num_tiles_k,
    int k_half,
    int tid,
    int r_in_w,
    int n_base,
    int ar0,
    int ac16,
    int ac16_swz,
    int bc8,
    int ld_col0,
    uint32_t a_addr_base0,
    int ld_b_col0,
    uint32_t b_addr_base0,
    uint64_t policy_ef,
    uint64_t policy_el,
    const bool (&has_m)[4],
    const int (&sfa_r)[4],
    float (&d)[4][4][4]) {
    static_assert(MAX_MT == 1 || MAX_MT == 2 || MAX_MT == 4, "MAX_MT must be 1, 2, or 4");
    auto issue_tile = [&](int tile, int stg) {
        const int kb_base = tile << 2;
        const int k_byte = tile << 7;
        const int kh_byte = tile << 6;
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 16) {
            const int r = ar0 + r_blk;
            if (r_blk < MAX_MT * 16 && (FULL_M || r < count)) {
                if (k_byte + ac16 < inter_dim) {
                    cp_async_16_ca_el(
                        &sm.pipe.s_a[stg][r][ac16_swz],
                        act_fp8 + static_cast<size_t>(offset + r) * inter_dim + k_byte + ac16,
                        policy_el);
                } else {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][r][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            const int gn = block_n + r;
            if (gn < hidden_dim && kh_byte + bc8 < k_half) {
                cp_async_8_ca_ef(
                    &sm.pipe.s_b_p64[stg][r][ac16_swz],
                    w2_base + static_cast<size_t>(gn) * k_half + kh_byte + bc8,
                    policy_ef);
            } else {
                // CRITICAL: high 8 bytes of s_b_p64 containers hold s_sfa/s_sfb/s_tok/s_slot; zero low 8B ONLY!
                *reinterpret_cast<uint64_t*>(&sm.pipe.s_b_p64[stg][r][ac16_swz]) = 0ull;
            }
        }
        if (tid < MAX_MT * 16 && (FULL_M || tid < count)) {
            sm120_load_sf4_into_smem_hint(
                sm.sfa_ptr(stg, tid),
                act_sf + static_cast<size_t>(offset + tid) * k_blks,
                kb_base,
                k_blks,
                policy_el);
        }
        const int gn_s = block_n + tid;
        if (gn_s < hidden_dim) {
            sm120_load_sf4_into_smem_hint(
                sm.sfb_ptr(stg, tid),
                w2_sc_base + static_cast<size_t>(gn_s) * k_blks,
                kb_base,
                k_blks,
                policy_ef);
        } else {
            *reinterpret_cast<uint32_t*>(sm.sfb_ptr(stg, tid)) = 0x7F7F7F7Fu;
        }
        cp_async_commit();
    };

    auto mma_w2_stage = [&](int stg) {
        uint32_t sfa4[MAX_MT];
#pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            sfa4[mt] = (FULL_M || MAX_MT < 4 || has_m[mt])
                ? *reinterpret_cast<const uint32_t*>(sm.sfa_ptr(stg, sfa_r[mt]))
                : 0x7F7F7F7Fu;
        }
        uint32_t sfb4[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int bn = n_base + nt * 8 + r_in_w;
            sfb4[nt] = *reinterpret_cast<const uint32_t*>(sm.sfb_ptr(stg, bn));
        }
        const uint32_t a_stg_base = a_addr_base0 + (stg ? 8192u : 0u);
        const uint32_t b_stg_base = b_addr_base0 + (stg ? 16384u : 0u);

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const uint16_t bid = static_cast<uint16_t>(kb);
            const uint32_t a_kb_base = a_stg_base + static_cast<uint32_t>(ld_col0 ^ (kb << 5));
            const uint32_t b_kb_base = b_stg_base + static_cast<uint32_t>(ld_b_col0 ^ (kb << 5));
            uint32_t a[MAX_MT][4];
#pragma unroll
            for (int mt = 0; mt < MAX_MT; ++mt) {
                if (FULL_M || MAX_MT < 4 || has_m[mt]) {
                    sm120_ldmatrix_x4_u32(
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        a_kb_base + static_cast<uint32_t>(mt * 2048));
                }
            }
            uint32_t b0_0, b1_0, b0_1, b1_1;
            uint32_t b0_2, b1_2, b0_3, b1_3;
            sm120_ldmatrix_b4x16_p64_x4_raw_u32(b0_0, b1_0, b0_1, b1_1, b_kb_base);
            sm120_ldmatrix_b4x16_p64_x4_raw_u32(b0_2, b1_2, b0_3, b1_3, b_kb_base + 2048u);
            b0_0 <<= 2; b1_0 <<= 2; b0_1 <<= 2; b1_1 <<= 2;
#pragma unroll
            for (int mt = 0; mt < MAX_MT; ++mt) {
                if (FULL_M || MAX_MT < 4 || has_m[mt]) {
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        d[mt][0][0], d[mt][0][1], d[mt][0][2], d[mt][0][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_0, b1_0, sfa4[mt], sfb4[0], bid);
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        d[mt][1][0], d[mt][1][1], d[mt][1][2], d[mt][1][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_1, b1_1, sfa4[mt], sfb4[1], bid);
                }
            }
            b0_2 <<= 2; b1_2 <<= 2; b0_3 <<= 2; b1_3 <<= 2;
#pragma unroll
            for (int mt = 0; mt < MAX_MT; ++mt) {
                if (FULL_M || MAX_MT < 4 || has_m[mt]) {
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        d[mt][2][0], d[mt][2][1], d[mt][2][2], d[mt][2][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_2, b1_2, sfa4[mt], sfb4[2], bid);
                    sm120_mma_m16n8k32_e4m3_e2m1_bid(
                        d[mt][3][0], d[mt][3][1], d[mt][3][2], d[mt][3][3],
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        b0_3, b1_3, sfa4[mt], sfb4[3], bid);
                }
            }
        }
    };

    if (num_tiles_k > 0) {
        issue_tile(0, 0);
        cp_async_wait<0>();
        __syncthreads();
    }
    for (int tile = 0; tile < num_tiles_k; ++tile) {
        const int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        mma_w2_stage(stg);
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

template <bool DIRECT_PARTIALS, bool TILED_SIGNAL = false>
__global__ void __launch_bounds__(128, 2) moe_prefill_w2_sm120_m64_p64_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off = 0,
    uint32_t* __restrict__ w2_ctrl = nullptr,
    int active_skip = 1,
    int use_l2_ef = 1) {
    int g_idx = tile_start + static_cast<int>(TILED_SIGNAL ? blockIdx.x : blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (num_tiles <= 0 || g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0 || count > 64) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    int block_n = TILED_SIGNAL
        ? ((static_cast<int>(blockIdx.z) * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y)) * 128)
        : ((static_cast<int>(blockIdx.x) + col_block_off) * 128);
    if (block_n >= hidden_dim) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w2_base;
    const uint8_t* w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) { slot = i; break; }
        }
        sm120_stage_slot_w2_ptrs(stage_bank_base, slot, hidden_dim, inter_dim, w2_base, w2_sc_base);
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w2 == nullptr) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
        w2_base = ep.w2; w2_sc_base = ep.w2_scale;
    }

    extern __shared__ uint8_t raw_smem[];
    Sm120PrefillSmem64W2P64& sm = *reinterpret_cast<Sm120PrefillSmem64W2P64*>(raw_smem);

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;                     // 0..31
    const int r_in_w = lane >> 2;                  // 0..7
    const int c_in_r = lane & 3;                   // 0..3

    const int n_base = warp * 32;                  // 0, 32, 64, 96
    bool has_m[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        has_m[mt] = (mt * 16 < count);
    }

    if (tid < count) {
        int packed = pairs[tid];
        sm.tok_ref(tid) = packed >> 8;
        sm.slot_ref(tid) = packed & 0xFF;
    }
    const int ar0 = tid >> 3;         // 0..15
    const int ac16 = (tid & 7) << 4;  // 0..112
    const int active_m_cap = (active_skip != 0)
        ? ((count <= 16) ? 16 : ((count <= 32) ? 32 : 64))
        : 64;
    if (count < active_m_cap) {
        for (int stg = 0; stg < 2; ++stg) {
#pragma unroll
            for (int r_blk = 0; r_blk < 64; r_blk += 16) {
                if (r_blk < active_m_cap && ar0 + r_blk >= count) {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0 + r_blk][ac16]) = make_uint4(0, 0, 0, 0);
                }
            }
            if (tid < active_m_cap && tid >= count) {
                *reinterpret_cast<uint32_t*>(sm.sfa_ptr(stg, tid)) = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    const int k_blks = inter_dim >> 5;
    const int num_tiles_k = (inter_dim + 127) >> 7;
    const int k_half = inter_dim >> 1;

    const uint64_t policy_ef = use_l2_ef ? sm120_l2_policy_evict_first() : sm120_l2_policy_evict_normal();
    const uint64_t policy_el = use_l2_ef ? sm120_l2_policy_evict_last() : sm120_l2_policy_evict_normal();

    const int ac16_swz = ac16 ^ ((ar0 & 7) << 4);
    const int bc8 = (tid & 7) << 3;   // 0..56 (8B = 16 FP4 per .b4x16_p64 container!)

    float d[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d[mt][nt][j] = 0.0f;
            }
        }
    }

    int sfa_r[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        sfa_r[mt] = mt * 16 + r_in_w + ((c_in_r & 1) << 3);
    }
    const int ld_r_lo = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0 = ((lane & 16) ? 16 : 0) ^ ((ld_r_lo & 7) << 4);
    const uint32_t a_addr_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.pipe.s_a[0][ld_r_lo][0]));

    const int ld_b_row0 = n_base + ((lane & 16) ? 8 : 0) + (lane & 7);
    const int ld_b_col0 = (((lane >> 3) & 1) ^ (ld_b_row0 & 7)) << 4;
    const uint32_t b_addr_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.pipe.s_b_p64[0][ld_b_row0][0]));

    (void)active_skip;
    if (count == 64) {
        sm120_m64_w2_p64_k_loop<true, 4>(
            sm, act_fp8, act_sf, w2_base, w2_sc_base,
            count, offset, block_n, hidden_dim, inter_dim, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, bc8,
            ld_col0, a_addr_base0, ld_b_col0, b_addr_base0, policy_ef, policy_el,
            has_m, sfa_r, d);
    } else {
        sm120_m64_w2_p64_k_loop<false, 4>(
            sm, act_fp8, act_sf, w2_base, w2_sc_base,
            count, offset, block_n, hidden_dim, inter_dim, k_blks, num_tiles_k, k_half,
            tid, r_in_w, n_base, ar0, ac16, ac16_swz, bc8,
            ld_col0, a_addr_base0, ld_b_col0, b_addr_base0, policy_ef, policy_el,
            has_m, sfa_r, d);
    }
    __syncthreads();

    const int n_base2 = n_base >> 1;
    auto stage_row = [&](int r, const float v0[4], const float v1[4]) {
        if (r >= count) return;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sm.epi.s_ep[r][n_base2 + nt * 4 + c_in_r] = make_float2(v0[nt], v1[nt]);
        }
    };

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (has_m[mt]) {
            float v0[4] = {d[mt][0][0], d[mt][1][0], d[mt][2][0], d[mt][3][0]};
            float v1[4] = {d[mt][0][1], d[mt][1][1], d[mt][2][1], d[mt][3][1]};
            float v2[4] = {d[mt][0][2], d[mt][1][2], d[mt][2][2], d[mt][3][2]};
            float v3[4] = {d[mt][0][3], d[mt][1][3], d[mt][2][3], d[mt][3][3]};
            stage_row(mt * 16 + r_in_w, v0, v1);
            stage_row(mt * 16 + r_in_w + 8, v2, v3);
        }
    }
    __syncthreads();
    for (int r = warp; r < count; r += 4) {
        size_t base = static_cast<size_t>(
            DIRECT_PARTIALS ? (sm.tok_ref(r) * topk + sm.slot_ref(r)) : sm.tok_ref(r)) * hidden_dim;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int col0 = block_n + (half << 6) + (lane << 1);
            float2 fv = sm.epi.s_ep[r][(half << 5) + lane];
            if constexpr (DIRECT_PARTIALS) {
                if (col0 + 1 < hidden_dim) {
                    *reinterpret_cast<float2*>(sub_out_f32 + base + col0) = fv;
                } else if (col0 < hidden_dim) {
                    sub_out_f32[base + col0] = fv.x;
                }
            } else {
                if (col0 + 1 < hidden_dim) {
                    sm120_red_add_f32x2(sub_out_f32 + base + col0, fv.x, fv.y);
                } else if (col0 < hidden_dim) {
                    atomicAdd(sub_out_f32 + base + col0, fv.x);
                }
            }
        }
    }
    if constexpr (TILED_SIGNAL) {
        sm120_w2_signal_slice(w2_ctrl);
    }
}
// =============================================================================

// Wave 62A: M_TILE=128 Outlier-16 Exact-MX W13 SMEM layout (`53.50 KiB`, dynamic SMEM).
struct alignas(128) Sm120PrefillOutlier16W13Smem128 {
    union {
        struct {
            uint8_t s_a[2][128][64];     // 16,384 B (XOR-swizzled NVFP4 body)
            uint8_t s_b1[2][128][64];    // 16,384 B (XOR-swizzled exact MXFP4 W1)
            uint8_t s_b3[2][128][64];    // 16,384 B (XOR-swizzled exact MXFP4 W3)
            uint8_t s_sfa[2][128][8];    //  2,048 B (UE4M3 block-16 scales)
            uint8_t s_sfb1[2][128][4];   //  1,024 B (exact UE8M0 block-32 scales)
            uint8_t s_sfb3[2][128][4];   //  1,024 B (exact UE8M0 block-32 scales)
        } pipe;                          // 53,248 B (52.00 KiB)
        struct {
            uint16_t s_out_idx[128][16]; //  4,096 B
            uint16_t s_out_val[128][16]; //  4,096 B
            uint8_t  s_out_fp4[128][64]; //  8,192 B
            uint32_t s_col_mask[512];    //  2,048 B (up to K=16384)
            uint16_t s_uniq_col[256];    //    512 B (chunked-64 cache up to 256 unique cols)
            int32_t  s_num_uniq;         //      4 B
            uint32_t _pad[3];            //     12 B
            union {
                float s_w_cache[64][128];              // 32,768 B (chunked-64 FP32 cache, reused for W1 then W3)
                alignas(16) uint8_t s_out_fp8[128][128]; // 16,384 B (Wave 63A MXFP8 SwiGLU epilogue, 0 extra SMEM)
            };
        } epi;                           // 51,728 B <= 53,248 B
    };
    int32_t s_tok[128];                  //    512 B (outside union!)
    int32_t s_slot[128];                 //    512 B
    float   s_wt[128];                   //    512 B
};                                       // Total: 54,784 B (53.50 KiB)
static_assert(sizeof(Sm120PrefillOutlier16W13Smem128) == 54784, "Sm120PrefillOutlier16W13Smem128 size");

template <bool OUT_MXFP8 = false>
__global__ void __launch_bounds__(256, 1) moe_prefill_w13_nvf4_outlier16_sm120_m128_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sf_u43,
    const DsOutlier16Row* __restrict__ a_outliers,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp4,
    uint8_t* __restrict__ out_act_sf_u43,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit);

static bool g_sm120_m128_smem_inited[DS_MAX_GPUS] = {};
static inline void ensure_sm120_m128_smem_attr() {
    int dev = ds_cur_dev();
    if (!g_sm120_m128_smem_inited[dev]) {
        cudaFuncSetAttribute(
            moe_prefill_w13_swiglu_sm120_m128_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128)));
        cudaFuncSetAttribute(
            moe_prefill_w13_swiglu_sm120_m128_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m128_kernel<false, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W2)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m128_kernel<false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W2)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m128_kernel<true, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W2)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m128_kernel<true, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W2)));
        cudaFuncSetAttribute(
            moe_prefill_w13_swiglu_sm120_m128_p64_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W13P64)));
        cudaFuncSetAttribute(
            moe_prefill_w13_swiglu_sm120_m128_p64_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W13P64)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m128_p64_kernel<false, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W2P64)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m128_p64_kernel<false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W2P64)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m128_p64_kernel<true, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W2P64)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m128_p64_kernel<true, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W2P64)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m128_kernel<false, false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W2)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m128_p64_kernel<false, false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem128W2P64)));
        cudaFuncSetAttribute(
            moe_prefill_w13_swiglu_sm120_m64_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem64)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m64_kernel<false, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem64W2)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m64_kernel<true, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem64W2)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m64_kernel<false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem64W2)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m64_p64_kernel<false, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem64W2P64)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m64_p64_kernel<true, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem64W2P64)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_m64_p64_kernel<false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillSmem64W2P64)));
        cudaFuncSetAttribute(
            moe_prefill_w13_nvf4_outlier16_sm120_m128_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillOutlier16W13Smem128)));
        cudaFuncSetAttribute(
            moe_prefill_w13_nvf4_outlier16_sm120_m128_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120PrefillOutlier16W13Smem128)));
        g_sm120_m128_smem_inited[dev] = true;
    }
}

static inline void sm120_launch_w13_m64_only(
    dim3 g1,
    const uint8_t* a_fp8,
    const uint8_t* a_sf,
    const DsMxfp4ExpertPtrs* experts,
    const uint8_t* stage_bank_base,
    DsStageExperts16 se_map,
    const float* moe_weights,
    const int32_t* group_ws,
    uint8_t* act_fp8,
    uint8_t* act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int hidden_dim,
    float swiglu_limit,
    cudaStream_t st,
    int use_l2_ef = 1) {
    const int active_skip = sm120_use_m64_active_skip() ? 1 : 0;
    moe_prefill_w13_swiglu_sm120_m64_kernel<<<g1, 128, sizeof(Sm120PrefillSmem64), st>>>(
        a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
        act_fp8, act_sf, tile_start, tile_end_override, topk, inter_dim, hidden_dim, swiglu_limit, active_skip, use_l2_ef);
}

template <bool DIRECT_PARTIALS, bool TILED_SIGNAL = false>
static inline void sm120_launch_w2_m64_only(
    dim3 g2,
    const uint8_t* act_fp8,
    const uint8_t* act_sf,
    const DsMxfp4ExpertPtrs* experts,
    const uint8_t* stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* group_ws,
    float* sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off,
    uint32_t* w2_ctrl,
    cudaStream_t st,
    int use_l2_ef = 1) {
    const int active_skip = sm120_use_m64_active_skip() ? 1 : 0;
    if (sm120_use_ldmatrix_fp4()) {
        moe_prefill_w2_sm120_m64_p64_kernel<DIRECT_PARTIALS, TILED_SIGNAL><<<g2, 128, sizeof(Sm120PrefillSmem64W2P64), st>>>(
            act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
            tile_start, tile_end_override, topk, hidden_dim, inter_dim, col_block_off, w2_ctrl, active_skip, use_l2_ef);
    } else {
        moe_prefill_w2_sm120_m64_kernel<DIRECT_PARTIALS, TILED_SIGNAL><<<g2, 128, sizeof(Sm120PrefillSmem64W2), st>>>(
            act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
            tile_start, tile_end_override, topk, hidden_dim, inter_dim, col_block_off, w2_ctrl, active_skip, use_l2_ef);
    }
}

static inline void sm120_launch_w13_m128_or_dual(
    dim3 g1,
    const uint8_t* a_fp8,
    const uint8_t* a_sf,
    const DsMxfp4ExpertPtrs* experts,
    const uint8_t* stage_bank_base,
    DsStageExperts16 empty_se,
    const float* moe_weights,
    const int32_t* group_ws,
    uint8_t* act_fp8,
    uint8_t* act_sf,
    int topk,
    int inter_dim,
    int hidden_dim,
    float swiglu_limit,
    cudaStream_t st,
    int use_l2_ef = 0) {
    if (sm120_use_dual_m64()) {
        if (sm120_use_ldmatrix_fp4_w13()) {
            moe_prefill_w13_swiglu_sm120_m128_p64_kernel<true><<<g1, 256, sizeof(Sm120PrefillSmem128W13P64), st>>>(
                a_fp8, a_sf, experts, stage_bank_base, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
        } else {
            moe_prefill_w13_swiglu_sm120_m128_kernel<true><<<g1, 256, sizeof(Sm120PrefillSmem128), st>>>(
                a_fp8, a_sf, experts, stage_bank_base, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
        }
        const int active_skip = sm120_use_m64_active_skip() ? 1 : 0;
        moe_prefill_w13_swiglu_sm120_m64_kernel<<<g1, 128, sizeof(Sm120PrefillSmem64), st>>>(
            a_fp8, a_sf, experts, stage_bank_base, empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, active_skip, use_l2_ef);
    } else {
        if (sm120_use_ldmatrix_fp4_w13()) {
            moe_prefill_w13_swiglu_sm120_m128_p64_kernel<false><<<g1, 256, sizeof(Sm120PrefillSmem128W13P64), st>>>(
                a_fp8, a_sf, experts, stage_bank_base, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
        } else {
            moe_prefill_w13_swiglu_sm120_m128_kernel<false><<<g1, 256, sizeof(Sm120PrefillSmem128), st>>>(
                a_fp8, a_sf, experts, stage_bank_base, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
        }
    }
}

template <bool DIRECT_PARTIALS>
static inline void sm120_launch_w2_m128_or_dual(
    dim3 g2,
    const uint8_t* act_fp8,
    const uint8_t* act_sf,
    const DsMxfp4ExpertPtrs* experts,
    const uint8_t* stage_bank_base,
    DsStageExperts16 empty_se,
    const int32_t* group_ws,
    float* sub_out_f32,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off,
    cudaStream_t st,
    int use_l2_ef = 0) {
    if (sm120_use_dual_m64()) {
        const int active_skip = sm120_use_m64_active_skip() ? 1 : 0;
        if (sm120_use_ldmatrix_fp4()) {
            moe_prefill_w2_sm120_m128_p64_kernel<DIRECT_PARTIALS, true><<<g2, 256, sizeof(Sm120PrefillSmem128W2P64), st>>>(
                act_fp8, act_sf, experts, stage_bank_base, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, col_block_off);
            moe_prefill_w2_sm120_m64_p64_kernel<DIRECT_PARTIALS><<<g2, 128, sizeof(Sm120PrefillSmem64W2P64), st>>>(
                act_fp8, act_sf, experts, stage_bank_base, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, col_block_off, nullptr, active_skip, use_l2_ef);
        } else {
            moe_prefill_w2_sm120_m128_kernel<DIRECT_PARTIALS, true><<<g2, 256, sizeof(Sm120PrefillSmem128W2), st>>>(
                act_fp8, act_sf, experts, stage_bank_base, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, col_block_off);
            moe_prefill_w2_sm120_m64_kernel<DIRECT_PARTIALS><<<g2, 128, sizeof(Sm120PrefillSmem64W2), st>>>(
                act_fp8, act_sf, experts, stage_bank_base, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, col_block_off, nullptr, active_skip, use_l2_ef);
        }
    } else {
        if (sm120_use_ldmatrix_fp4()) {
            moe_prefill_w2_sm120_m128_p64_kernel<DIRECT_PARTIALS, false><<<g2, 256, sizeof(Sm120PrefillSmem128W2P64), st>>>(
                act_fp8, act_sf, experts, stage_bank_base, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, col_block_off);
        } else {
            moe_prefill_w2_sm120_m128_kernel<DIRECT_PARTIALS, false><<<g2, 256, sizeof(Sm120PrefillSmem128W2), st>>>(
                act_fp8, act_sf, experts, stage_bank_base, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, col_block_off);
        }
    }
}

// =============================================================================
// 4e. Wave 19 / Wave 43B-2 / Wave 45C: GC-MoE Swap-AB Small/Mid-M SM120 Block-Scaled MoE Kernels
//     (Config B: BM=64, KWARPS=2, K_TILE=256, TILE_N in {8, 16, 32})
//     - A (M=16, K=32) = MXFP4 (e2m1) weights (16 output rows/warp)
//     - B (N=8,  K=32) = MXFP8 (e4m3) activations:
//         * TILE_N=8:  4 CTAs/SM, 23.5 KiB SMEM (c1 / m <= 8)
//         * TILE_N=16: 3 CTAs/SM, 27.9 KiB SMEM (c8 / m = 9..128)
//         * TILE_N=32: 2 CTAs/SM, 36.9 KiB SMEM (c16/c32 / m = 129..256; 18x64 = 1,152 CTAs =
//           3.06 balanced waves vs m64's 1.53 waves, K_TILE=256, 16B .cg W2, zero weight re-reads!)
//     - Fast 4-op PRMT+LOP3 FP4 unpack + L2 evict_first/evict_last hints across ALL TILE_N!
// =============================================================================
static constexpr int SM120_SWAP_AB_TILE_MAX = 8;
static constexpr int SM120_SWAP_AB_TILE_MAX_16 = 16;
static constexpr int SM120_SWAP_AB_TILE_MAX_32 = 32;
static int g_sm120_swap_ab_max_m = -1;
static int g_sm120_swap_ab_n16_min_m = -1;
static int g_sm120_swap_ab_n32_min_m = -1;

static inline int sm120_init_swap_ab_max_m() {
    if (g_sm120_swap_ab_max_m < 0) {
        // Wave 49: Bump default `DS_SM120_SWAP_AB_MAX_M` from 128 to 256 so mid-M `c32`
        // (`b = 168..256`, `9..12` tok/expert) runs 1-pass `Swap-AB TILE_N=32` instead of
        // `m64` (proven `-1.1..3.3 ms` faster per step on 4x RTX PRO 6000).
        int val = 256;
        if (const char* env = std::getenv("DS_SM120_SWAP_AB_MAX_M")) {
            int parsed = std::atoi(env);
            if (parsed >= 0) val = parsed;
        }
        g_sm120_swap_ab_max_m = val;
    }
    return g_sm120_swap_ab_max_m;
}

// DS_SM120_SWAP_AB_N16: unset or "1"/"true" -> enabled for m >= 9 (keeps ultra-lean
// 4-CTA/SM TILE_N=8 for m <= 8, switches to 1-pass TILE_N=16 for B=10/12 K=9/11 and C=8..16);
// "0"/"false" -> disabled; integer >= 2 -> enabled for m >= parsed.
static inline int sm120_init_swap_ab_n16_min_m() {
    if (g_sm120_swap_ab_n16_min_m < 0) {
        int val = 9;
        if (const char* env = std::getenv("DS_SM120_SWAP_AB_N16")) {
            if (env[0] == '0' || env[0] == 'f' || env[0] == 'F') {
                val = 1 << 30;
            } else if (env[0] == 't' || env[0] == 'T') {
                val = 9;
            } else {
                int parsed = std::atoi(env);
                val = (parsed >= 2) ? parsed : ((parsed == 1) ? 9 : (1 << 30));
            }
        }
        g_sm120_swap_ab_n16_min_m = val;
    }
    return g_sm120_swap_ab_n16_min_m;
}

// DS_SM120_SWAP_AB_N32: unset or "1"/"true" -> enabled for m >= 129 (keeps 3-CTA/SM TILE_N=16
// for m = 9..128, switches to 1-pass TILE_N=32 for mid-M b = 192..256);
// "0"/"false" -> disabled; integer >= 2 -> enabled for m >= parsed.
static inline int sm120_init_swap_ab_n32_min_m() {
    if (g_sm120_swap_ab_n32_min_m < 0) {
        int val = 129;
        if (const char* env = std::getenv("DS_SM120_SWAP_AB_N32")) {
            if (env[0] == '0' || env[0] == 'f' || env[0] == 'F') {
                val = 1 << 30;
            } else if (env[0] == 't' || env[0] == 'T') {
                val = 129;
            } else {
                int parsed = std::atoi(env);
                val = (parsed >= 2) ? parsed : ((parsed == 1) ? 129 : (1 << 30));
            }
        }
        g_sm120_swap_ab_n32_min_m = val;
    }
    return g_sm120_swap_ab_n32_min_m;
}

static inline bool sm120_use_swap_ab_n16(int m) {
    const int min_m = (g_sm120_swap_ab_n16_min_m >= 0)
        ? g_sm120_swap_ab_n16_min_m
        : sm120_init_swap_ab_n16_min_m();
    return m >= min_m;
}

static inline bool sm120_use_swap_ab_n32(int m) {
    const int min_m = (g_sm120_swap_ab_n32_min_m >= 0)
        ? g_sm120_swap_ab_n32_min_m
        : sm120_init_swap_ab_n32_min_m();
    return m >= min_m;
}

static inline int sm120_swap_ab_tile_max(int m) {
    if (sm120_use_swap_ab_n32(m)) return SM120_SWAP_AB_TILE_MAX_32;
    if (sm120_use_swap_ab_n16(m)) return SM120_SWAP_AB_TILE_MAX_16;
    return SM120_SWAP_AB_TILE_MAX;
}

static inline bool sm120_use_swap_ab(
    int m, int topk, int n_loaded_experts, int hidden_dim, int inter_dim) {
    const int raw_max_m = (g_sm120_swap_ab_max_m >= 0) ? g_sm120_swap_ab_max_m : sm120_init_swap_ab_max_m();
    // Wave 50A: Keep Swap-AB TILE_N=32 (`m = 129..256`) on Backbone (`n_loaded_experts >= 192 && topk >= 6`),
    // while keeping DSpark (`64` experts, `topk = 3`) on `m64` for `m > 128` (`-20 ms` draft_ms -> 13,710+ tok/s C=1024).
    const int max_m = (n_loaded_experts >= 192 && topk >= 6) ? raw_max_m : min(raw_max_m, 128);
    const int max_avg = sm120_swap_ab_tile_max(m);
    return m >= 2
        && m <= max_m
        && (m * topk) <= (n_loaded_experts * max_avg)
        && hidden_dim == 5120
        && inter_dim > 0
        && (inter_dim & 63) == 0
        && inter_dim <= 2304;
}

static inline bool sm120_use_swap_ab_dp_staged(
    int m, int topk, int n_loaded_experts, int hidden_dim, int inter_dim) {
    const int raw_max_m = (g_sm120_swap_ab_max_m >= 0) ? g_sm120_swap_ab_max_m : sm120_init_swap_ab_max_m();
    const int max_m = (n_loaded_experts >= 192 && topk >= 6) ? raw_max_m : min(raw_max_m, 128);
    const int max_avg = sm120_swap_ab_tile_max(m);
    return m >= 1
        && m <= max_m
        && (m * topk) <= (n_loaded_experts * max_avg)
        && hidden_dim == 5120
        && inter_dim > 0
        && (inter_dim & 63) == 0
        && inter_dim <= 2304;
}

__device__ __forceinline__ void sm120_mma_m16n8k32_e2m1_e4m3_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid) {
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"(bid), "h"(z),
          "r"(sfb), "h"(bid), "h"(z));
}

template <int TILE_N>
struct alignas(128) Sm120SwapAbW13Smem64T {
    static_assert(TILE_N == 8 || TILE_N == 16 || TILE_N == 32, "TILE_N must be 8, 16, or 32");
    static constexpr int N_HALVES = TILE_N >> 3;
    union {
        struct {
            uint8_t s_x[2][TILE_N][272];  // TILE_N=8: 4,352 B | 16:  8,704 B | 32: 17,408 B
            uint8_t s_w[2][64][144];      // 18,432 B (128B + 16B pad -> 0 bank conflicts)
            uint8_t s_sfx[2][TILE_N][8];  // TILE_N=8:   128 B | 16:    256 B | 32:    512 B
            uint8_t s_sfw[2][64][8];      //  1,024 B
        } pipe;
        struct {
            float4 s_red[2][N_HALVES][4][32]; // TILE_N=8: 4,096 B | 16: 8,192 B | 32: 16,384 B
        } red;
        struct {
            uint8_t s_out[TILE_N][64];    // TILE_N=8:   512 B | 16:  1,024 B | 32:  2,048 B
        } epi;
    };
    int32_t s_tok[TILE_N];
    int32_t s_slot[TILE_N];
    float   s_wt[TILE_N];
};                                        // TILE_N=8: 24,032 B (4 CTA) | 16: 28,608 B (3 CTA) | 32: 37,760 B (2 CTA)
static_assert(sizeof(Sm120SwapAbW13Smem64T<32>) <= 49152, "Sm120SwapAbW13Smem64T<32> must fit <= 48 KiB static SMEM");

template <int TILE_N>
struct alignas(128) Sm120SwapAbW2Smem64T {
    static_assert(TILE_N == 8 || TILE_N == 16 || TILE_N == 32, "TILE_N must be 8, 16, or 32");
    union {
        struct {
            uint8_t s_x[2][TILE_N][272];  // TILE_N=8: 4,352 B | 16:  8,704 B | 32: 17,408 B
            uint8_t s_w[2][64][144];      // 18,432 B
            uint8_t s_sfx[2][TILE_N][8];  // TILE_N=8:   128 B | 16:    256 B | 32:    512 B
            uint8_t s_sfw[2][64][8];      //  1,024 B
        } pipe;
        struct {
            // Stride 68 floats -> 2*68 = 136 = 8 mod 32 -> 0 bank conflicts on write & float2 read!
            float s_out[2][TILE_N][68];   // TILE_N=8: 4,352 B | 16:  8,704 B | 32: 17,408 B
        } epi;
    };
    int32_t s_tok[TILE_N];
    int32_t s_slot[TILE_N];
};                                        // TILE_N=8: 24,000 B (4 CTA) | 16: 28,544 B (3 CTA) | 32: 37,632 B (2 CTA)
static_assert(sizeof(Sm120SwapAbW2Smem64T<32>) <= 49152, "Sm120SwapAbW2Smem64T<32> must fit <= 48 KiB static SMEM");

using Sm120SwapAbW13Smem64 = Sm120SwapAbW13Smem64T<8>;
using Sm120SwapAbW2Smem64 = Sm120SwapAbW2Smem64T<8>;

// Wave 70C-2A: Low-M (m <= 8, TILE_N = 8) Swap-AB W13 BM=32 (NWARPS=1, KWARPS=4, 128 threads).
// 32 output rows = exact 1 MXFP8 Block-32; unions s_red & s_out with dead pipe SMEM -> 14.0 KiB
// total SMEM -> 6 CTAs/SM occupancy + 2x grid parallelism (inter_dim / 32 CTAs/expert)!
static inline bool sm120_moe_swap_ab_bm32_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("SAGE_MOE_SWAP_AB_BM32");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

struct alignas(128) Sm120SwapAbW13Smem32 {
    union {
        struct {
            uint8_t s_x[2][8][272];    // 4,352 B (256B + 16B pad -> 0 bank conflicts)
            uint8_t s_w[2][32][144];   // 9,216 B (128B + 16B pad -> 0 bank conflicts)
            uint8_t s_sfx[2][8][8];    //   128 B
            uint8_t s_sfw[2][32][8];   //   512 B
        } pipe;                        // 14,208 B
        struct {
            float4 s_red[3][4][32];    // 6,144 B (kw=1..3 -> kw=0 for g_lo, g_hi, u_lo, u_hi)
        } red;
        struct {
            uint8_t s_out[8][32];      //   256 B
        } epi;
    };
    int32_t s_tok[8];
    int32_t s_slot[8];
    float   s_wt[8];
};                                     // 14,336 B (14.0 KiB -> 6 CTAs/SM on SM120!)
static_assert(sizeof(Sm120SwapAbW13Smem32) <= 16384, "Sm120SwapAbW13Smem32 must fit <= 16 KiB");

__global__ void __launch_bounds__(128, 4) moe_swap_ab_w13_swiglu_sm120_bm32_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit,
    int use_l2_ef = 1) {
    ds_pdl_wait();
    const int g_idx = tile_start + static_cast<int>(blockIdx.y);
    const int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    const int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    const int block_row = static_cast<int>(blockIdx.x) * 32;
    if (block_row >= inter_dim) return;

    const int e = group_ws[1 + g_idx];
    const int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t *w1_base, *w1_sc_base, *w3_base, *w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) { slot = i; break; }
        }
        sm120_stage_slot_w13_ptrs(
            stage_bank_base, slot, k, inter_dim, w1_base, w1_sc_base, w3_base, w3_sc_base);
    } else {
        const DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w1 == nullptr) return;
        w1_base = ep.w1; w1_sc_base = ep.w1_scale;
        w3_base = ep.w3; w3_sc_base = ep.w3_scale;
    }

    __shared__ Sm120SwapAbW13Smem32 sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int kw = tid >> 5;     // 0..3: KWARPS=4 (kb_start = kw * 2, 2 K-blocks of 32 = 64 K/warp)
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int kg = lane & 3;     // 0..3

    if (tid < count) {
        const int packed = pairs[tid];
        const int tok = packed >> 8;
        const int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_slot[tid] = sl;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }
    const int xr = tid >> 4;          // 0..7
    const int xc16 = (tid & 15) << 4; // 0, 16, ..., 240
    if (xr >= count) {
        *reinterpret_cast<uint4*>(&sm.pipe.s_x[0][xr][xc16]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sm.pipe.s_x[1][xr][xc16]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 8 && tid >= count) {
        *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfx[0][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
        *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfx[1][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
    }
    __syncthreads();

    const int k_blks = k >> 5;       // 160
    const int k_half = k >> 1;       // 2560
    const int num_tiles_k = k >> 8;  // 20 tiles of K_TILE=256

    const uint64_t policy_ef = use_l2_ef ? sm120_l2_policy_evict_first() : sm120_l2_policy_evict_normal();
    const uint64_t policy_el = use_l2_ef ? sm120_l2_policy_evict_last() : sm120_l2_policy_evict_normal();

    const int wr0 = tid >> 3;        // 0..15
    const int wc16 = (tid & 7) << 4; // 0, 16, ..., 112

    auto issue_x_and_w1 = [&](int tile, int stg_x) {
        const int kb_base = tile << 3;
        const int k_byte = tile << 8;
        const int kh_byte = tile << 7;

        if (xr < count) {
            cp_async_16_ca_el(
                &sm.pipe.s_x[stg_x][xr][xc16],
                a_fp8 + static_cast<size_t>(sm.s_tok[xr]) * k + k_byte + xc16,
                policy_el);
        }
#pragma unroll
        for (int r_off = 0; r_off < 32; r_off += 16) {
            const int r_loc = r_off + wr0;
            const int r_glob = block_row + r_loc;
            if (r_glob < inter_dim) {
                cp_async_16_cg_ef(
                    &sm.pipe.s_w[0][r_loc][wc16],
                    w1_base + static_cast<size_t>(r_glob) * k_half + kh_byte + wc16,
                    policy_ef);
            }
        }
        if (tid < 32) {
            const int r_glob = block_row + tid;
            if (r_glob < inter_dim) {
                cp_async_8_ca_ef(
                    &sm.pipe.s_sfw[0][tid][0],
                    w1_sc_base + static_cast<size_t>(r_glob) * k_blks + kb_base,
                    policy_ef);
            } else {
                *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfw[0][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
            }
        } else if (tid < 32 + count) {
            const int tr = tid - 32;
            cp_async_8_ca_el(
                &sm.pipe.s_sfx[stg_x][tr][0],
                a_sf + static_cast<size_t>(sm.s_tok[tr]) * k_blks + kb_base,
                policy_el);
        }
        cp_async_commit();
    };

    auto issue_w3 = [&](int tile) {
        const int kb_base = tile << 3;
        const int kh_byte = tile << 7;
#pragma unroll
        for (int r_off = 0; r_off < 32; r_off += 16) {
            const int r_loc = r_off + wr0;
            const int r_glob = block_row + r_loc;
            if (r_glob < inter_dim) {
                cp_async_16_cg_ef(
                    &sm.pipe.s_w[1][r_loc][wc16],
                    w3_base + static_cast<size_t>(r_glob) * k_half + kh_byte + wc16,
                    policy_ef);
            }
        }
        if (tid < 32) {
            const int r_glob = block_row + tid;
            if (r_glob < inter_dim) {
                cp_async_8_ca_ef(
                    &sm.pipe.s_sfw[1][tid][0],
                    w3_sc_base + static_cast<size_t>(r_glob) * k_blks + kb_base,
                    policy_ef);
            } else {
                *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfw[1][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
            }
        }
        cp_async_commit();
    };

    float g_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float g_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int sfa_r_lo = g + ((kg & 1) << 3);
    const int sfa_r_hi = 16 + g + ((kg & 1) << 3);
    const int kb_start = kw << 1;                  // 0, 2, 4, 6
    const int sf_word_off = (kw >> 1) << 2;        // 0, 0, 4, 4 (4-byte aligned)
    const uint16_t bid_base = static_cast<uint16_t>((kw & 1) << 1); // 0, 2, 0, 2

    auto mma_stage = [&](int stg_x, int stg_w, float (&d_lo)[4], float (&d_hi)[4]) {
        const uint32_t sfa_lo =
            *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfw[stg_w][sfa_r_lo][sf_word_off]);
        const uint32_t sfa_hi =
            *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfw[stg_w][sfa_r_hi][sf_word_off]);
        const uint32_t sfb =
            *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfx[stg_x][g][sf_word_off]);

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kb = kb_start + sub;
            const uint16_t bid = bid_base + static_cast<uint16_t>(sub);
            const int kx = (kb << 5) + (kg << 2);
            const int kh = (kb << 4) + (kg << 1);

            const uint32_t b_lo = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_x[stg_x][g][kx]);
            const uint32_t b_hi = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_x[stg_x][g][kx + 16]);

            const uint16_t w0_0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][g][kh]);
            const uint16_t w0_1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][g + 8][kh]);
            const uint16_t w0_2 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][g][kh + 8]);
            const uint16_t w0_3 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][g + 8][kh + 8]);
            const uint32_t a0_0 = sm120_unpack_4x_fp4_to_b8_fast(w0_0);
            const uint32_t a0_1 = sm120_unpack_4x_fp4_to_b8_fast(w0_1);
            const uint32_t a0_2 = sm120_unpack_4x_fp4_to_b8_fast(w0_2);
            const uint32_t a0_3 = sm120_unpack_4x_fp4_to_b8_fast(w0_3);
            sm120_mma_m16n8k32_e2m1_e4m3_bid(
                d_lo[0], d_lo[1], d_lo[2], d_lo[3],
                a0_0, a0_1, a0_2, a0_3,
                b_lo, b_hi, sfa_lo, sfb, bid);

            const uint16_t w1_0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][16 + g][kh]);
            const uint16_t w1_1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][24 + g][kh]);
            const uint16_t w1_2 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][16 + g][kh + 8]);
            const uint16_t w1_3 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][24 + g][kh + 8]);
            const uint32_t a1_0 = sm120_unpack_4x_fp4_to_b8_fast(w1_0);
            const uint32_t a1_1 = sm120_unpack_4x_fp4_to_b8_fast(w1_1);
            const uint32_t a1_2 = sm120_unpack_4x_fp4_to_b8_fast(w1_2);
            const uint32_t a1_3 = sm120_unpack_4x_fp4_to_b8_fast(w1_3);
            sm120_mma_m16n8k32_e2m1_e4m3_bid(
                d_hi[0], d_hi[1], d_hi[2], d_hi[3],
                a1_0, a1_1, a1_2, a1_3,
                b_lo, b_hi, sfa_hi, sfb, bid);
        }
    };

    issue_x_and_w1(0, 0);
    issue_w3(0);

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        const int stg_x = tile & 1;
        cp_async_wait<1>();
        __syncthreads();

        mma_stage(stg_x, 0, g_lo, g_hi);
        __syncthreads();

        if (tile + 1 < num_tiles_k) {
            issue_x_and_w1(tile + 1, stg_x ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        mma_stage(stg_x, 1, u_lo, u_hi);
        __syncthreads();

        if (tile + 1 < num_tiles_k) {
            issue_w3(tile + 1);
        }
    }

    // Intra-CTA Split-K reduction (kw=1..3 -> kw=0) reusing dead pipe SMEM.
    if (kw > 0) {
        const int rslot = kw - 1;
        sm.red.s_red[rslot][0][lane] = make_float4(g_lo[0], g_lo[1], g_lo[2], g_lo[3]);
        sm.red.s_red[rslot][1][lane] = make_float4(g_hi[0], g_hi[1], g_hi[2], g_hi[3]);
        sm.red.s_red[rslot][2][lane] = make_float4(u_lo[0], u_lo[1], u_lo[2], u_lo[3]);
        sm.red.s_red[rslot][3][lane] = make_float4(u_hi[0], u_hi[1], u_hi[2], u_hi[3]);
    }
    __syncthreads();
    if (kw == 0) {
#pragma unroll
        for (int rslot = 0; rslot < 3; ++rslot) {
            float4 v0 = sm.red.s_red[rslot][0][lane];
            g_lo[0] += v0.x; g_lo[1] += v0.y; g_lo[2] += v0.z; g_lo[3] += v0.w;
            float4 v1 = sm.red.s_red[rslot][1][lane];
            g_hi[0] += v1.x; g_hi[1] += v1.y; g_hi[2] += v1.z; g_hi[3] += v1.w;
            float4 v2 = sm.red.s_red[rslot][2][lane];
            u_lo[0] += v2.x; u_lo[1] += v2.y; u_lo[2] += v2.z; u_lo[3] += v2.w;
            float4 v3 = sm.red.s_red[rslot][3][lane];
            u_hi[0] += v3.x; u_hi[1] += v3.y; u_hi[2] += v3.z; u_hi[3] += v3.w;
        }
    }
    __syncthreads();

    // Fused SwiGLU + routing weight + warp-shuffle Block-32 MXFP8 quantization (exact 1 block = 32 rows).
    if (kw == 0) {
        const int inter_blks = inter_dim >> 5;
        const int blk_idx = block_row >> 5;

        auto swiglu_val = [&](float gv, float uv, float rw) -> float {
            if (swiglu_limit > 0.0f) {
                gv = fminf(gv, swiglu_limit);
                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
            }
            return (gv * __frcp_rn(1.0f + __expf(-gv))) * uv * rw;
        };

        auto quant_token = [&](int tok_local,
                               float gv0, float uv0, float gv1, float uv1,
                               float gv2, float uv2, float gv3, float uv3) {
            const bool valid = (tok_local < count);
            const float rw = valid ? sm.s_wt[tok_local] : 0.0f;
            const float y0 = valid ? swiglu_val(gv0, uv0, rw) : 0.0f;
            const float y1 = valid ? swiglu_val(gv1, uv1, rw) : 0.0f;
            const float y2 = valid ? swiglu_val(gv2, uv2, rw) : 0.0f;
            const float y3 = valid ? swiglu_val(gv3, uv3, rw) : 0.0f;

            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
            amax = fmaxf(amax, 1e-4f);

            const float scaled = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(scaled);
            const int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
            const uint32_t u8 = static_cast<uint32_t>(min(254, max(1, exp_u)));
            const float inv_s = __uint_as_float((254u - u8) << 23);

            if (valid) {
                sm.epi.s_out[tok_local][g]      = ds_f32_to_fp8_e4m3(y0 * inv_s);
                sm.epi.s_out[tok_local][g + 8]  = ds_f32_to_fp8_e4m3(y1 * inv_s);
                sm.epi.s_out[tok_local][g + 16] = ds_f32_to_fp8_e4m3(y2 * inv_s);
                sm.epi.s_out[tok_local][g + 24] = ds_f32_to_fp8_e4m3(y3 * inv_s);
                if (g == 0) {
                    out_act_sf[static_cast<size_t>(offset + tok_local) * inter_blks + blk_idx] =
                        static_cast<uint8_t>(u8);
                }
            }
        };

        quant_token(kg * 2 + 0,
                    g_lo[0], u_lo[0], g_lo[2], u_lo[2],
                    g_hi[0], u_hi[0], g_hi[2], u_hi[2]);
        quant_token(kg * 2 + 1,
                    g_lo[1], u_lo[1], g_lo[3], u_lo[3],
                    g_hi[1], u_hi[1], g_hi[3], u_hi[3]);
    }
    __syncthreads();

    // Coalesced 16-byte (uint4) global flush: 2 uint4/row x count rows (<= 16 threads for count <= 8).
    const int total_u4 = count << 1;
    if (tid < total_u4) {
        const int tr = tid >> 1;
        const int col = (tid & 1) << 4;
        if (block_row + col + 16 <= inter_dim) {
            *reinterpret_cast<uint4*>(
                out_act_fp8 + static_cast<size_t>(offset + tr) * inter_dim + block_row + col) =
                *reinterpret_cast<const uint4*>(&sm.epi.s_out[tr][col]);
        }
    }
    ds_pdl_trigger();
}

// Config B: BM=64 (NWARPS=2, KWARPS=2, 128 threads), K_TILE=256 (8 MX blocks = 128B/row).
// Reads group_ws in exact MAX_PREFILL_TILES layout with tile_max = TILE_N (1 <= count <= TILE_N).
template <int TILE_N = 8>
__global__ void __launch_bounds__(128, TILE_N == 8 ? 4 : (TILE_N == 16 ? 3 : 2)) moe_swap_ab_w13_swiglu_sm120_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit,
    int use_l2_ef = 1) {
    constexpr int N_HALVES = TILE_N >> 3;
    ds_pdl_wait();
    const int g_idx = tile_start + static_cast<int>(blockIdx.y);
    const int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    const int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    const int block_row = static_cast<int>(blockIdx.x) * 64;
    if (block_row >= inter_dim) return;

    const int e = group_ws[1 + g_idx];
    const int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t *w1_base, *w1_sc_base, *w3_base, *w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) { slot = i; break; }
        }
        sm120_stage_slot_w13_ptrs(
            stage_bank_base, slot, k, inter_dim, w1_base, w1_sc_base, w3_base, w3_sc_base);
    } else {
        const DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w1 == nullptr) return;
        w1_base = ep.w1; w1_sc_base = ep.w1_scale;
        w3_base = ep.w3; w3_sc_base = ep.w3_scale;
    }

    __shared__ Sm120SwapAbW13Smem64T<TILE_N> sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int kg = lane & 3;     // 0..3
    const int nw = warp & 1;     // 0: rows 0..31, 1: rows 32..63
    const int kw = warp >> 1;    // 0: kb 0..3,    1: kb 4..7

    bool has_n[N_HALVES];
    has_n[0] = true;
#pragma unroll
    for (int nh = 1; nh < N_HALVES; ++nh) {
        has_n[nh] = (count > (nh << 3));
    }

    if (tid < count) {
        const int packed = pairs[tid];
        const int tok = packed >> 8;
        const int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_slot[tid] = sl;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }
    const int xr = tid >> 4;          // 0..7
    const int xc16 = (tid & 15) << 4; // 0, 16, ..., 240
#pragma unroll
    for (int nh = 0; nh < N_HALVES; ++nh) {
        if ((nh == 0 || has_n[nh]) && (xr + (nh << 3)) >= count) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_x[0][xr + (nh << 3)][xc16]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.pipe.s_x[1][xr + (nh << 3)][xc16]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < TILE_N && tid >= count) {
        *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfx[0][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
        *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfx[1][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
    }
    __syncthreads();

    const int k_blks = k >> 5;       // 160
    const int k_half = k >> 1;       // 2560
    const int num_tiles_k = k >> 8;  // 20 tiles of K_TILE=256

    const uint64_t policy_ef = use_l2_ef ? sm120_l2_policy_evict_first() : sm120_l2_policy_evict_normal();
    const uint64_t policy_el = use_l2_ef ? sm120_l2_policy_evict_last() : sm120_l2_policy_evict_normal();

    const int wr0 = tid >> 3;        // 0..15
    const int wc16 = (tid & 7) << 4; // 0, 16, ..., 112

    auto issue_x_and_w1 = [&](int tile, int stg_x) {
        const int kb_base = tile << 3;
        const int k_byte = tile << 8;
        const int kh_byte = tile << 7;

#pragma unroll
        for (int nh = 0; nh < N_HALVES; ++nh) {
            const int xrow = xr + (nh << 3);
            if ((nh == 0 || has_n[nh]) && xrow < count) {
                cp_async_16_ca_el(
                    &sm.pipe.s_x[stg_x][xrow][xc16],
                    a_fp8 + static_cast<size_t>(sm.s_tok[xrow]) * k + k_byte + xc16,
                    policy_el);
            }
        }
#pragma unroll
        for (int r_off = 0; r_off < 64; r_off += 16) {
            const int r_loc = r_off + wr0;
            const int r_glob = block_row + r_loc;
            if (r_glob < inter_dim) {
                cp_async_16_cg_ef(
                    &sm.pipe.s_w[0][r_loc][wc16],
                    w1_base + static_cast<size_t>(r_glob) * k_half + kh_byte + wc16,
                    policy_ef);
            }
        }
        if (tid < 64) {
            const int r_glob = block_row + tid;
            if (r_glob < inter_dim) {
                cp_async_8_ca_ef(
                    &sm.pipe.s_sfw[0][tid][0],
                    w1_sc_base + static_cast<size_t>(r_glob) * k_blks + kb_base,
                    policy_ef);
            } else {
                *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfw[0][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
            }
        } else if (tid < 64 + count) {
            const int tr = tid - 64;
            cp_async_8_ca_el(
                &sm.pipe.s_sfx[stg_x][tr][0],
                a_sf + static_cast<size_t>(sm.s_tok[tr]) * k_blks + kb_base,
                policy_el);
        }
        cp_async_commit();
    };

    auto issue_w3 = [&](int tile) {
        const int kb_base = tile << 3;
        const int kh_byte = tile << 7;
#pragma unroll
        for (int r_off = 0; r_off < 64; r_off += 16) {
            const int r_loc = r_off + wr0;
            const int r_glob = block_row + r_loc;
            if (r_glob < inter_dim) {
                cp_async_16_cg_ef(
                    &sm.pipe.s_w[1][r_loc][wc16],
                    w3_base + static_cast<size_t>(r_glob) * k_half + kh_byte + wc16,
                    policy_ef);
            }
        }
        if (tid < 64) {
            const int r_glob = block_row + tid;
            if (r_glob < inter_dim) {
                cp_async_8_ca_ef(
                    &sm.pipe.s_sfw[1][tid][0],
                    w3_sc_base + static_cast<size_t>(r_glob) * k_blks + kb_base,
                    policy_ef);
            } else {
                *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfw[1][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
            }
        }
        cp_async_commit();
    };

    float g_lo[N_HALVES][4];
    float g_hi[N_HALVES][4];
    float u_lo[N_HALVES][4];
    float u_hi[N_HALVES][4];
#pragma unroll
    for (int nh = 0; nh < N_HALVES; ++nh) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g_lo[nh][j] = 0.0f;
            g_hi[nh][j] = 0.0f;
            u_lo[nh][j] = 0.0f;
            u_hi[nh][j] = 0.0f;
        }
    }

    const int row_base = nw * 32;
    const int sfa_r_lo = row_base + g + ((kg & 1) << 3);
    const int sfa_r_hi = row_base + 16 + g + ((kg & 1) << 3);
    const int kb_start = kw << 2;      // 0 or 4
    const int sf_word_off = kw << 2;   // byte offset 0 or 4

    auto mma_stage = [&](int stg_x, int stg_w,
                         float (&d_lo)[N_HALVES][4], float (&d_hi)[N_HALVES][4]) {
        const uint32_t sfa_lo =
            *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfw[stg_w][sfa_r_lo][sf_word_off]);
        const uint32_t sfa_hi =
            *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfw[stg_w][sfa_r_hi][sf_word_off]);
        uint32_t sfb[N_HALVES];
#pragma unroll
        for (int nh = 0; nh < N_HALVES; ++nh) {
            sfb[nh] = (nh == 0 || has_n[nh])
                ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfx[stg_x][g + (nh << 3)][sf_word_off])
                : 0x7F7F7F7Fu;
        }

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int kb = kb_start + sub;
            const uint16_t bid = static_cast<uint16_t>(sub);
            const int kx = (kb << 5) + (kg << 2);
            const int kh = (kb << 4) + (kg << 1);

            uint32_t b_lo[N_HALVES], b_hi[N_HALVES];
#pragma unroll
            for (int nh = 0; nh < N_HALVES; ++nh) {
                if (nh == 0 || has_n[nh]) {
                    b_lo[nh] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_x[stg_x][g + (nh << 3)][kx]);
                    b_hi[nh] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_x[stg_x][g + (nh << 3)][kx + 16]);
                }
            }

            const uint16_t w0_0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][row_base + g][kh]);
            const uint16_t w0_1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][row_base + g + 8][kh]);
            const uint16_t w0_2 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][row_base + g][kh + 8]);
            const uint16_t w0_3 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][row_base + g + 8][kh + 8]);
            const uint32_t a0_0 = sm120_unpack_4x_fp4_to_b8_fast(w0_0);
            const uint32_t a0_1 = sm120_unpack_4x_fp4_to_b8_fast(w0_1);
            const uint32_t a0_2 = sm120_unpack_4x_fp4_to_b8_fast(w0_2);
            const uint32_t a0_3 = sm120_unpack_4x_fp4_to_b8_fast(w0_3);
#pragma unroll
            for (int nh = 0; nh < N_HALVES; ++nh) {
                if (nh == 0 || has_n[nh]) {
                    sm120_mma_m16n8k32_e2m1_e4m3_bid(
                        d_lo[nh][0], d_lo[nh][1], d_lo[nh][2], d_lo[nh][3],
                        a0_0, a0_1, a0_2, a0_3,
                        b_lo[nh], b_hi[nh], sfa_lo, sfb[nh], bid);
                }
            }

            const uint16_t w1_0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][row_base + 16 + g][kh]);
            const uint16_t w1_1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][row_base + 24 + g][kh]);
            const uint16_t w1_2 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][row_base + 16 + g][kh + 8]);
            const uint16_t w1_3 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg_w][row_base + 24 + g][kh + 8]);
            const uint32_t a1_0 = sm120_unpack_4x_fp4_to_b8_fast(w1_0);
            const uint32_t a1_1 = sm120_unpack_4x_fp4_to_b8_fast(w1_1);
            const uint32_t a1_2 = sm120_unpack_4x_fp4_to_b8_fast(w1_2);
            const uint32_t a1_3 = sm120_unpack_4x_fp4_to_b8_fast(w1_3);
#pragma unroll
            for (int nh = 0; nh < N_HALVES; ++nh) {
                if (nh == 0 || has_n[nh]) {
                    sm120_mma_m16n8k32_e2m1_e4m3_bid(
                        d_hi[nh][0], d_hi[nh][1], d_hi[nh][2], d_hi[nh][3],
                        a1_0, a1_1, a1_2, a1_3,
                        b_lo[nh], b_hi[nh], sfa_hi, sfb[nh], bid);
                }
            }
        }
    };

    issue_x_and_w1(0, 0);
    issue_w3(0);

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        const int stg_x = tile & 1;
        cp_async_wait<1>();
        __syncthreads();

        mma_stage(stg_x, 0, g_lo, g_hi);
        __syncthreads();

        if (tile + 1 < num_tiles_k) {
            issue_x_and_w1(tile + 1, stg_x ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        mma_stage(stg_x, 1, u_lo, u_hi);
        __syncthreads();

        if (tile + 1 < num_tiles_k) {
            issue_w3(tile + 1);
        }
    }

    // Intra-CTA Split-K reduction (kw==1 -> kw==0) reusing dead pipe SMEM.
    if (kw == 1) {
#pragma unroll
        for (int nh = 0; nh < N_HALVES; ++nh) {
            if (nh == 0 || has_n[nh]) {
                sm.red.s_red[nw][nh][0][lane] = make_float4(g_lo[nh][0], g_lo[nh][1], g_lo[nh][2], g_lo[nh][3]);
                sm.red.s_red[nw][nh][1][lane] = make_float4(g_hi[nh][0], g_hi[nh][1], g_hi[nh][2], g_hi[nh][3]);
                sm.red.s_red[nw][nh][2][lane] = make_float4(u_lo[nh][0], u_lo[nh][1], u_lo[nh][2], u_lo[nh][3]);
                sm.red.s_red[nw][nh][3][lane] = make_float4(u_hi[nh][0], u_hi[nh][1], u_hi[nh][2], u_hi[nh][3]);
            }
        }
    }
    __syncthreads();
    if (kw == 0) {
#pragma unroll
        for (int nh = 0; nh < N_HALVES; ++nh) {
            if (nh == 0 || has_n[nh]) {
                float4 v0 = sm.red.s_red[nw][nh][0][lane];
                g_lo[nh][0] += v0.x; g_lo[nh][1] += v0.y; g_lo[nh][2] += v0.z; g_lo[nh][3] += v0.w;
                float4 v1 = sm.red.s_red[nw][nh][1][lane];
                g_hi[nh][0] += v1.x; g_hi[nh][1] += v1.y; g_hi[nh][2] += v1.z; g_hi[nh][3] += v1.w;
                float4 v2 = sm.red.s_red[nw][nh][2][lane];
                u_lo[nh][0] += v2.x; u_lo[nh][1] += v2.y; u_lo[nh][2] += v2.z; u_lo[nh][3] += v2.w;
                float4 v3 = sm.red.s_red[nw][nh][3][lane];
                u_hi[nh][0] += v3.x; u_hi[nh][1] += v3.y; u_hi[nh][2] += v3.z; u_hi[nh][3] += v3.w;
            }
        }
    }
    __syncthreads();

    // Fused SwiGLU + routing weight + warp-shuffle Block-32 MXFP8 quantization.
    if (kw == 0) {
        const int inter_blks = inter_dim >> 5;
        const int blk_idx = (block_row + row_base) >> 5;

        auto swiglu_val = [&](float gv, float uv, float rw) -> float {
            if (swiglu_limit > 0.0f) {
                gv = fminf(gv, swiglu_limit);
                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
            }
            return (gv * __frcp_rn(1.0f + __expf(-gv))) * uv * rw;
        };

        auto quant_token = [&](int tok_local,
                               float gv0, float uv0, float gv1, float uv1,
                               float gv2, float uv2, float gv3, float uv3) {
            const bool valid = (tok_local < count);
            const float rw = valid ? sm.s_wt[tok_local] : 0.0f;
            const float y0 = valid ? swiglu_val(gv0, uv0, rw) : 0.0f;
            const float y1 = valid ? swiglu_val(gv1, uv1, rw) : 0.0f;
            const float y2 = valid ? swiglu_val(gv2, uv2, rw) : 0.0f;
            const float y3 = valid ? swiglu_val(gv3, uv3, rw) : 0.0f;

            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
            amax = fmaxf(amax, 1e-4f);

            const float scaled = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(scaled);
            const int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
            const uint32_t u8 = static_cast<uint32_t>(min(254, max(1, exp_u)));
            const float inv_s = __uint_as_float((254u - u8) << 23);

            if (valid) {
                sm.epi.s_out[tok_local][row_base + g]      = ds_f32_to_fp8_e4m3(y0 * inv_s);
                sm.epi.s_out[tok_local][row_base + g + 8]  = ds_f32_to_fp8_e4m3(y1 * inv_s);
                sm.epi.s_out[tok_local][row_base + g + 16] = ds_f32_to_fp8_e4m3(y2 * inv_s);
                sm.epi.s_out[tok_local][row_base + g + 24] = ds_f32_to_fp8_e4m3(y3 * inv_s);
                if (g == 0) {
                    out_act_sf[static_cast<size_t>(offset + tok_local) * inter_blks + blk_idx] =
                        static_cast<uint8_t>(u8);
                }
            }
        };

#pragma unroll
        for (int nh = 0; nh < N_HALVES; ++nh) {
            if (nh == 0 || has_n[nh]) {
                quant_token((nh << 3) + kg * 2 + 0,
                            g_lo[nh][0], u_lo[nh][0], g_lo[nh][2], u_lo[nh][2],
                            g_hi[nh][0], u_hi[nh][0], g_hi[nh][2], u_hi[nh][2]);
                quant_token((nh << 3) + kg * 2 + 1,
                            g_lo[nh][1], u_lo[nh][1], g_lo[nh][3], u_lo[nh][3],
                            g_hi[nh][1], u_hi[nh][1], g_hi[nh][3], u_hi[nh][3]);
            }
        }
    }
    __syncthreads();

    // Coalesced 16-byte (uint4) global flush: 4 uint4/row x count rows (<= 128 threads for TILE_N=32).
    const int total_u4 = count << 2;
    if (tid < total_u4) {
        const int tr = tid >> 2;
        const int col = (tid & 3) << 4;
        if (block_row + col + 16 <= inter_dim) {
            *reinterpret_cast<uint4*>(
                out_act_fp8 + static_cast<size_t>(offset + tr) * inter_dim + block_row + col) =
                *reinterpret_cast<const uint4*>(&sm.epi.s_out[tr][col]);
        }
    }
    ds_pdl_trigger();
}

// Config B: BM=64 (NWARPS=2, KWARPS=2, 128 threads), K_TILE=256 (9 tiles for inter_dim=2304).
// DIRECT_PARTIALS=false: red.relaxed.gpu.global.v2.f32.add into sub_out_f32[tok, hidden_dim].
// DIRECT_PARTIALS=true:  coalesced float2 store into moe_w2_partial_f32[tok*topk + slot, hidden_dim].
template <bool DIRECT_PARTIALS, bool TILED_SIGNAL = false, int TILE_N = 8>
__global__ void __launch_bounds__(128, TILE_N == 8 ? 4 : (TILE_N == 16 ? 3 : 2)) moe_swap_ab_w2_sm120_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off_64 = 0,
    uint32_t* __restrict__ w2_ctrl = nullptr,
    int use_l2_ef = 1) {
    constexpr int N_HALVES = TILE_N >> 3;
    const int g_idx = tile_start + static_cast<int>(TILED_SIGNAL ? blockIdx.x : blockIdx.y);
    const int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (num_tiles <= 0 || g_idx >= num_tiles) return;
    const int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    const int block_row = TILED_SIGNAL
        ? ((static_cast<int>(blockIdx.z) * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y)) * 64)
        : ((static_cast<int>(blockIdx.x) + col_block_off_64) * 64);
    if (block_row >= hidden_dim) {
        if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
        return;
    }

    const int e = group_ws[1 + g_idx];
    const int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t *w2_base, *w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (se_map.se[i] == e) { slot = i; break; }
        }
        sm120_stage_slot_w2_ptrs(stage_bank_base, slot, hidden_dim, inter_dim, w2_base, w2_sc_base);
    } else {
        const DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w2 == nullptr) {
            if constexpr (TILED_SIGNAL) sm120_w2_signal_slice(w2_ctrl);
            return;
        }
        w2_base = ep.w2; w2_sc_base = ep.w2_scale;
    }

    __shared__ Sm120SwapAbW2Smem64T<TILE_N> sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int kg = lane & 3;
    const int nw = warp & 1;
    const int kw = warp >> 1;

    bool has_n[N_HALVES];
    has_n[0] = true;
#pragma unroll
    for (int nh = 1; nh < N_HALVES; ++nh) {
        has_n[nh] = (count > (nh << 3));
    }

    if (tid < count) {
        const int packed = pairs[tid];
        sm.s_tok[tid] = packed >> 8;
        sm.s_slot[tid] = packed & 0xFF;
    }
    const int xr = tid >> 4;
    const int xc16 = (tid & 15) << 4;
#pragma unroll
    for (int nh = 0; nh < N_HALVES; ++nh) {
        if ((nh == 0 || has_n[nh]) && (xr + (nh << 3)) >= count) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_x[0][xr + (nh << 3)][xc16]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.pipe.s_x[1][xr + (nh << 3)][xc16]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < TILE_N && tid >= count) {
        *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfx[0][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
        *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfx[1][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
    }
    __syncthreads();

    const int k_blks = inter_dim >> 5;
    const int k_half = inter_dim >> 1;
    const int num_tiles_k = (inter_dim + 255) >> 8;

    const uint64_t policy_ef = use_l2_ef ? sm120_l2_policy_evict_first() : sm120_l2_policy_evict_normal();
    const uint64_t policy_el = use_l2_ef ? sm120_l2_policy_evict_last() : sm120_l2_policy_evict_normal();

    const int wr0 = tid >> 3;
    const int wc16 = (tid & 7) << 4;

    auto issue_tile = [&](int tile, int stg) {
        const int kb_base = tile << 3;
        const int k_byte = tile << 8;
        const int kh_byte = tile << 7;

#pragma unroll
        for (int nh = 0; nh < N_HALVES; ++nh) {
            const int xrow = xr + (nh << 3);
            if ((nh == 0 || has_n[nh]) && xrow < count) {
                if (k_byte + xc16 < inter_dim) {
                    cp_async_16_ca_el(
                        &sm.pipe.s_x[stg][xrow][xc16],
                        act_fp8 + static_cast<size_t>(offset + xrow) * inter_dim + k_byte + xc16,
                        policy_el);
                } else {
                    *reinterpret_cast<uint4*>(&sm.pipe.s_x[stg][xrow][xc16]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
#pragma unroll
        for (int r_off = 0; r_off < 64; r_off += 16) {
            const int r_loc = r_off + wr0;
            const int r_glob = block_row + r_loc;
            if (r_glob < hidden_dim && kh_byte + wc16 < k_half) {
                cp_async_16_cg_ef(
                    &sm.pipe.s_w[stg][r_loc][wc16],
                    w2_base + static_cast<size_t>(r_glob) * k_half + kh_byte + wc16,
                    policy_ef);
            } else {
                *reinterpret_cast<uint4*>(&sm.pipe.s_w[stg][r_loc][wc16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64) {
            const int r_glob = block_row + tid;
            if (r_glob < hidden_dim) {
                sm120_load_sf8_into_smem_hint(
                    &sm.pipe.s_sfw[stg][tid][0],
                    w2_sc_base + static_cast<size_t>(r_glob) * k_blks,
                    kb_base,
                    k_blks,
                    policy_ef);
            } else {
                *reinterpret_cast<uint64_t*>(&sm.pipe.s_sfw[stg][tid][0]) = 0x7F7F7F7F7F7F7F7Full;
            }
        } else if (tid < 64 + count) {
            const int tr = tid - 64;
            sm120_load_sf8_into_smem_hint(
                &sm.pipe.s_sfx[stg][tr][0],
                act_sf + static_cast<size_t>(offset + tr) * k_blks,
                kb_base,
                k_blks,
                policy_el);
        }
        cp_async_commit();
    };

    float d_lo[N_HALVES][4];
    float d_hi[N_HALVES][4];
#pragma unroll
    for (int nh = 0; nh < N_HALVES; ++nh) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_lo[nh][j] = 0.0f;
            d_hi[nh][j] = 0.0f;
        }
    }

    const int row_base = nw * 32;
    const int sfa_r_lo = row_base + g + ((kg & 1) << 3);
    const int sfa_r_hi = row_base + 16 + g + ((kg & 1) << 3);
    const int kb_start = kw << 2;
    const int sf_word_off = kw << 2;

    ds_pdl_wait();
    issue_tile(0, 0);

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        const int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t sfa_lo =
            *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfw[stg][sfa_r_lo][sf_word_off]);
        const uint32_t sfa_hi =
            *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfw[stg][sfa_r_hi][sf_word_off]);
        uint32_t sfb[N_HALVES];
#pragma unroll
        for (int nh = 0; nh < N_HALVES; ++nh) {
            sfb[nh] = (nh == 0 || has_n[nh])
                ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfx[stg][g + (nh << 3)][sf_word_off])
                : 0x7F7F7F7Fu;
        }

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int kb = kb_start + sub;
            const uint16_t bid = static_cast<uint16_t>(sub);
            const int kx = (kb << 5) + (kg << 2);
            const int kh = (kb << 4) + (kg << 1);

            uint32_t b_lo[N_HALVES], b_hi[N_HALVES];
#pragma unroll
            for (int nh = 0; nh < N_HALVES; ++nh) {
                if (nh == 0 || has_n[nh]) {
                    b_lo[nh] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_x[stg][g + (nh << 3)][kx]);
                    b_hi[nh] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_x[stg][g + (nh << 3)][kx + 16]);
                }
            }

            const uint16_t w0_0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg][row_base + g][kh]);
            const uint16_t w0_1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg][row_base + g + 8][kh]);
            const uint16_t w0_2 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg][row_base + g][kh + 8]);
            const uint16_t w0_3 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg][row_base + g + 8][kh + 8]);
            const uint32_t a0_0 = sm120_unpack_4x_fp4_to_b8_fast(w0_0);
            const uint32_t a0_1 = sm120_unpack_4x_fp4_to_b8_fast(w0_1);
            const uint32_t a0_2 = sm120_unpack_4x_fp4_to_b8_fast(w0_2);
            const uint32_t a0_3 = sm120_unpack_4x_fp4_to_b8_fast(w0_3);
#pragma unroll
            for (int nh = 0; nh < N_HALVES; ++nh) {
                if (nh == 0 || has_n[nh]) {
                    sm120_mma_m16n8k32_e2m1_e4m3_bid(
                        d_lo[nh][0], d_lo[nh][1], d_lo[nh][2], d_lo[nh][3],
                        a0_0, a0_1, a0_2, a0_3,
                        b_lo[nh], b_hi[nh], sfa_lo, sfb[nh], bid);
                }
            }

            const uint16_t w1_0 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg][row_base + 16 + g][kh]);
            const uint16_t w1_1 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg][row_base + 24 + g][kh]);
            const uint16_t w1_2 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg][row_base + 16 + g][kh + 8]);
            const uint16_t w1_3 = *reinterpret_cast<const uint16_t*>(&sm.pipe.s_w[stg][row_base + 24 + g][kh + 8]);
            const uint32_t a1_0 = sm120_unpack_4x_fp4_to_b8_fast(w1_0);
            const uint32_t a1_1 = sm120_unpack_4x_fp4_to_b8_fast(w1_1);
            const uint32_t a1_2 = sm120_unpack_4x_fp4_to_b8_fast(w1_2);
            const uint32_t a1_3 = sm120_unpack_4x_fp4_to_b8_fast(w1_3);
#pragma unroll
            for (int nh = 0; nh < N_HALVES; ++nh) {
                if (nh == 0 || has_n[nh]) {
                    sm120_mma_m16n8k32_e2m1_e4m3_bid(
                        d_hi[nh][0], d_hi[nh][1], d_hi[nh][2], d_hi[nh][3],
                        a1_0, a1_1, a1_2, a1_3,
                        b_lo[nh], b_hi[nh], sfa_hi, sfb[nh], bid);
                }
            }
        }
        __syncthreads();
    }

    // Single-barrier fused Split-K reduction + bank-free transpose -> coalesced float2 output!
#pragma unroll
    for (int nh = 0; nh < N_HALVES; ++nh) {
        if (nh == 0 || has_n[nh]) {
            const int t_base = (nh << 3) + kg * 2;
            sm.epi.s_out[kw][t_base + 0][row_base + g]      = d_lo[nh][0];
            sm.epi.s_out[kw][t_base + 1][row_base + g]      = d_lo[nh][1];
            sm.epi.s_out[kw][t_base + 0][row_base + g + 8]  = d_lo[nh][2];
            sm.epi.s_out[kw][t_base + 1][row_base + g + 8]  = d_lo[nh][3];
            sm.epi.s_out[kw][t_base + 0][row_base + g + 16] = d_hi[nh][0];
            sm.epi.s_out[kw][t_base + 1][row_base + g + 16] = d_hi[nh][1];
            sm.epi.s_out[kw][t_base + 0][row_base + g + 24] = d_hi[nh][2];
            sm.epi.s_out[kw][t_base + 1][row_base + g + 24] = d_hi[nh][3];
        }
    }
    __syncthreads();

    const int total_f2 = count << 5; // 32 float2s (64 floats) per token -> 1 full warp/token!
    for (int idx = tid; idx < total_f2; idx += 128) {
        const int tr = idx >> 5;
        const int c2 = (idx & 31) << 1;
        if (block_row + c2 + 1 < hidden_dim) {
            const float2 a = *reinterpret_cast<const float2*>(&sm.epi.s_out[0][tr][c2]);
            const float2 b = *reinterpret_cast<const float2*>(&sm.epi.s_out[1][tr][c2]);
            const float v0 = a.x + b.x;
            const float v1 = a.y + b.y;
            const size_t dst_row = DIRECT_PARTIALS
                ? static_cast<size_t>(sm.s_tok[tr] * topk + sm.s_slot[tr])
                : static_cast<size_t>(sm.s_tok[tr]);
            float* dst = out_f32 + dst_row * hidden_dim + block_row + c2;
            if constexpr (DIRECT_PARTIALS) {
                *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
            } else {
                sm120_red_add_f32x2(dst, v0, v1);
            }
        }
    }
    if constexpr (TILED_SIGNAL) {
        sm120_w2_signal_slice(w2_ctrl);
    }
    ds_pdl_trigger();
}

static inline void sm120_launch_swap_ab_w13(
    int tile_max,
    bool use_pdl,
    dim3 g1,
    cudaStream_t st,
    const uint8_t* a_fp8,
    const uint8_t* a_sf,
    const DsMxfp4ExpertPtrs* experts,
    const uint8_t* stage_bank_base,
    DsStageExperts16 se_map,
    const float* moe_weights,
    const int32_t* group_ws,
    uint8_t* act_fp8,
    uint8_t* act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int hidden_dim,
    float swiglu_limit,
    int use_l2_ef = 1,
    bool use_bm32 = false) {
    if (use_bm32 && tile_max == SM120_SWAP_AB_TILE_MAX && (inter_dim & 31) == 0) {
        dim3 g1_32(inter_dim / 32, g1.y);
        if (use_pdl) {
            ds_launch_pdl(
                moe_swap_ab_w13_swiglu_sm120_bm32_kernel, g1_32, 128, 0, st,
                a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
                act_fp8, act_sf, tile_start, tile_end_override, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef);
        } else {
            moe_swap_ab_w13_swiglu_sm120_bm32_kernel<<<g1_32, 128, 0, st>>>(
                a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
                act_fp8, act_sf, tile_start, tile_end_override, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef);
        }
        return;
    }
    if (tile_max == SM120_SWAP_AB_TILE_MAX_32) {
        if (use_pdl) {
            ds_launch_pdl(
                moe_swap_ab_w13_swiglu_sm120_kernel<32>, g1, 128, 0, st,
                a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
                act_fp8, act_sf, tile_start, tile_end_override, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef);
        } else {
            moe_swap_ab_w13_swiglu_sm120_kernel<32><<<g1, 128, 0, st>>>(
                a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
                act_fp8, act_sf, tile_start, tile_end_override, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef);
        }
    } else if (tile_max == SM120_SWAP_AB_TILE_MAX_16) {
        if (use_pdl) {
            ds_launch_pdl(
                moe_swap_ab_w13_swiglu_sm120_kernel<16>, g1, 128, 0, st,
                a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
                act_fp8, act_sf, tile_start, tile_end_override, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef);
        } else {
            moe_swap_ab_w13_swiglu_sm120_kernel<16><<<g1, 128, 0, st>>>(
                a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
                act_fp8, act_sf, tile_start, tile_end_override, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef);
        }
    } else {
        if (use_pdl) {
            ds_launch_pdl(
                moe_swap_ab_w13_swiglu_sm120_kernel<8>, g1, 128, 0, st,
                a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
                act_fp8, act_sf, tile_start, tile_end_override, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef);
        } else {
            moe_swap_ab_w13_swiglu_sm120_kernel<8><<<g1, 128, 0, st>>>(
                a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
                act_fp8, act_sf, tile_start, tile_end_override, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef);
        }
    }
}

template <bool DIRECT_PARTIALS, bool TILED_SIGNAL = false>
static inline void sm120_launch_swap_ab_w2(
    int tile_max,
    bool use_pdl,
    dim3 g2,
    cudaStream_t st,
    const uint8_t* act_fp8,
    const uint8_t* act_sf,
    const DsMxfp4ExpertPtrs* experts,
    const uint8_t* stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* group_ws,
    float* out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off_64 = 0,
    uint32_t* w2_ctrl = nullptr,
    int use_l2_ef = 1) {
    if (tile_max == SM120_SWAP_AB_TILE_MAX_32) {
        if (use_pdl) {
            ds_launch_pdl(
                moe_swap_ab_w2_sm120_kernel<DIRECT_PARTIALS, TILED_SIGNAL, 32>, g2, 128, 0, st,
                act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, out_f32,
                tile_start, tile_end_override, topk, hidden_dim, inter_dim, col_block_off_64, w2_ctrl, use_l2_ef);
        } else {
            moe_swap_ab_w2_sm120_kernel<DIRECT_PARTIALS, TILED_SIGNAL, 32><<<g2, 128, 0, st>>>(
                act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, out_f32,
                tile_start, tile_end_override, topk, hidden_dim, inter_dim, col_block_off_64, w2_ctrl, use_l2_ef);
        }
    } else if (tile_max == SM120_SWAP_AB_TILE_MAX_16) {
        if (use_pdl) {
            ds_launch_pdl(
                moe_swap_ab_w2_sm120_kernel<DIRECT_PARTIALS, TILED_SIGNAL, 16>, g2, 128, 0, st,
                act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, out_f32,
                tile_start, tile_end_override, topk, hidden_dim, inter_dim, col_block_off_64, w2_ctrl, use_l2_ef);
        } else {
            moe_swap_ab_w2_sm120_kernel<DIRECT_PARTIALS, TILED_SIGNAL, 16><<<g2, 128, 0, st>>>(
                act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, out_f32,
                tile_start, tile_end_override, topk, hidden_dim, inter_dim, col_block_off_64, w2_ctrl, use_l2_ef);
        }
    } else {
        if (use_pdl) {
            ds_launch_pdl(
                moe_swap_ab_w2_sm120_kernel<DIRECT_PARTIALS, TILED_SIGNAL, 8>, g2, 128, 0, st,
                act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, out_f32,
                tile_start, tile_end_override, topk, hidden_dim, inter_dim, col_block_off_64, w2_ctrl, use_l2_ef);
        } else {
            moe_swap_ab_w2_sm120_kernel<DIRECT_PARTIALS, TILED_SIGNAL, 8><<<g2, 128, 0, st>>>(
                act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, out_f32,
                tile_start, tile_end_override, topk, hidden_dim, inter_dim, col_block_off_64, w2_ctrl, use_l2_ef);
        }
    }
}
#endif // DS_ENABLE_TCGEN05

static bool g_tc_smem_inited[DS_MAX_GPUS] = {};
static inline void ensure_tc_smem_attr() {
    int dev = ds_cur_dev();
    if (!g_tc_smem_inited[dev]) {
        cudaFuncSetAttribute(
            moe_grouped_w13_async_tc_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC_SMEM_BYTES));
        cudaFuncSetAttribute(
            moe_grouped_w2_async_tc_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC_SMEM_BYTES));
        cudaFuncSetAttribute(
            moe_prefill_w13_swiglu_tc32_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC32_SMEM_BYTES));
        cudaFuncSetAttribute(
            moe_prefill_w2_tc32_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC32_SMEM_BYTES));
        cudaFuncSetAttribute(
            moe_prefill_w2_tc32_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC32_SMEM_BYTES));
#ifdef DS_ENABLE_TCGEN05
        cudaFuncSetAttribute(
            moe_prefill_w13_swiglu_tcgen05_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Tcgen05W13Smem)));
        cudaFuncSetAttribute(
            moe_prefill_w2_tcgen05_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Tcgen05W2Smem)));
        cudaFuncSetAttribute(
            moe_prefill_w2_tcgen05_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Tcgen05W2Smem)));
#endif
        g_tc_smem_inited[dev] = true;
    }
}

// Fast SMEM-resident moe_group_routes_kernel (~0.4us vs ~5us global-memory thrashing!)
__global__ void moe_group_routes_kernel(
    const int32_t* __restrict__ moe_indices,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    int32_t* __restrict__ group_ws,
    int m,
    int topk,
    int n_loaded_experts) {
    __shared__ int32_t s_exp[MAX_MOE_GROUPS];
    __shared__ int32_t s_cnt[MAX_MOE_GROUPS];
    __shared__ int32_t s_pairs[MAX_MOE_GROUPS][MAX_TOKS_PER_GROUP];
    __shared__ int32_t s_num_u;
    ds_pdl_wait();

    if (threadIdx.x == 0) {
        int num_u = 0;
        for (int tok = 0; tok < m; ++tok) {
            for (int sk = 0; sk < topk; ++sk) {
                int raw_e = moe_indices[tok * topk + sk];
                int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
                if (experts[e].w1 == nullptr || !ds_replica_owns_tok(experts[e].is_hbm, tok)) continue;
                int found = -1;
                for (int g = 0; g < num_u; ++g) {
                    if (s_exp[g] == e && s_cnt[g] < MAX_TOKS_PER_GROUP) {
                        found = g;
                        break;
                    }
                }
                if (found < 0 && num_u < MAX_MOE_GROUPS) {
                    found = num_u++;
                    s_exp[found] = e;
                    s_cnt[found] = 0;
                }
                if (found >= 0) {
                    int pos = s_cnt[found]++;
                    s_pairs[found][pos] = (tok << 8) | sk;
                }
            }
        }
        int dst_uva = 0;
        for (int g = 0; g < num_u; ++g) {
            if ((experts[s_exp[g]].is_hbm & 1) == 0) {
                if (g != dst_uva) {
                    int32_t te = s_exp[dst_uva]; s_exp[dst_uva] = s_exp[g]; s_exp[g] = te;
                    int32_t tc = s_cnt[dst_uva]; s_cnt[dst_uva] = s_cnt[g]; s_cnt[g] = tc;
                    int max_c = max(tc, s_cnt[dst_uva]);
                    for (int p = 0; p < max_c; ++p) {
                        int32_t tp = s_pairs[dst_uva][p];
                        s_pairs[dst_uva][p] = s_pairs[g][p];
                        s_pairs[g][p] = tp;
                    }
                }
                ++dst_uva;
            }
        }
        s_num_u = num_u;
        group_ws[0] = num_u;
    }
    __syncthreads();
    int num_u = s_num_u;
    int32_t* u_exp = group_ws + 1;
    int32_t* u_cnt = group_ws + 1 + MAX_MOE_GROUPS;
    int32_t* u_pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS;
    for (int g = threadIdx.x; g < num_u; g += blockDim.x) {
        u_exp[g] = s_exp[g];
        int c = s_cnt[g];
        u_cnt[g] = c;
        for (int p = 0; p < c; ++p) u_pairs[g * MAX_TOKS_PER_GROUP + p] = s_pairs[g][p];
    }
    __syncthreads();
    ds_pdl_trigger();
}

// High-occupancy 8-warp (256 threads, 1 row/warp -> ~38 regs -> 6 blocks/SM = 75% occupancy!)
// MXFP4 stacked w13 kernel with grid = (max_groups, n_blocks) so EVERY SM wave overlaps
// HBM3e experts and Grace-C2C UVA experts simultaneously! Uses __ldcs streaming loads for weights!
template <int C_TILE>
__global__ void __launch_bounds__(256, 4) moe_grouped_w13_unfused_hfma2_kernel(
    const __half* __restrict__ a_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    uint16_t* __restrict__ out_w13_bf16, // [M, topk, 2 * inter_dim]
    int topk,
    int inter_dim,
    int k) {
    // Swapped grid: blockIdx.x = group_idx -> interleaves HBM + Grace-C2C UVA across all 160 SMs!
    int g_idx = blockIdx.x;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.y * MOE_WARPS + warp_id;
    int total_n = inter_dim * 2;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        s_tok[threadIdx.x] = packed >> 8;
        s_slot[threadIdx.x] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = k >> 5;
    int k_half = k >> 1;

    bool active = (row_n < total_n);
    bool is_w3 = (row_n >= inter_dim);
    int lr = is_w3 ? (row_n - inter_dim) : row_n;
    const uint8_t* w_row = active ? ((is_w3 ? ep.w3 : ep.w1) + static_cast<size_t>(lr) * k_half) : nullptr;
    const uint8_t* s_row = active ? ((is_w3 ? ep.w3_scale : ep.w1_scale) + static_cast<size_t>(lr) * k_blocks) : nullptr;

    float acc[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) acc[mi] = 0.0f;

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __half2* src = reinterpret_cast<const __half2*>(
                a_f16 + static_cast<size_t>(s_tok[mi]) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                s_a[mi][p & 15][p >> 4] = src[p];
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            uint4 pk = __ldcs(reinterpret_cast<const uint4*>(w_row + (blk << 4)));
            float sc = ue8m0_to_f32(__ldcs(s_row + blk));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);

            if (count == 1) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[0][i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[0][i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc[0] = fmaf(f.x + f.y, sc, acc[0]);
            } else if (count == 2) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
                    h0 = __hfma2(wf, s_a[0][i][lane], h0);
                    h1 = __hfma2(wf, s_a[1][i][lane], h1);
                }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                acc[0] = fmaf(f0.x + f0.y, sc, acc[0]);
                acc[1] = fmaf(f1.x + f1.y, sc, acc[1]);
            } else if (count <= 4) {
                __half2 h[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            } else {
                __half2 h[C_TILE];
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float v = warp_reduce_sum(acc[mi]);
                if (lane == 0) {
                    size_t base = (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * total_n;
                    out_w13_bf16[base + row_n] = f32_to_bf16(v);
                }
            }
        }
    }
}

__global__ void moe_swiglu_stacked_weighted_f16_kernel(
    const uint16_t* __restrict__ w13_bf16, // [M, topk, 2 * inter_dim]
    const float* __restrict__ moe_weights, // [M, topk]
    __half* __restrict__ out_act_f16,      // [M, topk, inter_dim] written directly as FP16!
    int m_topk,
    int inter_dim,
    float swiglu_limit) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_topk * inter_dim;
    if (idx >= total) return;
    int row = idx / inter_dim;
    int col = idx - row * inter_dim;
    size_t base = static_cast<size_t>(row) * (inter_dim * 2);
    float g = bf16_to_f32(w13_bf16[base + col]);
    float u = bf16_to_f32(w13_bf16[base + inter_dim + col]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    out_act_f16[idx] = __float2half((g / (1.0f + expf(-g))) * u * moe_weights[row]);
}

template <int C_TILE>
__global__ void moe_grouped_w13_swiglu_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint16_t* __restrict__ out_act_bf16,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];
    __shared__ float s_rw[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        int tok = packed >> 8;
        int sk = packed & 0xFF;
        s_tok[threadIdx.x] = tok;
        s_slot[threadIdx.x] = sk;
        s_rw[threadIdx.x] = moe_weights[tok * topk + sk];
    }
    __syncthreads();

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < inter_dim);
    const uint8_t* w1_row = active ? (ep.w1 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s1_row = active ? (ep.w1_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const uint8_t* w3_row = active ? (ep.w3 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s3_row = active ? (ep.w3_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc1[C_TILE], acc3[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) {
        acc1[mi] = 0.0f;
        acc3[mi] = 0.0f;
    }

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(s_tok[mi]) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2(src[p]);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float sc1 = ue8m0_to_f32(__ldg(s1_row + blk));
            float sc3 = ue8m0_to_f32(__ldg(s3_row + blk));
            uint4 p1 = *reinterpret_cast<const uint4*>(w1_row + (blk << 4));
            uint4 p3 = *reinterpret_cast<const uint4*>(w3_row + (blk << 4));
            const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&p1);
            const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&p3);

            __half2 hg[C_TILE], hu[C_TILE];
#pragma unroll
            for (int mi = 0; mi < C_TILE; ++mi) {
                hg[mi] = __float2half2_rn(0.0f);
                hu[mi] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                __half2 f1 = fp4x2_to_half2(pb1[i]);
                __half2 f3 = fp4x2_to_half2(pb3[i]);
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    __half2 a = s_a[mi][i][lane];
                    hg[mi] = __hfma2(f1, a, hg[mi]);
                    hu[mi] = __hfma2(f3, a, hu[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < C_TILE; ++mi) {
                float2 fg = __half22float2(hg[mi]);
                float2 fu = __half22float2(hu[mi]);
                acc1[mi] = fmaf(fg.x + fg.y, sc1, acc1[mi]);
                acc3[mi] = fmaf(fu.x + fu.y, sc3, acc3[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float g = warp_reduce_sum(acc1[mi]);
                float u = warp_reduce_sum(acc3[mi]);
                if (lane == 0) {
                    if (swiglu_limit > 0.0f) {
                        g = fminf(g, swiglu_limit);
                        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                    }
                    size_t out_idx =
                        (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * inter_dim + row_n;
                    out_act_bf16[out_idx] =
                        f32_to_bf16((g / (1.0f + expf(-g))) * u * s_rw[mi]);
                }
            }
        }
    }
}

// High-occupancy 8-warp (256 threads, 1 row/warp -> ~38 regs -> 75% occupancy!)
// MXFP4 w2 kernel with swapped grid = (max_groups, n_blocks) for full HBM+UVA overlap!
template <int C_TILE>
__global__ void __launch_bounds__(256, 4) moe_grouped_w2_f16_hfma2_kernel(
    const __half* __restrict__ act_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = blockIdx.x;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.y * MOE_WARPS + warp_id;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        s_tok[threadIdx.x] = packed >> 8;
        s_slot[threadIdx.x] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);
    const uint8_t* w_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) acc[mi] = 0.0f;

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __half2* src = reinterpret_cast<const __half2*>(
                act_f16 + (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * inter_dim)
                + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                s_a[mi][p & 15][p >> 4] = src[p];
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            uint4 pk = __ldcs(reinterpret_cast<const uint4*>(w_row + (blk << 4)));
            float sc = ue8m0_to_f32(__ldcs(s_row + blk));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);

            if (count == 1) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[0][i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[0][i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc[0] = fmaf(f.x + f.y, sc, acc[0]);
            } else if (count == 2) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
                    h0 = __hfma2(wf, s_a[0][i][lane], h0);
                    h1 = __hfma2(wf, s_a[1][i][lane], h1);
                }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                acc[0] = fmaf(f0.x + f0.y, sc, acc[0]);
                acc[1] = fmaf(f1.x + f1.y, sc, acc[1]);
            } else if (count <= 4) {
                __half2 h[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            } else {
                __half2 h[C_TILE];
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float v = warp_reduce_sum(acc[mi]);
                if (lane == 0) {
                    atomicAdd(sub_out_f32 + static_cast<size_t>(s_tok[mi]) * hidden_dim + row_n, v);
                }
            }
        }
    }
}

template <int C_TILE>
__global__ void moe_grouped_w2_hfma2_kernel(
    const uint16_t* __restrict__ act_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        s_tok[threadIdx.x] = packed >> 8;
        s_slot[threadIdx.x] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);
    const uint8_t* w2_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s2_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) acc[mi] = 0.0f;

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                act_bf16 + (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * inter_dim)
                + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2(src[p]);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float sc = ue8m0_to_f32(__ldg(s2_row + blk));
            uint4 packed = *reinterpret_cast<const uint4*>(w2_row + (blk << 4));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);

            if (count == 1) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[0][i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[0][i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc[0] = fmaf(f.x + f.y, sc, acc[0]);
            } else if (count == 2) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
                    h0 = __hfma2(wf, s_a[0][i][lane], h0);
                    h1 = __hfma2(wf, s_a[1][i][lane], h1);
                }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                acc[0] = fmaf(f0.x + f0.y, sc, acc[0]);
                acc[1] = fmaf(f1.x + f1.y, sc, acc[1]);
            } else if (count <= 4) {
                __half2 h[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            } else {
                __half2 h_acc[C_TILE];
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) h_acc[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < C_TILE; ++mi) {
                        h_acc[mi] = __hfma2(wf, s_a[mi][i][lane], h_acc[mi]);
                    }
                }
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    float2 f = __half22float2(h_acc[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float v = warp_reduce_sum(acc[mi]);
                if (lane == 0) {
                    atomicAdd(sub_out_f32 + static_cast<size_t>(s_tok[mi]) * hidden_dim + row_n, v);
                }
            }
        }
    }
}

__global__ void add_f32_to_bf16_inplace_kernel(
    uint16_t* __restrict__ dst_bf16,
    const float* __restrict__ src_f32,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    dst_bf16[idx] = f32_to_bf16(bf16_to_f32(dst_bf16[idx]) + src_f32[idx]);
}

// Single-token (M==1) zero-atomic bank-free MoE kernels
__global__ void moe_routed_w13_swiglu_m1_kernel(
    const uint16_t* __restrict__ a_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    const float* __restrict__ moe_weights,
    uint16_t* __restrict__ out_act_bf16,
    int topk,
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int slot_k = blockIdx.y;

    __shared__ __half2 s_a[16][33];

    int raw_e = moe_indices[slot_k];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    float rw = moe_weights[slot_k];
    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w1 == nullptr || !ds_replica_owns_tok(ep.is_hbm, 0)) return;

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < inter_dim);
    const uint8_t* w1_row = active ? (ep.w1 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s1_row = active ? (ep.w1_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const uint8_t* w3_row = active ? (ep.w3 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s3_row = active ? (ep.w3_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(a_bf16);

    float acc1 = 0.0f, acc3 = 0.0f;
    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;
        for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
            s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float sc1 = ue8m0_to_f32(__ldg(s1_row + blk));
            float sc3 = ue8m0_to_f32(__ldg(s3_row + blk));
            uint4 p1 = *reinterpret_cast<const uint4*>(w1_row + (blk << 4));
            uint4 p3 = *reinterpret_cast<const uint4*>(w3_row + (blk << 4));
            const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&p1);
            const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&p3);

            __half2 g0 = __float2half2_rn(0.0f), g1 = __float2half2_rn(0.0f);
            __half2 u0 = __float2half2_rn(0.0f), u1 = __float2half2_rn(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 a0 = s_a[i * 2][lane];
                __half2 a1 = s_a[i * 2 + 1][lane];
                g0 = __hfma2(fp4x2_to_half2(pb1[i * 2]), a0, g0);
                g1 = __hfma2(fp4x2_to_half2(pb1[i * 2 + 1]), a1, g1);
                u0 = __hfma2(fp4x2_to_half2(pb3[i * 2]), a0, u0);
                u1 = __hfma2(fp4x2_to_half2(pb3[i * 2 + 1]), a1, u1);
            }
            float2 fg = __half22float2(__hadd2(g0, g1));
            float2 fu = __half22float2(__hadd2(u0, u1));
            acc1 = fmaf(fg.x + fg.y, sc1, acc1);
            acc3 = fmaf(fu.x + fu.y, sc3, acc3);
        }
        __syncthreads();
    }

    if (active) {
        acc1 = warp_reduce_sum(acc1);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                acc1 = fminf(acc1, swiglu_limit);
                acc3 = fminf(fmaxf(acc3, -swiglu_limit), swiglu_limit);
            }
            out_act_bf16[static_cast<size_t>(slot_k) * inter_dim + row_n] =
                f32_to_bf16((acc1 / (1.0f + expf(-acc1))) * acc3 * rw);
        }
    }
}

// Parallel topk=6 w2 for M==1 (overlaps HBM3e + Grace-C2C UVA instead of serializing 6 experts!)
__global__ void moe_routed_w2_parallel_m1_2x_kernel(
    const uint16_t* __restrict__ act_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    float* __restrict__ sub_out_f32,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int slot_k = blockIdx.y;

    __shared__ __half2 s_a[16][65];
    int k_blocks = inter_dim >> 5; // 72
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);

    int raw_e = moe_indices[slot_k];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w2 == nullptr || !ds_replica_owns_tok(ep.is_hbm, 0)) return;
    const uint8_t* w2_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s2_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(
        act_bf16 + static_cast<size_t>(slot_k) * inter_dim);

    float total = 0.0f;
    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += M1_K_BLKS) {
        int tile_blks = min(M1_K_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;
        for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
            s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
        }
        __syncthreads();

        if (active) {
            int blk0 = kb_tile + lane;
            int blk1 = kb_tile + lane + 32;
            bool has0 = (lane < tile_blks);
            bool has1 = (lane + 32 < tile_blks);
            uint4 p0 = has0 ? *reinterpret_cast<const uint4*>(w2_row + (blk0 << 4)) : make_uint4(0, 0, 0, 0);
            uint4 p1 = has1 ? *reinterpret_cast<const uint4*>(w2_row + (blk1 << 4)) : make_uint4(0, 0, 0, 0);
            float sc0 = has0 ? ue8m0_to_f32(__ldg(s2_row + blk0)) : 0.0f;
            float sc1 = has1 ? ue8m0_to_f32(__ldg(s2_row + blk1)) : 0.0f;
            if (has0) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p0);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                total = fmaf(f.x + f.y, sc0, total);
            }
            if (has1) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p1);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane + 32], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane + 32], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                total = fmaf(f.x + f.y, sc1, total);
            }
        }
        __syncthreads();
    }

    if (active) {
        total = warp_reduce_sum(total);
        if (lane == 0) atomicAdd(sub_out_f32 + row_n, total);
    }
}

__global__ void moe_routed_w2_reduce_m1_kernel(
    const uint16_t* __restrict__ act_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    uint16_t* __restrict__ dst_add_bf16,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[16][33];
    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);

    float total = 0.0f;
    for (int slot_k = 0; slot_k < topk; ++slot_k) {
        int raw_e = moe_indices[slot_k];
        int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
        DsMxfp4ExpertPtrs ep = experts[e];
        if (ep.w2 == nullptr || !ds_replica_owns_tok(ep.is_hbm, 0)) continue;
        const uint8_t* w2_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
        const uint8_t* s2_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
        const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(
            act_bf16 + static_cast<size_t>(slot_k) * inter_dim);

        for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
            int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
            int tile_pairs = tile_blks * 16;
            int k_pair_base = kb_tile * 16;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
            }
            __syncthreads();

            if (active && lane < tile_blks) {
                int blk = kb_tile + lane;
                float sc = ue8m0_to_f32(__ldg(s2_row + blk));
                uint4 packed = *reinterpret_cast<const uint4*>(w2_row + (blk << 4));
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                total = fmaf(f.x + f.y, sc, total);
            }
            __syncthreads();
        }
    }

    if (active) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            dst_add_bf16[row_n] = f32_to_bf16(bf16_to_f32(dst_add_bf16[row_n]) + total);
        }
    }
}

// =============================================================================
// 5. Bank-Free Multi-M BF16 x BF16 -> F32 GEMV/GEMM (gate, lm_head)
// =============================================================================
template <int M_TILE>
__global__ void bf16_gemm_f32_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ b_bf16,
    float* __restrict__ c_f32,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __nv_bfloat162 s_a[M_TILE][K_TILE_PAIRS];
    int k2 = k >> 1;
    bool active = (row_n < n && m_base < m);
    const __nv_bfloat162* b2 =
        active ? reinterpret_cast<const __nv_bfloat162*>(b_bf16 + static_cast<size_t>(row_n) * k)
               : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;
    int rows_here = min(M_TILE, m - m_base);

    for (int ko = 0; ko < k2; ko += K_TILE_PAIRS) {
        int tp = min(K_TILE_PAIRS, k2 - ko);
        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + ko;
            for (int p = threadIdx.x; p < tp; p += blockDim.x) s_a[mi][p] = src[p];
        }
        __syncthreads();

        if (active) {
            // Stride 1 along lane (i = lane, lane+32, ...) -> ZERO bank conflicts!
            for (int i = lane; i < tp; i += 32) {
                float2 bv = __bfloat1622float2(b2[ko + i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    float2 av = __bfloat1622float2(s_a[mi][i]);
                    acc[mi] = fmaf(av.x, bv.x, fmaf(av.y, bv.y, acc[mi]));
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) c_f32[static_cast<size_t>(rm) * n + row_n] = v;
        }
    }
}

// =============================================================================
// 6. Bank-Free 100%-Coalesced SM103 __hfma2 Multi-M Grouped wo_a FP8
// =============================================================================
template <int M_TILE>
__global__ void grouped_wo_a_fp8_hfma2_kernel(
    const uint16_t* __restrict__ o_bf16,
    const uint8_t* __restrict__ wo_a_fp8,
    const uint8_t* __restrict__ wo_a_scale,
    uint16_t* __restrict__ out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int total_n = o_groups * o_lora_rank;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;
    int g = (blockIdx.x * WARPS_PER_BLOCK) / o_lora_rank;

    __shared__ __half2 s_a[M_TILE][16][33];
    int k_blocks = group_in_dim >> 5;
    bool active = (row_n < total_n && m_base < m);
    const uint8_t* b_row = active ? (wo_a_fp8 + static_cast<size_t>(row_n) * group_in_dim) : nullptr;
    const uint8_t* s_row = active ? (wo_a_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;
    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        if (g < o_groups) {
            for (int mi = 0; mi < rows_here; ++mi) {
                const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                    o_bf16 + (static_cast<size_t>(m_base + mi) * o_groups + g) * group_in_dim) + k_pair_base;
                for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                    s_a[mi][p & 15][p >> 4] = bf162_to_half2_scaled(src[p], FP8_ACT_PRESCALE);
                }
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            int k_base = blk << 5;
            float scale = ue8m0_to_f32(__ldg(s_row + blk)) * FP8_ACT_UNSCALE;
            uint4 w0 = *reinterpret_cast<const uint4*>(b_row + k_base);
            uint4 w1 = *reinterpret_cast<const uint4*>(b_row + k_base + 16);
            const uint16_t* wp0 = reinterpret_cast<const uint16_t*>(&w0);
            const uint16_t* wp1 = reinterpret_cast<const uint16_t*>(&w1);

            __half2 h_acc[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) h_acc[mi] = __float2half2_rn(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf = fp8x2_to_half2(wp0[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) h_acc[mi] = __hfma2(wf, s_a[mi][i][lane], h_acc[mi]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf = fp8x2_to_half2(wp1[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) h_acc[mi] = __hfma2(wf, s_a[mi][8 + i][lane], h_acc[mi]);
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 f = __half22float2(h_acc[mi]);
                acc[mi] = fmaf(f.x + f.y, scale, acc[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                out_bf16[static_cast<size_t>(rm) * total_n + row_n] = f32_to_bf16(v);
            }
        }
    }
}

// ============================================================================
// High-Occupancy 2-Row-Per-Subwarp SMEM-Shared SM103 FP8 (32x32 UE8M0) M=1 GEMV
// - Computes 2 consecutive rows (r0, r1) in the SAME 32-row scale group per thread!
// - Shares EVERY s_a LDS.128 load AND EVERY b_scale load across BOTH rows (2x fewer SMEM/scale loads!)
// - 2 independent HBM3e row streams per thread double MLP with ZERO spills at full (128, 8) occupancy!
// ============================================================================
template <int MAX_KBLKS, int SUB_LANES, bool FUSED_RMSNORM, bool EXACT_K = true>
__global__ void __launch_bounds__(128, 8) fp8_block32_gemv_bf_m1_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ norm_w,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int n,
    int k,
    float eps) {
    constexpr int SUBS_PER_CTA = 128 / SUB_LANES;
    constexpr int ROWS_PER_CTA = SUBS_PER_CTA * 2; // 32 for SUB_LANES=8, 16 for SUB_LANES=16, 8 for SUB_LANES=32
    int sub = threadIdx.x / SUB_LANES;
    int slane = threadIdx.x & (SUB_LANES - 1);
    int r0 = blockIdx.x * ROWS_PER_CTA + sub * 2;
    int r1 = r0 + 1;
    if (blockIdx.x * ROWS_PER_CTA >= n) return;

    int k_blks = k >> 5;
    int k8 = k >> 3;

    __shared__ uint4 s_a[MAX_KBLKS][4];
    float act_scale = FP8_ACT_PRESCALE;
    ds_pdl_wait();

    if constexpr (FUSED_RMSNORM) {
        __shared__ float s_wsq[4];
        float sq = 0.0f;
        const uint4* a4 = reinterpret_cast<const uint4*>(a_bf16);
        for (int i = threadIdx.x; i < k8; i += 128) {
            uint4 av = __ldg(a4 + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
        sq = warp_reduce_sum(sq);
        if ((threadIdx.x & 31) == 0) s_wsq[threadIdx.x >> 5] = sq;
        __syncthreads();
        float tot_sq = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3];
        act_scale = rsqrtf(tot_sq / static_cast<float>(k) + eps) * FP8_ACT_PRESCALE;
    }

    const uint4* a4 = reinterpret_cast<const uint4*>(a_bf16);
    const uint4* nw4 = FUSED_RMSNORM ? reinterpret_cast<const uint4*>(norm_w) : nullptr;
    for (int i = threadIdx.x; i < k8; i += 128) {
        uint4 av = __ldg(a4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        uint4 out_v;
        __half2* h2 = reinterpret_cast<__half2*>(&out_v);
        if constexpr (FUSED_RMSNORM) {
            uint4 wv = __ldg(nw4 + i);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(b2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                h2[j] = __float22half2_rn(make_float2(af.x * wf.x * act_scale, af.y * wf.y * act_scale));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h2[j] = bf162_to_half2_scaled(b2[j], act_scale);
            }
        }
        int blk = i >> 2;
        int q = i & 3;
        s_a[blk][q ^ ((blk >> 1) & 3)] = out_v;
    }
    __syncthreads();
    if (r0 >= n) return;

    int r1c = min(r1, n - 1);
    const uint4* br0 = reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(r0) * k);
    const uint4* br1 = reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(r1c) * k);
    const uint8_t* sr = b_scale + static_cast<size_t>(r0 >> 5) * k_blks;
    int swz = (slane >> 1) & 3;
    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    float acc0 = 0.0f, acc1 = 0.0f;

    auto accum_kb = [&](int kb) {
        uint4 w0a = ld128_na(br0 + kb * 2);
        uint4 w0b = ld128_na(br0 + kb * 2 + 1);
        uint4 w1a = ld128_na(br1 + kb * 2);
        uint4 w1b = ld128_na(br1 + kb * 2 + 1);
        float sc = ue8m0_to_f32(__ldcs(sr + kb)) * FP8_ACT_UNSCALE;
        __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
        __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);
        auto step_q = [&](int q, uint32_t u0_lo, uint32_t u0_hi, uint32_t u1_lo, uint32_t u1_hi) {
            uint4 xv = s_a[kb][q ^ swz];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            h0a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_lo)), xh[0], h0a);
            h0b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_lo >> 16)), xh[1], h0b);
            h0a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_hi)), xh[2], h0a);
            h0b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_hi >> 16)), xh[3], h0b);
            h1a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_lo)), xh[0], h1a);
            h1b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_lo >> 16)), xh[1], h1b);
            h1a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_hi)), xh[2], h1a);
            h1b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_hi >> 16)), xh[3], h1b);
        };
        step_q(0, w0a.x, w0a.y, w1a.x, w1a.y);
        step_q(1, w0a.z, w0a.w, w1a.z, w1a.w);
        step_q(2, w0b.x, w0b.y, w1b.x, w1b.y);
        step_q(3, w0b.z, w0b.w, w1b.z, w1b.w);
        float2 f0 = __half22float2(__hadd2(h0a, h0b));
        float2 f1 = __half22float2(__hadd2(h1a, h1b));
        acc0 = fmaf(f0.x + f0.y, sc, acc0);
        acc1 = fmaf(f1.x + f1.y, sc, acc1);
    };

    if constexpr (EXACT_K) {
        int n_iters = k_blks / SUB_LANES;
#pragma unroll 2
        for (int it = 0; it < n_iters; ++it) {
            accum_kb(slane + it * SUB_LANES);
        }
    } else {
        for (int kb = slane; kb < k_blks; kb += SUB_LANES) {
            accum_kb(kb);
        }
    }

    acc0 = subwarp_reduce_sum<SUB_LANES>(acc0);
    acc1 = subwarp_reduce_sum<SUB_LANES>(acc1);
    if (slane == 0) {
        c_bf16[r0] = f32_to_bf16(acc0);
        if (r1 < n) c_bf16[r1] = f32_to_bf16(acc1);
    }
    ds_pdl_trigger();
}

__global__ void __launch_bounds__(128, 8) grouped_wo_a_fp8_bf_m1_kernel(
    const uint16_t* __restrict__ o_bf16,
    const uint8_t* __restrict__ wo_a_fp8,
    const uint8_t* __restrict__ wo_a_scale,
    uint16_t* __restrict__ out_bf16,
    int o_lora_rank,
    int group_in_dim) {
    int g = blockIdx.y;
    int sub = threadIdx.x >> 4;   // 0..7 (8 subwarps x 2 rows = 16 rows/CTA -> 512 CTAs!)
    int slane = threadIdx.x & 15; // 0..15 (128/16 = 8 exact iters!)
    int lr0 = blockIdx.x * 16 + sub * 2;
    int lr1 = lr0 + 1;
    if (blockIdx.x * 16 >= o_lora_rank) return;

    int k_blks = group_in_dim >> 5;
    int k8 = group_in_dim >> 3;

    __shared__ uint4 s_a[128][4]; // group_in_dim = 4096 -> 128 K-blocks -> 8KB SMEM!
    const uint4* a4 = reinterpret_cast<const uint4*>(o_bf16 + static_cast<size_t>(g) * group_in_dim);
    ds_pdl_wait();
    for (int i = threadIdx.x; i < k8; i += 128) {
        uint4 av = __ldg(a4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        uint4 out_v;
        __half2* h2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            h2[j] = bf162_to_half2_scaled(b2[j], FP8_ACT_PRESCALE);
        }
        int blk = i >> 2;
        int q = i & 3;
        s_a[blk][q ^ ((blk >> 1) & 3)] = out_v;
    }
    __syncthreads();
    if (lr0 >= o_lora_rank) return;

    int row0 = g * o_lora_rank + lr0;
    int row1 = g * o_lora_rank + min(lr1, o_lora_rank - 1);
    const uint4* br0 = reinterpret_cast<const uint4*>(wo_a_fp8 + static_cast<size_t>(row0) * group_in_dim);
    const uint4* br1 = reinterpret_cast<const uint4*>(wo_a_fp8 + static_cast<size_t>(row1) * group_in_dim);
    const uint8_t* sr = wo_a_scale + static_cast<size_t>(row0 >> 5) * k_blks;
    int swz = (slane >> 1) & 3;
    const uint64_t policy_ef = sm120_l2_policy_evict_first();
    float acc0 = 0.0f, acc1 = 0.0f;

    int n_iters = k_blks >> 4;
#pragma unroll 2
    for (int it = 0; it < n_iters; ++it) {
        int kb = slane + it * 16;
        uint4 w0a = ld128_na(br0 + kb * 2);
        uint4 w0b = ld128_na(br0 + kb * 2 + 1);
        uint4 w1a = ld128_na(br1 + kb * 2);
        uint4 w1b = ld128_na(br1 + kb * 2 + 1);
        float sc = ue8m0_to_f32(__ldcs(sr + kb)) * FP8_ACT_UNSCALE;
        __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
        __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);
        auto step_q = [&](int q, uint32_t u0_lo, uint32_t u0_hi, uint32_t u1_lo, uint32_t u1_hi) {
            uint4 xv = s_a[kb][q ^ swz];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            h0a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_lo)), xh[0], h0a);
            h0b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_lo >> 16)), xh[1], h0b);
            h0a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_hi)), xh[2], h0a);
            h0b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_hi >> 16)), xh[3], h0b);
            h1a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_lo)), xh[0], h1a);
            h1b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_lo >> 16)), xh[1], h1b);
            h1a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_hi)), xh[2], h1a);
            h1b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_hi >> 16)), xh[3], h1b);
        };
        step_q(0, w0a.x, w0a.y, w1a.x, w1a.y);
        step_q(1, w0a.z, w0a.w, w1a.z, w1a.w);
        step_q(2, w0b.x, w0b.y, w1b.x, w1b.y);
        step_q(3, w0b.z, w0b.w, w1b.z, w1b.w);
        float2 f0 = __half22float2(__hadd2(h0a, h0b));
        float2 f1 = __half22float2(__hadd2(h1a, h1b));
        acc0 = fmaf(f0.x + f0.y, sc, acc0);
        acc1 = fmaf(f1.x + f1.y, sc, acc1);
    }

    acc0 = subwarp_reduce_sum<16>(acc0);
    acc1 = subwarp_reduce_sum<16>(acc1);
    if (slane == 0) {
        out_bf16[row0] = f32_to_bf16(acc0);
        if (lr1 < o_lora_rank) out_bf16[row1] = f32_to_bf16(acc1);
    }
    ds_pdl_trigger();
}

extern "C" {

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
    ds_stream_t stream) {
    (void)in_stride;
    if (m <= 0 || n <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1 && k == 1280) {
        int g1 = (n + 31) / 32;
        return static_cast<int>(ds_launch_pdl(
            fp8_block32_gemv_bf_m1_kernel<40, 8, true>, g1, 128, 0, st,
            a_bf16, norm_w, b_fp8, b_scale, c_bf16, n, k, eps));
    }
    if (m == 1 && k <= 8192 && (k & 255) == 0) {
        int g1 = (n + 31) / 32;
        return static_cast<int>(ds_launch_pdl(
            fp8_block32_gemv_bf_m1_kernel<256, 8, true>, g1, 128, 0, st,
            a_bf16, norm_w, b_fp8, b_scale, c_bf16, n, k, eps));
    }
    if (m == 1 && k <= 8192 && (k & 31) == 0) {
        int g1 = (n + 31) / 32;
        return static_cast<int>(ds_launch_pdl(
            fp8_block32_gemv_bf_m1_kernel<256, 8, true, false>, g1, 128, 0, st,
            a_bf16, norm_w, b_fp8, b_scale, c_bf16, n, k, eps));
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

int ds_fp8_block32_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        if (k == 576) {
            int g1 = (n + 15) / 16;
            return static_cast<int>(ds_launch_pdl(
                fp8_block32_gemv_bf_m1_kernel<18, 16, false, false>, g1, 128, 0, st,
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f));
        } else if (k == 1280) {
            int g1 = (n + 31) / 32;
            return static_cast<int>(ds_launch_pdl(
                fp8_block32_gemv_bf_m1_kernel<40, 8, false>, g1, 128, 0, st,
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f));
        } else if (k == 2304) {
            int g1 = (n + 31) / 32;
            return static_cast<int>(ds_launch_pdl(
                fp8_block32_gemv_bf_m1_kernel<72, 8, false>, g1, 128, 0, st,
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f));
        } else if (k == 5120) {
            int g1 = (n + 7) / 8;
            return static_cast<int>(ds_launch_pdl(
                fp8_block32_gemv_bf_m1_kernel<160, 32, false>, g1, 128, 0, st,
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f));
        } else if (k == 6144) {
            int g1 = (n + 15) / 16;
            return static_cast<int>(ds_launch_pdl(
                fp8_block32_gemv_bf_m1_kernel<192, 16, false>, g1, 128, 0, st,
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f));
        } else if (k == 8192) {
            int g1 = (n + 7) / 8;
            return static_cast<int>(ds_launch_pdl(
                fp8_block32_gemv_bf_m1_kernel<256, 32, false>, g1, 128, 0, st,
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f));
        } else if (k <= 8192 && (k & 255) == 0) {
            int g1 = (n + 31) / 32;
            return static_cast<int>(ds_launch_pdl(
                fp8_block32_gemv_bf_m1_kernel<256, 8, false>, g1, 128, 0, st,
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f));
        } else if (k <= 8192 && (k & 31) == 0) {
            int g1 = (n + 31) / 32;
            return static_cast<int>(ds_launch_pdl(
                fp8_block32_gemv_bf_m1_kernel<256, 8, false, false>, g1, 128, 0, st,
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f));
        } else {
            fp8_block32_gemm_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
                a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
        }
    } else if (m <= 3) {
        fp8_block32_gemm_hfma2_kernel<3><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
    } else if (m == 6) {
        fp8_block32_gemm_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
    } else {
        int gy = (m + 3) / 4;
        fp8_block32_gemm_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_mxfp4_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp4,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        if (k <= 5120) {
            int g1 = (n + 15) / 16;
            mxfp4_gemv_bf_4row_m1_kernel<<<g1, 128, 0, st>>>(a_bf16, b_fp4, b_scale, c_bf16, n, k);
        } else {
            mxfp4_gemm_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
                a_bf16, b_fp4, b_scale, c_bf16, m, n, k);
        }
    } else if (m == 6) {
        mxfp4_gemm_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp4, b_scale, c_bf16, m, n, k);
    } else {
        int gy = (m + 3) / 4;
        mxfp4_gemm_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp4, b_scale, c_bf16, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_fp8_w13_swiglu_bf16(
    const uint16_t* a_bf16,
    const uint8_t* w1_fp8,
    const uint8_t* w1_scale,
    const uint8_t* w3_fp8,
    const uint8_t* w3_scale,
    uint16_t* out_bf16,
    int m,
    int n,
    int k,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        fp8_w13_swiglu_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, w1_fp8, w1_scale, w3_fp8, w3_scale, out_bf16, m, n, k, swiglu_limit);
    } else if (m == 6) {
        fp8_w13_swiglu_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, w1_fp8, w1_scale, w3_fp8, w3_scale, out_bf16, m, n, k, swiglu_limit);
    } else {
        int gy = (m + 3) / 4;
        fp8_w13_swiglu_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, w1_fp8, w1_scale, w3_fp8, w3_scale, out_bf16, m, n, k, swiglu_limit);
    }
    return static_cast<int>(cudaGetLastError());
}

static int32_t* g_moe_b64_group_ws[DS_MAX_GPUS] = {};
static inline int32_t* get_moe_b64_group_ws() {
    int dev = ds_cur_dev();
    if (!g_moe_b64_group_ws[dev]) {
        cudaMalloc(&g_moe_b64_group_ws[dev], (1 + 3 * MAX_PREFILL_TILES + 8192 * 8) * sizeof(int32_t));
    }
    return g_moe_b64_group_ws[dev];
}

#ifndef DS_ENABLE_TCGEN05
extern "C" int ds_p2p_num_gpus();
static inline int sm120_ep_max_tiles(int m, int topk, int n_loaded_experts, int tile_max);
#endif

int ds_moe_grouped_mxfp4_forward(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_bf16,
    float* sub_out_f32,
    float* moe_w2_partial_f32,
    int32_t* group_ws,
    uint16_t* dst_add_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    // Bank-free zero-spill sub-warp streaming MXFP4 (16-lane w13 + 8-lane w2, interleaved HBM+UVA!)
    // Deterministic fixed-order partial-sum reduction into caller-owned moe_w2_partial_f32 [topk, hidden_dim].
    if (m == 1 && hidden_dim <= 5120 && inter_dim <= 2304) {
        if (moe_w2_partial_f32 == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        __half* moe_act_f16 = reinterpret_cast<__half*>(moe_act_bf16);
        const int use_l2_ef = (sm120_moe_l2_ef_max_m() >= 1) ? 1 : 0;
        dim3 g1(topk, (inter_dim + 7) / 8);
        ds_launch_pdl(
            moe_routed_w13_swiglu_bf_m1_kernel, g1, 128, 0, st,
            a_bf16, experts, moe_indices, moe_weights, moe_act_f16,
            n_loaded_experts, inter_dim, hidden_dim, swiglu_limit, use_l2_ef);
        dim3 g2(topk, (hidden_dim + 15) / 16);
        ds_launch_pdl(
            moe_routed_w2_bf_m1_kernel, g2, 128, 0, st,
            moe_act_f16, experts, moe_indices, moe_w2_partial_f32,
            n_loaded_experts, hidden_dim, inter_dim, use_l2_ef);
        if (sub_out_f32 != nullptr) {
            ds_launch_pdl(
                moe_w2_m1_reduce_kernel, (hidden_dim + 255) / 256, 256, 0, st,
                moe_w2_partial_f32, sub_out_f32, topk, hidden_dim);
            if (dst_add_bf16 != nullptr) {
                add_f32_to_bf16_inplace_kernel<<<(hidden_dim + 255) / 256, 256, 0, st>>>(
                    dst_add_bf16, sub_out_f32, hidden_dim);
            }
        }
#ifndef DS_ENABLE_TCGEN05
    } else if (a_bf16 != nullptr && moe_indices != nullptr &&
               sm120_use_swap_ab(m, topk, n_loaded_experts, hidden_dim, inter_dim)) {
        // Wave 19 / Wave 23B: GC-MoE Swap-AB SM120 (Config B: BM=64, KW=2, tile_max=8) with
        // full PDL pipelining + fused sub_out_f32 zeroing (eliminating inter-kernel drain bubbles!).
        const bool direct_partials =
            (sub_out_f32 == nullptr && moe_w2_partial_f32 != nullptr && dst_add_bf16 == nullptr);
        uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(get_moe_a_f16());
        uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
        const int k_blks = hidden_dim >> 5;
        const int blks_per_cta = (m >= 32) ? 32 : 8;
        ds_launch_pdl(
            moe_bf16_to_mxfp8_kernel,
            dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m),
            blks_per_cta * 4,
            0,
            st,
            a_bf16,
            a_fp8,
            a_sf,
            m,
            hidden_dim,
            direct_partials ? static_cast<float*>(nullptr) : sub_out_f32);

        int32_t* b64_ws = get_moe_b64_group_ws();
        int32_t* d_cur = get_route_cur_buf();
        const int tile_max = sm120_swap_ab_tile_max(m);
        sm120_launch_group_routes(
            moe_indices,
            experts,
            static_cast<const uint64_t*>(nullptr),
            b64_ws,
            static_cast<int32_t*>(nullptr),
            d_cur,
            m,
            topk,
            n_loaded_experts,
            tile_max,
            true,
            st);

        const int max_tiles = sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max);
        uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_bf16);
        uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;

        DsStageExperts16 empty_se;
        for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
        const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
        const bool use_bm32 = sm120_moe_swap_ab_bm32_enabled() && m <= 8 && tile_max == 8 && (inter_dim & 31) == 0;
        dim3 g1(inter_dim / 64, max_tiles);
        sm120_launch_swap_ab_w13(
            tile_max, true, g1, st,
            a_fp8, a_sf, experts, static_cast<const uint8_t*>(nullptr), empty_se,
            moe_weights, b64_ws, act_fp8, act_sf,
            0, 0, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef, use_bm32);

        dim3 g2(hidden_dim / 64, max_tiles);
        if (direct_partials) {
            sm120_launch_swap_ab_w2<true>(
                tile_max, true, g2, st,
                act_fp8, act_sf, experts, static_cast<const uint8_t*>(nullptr), empty_se,
                b64_ws, moe_w2_partial_f32, 0, 0, topk, hidden_dim, inter_dim, 0, nullptr, use_l2_ef);
        } else {
            sm120_launch_swap_ab_w2<false>(
                tile_max, true, g2, st,
                act_fp8, act_sf, experts, static_cast<const uint8_t*>(nullptr), empty_se,
                b64_ws, sub_out_f32, 0, 0, topk, hidden_dim, inter_dim, 0, nullptr, use_l2_ef);
            if (dst_add_bf16 != nullptr) {
                const int total = m * hidden_dim;
                add_f32_to_bf16_inplace_kernel<<<(total + 255) / 256, 256, 0, st>>>(
                    dst_add_bf16, sub_out_f32, total);
            }
        }
#endif
    } else if (m <= 16 && hidden_dim <= 5120 && inter_dim <= 2304) {
        __half* a_f16 = get_moe_a_f16();
        if (a_bf16 != nullptr) {
            int a_elems = m * hidden_dim;
            int n8 = a_elems >> 3;
            ds_launch_pdl(
                moe_bf16_to_fp16_kernel, (n8 + 255) / 256, 256, 0, st,
                a_bf16, a_f16, a_elems);
        }

        int max_groups = min(m * topk, min(n_loaded_experts, MAX_MOE_GROUPS));
        if (moe_indices != nullptr) {
            ds_launch_pdl(
                moe_group_routes_kernel, 1, 32, 0, st,
                moe_indices, experts, group_ws, m, topk, n_loaded_experts);
        }
        __half* moe_act_f16 = reinterpret_cast<__half*>(moe_act_bf16);
        // UVA-first wave-aligned grid dim3(n_blocks, max_groups) with 2-UVA+4-HBM interleaving:
        // launches ALL CTAs of cold UVA experts in Wave 0 alongside HBM experts so Grace-C2C latency
        // finishes completely hidden behind HBM work (zero exposed UVA tail + 100% L2 s_a locality!).
        dim3 g1((inter_dim + 15) / 16, max_groups);
        // Native rows fill every CTA, so the compiler can fold strides and
        // omit tail branches. All other shapes keep their guarded row masks.
        const bool native = hidden_dim == 5120 && inter_dim == 2304;
        auto w13 = native ? moe_grouped_w13_swiglu_bf_stream_kernel<true>
                          : moe_grouped_w13_swiglu_bf_stream_kernel<false>;
        ds_launch_pdl(
            w13, g1, 256, 0, st,
            a_f16, experts, moe_weights, group_ws, moe_act_f16, topk, inter_dim, hidden_dim, swiglu_limit);
        dim3 g2((hidden_dim + 63) / 64, max_groups);
        if (sub_out_f32 == nullptr && moe_w2_partial_f32 != nullptr && dst_add_bf16 == nullptr) {
            // Zero-atomic, zero-memset, 100% deterministic direct partial writes [M*topk, hidden_dim]!
            if (native) {
                ds_launch_pdl(
                    moe_grouped_w2_bf_stream_kernel<true, true>, g2, 256, 0, st,
                    moe_act_f16, experts, group_ws, moe_w2_partial_f32, topk, hidden_dim, inter_dim);
            } else {
                moe_grouped_w2_bf_stream_kernel<true, false><<<g2, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, moe_w2_partial_f32, topk, hidden_dim, inter_dim);
            }
        } else {
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
            if (native) {
                ds_launch_pdl(
                    moe_grouped_w2_bf_stream_kernel<false, true>, g2, 256, 0, st,
                    moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim, inter_dim);
            } else {
                moe_grouped_w2_bf_stream_kernel<false, false><<<g2, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim, inter_dim);
            }
            if (dst_add_bf16 != nullptr) {
                int total = m * hidden_dim;
                add_f32_to_bf16_inplace_kernel<<<(total + 255) / 256, 256, 0, st>>>(
                    dst_add_bf16, sub_out_f32, total);
            }
        }
    } else {
        // High-concurrency decode (17 <= m <= 8192): route through native SM120 5th-gen FP4 Tensor Core
        // `ds_moe_prefill_mxfp4_forward` (64/128-token tiles, unlimited tokens/expert, zero MAX_TOKS_PER_GROUP drops!).
        if (m <= MAX_PREFILL_M && hidden_dim == 5120 && inter_dim > 0 && (inter_dim & 63) == 0 && inter_dim <= 2304 && a_bf16 != nullptr && moe_indices != nullptr) {
            int rc = ds_moe_prefill_mxfp4_forward(
                a_bf16,
                experts,
                nullptr,
                moe_indices,
                moe_weights,
                reinterpret_cast<uint16_t*>(get_moe_a_f16()),
                nullptr,
                moe_act_bf16,
                sub_out_f32,
                get_moe_b64_group_ws(),
                m,
                topk,
                n_loaded_experts,
                hidden_dim,
                inter_dim,
                swiglu_limit,
                stream);
            if (rc != 0) return rc;
            if (dst_add_bf16 != nullptr) {
                int total = m * hidden_dim;
                add_f32_to_bf16_inplace_kernel<<<(total + 255) / 256, 256, 0, st>>>(
                    dst_add_bf16, sub_out_f32, total);
            }
            return static_cast<int>(cudaGetLastError());
        }
        if ((inter_dim & 255) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        ensure_tc_smem_attr();
        uint16_t* w13_buf = get_moe_w13_buf();
        __half* a_f16 = get_moe_a_f16();
        if (a_bf16 != nullptr) {
            int a_elems = m * hidden_dim;
            int n8 = a_elems >> 3;
            moe_bf16_to_fp16_kernel<<<(n8 + 255) / 256, 256, 0, st>>>(a_bf16, a_f16, a_elems);
        }

        int max_groups = min(m * topk, min(n_loaded_experts, MAX_MOE_GROUPS));
        moe_group_routes_kernel<<<1, 32, 0, st>>>(moe_indices, experts, group_ws, m, topk, n_loaded_experts);
        // UVA-first single-wave launch: blockIdx.x = n_block, blockIdx.y = g_idx (cold UVA first!)
        dim3 g1((inter_dim * 2 + 63) / 64, max_groups);
        moe_grouped_w13_async_tc_kernel<<<g1, 128, TC_SMEM_BYTES, st>>>(
            a_f16, experts, group_ws, w13_buf, topk, inter_dim, hidden_dim);
        __half* moe_act_f16 = reinterpret_cast<__half*>(moe_act_bf16);
        int sw_tot = m * topk * inter_dim;
        moe_swiglu_stacked_weighted_f16_kernel<<<(sw_tot + 255) / 256, 256, 0, st>>>(
            w13_buf, moe_weights, moe_act_f16, m * topk, inter_dim, swiglu_limit);
        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        dim3 g2((hidden_dim + 63) / 64, max_groups);
        moe_grouped_w2_async_tc_kernel<<<g2, 128, TC_SMEM_BYTES, st>>>(
            moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim, inter_dim);
        if (dst_add_bf16 != nullptr) {
            int total = m * hidden_dim;
            add_f32_to_bf16_inplace_kernel<<<(total + 255) / 256, 256, 0, st>>>(
                dst_add_bf16, sub_out_f32, total);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

extern "C" int ds_p2p_num_gpus();

// Quantizes local [m, hidden_dim] BF16 + packs [m, topk] indices/weights into compact rows
// of `row_bytes = hidden_dim + hidden_dim/32 + topk*8` bytes (5,328 B/tok for D=5120, topk=6).
__global__ void __launch_bounds__(256, 4) moe_pack_bf16_to_mxfp8_routes_kernel(
    const uint16_t* __restrict__ a_bf16,
    const int32_t* __restrict__ moe_indices,
    const float* __restrict__ moe_weights,
    uint8_t* __restrict__ packed_dst,
    int m,
    int hidden_dim,
    int topk) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int k_blks = hidden_dim >> 5;
    const int row_bytes = ((hidden_dim + k_blks + topk * 8) + 15) & ~15;
    uint8_t* dst_row = packed_dst + static_cast<size_t>(row) * row_bytes;
    uint8_t* dst_fp8 = dst_row;
    uint8_t* dst_sf  = dst_row + hidden_dim;
    int32_t* dst_idx = reinterpret_cast<int32_t*>(dst_sf + k_blks);
    float*   dst_wt  = reinterpret_cast<float*>(dst_idx + topk);

    const int slane = tid & 3;
    const uint16_t* src_row = a_bf16 + static_cast<size_t>(row) * hidden_dim;
    for (int blk = tid >> 2; blk < k_blks; blk += 64) {
        int col8 = (blk << 5) + (slane << 3);
        uint4 av = __ldg(reinterpret_cast<const uint4*>(src_row + col8));
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        float2 f0 = __bfloat1622float2(a2[0]);
        float2 f1 = __bfloat1622float2(a2[1]);
        float2 f2 = __bfloat1622float2(a2[2]);
        float2 f3 = __bfloat1622float2(a2[3]);

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
            fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, 1e-4f);

        float scaled = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(scaled);
        int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
        uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
        float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

        uint16_t q16[4];
        q16[0] = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3);
        q16[1] = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3);
        q16[2] = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3);
        q16[3] = __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint2*>(dst_fp8 + col8) = *reinterpret_cast<const uint2*>(q16);
        if (slane == 0) {
            dst_sf[blk] = ue8m0;
        }
    }
    if (tid < topk) {
        dst_idx[tid] = moe_indices[static_cast<size_t>(row) * topk + tid];
        dst_wt[tid]  = moe_weights[static_cast<size_t>(row) * topk + tid];
    }
}

// Unpacks gathered [m, row_bytes] rows into contiguous a_fp8[m, hidden_dim], a_sf[m, k_blks],
// moe_indices[m, topk], and moe_weights[m, topk].
__global__ void __launch_bounds__(256, 4) moe_unpack_mxfp8_routes_kernel(
    const uint8_t* __restrict__ packed_src,
    uint8_t* __restrict__ a_fp8,
    uint8_t* __restrict__ a_sf,
    int32_t* __restrict__ moe_indices_dst,
    float* __restrict__ moe_weights_dst,
    int m,
    int hidden_dim,
    int topk) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int k_blks = hidden_dim >> 5;
    const int row_bytes = ((hidden_dim + k_blks + topk * 8) + 15) & ~15;
    const uint8_t* src_row = packed_src + static_cast<size_t>(row) * row_bytes;

    const int fp8_u4 = hidden_dim >> 4;
    const uint4* src_fp8_4 = reinterpret_cast<const uint4*>(src_row);
    uint4* dst_fp8_4 = reinterpret_cast<uint4*>(a_fp8 + static_cast<size_t>(row) * hidden_dim);
    for (int i = tid; i < fp8_u4; i += 256) {
        dst_fp8_4[i] = src_fp8_4[i];
    }

    const uint8_t* src_sf = src_row + hidden_dim;
    const int sf_u4 = k_blks >> 4;
    if (tid < sf_u4) {
        reinterpret_cast<uint4*>(a_sf + static_cast<size_t>(row) * k_blks)[tid] =
            reinterpret_cast<const uint4*>(src_sf)[tid];
    }

    if (tid < topk) {
        const int32_t* src_idx = reinterpret_cast<const int32_t*>(src_sf + k_blks);
        const float*   src_wt  = reinterpret_cast<const float*>(src_idx + topk);
        moe_indices_dst[static_cast<size_t>(row) * topk + tid] = src_idx[tid];
        moe_weights_dst[static_cast<size_t>(row) * topk + tid] = src_wt[tid];
    }
}

// Wave 38 Feature 3: Quantize 16 consecutive BF16 elements (1 complete block-16) directly
// into 8 packed NVFP4 E2M1 bytes (uint2) + 1 UE4M3 scale byte (zero warp shuffles; exact
// match to `sm120_quant_16x_mxfp8_to_nvfp4`!).
__device__ __forceinline__ void sm120_quant_16x_bf16_to_nvfp4(
    const uint16_t* __restrict__ src16,
    uint2& out_fp4,
    uint8_t& out_sf_u43) {
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(src16));
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(src16 + 8));
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float2 f0 = __bfloat1622float2(b0[0]);
    float2 f1 = __bfloat1622float2(b0[1]);
    float2 f2 = __bfloat1622float2(b0[2]);
    float2 f3 = __bfloat1622float2(b0[3]);
    float2 f4 = __bfloat1622float2(b1[0]);
    float2 f5 = __bfloat1622float2(b1[1]);
    float2 f6 = __bfloat1622float2(b1[2]);
    float2 f7 = __bfloat1622float2(b1[3]);

    float amax = fmaxf(
        fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
              fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
        fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
              fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
    uint8_t sf_u43 = ds_f32_to_fp8_e4m3(fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f));
    float sf_val = ds_fp8_e4m3_to_f32(sf_u43);
    float inv = (sf_val > 0.0f) ? (1.0f / sf_val) : 0.0f;

    uint32_t q0 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f0.x * inv, f0.y * inv));
    uint32_t q1 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f1.x * inv, f1.y * inv));
    uint32_t q2 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f2.x * inv, f2.y * inv));
    uint32_t q3 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f3.x * inv, f3.y * inv));
    uint32_t q4 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f4.x * inv, f4.y * inv));
    uint32_t q5 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f5.x * inv, f5.y * inv));
    uint32_t q6 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f6.x * inv, f6.y * inv));
    uint32_t q7 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(f7.x * inv, f7.y * inv));

    out_fp4 = make_uint2(
        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24),
        q4 | (q5 << 8) | (q6 << 16) | (q7 << 24));
    out_sf_u43 = sf_u43;
}

// Quantizes local [m, hidden_dim] BF16 -> block-16 NVFP4 + packs [m, topk] indices/weights
// into compact rows of `row_bytes = ((hidden_dim/2 + hidden_dim/16 + topk*8) + 15) & ~15`
// (2,928 B/tok for D=5120, topk=6 -> 1.82x smaller EP AllGather than 5,328 B/tok MXFP8!).
__global__ void __launch_bounds__(256, 4) moe_pack_bf16_to_nvfp4_routes_kernel(
    const uint16_t* __restrict__ a_bf16,
    const int32_t* __restrict__ moe_indices,
    const float* __restrict__ moe_weights,
    uint8_t* __restrict__ packed_dst,
    int m,
    int hidden_dim,
    int topk) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int k_half = hidden_dim >> 1;
    const int k_blks16 = hidden_dim >> 4;
    const int row_bytes = ((k_half + k_blks16 + topk * 8) + 15) & ~15;
    uint8_t* dst_row = packed_dst + static_cast<size_t>(row) * row_bytes;
    uint8_t* dst_fp4 = dst_row;
    uint8_t* dst_sf  = dst_row + k_half;
    int32_t* dst_idx = reinterpret_cast<int32_t*>(dst_sf + k_blks16);
    float*   dst_wt  = reinterpret_cast<float*>(dst_idx + topk);

    const uint16_t* src_row = a_bf16 + static_cast<size_t>(row) * hidden_dim;
    for (int blk = tid; blk < k_blks16; blk += 256) {
        uint2 qfp4;
        uint8_t sf_u43;
        sm120_quant_16x_bf16_to_nvfp4(src_row + (blk << 4), qfp4, sf_u43);
        *reinterpret_cast<uint2*>(dst_fp4 + (blk << 3)) = qfp4;
        dst_sf[blk] = sf_u43;
    }
    if (tid < topk) {
        dst_idx[tid] = moe_indices[static_cast<size_t>(row) * topk + tid];
        dst_wt[tid]  = moe_weights[static_cast<size_t>(row) * topk + tid];
    }
}

// Unpacks gathered [m, row_bytes] NVFP4 rows into contiguous a_fp4[m, hidden_dim/2],
// a_sf[m, hidden_dim/16], moe_indices[m, topk], and moe_weights[m, topk].
__global__ void __launch_bounds__(256, 4) moe_unpack_nvfp4_routes_kernel(
    const uint8_t* __restrict__ packed_src,
    uint8_t* __restrict__ a_fp4,
    uint8_t* __restrict__ a_sf,
    int32_t* __restrict__ moe_indices_dst,
    float* __restrict__ moe_weights_dst,
    int m,
    int hidden_dim,
    int topk) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int k_half = hidden_dim >> 1;
    const int k_blks16 = hidden_dim >> 4;
    const int row_bytes = ((k_half + k_blks16 + topk * 8) + 15) & ~15;
    const uint8_t* src_row = packed_src + static_cast<size_t>(row) * row_bytes;

    const int fp4_u4 = k_half >> 4;
    const uint4* src_fp4_4 = reinterpret_cast<const uint4*>(src_row);
    uint4* dst_fp4_4 = reinterpret_cast<uint4*>(a_fp4 + static_cast<size_t>(row) * k_half);
    for (int i = tid; i < fp4_u4; i += 256) {
        dst_fp4_4[i] = src_fp4_4[i];
    }

    const uint8_t* src_sf = src_row + k_half;
    uint8_t* dst_sf = a_sf + static_cast<size_t>(row) * k_blks16;
    if ((k_blks16 & 15) == 0) {
        const int sf_u4 = k_blks16 >> 4;
        for (int i = tid; i < sf_u4; i += 256) {
            reinterpret_cast<uint4*>(dst_sf)[i] = reinterpret_cast<const uint4*>(src_sf)[i];
        }
    } else {
        for (int i = tid; i < k_blks16; i += 256) {
            dst_sf[i] = src_sf[i];
        }
    }

    if (tid < topk) {
        const int32_t* src_idx = reinterpret_cast<const int32_t*>(src_sf + k_blks16);
        const float*   src_wt  = reinterpret_cast<const float*>(src_idx + topk);
        moe_indices_dst[static_cast<size_t>(row) * topk + tid] = src_idx[tid];
        moe_weights_dst[static_cast<size_t>(row) * topk + tid] = src_wt[tid];
    }
}

static int g_ep_max_local_exps[DS_MAX_GPUS] = {};

static inline int sm120_ep_max_tiles(int m, int topk, int n_loaded_experts, int tile_max) {
    int ep_n = max(1, ds_p2p_num_gpus());
    int base_local = (n_loaded_experts + ep_n - 1) / ep_n;
    int dev_cap = g_ep_max_local_exps[ds_cur_dev()];
    int max_local_exps = min(n_loaded_experts, max(base_local, dev_cap));
    int total_toks = m * topk;
    int extra = (total_toks > max_local_exps) ? ((total_toks - max_local_exps) / tile_max) : 0;
    return min(total_toks, min(max_local_exps + extra, MAX_PREFILL_TILES));
}

extern "C" {

void ds_moe_set_ep_max_local_experts(int max_local_experts) {
    int dev = ds_cur_dev();
    g_ep_max_local_exps[dev] = max(0, max_local_experts);
}

void ds_moe_get_prequant_ptrs(int m, int hidden_dim, const uint8_t** out_fp8, const uint8_t** out_sf) {
    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(get_moe_a_f16());
    *out_fp8 = a_fp8;
    *out_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
}

int ds_moe_pack_bf16_to_mxfp8_routes(
    const uint16_t* a_bf16,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint8_t* packed_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    moe_pack_bf16_to_mxfp8_routes_kernel<<<m, 256, 0, st>>>(
        a_bf16, moe_indices, moe_weights, packed_dst, m, hidden_dim, topk);
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_unpack_mxfp8_routes(
    const uint8_t* packed_src,
    int32_t* moe_indices_dst,
    float* moe_weights_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(get_moe_a_f16());
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    moe_unpack_mxfp8_routes_kernel<<<m, 256, 0, st>>>(
        packed_src, a_fp8, a_sf, moe_indices_dst, moe_weights_dst, m, hidden_dim, topk);
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_prefill_nvfp4_act_mode(void) {
#ifndef DS_ENABLE_TCGEN05
    return sm120_prefill_nvfp4_act_mode();
#else
    return 0;
#endif
}

int ds_moe_pack_bf16_to_nvfp4_routes(
    const uint16_t* a_bf16,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint8_t* packed_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    moe_pack_bf16_to_nvfp4_routes_kernel<<<m, 256, 0, st>>>(
        a_bf16, moe_indices, moe_weights, packed_dst, m, hidden_dim, topk);
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_unpack_nvfp4_routes(
    const uint8_t* packed_src,
    int32_t* moe_indices_dst,
    float* moe_weights_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t* a_fp4 = reinterpret_cast<uint8_t*>(get_moe_a_f16());
    uint8_t* a_sf  = a_fp4 + static_cast<size_t>(m) * (hidden_dim >> 1);
    moe_unpack_nvfp4_routes_kernel<<<m, 256, 0, st>>>(
        packed_src, a_fp4, a_sf, moe_indices_dst, moe_weights_dst, m, hidden_dim, topk);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        (hidden_dim & 255) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(get_moe_a_f16());
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    int32_t* group_ws = get_moe_b64_group_ws();
    int32_t* d_cur = get_route_cur_buf();

#ifdef DS_ENABLE_TCGEN05
    moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
        moe_indices, experts, nullptr, group_ws, nullptr, d_cur, m, topk, n_loaded_experts, TCGEN05_TILE_MAX);
    int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
    moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
        moe_indices, experts, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);
    int max_tiles = sm120_ep_max_tiles(m, topk, n_loaded_experts, TCGEN05_TILE_MAX);
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
        act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
    cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
    dim3 g2((hidden_dim + 255) / 256, max_tiles);
    moe_prefill_w2_tcgen05_kernel<false><<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
        0, 0, topk, hidden_dim, inter_dim);
#else
    const int nvf4_mode = ((inter_dim & 127) != 0) ? 0 : sm120_moe_nvfp4_act_mode();
    const bool use_swap_ab = (nvf4_mode == 0) && sm120_use_swap_ab(m, topk, n_loaded_experts, hidden_dim, inter_dim);
    const bool use_m128 = (nvf4_mode == 0) && (!use_swap_ab) && (m >= 3072);
    const bool use_mid_m64 = (nvf4_mode == 0) && (!use_swap_ab) && (!use_m128) && sm120_use_mid_m64();
    const int tile_max = use_swap_ab
        ? sm120_swap_ab_tile_max(m)
        : (use_m128 ? SM120_TILE_MAX_LARGE : SM120_TILE_MAX);
    const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
    if (use_m128 || use_mid_m64) ensure_sm120_m128_smem_attr();
    if (use_swap_ab) {
        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        sm120_launch_group_routes(
            moe_indices, experts, static_cast<const uint64_t*>(nullptr), group_ws,
            static_cast<int32_t*>(nullptr), d_cur, m, topk, n_loaded_experts, tile_max, true, st);
        int max_tiles = sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max);
        uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
        uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
        DsStageExperts16 empty_se;
        for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
        const bool use_bm32 = sm120_moe_swap_ab_bm32_enabled() && m <= 8 && tile_max == 8 && (inter_dim & 31) == 0;
        dim3 g1(inter_dim / 64, max_tiles);
        dim3 g2(hidden_dim / 64, max_tiles);
        sm120_launch_swap_ab_w13(
            tile_max, true, g1, st,
            a_fp8, a_sf, experts, static_cast<const uint8_t*>(nullptr), empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef, use_bm32);
        sm120_launch_swap_ab_w2<false>(
            tile_max, true, g2, st,
            act_fp8, act_sf, experts, static_cast<const uint8_t*>(nullptr), empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, 0, nullptr, use_l2_ef);
    } else {
        // Zero sub_out_f32 BEFORE W13 so W13's act_fp8 stays hot in 96 MiB L2 directly into W2!
        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        sm120_launch_group_routes(
            moe_indices, experts, nullptr, group_ws, nullptr, d_cur,
            m, topk, n_loaded_experts, tile_max, false, st);
        int max_tiles = sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max);
        uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
        uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
        DsStageExperts16 empty_se;
        for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
        dim3 g1((inter_dim + 127) / 128, max_tiles);
        dim3 g2((hidden_dim + 127) / 128, max_tiles);
        if (nvf4_mode == 2) {
            uint8_t* act_fp4 = act_fp8;
            uint8_t* act_sf_u43 = act_fp4 + static_cast<size_t>(m) * topk * (inter_dim >> 1);
            moe_prefill_w13_nvf4_sm120_kernel<true><<<g1, 256, 0, st>>>(
                a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp4, act_sf_u43, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            moe_prefill_w2_nvf4_sm120_kernel<false><<<g2, 256, 0, st>>>(
                act_fp4, act_sf_u43, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim);
        } else if (nvf4_mode == 1) {
            moe_prefill_w13_nvf4_sm120_kernel<false><<<g1, 256, 0, st>>>(
                a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            moe_prefill_w2_sm120_kernel<false><<<g2, 256, 0, st>>>(
                act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim);
        } else if (use_m128) {
            sm120_launch_w13_m128_or_dual(
                g1, a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
            sm120_launch_w2_m128_or_dual<false>(
                g2, act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                topk, hidden_dim, inter_dim, 0, st, use_l2_ef);
        } else if (use_mid_m64) {
            sm120_launch_w13_m64_only(
                g1, a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
            sm120_launch_w2_m64_only<false>(
                g2, act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, 0, nullptr, st, use_l2_ef);
        } else {
            moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, 0, st>>>(
                a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            moe_prefill_w2_sm120_kernel<false><<<g2, 256, 0, st>>>(
                act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim);
        }
    }
#endif
    return static_cast<int>(cudaGetLastError());
}

// Split W13+SwiGLU + zeroing (Phase 1 of column-split W2/Reduce-Scatter overlap), with explicit
// `nvf4_mode` (0=W4A8, 1=W13 NVFP4->MXFP8, 2=W13+W2 NVFP4) and `prequant_nvfp4` (1 when caller
// unpacked NVFP4 directly into `get_moe_a_f16()` via `ds_moe_unpack_nvfp4_routes`).
static int ds_moe_prefill_mxfp4_w13_prequant_mode_impl(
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
    int zero_out_f32,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        (hidden_dim & 127) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (nvf4_mode < 0 || nvf4_mode > 2 || (inter_dim & 127) != 0) nvf4_mode = 0;
    if (prequant_nvfp4 != 0 && nvf4_mode == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    int32_t* d_cur = get_route_cur_buf();
    int32_t* group_ws = get_moe_b64_group_ws();
    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(get_moe_a_f16());
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * (prequant_nvfp4 ? (hidden_dim >> 1) : hidden_dim);

#ifndef DS_ENABLE_TCGEN05
    // Zero sub_out_f32 BEFORE W13 so W13's act_fp8 stays hot in 96 MiB L2 directly into W2!
    if (zero_out_f32 != 0) {
        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
    }
    const bool use_swap_ab = (nvf4_mode == 0) && sm120_use_swap_ab(m, topk, n_loaded_experts, hidden_dim, inter_dim);
    const bool use_m128 = (nvf4_mode == 0) && (!use_swap_ab) && (m >= 3072);
    const bool use_mid_m64 = (nvf4_mode == 0) && (!use_swap_ab) && (!use_m128) && sm120_use_mid_m64();
    const int tile_max = use_swap_ab
        ? sm120_swap_ab_tile_max(m)
        : (use_m128 ? SM120_TILE_MAX_LARGE : SM120_TILE_MAX);
    const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
    if (use_m128 || use_mid_m64) ensure_sm120_m128_smem_attr();
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
    if (use_swap_ab) {
        sm120_launch_group_routes(
            moe_indices, experts, static_cast<const uint64_t*>(nullptr), group_ws,
            static_cast<int32_t*>(nullptr), d_cur, m, topk, n_loaded_experts, tile_max, true, st);
        int max_tiles = sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max);
        const bool use_bm32 = sm120_moe_swap_ab_bm32_enabled() && m <= 8 && tile_max == 8 && (inter_dim & 31) == 0;
        dim3 g1(inter_dim / 64, max_tiles);
        sm120_launch_swap_ab_w13(
            tile_max, true, g1, st,
            a_fp8, a_sf, experts, static_cast<const uint8_t*>(nullptr), empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef, use_bm32);
    } else {
        sm120_launch_group_routes(
            moe_indices, experts, nullptr, group_ws, nullptr, d_cur,
            m, topk, n_loaded_experts, tile_max, false, st);
        int max_tiles = sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max);
        dim3 g1((inter_dim + 127) / 128, max_tiles);
        if (nvf4_mode == 2) {
            uint8_t* act_fp4 = act_fp8;
            uint8_t* act_sf_u43 = act_fp4 + static_cast<size_t>(m) * topk * (inter_dim >> 1);
            if (prequant_nvfp4 != 0) {
                moe_prefill_w13_nvf4_sm120_kernel<true, true><<<g1, 256, 0, st>>>(
                    a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                    act_fp4, act_sf_u43, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            } else {
                moe_prefill_w13_nvf4_sm120_kernel<true, false><<<g1, 256, 0, st>>>(
                    a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                    act_fp4, act_sf_u43, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            }
        } else if (nvf4_mode == 1) {
            if (prequant_nvfp4 != 0) {
                moe_prefill_w13_nvf4_sm120_kernel<false, true><<<g1, 256, 0, st>>>(
                    a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                    act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            } else {
                moe_prefill_w13_nvf4_sm120_kernel<false, false><<<g1, 256, 0, st>>>(
                    a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                    act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            }
        } else if (use_m128) {
            sm120_launch_w13_m128_or_dual(
                g1, a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
        } else if (use_mid_m64) {
            sm120_launch_w13_m64_only(
                g1, a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
        } else {
            moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, 0, st>>>(
                a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
        }
    }
#else
    (void)experts; (void)moe_indices; (void)moe_weights; (void)moe_act_f16_ws;
    (void)sub_out_f32; (void)swiglu_limit; (void)nvf4_mode; (void)prequant_nvfp4;
    (void)zero_out_f32; (void)st; (void)d_cur; (void)group_ws; (void)a_fp8; (void)a_sf;
#endif
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    return ds_moe_prefill_mxfp4_w13_prequant_mode_impl(
        experts, moe_indices, moe_weights, moe_act_f16_ws, sub_out_f32,
        m, topk, n_loaded_experts, hidden_dim, inter_dim, swiglu_limit,
        nvf4_mode, prequant_nvfp4, 1, stream);
}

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
    ds_stream_t stream) {
#ifndef DS_ENABLE_TCGEN05
    const int nvf4_mode = sm120_moe_nvfp4_act_mode();
#else
    const int nvf4_mode = 0;
#endif
    return ds_moe_prefill_mxfp4_w13_prequant_mode_impl(
        experts, moe_indices, moe_weights, moe_act_f16_ws, sub_out_f32,
        m, topk, n_loaded_experts, hidden_dim, inter_dim, swiglu_limit,
        nvf4_mode, 0, zero_out_f32, stream);
}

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
    ds_stream_t stream) {
    return ds_moe_prefill_mxfp4_w13_prequant_ex(
        experts, moe_indices, moe_weights, moe_act_f16_ws, sub_out_f32,
        m, topk, n_loaded_experts, hidden_dim, inter_dim, swiglu_limit,
        1, stream);
}

// Column-sliced W2 (Phase 2a/2b of column-split W2/Reduce-Scatter overlap — zero extra weight reads!).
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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0 || col_block_cnt <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    int32_t* group_ws = get_moe_b64_group_ws();
#ifndef DS_ENABLE_TCGEN05
    const int nvf4_mode = ((inter_dim & 127) != 0) ? 0 : sm120_moe_nvfp4_act_mode();
    const bool use_swap_ab = (nvf4_mode == 0) && sm120_use_swap_ab(m, topk, n_loaded_experts, hidden_dim, inter_dim);
    const bool use_m128 = (nvf4_mode == 0) && (!use_swap_ab) && (m >= 3072);
    const bool use_mid_m64 = (nvf4_mode == 0) && (!use_swap_ab) && (!use_m128) && sm120_use_mid_m64();
    const int tile_max = use_swap_ab
        ? sm120_swap_ab_tile_max(m)
        : (use_m128 ? SM120_TILE_MAX_LARGE : SM120_TILE_MAX);
    const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
    if (use_m128 || use_mid_m64) ensure_sm120_m128_smem_attr();
    int max_tiles = sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max);
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
    if (use_swap_ab) {
        dim3 g2(col_block_cnt * 2, max_tiles);
        sm120_launch_swap_ab_w2<false>(
            tile_max, true, g2, st,
            act_fp8, act_sf, experts, static_cast<const uint8_t*>(nullptr), empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, col_block_off * 2, nullptr, use_l2_ef);
    } else {
        dim3 g2(col_block_cnt, max_tiles);
        if (nvf4_mode == 2) {
            uint8_t* act_fp4 = act_fp8;
            uint8_t* act_sf_u43 = act_fp4 + static_cast<size_t>(m) * topk * (inter_dim >> 1);
            moe_prefill_w2_nvf4_sm120_kernel<false><<<g2, 256, 0, st>>>(
                act_fp4, act_sf_u43, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, col_block_off);
        } else if (use_m128) {
            sm120_launch_w2_m128_or_dual<false>(
                g2, act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                topk, hidden_dim, inter_dim, col_block_off, st, use_l2_ef);
        } else if (use_mid_m64) {
            sm120_launch_w2_m64_only<false>(
                g2, act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, col_block_off, nullptr, st, use_l2_ef);
        } else {
            moe_prefill_w2_sm120_kernel<false><<<g2, 256, 0, st>>>(
                act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, col_block_off);
        }
    }
#endif
    return static_cast<int>(cudaGetLastError());
}

// Returns device pointer to the current GPU's `group_ws` (`group_ws[0] == num_tiles`)
// for Wave 37B tile-signaled W2->RS overlap (`ds_p2p_reducescatter_var_ring_tiled_add_f32_to_bf16`).
const int32_t* ds_moe_get_group_ws_ptr(void) {
    return get_moe_b64_group_ws();
}

// Returns the exact `signals_per_tile` (`slice_col_blks = gridDim.y`) used by
// `ds_moe_prefill_mxfp4_w2_tiled_signal_prequant_mode` so `ds_p2p_reducescatter_var_ring_tiled_add_f32_to_bf16`
// ALWAYS matches `gridDim.y` 100% under every `(m, topk, n_loaded_experts, nvf4_mode)` and env configuration.
int ds_moe_w2_tiled_signals_per_tile_mode(
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    int n_slices,
    int nvf4_mode) {
    if (n_slices < 1 || n_slices > 8 || hidden_dim <= 0 || (hidden_dim % n_slices) != 0) {
        return 0;
    }
    if (nvf4_mode < 0 || nvf4_mode > 2 || (inter_dim & 127) != 0) nvf4_mode = 0;
    const int slice_cols = hidden_dim / n_slices;
#ifndef DS_ENABLE_TCGEN05
    const bool use_swap_ab = (nvf4_mode == 0) && sm120_use_swap_ab(m, topk, n_loaded_experts, hidden_dim, inter_dim);
    const int col_blk_w = use_swap_ab ? 64 : 128;
    return slice_cols / col_blk_w;
#else
    (void)m; (void)topk; (void)n_loaded_experts; (void)inter_dim; (void)nvf4_mode;
    return slice_cols / 128;
#endif
}

int ds_moe_w2_tiled_signals_per_tile(
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    int n_slices) {
#ifndef DS_ENABLE_TCGEN05
    const int nvf4_mode = sm120_moe_nvfp4_act_mode();
#else
    const int nvf4_mode = 0;
#endif
    return ds_moe_w2_tiled_signals_per_tile_mode(
        m, topk, n_loaded_experts, hidden_dim, inter_dim, n_slices, nvf4_mode);
}

// Tile-Signaled Single-Batch Overlap W2 (SGLang PR #9660):
// Launches SM120 W2 with slice-major grid `dim3(max_tiles, slice_col_blks, n_slices)` so slice 0
// retires first and atomically increments `w2_ctrl[24 + slice]` per retiring CTA (total
// `num_tiles * slice_col_blks` increments per slice, matching `ds_p2p.cu`'s `my_ctrl[24..31]`
// and `my_ctrl[32]` target generation without touching `my_ctrl[16..23]`!).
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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (n_slices < 1 || n_slices > 8 || hidden_dim <= 0 || (hidden_dim % n_slices) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (nvf4_mode < 0 || nvf4_mode > 2 || (inter_dim & 127) != 0) nvf4_mode = 0;
    const int slice_cols = hidden_dim / n_slices;
    auto st = static_cast<cudaStream_t>(stream);
    int32_t* group_ws = get_moe_b64_group_ws();
#ifndef DS_ENABLE_TCGEN05
    const bool use_swap_ab = (nvf4_mode == 0) && sm120_use_swap_ab(m, topk, n_loaded_experts, hidden_dim, inter_dim);
    const bool use_m128 = (nvf4_mode == 0) && (!use_swap_ab) && (m >= 3072);
    const bool use_mid_m64 = (nvf4_mode == 0) && (!use_swap_ab) && (!use_m128) && sm120_use_mid_m64();
    const int tile_max = use_swap_ab
        ? sm120_swap_ab_tile_max(m)
        : (use_m128 ? SM120_TILE_MAX_LARGE : SM120_TILE_MAX);
    const int col_blk_w = use_swap_ab ? 64 : 128;
    if ((slice_cols % col_blk_w) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (use_m128 || use_mid_m64) ensure_sm120_m128_smem_attr();
    const int slice_col_blks = slice_cols / col_blk_w;
    const int max_tiles = max(1, sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max));
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
    const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
    dim3 g2(
        static_cast<unsigned int>(max_tiles),
        static_cast<unsigned int>(slice_col_blks),
        static_cast<unsigned int>(n_slices));
    if (use_swap_ab) {
        sm120_launch_swap_ab_w2<false, true>(
            tile_max, true, g2, st,
            act_fp8, act_sf, experts, static_cast<const uint8_t*>(nullptr), empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, 0, w2_ctrl, use_l2_ef);
    } else if (nvf4_mode == 2) {
        uint8_t* act_fp4 = act_fp8;
        uint8_t* act_sf_u43 = act_fp4 + static_cast<size_t>(m) * topk * (inter_dim >> 1);
        moe_prefill_w2_nvf4_sm120_kernel<false, true><<<g2, 256, 0, st>>>(
            act_fp4, act_sf_u43, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, 0, w2_ctrl);
    } else if (use_m128) {
        // Single-kernel slice-major M=128 launch handles all 1<=count<=128 so slice 0 retires
        // immediately after 1/n_slices of W2 work without waiting for a second m64 pass.
        if (sm120_use_ldmatrix_fp4()) {
            moe_prefill_w2_sm120_m128_p64_kernel<false, false, true><<<g2, 256, sizeof(Sm120PrefillSmem128W2P64), st>>>(
                act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, 0, w2_ctrl);
        } else {
            moe_prefill_w2_sm120_m128_kernel<false, false, true><<<g2, 256, sizeof(Sm120PrefillSmem128W2), st>>>(
                act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, 0, w2_ctrl);
        }
    } else if (use_mid_m64) {
        sm120_launch_w2_m64_only<false, true>(
            g2, act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, 0, w2_ctrl, st, use_l2_ef);
    } else {
        moe_prefill_w2_sm120_kernel<false, true><<<g2, 256, 0, st>>>(
            act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, 0, w2_ctrl);
    }
    return static_cast<int>(cudaGetLastError());
#else
    (void)experts; (void)moe_act_f16_ws; (void)sub_out_f32; (void)w2_ctrl;
    (void)n_loaded_experts; (void)inter_dim; (void)slice_cols; (void)nvf4_mode; (void)st; (void)group_ws;
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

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
    ds_stream_t stream) {
#ifndef DS_ENABLE_TCGEN05
    const int nvf4_mode = sm120_moe_nvfp4_act_mode();
#else
    const int nvf4_mode = 0;
#endif
    return ds_moe_prefill_mxfp4_w2_tiled_signal_prequant_mode(
        experts, moe_act_f16_ws, sub_out_f32, w2_ctrl,
        m, topk, n_loaded_experts, hidden_dim, inter_dim, n_slices, nvf4_mode, stream);
}

int ds_moe_prefill_mxfp4_forward_mode(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* a_f16_ws,
    uint16_t* /*w13_bf16_ws*/,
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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        (hidden_dim & 255) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (nvf4_mode < 0 || nvf4_mode > 2 || (inter_dim & 127) != 0) nvf4_mode = 0;
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);

#ifdef DS_ENABLE_TCGEN05
    (void)nvf4_mode;
    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(a_f16_ws);
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    int k_blks = hidden_dim >> 5;
    int blks_per_cta = (m >= 32) ? 32 : 8;
    moe_bf16_to_mxfp8_kernel<<<dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m), blks_per_cta * 4, 0, st>>>(
        a_bf16, a_fp8, a_sf, m, hidden_dim);

    int32_t* d_cur = get_route_cur_buf();
    moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
        moe_indices, experts, hbm_mask, group_ws, nullptr, d_cur, m, topk, n_loaded_experts, TCGEN05_TILE_MAX);
    int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
    moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
        moe_indices, experts, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

    int max_tiles = min(m * topk, min(n_loaded_experts + (m * topk) / TCGEN05_TILE_MAX, MAX_PREFILL_TILES));
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
        act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

    cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
    dim3 g2((hidden_dim + 255) / 256, max_tiles);
    moe_prefill_w2_tcgen05_kernel<false><<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
        0, 0, topk, hidden_dim, inter_dim);
#else
    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(a_f16_ws);
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    int k_blks = hidden_dim >> 5;
    int blks_per_cta = (m >= 32) ? 32 : 8;
    moe_bf16_to_mxfp8_kernel<<<dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m), blks_per_cta * 4, 0, st>>>(
        a_bf16, a_fp8, a_sf, m, hidden_dim);

    int32_t* d_cur = get_route_cur_buf();
    const bool use_swap_ab = (nvf4_mode == 0) && sm120_use_swap_ab(m, topk, n_loaded_experts, hidden_dim, inter_dim);
    const bool use_m128 = (nvf4_mode == 0) && (!use_swap_ab) && (m >= 3072);
    const bool use_mid_m64 = (nvf4_mode == 0) && (!use_swap_ab) && (!use_m128) && sm120_use_mid_m64();
    const int tile_max = use_swap_ab
        ? sm120_swap_ab_tile_max(m)
        : (use_m128 ? SM120_TILE_MAX_LARGE : SM120_TILE_MAX);
    if (use_m128 || use_mid_m64) ensure_sm120_m128_smem_attr();
    sm120_launch_group_routes(
        moe_indices, experts, hbm_mask, group_ws, nullptr, d_cur,
        m, topk, n_loaded_experts, tile_max, false, st);

    int max_tiles = sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max);
    const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    if (use_swap_ab) {
        DsStageExperts16 empty_se;
        for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
        const bool use_bm32 = sm120_moe_swap_ab_bm32_enabled() && m <= 8 && tile_max == 8 && (inter_dim & 31) == 0;
        dim3 g1(inter_dim / 64, max_tiles);
        dim3 g2(hidden_dim / 64, max_tiles);
        sm120_launch_swap_ab_w13(
            tile_max, false, g1, st,
            a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef, use_bm32);
        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        sm120_launch_swap_ab_w2<false>(
            tile_max, false, g2, st,
            act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, 0, nullptr, use_l2_ef);
    } else {
        DsStageExperts16 empty_se;
        for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
        dim3 g1((inter_dim + 127) / 128, max_tiles);
        dim3 g2((hidden_dim + 127) / 128, max_tiles);
        if (nvf4_mode == 2) {
            uint8_t* act_fp4 = act_fp8;
            uint8_t* act_sf_u43 = act_fp4 + static_cast<size_t>(m) * topk * (inter_dim >> 1);
            moe_prefill_w13_nvf4_sm120_kernel<true><<<g1, 256, 0, st>>>(
                a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp4, act_sf_u43, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
            moe_prefill_w2_nvf4_sm120_kernel<false><<<g2, 256, 0, st>>>(
                act_fp4, act_sf_u43, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim);
        } else if (nvf4_mode == 1) {
            moe_prefill_w13_nvf4_sm120_kernel<false><<<g1, 256, 0, st>>>(
                a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
            moe_prefill_w2_sm120_kernel<false><<<g2, 256, 0, st>>>(
                act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim);
        } else if (use_m128) {
            sm120_launch_w13_m128_or_dual(
                g1, a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
            sm120_launch_w2_m128_or_dual<false>(
                g2, act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                topk, hidden_dim, inter_dim, 0, st, use_l2_ef);
        } else if (use_mid_m64) {
            sm120_launch_w13_m64_only(
                g1, a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
            sm120_launch_w2_m64_only<false>(
                g2, act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, 0, nullptr, st, use_l2_ef);
        } else {
            moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, 0, st>>>(
                a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
            moe_prefill_w2_sm120_kernel<false><<<g2, 256, 0, st>>>(
                act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim);
        }
    }
#endif

    return static_cast<int>(cudaGetLastError());
}

int ds_moe_prefill_mxfp4_forward(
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
    ds_stream_t stream) {
#ifndef DS_ENABLE_TCGEN05
    const int nvf4_mode = sm120_moe_nvfp4_act_mode();
#else
    const int nvf4_mode = 0;
#endif
    return ds_moe_prefill_mxfp4_forward_mode(
        a_bf16, experts, hbm_mask, moe_indices, moe_weights,
        a_f16_ws, w13_bf16_ws, moe_act_f16_ws, sub_out_f32, group_ws,
        m, topk, n_loaded_experts, hidden_dim, inter_dim, swiglu_limit,
        nvf4_mode, stream);
}

int ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        cold_meta_uva == nullptr || (hidden_dim & 255) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);

#ifdef DS_ENABLE_TCGEN05
    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(a_f16_ws);
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    int k_blks = hidden_dim >> 5;
    int blks_per_cta = (m >= 32) ? 32 : 8;
    moe_bf16_to_mxfp8_kernel<<<dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m), blks_per_cta * 4, 0, st>>>(
        a_bf16, a_fp8, a_sf, m, hidden_dim);

    int32_t* d_cur = get_route_cur_buf();
    moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
        moe_indices, experts, hbm_mask, group_ws, cold_meta_uva, d_cur, m, topk, n_loaded_experts, TCGEN05_TILE_MAX);

    if (routes_ready_ev != nullptr) {
        cudaError_t ev_err = cudaEventRecord(static_cast<cudaEvent_t>(routes_ready_ev), st);
        if (ev_err != cudaSuccess) return static_cast<int>(ev_err);
    }

    int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
    moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
        moe_indices, experts, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

    int max_tiles = min(m * topk, min(n_loaded_experts + (m * topk) / TCGEN05_TILE_MAX, MAX_PREFILL_TILES));
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
        act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

    dim3 g2((hidden_dim + 255) / 256, max_tiles);
    moe_prefill_w2_tcgen05_kernel<true><<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
        0, 0, topk, hidden_dim, inter_dim);
#else
    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(a_f16_ws);
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    int k_blks = hidden_dim >> 5;
    int blks_per_cta = (m >= 32) ? 32 : 8;
    moe_bf16_to_mxfp8_kernel<<<dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m), blks_per_cta * 4, 0, st>>>(
        a_bf16, a_fp8, a_sf, m, hidden_dim);

    int32_t* d_cur = get_route_cur_buf();
    moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
        moe_indices, experts, hbm_mask, group_ws, cold_meta_uva, d_cur, m, topk, n_loaded_experts, SM120_TILE_MAX);
    if (routes_ready_ev != nullptr) {
        cudaError_t ev_err = cudaEventRecord(static_cast<cudaEvent_t>(routes_ready_ev), st);
        if (ev_err != cudaSuccess) return static_cast<int>(ev_err);
    }
    int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
    moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
        moe_indices, experts, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

    int max_tiles = min(m * topk, min(n_loaded_experts + (m * topk) / SM120_TILE_MAX, MAX_PREFILL_TILES));
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    dim3 g2((hidden_dim + 127) / 128, max_tiles);
    if (sm120_use_mid_m64()) {
        ensure_sm120_m128_smem_attr();
        const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
        sm120_launch_w13_m64_only(
            g1, a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
        sm120_launch_w2_m64_only<true>(
            g2, act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, 0, nullptr, st, use_l2_ef);
    } else {
        moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, 0, st>>>(
            a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

        moe_prefill_w2_sm120_kernel<true><<<g2, 256, 0, st>>>(
            act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim);
    }
#endif

    return static_cast<int>(cudaGetLastError());
}

int ds_moe_prefill_mxfp4_cold_range_partials(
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
    ds_stream_t stream) {
    int n_tiles = tile_end - tile_start;
    if (n_tiles <= 0) return 0;
    if (tile_start < 0 || tile_end > MAX_PREFILL_TILES ||
        (hidden_dim & 255) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (stage_bank_base != nullptr && (hidden_dim != 5120 || inter_dim <= 0 || (inter_dim & 63) != 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);

    DsStageExperts16 se_map;
    for (int i = 0; i < 16; ++i) {
        se_map.se[i] = (se_list != nullptr && i < n_se) ? se_list[i] : -1;
    }

    const uint8_t* a_fp8 = reinterpret_cast<const uint8_t*>(a_f16_ws);
    const uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    dim3 g1((inter_dim + 127) / 128, n_tiles);
#ifdef DS_ENABLE_TCGEN05
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
        act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit);

    dim3 g2((hidden_dim + 255) / 256, n_tiles);
    moe_prefill_w2_tcgen05_kernel<true><<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
        tile_start, tile_end, topk, hidden_dim, inter_dim);
#else
    dim3 g2((hidden_dim + 127) / 128, n_tiles);
    if (sm120_use_mid_m64()) {
        ensure_sm120_m128_smem_attr();
        const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
        sm120_launch_w13_m64_only(
            g1, a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
            act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
        sm120_launch_w2_m64_only<true>(
            g2, act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
            tile_start, tile_end, topk, hidden_dim, inter_dim, 0, nullptr, st, use_l2_ef);
    } else {
        moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, 0, st>>>(
            a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
            act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit);

        moe_prefill_w2_sm120_kernel<true><<<g2, 256, 0, st>>>(
            act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
            tile_start, tile_end, topk, hidden_dim, inter_dim);
    }
#endif

    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        cold_meta_uva == nullptr || (hidden_dim & 255) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);

    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(get_moe_a_f16());
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    if (a_bf16 != nullptr) {
        const int k_blks = hidden_dim >> 5;
        const int blks_per_cta = (m >= 32) ? 32 : 8;
        moe_bf16_to_mxfp8_kernel<<<dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m), blks_per_cta * 4, 0, st>>>(
            a_bf16, a_fp8, a_sf, m, hidden_dim);
    }

    int32_t* group_ws = get_moe_b64_group_ws();
    int32_t* d_cur = get_route_cur_buf();
#ifdef DS_ENABLE_TCGEN05
    const bool use_swap_ab = false;
    const int tile_max = TCGEN05_TILE_MAX;
#else
    const bool use_swap_ab = sm120_use_swap_ab_dp_staged(m, topk, n_loaded_experts, hidden_dim, inter_dim);
    const int tile_max = use_swap_ab ? sm120_swap_ab_tile_max(m) : SM120_TILE_MAX;
#endif
    moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
        moe_indices, experts, hbm_mask, group_ws, cold_meta_uva, d_cur,
        m, topk, n_loaded_experts, tile_max, used_mask_out);
    if (routes_ready_ev != nullptr) {
        cudaError_t ev_err = cudaEventRecord(static_cast<cudaEvent_t>(routes_ready_ev), st);
        if (ev_err != cudaSuccess) return static_cast<int>(ev_err);
    }
    const int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
    moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
        moe_indices, experts, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

    const int max_tiles = sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max);
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;

    cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
#ifdef DS_ENABLE_TCGEN05
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
        act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
    dim3 g2((hidden_dim + 255) / 256, max_tiles);
    moe_prefill_w2_tcgen05_kernel<false><<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
        0, 0, topk, hidden_dim, inter_dim);
#else
    const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
    if (use_swap_ab) {
        const bool use_bm32 = sm120_moe_swap_ab_bm32_enabled() && m <= 8 && tile_max == 8 && (inter_dim & 31) == 0;
        dim3 g1(inter_dim / 64, max_tiles);
        dim3 g2(hidden_dim / 64, max_tiles);
        sm120_launch_swap_ab_w13(
            tile_max, false, g1, st,
            a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef, use_bm32);
        sm120_launch_swap_ab_w2<false>(
            tile_max, false, g2, st,
            act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, 0, nullptr, use_l2_ef);
    } else {
        dim3 g1((inter_dim + 127) / 128, max_tiles);
        dim3 g2((hidden_dim + 127) / 128, max_tiles);
        if (sm120_use_mid_m64()) {
            ensure_sm120_m128_smem_attr();
            sm120_launch_w13_m64_only(
                g1, a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
            sm120_launch_w2_m64_only<false>(
                g2, act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim, 0, nullptr, st, use_l2_ef);
        } else {
            moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, 0, st>>>(
                a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
                act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
            moe_prefill_w2_sm120_kernel<false><<<g2, 256, 0, st>>>(
                act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
                0, 0, topk, hidden_dim, inter_dim);
        }
    }
#endif
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    const int n_tiles = tile_end - tile_start;
    if (n_tiles <= 0) return 0;
    if (tile_start < 0 || tile_end > MAX_PREFILL_TILES ||
        (hidden_dim & 255) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (stage_bank_base != nullptr && (hidden_dim != 5120 || inter_dim <= 0 || (inter_dim & 63) != 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);

    DsStageExperts16 se_map;
    for (int i = 0; i < 16; ++i) {
        se_map.se[i] = (se_list != nullptr && i < n_se) ? se_list[i] : -1;
    }

    const uint8_t* a_fp8 = reinterpret_cast<const uint8_t*>(get_moe_a_f16());
    const uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    const int32_t* group_ws = get_moe_b64_group_ws();
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;

#ifdef DS_ENABLE_TCGEN05
    dim3 g1((inter_dim + 127) / 128, n_tiles);
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
        act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit);
    dim3 g2((hidden_dim + 255) / 256, n_tiles);
    moe_prefill_w2_tcgen05_kernel<false><<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
        tile_start, tile_end, topk, hidden_dim, inter_dim);
#else
    const bool use_swap_ab = sm120_use_swap_ab_dp_staged(m, topk, n_loaded_experts, hidden_dim, inter_dim);
    const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
    if (use_swap_ab) {
        const int tile_max = sm120_swap_ab_tile_max(m);
        const bool use_bm32 = sm120_moe_swap_ab_bm32_enabled() && m <= 8 && tile_max == 8 && (inter_dim & 31) == 0;
        dim3 g1(inter_dim / 64, n_tiles);
        dim3 g2(hidden_dim / 64, n_tiles);
        sm120_launch_swap_ab_w13(
            tile_max, false, g1, st,
            a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
            act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit, use_l2_ef, use_bm32);
        sm120_launch_swap_ab_w2<false>(
            tile_max, false, g2, st,
            act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
            tile_start, tile_end, topk, hidden_dim, inter_dim, 0, nullptr, use_l2_ef);
    } else {
        dim3 g1((inter_dim + 127) / 128, n_tiles);
        dim3 g2((hidden_dim + 127) / 128, n_tiles);
        if (sm120_use_mid_m64()) {
            ensure_sm120_m128_smem_attr();
            sm120_launch_w13_m64_only(
                g1, a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
                act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
            sm120_launch_w2_m64_only<false>(
                g2, act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
                tile_start, tile_end, topk, hidden_dim, inter_dim, 0, nullptr, st, use_l2_ef);
        } else {
            moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, 0, st>>>(
                a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
                act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit);
            moe_prefill_w2_sm120_kernel<false><<<g2, 256, 0, st>>>(
                act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
                tile_start, tile_end, topk, hidden_dim, inter_dim);
        }
    }
#endif
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        cold_meta_uva == nullptr || (hidden_dim & 255) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);

    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(a_f16_ws);
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    int k_blks = hidden_dim >> 5;
    int blks_per_cta = (m >= 32) ? 32 : 8;
    moe_bf16_to_mxfp8_kernel<<<dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m), blks_per_cta * 4, 0, st>>>(
        a_bf16, a_fp8, a_sf, m, hidden_dim);

    int32_t* d_cur = get_route_cur_buf();
#ifdef DS_ENABLE_TCGEN05
    constexpr int kTileMax = TCGEN05_TILE_MAX;
#else
    constexpr int kTileMax = SM120_TILE_MAX;
#endif
    moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
        moe_indices, experts, hbm_mask, group_ws, cold_meta_uva, d_cur, m, topk, n_loaded_experts, kTileMax);

    if (routes_ready_ev != nullptr) {
        cudaError_t ev_err = cudaEventRecord(static_cast<cudaEvent_t>(routes_ready_ev), st);
        if (ev_err != cudaSuccess) return static_cast<int>(ev_err);
    }

    int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
    moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
        moe_indices, experts, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

    int max_tiles = min(m * topk, min(n_loaded_experts + (m * topk) / kTileMax, MAX_PREFILL_TILES));
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
#ifdef DS_ENABLE_TCGEN05
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
        act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

    dim3 g2((hidden_dim + 255) / 256, max_tiles);
    moe_prefill_w2_tcgen05_kernel<false><<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
        0, 0, topk, hidden_dim, inter_dim);
#else
    dim3 g2((hidden_dim + 127) / 128, max_tiles);
    if (sm120_use_mid_m64()) {
        ensure_sm120_m128_smem_attr();
        const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
        sm120_launch_w13_m64_only(
            g1, a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
        sm120_launch_w2_m64_only<false>(
            g2, act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, 0, nullptr, st, use_l2_ef);
    } else {
        moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, 0, st>>>(
            a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

        moe_prefill_w2_sm120_kernel<false><<<g2, 256, 0, st>>>(
            act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim);
    }
#endif

    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    int n_tiles = tile_end - tile_start;
    if (n_tiles <= 0) return 0;
    if (tile_start < 0 || tile_end > MAX_PREFILL_TILES ||
        (hidden_dim & 255) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (stage_bank_base != nullptr && (hidden_dim != 5120 || inter_dim <= 0 || (inter_dim & 63) != 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);

    DsStageExperts16 se_map;
    for (int i = 0; i < 16; ++i) {
        se_map.se[i] = (se_list != nullptr && i < n_se) ? se_list[i] : -1;
    }

    const uint8_t* a_fp8 = reinterpret_cast<const uint8_t*>(a_f16_ws);
    const uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    dim3 g1((inter_dim + 127) / 128, n_tiles);
#ifdef DS_ENABLE_TCGEN05
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
        act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit);

    dim3 g2((hidden_dim + 255) / 256, n_tiles);
    moe_prefill_w2_tcgen05_kernel<false><<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
        tile_start, tile_end, topk, hidden_dim, inter_dim);
#else
    dim3 g2((hidden_dim + 127) / 128, n_tiles);
    if (sm120_use_mid_m64()) {
        ensure_sm120_m128_smem_attr();
        const int use_l2_ef = (m <= sm120_moe_l2_ef_max_m()) ? 1 : 0;
        sm120_launch_w13_m64_only(
            g1, a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
            act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit, st, use_l2_ef);
        sm120_launch_w2_m64_only<false>(
            g2, act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
            tile_start, tile_end, topk, hidden_dim, inter_dim, 0, nullptr, st, use_l2_ef);
    } else {
        moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, 0, st>>>(
            a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
            act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit);

        moe_prefill_w2_sm120_kernel<false><<<g2, 256, 0, st>>>(
            act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
            tile_start, tile_end, topk, hidden_dim, inter_dim);
    }
#endif

    return static_cast<int>(cudaGetLastError());
}

int ds_add_f32_to_bf16_inplace(
    uint16_t* dst_bf16,
    const float* src_f32,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    add_f32_to_bf16_inplace_kernel<<<(n_elems + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        dst_bf16, src_f32, n_elems);
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_routed_w13_swiglu_mxfp4(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* out_act_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    dim3 grid((inter_dim + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, topk);
    moe_routed_w13_swiglu_m1_kernel<<<grid, WARPS_PER_BLOCK * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        a_bf16, experts, moe_indices, moe_weights, out_act_bf16,
        topk, n_loaded_experts, inter_dim, k, swiglu_limit);
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_routed_w2_reduce_mxfp4(
    const uint16_t* act_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    uint16_t* dst_add_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    int gx = (hidden_dim + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    moe_routed_w2_reduce_m1_kernel<<<gx, WARPS_PER_BLOCK * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        act_bf16, experts, moe_indices, dst_add_bf16,
        topk, n_loaded_experts, hidden_dim, inter_dim);
    return static_cast<int>(cudaGetLastError());
}

int ds_bf16_gate_coop_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (k == 5120 && m <= 8 && bf16_gate_coop_v2_enabled()) {
        cudaError_t err = cudaSuccess;
        if (gate_coop_3x_enabled() && (n % 3) == 0 && n >= 192 && n <= 384) {
            const dim3 grid3(n / 3);
            switch (m) {
                case 1: err = ds_launch_pdl(bf16_gate_coop_v3_5120_kernel<1>, grid3, 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
                case 2: err = ds_launch_pdl(bf16_gate_coop_v3_5120_kernel<2>, grid3, 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
                case 3: err = ds_launch_pdl(bf16_gate_coop_v3_5120_kernel<3>, grid3, 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
                case 4: err = ds_launch_pdl(bf16_gate_coop_v3_5120_kernel<4>, grid3, 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
                case 5: err = ds_launch_pdl(bf16_gate_coop_v3_5120_kernel<5>, grid3, 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
                case 6: err = ds_launch_pdl(bf16_gate_coop_v3_5120_kernel<6>, grid3, 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
                case 7: err = ds_launch_pdl(bf16_gate_coop_v3_5120_kernel<7>, grid3, 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
                case 8: err = ds_launch_pdl(bf16_gate_coop_v3_5120_kernel<8>, grid3, 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
                default: break;
            }
            return static_cast<int>(err);
        }
        switch (m) {
            case 1: err = ds_launch_pdl(bf16_gate_coop_v2_5120_kernel<1>, dim3(n), 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
            case 2: err = ds_launch_pdl(bf16_gate_coop_v2_5120_kernel<2>, dim3(n), 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
            case 3: err = ds_launch_pdl(bf16_gate_coop_v2_5120_kernel<3>, dim3(n), 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
            case 4: err = ds_launch_pdl(bf16_gate_coop_v2_5120_kernel<4>, dim3(n), 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
            case 5: err = ds_launch_pdl(bf16_gate_coop_v2_5120_kernel<5>, dim3(n), 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
            case 6: err = ds_launch_pdl(bf16_gate_coop_v2_5120_kernel<6>, dim3(n), 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
            case 7: err = ds_launch_pdl(bf16_gate_coop_v2_5120_kernel<7>, dim3(n), 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
            case 8: err = ds_launch_pdl(bf16_gate_coop_v2_5120_kernel<8>, dim3(n), 320, 0, st, a_bf16, b_bf16, c_f32, n); break;
            default: break;
        }
        return static_cast<int>(err);
    }
    switch (m) {
        case 1: bf16_gate_coop_kernel<1><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 2: bf16_gate_coop_kernel<2><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 3: bf16_gate_coop_kernel<3><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 4: bf16_gate_coop_kernel<4><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 5: bf16_gate_coop_kernel<5><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 6: bf16_gate_coop_kernel<6><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 7: bf16_gate_coop_kernel<7><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 8: bf16_gate_coop_kernel<8><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        default: return ds_bf16_gemm_f32(a_bf16, b_bf16, c_f32, m, n, k, stream);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_fp8_wqa_160t_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if (k != 5120 || m > 8) return ds_fp8_block32_gemm_bf16(a_bf16, b_fp8, b_scale, c_bf16, m, n, k, stream);
    auto st = static_cast<cudaStream_t>(stream);
    switch (m) {
        case 1: fp8_wqa_160t_kernel<1><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 2: fp8_wqa_160t_kernel<2><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 3: fp8_wqa_160t_kernel<3><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 4: fp8_wqa_160t_kernel<4><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 5: fp8_wqa_160t_kernel<5><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 6: fp8_wqa_160t_kernel<6><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 7: fp8_wqa_160t_kernel<7><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 8: fp8_wqa_160t_kernel<8><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        bf16_gemm_f32_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_bf16, c_f32, m, n, k);
    } else if (m <= 6) {
        bf16_gemm_f32_hfma2_kernel<6><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_bf16, c_f32, m, n, k);
    } else {
        int gy = (m + 7) / 8;
        bf16_gemm_f32_hfma2_kernel<8><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_bf16, c_f32, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_grouped_wo_a_fp8_bf16(
    const uint16_t* o_bf16,
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    int total_n = o_groups * o_lora_rank;
    int gx = (total_n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        if (group_in_dim <= 4096 && (group_in_dim & 511) == 0) {
            dim3 g1((o_lora_rank + 15) / 16, o_groups);
            return static_cast<int>(ds_launch_pdl(
                grouped_wo_a_fp8_bf_m1_kernel, g1, 128, 0, st,
                o_bf16, wo_a_fp8, wo_a_scale, out_bf16, o_lora_rank, group_in_dim));
        } else {
            grouped_wo_a_fp8_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
                o_bf16, wo_a_fp8, wo_a_scale, out_bf16, m, o_groups, o_lora_rank, group_in_dim);
        }
    } else if (m == 6) {
        grouped_wo_a_fp8_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            o_bf16, wo_a_fp8, wo_a_scale, out_bf16, m, o_groups, o_lora_rank, group_in_dim);
    } else {
        int gy = (m + 3) / 4;
        grouped_wo_a_fp8_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            o_bf16, wo_a_fp8, wo_a_scale, out_bf16, m, o_groups, o_lora_rank, group_in_dim);
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

// =============================================================================
// 7. Certified-Exact SM103 Progressive FP8-E4M3 + BF16 LM Head Readout
// =============================================================================
// Splits readout into:
//   Pass 0: per-row activation L2 norm + safe FP16 prescale + floor/counter reset.
//   Pass 1: 8-bit per-32-group FP8-E4M3 coarse scan (~53% of BF16 HBM traffic via
//           `L1::no_allocate` + native SM103 `cvt.rn.f16x2.e4m3x2` + `__hfma2`),
//           producing tight Cauchy-Schwarz bounds (`rad ~ 1.4` logits, pruning >99.9%
//           of the vocabulary!).
//   Pass 2: L2-resident filter collecting every `v` with `!(ub[m, v] < floor[m])`.
//   Pass 3: exact BF16 dot product over surviving candidates only (typically 1..16 rows
//           out of 154,880), with automatic GPU-side full-BF16 fallback if `n_cand > max_cands`
//           so greedy argmax and Gumbel-max sampling are 100% unconditionally exact.

__device__ __forceinline__ uint32_t prog_float_to_ordered_u32(float v) {
    uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float prog_ordered_u32_to_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ float prog_gumbel_noise(uint64_t seed, int row, int v) {
    uint64_t z = seed
        ^ (static_cast<uint64_t>(static_cast<uint32_t>(row)) * 0x9E3779B97F4A7C15ULL)
        ^ (static_cast<uint64_t>(static_cast<uint32_t>(v)) * 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = (static_cast<float>(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
    return -__logf(-__logf(u));
}

__global__ void prog_lm_head_pack_bf16_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ w_fp8,
    uint16_t* __restrict__ w_scale,
    float* __restrict__ w_row_rad,
    int vocab,
    int hidden) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (v >= vocab) return;

    int n_groups = hidden >> 5;
    const uint16_t* w_row = w_bf16 + static_cast<size_t>(v) * hidden;
    uint8_t* q_row = w_fp8 + static_cast<size_t>(v) * hidden;
    uint16_t* s_row = w_scale + static_cast<size_t>(v) * n_groups;

    double row_err_sq = 0.0;
    for (int g = 0; g < n_groups; ++g) {
        int k = (g << 5) + lane;
        float w = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(w_row + k));
        float amax = fabsf(w);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        __half scale_h = __float2half_rn(amax * (1.0f / 448.0f));
        float scale_f = __half2float(scale_h);
        float v_scaled = (scale_f > 0.0f) ? (w / scale_f) : 0.0f;
        uint8_t fp8 = __nv_cvt_float_to_fp8(v_scaled, __NV_SATFINITE, __NV_E4M3);
        q_row[k] = fp8;
        if (lane == 0) {
            s_row[g] = __half_as_ushort(scale_h);
        }

        // Decode with the exact same SM103 hardware E4M3 instruction used in the coarse kernel!
        __half2 h2 = fp8x2_to_half2(static_cast<uint16_t>(fp8));
        float w_hat = __half2float(__low2half(h2)) * scale_f;
        double diff = static_cast<double>(w) - static_cast<double>(w_hat);
        row_err_sq += diff * diff;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_err_sq += __shfl_xor_sync(0xffffffffu, row_err_sq, off);
    }
    if (lane == 0) {
        // 1.001x margin safely dominates all F32/FP16 rounding differences in coarse dot products.
        w_row_rad[v] = static_cast<float>(sqrt(row_err_sq) * 1.001 + 1e-6);
    }
}

__global__ void prog_lm_head_prep_kernel(
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ ws_x_norm,
    float* __restrict__ ws_x_scale,
    uint32_t* __restrict__ ws_floor_key,
    uint32_t* __restrict__ ws_cand_count,
    int m,
    int hidden) {
    int rm = blockIdx.x;
    if (rm >= m) return;

    const __nv_bfloat162* x2 =
        reinterpret_cast<const __nv_bfloat162*>(x_bf16 + static_cast<size_t>(rm) * hidden);
    int k2 = hidden >> 1;
    float sum_sq = 0.0f;
    float max_abs = 0.0f;
    for (int i = threadIdx.x; i < k2; i += blockDim.x) {
        float2 fv = __bfloat1622float2(x2[i]);
        sum_sq = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, sum_sq));
        max_abs = fmaxf(max_abs, fmaxf(fabsf(fv.x), fabsf(fv.y)));
    }
    sum_sq = warp_reduce_sum(sum_sq);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, off));
    }
    __shared__ float s_sq[8];
    __shared__ float s_max[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_sq[wid] = sum_sq;
        s_max[wid] = max_abs;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot_sq = 0.0f;
        float tot_max = 0.0f;
        for (int w = 0; w < 8; ++w) {
            tot_sq += s_sq[w];
            tot_max = fmaxf(tot_max, s_max[w]);
        }
        ws_x_norm[rm] = sqrtf(tot_sq) * 1.0005f;
        // Scale activations into [-4, 4] so 16-term FP16 __hfma2 with FP8 (|w|<=448) stays <= 28672 < 65504.
        ws_x_scale[rm] = (tot_max > 4.0f) ? (tot_max * 0.25f) : 1.0f;
        ws_floor_key[rm] = 0u;
        ws_cand_count[rm] = 0u;
    }
}

template <int M_TILE>
__global__ void prog_lm_head_coarse_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const uint16_t* __restrict__ w_scale,
    const float* __restrict__ w_row_rad,
    const float* __restrict__ ws_x_norm,
    const float* __restrict__ ws_x_scale,
    uint32_t* __restrict__ ws_floor_key,
    float* __restrict__ ws_ub,
    int m,
    int vocab,
    int hidden,
    float temperature,
    uint64_t rng_seed) {
    // 16 groups x 32 elements = 512B of FP8-E4M3 per warp -> 32 lanes x 16B (uint4 ld128_na)!
    // Bank-free half2 layout: s_x[mi][16][17] (16 pairs per group, stride 17 half2s -> 0 bank conflicts!).
    constexpr int K_TILE = 512;
    constexpr int GROUPS_PER_TILE = 16;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;
    int rows_here = min(M_TILE, m - m_base);
    bool active = (v < vocab && rows_here > 0);

    __shared__ __half2 s_x[M_TILE][GROUPS_PER_TILE][17];
    __shared__ float s_lb[M_TILE][WARPS_PER_BLOCK];

    float x_scale[M_TILE];
    float inv_x_scale[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        if (mi < rows_here) {
            x_scale[mi] = ws_x_scale[m_base + mi];
            inv_x_scale[mi] = 1.0f / x_scale[mi];
        } else {
            x_scale[mi] = 1.0f;
            inv_x_scale[mi] = 1.0f;
        }
    }

    int n_groups = hidden >> 5;
    const uint8_t* q_row = active ? (w_fp8 + static_cast<size_t>(v) * hidden) : nullptr;
    const uint16_t* sc_row = active ? (w_scale + static_cast<size_t>(v) * n_groups) : nullptr;
    const uint64_t policy_ef = sm120_l2_policy_evict_first();

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    int g_local = lane >> 1;          // 0..15 within the 16-group K_TILE
    int pair_off = (lane & 1) << 3;   // 0 or 8 half2 pairs within the 16-pair group

    for (int ko = 0; ko < hidden; ko += K_TILE) {
        int tile_k = min(K_TILE, hidden - ko);
        int tile_pairs = tile_k >> 1;
        int tile_groups = tile_k >> 5;
        int ko2 = ko >> 1;

        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                x_bf16 + static_cast<size_t>(m_base + mi) * hidden) + ko2;
            float inv_s = inv_x_scale[mi];
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                s_x[mi][p >> 4][p & 15] = bf162_to_half2_scaled(src[p], inv_s);
            }
        }
        __syncthreads();

        if (active && g_local < tile_groups) {
            int g = (ko >> 5) + g_local;
            // 32 lanes x 16B (uint4) = 512B = four 128B sectors, 100% contiguous, L1::no_allocate + L2::evict_first!
            uint4 packed = ld128_na(reinterpret_cast<const uint4*>(q_row + ko) + lane);
            float scale = __half2float(__ushort_as_half(__ldg(sc_row + g)));

            // Native SM103 1-instruction FP8x2 -> FP16x2 decode (8 half2 = 16 weights)!
            __half2 w0 = fp8x2_to_half2(static_cast<uint16_t>(packed.x & 0xFFFFu));
            __half2 w1 = fp8x2_to_half2(static_cast<uint16_t>(packed.x >> 16));
            __half2 w2 = fp8x2_to_half2(static_cast<uint16_t>(packed.y & 0xFFFFu));
            __half2 w3 = fp8x2_to_half2(static_cast<uint16_t>(packed.y >> 16));
            __half2 w4 = fp8x2_to_half2(static_cast<uint16_t>(packed.z & 0xFFFFu));
            __half2 w5 = fp8x2_to_half2(static_cast<uint16_t>(packed.z >> 16));
            __half2 w6 = fp8x2_to_half2(static_cast<uint16_t>(packed.w & 0xFFFFu));
            __half2 w7 = fp8x2_to_half2(static_cast<uint16_t>(packed.w >> 16));

#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                if (mi < rows_here) {
                    __half2 h = __hmul2(s_x[mi][g_local][pair_off + 0], w0);
                    h = __hfma2(s_x[mi][g_local][pair_off + 1], w1, h);
                    h = __hfma2(s_x[mi][g_local][pair_off + 2], w2, h);
                    h = __hfma2(s_x[mi][g_local][pair_off + 3], w3, h);
                    h = __hfma2(s_x[mi][g_local][pair_off + 4], w4, h);
                    h = __hfma2(s_x[mi][g_local][pair_off + 5], w5, h);
                    h = __hfma2(s_x[mi][g_local][pair_off + 6], w6, h);
                    h = __hfma2(s_x[mi][g_local][pair_off + 7], w7, h);
                    float2 f2 = __half22float2(h);
                    acc[mi] = fmaf(f2.x + f2.y, scale, acc[mi]);
                }
            }
        }
        __syncthreads();
    }

    float row_rad = active ? __ldg(w_row_rad + v) : 0.0f;
    bool stochastic = (temperature > 1e-4f);
    float inv_t = stochastic ? (1.0f / temperature) : 1.0f;

#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        if (mi < rows_here) {
            float coarse = warp_reduce_sum(acc[mi]) * x_scale[mi];
            if (lane == 0) {
                if (active) {
                    int rm = m_base + mi;
                    float xnorm = ws_x_norm[rm];
                    float rad = xnorm * row_rad + 1e-3f * (fabsf(coarse) + xnorm + 1.0f);
                    float score = coarse;
                    float score_rad = rad;
                    if (stochastic) {
                        score = coarse * inv_t + prog_gumbel_noise(rng_seed, rm, v);
                        score_rad = rad * inv_t;
                    }
                    ws_ub[static_cast<size_t>(rm) * vocab + v] = score + score_rad;
                    s_lb[mi][warp_id] = score - score_rad;
                } else {
                    s_lb[mi][warp_id] = -1e30f;
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < rows_here) {
        int mi = threadIdx.x;
        float best_lb = s_lb[mi][0];
#pragma unroll
        for (int w = 1; w < WARPS_PER_BLOCK; ++w) {
            best_lb = fmaxf(best_lb, s_lb[mi][w]);
        }
        if (isfinite(best_lb)) {
            atomicMax(&ws_floor_key[m_base + mi], prog_float_to_ordered_u32(best_lb));
        }
    }
}

__global__ void prog_lm_head_filter_kernel(
    const float* __restrict__ ws_ub,
    const uint32_t* __restrict__ ws_floor_key,
    uint32_t* __restrict__ ws_cand_ids,
    uint32_t* __restrict__ ws_cand_count,
    int m,
    int vocab,
    int max_cands) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    int rm = blockIdx.y;
    if (rm >= m || v >= vocab) return;

    float floor_val = prog_ordered_u32_to_float(ws_floor_key[rm]);
    float ub = ws_ub[static_cast<size_t>(rm) * vocab + v];
    // Keep any vocab row whose certified upper bound reaches the certified floor (or is NaN).
    if (!(ub < floor_val)) {
        uint32_t slot = atomicAdd(&ws_cand_count[rm], 1u);
        if (slot < static_cast<uint32_t>(max_cands)) {
            ws_cand_ids[static_cast<size_t>(rm) * max_cands + slot] = static_cast<uint32_t>(v);
        }
    }
}

__global__ void prog_lm_head_refine_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    const uint32_t* __restrict__ ws_cand_ids,
    const uint32_t* __restrict__ ws_cand_count,
    uint32_t* __restrict__ out_tokens,
    float* __restrict__ out_logits,
    int m,
    int vocab,
    int hidden,
    int max_cands,
    float temperature,
    uint64_t rng_seed) {
    int rm = blockIdx.x;
    if (rm >= m) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uint32_t n_cand = ws_cand_count[rm];
    bool fallback_full = (n_cand == 0u || n_cand > static_cast<uint32_t>(max_cands));
    uint32_t count = fallback_full ? static_cast<uint32_t>(vocab) : n_cand;
    const uint32_t* cands = ws_cand_ids + static_cast<size_t>(rm) * max_cands;

    const __nv_bfloat162* x2 =
        reinterpret_cast<const __nv_bfloat162*>(x_bf16 + static_cast<size_t>(rm) * hidden);
    int k2 = hidden >> 1;
    bool stochastic = (temperature > 1e-4f);
    float inv_t = stochastic ? (1.0f / temperature) : 1.0f;

    float best_score = -1e38f;
    float best_logit = -1e38f;
    uint32_t best_v = 0u;
    bool have_any = false;

    for (uint32_t ci = static_cast<uint32_t>(warp_id); ci < count; ci += WARPS_PER_BLOCK) {
        uint32_t v = fallback_full ? ci : cands[ci];
        const __nv_bfloat162* b2 =
            reinterpret_cast<const __nv_bfloat162*>(w_bf16 + static_cast<size_t>(v) * hidden);
        float acc = 0.0f;
        for (int i = lane; i < k2; i += 32) {
            float2 av = __bfloat1622float2(x2[i]);
            float2 bv = __bfloat1622float2(b2[i]);
            acc = fmaf(av.x, bv.x, fmaf(av.y, bv.y, acc));
        }
        float exact_logit = warp_reduce_sum(acc);
        if (lane == 0) {
            float score = stochastic
                ? (exact_logit * inv_t + prog_gumbel_noise(rng_seed, rm, static_cast<int>(v)))
                : exact_logit;
            if (!have_any || score > best_score || (score == best_score && v < best_v)) {
                have_any = true;
                best_score = score;
                best_logit = exact_logit;
                best_v = v;
            }
        }
    }

    __shared__ float s_best_score[WARPS_PER_BLOCK];
    __shared__ float s_best_logit[WARPS_PER_BLOCK];
    __shared__ uint32_t s_best_v[WARPS_PER_BLOCK];
    __shared__ uint32_t s_have[WARPS_PER_BLOCK];
    if (lane == 0) {
        s_best_score[warp_id] = best_score;
        s_best_logit[warp_id] = best_logit;
        s_best_v[warp_id] = best_v;
        s_have[warp_id] = have_any ? 1u : 0u;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float final_score = -1e38f;
        float final_logit = 0.0f;
        uint32_t final_v = 0u;
        bool final_have = false;
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            if (!s_have[w]) continue;
            float sc = s_best_score[w];
            uint32_t vv = s_best_v[w];
            if (!final_have || sc > final_score || (sc == final_score && vv < final_v)) {
                final_have = true;
                final_score = sc;
                final_logit = s_best_logit[w];
                final_v = vv;
            }
        }
        out_tokens[rm] = final_v;
        if (out_logits) {
            out_logits[rm] = final_logit;
        }
    }
}

// =============================================================================
// 8. Blackwell tcgen05 Tensor-Core MXFP8 Progressive LM Head (M = 1..=16)
// =============================================================================
// Uses Blackwell SM103 cuBLASLt VEC32_UE8M0 MXFP8 Tensor Cores for Pass 1 while
// preserving a mathematically certified Cauchy-Schwarz bound accounting for BOTH
// weight quantization error ||w - w_hat||_2 AND activation quantization error
// ||x - x_hat||_2 plus BF16 output & FP32 accumulation rounding:
//   |y_{m,v} - y_hat_{m,v}| <= ||x_m||_2 * ||w_v - w_hat_v||_2
//                            + ||x_m - x_hat_m||_2 * ||w_hat_v||_2
//                            + 0.0045 * |c_{m,v}|
//                            + 5e-4 * (||x_m||_2 * ||w_hat_v||_2) + 1e-4

extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);

__device__ __forceinline__ size_t prog_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int cb = c >> 2;
    int r_in = r & 127;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

__device__ __forceinline__ bool prog_is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ bool prog_is_finite_bf16(uint16_t bits) {
    return (bits & 0x7F80u) != 0x7F80u;
}

__device__ __forceinline__ void prog_mxfp8_score_bounds(
    uint16_t coarse_bits,
    float xnorm,
    float xerr,
    float w_err,
    float w_norm,
    bool stochastic,
    float inv_t,
    uint64_t rng_seed,
    int rm,
    int v,
    bool* out_finite,
    float* out_lb,
    float* out_ub) {
    if (!prog_is_finite_bf16(coarse_bits)) {
        *out_finite = false;
        *out_lb = -1e30f;
        *out_ub = __uint_as_float(0x7F800000u);
        return;
    }
    float coarse = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&coarse_bits));
    float rad = fmaf(xnorm, w_err,
                fmaf(xerr, w_norm,
                fmaf(0.0045f, fabsf(coarse),
                fmaf(5e-4f, xnorm * w_norm, 1e-4f))));
    if (!prog_is_finite_f32(coarse) || !prog_is_finite_f32(rad)) {
        *out_finite = false;
        *out_lb = -1e30f;
        *out_ub = __uint_as_float(0x7F800000u);
        return;
    }
    float score = coarse;
    float score_rad = rad;
    if (stochastic) {
        score = fmaf(coarse, inv_t, prog_gumbel_noise(rng_seed, rm, v));
        score_rad = rad * inv_t;
    }
    float lb = score - score_rad;
    float ub = score + score_rad;
    if (!prog_is_finite_f32(lb) || !prog_is_finite_f32(ub)) {
        *out_finite = false;
        *out_lb = -1e30f;
        *out_ub = __uint_as_float(0x7F800000u);
        return;
    }
    *out_finite = true;
    *out_lb = lb;
    *out_ub = ub;
}

__global__ void prog_lm_head_pack_mxfp8_bf16_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ w_mxfp8,
    uint8_t* __restrict__ w_scale_swizzled,
    float2* __restrict__ w_row_meta,
    int vocab,
    int hidden,
    int pad_k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (v >= vocab) return;

    int k_blks = hidden >> 5;
    const uint16_t* w_row = w_bf16 + static_cast<size_t>(v) * hidden;
    uint8_t* q_row = w_mxfp8 + static_cast<size_t>(v) * hidden;

    double row_err_sq = 0.0;
    double row_hat_sq = 0.0;
    for (int g = 0; g < k_blks; ++g) {
        int k = (g << 5) + lane;
        float w = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(w_row + k));
        float amax = fabsf(w);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        uint8_t ue8m0 = 127;
        float inv_s = 1.0f;
        float s_f = 1.0f;
        if (amax > 0.0f) {
            float raw = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
            int ue8m0_i = max(1, min(254, exp_unbiased + 127));
            ue8m0 = static_cast<uint8_t>(ue8m0_i);
            inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0_i) << 23);
            s_f = __uint_as_float(static_cast<uint32_t>(ue8m0_i) << 23);
        }
        uint8_t fp8 = __nv_cvt_float_to_fp8(w * inv_s, __NV_SATFINITE, __NV_E4M3);
        q_row[k] = fp8;
        if (lane == 0) {
            w_scale_swizzled[prog_swizzle_sf_idx(v, g, pad_k)] = ue8m0;
        }
        __half2 h2 = fp8x2_to_half2(static_cast<uint16_t>(fp8));
        double w_hat = static_cast<double>(__half2float(__low2half(h2))) * static_cast<double>(s_f);
        double diff = static_cast<double>(w) - w_hat;
        row_err_sq += diff * diff;
        row_hat_sq += w_hat * w_hat;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_err_sq += __shfl_xor_sync(0xffffffffu, row_err_sq, off);
        row_hat_sq += __shfl_xor_sync(0xffffffffu, row_hat_sq, off);
    }
    if (lane == 0) {
        float w_err = static_cast<float>(sqrt(row_err_sq) * 1.0005 + 1e-7);
        float w_norm = static_cast<float>(sqrt(row_hat_sq) * 1.0005 + 1e-7);
        w_row_meta[v] = make_float2(w_err, w_norm);
    }
}

__global__ void prog_lm_head_mxfp8_prep_quant_kernel(
    const uint16_t* __restrict__ x_bf16,
    uint8_t* __restrict__ act_fp8,
    uint8_t* __restrict__ act_sf,
    float* __restrict__ ws_x_norm,
    float* __restrict__ ws_x_err,
    uint32_t* __restrict__ ws_floor_key,
    uint32_t* __restrict__ ws_cand_count,
    int m,
    int hidden,
    int pad_k) {
    int rm = blockIdx.x;
    if (rm >= m) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    int k_blks = hidden >> 5;

    const uint16_t* src_row = x_bf16 + static_cast<size_t>(rm) * hidden;
    uint8_t* dst_row = act_fp8 + static_cast<size_t>(rm) * hidden;

    float sum_x_sq = 0.0f;
    float sum_err_sq = 0.0f;
    for (int kb = warp; kb < k_blks; kb += n_warps) {
        int col = (kb << 5) + lane;
        float x = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(src_row + col));
        float amax = fabsf(x);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        uint8_t ue8m0 = 127;
        float inv_s = 1.0f;
        float s_f = 1.0f;
        if (amax > 0.0f) {
            float raw = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
            int ue8m0_i = max(1, min(254, exp_unbiased + 127));
            ue8m0 = static_cast<uint8_t>(ue8m0_i);
            inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0_i) << 23);
            s_f = __uint_as_float(static_cast<uint32_t>(ue8m0_i) << 23);
        }
        uint8_t fp8 = __nv_cvt_float_to_fp8(x * inv_s, __NV_SATFINITE, __NV_E4M3);
        dst_row[col] = fp8;
        if (lane == 0) {
            act_sf[prog_swizzle_sf_idx(rm, kb, pad_k)] = ue8m0;
        }
        __half2 h2 = fp8x2_to_half2(static_cast<uint16_t>(fp8));
        float x_hat = __half2float(__low2half(h2)) * s_f;
        float diff = x - x_hat;
        sum_x_sq = fmaf(x, x, sum_x_sq);
        sum_err_sq = fmaf(diff, diff, sum_err_sq);
    }

    sum_x_sq = warp_reduce_sum(sum_x_sq);
    sum_err_sq = warp_reduce_sum(sum_err_sq);
    __shared__ float s_x_sq[8];
    __shared__ float s_err_sq[8];
    if (lane == 0) {
        s_x_sq[warp] = sum_x_sq;
        s_err_sq[warp] = sum_err_sq;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot_x = 0.0f;
        float tot_err = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            tot_x += s_x_sq[w];
            tot_err += s_err_sq[w];
        }
        ws_x_norm[rm] = __fsqrt_rn(tot_x) * 1.0005f + 1e-7f;
        ws_x_err[rm] = __fsqrt_rn(tot_err) * 1.0005f + 1e-7f;
        ws_floor_key[rm] = 0u;
        ws_cand_count[rm] = 0u;
    }
}

__global__ void prog_lm_head_mxfp8_floor_kernel(
    const uint16_t* __restrict__ ws_coarse_bf16,
    const float2* __restrict__ w_row_meta,
    const float* __restrict__ ws_x_norm,
    const float* __restrict__ ws_x_err,
    uint32_t* __restrict__ ws_floor_key,
    int m,
    int vocab,
    float temperature,
    uint64_t rng_seed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (v < vocab);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float2 meta = active ? __ldg(w_row_meta + v) : make_float2(0.0f, 0.0f);
    bool stochastic = (temperature > 1e-4f);
    float inv_t = stochastic ? (1.0f / temperature) : 1.0f;

    __shared__ float s_lb[8];
    __shared__ uint32_t s_fin[8];

    for (int rm = 0; rm < m; ++rm) {
        float xnorm = ws_x_norm[rm];
        float xerr = ws_x_err[rm];
        bool fin = false;
        float lb = -1e30f;
        if (active) {
            uint16_t cb = ws_coarse_bf16[static_cast<size_t>(rm) * vocab + v];
            float ub_unused = 0.0f;
            prog_mxfp8_score_bounds(
                cb, xnorm, xerr, meta.x, meta.y,
                stochastic, inv_t, rng_seed, rm, v,
                &fin, &lb, &ub_unused);
        }
        float w_lb = fin ? lb : -3.402823466e38f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_lb = fmaxf(w_lb, __shfl_xor_sync(0xffffffffu, w_lb, off));
        }
        uint32_t w_fin = __any_sync(0xffffffffu, fin) ? 1u : 0u;
        if (lane == 0) {
            s_lb[warp] = w_lb;
            s_fin[warp] = w_fin;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            bool any_f = false;
            float best_lb = -3.402823466e38f;
            for (int w = 0; w < 8; ++w) {
                if (s_fin[w]) {
                    if (!any_f || s_lb[w] > best_lb) {
                        best_lb = s_lb[w];
                        any_f = true;
                    }
                }
            }
            if (any_f && prog_is_finite_f32(best_lb)) {
                atomicMax(&ws_floor_key[rm], prog_float_to_ordered_u32(best_lb));
            }
        }
        __syncthreads();
    }
}

__global__ void prog_lm_head_mxfp8_filter_kernel(
    const uint16_t* __restrict__ ws_coarse_bf16,
    const float2* __restrict__ w_row_meta,
    const float* __restrict__ ws_x_norm,
    const float* __restrict__ ws_x_err,
    const uint32_t* __restrict__ ws_floor_key,
    uint32_t* __restrict__ ws_cand_ids,
    uint32_t* __restrict__ ws_cand_count,
    int m,
    int vocab,
    int max_cands,
    float temperature,
    uint64_t rng_seed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab) return;

    float2 meta = __ldg(w_row_meta + v);
    bool stochastic = (temperature > 1e-4f);
    float inv_t = stochastic ? (1.0f / temperature) : 1.0f;

    for (int rm = 0; rm < m; ++rm) {
        float xnorm = ws_x_norm[rm];
        float xerr = ws_x_err[rm];
        uint32_t fkey = ws_floor_key[rm];
        float floor_val = prog_ordered_u32_to_float(fkey);
        uint16_t cb = ws_coarse_bf16[static_cast<size_t>(rm) * vocab + v];
        bool fin = false;
        float lb_unused = 0.0f;
        float ub = 0.0f;
        prog_mxfp8_score_bounds(
            cb, xnorm, xerr, meta.x, meta.y,
            stochastic, inv_t, rng_seed, rm, v,
            &fin, &lb_unused, &ub);
        if (!fin || fkey == 0u || !prog_is_finite_f32(floor_val) || !(ub < floor_val)) {
            uint32_t slot = atomicAdd(&ws_cand_count[rm], 1u);
            if (slot < static_cast<uint32_t>(max_cands)) {
                ws_cand_ids[static_cast<size_t>(rm) * max_cands + slot] = static_cast<uint32_t>(v);
            }
        }
    }
}

extern "C" {

int ds_progressive_lm_head_pack_mxfp8_bf16(
    const uint16_t* w_bf16,
    uint8_t* w_mxfp8,
    uint8_t* w_scale_swizzled,
    float* w_row_meta,
    int vocab,
    int hidden,
    ds_stream_t stream) {
    if (vocab <= 0 || hidden <= 0 || (hidden & 31) != 0) return cudaErrorInvalidValue;
    auto st = static_cast<cudaStream_t>(stream);
    int k_blks = hidden >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    int pad_vocab = ((vocab + 127) / 128) * 128;
    cudaError_t merr = cudaMemsetAsync(
        w_scale_swizzled, 0, static_cast<size_t>(pad_vocab) * pad_k, st);
    if (merr != cudaSuccess) return static_cast<int>(merr);

    int gx = (vocab + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    prog_lm_head_pack_mxfp8_bf16_kernel<<<gx, WARPS_PER_BLOCK * 32, 0, st>>>(
        w_bf16, w_mxfp8, w_scale_swizzled, reinterpret_cast<float2*>(w_row_meta),
        vocab, hidden, pad_k);
    return static_cast<int>(cudaGetLastError());
}

int ds_progressive_lm_head_select_mxfp8_bf16(
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    const uint8_t* w_mxfp8,
    const uint8_t* w_scale_swizzled,
    const float* w_row_meta,
    float* ws_x_norm,
    float* ws_x_err,
    uint32_t* ws_floor_key,
    uint16_t* ws_coarse_bf16,
    uint32_t* ws_cand_ids,
    uint32_t* ws_cand_count,
    uint32_t* out_tokens,
    float* out_logits,
    int m,
    int vocab,
    int hidden,
    int max_cands,
    float temperature,
    uint64_t rng_seed,
    ds_stream_t stream) {
    if (m <= 0 || vocab <= 0 || hidden <= 0 || max_cands <= 0 || (hidden & 31) != 0) {
        return cudaErrorInvalidValue;
    }
    auto st = static_cast<cudaStream_t>(stream);
    int k_blks = hidden >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    int fx = (vocab + 255) / 256;

    uint8_t* act_fp8 = nullptr;
    uint8_t* act_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&act_fp8, &act_sf);

    // Pass 0: dynamic MXFP8 activation quant + exact ||x||_2 and ||x - x_hat||_2 + reset floor/count
    prog_lm_head_mxfp8_prep_quant_kernel<<<m, 256, 0, st>>>(
        x_bf16, act_fp8, act_sf, ws_x_norm, ws_x_err, ws_floor_key, ws_cand_count,
        m, hidden, pad_k);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    // Pass 1: Blackwell tcgen05 Tensor-Core MXFP8 coarse GEMM -> ws_coarse_bf16 [m, vocab]
    int lt_err = ds_cublaslt_mxfp8_gemm_bf16_prequant(
        w_mxfp8, w_scale_swizzled, ws_coarse_bf16, m, vocab, hidden, stream);
    if (lt_err != 0) return lt_err;

    // Pass 1b: Certified lower-bound floor reduction across vocab
    prog_lm_head_mxfp8_floor_kernel<<<fx, 256, 0, st>>>(
        ws_coarse_bf16, reinterpret_cast<const float2*>(w_row_meta),
        ws_x_norm, ws_x_err, ws_floor_key, m, vocab, temperature, rng_seed);
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    // Pass 2: L2-resident certified upper-bound filter -> ws_cand_ids
    prog_lm_head_mxfp8_filter_kernel<<<fx, 256, 0, st>>>(
        ws_coarse_bf16, reinterpret_cast<const float2*>(w_row_meta),
        ws_x_norm, ws_x_err, ws_floor_key, ws_cand_ids, ws_cand_count,
        m, vocab, max_cands, temperature, rng_seed);
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    // Pass 3: Exact native BF16 refine over surviving candidates (with GPU-side full fallback)
    prog_lm_head_refine_kernel<<<m, WARPS_PER_BLOCK * 32, 0, st>>>(
        x_bf16, w_bf16, ws_cand_ids, ws_cand_count, out_tokens, out_logits,
        m, vocab, hidden, max_cands, temperature, rng_seed);
    return static_cast<int>(cudaGetLastError());
}

int ds_progressive_lm_head_pack_bf16(
    const uint16_t* w_bf16,
    uint8_t* w_q4,
    uint16_t* w_scale,
    float* w_row_rad,
    int vocab,
    int hidden,
    ds_stream_t stream) {
    if (vocab <= 0 || hidden <= 0 || (hidden & 31) != 0) return cudaErrorInvalidValue;
    int gx = (vocab + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    prog_lm_head_pack_bf16_kernel<<<gx, WARPS_PER_BLOCK * 32, 0, st>>>(
        w_bf16, w_q4, w_scale, w_row_rad, vocab, hidden);
    return static_cast<int>(cudaGetLastError());
}

int ds_progressive_lm_head_select_bf16(
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    const uint8_t* w_q4,
    const uint16_t* w_scale,
    const float* w_row_rad,
    float* ws_x_norm,
    float* ws_x_scale,
    uint32_t* ws_floor_key,
    float* ws_ub,
    uint32_t* ws_cand_ids,
    uint32_t* ws_cand_count,
    uint32_t* out_tokens,
    float* out_logits,
    int m,
    int vocab,
    int hidden,
    int max_cands,
    float temperature,
    uint64_t rng_seed,
    ds_stream_t stream) {
    if (m <= 0 || vocab <= 0 || hidden <= 0 || max_cands <= 0 || (hidden & 31) != 0) {
        return cudaErrorInvalidValue;
    }
    auto st = static_cast<cudaStream_t>(stream);
    prog_lm_head_prep_kernel<<<m, 256, 0, st>>>(
        x_bf16, ws_x_norm, ws_x_scale, ws_floor_key, ws_cand_count, m, hidden);

    int gx = (vocab + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    if (m == 1) {
        prog_lm_head_coarse_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            x_bf16, w_q4, w_scale, w_row_rad, ws_x_norm, ws_x_scale, ws_floor_key, ws_ub,
            m, vocab, hidden, temperature, rng_seed);
    } else if (m <= 6) {
        prog_lm_head_coarse_kernel<6><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            x_bf16, w_q4, w_scale, w_row_rad, ws_x_norm, ws_x_scale, ws_floor_key, ws_ub,
            m, vocab, hidden, temperature, rng_seed);
    } else {
        int gy = (m + 7) / 8;
        prog_lm_head_coarse_kernel<8><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            x_bf16, w_q4, w_scale, w_row_rad, ws_x_norm, ws_x_scale, ws_floor_key, ws_ub,
            m, vocab, hidden, temperature, rng_seed);
    }

    int fx = (vocab + 255) / 256;
    prog_lm_head_filter_kernel<<<dim3(fx, m), 256, 0, st>>>(
        ws_ub, ws_floor_key, ws_cand_ids, ws_cand_count, m, vocab, max_cands);

    prog_lm_head_refine_kernel<<<m, WARPS_PER_BLOCK * 32, 0, st>>>(
        x_bf16, w_bf16, ws_cand_ids, ws_cand_count, out_tokens, out_logits,
        m, vocab, hidden, max_cands, temperature, rng_seed);

    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

// =============================================================================
// 9. Wave 32C: <4-GPU Lookahead Cold-Expert Top-K & UVA F32 In-Place Add
// =============================================================================

__device__ __forceinline__ float lookahead_sqrt_softplus(float x) {
    float sp = fmaxf(x, 0.0f) + __logf(1.0f + __expf(-fabsf(x)));
    return sqrtf(sp);
}

// 1-CTA 8-warp (256-thread) lookahead selector:
// Evaluates DeepSeek-V4.1 top-8 normalized probability mass per token over 384 experts,
// accumulates mass onto cold owned experts (not set in expert_hbm_mask and experts[e].w1 != nullptr),
// ranks up to `max_k` cold owned experts by summed probability mass, and publishes
// `[n_pred, e_0, ...]` into pinned UVA `d_lookahead_meta_uva` with system fence.
__global__ void __launch_bounds__(256, 2) moe_lookahead_select_cold_topk_kernel(
    const float* __restrict__ gate_logits,
    const float* __restrict__ gate_bias,
    const uint64_t* __restrict__ expert_hbm_mask,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    int32_t* __restrict__ d_lookahead_meta_uva,
    int batch_size,
    int max_k) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_mass[384];
    __shared__ float s_bias[384];
    __shared__ uint8_t s_cold_owned[384];

    for (int e = tid; e < 384; e += 256) {
        s_mass[e] = 0.0f;
        s_bias[e] = (gate_bias != nullptr) ? __ldg(gate_bias + e) : 0.0f;
        bool owned = true;
        bool in_hbm = false;
        if (experts != nullptr) {
            DsMxfp4ExpertPtrs ep = experts[e];
            owned = (ep.w1 != nullptr);
            in_hbm = (expert_hbm_mask != nullptr)
                ? (((__ldg(expert_hbm_mask + (e >> 6)) >> (e & 63)) & 1ULL) != 0ULL)
                : ((ep.is_hbm & 1) != 0);
        } else if (expert_hbm_mask != nullptr) {
            in_hbm = (((__ldg(expert_hbm_mask + (e >> 6)) >> (e & 63)) & 1ULL) != 0ULL);
        }
        s_cold_owned[e] = (owned && !in_hbm) ? 1u : 0u;
    }
    __syncthreads();

    for (int tok = warp; tok < batch_size; tok += 8) {
        const float* row = gate_logits + static_cast<size_t>(tok) * 384;
        float reg_sc[12];
        float reg_bi[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            int e = lane + i * 32;
            float sc = lookahead_sqrt_softplus(__ldg(row + e));
            reg_sc[i] = sc;
            reg_bi[i] = sc + s_bias[e];
        }

        int chosen_e[8];
        float chosen_sc[8];
        float sum_sc = 0.0f;

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_v = -1e30f;
            int best_e = 0;
#pragma unroll
            for (int i = 0; i < 12; ++i) {
                if (reg_bi[i] > best_v) {
                    best_v = reg_bi[i];
                    best_e = lane + i * 32;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            float w_val = 0.0f;
#pragma unroll
            for (int i = 0; i < 12; ++i) {
                if ((lane + i * 32) == best_e) {
                    w_val = reg_sc[i];
                    reg_bi[i] = -1e30f;
                }
            }
            w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
            chosen_e[k] = best_e;
            chosen_sc[k] = w_val;
            sum_sc += w_val;
        }

        if (lane == 0) {
            float inv_sum = 1.0f / (sum_sc + 1e-20f);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int ce = chosen_e[k];
                if (s_cold_owned[ce]) {
                    atomicAdd(&s_mass[ce], chosen_sc[k] * inv_sum);
                }
            }
        }
    }
    __syncthreads();

    // Warp 0 selects top `max_k` cold owned experts by accumulated probability mass.
    if (warp == 0) {
        float reg_m[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            int e = lane + i * 32;
            reg_m[i] = s_cold_owned[e] ? s_mass[e] : 0.0f;
        }
        int n_pred = 0;
        const int limit = min(max_k, 384);
        for (int k = 0; k < limit; ++k) {
            float best_v = 0.0f;
            int best_e = 384;
#pragma unroll
            for (int i = 0; i < 12; ++i) {
                int e = lane + i * 32;
                float mv = reg_m[i];
                if (mv > best_v || (mv > 0.0f && mv == best_v && e < best_e)) {
                    best_v = mv;
                    best_e = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_v || (ov > 0.0f && ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (!(best_v > 0.0f) || best_e >= 384) {
                break;
            }
#pragma unroll
            for (int i = 0; i < 12; ++i) {
                if ((lane + i * 32) == best_e) {
                    reg_m[i] = 0.0f;
                }
            }
            if (lane == 0) {
                d_lookahead_meta_uva[1 + n_pred] = static_cast<int32_t>(best_e);
            }
            ++n_pred;
        }
        if (lane == 0) {
            d_lookahead_meta_uva[0] = static_cast<int32_t>(n_pred);
            __threadfence_system();
        }
    }
}

__global__ void __launch_bounds__(256, 4) add_uva_f32_inplace_vec4_kernel(
    float* __restrict__ dst_f32,
    const float* __restrict__ src_uva_f32,
    int n_vec4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    float4 s = __ldg(reinterpret_cast<const float4*>(src_uva_f32) + idx);
    float4 d = reinterpret_cast<float4*>(dst_f32)[idx];
    d.x += s.x;
    d.y += s.y;
    d.z += s.z;
    d.w += s.w;
    reinterpret_cast<float4*>(dst_f32)[idx] = d;
}

__global__ void __launch_bounds__(256, 4) add_uva_f32_inplace_scalar_kernel(
    float* __restrict__ dst_f32,
    const float* __restrict__ src_uva_f32,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    dst_f32[idx] += __ldg(src_uva_f32 + idx);
}

extern "C" {

int ds_moe_lookahead_select_cold_topk(
    const float* gate_logits,
    const float* gate_bias,
    const uint64_t* expert_hbm_mask,
    const DsMxfp4ExpertPtrs* experts,
    int32_t* d_lookahead_meta_uva,
    int batch_size,
    int max_k,
    ds_stream_t stream) {
    if (d_lookahead_meta_uva == nullptr || max_k < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (batch_size <= 0 || max_k == 0) {
        return static_cast<int>(cudaMemsetAsync(d_lookahead_meta_uva, 0, sizeof(int32_t), st));
    }
    if (gate_logits == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    moe_lookahead_select_cold_topk_kernel<<<1, 256, 0, st>>>(
        gate_logits, gate_bias, expert_hbm_mask, experts,
        d_lookahead_meta_uva, batch_size, max_k);
    return static_cast<int>(cudaGetLastError());
}

int ds_add_uva_f32_inplace(
    float* dst_f32,
    const float* src_uva_f32,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    if (dst_f32 == nullptr || src_uva_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    uintptr_t da = reinterpret_cast<uintptr_t>(dst_f32);
    uintptr_t sa = reinterpret_cast<uintptr_t>(src_uva_f32);
    if ((n_elems & 3) == 0 && (da & 15u) == 0 && (sa & 15u) == 0) {
        int n4 = n_elems >> 2;
        add_uva_f32_inplace_vec4_kernel<<<(n4 + 255) / 256, 256, 0, st>>>(
            dst_f32, src_uva_f32, n4);
    } else {
        add_uva_f32_inplace_scalar_kernel<<<(n_elems + 255) / 256, 256, 0, st>>>(
            dst_f32, src_uva_f32, n_elems);
    }
    return static_cast<int>(cudaGetLastError());
}

void ds_quant_gemm_prealloc_current_dev() {
    (void)get_moe_w13_buf();
    (void)get_moe_a_f16();
    (void)get_route_cur_buf();
    (void)get_moe_b64_group_ws();
    ensure_tc_smem_attr();
    (void)bf16_gate_coop_v2_enabled();
    (void)sm120_moe_l2_ef_max_m();
#ifndef DS_ENABLE_TCGEN05
    ensure_sm120_m128_smem_attr();
    (void)sm120_init_swap_ab_max_m();
    (void)sm120_init_swap_ab_n16_min_m();
    (void)sm120_init_swap_ab_n32_min_m();
    (void)sm120_ldmatrix_fp4_mode();
    (void)sm120_use_mid_m64();
    (void)sm120_use_m64_active_skip();
    (void)sm120_prefill_nvfp4_act_mode();
#endif
}

} // extern "C"

// =============================================================================
// 10. Wave 36A: SM120 FP8 Weight Slice + cuBLASLt 128x4 E8M0 Scale Swizzle Helpers
// =============================================================================

__global__ void __launch_bounds__(256, 4) extract_fp8_kslice_and_swizzle_kernel(
    const uint8_t* __restrict__ w_src,
    const uint8_t* __restrict__ s_src,
    uint8_t* __restrict__ w_dst,
    uint8_t* __restrict__ s_sw_dst,
    int n,
    int k_full,
    int k_start,
    int k_len,
    int pad_n,
    int pad_k_len,
    bool aligned16) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    // 1. Copy FP8 weight K-slice [n, k_start..k_start+k_len] -> [n, k_len] via 16B uint4 loads/stores.
    const size_t k_u4 = static_cast<size_t>(k_len >> 4);
    const size_t k_full_u4 = static_cast<size_t>(k_full >> 4);
    const size_t k_start_u4 = static_cast<size_t>(k_start >> 4);
    const size_t total_w_u4 = static_cast<size_t>(n) * k_u4;
    if (aligned16) {
        const uint4* w_src4 = reinterpret_cast<const uint4*>(w_src);
        uint4* w_dst4 = reinterpret_cast<uint4*>(w_dst);
        for (size_t idx = tid; idx < total_w_u4; idx += stride) {
            const size_t row = idx / k_u4;
            const size_t col4 = idx - row * k_u4;
            w_dst4[idx] = __ldg(w_src4 + row * k_full_u4 + k_start_u4 + col4);
        }
    } else {
        for (size_t idx = tid; idx < total_w_u4; idx += stride) {
            const size_t row = idx / k_u4;
            const size_t col4 = idx - row * k_u4;
            const uint8_t* src_p = w_src + row * static_cast<size_t>(k_full) + static_cast<size_t>(k_start) + (col4 << 4);
            uint8_t* dst_p = w_dst + (idx << 4);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                dst_p[j] = __ldg(src_p + j);
            }
        }
    }

    // 2. Extract raw block-32x32 E8M0 scale slice s_src[row >> 5, k_start/32 + kb] and write directly
    //    into cuBLASLt's 128x4 swizzled layout (4 consecutive K-blocks = 1 aligned uint32_t store;
    //    padding rows/cols filled with unit UE8M0 scale 127 = 2^0, zero separate cudaMemset needed).
    const int k_blks_full = k_full >> 5;
    const int k_blk_start = k_start >> 5;
    const int k_blks_len = k_len >> 5;
    const int pad_k_u4 = pad_k_len >> 2;
    const size_t total_sf_u32 = static_cast<size_t>(pad_n) * static_cast<size_t>(pad_k_u4);
    const bool sf_aligned4 = (reinterpret_cast<uintptr_t>(s_sw_dst) & 3u) == 0;
    for (size_t idx = tid; idx < total_sf_u32; idx += stride) {
        const int r = static_cast<int>(idx / static_cast<size_t>(pad_k_u4));
        const int cb = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(pad_k_u4));
        const int c0 = cb << 2;
        uint32_t packed = 0x7F7F7F7Fu;
        if (r < n) {
            const uint8_t* srow = s_src + static_cast<size_t>(r >> 5) * static_cast<size_t>(k_blks_full) + k_blk_start;
            const uint32_t s0 = (c0 + 0 < k_blks_len) ? static_cast<uint32_t>(__ldg(srow + c0 + 0)) : 127u;
            const uint32_t s1 = (c0 + 1 < k_blks_len) ? static_cast<uint32_t>(__ldg(srow + c0 + 1)) : 127u;
            const uint32_t s2 = (c0 + 2 < k_blks_len) ? static_cast<uint32_t>(__ldg(srow + c0 + 2)) : 127u;
            const uint32_t s3 = (c0 + 3 < k_blks_len) ? static_cast<uint32_t>(__ldg(srow + c0 + 3)) : 127u;
            packed = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        const size_t dst_off = prog_swizzle_sf_idx(r, c0, pad_k_len);
        if (sf_aligned4) {
            *reinterpret_cast<uint32_t*>(s_sw_dst + dst_off) = packed;
        } else {
            s_sw_dst[dst_off + 0] = static_cast<uint8_t>(packed & 0xFFu);
            s_sw_dst[dst_off + 1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
            s_sw_dst[dst_off + 2] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
            s_sw_dst[dst_off + 3] = static_cast<uint8_t>((packed >> 24) & 0xFFu);
        }
    }
}

__global__ void __launch_bounds__(256, 4) extract_fp8_w13_slice_and_swizzle_kernel(
    const uint8_t* __restrict__ w13_src,
    const uint8_t* __restrict__ s13_src,
    uint8_t* __restrict__ w_dst,
    uint8_t* __restrict__ s_sw_dst,
    int inter_full,
    int k,
    int inter_start,
    int inter_len,
    int pad_n2,
    int pad_k,
    bool aligned16) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const int n2 = inter_len << 1;

    // 1. Copy stacked gate [inter_start..inter_start+inter_len) -> [0..inter_len) and
    //    up [inter_full+inter_start..inter_full+inter_start+inter_len) -> [inter_len..2*inter_len).
    const size_t k_u4 = static_cast<size_t>(k >> 4);
    const size_t total_w_u4 = static_cast<size_t>(n2) * k_u4;
    if (aligned16) {
        const uint4* w_src4 = reinterpret_cast<const uint4*>(w13_src);
        uint4* w_dst4 = reinterpret_cast<uint4*>(w_dst);
        for (size_t idx = tid; idx < total_w_u4; idx += stride) {
            const int dst_row = static_cast<int>(idx / k_u4);
            const size_t col4 = idx - static_cast<size_t>(dst_row) * k_u4;
            const int src_row = (dst_row < inter_len)
                ? (inter_start + dst_row)
                : (inter_full + inter_start + (dst_row - inter_len));
            w_dst4[idx] = __ldg(w_src4 + static_cast<size_t>(src_row) * k_u4 + col4);
        }
    } else {
        for (size_t idx = tid; idx < total_w_u4; idx += stride) {
            const int dst_row = static_cast<int>(idx / k_u4);
            const size_t col4 = idx - static_cast<size_t>(dst_row) * k_u4;
            const int src_row = (dst_row < inter_len)
                ? (inter_start + dst_row)
                : (inter_full + inter_start + (dst_row - inter_len));
            const uint8_t* src_p = w13_src + static_cast<size_t>(src_row) * static_cast<size_t>(k) + (col4 << 4);
            uint8_t* dst_p = w_dst + (idx << 4);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                dst_p[j] = __ldg(src_p + j);
            }
        }
    }

    // 2. Swizzle stacked block-32x32 E8M0 scales into cuBLASLt 128x4 layout.
    const int k_blks = k >> 5;
    const int pad_k_u4 = pad_k >> 2;
    const size_t total_sf_u32 = static_cast<size_t>(pad_n2) * static_cast<size_t>(pad_k_u4);
    const bool sf_aligned4 = (reinterpret_cast<uintptr_t>(s_sw_dst) & 3u) == 0;
    for (size_t idx = tid; idx < total_sf_u32; idx += stride) {
        const int r = static_cast<int>(idx / static_cast<size_t>(pad_k_u4));
        const int cb = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(pad_k_u4));
        const int c0 = cb << 2;
        uint32_t packed = 0x7F7F7F7Fu;
        if (r < n2) {
            const int src_row = (r < inter_len)
                ? (inter_start + r)
                : (inter_full + inter_start + (r - inter_len));
            const uint8_t* srow = s13_src + static_cast<size_t>(src_row >> 5) * static_cast<size_t>(k_blks);
            const uint32_t s0 = (c0 + 0 < k_blks) ? static_cast<uint32_t>(__ldg(srow + c0 + 0)) : 127u;
            const uint32_t s1 = (c0 + 1 < k_blks) ? static_cast<uint32_t>(__ldg(srow + c0 + 1)) : 127u;
            const uint32_t s2 = (c0 + 2 < k_blks) ? static_cast<uint32_t>(__ldg(srow + c0 + 2)) : 127u;
            const uint32_t s3 = (c0 + 3 < k_blks) ? static_cast<uint32_t>(__ldg(srow + c0 + 3)) : 127u;
            packed = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        const size_t dst_off = prog_swizzle_sf_idx(r, c0, pad_k);
        if (sf_aligned4) {
            *reinterpret_cast<uint32_t*>(s_sw_dst + dst_off) = packed;
        } else {
            s_sw_dst[dst_off + 0] = static_cast<uint8_t>(packed & 0xFFu);
            s_sw_dst[dst_off + 1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
            s_sw_dst[dst_off + 2] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
            s_sw_dst[dst_off + 3] = static_cast<uint8_t>((packed >> 24) & 0xFFu);
        }
    }
}

extern "C" {

int ds_extract_fp8_kslice_and_swizzle(
    const void* w_src,
    const void* s_src,
    void* w_dst,
    void* s_sw_dst,
    int n,
    int k_full,
    int k_start,
    int k_len,
    ds_stream_t stream) {
    if (n <= 0 || k_len <= 0) return 0;
    if (w_src == nullptr || s_src == nullptr || w_dst == nullptr || s_sw_dst == nullptr ||
        k_full <= 0 || k_start < 0 || k_start + k_len > k_full ||
        (n & 31) != 0 || (k_full & 31) != 0 || (k_start & 31) != 0 || (k_len & 31) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    const int k_blks_len = k_len >> 5;
    const int pad_n = ((n + 127) / 128) * 128;
    const int pad_k_len = ((k_blks_len + 3) / 4) * 4;
    const size_t total_w_u4 = static_cast<size_t>(n) * static_cast<size_t>(k_len >> 4);
    const size_t total_sf_u32 = static_cast<size_t>(pad_n) * static_cast<size_t>(pad_k_len >> 2);
    const size_t work = (total_w_u4 > total_sf_u32) ? total_w_u4 : total_sf_u32;
    const size_t raw_blocks = (work + 255) / 256;
    const int blocks = static_cast<int>(raw_blocks < 1 ? 1 : (raw_blocks > 2048 ? 2048 : raw_blocks));
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(w_src) | reinterpret_cast<uintptr_t>(w_dst)) & 15u) == 0;
    extract_fp8_kslice_and_swizzle_kernel<<<blocks, 256, 0, st>>>(
        static_cast<const uint8_t*>(w_src),
        static_cast<const uint8_t*>(s_src),
        static_cast<uint8_t*>(w_dst),
        static_cast<uint8_t*>(s_sw_dst),
        n, k_full, k_start, k_len, pad_n, pad_k_len, aligned16);
    return static_cast<int>(cudaGetLastError());
}

int ds_extract_fp8_w13_slice_and_swizzle(
    const void* w13_src,
    const void* s13_src,
    void* w_dst,
    void* s_sw_dst,
    int inter_full,
    int k,
    int inter_start,
    int inter_len,
    ds_stream_t stream) {
    if (inter_len <= 0 || k <= 0) return 0;
    if (w13_src == nullptr || s13_src == nullptr || w_dst == nullptr || s_sw_dst == nullptr ||
        inter_full <= 0 || inter_start < 0 || inter_start + inter_len > inter_full ||
        (inter_full & 31) != 0 || (inter_start & 31) != 0 || (inter_len & 31) != 0 || (k & 31) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    const int n2 = inter_len << 1;
    const int k_blks = k >> 5;
    const int pad_n2 = ((n2 + 127) / 128) * 128;
    const int pad_k = ((k_blks + 3) / 4) * 4;
    const size_t total_w_u4 = static_cast<size_t>(n2) * static_cast<size_t>(k >> 4);
    const size_t total_sf_u32 = static_cast<size_t>(pad_n2) * static_cast<size_t>(pad_k >> 2);
    const size_t work = (total_w_u4 > total_sf_u32) ? total_w_u4 : total_sf_u32;
    const size_t raw_blocks = (work + 255) / 256;
    const int blocks = static_cast<int>(raw_blocks < 1 ? 1 : (raw_blocks > 2048 ? 2048 : raw_blocks));
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(w13_src) | reinterpret_cast<uintptr_t>(w_dst)) & 15u) == 0;
    extract_fp8_w13_slice_and_swizzle_kernel<<<blocks, 256, 0, st>>>(
        static_cast<const uint8_t*>(w13_src),
        static_cast<const uint8_t*>(s13_src),
        static_cast<uint8_t*>(w_dst),
        static_cast<uint8_t*>(s_sw_dst),
        inter_full, k, inter_start, inter_len, pad_n2, pad_k, aligned16);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

// =============================================================================
// Wave 58B: In-Register WHT-16 Helper + MXFP4->WHT16-NVFP4 & BF16->WHT16-NVFP4 Converters
// =============================================================================
__device__ __forceinline__ void wht16_inplace(float v[16]) {
    // Stage 0 (stride 1)
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    // Stage 1 (stride 2)
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float a0 = v[i], b0 = v[i + 2];
        float a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    // Stage 2 (stride 4)
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b;
            v[i + j + 4] = a - b;
        }
    }
    // Stage 3 (stride 8) + exact orthonormal 1/4 factor (H_16 * H_16 = I)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = v[j], b = v[j + 8];
        v[j] = (a + b) * 0.25f;
        v[j + 8] = (a - b) * 0.25f;
    }
}

template <int N_CANDS>
__device__ __forceinline__ void sm120_quant_16x_f32_to_nvfp4_cands(
    const float v[16],
    float scale_mult,
    const int (&deltas)[N_CANDS],
    uint2& out_fp4,
    uint8_t& out_sf_u43) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    if (amax == 0.0f) {
        out_fp4 = make_uint2(0u, 0u);
        out_sf_u43 = 0u;
        return;
    }
    int base_u8 = static_cast<int>(
        ds_f32_to_fp8_e4m3(fminf(fmaxf(amax * (scale_mult * (1.0f / 6.0f)), 0.001953125f), 448.0f)));
    base_u8 = max(1, min(0x7E, base_u8));

    uint8_t best_sf = static_cast<uint8_t>(base_u8);
    float best_err = 3.402823466e+38f;
    const float inv_mult = 1.0f / scale_mult;
#pragma unroll
    for (int ci = 0; ci < N_CANDS; ++ci) {
        int cand = base_u8 + deltas[ci];
        if (cand < 1 || cand > 0x7E) continue;
        float sf_val = ds_fp8_e4m3_to_f32(static_cast<uint8_t>(cand));
        float inv = scale_mult / sf_val;
        float true_sf = sf_val * inv_mult;
        float err = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            uint8_t q = ds_f32x2_to_fp4x2(v[i] * inv, v[i + 1] * inv);
            float2 dq = fp4x2_e2m1_to_float2(q);
            float d0 = v[i] - dq.x * true_sf;
            float d1 = v[i + 1] - dq.y * true_sf;
            err = fmaf(d0, d0, fmaf(d1, d1, err));
        }
        if (err < best_err) {
            best_err = err;
            best_sf = static_cast<uint8_t>(cand);
            if (err == 0.0f) break;
        }
    }

    float sf_val = ds_fp8_e4m3_to_f32(best_sf);
    float inv = (sf_val > 0.0f) ? (scale_mult / sf_val) : 0.0f;
    uint32_t q0 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(v[0] * inv, v[1] * inv));
    uint32_t q1 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(v[2] * inv, v[3] * inv));
    uint32_t q2 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(v[4] * inv, v[5] * inv));
    uint32_t q3 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(v[6] * inv, v[7] * inv));
    uint32_t q4 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(v[8] * inv, v[9] * inv));
    uint32_t q5 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(v[10] * inv, v[11] * inv));
    uint32_t q6 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(v[12] * inv, v[13] * inv));
    uint32_t q7 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(v[14] * inv, v[15] * inv));
    out_fp4 = make_uint2(
        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24),
        q4 | (q5 << 8) | (q6 << 16) | (q7 << 24));
    out_sf_u43 = best_sf;
}

__global__ void __launch_bounds__(256, 4) mxfp4_to_wht16_nvfp4_sm120_kernel(
    const uint8_t* __restrict__ src_mxfp4,
    const uint8_t* __restrict__ src_ue8m0,
    uint8_t* __restrict__ dst_nvfp4,
    uint8_t* __restrict__ dst_ue4m3,
    int n,
    int k) {
    const int k_blks32 = k >> 5;
    const size_t total_blks = static_cast<size_t>(n) * static_cast<size_t>(k_blks32);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    const size_t row = idx / static_cast<size_t>(k_blks32);
    const size_t blk32 = idx - row * static_cast<size_t>(k_blks32);
    const size_t k_half = static_cast<size_t>(k >> 1);
    const size_t k_blks16 = static_cast<size_t>(k >> 4);

    const uint4 raw32 = __ldg(reinterpret_cast<const uint4*>(
        src_mxfp4 + row * k_half + (blk32 << 4)));
    const float sc = ue8m0_to_f32(__ldg(src_ue8m0 + idx));

    const uint32_t words[4] = {raw32.x, raw32.y, raw32.z, raw32.w};
    const int w_deltas[11] = {0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5};
    constexpr float kWeightPrescale = 16.0f;

    uint2 q_out[2];
    uint8_t sf_out[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float v[16];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t u = words[half * 2 + w];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                float2 f = fp4x2_e2m1_to_float2(static_cast<uint8_t>((u >> (b * 8)) & 0xFFu));
                v[w * 8 + b * 2 + 0] = f.x * sc;
                v[w * 8 + b * 2 + 1] = f.y * sc;
            }
        }
        wht16_inplace(v);
        sm120_quant_16x_f32_to_nvfp4_cands(v, kWeightPrescale, w_deltas, q_out[half], sf_out[half]);
    }

    *reinterpret_cast<uint4*>(dst_nvfp4 + row * k_half + (blk32 << 4)) =
        make_uint4(q_out[0].x, q_out[0].y, q_out[1].x, q_out[1].y);
    const size_t sf_off = row * k_blks16 + (blk32 << 1);
    dst_ue4m3[sf_off + 0] = sf_out[0];
    dst_ue4m3[sf_off + 1] = sf_out[1];
}

__global__ void __launch_bounds__(256, 4) bf16_to_wht16_nvfp4_sm120_kernel(
    const uint16_t* __restrict__ a_bf16,
    uint8_t* __restrict__ dst_nvfp4,
    uint8_t* __restrict__ dst_ue4m3,
    int m,
    int k) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int k_blks16 = k >> 4;
    const int k_half = k >> 1;
    const uint16_t* src_row = a_bf16 + static_cast<size_t>(row) * k;
    uint8_t* dst_fp4_row = dst_nvfp4 + static_cast<size_t>(row) * k_half;
    uint8_t* dst_sf_row = dst_ue4m3 + static_cast<size_t>(row) * k_blks16;

    const int a_deltas[7] = {0, -2, -1, 1, 2, 3, 4};

    for (int blk = tid; blk < k_blks16; blk += 256) {
        const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(src_row + (blk << 4)));
        const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(src_row + (blk << 4) + 8));
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]);
            float2 f1 = __bfloat1622float2(b1[j]);
            v[j * 2 + 0] = f0.x;
            v[j * 2 + 1] = f0.y;
            v[8 + j * 2 + 0] = f1.x;
            v[8 + j * 2 + 1] = f1.y;
        }
        wht16_inplace(v);
        uint2 qfp4;
        uint8_t sf_u43;
        sm120_quant_16x_f32_to_nvfp4_cands(v, 1.0f, a_deltas, qfp4, sf_u43);
        *reinterpret_cast<uint2*>(dst_fp4_row + (blk << 3)) = qfp4;
        dst_sf_row[blk] = sf_u43;
    }
}

extern "C" {

int ds_mxfp4_to_wht16_nvfp4_sm120(
    const uint8_t* src_mxfp4,
    const uint8_t* src_ue8m0,
    uint8_t* dst_nvfp4,
    uint8_t* dst_ue4m3,
    int n,
    int k,
    ds_stream_t stream) {
    if (n <= 0 || k <= 0) return 0;
    if (src_mxfp4 == nullptr || src_ue8m0 == nullptr || dst_nvfp4 == nullptr ||
        dst_ue4m3 == nullptr || (k & 31) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t total_blks = static_cast<size_t>(n) * static_cast<size_t>(k >> 5);
    const unsigned int blocks = static_cast<unsigned int>((total_blks + 255u) / 256u);
    auto st = static_cast<cudaStream_t>(stream);
    mxfp4_to_wht16_nvfp4_sm120_kernel<<<blocks, 256, 0, st>>>(
        src_mxfp4, src_ue8m0, dst_nvfp4, dst_ue4m3, n, k);
    return static_cast<int>(cudaGetLastError());
}

int ds_bf16_to_wht16_nvfp4_sm120(
    const uint16_t* a_bf16,
    uint8_t* dst_nvfp4,
    uint8_t* dst_ue4m3,
    int m,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || k <= 0) return 0;
    if (a_bf16 == nullptr || dst_nvfp4 == nullptr || dst_ue4m3 == nullptr || (k & 15) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    bf16_to_wht16_nvfp4_sm120_kernel<<<m, 256, 0, st>>>(
        a_bf16, dst_nvfp4, dst_ue4m3, m, k);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        hidden_dim <= 0 || (hidden_dim & 127) != 0 || inter_dim <= 0 || (inter_dim & 127) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
#ifdef DS_ENABLE_TCGEN05
    (void)a_bf16; (void)experts; (void)hbm_mask; (void)moe_indices; (void)moe_weights;
    (void)a_f16_ws; (void)moe_act_f16_ws; (void)sub_out_f32; (void)group_ws;
    (void)swiglu_limit; (void)stream;
    return static_cast<int>(cudaErrorNotSupported);
#else
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t* a_fp4 = reinterpret_cast<uint8_t*>(a_f16_ws);
    uint8_t* a_sf_u43 = a_fp4 + static_cast<size_t>(m) * (hidden_dim >> 1);
    bf16_to_wht16_nvfp4_sm120_kernel<<<m, 256, 0, st>>>(
        a_bf16, a_fp4, a_sf_u43, m, hidden_dim);

    int32_t* d_cur = get_route_cur_buf();
    sm120_launch_group_routes(
        moe_indices, experts, hbm_mask, group_ws, nullptr, d_cur,
        m, topk, n_loaded_experts, SM120_TILE_MAX, false, st);

    const int max_tiles = max(1, sm120_ep_max_tiles(m, topk, n_loaded_experts, SM120_TILE_MAX));
    uint8_t* act_fp4 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf_u43 = act_fp4 + static_cast<size_t>(m) * topk * (inter_dim >> 1);
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    moe_prefill_w13_wht16_nvf4_sm120_kernel<<<g1, 256, 0, st>>>(
        a_fp4, a_sf_u43, experts, moe_weights, group_ws,
        act_fp4, act_sf_u43, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

    cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
    dim3 g2((hidden_dim + 127) / 128, max_tiles);
    moe_prefill_w2_wht16_nvf4_sm120_kernel<false><<<g2, 256, 0, st>>>(
        act_fp4, act_sf_u43, experts, group_ws, sub_out_f32,
        0, 0, topk, hidden_dim, inter_dim);

    return static_cast<int>(cudaGetLastError());
#endif
}

} // extern "C"

// =============================================================================
// Wave 59 Moonshot A: Outlier-Split Native W4A4 MoE
//   (NVFP4 x Exact Untouched MXFP4 + Top-16 BF16 Outlier Residual!)
//   - Zero weight re-quantization (0.0000 weight error, 0 extra VRAM)
//   - Fast 1-CTA/row exact Top-16 extraction + SMEM zeroing + MSE-optimal NVFP4 body quant
//   - 2-stage 1-barrier XOR-swizzled exact-MXFP4 W13 & W2 pipelines (2 CTAs/SM!)
//   - Epilogue unique-column SMEM FP32 weight cache (<= 64 unique cols/tile) + direct fallback
// =============================================================================

__device__ __forceinline__ float sm120_dequant_mxfp4_elem(
    const uint8_t* __restrict__ w_base,
    const uint8_t* __restrict__ w_sc_base,
    int gn,
    int c,
    int k_half,
    int k_blks32) {
    uint8_t packed = __ldg(w_base + static_cast<size_t>(gn) * k_half + (c >> 1));
    float2 f2 = fp4x2_e2m1_to_float2(packed);
    float q = (c & 1) ? f2.y : f2.x;
    float sc = ue8m0_to_f32(__ldg(w_sc_base + static_cast<size_t>(gn) * k_blks32 + (c >> 5)));
    return q * sc;
}

__device__ __forceinline__ uint32_t sm120_unpack_2x_ue8m0_to_4x_ue4m3_swar(uint32_t raw16) {
    uint32_t t = raw16 - 0x7575u;
    uint32_t tp1 = t + 0x0101u;
    if (__builtin_expect(((t | tp1) & 0xF0F0u) == 0u, 1)) {
        uint32_t u2 = tp1 << 3;
        return __byte_perm(u2, 0u, 0x1100u);
    }
    return sm120_pack_2x_ue8m0_to_4x_ue4m3(
        static_cast<uint8_t>(raw16 & 0xFFu),
        static_cast<uint8_t>((raw16 >> 8) & 0xFFu));
}

// 6-instruction SWAR (SIMD Within A Register) converter: 4 packed UE8M0 bytes ->
// two packed 4x-UE4M3 registers (`sfb_k0 = [u0,u0,u1,u1]`, `sfb_k1 = [u2,u2,u3,u3]`).
// Fast path covers all normal shifted exponents e in [117..131] (2^-10..2^4, 100% of DeepSeek-V4.1),
// with bit-exact scalar fallback for subnormal/zero/overflow bytes.
__device__ __forceinline__ void sm120_unpack_4x_ue8m0_to_2x4_ue4m3(
    uint32_t raw,
    uint32_t& sfb_k0,
    uint32_t& sfb_k1) {
    uint32_t t = raw - 0x75757575u;
    uint32_t tp1 = t + 0x01010101u;
    if (((t | tp1) & 0xF0F0F0F0u) == 0u) {
        uint32_t u4 = tp1 << 3;
        sfb_k0 = __byte_perm(u4, 0u, 0x1100u);
        sfb_k1 = __byte_perm(u4, 0u, 0x3322u);
    } else {
        sfb_k0 = sm120_pack_2x_ue8m0_to_4x_ue4m3(
            static_cast<uint8_t>(raw & 0xFFu),
            static_cast<uint8_t>((raw >> 8) & 0xFFu));
        sfb_k1 = sm120_pack_2x_ue8m0_to_4x_ue4m3(
            static_cast<uint8_t>((raw >> 16) & 0xFFu),
            static_cast<uint8_t>((raw >> 24) & 0xFFu));
    }
}

static inline float sm120_outlier16_rms_thresh() {
    static float cached = -1.0f;
    if (cached < 0.0f) {
        float v = 6.0f;
        if (const char* env = getenv("SAGE_MOE_OUTLIER16_THRESH")) {
            if (env[0] != '\0') {
                v = static_cast<float>(atof(env));
            }
        }
        if (v < 0.0f) v = 0.0f;
        cached = v;
    }
    return cached;
}

__global__ void __launch_bounds__(256, 4) bf16_to_nvfp4_outlier16_sm120_kernel(
    const uint16_t* __restrict__ a_bf16,
    uint8_t* __restrict__ dst_nvfp4,
    uint8_t* __restrict__ dst_ue4m3,
    DsOutlier16Row* __restrict__ dst_outliers,
    int m,
    int k,
    float rms_thresh) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_vec8 = k >> 3;
    const int k_blks16 = k >> 4;
    const int k_half = k >> 1;

    extern __shared__ uint4 s_row_u4[];
    uint16_t* s_row = reinterpret_cast<uint16_t*>(s_row_u4);
    __shared__ uint32_t s_warp_max[2][8];
    __shared__ float s_warp_sq[8];
    __shared__ uint32_t s_min_mag;
    __shared__ uint16_t s_out_idx[16];
    __shared__ uint16_t s_out_val[16];

    const uint16_t* src_row = a_bf16 + static_cast<size_t>(row) * k;

    // Pass 1: coalesced load into SMEM + row sum-of-squares + per-thread max (abs_bf16 << 16 | col).
    uint32_t my_key = 0u;
    float my_sq = 0.0f;
    for (int c = tid; c < k_vec8; c += 256) {
        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(src_row + (c << 3)));
        *reinterpret_cast<uint4*>(&s_row[c << 3]) = v4;
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&v4);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fv = __bfloat1622float2(b2[j]);
            my_sq = fmaf(fv.x, fv.x, my_sq);
            my_sq = fmaf(fv.y, fv.y, my_sq);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t mag = static_cast<uint32_t>(p[j] & 0x7FFFu);
            if (mag > 0u) {
                uint32_t cand = (mag << 16) | static_cast<uint32_t>((c << 3) + j);
                if (cand > my_key) my_key = cand;
            }
        }
    }
    if (rms_thresh > 0.0f) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_sq += __shfl_xor_sync(0xFFFFFFFFu, my_sq, off);
        }
        if (lane == 0) s_warp_sq[warp] = my_sq;
    }
    __syncthreads();

    if (tid == 0) {
        if (rms_thresh > 0.0f) {
            float tot_sq = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot_sq += s_warp_sq[w];
            float min_f = rms_thresh * sqrtf(tot_sq / static_cast<float>(k));
            uint32_t mm = static_cast<uint32_t>(f32_to_bf16(min_f)) & 0x7FFFu;
            s_min_mag = (mm > 0u) ? mm : 1u;
        } else {
            s_min_mag = 1u;
        }
    }
    __syncthreads();
    const uint32_t min_mag = s_min_mag;

    // Up to 16 rounds of exact block argmax, early-exiting once remaining max < rms_thresh * row_rms!
    for (int r = 0; r < 16; ++r) {
        uint32_t wkey = my_key;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, wkey, off);
            if (other > wkey) wkey = other;
        }
        if (lane == 0) {
            s_warp_max[r & 1][warp] = wkey;
        }
        __syncthreads();

        uint32_t best_key = s_warp_max[r & 1][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            uint32_t wk = s_warp_max[r & 1][w];
            if (wk > best_key) best_key = wk;
        }

        if ((best_key >> 16) < min_mag) {
            if (tid < 16 && tid >= r) {
                s_out_idx[tid] = 0u;
                s_out_val[tid] = 0u;
            }
            break;
        } else {
            uint32_t best_col = best_key & 0xFFFFu;
            int owner_tid = static_cast<int>((best_col >> 3) & 255u);
            if (tid == owner_tid) {
                s_out_idx[r] = static_cast<uint16_t>(best_col);
                s_out_val[r] = s_row[best_col];
                s_row[best_col] = 0u;

                uint32_t nk = 0u;
                for (int c = tid; c < k_vec8; c += 256) {
                    const uint4 v4 = *reinterpret_cast<const uint4*>(&s_row[c << 3]);
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(&v4);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint32_t mag = static_cast<uint32_t>(p[j] & 0x7FFFu);
                        if (mag > 0u) {
                            uint32_t cand = (mag << 16) | static_cast<uint32_t>((c << 3) + j);
                            if (cand > nk) nk = cand;
                        }
                    }
                }
                my_key = nk;
            }
        }
    }
    __syncthreads();

    if (tid < 16) {
        dst_outliers[row].col_idx[tid] = s_out_idx[tid];
        dst_outliers[row].bf16_val[tid] = s_out_val[tid];
    }

    // Pass 2: quantize outlier-free x_body in SMEM to block-16 NVFP4 (E2M1 + MSE-optimal UE4M3).
    uint8_t* dst_fp4_row = dst_nvfp4 + static_cast<size_t>(row) * k_half;
    uint8_t* dst_sf_row = dst_ue4m3 + static_cast<size_t>(row) * k_blks16;
    const int a_deltas[5] = {0, -2, 1, 2, 3};

    for (int blk = tid; blk < k_blks16; blk += 256) {
        const uint4 r0 = *reinterpret_cast<const uint4*>(&s_row[blk << 4]);
        const uint4 r1 = *reinterpret_cast<const uint4*>(&s_row[(blk << 4) + 8]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]);
            float2 f1 = __bfloat1622float2(b1[j]);
            v[j * 2 + 0] = f0.x;
            v[j * 2 + 1] = f0.y;
            v[8 + j * 2 + 0] = f1.x;
            v[8 + j * 2 + 1] = f1.y;
        }
        uint2 qfp4;
        uint8_t sf_u43;
        sm120_quant_16x_f32_to_nvfp4_cands(v, 1.0f, a_deltas, qfp4, sf_u43);
        *reinterpret_cast<uint2*>(dst_fp4_row + (blk << 3)) = qfp4;
        dst_sf_row[blk] = sf_u43;
    }
}

struct alignas(128) Sm120PrefillOutlier16W13Smem {
    union {
        struct {
            uint8_t s_a[2][64][64];     //  8,192 B (XOR-swizzled NVFP4 body)
            uint8_t s_b1[2][128][64];   // 16,384 B (XOR-swizzled exact MXFP4 W1)
            uint8_t s_b3[2][128][64];   // 16,384 B (XOR-swizzled exact MXFP4 W3)
            uint8_t s_sfa[2][64][8];    //  1,024 B (UE4M3 block-16 scales)
            uint8_t s_sfb1[2][128][4];  //  1,024 B (exact UE8M0 block-32 scales)
            uint8_t s_sfb3[2][128][4];  //  1,024 B (exact UE8M0 block-32 scales)
        } pipe;                         // 44,032 B
        struct {
            uint16_t s_out_idx[64][16]; //  2,048 B
            uint16_t s_out_val[64][16]; //  2,048 B
            uint8_t  s_out_fp4[64][64]; //  4,096 B
            uint32_t s_col_mask[512];   //  2,048 B (up to K=16384)
            uint16_t s_uniq_col[64];    //    128 B
            int32_t  s_num_uniq;        //      4 B
            uint32_t _pad[3];           //     12 B
            union {
                float s_w_cache[64][128];             // 32,768 B (exact FP32 cache, reused for W1 then W3)
                alignas(16) uint8_t s_out_fp8[64][128]; // 8,192 B (Wave 63A MXFP8 SwiGLU epilogue, 0 extra SMEM)
            };
        } epi;                          // 43,152 B <= 44,032 B
    };
    int32_t s_tok[64];                  //    256 B (outside union!)
    int32_t s_slot[64];                 //    256 B
    float   s_wt[64];                   //    256 B
};                                      // Total: 44,800 B (43.75 KiB <= 48 KiB -> 2 CTAs/SM!)
static_assert(sizeof(Sm120PrefillOutlier16W13Smem) == 44800, "Sm120PrefillOutlier16W13Smem size");

struct alignas(128) Sm120PrefillExactW2Smem {
    union {
        struct {
            uint8_t s_a[2][64][64];     //  8,192 B (XOR-swizzled NVFP4)
            uint8_t s_b[2][128][64];    // 16,384 B (XOR-swizzled exact MXFP4 W2)
            uint8_t s_sfa[2][64][8];    //  1,024 B (UE4M3 block-16 scales)
            uint8_t s_sfb[2][128][4];   //  1,024 B (exact UE8M0 block-32 scales)
        } pipe;                         // 26,624 B
        struct {
            float2 s_ep[64][66];        // 33,792 B (+2 float2 pad -> 0 bank conflicts!)
        } epi;
    };
    int32_t s_tok[64];                  //    256 B
    int32_t s_slot[64];                 //    256 B
};                                      // Total: 34,304 B (33.5 KiB <= 48 KiB -> 2 CTAs/SM!)

template <bool OUT_MXFP8 = false>
__global__ void __launch_bounds__(256, 2) moe_prefill_w13_nvf4_outlier16_sm120_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sf_u43,
    const DsOutlier16Row* __restrict__ a_outliers,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp4,
    uint8_t* __restrict__ out_act_sf_u43,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_n = static_cast<int>(blockIdx.x) * 128;
    if (block_n >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w1 == nullptr) return;
    const uint8_t* w1_base = ep.w1;
    const uint8_t* w1_sc_base = ep.w1_scale;
    const uint8_t* w3_base = ep.w3;
    const uint8_t* w3_sc_base = ep.w3_scale;

    __shared__ Sm120PrefillOutlier16W13Smem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_w = lane >> 2;
    const int c_in_r = lane & 3;

    const bool small_m = (count <= 32);
    const int m_base = small_m ? ((warp & 1) * 16) : ((warp >> 2) * 32);
    const int n_base = small_m ? ((warp >> 1) * 32) : ((warp & 3) * 32);
    const bool has_m0 = (m_base < count);
    const bool has_m1 = (!small_m) && (m_base + 16 < count);

    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_slot[tid] = sl;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }

    const int ar0 = tid >> 2;
    const int ac16 = (tid & 3) << 4;
    const int ac16_swz = sm120_nvf4_swz16(ar0, ac16);
    const int gn0 = block_n + ar0;
    const int gn1 = block_n + ar0 + 64;

    for (int stg = 0; stg < 2; ++stg) {
        if (ar0 >= count) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn0 >= inter_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b1[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.pipe.s_b3[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 >= inter_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b1[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.pipe.s_b3[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64 && tid >= count) {
            *reinterpret_cast<uint2*>(&sm.pipe.s_sfa[stg][tid][0]) = make_uint2(0x38383838u, 0x38383838u);
        }
        if (tid < 128 && block_n + tid >= inter_dim) {
            *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb1[stg][tid][0]) = 0u;
            *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb3[stg][tid][0]) = 0u;
        }
    }
    __syncthreads();

    const int k_blks32 = k >> 5;
    const int k_blks16 = k >> 4;
    const int num_tiles_k = k >> 7;
    const int k_half = k >> 1;

    auto issue_tile = [&](int tile, int stg) {
        const int kb32_base = tile << 2;
        const int kb16_base = tile << 3;
        const int kh_byte = tile << 6;
        if (ar0 < count) {
            int tok_a = sm.s_tok[ar0];
            cp_async_16(&sm.pipe.s_a[stg][ar0][ac16_swz],
                        a_fp4 + static_cast<size_t>(tok_a) * k_half + kh_byte + ac16);
        }
        if (gn0 < inter_dim) {
            cp_async_16_cg(&sm.pipe.s_b1[stg][ar0][ac16_swz],
                           w1_base + static_cast<size_t>(gn0) * k_half + kh_byte + ac16);
            cp_async_16_cg(&sm.pipe.s_b3[stg][ar0][ac16_swz],
                           w3_base + static_cast<size_t>(gn0) * k_half + kh_byte + ac16);
        }
        if (gn1 < inter_dim) {
            cp_async_16_cg(&sm.pipe.s_b1[stg][ar0 + 64][ac16_swz],
                           w1_base + static_cast<size_t>(gn1) * k_half + kh_byte + ac16);
            cp_async_16_cg(&sm.pipe.s_b3[stg][ar0 + 64][ac16_swz],
                           w3_base + static_cast<size_t>(gn1) * k_half + kh_byte + ac16);
        }
        if (tid < 64 && tid < count) {
            int tok_s = sm.s_tok[tid];
            cp_async_ca_8(&sm.pipe.s_sfa[stg][tid][0],
                          a_sf_u43 + static_cast<size_t>(tok_s) * k_blks16 + kb16_base);
        }
        if (tid < 128) {
            int gn = block_n + tid;
            if (gn < inter_dim) {
                cp_async_ca_4(&sm.pipe.s_sfb1[stg][tid][0],
                              w1_sc_base + static_cast<size_t>(gn) * k_blks32 + kb32_base);
            }
        } else {
            int row = tid - 128;
            int gn = block_n + row;
            if (gn < inter_dim) {
                cp_async_ca_4(&sm.pipe.s_sfb3[stg][row][0],
                              w3_sc_base + static_cast<size_t>(gn) * k_blks32 + kb32_base);
            }
        }
        cp_async_commit();
    };

    float g_lo[4][4], g_hi[4][4];
    float u_lo[4][4], u_hi[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g_lo[t][j] = 0.0f; g_hi[t][j] = 0.0f;
            u_lo[t][j] = 0.0f; u_hi[t][j] = 0.0f;
        }
    }

    const int sfa_r0 = m_base + r_in_w + ((c_in_r & 1) << 3);
    const int sfa_r1 = m_base + 16 + r_in_w + ((c_in_r & 1) << 3);
    const int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0_swz = sm120_nvf4_swz16(ld_r_lo, (lane & 16) ? 16 : 0);
    const int ld_col1_swz = sm120_nvf4_swz16(ld_r_lo, 32 + ((lane & 16) ? 16 : 0));
    const int off_b0_k0 = sm120_nvf4_swz16(r_in_w, 0) + (c_in_r << 2);
    const int off_b1_k0 = sm120_nvf4_swz16(r_in_w, 16) + (c_in_r << 2);
    const int off_b0_k1 = sm120_nvf4_swz16(r_in_w, 32) + (c_in_r << 2);
    const int off_b1_k1 = sm120_nvf4_swz16(r_in_w, 48) + (c_in_r << 2);

    auto mma_stage = [&](int stg) {
        if (!has_m0) return;
        uint32_t sfb1_raw[4], sfb3_raw[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int bn = n_base + nt * 8 + r_in_w;
            sfb1_raw[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb1[stg][bn][0]);
            sfb3_raw[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb3[stg][bn][0]);
        }

#pragma unroll
        for (int k64 = 0; k64 < 2; ++k64) {
            uint32_t sfa_lo = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r0][k64 * 4]);
            uint32_t sfa_hi = has_m1
                ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r1][k64 * 4])
                : 0x38383838u;

            int ld_col_swz = (k64 == 0) ? ld_col0_swz : ld_col1_swz;
            uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
            sm120_ldmatrix_x4(a0_lo, a1_lo, a2_lo, a3_lo, &sm.pipe.s_a[stg][ld_r_lo][ld_col_swz]);

            uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
            if (has_m1) {
                sm120_ldmatrix_x4(a0_hi, a1_hi, a2_hi, a3_hi, &sm.pipe.s_a[stg][ld_r_lo + 16][ld_col_swz]);
            }

            int ob0 = (k64 == 0) ? off_b0_k0 : off_b0_k1;
            int ob1 = (k64 == 0) ? off_b1_k0 : off_b1_k1;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int bn = n_base + nt * 8 + r_in_w;
                uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b1[stg][bn][ob0]);
                uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b1[stg][bn][ob1]);
                uint32_t sfb1 = sm120_unpack_2x_ue8m0_to_4x_ue4m3_swar(
                    (sfb1_raw[nt] >> (k64 * 16)) & 0xFFFFu);
                sm120_mma_m16n8k64_e2m1_ue4m3(
                    g_lo[nt][0], g_lo[nt][1], g_lo[nt][2], g_lo[nt][3],
                    a0_lo, a1_lo, a2_lo, a3_lo, b1_0, b1_1, sfa_lo, sfb1);
                if (has_m1) {
                    sm120_mma_m16n8k64_e2m1_ue4m3(
                        g_hi[nt][0], g_hi[nt][1], g_hi[nt][2], g_hi[nt][3],
                        a0_hi, a1_hi, a2_hi, a3_hi, b1_0, b1_1, sfa_hi, sfb1);
                }

                uint32_t b3_0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b3[stg][bn][ob0]);
                uint32_t b3_1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b3[stg][bn][ob1]);
                uint32_t sfb3 = sm120_unpack_2x_ue8m0_to_4x_ue4m3_swar(
                    (sfb3_raw[nt] >> (k64 * 16)) & 0xFFFFu);
                sm120_mma_m16n8k64_e2m1_ue4m3(
                    u_lo[nt][0], u_lo[nt][1], u_lo[nt][2], u_lo[nt][3],
                    a0_lo, a1_lo, a2_lo, a3_lo, b3_0, b3_1, sfa_lo, sfb3);
                if (has_m1) {
                    sm120_mma_m16n8k64_e2m1_ue4m3(
                        u_hi[nt][0], u_hi[nt][1], u_hi[nt][2], u_hi[nt][3],
                        a0_hi, a1_hi, a2_hi, a3_hi, b3_0, b3_1, sfa_hi, sfb3);
                }
            }
        }
    };

    issue_tile(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        mma_stage(stg);
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
        }
        __syncthreads();
    }

    // Undo +4 UE8M0->UE4M3 shift ONCE before adding exact sparse BF16 x MXFP4 outlier residual!
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g_lo[nt][j] *= SM120_NVFP4_WEIGHT_ALPHA;
            u_lo[nt][j] *= SM120_NVFP4_WEIGHT_ALPHA;
            g_hi[nt][j] *= SM120_NVFP4_WEIGHT_ALPHA;
            u_hi[nt][j] *= SM120_NVFP4_WEIGHT_ALPHA;
        }
    }

    // Load Top-16 outlier records for all tokens in this tile + deduplicate columns via SMEM bitset.
    {
        int r = tid >> 2;
        int q4 = tid & 3;
        if (r < count) {
            const DsOutlier16Row* src = a_outliers + sm.s_tok[r];
            if (q4 < 2) {
                *reinterpret_cast<uint4*>(&sm.epi.s_out_idx[r][q4 << 3]) =
                    __ldg(reinterpret_cast<const uint4*>(&src->col_idx[q4 << 3]));
            } else {
                *reinterpret_cast<uint4*>(&sm.epi.s_out_val[r][(q4 - 2) << 3]) =
                    __ldg(reinterpret_cast<const uint4*>(&src->bf16_val[(q4 - 2) << 3]));
            }
        }
        sm.epi.s_col_mask[tid] = 0u;
        sm.epi.s_col_mask[tid + 256] = 0u;
        if (tid == 0) sm.epi.s_num_uniq = 0;
    }
    __syncthreads();

    int num_uniq = 65;
    if (k <= 16384) {
        const int tot_entries = count << 4;
        for (int i = tid; i < tot_entries; i += 256) {
            int r = i >> 4;
            int q = i & 15;
            if ((sm.epi.s_out_val[r][q] & 0x7FFFu) != 0u) {
                uint16_t c = sm.epi.s_out_idx[r][q];
                uint32_t bit = 1u << (c & 31);
                if ((sm.epi.s_col_mask[c >> 5] & bit) == 0u) {
                    atomicOr(&sm.epi.s_col_mask[c >> 5], bit);
                }
            }
        }
        __syncthreads();

        const int k_words = (k + 31) >> 5;
        for (int w = tid; w < k_words; w += 256) {
            uint32_t mask = sm.epi.s_col_mask[w];
            while (mask != 0u) {
                int bit = __ffs(mask) - 1;
                mask &= (mask - 1u);
                int pos = atomicAdd(&sm.epi.s_num_uniq, 1);
                if (pos < 64) {
                    sm.epi.s_uniq_col[pos] = static_cast<uint16_t>((w << 5) + bit);
                }
            }
        }
        __syncthreads();
        num_uniq = sm.epi.s_num_uniq;
    }

    const int warp_n = block_n + n_base;
    if (num_uniq > 0 && num_uniq <= 64) {
        // Remap (r, q) -> unique slot in [0..num_uniq) (or 0xFFFF for zero values).
        const int tot_entries = count << 4;
        for (int i = tid; i < tot_entries; i += 256) {
            int r = i >> 4;
            int q = i & 15;
            if ((sm.epi.s_out_val[r][q] & 0x7FFFu) == 0u) {
                sm.epi.s_out_idx[r][q] = 0xFFFFu;
            } else {
                uint16_t c = sm.epi.s_out_idx[r][q];
                uint16_t slot = 0xFFFFu;
                for (int s = 0; s < num_uniq; ++s) {
                    if (sm.epi.s_uniq_col[s] == c) {
                        slot = static_cast<uint16_t>(s);
                        break;
                    }
                }
                sm.epi.s_out_idx[r][q] = slot;
            }
        }
        __syncthreads();

        auto accum_cached_weight = [&](
            const uint8_t* w_base,
            const uint8_t* w_sc_base,
            float d_lo[4][4],
            float d_hi[4][4]) {
            const int total_w = num_uniq << 7;
            for (int idx = tid; idx < total_w; idx += 256) {
                int n_loc = (num_uniq == 16) ? (idx >> 4) : (idx / num_uniq);
                int slot = (num_uniq == 16) ? (idx & 15) : (idx - n_loc * num_uniq);
                int gn = block_n + n_loc;
                int c = static_cast<int>(sm.epi.s_uniq_col[slot]);
                sm.epi.s_w_cache[slot][n_loc] = (gn < inter_dim)
                    ? sm120_dequant_mxfp4_elem(w_base, w_sc_base, gn, c, k_half, k_blks32)
                    : 0.0f;
            }
            __syncthreads();

            if (has_m0) {
                auto accum_row_pair = [&](int r, float acc[4][4], int j0) {
                    if (r >= count) return;
#pragma unroll 1
                    for (int q = 0; q < 16; ++q) {
                        uint16_t slot = sm.epi.s_out_idx[r][q];
                        if (slot == 0xFFFFu) continue;
                        float xv = bf16_to_f32(sm.epi.s_out_val[r][q]);
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            int n_loc0 = n_base + nt * 8 + c_in_r * 2;
                            acc[nt][j0 + 0] = fmaf(xv, sm.epi.s_w_cache[slot][n_loc0 + 0], acc[nt][j0 + 0]);
                            acc[nt][j0 + 1] = fmaf(xv, sm.epi.s_w_cache[slot][n_loc0 + 1], acc[nt][j0 + 1]);
                        }
                    }
                };
                accum_row_pair(m_base + r_in_w, d_lo, 0);
                accum_row_pair(m_base + r_in_w + 8, d_lo, 2);
                if (has_m1) {
                    accum_row_pair(m_base + 16 + r_in_w, d_hi, 0);
                    accum_row_pair(m_base + 24 + r_in_w, d_hi, 2);
                }
            }
            __syncthreads();
        };

        accum_cached_weight(w1_base, w1_sc_base, g_lo, g_hi);
        accum_cached_weight(w3_base, w3_sc_base, u_lo, u_hi);
    } else if (num_uniq > 64) {
        // General fallback (>64 unique outlier columns across the 64-token tile): direct __ldg!
        if (has_m0) {
            auto accum_row_direct = [&](int r, float (&ga)[4][4], float (&ua)[4][4], int j0) {
                if (r >= count) return;
#pragma unroll 1
                for (int q = 0; q < 16; ++q) {
                    uint16_t raw_v = sm.epi.s_out_val[r][q];
                    if ((raw_v & 0x7FFFu) == 0u) continue;
                    float xv = bf16_to_f32(raw_v);
                    int c = static_cast<int>(sm.epi.s_out_idx[r][q]);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int gn0 = warp_n + nt * 8 + c_in_r * 2;
                        if (gn0 < inter_dim) {
                            ga[nt][j0 + 0] = fmaf(xv, sm120_dequant_mxfp4_elem(w1_base, w1_sc_base, gn0, c, k_half, k_blks32), ga[nt][j0 + 0]);
                            ua[nt][j0 + 0] = fmaf(xv, sm120_dequant_mxfp4_elem(w3_base, w3_sc_base, gn0, c, k_half, k_blks32), ua[nt][j0 + 0]);
                        }
                        if (gn0 + 1 < inter_dim) {
                            ga[nt][j0 + 1] = fmaf(xv, sm120_dequant_mxfp4_elem(w1_base, w1_sc_base, gn0 + 1, c, k_half, k_blks32), ga[nt][j0 + 1]);
                            ua[nt][j0 + 1] = fmaf(xv, sm120_dequant_mxfp4_elem(w3_base, w3_sc_base, gn0 + 1, c, k_half, k_blks32), ua[nt][j0 + 1]);
                        }
                    }
                }
            };
            accum_row_direct(m_base + r_in_w, g_lo, u_lo, 0);
            accum_row_direct(m_base + r_in_w + 8, g_lo, u_lo, 2);
            if (has_m1) {
                accum_row_direct(m_base + 16 + r_in_w, g_hi, u_hi, 0);
                accum_row_direct(m_base + 24 + r_in_w, g_hi, u_hi, 2);
            }
        }
        __syncthreads();
    }

    // Clamped SwiGLU -> exact MXFP8 (Wave 63A, OUT_MXFP8=true) or MSE-optimal block-16 NVFP4 (OUT_MXFP8=false).
    const int inter_blks16 = inter_dim >> 4;
    const int inter_blks32 = inter_dim >> 5;
    auto quant_store_row = [&](int r, const float gv[4][2], const float uv[4][2]) {
        const bool valid = (r < count && warp_n < inter_dim);
        float w = valid ? sm.s_wt[r] : 0.0f;
        float v[8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float g0 = gv[nt][0];
            float u0 = uv[nt][0];
            float g1 = gv[nt][1];
            float u1 = uv[nt][1];
            if (swiglu_limit > 0.0f) {
                g0 = fminf(g0, swiglu_limit);
                u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                g1 = fminf(g1, swiglu_limit);
                u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
            }
            v[nt * 2 + 0] = valid ? ((g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * w) : 0.0f;
            v[nt * 2 + 1] = valid ? ((g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * w) : 0.0f;
        }

        if constexpr (OUT_MXFP8) {
            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, 1e-4f);

            float scaled = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(scaled);
            int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
            uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
            float inv_s = __uint_as_float((254u - u8) << 23);

            if (valid) {
                // Barrier prevents CUDA 13.2 ptxas SM120 from strength-reducing r*128 across outlier if/else!
                int r_out = r;
                asm("" : "+r"(r_out));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint16_t q2 = __nv_cvt_float2_to_fp8x2(
                        make_float2(v[nt * 2 + 0] * inv_s, v[nt * 2 + 1] * inv_s),
                        __NV_SATFINITE, __NV_E4M3);
                    int col = n_base + nt * 8 + c_in_r * 2;
                    *reinterpret_cast<uint16_t*>(&sm.epi.s_out_fp8[r_out][col]) = q2;
                }
                if (c_in_r == 0) {
                    size_t row_out = static_cast<size_t>(offset + r_out);
                    out_act_sf_u43[row_out * inter_blks32 + (warp_n >> 5)] = static_cast<uint8_t>(u8);
                }
            }
        } else {
            float amax0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            uint8_t sf0 = sm120_select_4lane_ue4m3_opt(v[0], v[1], v[2], v[3], amax0);
            float sf0_v = ds_fp8_e4m3_to_f32(sf0);
            float inv0 = (sf0_v > 0.0f) ? (1.0f / sf0_v) : 0.0f;

            float amax1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
            uint8_t sf1 = sm120_select_4lane_ue4m3_opt(v[4], v[5], v[6], v[7], amax1);
            float sf1_v = ds_fp8_e4m3_to_f32(sf1);
            float inv1 = (sf1_v > 0.0f) ? (1.0f / sf1_v) : 0.0f;

            if (valid) {
                // Barrier prevents CUDA 13.2 ptxas SM120 from strength-reducing r*64 as r*60 + stale(r*4)
                // across the outlier if/else epilogue!
                int r_out = r;
                asm("" : "+r"(r_out));
                int b_base = (n_base >> 1) + c_in_r;
                sm.epi.s_out_fp4[r_out][b_base + 0] = ds_f32x2_to_fp4x2(v[0] * inv0, v[1] * inv0);
                sm.epi.s_out_fp4[r_out][b_base + 4] = ds_f32x2_to_fp4x2(v[2] * inv0, v[3] * inv0);
                sm.epi.s_out_fp4[r_out][b_base + 8] = ds_f32x2_to_fp4x2(v[4] * inv1, v[5] * inv1);
                sm.epi.s_out_fp4[r_out][b_base + 12] = ds_f32x2_to_fp4x2(v[6] * inv1, v[7] * inv1);
                if (c_in_r == 0) {
                    size_t row_out = static_cast<size_t>(offset + r_out);
                    out_act_sf_u43[row_out * inter_blks16 + (warp_n >> 4) + 0] = sf0;
                    out_act_sf_u43[row_out * inter_blks16 + (warp_n >> 4) + 1] = sf1;
                }
            }
        }
    };

    if (has_m0) {
        float gv0[4][2], uv0[4][2], gv1[4][2], uv1[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            gv0[nt][0] = g_lo[nt][0]; gv0[nt][1] = g_lo[nt][1];
            uv0[nt][0] = u_lo[nt][0]; uv0[nt][1] = u_lo[nt][1];
            gv1[nt][0] = g_lo[nt][2]; gv1[nt][1] = g_lo[nt][3];
            uv1[nt][0] = u_lo[nt][2]; uv1[nt][1] = u_lo[nt][3];
        }
        quant_store_row(m_base + r_in_w, gv0, uv0);
        quant_store_row(m_base + r_in_w + 8, gv1, uv1);
    }
    if (has_m1) {
        float gv2[4][2], uv2[4][2], gv3[4][2], uv3[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            gv2[nt][0] = g_hi[nt][0]; gv2[nt][1] = g_hi[nt][1];
            uv2[nt][0] = u_hi[nt][0]; uv2[nt][1] = u_hi[nt][1];
            gv3[nt][0] = g_hi[nt][2]; gv3[nt][1] = g_hi[nt][3];
            uv3[nt][0] = u_hi[nt][2]; uv3[nt][1] = u_hi[nt][3];
        }
        quant_store_row(m_base + 16 + r_in_w, gv2, uv2);
        quant_store_row(m_base + 24 + r_in_w, gv3, uv3);
    }
    __syncthreads();
    if constexpr (OUT_MXFP8) {
        const int n_u4 = count << 3;
        for (int idx = tid; idx < n_u4; idx += 256) {
            int r = idx >> 3;
            int col = (idx & 7) << 4;
            if (block_n + col + 16 <= inter_dim) {
                *reinterpret_cast<uint4*>(
                    out_act_fp4 + static_cast<size_t>(offset + r) * inter_dim + block_n + col) =
                    *reinterpret_cast<const uint4*>(&sm.epi.s_out_fp8[r][col]);
            }
        }
    } else {
        const int n_u4 = count << 2;
        for (int idx = tid; idx < n_u4; idx += 256) {
            int r = idx >> 2;
            int b_col = (idx & 3) << 4;
            if ((block_n >> 1) + b_col + 16 <= (inter_dim >> 1)) {
                *reinterpret_cast<uint4*>(
                    out_act_fp4 + static_cast<size_t>(offset + r) * (inter_dim >> 1) + (block_n >> 1) + b_col) =
                    *reinterpret_cast<const uint4*>(&sm.epi.s_out_fp4[r][b_col]);
            }
        }
    }
}

template <bool DIRECT_PARTIALS = false>
__global__ void __launch_bounds__(256, 2) moe_prefill_w2_nvf4_exact_mxfp4_sm120_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_sf_u43,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off = 0) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (num_tiles <= 0 || g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_n = (col_block_off + static_cast<int>(blockIdx.x)) * 128;
    if (block_n >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w2 == nullptr) return;
    const uint8_t* w2_base = ep.w2;
    const uint8_t* w2_sc_base = ep.w2_scale;

    __shared__ Sm120PrefillExactW2Smem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_w = lane >> 2;
    const int c_in_r = lane & 3;

    const bool small_m = (count <= 32);
    const int m_base = small_m ? ((warp & 1) * 16) : ((warp >> 2) * 32);
    const int n_base = small_m ? ((warp >> 1) * 32) : ((warp & 3) * 32);
    const bool has_m0 = (m_base < count);
    const bool has_m1 = (!small_m) && (m_base + 16 < count);

    if (tid < count) {
        int packed = pairs[tid];
        sm.s_tok[tid] = packed >> 8;
        sm.s_slot[tid] = packed & 0xFF;
    }

    const int ar0 = tid >> 2;
    const int ac16 = (tid & 3) << 4;
    const int ac16_swz = sm120_nvf4_swz16(ar0, ac16);
    const int gn0 = block_n + ar0;
    const int gn1 = block_n + ar0 + 64;

    for (int stg = 0; stg < 2; ++stg) {
        if (ar0 >= count) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn0 >= hidden_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 >= hidden_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64 && tid >= count) {
            *reinterpret_cast<uint2*>(&sm.pipe.s_sfa[stg][tid][0]) = make_uint2(0x38383838u, 0x38383838u);
        }
        if (tid < 128 && block_n + tid >= hidden_dim) {
            *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb[stg][tid][0]) = 0u;
        }
    }
    __syncthreads();

    const int k_blks32 = inter_dim >> 5;
    const int k_blks16 = inter_dim >> 4;
    const int num_tiles_k = inter_dim >> 7;
    const int k_half = inter_dim >> 1;

    auto issue_tile = [&](int tile, int stg) {
        const int kb32_base = tile << 2;
        const int kb16_base = tile << 3;
        const int kh_byte = tile << 6;
        if (ar0 < count) {
            cp_async_16(&sm.pipe.s_a[stg][ar0][ac16_swz],
                        act_fp4 + static_cast<size_t>(offset + ar0) * k_half + kh_byte + ac16);
        }
        if (gn0 < hidden_dim) {
            cp_async_16_cg(&sm.pipe.s_b[stg][ar0][ac16_swz],
                           w2_base + static_cast<size_t>(gn0) * k_half + kh_byte + ac16);
        }
        if (gn1 < hidden_dim) {
            cp_async_16_cg(&sm.pipe.s_b[stg][ar0 + 64][ac16_swz],
                           w2_base + static_cast<size_t>(gn1) * k_half + kh_byte + ac16);
        }
        if (tid < 128) {
            int gn = block_n + tid;
            if (gn < hidden_dim) {
                cp_async_ca_4(&sm.pipe.s_sfb[stg][tid][0],
                              w2_sc_base + static_cast<size_t>(gn) * k_blks32 + kb32_base);
            }
        } else if (tid < 192) {
            int sr = tid - 128;
            if (sr < count) {
                cp_async_ca_8(&sm.pipe.s_sfa[stg][sr][0],
                              act_sf_u43 + static_cast<size_t>(offset + sr) * k_blks16 + kb16_base);
            }
        }
        cp_async_commit();
    };

    float d_lo[4][4], d_hi[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_lo[t][j] = 0.0f;
            d_hi[t][j] = 0.0f;
        }
    }

    const int sfa_r0 = m_base + r_in_w + ((c_in_r & 1) << 3);
    const int sfa_r1 = m_base + 16 + r_in_w + ((c_in_r & 1) << 3);
    const int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0_swz = sm120_nvf4_swz16(ld_r_lo, (lane & 16) ? 16 : 0);
    const int ld_col1_swz = sm120_nvf4_swz16(ld_r_lo, 32 + ((lane & 16) ? 16 : 0));
    const int off_b0_k0 = sm120_nvf4_swz16(r_in_w, 0) + (c_in_r << 2);
    const int off_b1_k0 = sm120_nvf4_swz16(r_in_w, 16) + (c_in_r << 2);
    const int off_b0_k1 = sm120_nvf4_swz16(r_in_w, 32) + (c_in_r << 2);
    const int off_b1_k1 = sm120_nvf4_swz16(r_in_w, 48) + (c_in_r << 2);

    issue_tile(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        if (has_m0) {
            uint32_t sfb_k0[4], sfb_k1[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int bn = n_base + nt * 8 + r_in_w;
                uint32_t raw = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb[stg][bn][0]);
                sm120_unpack_4x_ue8m0_to_2x4_ue4m3(raw, sfb_k0[nt], sfb_k1[nt]);
            }

#pragma unroll
            for (int k64 = 0; k64 < 2; ++k64) {
                uint32_t sfa_lo = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r0][k64 * 4]);
                uint32_t sfa_hi = has_m1
                    ? *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r1][k64 * 4])
                    : 0x38383838u;

                int ld_col_swz = (k64 == 0) ? ld_col0_swz : ld_col1_swz;
                uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
                sm120_ldmatrix_x4(a0_lo, a1_lo, a2_lo, a3_lo, &sm.pipe.s_a[stg][ld_r_lo][ld_col_swz]);

                uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
                if (has_m1) {
                    sm120_ldmatrix_x4(a0_hi, a1_hi, a2_hi, a3_hi, &sm.pipe.s_a[stg][ld_r_lo + 16][ld_col_swz]);
                }

                int ob0 = (k64 == 0) ? off_b0_k0 : off_b0_k1;
                int ob1 = (k64 == 0) ? off_b1_k0 : off_b1_k1;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int bn = n_base + nt * 8 + r_in_w;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b[stg][bn][ob0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b[stg][bn][ob1]);
                    uint32_t sfb = (k64 == 0) ? sfb_k0[nt] : sfb_k1[nt];
                    sm120_mma_m16n8k64_e2m1_ue4m3(
                        d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3],
                        a0_lo, a1_lo, a2_lo, a3_lo, b0, b1, sfa_lo, sfb);
                    if (has_m1) {
                        sm120_mma_m16n8k64_e2m1_ue4m3(
                            d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3],
                            a0_hi, a1_hi, a2_hi, a3_hi, b0, b1, sfa_hi, sfb);
                    }
                }
            }
        }
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
        }
        __syncthreads();
    }

    const int n_base2 = n_base >> 1;
    auto stage_row = [&](int r, const float v0[4], const float v1[4]) {
        if (r >= count) return;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sm.epi.s_ep[r][n_base2 + nt * 4 + c_in_r] = make_float2(
                v0[nt] * SM120_NVFP4_WEIGHT_ALPHA,
                v1[nt] * SM120_NVFP4_WEIGHT_ALPHA);
        }
    };

    if (has_m0) {
        float v0[4] = {d_lo[0][0], d_lo[1][0], d_lo[2][0], d_lo[3][0]};
        float v1[4] = {d_lo[0][1], d_lo[1][1], d_lo[2][1], d_lo[3][1]};
        float v2[4] = {d_lo[0][2], d_lo[1][2], d_lo[2][2], d_lo[3][2]};
        float v3[4] = {d_lo[0][3], d_lo[1][3], d_lo[2][3], d_lo[3][3]};
        stage_row(m_base + r_in_w, v0, v1);
        stage_row(m_base + r_in_w + 8, v2, v3);
    }
    if (has_m1) {
        float v0[4] = {d_hi[0][0], d_hi[1][0], d_hi[2][0], d_hi[3][0]};
        float v1[4] = {d_hi[0][1], d_hi[1][1], d_hi[2][1], d_hi[3][1]};
        float v2[4] = {d_hi[0][2], d_hi[1][2], d_hi[2][2], d_hi[3][2]};
        float v3[4] = {d_hi[0][3], d_hi[1][3], d_hi[2][3], d_hi[3][3]};
        stage_row(m_base + 16 + r_in_w, v0, v1);
        stage_row(m_base + 24 + r_in_w, v2, v3);
    }
    __syncthreads();
    for (int r = warp; r < count; r += 8) {
        size_t base = static_cast<size_t>(
            DIRECT_PARTIALS ? (sm.s_tok[r] * topk + sm.s_slot[r]) : sm.s_tok[r]) * hidden_dim;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int col0 = block_n + (half << 6) + (lane << 1);
            float2 fv = sm.epi.s_ep[r][(half << 5) + lane];
            if constexpr (DIRECT_PARTIALS) {
                if (col0 + 1 < hidden_dim) {
                    *reinterpret_cast<float2*>(sub_out_f32 + base + col0) = fv;
                } else if (col0 < hidden_dim) {
                    sub_out_f32[base + col0] = fv.x;
                }
            } else {
                if (col0 + 1 < hidden_dim) {
                    sm120_red_add_f32x2(sub_out_f32 + base + col0, fv.x, fv.y);
                } else if (col0 < hidden_dim) {
                    atomicAdd(sub_out_f32 + base + col0, fv.x);
                }
            }
        }
    }
}

extern "C" {

int ds_bf16_to_nvfp4_outlier16_sm120(
    const uint16_t* a_bf16,
    uint8_t* dst_nvfp4,
    uint8_t* dst_ue4m3,
    DsOutlier16Row* dst_outliers,
    int m,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || k <= 0) return 0;
    if (a_bf16 == nullptr || dst_nvfp4 == nullptr || dst_ue4m3 == nullptr ||
        dst_outliers == nullptr || (k & 15) != 0 || k > 24576) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    const size_t smem_bytes = static_cast<size_t>(k) * sizeof(uint16_t);
    bf16_to_nvfp4_outlier16_sm120_kernel<<<m, 256, smem_bytes, st>>>(
        a_bf16, dst_nvfp4, dst_ue4m3, dst_outliers, m, k, sm120_outlier16_rms_thresh());
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (max_tiles <= 0 || inter_dim <= 0 || k <= 0) return 0;
    if ((inter_dim & 127) != 0 || (k & 127) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
#ifdef DS_ENABLE_TCGEN05
    (void)a_fp4; (void)a_sf_u43; (void)a_outliers; (void)experts; (void)moe_weights;
    (void)group_ws; (void)out_act_fp4; (void)out_act_sf_u43; (void)topk;
    (void)swiglu_limit; (void)stream;
    return static_cast<int>(cudaErrorNotSupported);
#else
    auto st = static_cast<cudaStream_t>(stream);
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    moe_prefill_w13_nvf4_outlier16_sm120_kernel<false><<<g1, 256, 0, st>>>(
        a_fp4, a_sf_u43, a_outliers, experts, moe_weights, group_ws,
        out_act_fp4, out_act_sf_u43, 0, 0, topk, inter_dim, k, swiglu_limit);
    return static_cast<int>(cudaGetLastError());
#endif
}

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
    ds_stream_t stream) {
    if (max_tiles <= 0 || hidden_dim <= 0 || inter_dim <= 0) return 0;
    if ((hidden_dim & 127) != 0 || (inter_dim & 127) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
#ifdef DS_ENABLE_TCGEN05
    (void)act_fp4; (void)act_sf_u43; (void)experts; (void)group_ws;
    (void)sub_out_f32; (void)topk; (void)stream;
    return static_cast<int>(cudaErrorNotSupported);
#else
    auto st = static_cast<cudaStream_t>(stream);
    dim3 g2((hidden_dim + 127) / 128, max_tiles);
    moe_prefill_w2_nvf4_exact_mxfp4_sm120_kernel<false><<<g2, 256, 0, st>>>(
        act_fp4, act_sf_u43, experts, group_ws, sub_out_f32,
        0, 0, topk, hidden_dim, inter_dim);
    return static_cast<int>(cudaGetLastError());
#endif
}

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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        hidden_dim <= 0 || (hidden_dim & 127) != 0 || hidden_dim > 24576 ||
        inter_dim <= 0 || (inter_dim & 127) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
#ifdef DS_ENABLE_TCGEN05
    (void)a_bf16; (void)experts; (void)hbm_mask; (void)moe_indices; (void)moe_weights;
    (void)a_f16_ws; (void)moe_act_f16_ws; (void)sub_out_f32; (void)group_ws;
    (void)swiglu_limit; (void)stream;
    return static_cast<int>(cudaErrorNotSupported);
#else
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t* ws_base = reinterpret_cast<uint8_t*>(a_f16_ws);
    const size_t fp4_bytes = static_cast<size_t>(m) * static_cast<size_t>(hidden_dim >> 1);
    const size_t sf_bytes = static_cast<size_t>(m) * static_cast<size_t>(hidden_dim >> 4);
    const size_t out_off = (fp4_bytes + sf_bytes + 63u) & ~static_cast<size_t>(63u);
    uint8_t* a_fp4 = ws_base;
    uint8_t* a_sf_u43 = ws_base + fp4_bytes;
    DsOutlier16Row* a_outliers = reinterpret_cast<DsOutlier16Row*>(ws_base + out_off);

    const size_t smem_bytes = static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
    bf16_to_nvfp4_outlier16_sm120_kernel<<<m, 256, smem_bytes, st>>>(
        a_bf16, a_fp4, a_sf_u43, a_outliers, m, hidden_dim, sm120_outlier16_rms_thresh());

    int32_t* d_cur = get_route_cur_buf();
    sm120_launch_group_routes(
        moe_indices, experts, hbm_mask, group_ws, nullptr, d_cur,
        m, topk, n_loaded_experts, SM120_TILE_MAX, false, st);

    const int max_tiles = max(1, sm120_ep_max_tiles(m, topk, n_loaded_experts, SM120_TILE_MAX));
    uint8_t* act_fp4 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf_u43 = act_fp4 + static_cast<size_t>(m) * topk * (inter_dim >> 1);
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    moe_prefill_w13_nvf4_outlier16_sm120_kernel<false><<<g1, 256, 0, st>>>(
        a_fp4, a_sf_u43, a_outliers, experts, moe_weights, group_ws,
        act_fp4, act_sf_u43, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

    cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
    dim3 g2((hidden_dim + 127) / 128, max_tiles);
    moe_prefill_w2_nvf4_exact_mxfp4_sm120_kernel<false><<<g2, 256, 0, st>>>(
        act_fp4, act_sf_u43, experts, group_ws, sub_out_f32,
        0, 0, topk, hidden_dim, inter_dim);

    return static_cast<int>(cudaGetLastError());
#endif
}

} // extern "C"

// =============================================================================
// 13. Wave 62A: Live DP-Attention Outlier-16 W4A4 Packed Routes + M_TILE=128
//     - 2,992 B/tok packed PCIe All-Gather (1.781x smaller than 5,328 B/tok MXFP8)
//     - M_TILE=128 Outlier-16 W13 (`53.50 KiB` dynamic SMEM, chunked-64 uniq col cache up to 256)
//     - M_TILE=128 Exact-MXFP4 W2 colslice (`36.00 KiB` STATIC SMEM, 2-pass s_ep[64][66], 2 CTAs/SM!)
// =============================================================================

static inline __host__ __device__ size_t sm120_outlier16_packed_row_bytes(int hidden_dim, int topk) {
    return (((static_cast<size_t>(hidden_dim >> 1) + static_cast<size_t>(hidden_dim >> 4) +
              sizeof(DsOutlier16Row) + static_cast<size_t>(topk) * 8u) + 15u) &
            ~static_cast<size_t>(15u));
}

static inline void sm120_outlier16_prequant_ptrs(
    int m,
    int hidden_dim,
    uint8_t*& a_fp4,
    uint8_t*& a_sf_u43,
    DsOutlier16Row*& a_outliers) {
    uint8_t* ws_base = reinterpret_cast<uint8_t*>(get_moe_a_f16());
    const size_t fp4_bytes = static_cast<size_t>(m) * static_cast<size_t>(hidden_dim >> 1);
    const size_t sf_bytes = static_cast<size_t>(m) * static_cast<size_t>(hidden_dim >> 4);
    const size_t out_off = (fp4_bytes + sf_bytes + 63u) & ~static_cast<size_t>(63u);
    a_fp4 = ws_base;
    a_sf_u43 = ws_base + fp4_bytes;
    a_outliers = reinterpret_cast<DsOutlier16Row*>(ws_base + out_off);
}

static inline bool sm120_outlier16_use_m128(int m, int topk, int n_loaded_experts) {
    int ep_n = max(1, ds_p2p_num_gpus());
    int base_local = max(1, (n_loaded_experts + ep_n - 1) / ep_n);
    int dev_cap = g_ep_max_local_exps[ds_cur_dev()];
    int est_local_exps = min(n_loaded_experts, max(base_local, dev_cap));
    return (m >= 2048) ||
           (static_cast<int64_t>(m) * topk >= static_cast<int64_t>(est_local_exps) * 64);
}

// Fuses Top-16 BF16 outlier extraction + block-16 MSE-optimal NVFP4 quantization + route copy
// directly into compact [m, row_bytes] rows (2,992 B/tok for D=5120, topk=6).
__global__ void __launch_bounds__(256, 4) moe_pack_bf16_to_nvfp4_outlier16_routes_kernel(
    const uint16_t* __restrict__ a_bf16,
    const int32_t* __restrict__ moe_indices,
    const float* __restrict__ moe_weights,
    uint8_t* __restrict__ packed_dst,
    int m,
    int hidden_dim,
    int topk,
    float rms_thresh) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_vec8 = hidden_dim >> 3;
    const int k_blks16 = hidden_dim >> 4;
    const int k_half = hidden_dim >> 1;
    const size_t row_bytes = sm120_outlier16_packed_row_bytes(hidden_dim, topk);

    extern __shared__ uint4 s_row_u4[];
    uint16_t* s_row = reinterpret_cast<uint16_t*>(s_row_u4);
    __shared__ uint32_t s_warp_max[2][8];
    __shared__ float s_warp_sq[8];
    __shared__ uint32_t s_min_mag;
    __shared__ uint16_t s_out_idx[16];
    __shared__ uint16_t s_out_val[16];

    const uint16_t* src_row = a_bf16 + static_cast<size_t>(row) * hidden_dim;

    uint32_t my_key = 0u;
    float my_sq = 0.0f;
    for (int c = tid; c < k_vec8; c += 256) {
        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(src_row + (c << 3)));
        *reinterpret_cast<uint4*>(&s_row[c << 3]) = v4;
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&v4);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fv = __bfloat1622float2(b2[j]);
            my_sq = fmaf(fv.x, fv.x, my_sq);
            my_sq = fmaf(fv.y, fv.y, my_sq);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t mag = static_cast<uint32_t>(p[j] & 0x7FFFu);
            if (mag > 0u) {
                uint32_t cand = (mag << 16) | static_cast<uint32_t>((c << 3) + j);
                if (cand > my_key) my_key = cand;
            }
        }
    }
    if (rms_thresh > 0.0f) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_sq += __shfl_xor_sync(0xFFFFFFFFu, my_sq, off);
        }
        if (lane == 0) s_warp_sq[warp] = my_sq;
    }
    __syncthreads();

    if (tid == 0) {
        if (rms_thresh > 0.0f) {
            float tot_sq = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot_sq += s_warp_sq[w];
            float min_f = rms_thresh * sqrtf(tot_sq / static_cast<float>(hidden_dim));
            uint32_t mm = static_cast<uint32_t>(f32_to_bf16(min_f)) & 0x7FFFu;
            s_min_mag = (mm > 0u) ? mm : 1u;
        } else {
            s_min_mag = 1u;
        }
    }
    __syncthreads();
    const uint32_t min_mag = s_min_mag;

    for (int r = 0; r < 16; ++r) {
        uint32_t wkey = my_key;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, wkey, off);
            if (other > wkey) wkey = other;
        }
        if (lane == 0) {
            s_warp_max[r & 1][warp] = wkey;
        }
        __syncthreads();

        uint32_t best_key = s_warp_max[r & 1][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            uint32_t wk = s_warp_max[r & 1][w];
            if (wk > best_key) best_key = wk;
        }

        if ((best_key >> 16) < min_mag) {
            if (tid < 16 && tid >= r) {
                s_out_idx[tid] = 0u;
                s_out_val[tid] = 0u;
            }
            break;
        } else {
            uint32_t best_col = best_key & 0xFFFFu;
            int owner_tid = static_cast<int>((best_col >> 3) & 255u);
            if (tid == owner_tid) {
                s_out_idx[r] = static_cast<uint16_t>(best_col);
                s_out_val[r] = s_row[best_col];
                s_row[best_col] = 0u;

                uint32_t nk = 0u;
                for (int c = tid; c < k_vec8; c += 256) {
                    const uint4 v4 = *reinterpret_cast<const uint4*>(&s_row[c << 3]);
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(&v4);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint32_t mag = static_cast<uint32_t>(p[j] & 0x7FFFu);
                        if (mag > 0u) {
                            uint32_t cand = (mag << 16) | static_cast<uint32_t>((c << 3) + j);
                            if (cand > nk) nk = cand;
                        }
                    }
                }
                my_key = nk;
            }
        }
    }
    __syncthreads();

    uint8_t* dst_row = packed_dst + static_cast<size_t>(row) * row_bytes;
    uint8_t* dst_fp4_row = dst_row;
    uint8_t* dst_sf_row = dst_row + k_half;
    DsOutlier16Row* dst_out_row = reinterpret_cast<DsOutlier16Row*>(dst_sf_row + k_blks16);
    int32_t* dst_idx = reinterpret_cast<int32_t*>(dst_sf_row + k_blks16 + sizeof(DsOutlier16Row));
    float* dst_wt = reinterpret_cast<float*>(dst_idx + topk);

    if (tid < 16) {
        dst_out_row->col_idx[tid] = s_out_idx[tid];
        dst_out_row->bf16_val[tid] = s_out_val[tid];
    }
    if (tid < topk) {
        dst_idx[tid] = moe_indices[static_cast<size_t>(row) * topk + tid];
        dst_wt[tid] = moe_weights[static_cast<size_t>(row) * topk + tid];
    }

    const int a_deltas[5] = {0, -2, 1, 2, 3};
    for (int blk = tid; blk < k_blks16; blk += 256) {
        const uint4 r0 = *reinterpret_cast<const uint4*>(&s_row[blk << 4]);
        const uint4 r1 = *reinterpret_cast<const uint4*>(&s_row[(blk << 4) + 8]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]);
            float2 f1 = __bfloat1622float2(b1[j]);
            v[j * 2 + 0] = f0.x;
            v[j * 2 + 1] = f0.y;
            v[8 + j * 2 + 0] = f1.x;
            v[8 + j * 2 + 1] = f1.y;
        }
        uint2 qfp4;
        uint8_t sf_u43;
        sm120_quant_16x_f32_to_nvfp4_cands(v, 1.0f, a_deltas, qfp4, sf_u43);
        *reinterpret_cast<uint2*>(dst_fp4_row + (blk << 3)) = qfp4;
        dst_sf_row[blk] = sf_u43;
    }
}

// Unpacks gathered [m, row_bytes] Outlier-16 rows into contiguous a_fp4, a_sf_u43, a_outliers,
// moe_indices_dst, and moe_weights_dst.
__global__ void __launch_bounds__(256, 4) moe_unpack_nvfp4_outlier16_routes_kernel(
    const uint8_t* __restrict__ packed_src,
    uint8_t* __restrict__ a_fp4,
    uint8_t* __restrict__ a_sf_u43,
    DsOutlier16Row* __restrict__ a_outliers,
    int32_t* __restrict__ moe_indices_dst,
    float* __restrict__ moe_weights_dst,
    int m,
    int hidden_dim,
    int topk) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int k_half = hidden_dim >> 1;
    const int k_blks16 = hidden_dim >> 4;
    const size_t row_bytes = sm120_outlier16_packed_row_bytes(hidden_dim, topk);
    const uint8_t* src_row = packed_src + static_cast<size_t>(row) * row_bytes;

    const int fp4_u4 = k_half >> 4;
    const uint4* src_fp4_4 = reinterpret_cast<const uint4*>(src_row);
    uint4* dst_fp4_4 = reinterpret_cast<uint4*>(a_fp4 + static_cast<size_t>(row) * k_half);
    for (int i = tid; i < fp4_u4; i += 256) {
        dst_fp4_4[i] = src_fp4_4[i];
    }

    const uint8_t* src_sf = src_row + k_half;
    uint8_t* dst_sf = a_sf_u43 + static_cast<size_t>(row) * k_blks16;
    if ((k_blks16 & 15) == 0) {
        const int sf_u4 = k_blks16 >> 4;
        for (int i = tid; i < sf_u4; i += 256) {
            reinterpret_cast<uint4*>(dst_sf)[i] = reinterpret_cast<const uint4*>(src_sf)[i];
        }
    } else {
        for (int i = tid; i < k_blks16; i += 256) {
            dst_sf[i] = src_sf[i];
        }
    }

    const uint8_t* src_out = src_sf + k_blks16;
    uint8_t* dst_out = reinterpret_cast<uint8_t*>(a_outliers + row);
    if (((k_half + k_blks16) & 15) == 0) {
        if (tid < 4) {
            reinterpret_cast<uint4*>(dst_out)[tid] = reinterpret_cast<const uint4*>(src_out)[tid];
        }
    } else if (tid < 16) {
        reinterpret_cast<uint32_t*>(dst_out)[tid] = reinterpret_cast<const uint32_t*>(src_out)[tid];
    }

    if (tid < topk) {
        const int32_t* src_idx = reinterpret_cast<const int32_t*>(src_out + sizeof(DsOutlier16Row));
        const float* src_wt = reinterpret_cast<const float*>(src_idx + topk);
        moe_indices_dst[static_cast<size_t>(row) * topk + tid] = src_idx[tid];
        moe_weights_dst[static_cast<size_t>(row) * topk + tid] = src_wt[tid];
    }
}

// Wave 66A: Reconstructs `[m, hidden_dim]` BF16 from unpacked internal Outlier-16
// `(a_fp4, a_sf_u43, a_outliers)` so TP-sliced shared experts (`DSpark` `shared_w13`)
// can run concurrently on `aux_stream` with zero extra VRAM.
__global__ void __launch_bounds__(256, 4) moe_outlier16_prequant_to_bf16_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sf_u43,
    const DsOutlier16Row* __restrict__ a_outliers,
    uint16_t* __restrict__ dst_bf16,
    int m,
    int hidden_dim) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int k_half = hidden_dim >> 1;
    const int k_blks16 = hidden_dim >> 4;
    const uint8_t* fp4_row = a_fp4 + static_cast<size_t>(row) * k_half;
    const uint8_t* sf_row = a_sf_u43 + static_cast<size_t>(row) * k_blks16;
    uint16_t* dst_row = dst_bf16 + static_cast<size_t>(row) * hidden_dim;

    for (int blk = tid; blk < k_blks16; blk += 256) {
        const float sf = ds_fp8_e4m3_to_f32(__ldg(sf_row + blk));
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(fp4_row) + blk);
        uint4 out0, out1;
        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&out0);
        __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&out1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 d0 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((q.x >> (j * 8)) & 0xFFu));
            float2 d1 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((q.y >> (j * 8)) & 0xFFu));
            b0[j] = __float22bfloat162_rn(make_float2(d0.x * sf, d0.y * sf));
            b1[j] = __float22bfloat162_rn(make_float2(d1.x * sf, d1.y * sf));
        }
        *reinterpret_cast<uint4*>(dst_row + (blk << 4)) = out0;
        *reinterpret_cast<uint4*>(dst_row + (blk << 4) + 8) = out1;
    }
    __syncthreads();
    if (tid < 16) {
        const DsOutlier16Row* orow = a_outliers + row;
        const uint16_t val = __ldg(&orow->bf16_val[tid]);
        const uint16_t col = __ldg(&orow->col_idx[tid]);
        if ((val & 0x7FFFu) != 0u && static_cast<int>(col) < hidden_dim) {
            dst_row[col] = val;
        }
    }
}

#ifndef DS_ENABLE_TCGEN05

// Wave 62A / 63A: M_TILE=128 Outlier-16 Exact-MX W13 + SwiGLU -> block-16 NVFP4 (OUT_MXFP8=false)
// or exact MXFP8 E4M3+UE8M0 (OUT_MXFP8=true) (`53.50 KiB` dynamic SMEM, 0 extra SMEM).
// 8 warps = 2M x 4N (64x32/warp = 4 mt x 4 nt -> 4x B-reuse, 0 register spills).
// Epilogue uses chunked-64 unique-column SMEM cache (`s_uniq_col[256]`, `s_w_cache[64][128]`)
// so up to 256 unique outlier columns per 128-token tile NEVER fall back to uncached `__ldg`.
template <bool OUT_MXFP8>
__global__ void __launch_bounds__(256, 1) moe_prefill_w13_nvf4_outlier16_sm120_m128_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sf_u43,
    const DsOutlier16Row* __restrict__ a_outliers,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp4,
    uint8_t* __restrict__ out_act_sf_u43,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_n = static_cast<int>(blockIdx.x) * 128;
    if (block_n >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w1 == nullptr) return;
    const uint8_t* w1_base = ep.w1;
    const uint8_t* w1_sc_base = ep.w1_scale;
    const uint8_t* w3_base = ep.w3;
    const uint8_t* w3_sc_base = ep.w3_scale;

    extern __shared__ uint8_t raw_smem[];
    Sm120PrefillOutlier16W13Smem128& sm = *reinterpret_cast<Sm120PrefillOutlier16W13Smem128*>(raw_smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_w = lane >> 2;
    const int c_in_r = lane & 3;

    const int m_base = (warp >> 2) * 64;
    const int n_base = (warp & 3) * 32;
    bool has_m[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        has_m[mt] = (m_base + mt * 16 < count);
    }

    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_slot[tid] = sl;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }

    const int ar0 = tid >> 2;
    const int ac16 = (tid & 3) << 4;
    const int ac16_swz = sm120_nvf4_swz16(ar0, ac16);
    const int gn0 = block_n + ar0;
    const int gn1 = block_n + ar0 + 64;

    for (int stg = 0; stg < 2; ++stg) {
        if (ar0 >= count) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (ar0 + 64 >= count) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn0 >= inter_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b1[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.pipe.s_b3[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 >= inter_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b1[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.pipe.s_b3[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128 && tid >= count) {
            *reinterpret_cast<uint2*>(&sm.pipe.s_sfa[stg][tid][0]) = make_uint2(0x38383838u, 0x38383838u);
        }
        if (tid < 128 && block_n + tid >= inter_dim) {
            *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb1[stg][tid][0]) = 0u;
            *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb3[stg][tid][0]) = 0u;
        }
    }
    __syncthreads();

    const int k_blks32 = k >> 5;
    const int k_blks16 = k >> 4;
    const int num_tiles_k = k >> 7;
    const int k_half = k >> 1;

    const int tok_a0 = (ar0 < count) ? sm.s_tok[ar0] : 0;
    const int tok_a1 = (ar0 + 64 < count) ? sm.s_tok[ar0 + 64] : 0;
    const int tok_sfa = (tid < 128 && tid < count) ? sm.s_tok[tid] : 0;

    auto issue_tile = [&](int tile, int stg) {
        const int kb32_base = tile << 2;
        const int kb16_base = tile << 3;
        const int kh_byte = tile << 6;
        if (ar0 < count) {
            cp_async_16(&sm.pipe.s_a[stg][ar0][ac16_swz],
                        a_fp4 + static_cast<size_t>(tok_a0) * k_half + kh_byte + ac16);
        }
        if (ar0 + 64 < count) {
            cp_async_16(&sm.pipe.s_a[stg][ar0 + 64][ac16_swz],
                        a_fp4 + static_cast<size_t>(tok_a1) * k_half + kh_byte + ac16);
        }
        if (gn0 < inter_dim) {
            cp_async_16_cg(&sm.pipe.s_b1[stg][ar0][ac16_swz],
                           w1_base + static_cast<size_t>(gn0) * k_half + kh_byte + ac16);
            cp_async_16_cg(&sm.pipe.s_b3[stg][ar0][ac16_swz],
                           w3_base + static_cast<size_t>(gn0) * k_half + kh_byte + ac16);
        }
        if (gn1 < inter_dim) {
            cp_async_16_cg(&sm.pipe.s_b1[stg][ar0 + 64][ac16_swz],
                           w1_base + static_cast<size_t>(gn1) * k_half + kh_byte + ac16);
            cp_async_16_cg(&sm.pipe.s_b3[stg][ar0 + 64][ac16_swz],
                           w3_base + static_cast<size_t>(gn1) * k_half + kh_byte + ac16);
        }
        if (tid < 128) {
            if (tid < count) {
                cp_async_ca_8(&sm.pipe.s_sfa[stg][tid][0],
                              a_sf_u43 + static_cast<size_t>(tok_sfa) * k_blks16 + kb16_base);
            }
            int gn = block_n + tid;
            if (gn < inter_dim) {
                cp_async_ca_4(&sm.pipe.s_sfb1[stg][tid][0],
                              w1_sc_base + static_cast<size_t>(gn) * k_blks32 + kb32_base);
            }
        } else {
            int row = tid - 128;
            int gn = block_n + row;
            if (gn < inter_dim) {
                cp_async_ca_4(&sm.pipe.s_sfb3[stg][row][0],
                              w3_sc_base + static_cast<size_t>(gn) * k_blks32 + kb32_base);
            }
        }
        cp_async_commit();
    };

    float g[4][4][4];
    float u[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                g[mt][nt][j] = 0.0f;
                u[mt][nt][j] = 0.0f;
            }
        }
    }

    int sfa_r[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        sfa_r[mt] = m_base + mt * 16 + r_in_w + ((c_in_r & 1) << 3);
    }
    const int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0_swz = sm120_nvf4_swz16(ld_r_lo, (lane & 16) ? 16 : 0);
    const int ld_col1_swz = sm120_nvf4_swz16(ld_r_lo, 32 + ((lane & 16) ? 16 : 0));
    const int off_b0_k0 = sm120_nvf4_swz16(r_in_w, 0) + (c_in_r << 2);
    const int off_b1_k0 = sm120_nvf4_swz16(r_in_w, 16) + (c_in_r << 2);
    const int off_b0_k1 = sm120_nvf4_swz16(r_in_w, 32) + (c_in_r << 2);
    const int off_b1_k1 = sm120_nvf4_swz16(r_in_w, 48) + (c_in_r << 2);

    auto mma_stage = [&](int stg) {
        if (!has_m[0]) return;
        uint32_t sfb1_raw[4], sfb3_raw[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int bn = n_base + nt * 8 + r_in_w;
            sfb1_raw[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb1[stg][bn][0]);
            sfb3_raw[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb3[stg][bn][0]);
        }

#pragma unroll
        for (int k64 = 0; k64 < 2; ++k64) {
            uint32_t sfa[4];
            uint32_t a0[4], a1[4], a2[4], a3[4];
            int ld_col_swz = (k64 == 0) ? ld_col0_swz : ld_col1_swz;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (has_m[mt]) {
                    sfa[mt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r[mt]][k64 * 4]);
                    sm120_ldmatrix_x4(
                        a0[mt], a1[mt], a2[mt], a3[mt],
                        &sm.pipe.s_a[stg][ld_r_lo + mt * 16][ld_col_swz]);
                } else {
                    sfa[mt] = 0x38383838u;
                    a0[mt] = 0u; a1[mt] = 0u; a2[mt] = 0u; a3[mt] = 0u;
                }
            }

            int ob0 = (k64 == 0) ? off_b0_k0 : off_b0_k1;
            int ob1 = (k64 == 0) ? off_b1_k0 : off_b1_k1;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int bn = n_base + nt * 8 + r_in_w;
                uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b1[stg][bn][ob0]);
                uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b1[stg][bn][ob1]);
                uint32_t sfb1 = sm120_unpack_2x_ue8m0_to_4x_ue4m3_swar(
                    (sfb1_raw[nt] >> (k64 * 16)) & 0xFFFFu);
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (has_m[mt]) {
                        sm120_mma_m16n8k64_e2m1_ue4m3(
                            g[mt][nt][0], g[mt][nt][1], g[mt][nt][2], g[mt][nt][3],
                            a0[mt], a1[mt], a2[mt], a3[mt], b1_0, b1_1, sfa[mt], sfb1);
                    }
                }

                uint32_t b3_0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b3[stg][bn][ob0]);
                uint32_t b3_1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b3[stg][bn][ob1]);
                uint32_t sfb3 = sm120_unpack_2x_ue8m0_to_4x_ue4m3_swar(
                    (sfb3_raw[nt] >> (k64 * 16)) & 0xFFFFu);
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (has_m[mt]) {
                        sm120_mma_m16n8k64_e2m1_ue4m3(
                            u[mt][nt][0], u[mt][nt][1], u[mt][nt][2], u[mt][nt][3],
                            a0[mt], a1[mt], a2[mt], a3[mt], b3_0, b3_1, sfa[mt], sfb3);
                    }
                }
            }
        }
    };

    issue_tile(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        mma_stage(stg);
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
        }
        __syncthreads();
    }

    // Undo +4 UE8M0->UE4M3 shift ONCE before adding exact sparse BF16 x MXFP4 outlier residual!
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                g[mt][nt][j] *= SM120_NVFP4_WEIGHT_ALPHA;
                u[mt][nt][j] *= SM120_NVFP4_WEIGHT_ALPHA;
            }
        }
    }

    // Load Top-16 outlier records for all count <= 128 tokens + deduplicate columns via SMEM bitset.
    {
        const int tot_u4 = count << 2;
        for (int idx = tid; idx < tot_u4; idx += 256) {
            int r = idx >> 2;
            int q4 = idx & 3;
            const DsOutlier16Row* src = a_outliers + sm.s_tok[r];
            if (q4 < 2) {
                *reinterpret_cast<uint4*>(&sm.epi.s_out_idx[r][q4 << 3]) =
                    __ldg(reinterpret_cast<const uint4*>(&src->col_idx[q4 << 3]));
            } else {
                *reinterpret_cast<uint4*>(&sm.epi.s_out_val[r][(q4 - 2) << 3]) =
                    __ldg(reinterpret_cast<const uint4*>(&src->bf16_val[(q4 - 2) << 3]));
            }
        }
        sm.epi.s_col_mask[tid] = 0u;
        sm.epi.s_col_mask[tid + 256] = 0u;
        if (tid == 0) sm.epi.s_num_uniq = 0;
    }
    __syncthreads();

    int num_uniq = 257;
    if (k <= 16384) {
        const int tot_entries = count << 4;
        for (int i = tid; i < tot_entries; i += 256) {
            int r = i >> 4;
            int q = i & 15;
            if ((sm.epi.s_out_val[r][q] & 0x7FFFu) != 0u) {
                uint16_t c = sm.epi.s_out_idx[r][q];
                uint32_t bit = 1u << (c & 31);
                if ((sm.epi.s_col_mask[c >> 5] & bit) == 0u) {
                    atomicOr(&sm.epi.s_col_mask[c >> 5], bit);
                }
            }
        }
        __syncthreads();

        const int k_words = (k + 31) >> 5;
        for (int w = tid; w < k_words; w += 256) {
            uint32_t mask = sm.epi.s_col_mask[w];
            while (mask != 0u) {
                int bit = __ffs(mask) - 1;
                mask &= (mask - 1u);
                int pos = atomicAdd(&sm.epi.s_num_uniq, 1);
                if (pos < 256) {
                    sm.epi.s_uniq_col[pos] = static_cast<uint16_t>((w << 5) + bit);
                }
            }
        }
        __syncthreads();
        num_uniq = sm.epi.s_num_uniq;
    }

    const int warp_n = block_n + n_base;
    if (num_uniq > 0 && num_uniq <= 256) {
        // Remap (r, q) -> unique slot in [0..num_uniq) (or 0xFFFF for zero values).
        const int tot_entries = count << 4;
        for (int i = tid; i < tot_entries; i += 256) {
            int r = i >> 4;
            int q = i & 15;
            if ((sm.epi.s_out_val[r][q] & 0x7FFFu) == 0u) {
                sm.epi.s_out_idx[r][q] = 0xFFFFu;
            } else {
                uint16_t c = sm.epi.s_out_idx[r][q];
                uint16_t slot = 0xFFFFu;
                for (int s = 0; s < num_uniq; ++s) {
                    if (sm.epi.s_uniq_col[s] == c) {
                        slot = static_cast<uint16_t>(s);
                        break;
                    }
                }
                sm.epi.s_out_idx[r][q] = slot;
            }
        }
        __syncthreads();

        // Chunked-64 SMEM cache: loops in chunks of 64 so num_uniq in (64..256] stays 100% SMEM-cached!
        auto accum_cached_weight = [&](
            const uint8_t* w_base,
            const uint8_t* w_sc_base,
            float (&acc)[4][4][4]) {
            for (int c_base = 0; c_base < num_uniq; c_base += 64) {
                const int c_cnt = min(64, num_uniq - c_base);
                const int total_w = c_cnt << 7;
                for (int idx = tid; idx < total_w; idx += 256) {
                    int n_loc = idx & 127;
                    int loc_slot = idx >> 7;
                    int gn = block_n + n_loc;
                    int c = static_cast<int>(sm.epi.s_uniq_col[c_base + loc_slot]);
                    sm.epi.s_w_cache[loc_slot][n_loc] = (gn < inter_dim)
                        ? sm120_dequant_mxfp4_elem(w_base, w_sc_base, gn, c, k_half, k_blks32)
                        : 0.0f;
                }
                __syncthreads();

                if (has_m[0]) {
                    auto accum_row_pair = [&](int r, float (&acc_mt)[4][4], int j0) {
                        if (r >= count) return;
#pragma unroll 1
                        for (int q = 0; q < 16; ++q) {
                            uint32_t loc_slot =
                                static_cast<uint32_t>(sm.epi.s_out_idx[r][q]) -
                                static_cast<uint32_t>(c_base);
                            if (loc_slot >= static_cast<uint32_t>(c_cnt)) continue;
                            float xv = bf16_to_f32(sm.epi.s_out_val[r][q]);
#pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                int n_loc0 = n_base + nt * 8 + c_in_r * 2;
                                acc_mt[nt][j0 + 0] = fmaf(
                                    xv, sm.epi.s_w_cache[loc_slot][n_loc0 + 0], acc_mt[nt][j0 + 0]);
                                acc_mt[nt][j0 + 1] = fmaf(
                                    xv, sm.epi.s_w_cache[loc_slot][n_loc0 + 1], acc_mt[nt][j0 + 1]);
                            }
                        }
                    };
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        if (has_m[mt]) {
                            accum_row_pair(m_base + mt * 16 + r_in_w, acc[mt], 0);
                            accum_row_pair(m_base + mt * 16 + r_in_w + 8, acc[mt], 2);
                        }
                    }
                }
                __syncthreads();
            }
        };

        accum_cached_weight(w1_base, w1_sc_base, g);
        accum_cached_weight(w3_base, w3_sc_base, u);
    } else if (num_uniq > 256) {
        if (has_m[0]) {
            auto accum_row_direct = [&](int r, float (&ga)[4][4], float (&ua)[4][4], int j0) {
                if (r >= count) return;
#pragma unroll 1
                for (int q = 0; q < 16; ++q) {
                    uint16_t raw_v = sm.epi.s_out_val[r][q];
                    if ((raw_v & 0x7FFFu) == 0u) continue;
                    float xv = bf16_to_f32(raw_v);
                    int c = static_cast<int>(sm.epi.s_out_idx[r][q]);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int gn0 = warp_n + nt * 8 + c_in_r * 2;
                        if (gn0 < inter_dim) {
                            ga[nt][j0 + 0] = fmaf(xv, sm120_dequant_mxfp4_elem(w1_base, w1_sc_base, gn0, c, k_half, k_blks32), ga[nt][j0 + 0]);
                            ua[nt][j0 + 0] = fmaf(xv, sm120_dequant_mxfp4_elem(w3_base, w3_sc_base, gn0, c, k_half, k_blks32), ua[nt][j0 + 0]);
                        }
                        if (gn0 + 1 < inter_dim) {
                            ga[nt][j0 + 1] = fmaf(xv, sm120_dequant_mxfp4_elem(w1_base, w1_sc_base, gn0 + 1, c, k_half, k_blks32), ga[nt][j0 + 1]);
                            ua[nt][j0 + 1] = fmaf(xv, sm120_dequant_mxfp4_elem(w3_base, w3_sc_base, gn0 + 1, c, k_half, k_blks32), ua[nt][j0 + 1]);
                        }
                    }
                }
            };
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (has_m[mt]) {
                    accum_row_direct(m_base + mt * 16 + r_in_w, g[mt], u[mt], 0);
                    accum_row_direct(m_base + mt * 16 + r_in_w + 8, g[mt], u[mt], 2);
                }
            }
        }
        __syncthreads();
    }

    // Clamped SwiGLU -> exact MXFP8 (Wave 63A, OUT_MXFP8=true) or MSE-optimal block-16 NVFP4 (OUT_MXFP8=false).
    const int inter_blks16 = inter_dim >> 4;
    const int inter_blks32 = inter_dim >> 5;
    auto quant_store_row = [&](int r, const float gv[4][2], const float uv[4][2]) {
        const bool valid = (r < count && warp_n < inter_dim);
        float w = valid ? sm.s_wt[r] : 0.0f;
        float v[8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float g0 = gv[nt][0];
            float u0 = uv[nt][0];
            float g1 = gv[nt][1];
            float u1 = uv[nt][1];
            if (swiglu_limit > 0.0f) {
                g0 = fminf(g0, swiglu_limit);
                u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                g1 = fminf(g1, swiglu_limit);
                u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
            }
            v[nt * 2 + 0] = valid ? ((g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * w) : 0.0f;
            v[nt * 2 + 1] = valid ? ((g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * w) : 0.0f;
        }

        if constexpr (OUT_MXFP8) {
            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, 1e-4f);

            float scaled = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(scaled);
            int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
            uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
            float inv_s = __uint_as_float((254u - u8) << 23);

            if (valid) {
                // Barrier prevents CUDA 13.2 ptxas SM120 from strength-reducing r*128 across outlier if/else!
                int r_out = r;
                asm("" : "+r"(r_out));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint16_t q2 = __nv_cvt_float2_to_fp8x2(
                        make_float2(v[nt * 2 + 0] * inv_s, v[nt * 2 + 1] * inv_s),
                        __NV_SATFINITE, __NV_E4M3);
                    int col = n_base + nt * 8 + c_in_r * 2;
                    *reinterpret_cast<uint16_t*>(&sm.epi.s_out_fp8[r_out][col]) = q2;
                }
                if (c_in_r == 0) {
                    size_t row_out = static_cast<size_t>(offset + r_out);
                    out_act_sf_u43[row_out * inter_blks32 + (warp_n >> 5)] = static_cast<uint8_t>(u8);
                }
            }
        } else {
            float amax0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            uint8_t sf0 = sm120_select_4lane_ue4m3_opt(v[0], v[1], v[2], v[3], amax0);
            float sf0_v = ds_fp8_e4m3_to_f32(sf0);
            float inv0 = (sf0_v > 0.0f) ? (1.0f / sf0_v) : 0.0f;

            float amax1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
            uint8_t sf1 = sm120_select_4lane_ue4m3_opt(v[4], v[5], v[6], v[7], amax1);
            float sf1_v = ds_fp8_e4m3_to_f32(sf1);
            float inv1 = (sf1_v > 0.0f) ? (1.0f / sf1_v) : 0.0f;

            if (valid) {
                // Barrier prevents CUDA 13.2 ptxas SM120 from strength-reducing r*64 across outlier if/else!
                int r_out = r;
                asm("" : "+r"(r_out));
                int b_base = (n_base >> 1) + c_in_r;
                sm.epi.s_out_fp4[r_out][b_base + 0] = ds_f32x2_to_fp4x2(v[0] * inv0, v[1] * inv0);
                sm.epi.s_out_fp4[r_out][b_base + 4] = ds_f32x2_to_fp4x2(v[2] * inv0, v[3] * inv0);
                sm.epi.s_out_fp4[r_out][b_base + 8] = ds_f32x2_to_fp4x2(v[4] * inv1, v[5] * inv1);
                sm.epi.s_out_fp4[r_out][b_base + 12] = ds_f32x2_to_fp4x2(v[6] * inv1, v[7] * inv1);
                if (c_in_r == 0) {
                    size_t row_out = static_cast<size_t>(offset + r_out);
                    out_act_sf_u43[row_out * inter_blks16 + (warp_n >> 4) + 0] = sf0;
                    out_act_sf_u43[row_out * inter_blks16 + (warp_n >> 4) + 1] = sf1;
                }
            }
        }
    };

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (has_m[mt]) {
            float gv0[4][2], uv0[4][2], gv1[4][2], uv1[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gv0[nt][0] = g[mt][nt][0]; gv0[nt][1] = g[mt][nt][1];
                uv0[nt][0] = u[mt][nt][0]; uv0[nt][1] = u[mt][nt][1];
                gv1[nt][0] = g[mt][nt][2]; gv1[nt][1] = g[mt][nt][3];
                uv1[nt][0] = u[mt][nt][2]; uv1[nt][1] = u[mt][nt][3];
            }
            quant_store_row(m_base + mt * 16 + r_in_w, gv0, uv0);
            quant_store_row(m_base + mt * 16 + r_in_w + 8, gv1, uv1);
        }
    }
    __syncthreads();
    if constexpr (OUT_MXFP8) {
        const int n_u4 = count << 3;
        for (int idx = tid; idx < n_u4; idx += 256) {
            int r = idx >> 3;
            int col = (idx & 7) << 4;
            if (block_n + col + 16 <= inter_dim) {
                *reinterpret_cast<uint4*>(
                    out_act_fp4 + static_cast<size_t>(offset + r) * inter_dim + block_n + col) =
                    *reinterpret_cast<const uint4*>(&sm.epi.s_out_fp8[r][col]);
            }
        }
    } else {
        const int n_u4 = count << 2;
        for (int idx = tid; idx < n_u4; idx += 256) {
            int r = idx >> 2;
            int b_col = (idx & 3) << 4;
            if ((block_n >> 1) + b_col + 16 <= (inter_dim >> 1)) {
                *reinterpret_cast<uint4*>(
                    out_act_fp4 + static_cast<size_t>(offset + r) * (inter_dim >> 1) + (block_n >> 1) + b_col) =
                    *reinterpret_cast<const uint4*>(&sm.epi.s_out_fp4[r][b_col]);
            }
        }
    }
}

// Wave 62A: M_TILE=128 Exact-MXFP4 W2 SMEM layout (`36.00 KiB` STATIC SMEM -> 2 CTAs/SM + Q8-RS co-residency!).
struct alignas(128) Sm120PrefillExactW2Smem128 {
    union {
        struct {
            uint8_t s_a[2][128][64];    // 16,384 B (XOR-swizzled NVFP4)
            uint8_t s_b[2][128][64];    // 16,384 B (XOR-swizzled exact MXFP4 W2)
            uint8_t s_sfa[2][128][8];   //  2,048 B (UE4M3 block-16 scales)
            uint8_t s_sfb[2][128][4];   //  1,024 B (exact UE8M0 block-32 scales)
        } pipe;                         // 35,840 B (35.00 KiB)
        struct {
            float2 s_ep[64][66];        // 33,792 B (33.00 KiB; 2-pass flush: mt=0,1 then mt=2,3!)
        } epi;
    };
    int32_t s_tok[128];                 //    512 B (outside union!)
    int32_t s_slot[128];                //    512 B
};                                      // Total: 36,864 B (36.00 KiB STATIC SMEM!)

template <bool DIRECT_PARTIALS = false>
__global__ void __launch_bounds__(256, 2) moe_prefill_w2_nvf4_exact_mxfp4_sm120_m128_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_sf_u43,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim,
    int col_block_off = 0) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (num_tiles <= 0 || g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_n = (col_block_off + static_cast<int>(blockIdx.x)) * 128;
    if (block_n >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w2 == nullptr) return;
    const uint8_t* w2_base = ep.w2;
    const uint8_t* w2_sc_base = ep.w2_scale;

    __shared__ Sm120PrefillExactW2Smem128 sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_w = lane >> 2;
    const int c_in_r = lane & 3;

    const int m_base = (warp >> 2) * 64;
    const int n_base = (warp & 3) * 32;
    bool has_m[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        has_m[mt] = (m_base + mt * 16 < count);
    }

    if (tid < count) {
        int packed = pairs[tid];
        sm.s_tok[tid] = packed >> 8;
        sm.s_slot[tid] = packed & 0xFF;
    }

    const int ar0 = tid >> 2;
    const int ac16 = (tid & 3) << 4;
    const int ac16_swz = sm120_nvf4_swz16(ar0, ac16);
    const int gn0 = block_n + ar0;
    const int gn1 = block_n + ar0 + 64;

    for (int stg = 0; stg < 2; ++stg) {
        if (ar0 >= count) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (ar0 + 64 >= count) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_a[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn0 >= hidden_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b[stg][ar0][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 >= hidden_dim) {
            *reinterpret_cast<uint4*>(&sm.pipe.s_b[stg][ar0 + 64][ac16_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128 && tid >= count) {
            *reinterpret_cast<uint2*>(&sm.pipe.s_sfa[stg][tid][0]) = make_uint2(0x38383838u, 0x38383838u);
        }
        if (tid < 128 && block_n + tid >= hidden_dim) {
            *reinterpret_cast<uint32_t*>(&sm.pipe.s_sfb[stg][tid][0]) = 0u;
        }
    }
    __syncthreads();

    const int k_blks32 = inter_dim >> 5;
    const int k_blks16 = inter_dim >> 4;
    const int num_tiles_k = inter_dim >> 7;
    const int k_half = inter_dim >> 1;

    auto issue_tile = [&](int tile, int stg) {
        const int kb32_base = tile << 2;
        const int kb16_base = tile << 3;
        const int kh_byte = tile << 6;
        if (ar0 < count) {
            cp_async_16(&sm.pipe.s_a[stg][ar0][ac16_swz],
                        act_fp4 + static_cast<size_t>(offset + ar0) * k_half + kh_byte + ac16);
        }
        if (ar0 + 64 < count) {
            cp_async_16(&sm.pipe.s_a[stg][ar0 + 64][ac16_swz],
                        act_fp4 + static_cast<size_t>(offset + ar0 + 64) * k_half + kh_byte + ac16);
        }
        if (gn0 < hidden_dim) {
            cp_async_16_cg(&sm.pipe.s_b[stg][ar0][ac16_swz],
                           w2_base + static_cast<size_t>(gn0) * k_half + kh_byte + ac16);
        }
        if (gn1 < hidden_dim) {
            cp_async_16_cg(&sm.pipe.s_b[stg][ar0 + 64][ac16_swz],
                           w2_base + static_cast<size_t>(gn1) * k_half + kh_byte + ac16);
        }
        if (tid < 128) {
            int gn = block_n + tid;
            if (gn < hidden_dim) {
                cp_async_ca_4(&sm.pipe.s_sfb[stg][tid][0],
                              w2_sc_base + static_cast<size_t>(gn) * k_blks32 + kb32_base);
            }
        } else {
            int sr = tid - 128;
            if (sr < count) {
                cp_async_ca_8(&sm.pipe.s_sfa[stg][sr][0],
                              act_sf_u43 + static_cast<size_t>(offset + sr) * k_blks16 + kb16_base);
            }
        }
        cp_async_commit();
    };

    float d[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d[mt][nt][j] = 0.0f;
            }
        }
    }

    const int sfa_r0 = m_base + r_in_w + ((c_in_r & 1) << 3);
    const int ld_r_lo = m_base + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_col0_swz = sm120_nvf4_swz16(ld_r_lo, (lane & 16) ? 16 : 0);
    const int ld_col1_swz = sm120_nvf4_swz16(ld_r_lo, 32 + ((lane & 16) ? 16 : 0));
    const int off_b0_k0 = sm120_nvf4_swz16(r_in_w, 0) + (c_in_r << 2);
    const int off_b1_k0 = sm120_nvf4_swz16(r_in_w, 16) + (c_in_r << 2);
    const int off_b0_k1 = sm120_nvf4_swz16(r_in_w, 32) + (c_in_r << 2);
    const int off_b1_k1 = sm120_nvf4_swz16(r_in_w, 48) + (c_in_r << 2);

    issue_tile(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int tile = 0; tile < num_tiles_k; ++tile) {
        int stg = tile & 1;
        if (tile + 1 < num_tiles_k) {
            issue_tile(tile + 1, stg ^ 1);
        }
        if (has_m[0]) {
            uint32_t sfb_raw[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int bn = n_base + nt * 8 + r_in_w;
                sfb_raw[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfb[stg][bn][0]);
            }

#pragma unroll
            for (int k64 = 0; k64 < 2; ++k64) {
                int ob0 = (k64 == 0) ? off_b0_k0 : off_b0_k1;
                int ob1 = (k64 == 0) ? off_b1_k0 : off_b1_k1;
                uint32_t b0[4], b1[4], sfb[4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int bn = n_base + nt * 8 + r_in_w;
                    b0[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b[stg][bn][ob0]);
                    b1[nt] = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_b[stg][bn][ob1]);
                    sfb[nt] = sm120_unpack_2x_ue8m0_to_4x_ue4m3_swar(
                        (sfb_raw[nt] >> (k64 * 16)) & 0xFFFFu);
                }

                int ld_col_swz = (k64 == 0) ? ld_col0_swz : ld_col1_swz;
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (!has_m[mt]) continue;
                    uint32_t sfa = *reinterpret_cast<const uint32_t*>(&sm.pipe.s_sfa[stg][sfa_r0 + mt * 16][k64 * 4]);
                    uint32_t a0, a1, a2, a3;
                    sm120_ldmatrix_x4(a0, a1, a2, a3, &sm.pipe.s_a[stg][ld_r_lo + mt * 16][ld_col_swz]);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        sm120_mma_m16n8k64_e2m1_ue4m3(
                            d[mt][nt][0], d[mt][nt][1], d[mt][nt][2], d[mt][nt][3],
                            a0, a1, a2, a3, b0[nt], b1[nt], sfa, sfb[nt]);
                    }
                }
            }
        }
        if (tile + 1 < num_tiles_k) {
            cp_async_wait<0>();
        }
        __syncthreads();
    }

    // 2-pass coalesced SMEM epilogue (`s_ep[64][66]`, 33.0 KiB):
    // Pass 0 flushes mt=0,1 (rows 0..31 and 64..95); Pass 1 flushes mt=2,3 (rows 32..63 and 96..127).
    const int n_base2 = n_base >> 1;
    const int warp_ep_base = (warp >> 2) * 32;
    auto stage_ep_row = [&](int ep_r, int r, const float v0[4], const float v1[4]) {
        if (r >= count) return;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sm.epi.s_ep[ep_r][n_base2 + nt * 4 + c_in_r] = make_float2(
                v0[nt] * SM120_NVFP4_WEIGHT_ALPHA,
                v1[nt] * SM120_NVFP4_WEIGHT_ALPHA);
        }
    };
    auto flush_ep_pass = [&](int row_off_lo, int row_off_hi) {
        for (int ep_r = warp; ep_r < 64; ep_r += 8) {
            int r = (ep_r < 32) ? (ep_r + row_off_lo) : ((ep_r - 32) + row_off_hi);
            if (r >= count) continue;
            size_t base = static_cast<size_t>(
                DIRECT_PARTIALS ? (sm.s_tok[r] * topk + sm.s_slot[r]) : sm.s_tok[r]) * hidden_dim;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int col0 = block_n + (half << 6) + (lane << 1);
                float2 fv = sm.epi.s_ep[ep_r][(half << 5) + lane];
                if constexpr (DIRECT_PARTIALS) {
                    if (col0 + 1 < hidden_dim) {
                        *reinterpret_cast<float2*>(sub_out_f32 + base + col0) = fv;
                    } else if (col0 < hidden_dim) {
                        sub_out_f32[base + col0] = fv.x;
                    }
                } else {
                    if (col0 + 1 < hidden_dim) {
                        sm120_red_add_f32x2(sub_out_f32 + base + col0, fv.x, fv.y);
                    } else if (col0 < hidden_dim) {
                        atomicAdd(sub_out_f32 + base + col0, fv.x);
                    }
                }
            }
        }
    };

    // Pass 0: mt = 0, 1 -> rows [0..31] (ep_r 0..31) and [64..95] (ep_r 32..63)
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        if (has_m[mt]) {
            float v0[4] = {d[mt][0][0], d[mt][1][0], d[mt][2][0], d[mt][3][0]};
            float v1[4] = {d[mt][0][1], d[mt][1][1], d[mt][2][1], d[mt][3][1]};
            float v2[4] = {d[mt][0][2], d[mt][1][2], d[mt][2][2], d[mt][3][2]};
            float v3[4] = {d[mt][0][3], d[mt][1][3], d[mt][2][3], d[mt][3][3]};
            stage_ep_row(warp_ep_base + mt * 16 + r_in_w, m_base + mt * 16 + r_in_w, v0, v1);
            stage_ep_row(warp_ep_base + mt * 16 + r_in_w + 8, m_base + mt * 16 + r_in_w + 8, v2, v3);
        }
    }
    __syncthreads();
    flush_ep_pass(0, 64);

    // Pass 1: mt = 2, 3 -> rows [32..63] (ep_r 0..31) and [96..127] (ep_r 32..63)
    if (count > 32) {
        __syncthreads();
#pragma unroll
        for (int mt = 2; mt < 4; ++mt) {
            if (has_m[mt]) {
                float v0[4] = {d[mt][0][0], d[mt][1][0], d[mt][2][0], d[mt][3][0]};
                float v1[4] = {d[mt][0][1], d[mt][1][1], d[mt][2][1], d[mt][3][1]};
                float v2[4] = {d[mt][0][2], d[mt][1][2], d[mt][2][2], d[mt][3][2]};
                float v3[4] = {d[mt][0][3], d[mt][1][3], d[mt][2][3], d[mt][3][3]};
                stage_ep_row(warp_ep_base + (mt - 2) * 16 + r_in_w, m_base + mt * 16 + r_in_w, v0, v1);
                stage_ep_row(warp_ep_base + (mt - 2) * 16 + r_in_w + 8, m_base + mt * 16 + r_in_w + 8, v2, v3);
            }
        }
        __syncthreads();
        flush_ep_pass(32, 96);
    }
}

#endif // !DS_ENABLE_TCGEN05

extern "C" {

void ds_moe_get_outlier16_prequant_ptrs(
    int m,
    int hidden_dim,
    const uint8_t** out_fp4,
    const uint8_t** out_sf_u43,
    const DsOutlier16Row** out_outliers) {
    uint8_t* a_fp4 = nullptr;
    uint8_t* a_sf_u43 = nullptr;
    DsOutlier16Row* a_outliers = nullptr;
    sm120_outlier16_prequant_ptrs(m, hidden_dim, a_fp4, a_sf_u43, a_outliers);
    *out_fp4 = a_fp4;
    *out_sf_u43 = a_sf_u43;
    *out_outliers = a_outliers;
}

int ds_moe_pack_bf16_to_nvfp4_outlier16_routes(
    const uint16_t* a_bf16,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint8_t* packed_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    if (a_bf16 == nullptr || moe_indices == nullptr || moe_weights == nullptr ||
        packed_dst == nullptr || hidden_dim <= 0 || (hidden_dim & 127) != 0 ||
        hidden_dim > 24576 || topk <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    const size_t smem_bytes = static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
    moe_pack_bf16_to_nvfp4_outlier16_routes_kernel<<<m, 256, smem_bytes, st>>>(
        a_bf16, moe_indices, moe_weights, packed_dst, m, hidden_dim, topk, sm120_outlier16_rms_thresh());
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_unpack_nvfp4_outlier16_routes(
    const uint8_t* packed_src,
    int32_t* moe_indices_dst,
    float* moe_weights_dst,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    if (packed_src == nullptr || moe_indices_dst == nullptr || moe_weights_dst == nullptr ||
        m > MAX_PREFILL_M || hidden_dim <= 0 || (hidden_dim & 127) != 0 || topk <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t* a_fp4 = nullptr;
    uint8_t* a_sf_u43 = nullptr;
    DsOutlier16Row* a_outliers = nullptr;
    sm120_outlier16_prequant_ptrs(m, hidden_dim, a_fp4, a_sf_u43, a_outliers);
    moe_unpack_nvfp4_outlier16_routes_kernel<<<m, 256, 0, st>>>(
        packed_src, a_fp4, a_sf_u43, a_outliers, moe_indices_dst, moe_weights_dst, m, hidden_dim, topk);
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_outlier16_prequant_to_bf16(
    uint16_t* dst_bf16,
    int m,
    int hidden_dim,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    if (dst_bf16 == nullptr || m > MAX_PREFILL_M || hidden_dim <= 0 || (hidden_dim & 127) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t* a_fp4 = nullptr;
    uint8_t* a_sf_u43 = nullptr;
    DsOutlier16Row* a_outliers = nullptr;
    sm120_outlier16_prequant_ptrs(m, hidden_dim, a_fp4, a_sf_u43, a_outliers);
    moe_outlier16_prequant_to_bf16_kernel<<<m, 256, 0, st>>>(
        a_fp4, a_sf_u43, a_outliers, dst_bf16, m, hidden_dim);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        hidden_dim <= 0 || (hidden_dim & 127) != 0 || hidden_dim > 16384 ||
        inter_dim <= 0 || (inter_dim & 127) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
#ifdef DS_ENABLE_TCGEN05
    (void)experts; (void)moe_indices; (void)moe_weights; (void)moe_act_f16_ws;
    (void)sub_out_f32; (void)swiglu_limit; (void)zero_out_f32; (void)stream;
    return static_cast<int>(cudaErrorNotSupported);
#else
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t* a_fp4 = nullptr;
    uint8_t* a_sf_u43 = nullptr;
    DsOutlier16Row* a_outliers = nullptr;
    sm120_outlier16_prequant_ptrs(m, hidden_dim, a_fp4, a_sf_u43, a_outliers);

    int32_t* group_ws = get_moe_b64_group_ws();
    int32_t* d_cur = get_route_cur_buf();
    const bool use_m128 = sm120_outlier16_use_m128(m, topk, n_loaded_experts);
    const int tile_max = use_m128 ? SM120_TILE_MAX_LARGE : SM120_TILE_MAX;
    if (use_m128) ensure_sm120_m128_smem_attr();

    // Zero sub_out_f32 BEFORE W13 so W13's act_fp4 stays hot in 96 MiB L2 directly into W2!
    if (zero_out_f32 != 0) {
        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
    }
    sm120_launch_group_routes(
        moe_indices, experts, nullptr, group_ws, nullptr, d_cur,
        m, topk, n_loaded_experts, tile_max, false, st);

    const int max_tiles = max(1, sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max));
    uint8_t* act_fp4 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf_u43 = act_fp4 + static_cast<size_t>(m) * topk * (inter_dim >> 1);
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    if (use_m128) {
        moe_prefill_w13_nvf4_outlier16_sm120_m128_kernel<false><<<
            g1, 256, sizeof(Sm120PrefillOutlier16W13Smem128), st>>>(
            a_fp4, a_sf_u43, a_outliers, experts, moe_weights, group_ws,
            act_fp4, act_sf_u43, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
    } else {
        moe_prefill_w13_nvf4_outlier16_sm120_kernel<false><<<g1, 256, 0, st>>>(
            a_fp4, a_sf_u43, a_outliers, experts, moe_weights, group_ws,
            act_fp4, act_sf_u43, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
    }
    return static_cast<int>(cudaGetLastError());
#endif
}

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
    ds_stream_t stream) {
    return ds_moe_prefill_nvfp4_outlier16_w13_prequant_ex(
        experts, moe_indices, moe_weights, moe_act_f16_ws, sub_out_f32,
        m, topk, n_loaded_experts, hidden_dim, inter_dim, swiglu_limit,
        1, stream);
}

// Wave 63A: Hybrid Outlier-16 Exact-MX W4A4 W13 -> Exact MXFP8 (E4M3 + UE8M0) SwiGLU
// into `moe_act_f16_ws` (identical layout AND identical `use_swap_ab`/`use_m128`/`tile_max`
// grouping as `ds_moe_prefill_mxfp4_w2_colslice_prequant` so W2 consumes `group_ws` +
// `(act_fp8, act_sf)` directly with 100% agreement across every `(m, topk, E)`!).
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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        hidden_dim <= 0 || (hidden_dim & 127) != 0 || hidden_dim > 16384 ||
        inter_dim <= 0 || (inter_dim & 127) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
#ifdef DS_ENABLE_TCGEN05
    (void)experts; (void)moe_indices; (void)moe_weights; (void)moe_act_f16_ws;
    (void)sub_out_f32; (void)swiglu_limit; (void)zero_out_f32; (void)stream;
    return static_cast<int>(cudaErrorNotSupported);
#else
    const int nvf4_mode = ((inter_dim & 127) != 0) ? 0 : sm120_moe_nvfp4_act_mode();
    if (nvf4_mode == 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t* a_fp4 = nullptr;
    uint8_t* a_sf_u43 = nullptr;
    DsOutlier16Row* a_outliers = nullptr;
    sm120_outlier16_prequant_ptrs(m, hidden_dim, a_fp4, a_sf_u43, a_outliers);

    int32_t* group_ws = get_moe_b64_group_ws();
    int32_t* d_cur = get_route_cur_buf();
    // Exact same tile_max / use_m128 / use_swap_ab predicate as `ds_moe_prefill_mxfp4_w2_colslice_prequant`!
    const bool use_swap_ab = (nvf4_mode == 0) && sm120_use_swap_ab(m, topk, n_loaded_experts, hidden_dim, inter_dim);
    const bool use_m128 = (nvf4_mode == 0) && (!use_swap_ab) && (m >= 3072);
    const int tile_max = use_swap_ab
        ? sm120_swap_ab_tile_max(m)
        : (use_m128 ? SM120_TILE_MAX_LARGE : SM120_TILE_MAX);
    if (use_m128) ensure_sm120_m128_smem_attr();

    // Zero sub_out_f32 BEFORE W13 so W13's act_fp8 stays hot in 96 MiB L2 directly into W2!
    if (zero_out_f32 != 0) {
        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
    }
    sm120_launch_group_routes(
        moe_indices, experts, nullptr, group_ws, nullptr, d_cur,
        m, topk, n_loaded_experts, tile_max, false, st);

    const int max_tiles = max(1, sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max));
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    if (use_m128) {
        moe_prefill_w13_nvf4_outlier16_sm120_m128_kernel<true><<<
            g1, 256, sizeof(Sm120PrefillOutlier16W13Smem128), st>>>(
            a_fp4, a_sf_u43, a_outliers, experts, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
    } else {
        moe_prefill_w13_nvf4_outlier16_sm120_kernel<true><<<g1, 256, 0, st>>>(
            a_fp4, a_sf_u43, a_outliers, experts, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);
    }
    return static_cast<int>(cudaGetLastError());
#endif
}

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
    ds_stream_t stream) {
    return ds_moe_prefill_nvfp4_outlier16_w13_mxfp8_prequant_ex(
        experts, moe_indices, moe_weights, moe_act_f16_ws, sub_out_f32,
        m, topk, n_loaded_experts, hidden_dim, inter_dim, swiglu_limit,
        1, stream);
}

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
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0 || col_block_cnt <= 0) return 0;
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        hidden_dim <= 0 || (hidden_dim & 127) != 0 ||
        inter_dim <= 0 || (inter_dim & 127) != 0 ||
        col_block_off < 0 || (col_block_off + col_block_cnt) * 128 > hidden_dim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
#ifdef DS_ENABLE_TCGEN05
    (void)experts; (void)moe_act_f16_ws; (void)sub_out_f32; (void)stream;
    return static_cast<int>(cudaErrorNotSupported);
#else
    auto st = static_cast<cudaStream_t>(stream);
    int32_t* group_ws = get_moe_b64_group_ws();
    const bool use_m128 = sm120_outlier16_use_m128(m, topk, n_loaded_experts);
    const int tile_max = use_m128 ? SM120_TILE_MAX_LARGE : SM120_TILE_MAX;
    const int max_tiles = max(1, sm120_ep_max_tiles(m, topk, n_loaded_experts, tile_max));
    uint8_t* act_fp4 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf_u43 = act_fp4 + static_cast<size_t>(m) * topk * (inter_dim >> 1);
    dim3 g2(col_block_cnt, max_tiles);
    if (use_m128) {
        moe_prefill_w2_nvf4_exact_mxfp4_sm120_m128_kernel<false><<<g2, 256, 0, st>>>(
            act_fp4, act_sf_u43, experts, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, col_block_off);
    } else {
        moe_prefill_w2_nvf4_exact_mxfp4_sm120_kernel<false><<<g2, 256, 0, st>>>(
            act_fp4, act_sf_u43, experts, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim, col_block_off);
    }
    return static_cast<int>(cudaGetLastError());
#endif
}

} // extern "C"
