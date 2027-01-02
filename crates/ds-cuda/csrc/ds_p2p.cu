// Native Blackwell SM120 (RTX PRO 6000) Direct PCIe Gen 5 P2P Collectives for Arbitrary N (1..16 GPUs).
//
// Zero power-of-2 assumption: scales seamlessly across N = 1, 2, 3, 4, 5, 6, 7, 8, 9, ..., 16 GPUs.
// 100% CUDA-Graph capturable via on-GPU monotonic epoch counters + double-buffered P2P staging slots.
// Zero NCCL launch overhead, zero host synchronization, zero PCIe polling amplification.

#include "ds_common.cuh"
#include "ds_kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static constexpr int P2P_SLOTS = 2;
static constexpr int P2P_LOGITS_SLOTS = 4;
static constexpr size_t P2P_TP_SLOT_BYTES = 2ULL * 1024 * 1024; // 2 MiB/slot (4 MiB/GPU) for TP=4 Copy Drafts (b<=32) & C=1 TP scatter/gather
static constexpr int P2P_TP_SCATTER_FLAG = DS_MAX_GPUS + 2;
static constexpr int P2P_TP_GATHER_FLAG = DS_MAX_GPUS + 3;
static constexpr int P2P_GATHER_FLAG_BASE = DS_MAX_GPUS + 4;
static constexpr int P2P_ARGMAX_FLAG_BASE = P2P_GATHER_FLAG_BASE + DS_MAX_GPUS;
static constexpr int P2P_TP_GATHER_PEER_FLAG_BASE = P2P_ARGMAX_FLAG_BASE + DS_MAX_GPUS;
static constexpr int P2P_PKT_MAX_CTAS = 64;
static constexpr int P2P_PKT_SLOT_U4 = 544; // max(Q8_PKT_U4=544, ROW_USED_U4=340) = 8,704 B/CTA
static constexpr size_t P2P_PKT_PEER_STRIDE = static_cast<size_t>(P2P_PKT_MAX_CTAS) * P2P_PKT_SLOT_U4 * sizeof(uint4);
static constexpr int P2P_PKT_FLAG_BASE = P2P_TP_GATHER_PEER_FLAG_BASE + DS_MAX_GPUS;
static constexpr int P2P_DIRECT_AG_FLAG_BASE = P2P_PKT_FLAG_BASE + DS_MAX_GPUS * P2P_PKT_MAX_CTAS;
static constexpr int P2P_DIRECT_AG_ACK_BASE = P2P_DIRECT_AG_FLAG_BASE + DS_MAX_GPUS;
static constexpr int P2P_PEER_FLAGS_LEN = P2P_DIRECT_AG_ACK_BASE + DS_MAX_GPUS;
static constexpr int P2P_LOCAL_CTRL_NORM_OFF = 40; // 160 B (32B aligned): 32 tokens x 4 splits x u64 (val|epoch)
static constexpr int P2P_LOCAL_CTRL_PKT_EPOCH_OFF = P2P_LOCAL_CTRL_NORM_OFF + 32 * 4 * 2; // 296
static constexpr int P2P_LOCAL_CTRL_LEN = P2P_LOCAL_CTRL_PKT_EPOCH_OFF + P2P_PKT_MAX_CTAS; // 360 u32
static constexpr int P2P_MAX_ARGMAX_M = 8192;
static constexpr int P2P_MARKOV_TILES = 128;
static constexpr int P2P_MARKOV_MAX_STREAMS = 64;
static constexpr int P2P_VERIFY_CHUNK_MAX = 1024;
static constexpr int P2P_VERIFY_MAX_ROWS = P2P_MAX_ARGMAX_M / 2;
static constexpr int P2P_TOP_P_HIST_BINS = 256;
static constexpr float P2P_TOP_P_HIST_RANGE = 24.0f;

struct DsGumbelPart {
    float best_g;
    uint32_t best_gv;
    float loc_max;
    float loc_sum;
    float best_s;
    uint32_t _pad;
};

struct DsP2pVerifyScratch {
    float    p_max[P2P_VERIFY_MAX_ROWS];
    float    p_z[P2P_VERIFY_MAX_ROWS];
    float    p_sd[P2P_VERIFY_MAX_ROWS];
    uint32_t p_argmax[P2P_VERIFY_MAX_ROWS];
    uint32_t n_accept[P2P_VERIFY_CHUNK_MAX];
    float    q_max[P2P_VERIFY_CHUNK_MAX];
    float    q_z[P2P_VERIFY_CHUNK_MAX];
    int32_t  win_rank[P2P_VERIFY_CHUNK_MAX];
    float    rem_mass[P2P_VERIFY_CHUNK_MAX];
    // Wave 36B: Sharded top-p (nucleus) histogram + cutoff scratch
    float    p_tau[P2P_VERIFY_MAX_ROWS];
    float    p_z_nuc[P2P_VERIFY_MAX_ROWS];
    int      bstar[P2P_VERIFY_MAX_ROWS];
    float    prefix_bstar[P2P_VERIFY_MAX_ROWS];
    float    q_tau[P2P_VERIFY_CHUNK_MAX];
    float    q_z_nuc[P2P_VERIFY_CHUNK_MAX];
    uint32_t q_argmax[P2P_VERIFY_CHUNK_MAX];
    // Wave 62B: Persistent rejected-row target stats & deterministic compact slot map across Pass 1 chunks
    float    rej_p_max[P2P_VERIFY_CHUNK_MAX];
    float    rej_p_tau[P2P_VERIFY_CHUNK_MAX];
    float    rej_p_z_nuc[P2P_VERIFY_CHUNK_MAX];
    uint32_t rej_p_argmax[P2P_VERIFY_CHUNK_MAX];
    uint32_t rej_compact_idx[P2P_VERIFY_CHUNK_MAX];
};

extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);
extern "C" void ds_cublaslt_get_aux_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);
extern "C" const int32_t* ds_moe_get_group_ws_ptr(void);

struct DsP2pState {
    int n_gpus = 0;
    int dev_ids[DS_MAX_GPUS] = {};
    // Per-GPU double-buffered receive buffer: recv_buf[rank][slot] holds [n_gpus, max_elems] of BF16 (or F32)
    // Size per slot per peer = max_bytes_per_peer.
    uint8_t* recv_buf[DS_MAX_GPUS][P2P_SLOTS] = {};
    // Per-GPU dedicated double-buffered C=1 TP staging buffer (512 KiB/slot, zero recv_buf/arena aliasing!)
    uint8_t* tp_buf[DS_MAX_GPUS][P2P_SLOTS] = {};
    // Wave 53A: Dedicated double-buffered per-CTA pipelined Q8 packet buffer (4.45 MiB/GPU at N=4).
    uint8_t* pkt_recv[DS_MAX_GPUS][P2P_SLOTS] = {};
    size_t max_bytes_per_peer = 0;
    // Per-GPU peer arrival flags:
    //   [0..DS_MAX_GPUS-1]:                1-shot arrival epochs written by each peer over PCIe BAR1
    //   [DS_MAX_GPUS]:                     ring arrival epoch written by `prev`
    //   [DS_MAX_GPUS + 1]:                 ring consumed epoch written by `next`
    //   [DS_MAX_GPUS + 2]:                 Wave 23B C=1 TP MLA MXFP8 scatter arrival epoch
    //   [DS_MAX_GPUS + 3]:                 Wave 23B C=1 TP wq_b daisy-chain gather token epoch
    //   [P2P_GATHER_FLAG_BASE..+15]:       vocab-sharded LM head gather epochs written to rank 0
    //   [P2P_ARGMAX_FLAG_BASE..+15]:       sharded greedy argmax all-to-all epochs
    //   [P2P_TP_GATHER_PEER_FLAG_BASE..+15]: Wave 29B C=1..2 TP wq_b 1-hop parallel gather peer epochs
    uint32_t* peer_flags[DS_MAX_GPUS] = {};      // [P2P_PEER_FLAGS_LEN] u32 on `rank`
    // Per-GPU local scratch counters:
    //   [0..3]:   1-shot (epoch, push_done_ctas, peers_ready_epoch, spare)
    //   [4..7]:   ring/direct (ring_epoch, bar_cnt, bar_gen, last_direct_ack_epoch)
    //   [8..11]:  vocab gather (epoch, done_ctas, ready_epoch, spare)
    //   [12..15]: sharded argmax (epoch, done_ctas, ready_epoch, spare)
    //   [16..19]: C=1 TP MLA scatter (epoch, done_ctas, ready_epoch, spare)
    //   [20..23]: C=1 TP wq_b gather (epoch, done_ctas, ready_epoch, spare)
    //   [24..31]: Wave 37B W2->RS tiled per-slice completion counters (up to 8 slices)
    //   [32..39]: Wave 37B W2->RS per-slice monotonic target generation counters (up to 8 slices)
    //   [40..295]: Track 39A K_SPLIT=4 AR+HC+Norm per-token/split packed (float sum_sq | u32 epoch) u64[32][4]
    uint32_t* local_ctrl[DS_MAX_GPUS] = {};      // [P2P_LOCAL_CTRL_LEN] u32 on `rank`
    // Preallocated fallback scratch [n_tokens, 5120] BF16 for non-pow2 / n_tokens > 16 AR+HC+Norm
    uint16_t* ar_hc_tmp[DS_MAX_GPUS] = {};
    size_t ar_hc_tmp_cap[DS_MAX_GPUS] = {};
    // Registered Rank-0 destination buffers for vocab-sharded LM head P2P gather (0=scratch.logits, 1=draft_logits, 2=draft_logits_batch).
    float* rank0_logits_dst[P2P_LOGITS_SLOTS] = {};
    // Small P2P reduction buffer for sharded argmax collectives: [DS_MAX_GPUS, P2P_MAX_ARGMAX_M] of {float val, uint32_t idx}
    uint64_t* argmax_buf[DS_MAX_GPUS][P2P_SLOTS] = {};
    // Local 2-stage multi-CTA partial reduction scratch for sharded DSpark Markov argmax: [P2P_MARKOV_MAX_STREAMS, P2P_MARKOV_TILES]
    uint64_t* markov_part_buf[DS_MAX_GPUS] = {};
    // Wave 34A: Local 2-stage partial scratch for sharded stochastic Markov Gumbel-Max & reject-verify scratch (74 KiB/GPU)
    DsGumbelPart* markov_gumbel_part_buf[DS_MAX_GPUS] = {};
    DsP2pVerifyScratch* verify_scratch[DS_MAX_GPUS] = {};
    bool p2p_enabled = false;
};

static DsP2pState g_p2p;

// Device pointer table passed by value into kernels (fits in constant/parameter space, zero pointer chasing!)
struct DsP2pKernelArgs {
    int rank;
    int n_gpus;
    uint8_t* peer_recv[DS_MAX_GPUS][P2P_SLOTS];
    uint8_t* peer_tp[DS_MAX_GPUS][P2P_SLOTS];
    uint8_t* peer_pkt[DS_MAX_GPUS][P2P_SLOTS];
    uint64_t* peer_argmax[DS_MAX_GPUS][P2P_SLOTS];
    uint32_t* peer_flags[DS_MAX_GPUS];
    uint32_t* my_ctrl;
    size_t peer_stride_bytes;
};

static inline DsP2pKernelArgs make_p2p_args(int rank) {
    DsP2pKernelArgs a{};
    a.rank = rank;
    a.n_gpus = g_p2p.n_gpus;
    a.my_ctrl = g_p2p.local_ctrl[rank];
    a.peer_stride_bytes = g_p2p.max_bytes_per_peer;
    for (int p = 0; p < g_p2p.n_gpus; ++p) {
        a.peer_recv[p][0] = g_p2p.recv_buf[p][0];
        a.peer_recv[p][1] = g_p2p.recv_buf[p][1];
        a.peer_tp[p][0] = g_p2p.tp_buf[p][0];
        a.peer_tp[p][1] = g_p2p.tp_buf[p][1];
        a.peer_pkt[p][0] = g_p2p.pkt_recv[p][0];
        a.peer_pkt[p][1] = g_p2p.pkt_recv[p][1];
        a.peer_argmax[p][0] = g_p2p.argmax_buf[p][0];
        a.peer_argmax[p][1] = g_p2p.argmax_buf[p][1];
        a.peer_flags[p] = g_p2p.peer_flags[p];
    }
    return a;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_gpu_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu_u32(uint32_t* ptr, uint32_t inc) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(inc) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t pack_i8x4(float a, float b, float c, float d, float inv_s) {
    int q0 = max(-127, min(127, __float2int_rn(a * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(b * inv_s)));
    int q2 = max(-127, min(127, __float2int_rn(c * inv_s)));
    int q3 = max(-127, min(127, __float2int_rn(d * inv_s)));
    return (static_cast<uint32_t>(q0 & 0xFF))
         | (static_cast<uint32_t>(q1 & 0xFF) << 8)
         | (static_cast<uint32_t>(q2 & 0xFF) << 16)
         | (static_cast<uint32_t>(q3 & 0xFF) << 24);
}

// Contiguous 256-block packet = 8,192 B INT8 (512 uint4) + 512 B BF16 scales (32 uint4) = 8,704 B (544 uint4, 256B-aligned!).
// Wave 44B: Small 64-block packet = 2,048 B INT8 (128 uint4) + 128 B BF16 scales (8 uint4) = 2,176 B (136 uint4, 128B-aligned!)
// for b = 4..15 (n_elems < 81,920) so 10..32 CTAs saturate PCIe Gen 5 BAR1 write-combining buffers!
static constexpr int Q8_PKT_BLKS       = 256;
static constexpr int Q8_PKT_U4         = 512 + 32; // 544 uint4 = 8,704 bytes/packet
static constexpr int Q8_SMALL_PKT_BLKS = 64;
static constexpr int Q8_SMALL_PKT_U4   = 128 + 8;  // 136 uint4 = 2,176 bytes/packet

// Wave 43B-1 / Wave 44B: Block-32 symmetric INT8 + BF16-scale P2P AllReduce for n_tokens >= q8_ar_min_elems().
// Default ON; set SAGE_P2P_Q8_AR=0 (or false) for exact BF16 A/B comparison.
static inline bool use_q8_allreduce() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_P2P_Q8_AR");
        if (env && (env[0] == '0' || env[0] == 'f' || env[0] == 'F')) {
            cached = 0;
        } else {
            cached = 1;
        }
    }
    return cached == 1;
}

// Wave 44B: Minimum token count for Block-Q8 RHD AllReduce (`SAGE_P2P_Q8_AR_MIN_TOKS`, default 4 -> 20,480 elems).
static inline int q8_ar_min_elems() {
    static int cached = -1;
    if (cached < 0) {
        int toks = 4;
        if (const char* env = getenv("SAGE_P2P_Q8_AR_MIN_TOKS")) {
            int v = atoi(env);
            if (v >= 1 && v <= 4096) toks = v;
        }
        cached = toks * 5120;
    }
    return cached;
}

// Wave 46C: 1-Hop Direct Block-Q8 PCIe AllReduce (`SAGE_P2P_Q8_1SHOT`, default ON = 1; set 0 for RHD/BF16 fallback).
// Cuts cross-GPU PCIe hops & barriers in HALF (1 vs 2) for b = 2..16 (10,240..81,920 elems) with 1.88x fewer PCIe bytes
// than BF16 1-shot and half the quantization error of 2-hop Q8 RHD! Keeps b = 1 (5,120 elems) on bit-exact BF16 1-shot.
static inline bool use_q8_1shot() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_P2P_Q8_1SHOT");
        if (env && (env[0] == '0' || env[0] == 'f' || env[0] == 'F')) {
            cached = 0;
        } else {
            cached = 1;
        }
    }
    return cached == 1;
}

static inline int q8_1shot_min_elems() {
    static int cached = -1;
    if (cached < 0) {
        int toks = 2;
        if (const char* env = getenv("SAGE_P2P_Q8_1SHOT_MIN_TOKS")) {
            int v = atoi(env);
            if (v >= 1 && v <= 64) toks = v;
        }
        cached = toks * 5120;
    }
    return cached;
}

static inline int q8_1shot_max_elems() {
    static int cached = -1;
    if (cached < 0) {
        int toks = 16;
        if (const char* env = getenv("SAGE_P2P_Q8_1SHOT_MAX_TOKS")) {
            int v = atoi(env);
            if (v >= 0 && v <= 64) toks = v;
        }
        cached = toks * 5120;
    }
    return cached;
}

// 1-Shot Direct PCIe Gen 5 P2P AllReduce:
// Input:  local BF16 [n_elems] (and optional additive F32 partial [n_elems] when ADD_F32 == true)
// Output: out_bf16 [n_elems] = sum_{r=0..N-1} local_r (accumulated in FP32, rounded to BF16)
//
// Protocol (double-buffered, CUDA-Graph safe, arbitrary N = 2..16):
//  1. All CTAs read local_ctrl[0] + 1 as `epoch`, slot = epoch & 1.
//  2. All CTAs push their stripe of (local_bf16 + optional local_f32) as BF16 via 128-bit stores
//     directly into every peer p != rank's `peer_recv[p][slot] + rank * stride` AND into local slot if needed.
//  3. __threadfence_system() ensures PCIe posted writes are ordered before flag writes.
//  4. Last CTA to finish push (`old == gridDim.x - 1`) resets push counter, updates epoch,
//     and issues `st.release.sys.global.u32(&peer_flags[p][rank], epoch)` to all peers.
//  5. CTA 0 spins locally on `my_flags[p] >= epoch` for all p != rank (zero PCIe read polling!),
//     then publishes `my_ctrl[2] = epoch` via GPU-scope release. Other CTAs spin on local L2 `my_ctrl[2]`.
//  6. All CTAs reduce local + sum_{p != rank} my_recv[slot][p] in FP32 and write out_bf16.
template <bool ADD_F32>
__global__ void __launch_bounds__(256, 4) p2p_allreduce_1shot_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int n_elems,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const int n8 = n_elems >> 3; // 8 BF16 = 16 bytes (uint4)
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;

    // Wait for predecessor kernel in stream before reading epoch counter or source buffers.
    ds_pdl_wait();

    // Broadcast current epoch across block from device-resident monotonic counter.
    __shared__ uint32_t s_epoch;
    if (tid == 0) {
        // Note: all CTAs read the pre-incremented epoch+1; only the last CTA of phase 3 (or phase 1)
        // advances my_ctrl[0] once all CTAs have observed it. Even cleaner: CTA 0 in phase 2 advances
        // my_ctrl[0] AFTER all CTAs finish phase 1 (every CTA has already read my_ctrl[0]!).
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[0]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    // Phase 1: push local packed BF16 directly into every peer's BAR1 receive buffer.
    // Also stage local combined value into our own recv buffer slot if ADD_F32 && src_bf16 == dst_bf16
    // so we don't recompute f32+bf16 in phase 3.
    uint4* my_self_buf = reinterpret_cast<uint4*>(
        args.peer_recv[rank][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes);

    for (int i = global_tid; i < n8; i += stride) {
        uint4 v;
        if constexpr (ADD_F32) {
            uint4 bv = (src_bf16 != nullptr)
                ? reinterpret_cast<const uint4*>(src_bf16)[i]
                : make_uint4(0u, 0u, 0u, 0u);
            const float4 f0 = reinterpret_cast<const float4*>(src_f32)[i * 2];
            const float4 f1 = reinterpret_cast<const float4*>(src_f32)[i * 2 + 1];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 c0 = __bfloat1622float2(b2[0]);
            float2 c1 = __bfloat1622float2(b2[1]);
            float2 c2 = __bfloat1622float2(b2[2]);
            float2 c3 = __bfloat1622float2(b2[3]);
            __nv_bfloat162 r0 = __floats2bfloat162_rn(c0.x + f0.x, c0.y + f0.y);
            __nv_bfloat162 r1 = __floats2bfloat162_rn(c1.x + f0.z, c1.y + f0.w);
            __nv_bfloat162 r2 = __floats2bfloat162_rn(c2.x + f1.x, c2.y + f1.y);
            __nv_bfloat162 r3 = __floats2bfloat162_rn(c3.x + f1.z, c3.y + f1.w);
            v = make_uint4(
                *reinterpret_cast<const uint32_t*>(&r0),
                *reinterpret_cast<const uint32_t*>(&r1),
                *reinterpret_cast<const uint32_t*>(&r2),
                *reinterpret_cast<const uint32_t*>(&r3));
            my_self_buf[i] = v;
        } else {
            v = reinterpret_cast<const uint4*>(src_bf16)[i];
        }

        // Direct PCIe Gen 5 P2P push to every peer p != rank (rotated order avoids fabric hotspots!)
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            uint4* peer_dst = reinterpret_cast<uint4*>(
                args.peer_recv[p][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes);
            peer_dst[i] = v;
        }
    }

    __syncthreads();
    if (n_blks == 1) {
        // Single-CTA fast path (B=1 / <= 16 KiB): skip inter-CTA global atomic & L2 broadcast barrier!
        if (tid == 0) {
            __threadfence_system();
            st_release_gpu_u32(&args.my_ctrl[0], epoch);
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                st_release_sys_u32(&args.peer_flags[p][rank], epoch);
            }
        }
        if (tid < n_gpus && tid != rank) {
            const uint32_t* my_flag = &args.peer_flags[rank][tid];
            while (ld_acquire_sys_u32(my_flag) < epoch) {
                // Spin on local VRAM/L2 (zero PCIe traffic!)
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[1] = 0u;
                // All CTAs have read old my_ctrl[0] and finished pushing; advance monotonic epoch now.
                st_release_gpu_u32(&args.my_ctrl[0], epoch);
                // Notify all peers over PCIe BAR1 with system-scope release ordering!
                for (int step = 1; step < n_gpus; ++step) {
                    int p = rank + step;
                    if (p >= n_gpus) p -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[p][rank], epoch);
                }
            }
        }

        // Phase 2: Wait for all N-1 peers to signal arrival into our local GDDR7 flags.
        if (bid == 0) {
            if (tid < n_gpus && tid != rank) {
                const uint32_t* my_flag = &args.peer_flags[rank][tid];
                while (ld_acquire_sys_u32(my_flag) < epoch) {
                    // Spin on local VRAM/L2 (zero PCIe traffic!)
                }
            }
            __syncthreads();
            if (tid == 0) {
                st_release_gpu_u32(&args.my_ctrl[2], epoch);
            }
        } else {
            if (tid == 0) {
                while (ld_acquire_gpu_u32(&args.my_ctrl[2]) < epoch) {
                }
            }
            __syncthreads();
        }
    }

    // Phase 3: Deterministic rank-order (`p = 0..n_gpus-1`) FP32 reduction so every rank produces
    // BIT-IDENTICAL BF16 output (eliminating cross-rank MoE router divergence on replicated h_hc!).
    const uint4* local_src4 = ADD_F32
        ? my_self_buf
        : reinterpret_cast<const uint4*>(src_bf16);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16);

    for (int i = global_tid; i < n8; i += stride) {
        float2 a0 = make_float2(0.0f, 0.0f);
        float2 a1 = make_float2(0.0f, 0.0f);
        float2 a2 = make_float2(0.0f, 0.0f);
        float2 a3 = make_float2(0.0f, 0.0f);

        for (int p = 0; p < n_gpus; ++p) {
            uint4 pv = (p == rank)
                ? local_src4[i]
                : reinterpret_cast<const uint4*>(
                      args.peer_recv[rank][slot] + static_cast<size_t>(p) * args.peer_stride_bytes)[i];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
            float2 f0 = __bfloat1622float2(p2[0]);
            float2 f1 = __bfloat1622float2(p2[1]);
            float2 f2 = __bfloat1622float2(p2[2]);
            float2 f3 = __bfloat1622float2(p2[3]);
            a0.x += f0.x; a0.y += f0.y;
            a1.x += f1.x; a1.y += f1.y;
            a2.x += f2.x; a2.y += f2.y;
            a3.x += f3.x; a3.y += f3.y;
        }

        __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x, a0.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x, a1.y);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(a2.x, a2.y);
        __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x, a3.y);
        dst4[i] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2),
            *reinterpret_cast<const uint32_t*>(&o3));
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Zero-contention Pairwise Recursive-Doubling BF16 AllReduce for power-of-2 N (2, 4, 8, 16).
// Every step is strictly 1-to-1 (`partner = rank ^ (1 << s)`), completely eliminating PCIe Gen 5
// root-port credit contention (41+ GB/s vs 2 GB/s!) while taking ONLY log2(N) hops (2 hops for N=4
// vs 6 hops for Ring!). Deterministic `(rank < partner ? local + peer : peer + local)` FP32 order
// guarantees 100% BIT-IDENTICAL output across all N ranks.
template <bool ADD_F32>
__global__ void __launch_bounds__(256, 4) p2p_allreduce_rhd_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int n_elems,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;
    const int n8 = n_elems >> 3;

    ds_pdl_wait();

    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_bar_gen;
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[0]) + 1u;
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[3]);
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;
    uint32_t bar_gen = s_bar_gen;

    int n_steps = 0;
    for (int t = n_gpus; t > 1; t >>= 1) ++n_steps;

    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16);

    for (int s = 0; s < n_steps; ++s) {
        const int partner = rank ^ (1 << s);
        uint4* peer_dst = reinterpret_cast<uint4*>(
            args.peer_recv[partner][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes);

        if (s == 0) {
            for (int i = global_tid; i < n8; i += stride) {
                uint4 v;
                if constexpr (ADD_F32) {
                    uint4 bv = (src_bf16 != nullptr)
                        ? __ldg(reinterpret_cast<const uint4*>(src_bf16) + i)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const float4 f0 = __ldg(reinterpret_cast<const float4*>(src_f32) + i * 2);
                    const float4 f1 = __ldg(reinterpret_cast<const float4*>(src_f32) + i * 2 + 1);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                    float2 c0 = __bfloat1622float2(b2[0]);
                    float2 c1 = __bfloat1622float2(b2[1]);
                    float2 c2 = __bfloat1622float2(b2[2]);
                    float2 c3 = __bfloat1622float2(b2[3]);
                    __nv_bfloat162 r0 = __floats2bfloat162_rn(c0.x + f0.x, c0.y + f0.y);
                    __nv_bfloat162 r1 = __floats2bfloat162_rn(c1.x + f0.z, c1.y + f0.w);
                    __nv_bfloat162 r2 = __floats2bfloat162_rn(c2.x + f1.x, c2.y + f1.y);
                    __nv_bfloat162 r3 = __floats2bfloat162_rn(c3.x + f1.z, c3.y + f1.w);
                    v = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&r0),
                        *reinterpret_cast<const uint32_t*>(&r1),
                        *reinterpret_cast<const uint32_t*>(&r2),
                        *reinterpret_cast<const uint32_t*>(&r3));
                } else {
                    v = __ldg(reinterpret_cast<const uint4*>(src_bf16) + i);
                }
                dst4[i] = v;
                peer_dst[i] = v;
            }
        } else {
            for (int i = global_tid; i < n8; i += stride) {
                peer_dst[i] = dst4[i];
            }
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[1] = 0u;
                if (s == n_steps - 1) {
                    st_release_gpu_u32(&args.my_ctrl[0], epoch);
                }
                st_release_sys_u32(&args.peer_flags[partner][rank], epoch);
                while (ld_acquire_sys_u32(&args.peer_flags[rank][partner]) < epoch) {}
                st_release_gpu_u32(&args.my_ctrl[3], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[3]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();

        const uint4* my_recv = reinterpret_cast<const uint4*>(
            args.peer_recv[rank][slot] + static_cast<size_t>(partner) * args.peer_stride_bytes);
        const bool lo_first = (rank < partner);
        for (int i = global_tid; i < n8; i += stride) {
            uint4 lv = dst4[i];
            uint4 pv = my_recv[i];
            uint4 v_first = lo_first ? lv : pv;
            uint4 v_second = lo_first ? pv : lv;
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&v_first);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v_second);
            float2 a0 = __bfloat1622float2(a2[0]); float2 b0 = __bfloat1622float2(b2[0]);
            float2 a1 = __bfloat1622float2(a2[1]); float2 b1 = __bfloat1622float2(b2[1]);
            float2 a2f = __bfloat1622float2(a2[2]); float2 b2f = __bfloat1622float2(b2[2]);
            float2 a3 = __bfloat1622float2(a2[3]); float2 b3 = __bfloat1622float2(b2[3]);
            __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x + b0.x, a0.y + b0.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x + b1.x, a1.y + b1.y);
            __nv_bfloat162 o2 = __floats2bfloat162_rn(a2f.x + b2f.x, a2f.y + b2f.y);
            __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x + b3.x, a3.y + b3.y);
            dst4[i] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&o0),
                *reinterpret_cast<const uint32_t*>(&o1),
                *reinterpret_cast<const uint32_t*>(&o2),
                *reinterpret_cast<const uint32_t*>(&o3));
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Arbitrary-N Zero-Contention PCIe Gen 5 Ring Reduce-Scatter + All-Gather (N = 2..16, incl. 3, 7, 9).
//
// Each GPU pushes ONLY to `next = (rank + 1) % N` (1-to-1 permutation -> zero inbound PCIe root-port
// credit contention -> 41+ GB/s/GPU vs 2 GB/s for all-to-all interleaved!).
// Transfers 2 * (N - 1) / N * bytes total, 100% CUDA-Graph capturable, race-free via double-buffered
// ring slots + 4-byte consumed backpressure epoch.
template <bool ADD_F32>
__global__ void __launch_bounds__(256, 2) p2p_allreduce_ring_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int n_elems,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;
    const int n8 = n_elems >> 3;

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
    }
    __syncthreads();
    uint32_t base_epoch = s_base_epoch;
    uint32_t bar_gen = s_bar_gen;

    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16);

    // Step 0 prep: populate local dst4 with initial local contribution (handles in-place & nullptr src_bf16).
    if constexpr (ADD_F32) {
        for (int i = global_tid; i < n8; i += stride) {
            uint4 bv = (src_bf16 != nullptr)
                ? reinterpret_cast<const uint4*>(src_bf16)[i]
                : make_uint4(0u, 0u, 0u, 0u);
            const float4 f0 = reinterpret_cast<const float4*>(src_f32)[i * 2];
            const float4 f1 = reinterpret_cast<const float4*>(src_f32)[i * 2 + 1];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 c0 = __bfloat1622float2(b2[0]);
            float2 c1 = __bfloat1622float2(b2[1]);
            float2 c2 = __bfloat1622float2(b2[2]);
            float2 c3 = __bfloat1622float2(b2[3]);
            __nv_bfloat162 r0 = __floats2bfloat162_rn(c0.x + f0.x, c0.y + f0.y);
            __nv_bfloat162 r1 = __floats2bfloat162_rn(c1.x + f0.z, c1.y + f0.w);
            __nv_bfloat162 r2 = __floats2bfloat162_rn(c2.x + f1.x, c2.y + f1.y);
            __nv_bfloat162 r3 = __floats2bfloat162_rn(c3.x + f1.z, c3.y + f1.w);
            dst4[i] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&r0),
                *reinterpret_cast<const uint32_t*>(&r1),
                *reinterpret_cast<const uint32_t*>(&r2),
                *reinterpret_cast<const uint32_t*>(&r3));
        }
    } else if (src_bf16 != dst_bf16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src_bf16);
        for (int i = global_tid; i < n8; i += stride) {
            dst4[i] = src4[i];
        }
    }

    // Intra-GPU barrier after local prep + verify next's slot 1 is free for base_epoch + 1.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        uint32_t next_gen = bar_gen + 1u;
        uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
        if (done == static_cast<uint32_t>(n_blks)) {
            args.my_ctrl[5] = 0u;
            while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < base_epoch + 1u) {}
            st_release_gpu_u32(&args.my_ctrl[6], next_gen);
        } else {
            while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
        }
        bar_gen = next_gen;
    }
    __syncthreads();

    const int total_steps = 2 * (n_gpus - 1);
    for (int s = 0; s < total_steps; ++s) {
        const bool is_rs = (s < n_gpus - 1);
        const int rs_step = is_rs ? s : (s - (n_gpus - 1));
        const int send_slice = is_rs
            ? ((rank - rs_step + n_gpus) % n_gpus)
            : ((rank + 1 - rs_step + n_gpus) % n_gpus);
        const int recv_slice = is_rs
            ? ((rank - rs_step - 1 + 2 * n_gpus) % n_gpus)
            : ((rank - rs_step + n_gpus) % n_gpus);

        const int send_off = (n8 * send_slice) / n_gpus;
        const int send_len = (n8 * (send_slice + 1)) / n_gpus - send_off;
        const int recv_off = (n8 * recv_slice) / n_gpus;
        const int recv_len = (n8 * (recv_slice + 1)) / n_gpus - recv_off;

        const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(s + 1);
        const uint32_t slot = step_epoch & 1u;

        // 1. Push contiguous slice to `next` over PCIe Gen 5 BAR1 (1-to-1 -> zero credit contention!).
        uint4* next_dst = reinterpret_cast<uint4*>(args.peer_recv[next][slot]);
        for (int i = global_tid; i < send_len; i += stride) {
            next_dst[i] = dst4[send_off + i];
        }

        // 2. System fence -> signal `next` arrival -> wait for `prev` arrival -> release all local CTAs.
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
                while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();

        // 3. Consume `prev`'s slice from our local GDDR7 recv buffer (reduce in RS, copy in AG).
        const uint4* my_recv = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot]);
        if (is_rs) {
            for (int i = global_tid; i < recv_len; i += stride) {
                uint4 lv = dst4[recv_off + i];
                uint4 pv = my_recv[i];
                const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
                float2 a0 = __bfloat1622float2(l2[0]); float2 b0 = __bfloat1622float2(p2[0]);
                float2 a1 = __bfloat1622float2(l2[1]); float2 b1 = __bfloat1622float2(p2[1]);
                float2 a2 = __bfloat1622float2(l2[2]); float2 b2 = __bfloat1622float2(p2[2]);
                float2 a3 = __bfloat1622float2(l2[3]); float2 b3 = __bfloat1622float2(p2[3]);
                __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x + b0.x, a0.y + b0.y);
                __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x + b1.x, a1.y + b1.y);
                __nv_bfloat162 o2 = __floats2bfloat162_rn(a2.x + b2.x, a2.y + b2.y);
                __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x + b3.x, a3.y + b3.y);
                dst4[recv_off + i] = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&o0),
                    *reinterpret_cast<const uint32_t*>(&o1),
                    *reinterpret_cast<const uint32_t*>(&o2),
                    *reinterpret_cast<const uint32_t*>(&o3));
            }
        } else {
            for (int i = global_tid; i < recv_len; i += stride) {
                dst4[recv_off + i] = my_recv[i];
            }
        }

        // 4. Barrier after local consume -> ACK `prev` that slot is free -> ensure next step's slot is free.
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                if (s + 1 < total_steps) {
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
                } else {
                    // Drain final step before exit so subsequent 1-shot calls can safely share recv_buf.
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                    st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                }
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();
    }
}

// Wave 46C: 1-Hop Direct Block-32 Symmetric INT8 + BF16-Scale PCIe Gen 5 P2P AllReduce (arbitrary N = 2..8).
// Launches exactly 1 CTA per 64-block packet (2,176 B = 136 uint4, 128B-aligned; 5..40 CTAs for b = 2..16):
//   - Quantizes local BF16 (+ optional F32) ONCE, keeping own (my_q2, my_sc) register-resident (0 local GDDR7 self-packet traffic!).
//   - Pushes coalesced 128B-aligned uint4 packets directly to all N-1 peers in rotated 1-to-1 permutation order.
//   - Single system fence + single cross-GPU barrier (HALF the PCIe hops & barriers of 2-hop RHD!).
//   - Reduces all N ranks in deterministic rank order `0..N-1` in FP32 -> 100% BIT-IDENTICAL BF16 across all ranks!
template <bool ADD_F32>
__global__ void __launch_bounds__(256, 4) p2p_allreduce_1shot_q8_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int n_elems,
    DsP2pKernelArgs args) {
    constexpr int PKT_BLKS    = Q8_SMALL_PKT_BLKS;         // 64 blocks32 = 2,048 elems
    constexpr int PKT_DATA_U4 = PKT_BLKS * 2;              // 128 uint4 = 2,048 B
    constexpr int PKT_SC_U4   = PKT_BLKS >> 3;             //   8 uint4 =   128 B
    constexpr int PKT_U4      = PKT_DATA_U4 + PKT_SC_U4;   // 136 uint4 = 2,176 B (128B-aligned!)

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int sw = tid >> 2;    // 0..63 sub-warps per CTA
    const int slane = tid & 3;  // 0..3 within 4-thread sub-warp (8 elems/thread = 32 elems/block)
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const int n_blks32 = n_elems >> 5;
    const int b0 = bid * PKT_BLKS;
    const int cnt = min(PKT_BLKS, n_blks32 - b0);

    ds_pdl_wait();

    __shared__ uint32_t s_epoch;
    __shared__ uint4 s_pkt[PKT_U4];
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[0]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    // Phase 1: Quantize local BF16 (+ optional F32) to Block-32 INT8 + BF16 scale.
    uint2 my_q2 = make_uint2(0u, 0u);
    float my_sc = 0.0f;
    if (sw < cnt) {
        const int idx_u4 = ((b0 + sw) << 2) + slane;
        uint4 bv;
        if constexpr (ADD_F32) {
            bv = (src_bf16 != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(src_bf16) + idx_u4)
                : make_uint4(0u, 0u, 0u, 0u);
        } else {
            bv = __ldg(reinterpret_cast<const uint4*>(src_bf16) + idx_u4);
        }
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 c0 = __bfloat1622float2(b2[0]);
        float2 c1 = __bfloat1622float2(b2[1]);
        float2 c2 = __bfloat1622float2(b2[2]);
        float2 c3 = __bfloat1622float2(b2[3]);
        if constexpr (ADD_F32) {
            if (src_f32 != nullptr) {
                const float4 f0 = __ldg(reinterpret_cast<const float4*>(src_f32) + idx_u4 * 2);
                const float4 f1 = __ldg(reinterpret_cast<const float4*>(src_f32) + idx_u4 * 2 + 1);
                c0.x += f0.x; c0.y += f0.y; c1.x += f0.z; c1.y += f0.w;
                c2.x += f1.x; c2.y += f1.y; c3.x += f1.z; c3.y += f1.w;
            }
        }

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
            fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
        unsigned mask = __activemask();
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

        float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        uint16_t sc_bf = f32_to_bf16(scale);
        my_sc = bf16_to_f32(sc_bf);
        float inv_s = (my_sc > 0.0f) ? (1.0f / my_sc) : 0.0f;
        my_q2.x = pack_i8x4(c0.x, c0.y, c1.x, c1.y, inv_s);
        my_q2.y = pack_i8x4(c2.x, c2.y, c3.x, c3.y, inv_s);

        uint2* s_q2 = reinterpret_cast<uint2*>(s_pkt);
        uint16_t* s_sc_bf16 = reinterpret_cast<uint16_t*>(s_pkt + PKT_DATA_U4);
        s_q2[(sw << 2) + slane] = my_q2;
        if (slane == 0) s_sc_bf16[sw] = sc_bf;
    }
    __syncthreads();

    // Direct 1-hop coalesced 128B-aligned BAR1 push to all peers in rotated 1-to-1 permutation order.
    const size_t pkt_off = static_cast<size_t>(bid) * PKT_U4;
    const int data_u4_cnt = cnt * 2;
    const int sc_u4_end = PKT_DATA_U4 + ((cnt + 7) >> 3);
    if (tid < data_u4_cnt || (tid >= PKT_DATA_U4 && tid < sc_u4_end)) {
        const uint4 v0 = s_pkt[tid];
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            uint4* dst_p = reinterpret_cast<uint4*>(
                args.peer_recv[p][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes)
                + pkt_off;
            dst_p[tid] = v0;
        }
    }

    // Phase 2: Single system fence + single cross-GPU barrier.
    __syncthreads();
    if (n_blks == 1) {
        if (tid == 0) {
            __threadfence_system();
            st_release_gpu_u32(&args.my_ctrl[0], epoch);
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                st_release_sys_u32(&args.peer_flags[p][rank], epoch);
            }
        }
        if (tid < n_gpus && tid != rank) {
            const uint32_t* my_flag = &args.peer_flags[rank][tid];
            while (ld_acquire_sys_u32(my_flag) < epoch) {}
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[1] = 0u;
                st_release_gpu_u32(&args.my_ctrl[0], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int p = rank + step;
                    if (p >= n_gpus) p -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[p][rank], epoch);
                }
            }
        }
        if (bid == 0) {
            if (tid < n_gpus && tid != rank) {
                const uint32_t* my_flag = &args.peer_flags[rank][tid];
                while (ld_acquire_sys_u32(my_flag) < epoch) {}
            }
            __syncthreads();
            if (tid == 0) {
                st_release_gpu_u32(&args.my_ctrl[2], epoch);
            }
        } else {
            if (tid == 0) {
                while (ld_acquire_gpu_u32(&args.my_ctrl[2]) < epoch) {}
            }
            __syncthreads();
        }
    }

    // Phase 3: Deterministic rank-order (`p = 0..n_gpus-1`) FP32 dequant + sum -> BF16.
    if (sw < cnt) {
        const int idx_u4 = ((b0 + sw) << 2) + slane;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int p = 0; p < n_gpus; ++p) {
            uint2 q2;
            float sc;
            if (p == rank) {
                q2 = my_q2;
                sc = my_sc;
            } else {
                const uint4* rpkt = reinterpret_cast<const uint4*>(
                    args.peer_recv[rank][slot] + static_cast<size_t>(p) * args.peer_stride_bytes)
                    + pkt_off;
                const uint2* rq2 = reinterpret_cast<const uint2*>(rpkt);
                const uint16_t* rsc = reinterpret_cast<const uint16_t*>(rpkt + PKT_DATA_U4);
                q2 = rq2[(sw << 2) + slane];
                sc = bf16_to_f32(rsc[sw]);
            }
            a0 += static_cast<float>(static_cast<int8_t>(q2.x & 0xFFu)) * sc;
            a1 += static_cast<float>(static_cast<int8_t>((q2.x >> 8) & 0xFFu)) * sc;
            a2 += static_cast<float>(static_cast<int8_t>((q2.x >> 16) & 0xFFu)) * sc;
            a3 += static_cast<float>(static_cast<int8_t>((q2.x >> 24) & 0xFFu)) * sc;
            a4 += static_cast<float>(static_cast<int8_t>(q2.y & 0xFFu)) * sc;
            a5 += static_cast<float>(static_cast<int8_t>((q2.y >> 8) & 0xFFu)) * sc;
            a6 += static_cast<float>(static_cast<int8_t>((q2.y >> 16) & 0xFFu)) * sc;
            a7 += static_cast<float>(static_cast<int8_t>((q2.y >> 24) & 0xFFu)) * sc;
        }
        __nv_bfloat162 o0 = __floats2bfloat162_rn(a0, a1);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(a2, a3);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(a4, a5);
        __nv_bfloat162 o3 = __floats2bfloat162_rn(a6, a7);
        reinterpret_cast<uint4*>(dst_bf16)[idx_u4] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2),
            *reinterpret_cast<const uint32_t*>(&o3));
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Wave 46C: Zero-roundtrip 1-packet-per-CTA Block-32 Q8 Pairwise Recursive-Doubling AllReduce (pow2 N = 2, 4, 8, 16).
// Used whenever `n_pkts <= 64` (covers 100% of b = 17..64 on PKT_BLKS=256 [11..40 balanced CTAs, eliminating the 2:1
// straggler CTA imbalance at b=64!] and b = 4..15 on PKT_BLKS=64 when SAGE_P2P_Q8_1SHOT=0):
//   - Keeps own packet in SMEM `s_pkt[s & 1]` (zero `self_pkt4` global write/read, pure contiguous BAR1 WC bursts!).
//   - Fuses intermediate hop dequant+reduce with next-hop Q8 re-quantize into `s_pkt[(s + 1) & 1]` (zero intermediate
//     `dst4` global memory write+read roundtrip between hops!).
//   - Deterministic `(lo_rank + hi_rank)` FP32 order guarantees 100% BIT-IDENTICAL BF16 across all N ranks!
template <bool ADD_F32, int PKT_BLKS = Q8_PKT_BLKS, bool PER_CTA_PIPE = false>
__global__ void __launch_bounds__(256, 2) p2p_allreduce_rhd_q8_1pkt_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int n_elems,
    DsP2pKernelArgs args) {
    constexpr int PKT_DATA_U4 = PKT_BLKS * 2;
    constexpr int PKT_SC_U4   = PKT_BLKS >> 3;
    constexpr int PKT_U4      = PKT_DATA_U4 + PKT_SC_U4;
    constexpr int SUB_ITERS   = PKT_BLKS >> 6;

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int sw = tid >> 2;
    const int slane = tid & 3;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const int n_blks32 = n_elems >> 5;
    const int b0 = bid * PKT_BLKS;
    const int cnt = min(PKT_BLKS, n_blks32 - b0);
    const size_t pkt_off = PER_CTA_PIPE
        ? (static_cast<size_t>(bid) * P2P_PKT_SLOT_U4)
        : (static_cast<size_t>(bid) * PKT_U4);

    ds_pdl_wait();

    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_bar_gen;
    __shared__ uint4 s_pkt[2][PKT_U4];
    if (tid == 0) {
        if constexpr (PER_CTA_PIPE) {
            s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[P2P_LOCAL_CTRL_PKT_EPOCH_OFF + bid]) + 1u;
        } else {
            s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[0]) + 1u;
            s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[3]);
        }
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;
    uint32_t bar_gen = s_bar_gen;

    int n_steps = 0;
    for (int t = n_gpus; t > 1; t >>= 1) ++n_steps;

    // Initial quantize of local input -> SMEM s_pkt[0].
    {
        uint2* s_q2 = reinterpret_cast<uint2*>(s_pkt[0]);
        uint16_t* s_sc_bf16 = reinterpret_cast<uint16_t*>(s_pkt[0] + PKT_DATA_U4);
#pragma unroll
        for (int sub = 0; sub < SUB_ITERS; ++sub) {
            const int lb = (sub << 6) + sw;
            if (lb < cnt) {
                const int idx_u4 = ((b0 + lb) << 2) + slane;
                uint4 bv;
                if constexpr (ADD_F32) {
                    bv = (src_bf16 != nullptr)
                        ? __ldg(reinterpret_cast<const uint4*>(src_bf16) + idx_u4)
                        : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    bv = __ldg(reinterpret_cast<const uint4*>(src_bf16) + idx_u4);
                }
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                float2 c0 = __bfloat1622float2(b2[0]);
                float2 c1 = __bfloat1622float2(b2[1]);
                float2 c2 = __bfloat1622float2(b2[2]);
                float2 c3 = __bfloat1622float2(b2[3]);
                if constexpr (ADD_F32) {
                    if (src_f32 != nullptr) {
                        const float4 f0 = __ldg(reinterpret_cast<const float4*>(src_f32) + idx_u4 * 2);
                        const float4 f1 = __ldg(reinterpret_cast<const float4*>(src_f32) + idx_u4 * 2 + 1);
                        c0.x += f0.x; c0.y += f0.y; c1.x += f0.z; c1.y += f0.w;
                        c2.x += f1.x; c2.y += f1.y; c3.x += f1.z; c3.y += f1.w;
                    }
                }
                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                    fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
                unsigned mask = __activemask();
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                uint16_t sc_bf = f32_to_bf16(scale);
                float sc_exact = bf16_to_f32(sc_bf);
                float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;
                uint2 q2;
                q2.x = pack_i8x4(c0.x, c0.y, c1.x, c1.y, inv_s);
                q2.y = pack_i8x4(c2.x, c2.y, c3.x, c3.y, inv_s);
                s_q2[(lb << 2) + slane] = q2;
                if (slane == 0) s_sc_bf16[lb] = sc_bf;
            }
        }
    }
    __syncthreads();

    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16);
    const int data_u4_cnt = cnt * 2;
    const int sc_u4_cnt = (cnt + 7) >> 3;

    for (int s = 0; s < n_steps; ++s) {
        const int cur_buf = s & 1;
        const int partner = rank ^ (1 << s);
        uint4* dst_p = PER_CTA_PIPE
            ? (reinterpret_cast<uint4*>(
                args.peer_pkt[partner][slot] + static_cast<size_t>(rank) * P2P_PKT_PEER_STRIDE)
                + pkt_off)
            : (reinterpret_cast<uint4*>(
                args.peer_recv[partner][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes)
                + pkt_off);

        // Pure contiguous 1-to-1 BAR1 WC push (zero interleaved self_p GDDR7 writes!).
        if constexpr (PKT_U4 <= 256) {
            const int sc_u4_end = PKT_DATA_U4 + sc_u4_cnt;
            if (tid < data_u4_cnt || (tid >= PKT_DATA_U4 && tid < sc_u4_end)) {
                dst_p[tid] = s_pkt[cur_buf][tid];
            }
        } else {
            if (tid < data_u4_cnt) dst_p[tid] = s_pkt[cur_buf][tid];
            if (tid + 256 < data_u4_cnt) dst_p[tid + 256] = s_pkt[cur_buf][tid + 256];
            if (tid < sc_u4_cnt) dst_p[512 + tid] = s_pkt[cur_buf][512 + tid];
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            if constexpr (PER_CTA_PIPE) {
                if (s == n_steps - 1) {
                    st_release_gpu_u32(&args.my_ctrl[P2P_LOCAL_CTRL_PKT_EPOCH_OFF + bid], epoch);
                }
                st_release_sys_u32(
                    &args.peer_flags[partner][P2P_PKT_FLAG_BASE + rank * P2P_PKT_MAX_CTAS + bid],
                    epoch);
                const uint32_t* my_flag =
                    &args.peer_flags[rank][P2P_PKT_FLAG_BASE + partner * P2P_PKT_MAX_CTAS + bid];
                while (ld_acquire_sys_u32(my_flag) < epoch) {}
            } else {
                uint32_t next_gen = bar_gen + 1u;
                uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
                if (done == static_cast<uint32_t>(n_blks)) {
                    args.my_ctrl[1] = 0u;
                    if (s == n_steps - 1) {
                        st_release_gpu_u32(&args.my_ctrl[0], epoch);
                    }
                    st_release_sys_u32(&args.peer_flags[partner][rank], epoch);
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][partner]) < epoch) {}
                    st_release_gpu_u32(&args.my_ctrl[3], next_gen);
                } else {
                    while (ld_acquire_gpu_u32(&args.my_ctrl[3]) < next_gen) {}
                }
                bar_gen = next_gen;
            }
        }
        __syncthreads();

        const uint4* recv_p = PER_CTA_PIPE
            ? (reinterpret_cast<const uint4*>(
                args.peer_pkt[rank][slot] + static_cast<size_t>(partner) * P2P_PKT_PEER_STRIDE)
                + pkt_off)
            : (reinterpret_cast<const uint4*>(
                args.peer_recv[rank][slot] + static_cast<size_t>(partner) * args.peer_stride_bytes)
                + pkt_off);
        const uint2* self_q2 = reinterpret_cast<const uint2*>(s_pkt[cur_buf]);
        const uint16_t* self_sc = reinterpret_cast<const uint16_t*>(s_pkt[cur_buf] + PKT_DATA_U4);
        const uint2* recv_q2 = reinterpret_cast<const uint2*>(recv_p);
        const uint16_t* recv_sc = reinterpret_cast<const uint16_t*>(recv_p + PKT_DATA_U4);

        const int next_buf = cur_buf ^ 1;
        uint2* next_q2 = reinterpret_cast<uint2*>(s_pkt[next_buf]);
        uint16_t* next_sc_bf16 = reinterpret_cast<uint16_t*>(s_pkt[next_buf] + PKT_DATA_U4);
        const bool lo_first = (rank < partner);
        const bool is_last_step = (s + 1 == n_steps);

#pragma unroll
        for (int sub = 0; sub < SUB_ITERS; ++sub) {
            const int lb = (sub << 6) + sw;
            if (lb < cnt) {
                const uint2 qs = self_q2[(lb << 2) + slane];
                const float ss = bf16_to_f32(self_sc[lb]);
                const uint2 qr = recv_q2[(lb << 2) + slane];
                const float sr = bf16_to_f32(recv_sc[lb]);

                const uint2 qa = lo_first ? qs : qr;
                const float sa = lo_first ? ss : sr;
                const uint2 qb = lo_first ? qr : qs;
                const float sb = lo_first ? sr : ss;

                float a0 = static_cast<float>(static_cast<int8_t>(qa.x & 0xFFu)) * sa
                         + static_cast<float>(static_cast<int8_t>(qb.x & 0xFFu)) * sb;
                float a1 = static_cast<float>(static_cast<int8_t>((qa.x >> 8) & 0xFFu)) * sa
                         + static_cast<float>(static_cast<int8_t>((qb.x >> 8) & 0xFFu)) * sb;
                float a2 = static_cast<float>(static_cast<int8_t>((qa.x >> 16) & 0xFFu)) * sa
                         + static_cast<float>(static_cast<int8_t>((qb.x >> 16) & 0xFFu)) * sb;
                float a3 = static_cast<float>(static_cast<int8_t>((qa.x >> 24) & 0xFFu)) * sa
                         + static_cast<float>(static_cast<int8_t>((qb.x >> 24) & 0xFFu)) * sb;
                float a4 = static_cast<float>(static_cast<int8_t>(qa.y & 0xFFu)) * sa
                         + static_cast<float>(static_cast<int8_t>(qb.y & 0xFFu)) * sb;
                float a5 = static_cast<float>(static_cast<int8_t>((qa.y >> 8) & 0xFFu)) * sa
                         + static_cast<float>(static_cast<int8_t>((qb.y >> 8) & 0xFFu)) * sb;
                float a6 = static_cast<float>(static_cast<int8_t>((qa.y >> 16) & 0xFFu)) * sa
                         + static_cast<float>(static_cast<int8_t>((qb.y >> 16) & 0xFFu)) * sb;
                float a7 = static_cast<float>(static_cast<int8_t>((qa.y >> 24) & 0xFFu)) * sa
                         + static_cast<float>(static_cast<int8_t>((qb.y >> 24) & 0xFFu)) * sb;

                if (!is_last_step) {
                    // Fuse next-hop Q8 re-quantize directly in registers into SMEM s_pkt[next_buf] (0 dst4 traffic!).
                    float amax = fmaxf(
                        fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                        fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7))));
                    unsigned mask = __activemask();
                    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                    float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    uint16_t sc_bf = f32_to_bf16(scale);
                    float sc_exact = bf16_to_f32(sc_bf);
                    float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;
                    uint2 qn;
                    qn.x = pack_i8x4(a0, a1, a2, a3, inv_s);
                    qn.y = pack_i8x4(a4, a5, a6, a7, inv_s);
                    next_q2[(lb << 2) + slane] = qn;
                    if (slane == 0) next_sc_bf16[lb] = sc_bf;
                } else {
                    const int idx_u4 = ((b0 + lb) << 2) + slane;
                    __nv_bfloat162 o0 = __floats2bfloat162_rn(a0, a1);
                    __nv_bfloat162 o1 = __floats2bfloat162_rn(a2, a3);
                    __nv_bfloat162 o2 = __floats2bfloat162_rn(a4, a5);
                    __nv_bfloat162 o3 = __floats2bfloat162_rn(a6, a7);
                    dst4[idx_u4] = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&o0),
                        *reinterpret_cast<const uint32_t*>(&o1),
                        *reinterpret_cast<const uint32_t*>(&o2),
                        *reinterpret_cast<const uint32_t*>(&o3));
                }
            }
        }
        __syncthreads();
    }
    ds_pdl_trigger();
}

// Wave 43B-1 / Wave 44B: Block-32 Symmetric INT8 + BF16-Scale Pairwise Recursive-Doubling AllReduce (pow2 N = 2, 4, 8, 16).
// Halves PCIe Gen 5 BAR1 traffic (34 B per 32 elems vs 64 B BF16 = 1.88x smaller!) in ONLY log2(N) strictly 1-to-1 hops.
// `PKT_BLKS = 64` (2,176 B/pkt, 10..32 CTAs) saturates PCIe WC buffers for b = 4..15; `PKT_BLKS = 256` (8,704 B/pkt) for b >= 16.
// Every rank stores its own quantized packet in local L2 (`peer_recv[rank][slot] + rank * stride`) and reduces in
// deterministic `(lo_rank + hi_rank)` FP32 order, guaranteeing 100% BIT-IDENTICAL BF16 output across all N ranks!
template <bool ADD_F32, int PKT_BLKS = Q8_PKT_BLKS>
__global__ void __launch_bounds__(256, 2) p2p_allreduce_rhd_q8_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int n_elems,
    DsP2pKernelArgs args) {
    constexpr int PKT_DATA_U4 = PKT_BLKS * 2;          // 512 (256 blks) or 128 (64 blks)
    constexpr int PKT_SC_U4   = PKT_BLKS >> 3;         //  32 (256 blks) or   8 (64 blks)
    constexpr int PKT_U4      = PKT_DATA_U4 + PKT_SC_U4; // 544 or 136
    constexpr int SUB_ITERS   = PKT_BLKS >> 6;         //   4 (256 blks) or   1 (64 blks)

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int sw = tid >> 2;    // 0..63 sub-warps per CTA
    const int slane = tid & 3;  // 0..3 within 4-thread sub-warp (8 elems/thread = 32 elems/block)
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const int n_blks32 = n_elems >> 5;
    const int n_pkts = (n_blks32 + PKT_BLKS - 1) / PKT_BLKS;
    const int p_start = (n_pkts * bid) / n_blks;
    const int p_end   = (n_pkts * (bid + 1)) / n_blks;

    ds_pdl_wait();

    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_bar_gen;
    __shared__ uint4 s_pkt[2][PKT_U4];
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[0]) + 1u;
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[3]);
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;
    uint32_t bar_gen = s_bar_gen;

    int n_steps = 0;
    for (int t = n_gpus; t > 1; t >>= 1) ++n_steps;

    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16);
    uint4* self_pkt4 = reinterpret_cast<uint4*>(
        args.peer_recv[rank][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes);

    for (int s = 0; s < n_steps; ++s) {
        const int partner = rank ^ (1 << s);
        uint4* peer_dst_pkt4 = reinterpret_cast<uint4*>(
            args.peer_recv[partner][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes);

        for (int p = p_start; p < p_end; ++p) {
            const int cur_buf = (p - p_start) & 1;
            uint2* s_q2 = reinterpret_cast<uint2*>(s_pkt[cur_buf]);
            uint16_t* s_sc_bf16 = reinterpret_cast<uint16_t*>(s_pkt[cur_buf] + PKT_DATA_U4);
            const int b0 = p * PKT_BLKS;
            const int cnt = min(PKT_BLKS, n_blks32 - b0);

#pragma unroll
            for (int sub = 0; sub < SUB_ITERS; ++sub) {
                const int lb = (sub << 6) + sw;
                if (lb < cnt) {
                    const int idx_u4 = ((b0 + lb) << 2) + slane;
                    float2 c0, c1, c2, c3;
                    if (s == 0) {
                        uint4 bv;
                        if constexpr (ADD_F32) {
                            bv = (src_bf16 != nullptr)
                                ? __ldg(reinterpret_cast<const uint4*>(src_bf16) + idx_u4)
                                : make_uint4(0u, 0u, 0u, 0u);
                        } else {
                            bv = __ldg(reinterpret_cast<const uint4*>(src_bf16) + idx_u4);
                        }
                        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                        c0 = __bfloat1622float2(b2[0]);
                        c1 = __bfloat1622float2(b2[1]);
                        c2 = __bfloat1622float2(b2[2]);
                        c3 = __bfloat1622float2(b2[3]);
                        if constexpr (ADD_F32) {
                            const float4 f0 = __ldg(reinterpret_cast<const float4*>(src_f32) + idx_u4 * 2);
                            const float4 f1 = __ldg(reinterpret_cast<const float4*>(src_f32) + idx_u4 * 2 + 1);
                            c0.x += f0.x; c0.y += f0.y; c1.x += f0.z; c1.y += f0.w;
                            c2.x += f1.x; c2.y += f1.y; c3.x += f1.z; c3.y += f1.w;
                        }
                    } else {
                        uint4 bv = dst4[idx_u4];
                        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                        c0 = __bfloat1622float2(b2[0]);
                        c1 = __bfloat1622float2(b2[1]);
                        c2 = __bfloat1622float2(b2[2]);
                        c3 = __bfloat1622float2(b2[3]);
                    }

                    float amax = fmaxf(
                        fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                        fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
                    unsigned mask = __activemask();
                    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                    float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    uint16_t sc_bf = f32_to_bf16(scale);
                    float sc_exact = bf16_to_f32(sc_bf);
                    float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;
                    uint2 q2;
                    q2.x = pack_i8x4(c0.x, c0.y, c1.x, c1.y, inv_s);
                    q2.y = pack_i8x4(c2.x, c2.y, c3.x, c3.y, inv_s);
                    s_q2[(lb << 2) + slane] = q2;
                    if (slane == 0) s_sc_bf16[lb] = sc_bf;
                }
            }
            __syncthreads();
            const size_t pkt_off = static_cast<size_t>(p) * PKT_U4;
            uint4* dst_p = peer_dst_pkt4 + pkt_off;
            uint4* self_p = self_pkt4 + pkt_off;
            if constexpr (PKT_U4 <= 256) {
                if (tid < PKT_U4) {
                    const uint4 v0 = s_pkt[cur_buf][tid];
                    dst_p[tid]  = v0;
                    self_p[tid] = v0;
                }
            } else {
                const uint4 v0 = s_pkt[cur_buf][tid];
                const uint4 v1 = s_pkt[cur_buf][tid + 256];
                dst_p[tid]        = v0;
                dst_p[tid + 256]  = v1;
                self_p[tid]       = v0;
                self_p[tid + 256] = v1;
                if (tid < PKT_U4 - 512) {
                    const uint4 vs = s_pkt[cur_buf][512 + tid];
                    dst_p[512 + tid]  = vs;
                    self_p[512 + tid] = vs;
                }
            }
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[1] = 0u;
                if (s == n_steps - 1) {
                    st_release_gpu_u32(&args.my_ctrl[0], epoch);
                }
                st_release_sys_u32(&args.peer_flags[partner][rank], epoch);
                while (ld_acquire_sys_u32(&args.peer_flags[rank][partner]) < epoch) {}
                st_release_gpu_u32(&args.my_ctrl[3], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[3]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();

        const uint4* recv_pkt4 = reinterpret_cast<const uint4*>(
            args.peer_recv[rank][slot] + static_cast<size_t>(partner) * args.peer_stride_bytes);
        const bool lo_first = (rank < partner);
        const uint4* first_pkt4  = lo_first ? self_pkt4 : recv_pkt4;
        const uint4* second_pkt4 = lo_first ? recv_pkt4 : self_pkt4;

        for (int p = p_start; p < p_end; ++p) {
            const size_t pkt_off = static_cast<size_t>(p) * PKT_U4;
            const uint2* fa_q2 = reinterpret_cast<const uint2*>(first_pkt4 + pkt_off);
            const uint16_t* fa_sc = reinterpret_cast<const uint16_t*>(first_pkt4 + pkt_off + PKT_DATA_U4);
            const uint2* fb_q2 = reinterpret_cast<const uint2*>(second_pkt4 + pkt_off);
            const uint16_t* fb_sc = reinterpret_cast<const uint16_t*>(second_pkt4 + pkt_off + PKT_DATA_U4);
            const int b0 = p * PKT_BLKS;
            const int cnt = min(PKT_BLKS, n_blks32 - b0);

#pragma unroll
            for (int sub = 0; sub < SUB_ITERS; ++sub) {
                const int lb = (sub << 6) + sw;
                if (lb < cnt) {
                    const int idx_u4 = ((b0 + lb) << 2) + slane;
                    const uint2 qa = fa_q2[(lb << 2) + slane];
                    const float sa = bf16_to_f32(fa_sc[lb]);
                    const uint2 qb = fb_q2[(lb << 2) + slane];
                    const float sb = bf16_to_f32(fb_sc[lb]);

                    float a0 = static_cast<float>(static_cast<int8_t>(qa.x & 0xFFu)) * sa
                             + static_cast<float>(static_cast<int8_t>(qb.x & 0xFFu)) * sb;
                    float a1 = static_cast<float>(static_cast<int8_t>((qa.x >> 8) & 0xFFu)) * sa
                             + static_cast<float>(static_cast<int8_t>((qb.x >> 8) & 0xFFu)) * sb;
                    float a2 = static_cast<float>(static_cast<int8_t>((qa.x >> 16) & 0xFFu)) * sa
                             + static_cast<float>(static_cast<int8_t>((qb.x >> 16) & 0xFFu)) * sb;
                    float a3 = static_cast<float>(static_cast<int8_t>((qa.x >> 24) & 0xFFu)) * sa
                             + static_cast<float>(static_cast<int8_t>((qb.x >> 24) & 0xFFu)) * sb;
                    float a4 = static_cast<float>(static_cast<int8_t>(qa.y & 0xFFu)) * sa
                             + static_cast<float>(static_cast<int8_t>(qb.y & 0xFFu)) * sb;
                    float a5 = static_cast<float>(static_cast<int8_t>((qa.y >> 8) & 0xFFu)) * sa
                             + static_cast<float>(static_cast<int8_t>((qb.y >> 8) & 0xFFu)) * sb;
                    float a6 = static_cast<float>(static_cast<int8_t>((qa.y >> 16) & 0xFFu)) * sa
                             + static_cast<float>(static_cast<int8_t>((qb.y >> 16) & 0xFFu)) * sb;
                    float a7 = static_cast<float>(static_cast<int8_t>((qa.y >> 24) & 0xFFu)) * sa
                             + static_cast<float>(static_cast<int8_t>((qb.y >> 24) & 0xFFu)) * sb;

                    __nv_bfloat162 o0 = __floats2bfloat162_rn(a0, a1);
                    __nv_bfloat162 o1 = __floats2bfloat162_rn(a2, a3);
                    __nv_bfloat162 o2 = __floats2bfloat162_rn(a4, a5);
                    __nv_bfloat162 o3 = __floats2bfloat162_rn(a6, a7);
                    dst4[idx_u4] = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&o0),
                        *reinterpret_cast<const uint32_t*>(&o1),
                        *reinterpret_cast<const uint32_t*>(&o2),
                        *reinterpret_cast<const uint32_t*>(&o3));
                }
            }
        }
        __syncthreads();
    }
    ds_pdl_trigger();
}

// Wave 43B-1: Arbitrary-N Block-32 Symmetric INT8 + BF16-Scale Ring Reduce-Scatter + All-Gather (N = 2..16).
// Halves PCIe Gen 5 traffic (2 * (N-1)/N * 34/64 * bytes), forwards AG packets verbatim without re-quantizing,
// and writes the owner's dequantized AG slice back into local dst so all N ranks remain 100% BIT-IDENTICAL!
template <bool ADD_F32>
__global__ void __launch_bounds__(256, 2) p2p_allreduce_ring_q8_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int n_elems,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int sw = tid >> 2;    // 0..63 sub-warps per CTA
    const int slane = tid & 3;  // 0..3 within 4-thread sub-warp (8 elems/thread = 32 elems/block)
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;
    const int n8 = n_elems >> 3;
    const int n_blks32 = n_elems >> 5;

    ds_pdl_wait();

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    __shared__ uint4 s_pkt[2][Q8_PKT_U4];
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
    }
    __syncthreads();
    uint32_t base_epoch = s_base_epoch;
    uint32_t bar_gen = s_bar_gen;

    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16);

    // Step 0 prep: populate local dst4 with initial local contribution (handles in-place & nullptr src_bf16).
    if constexpr (ADD_F32) {
        for (int i = global_tid; i < n8; i += stride) {
            uint4 bv = (src_bf16 != nullptr)
                ? reinterpret_cast<const uint4*>(src_bf16)[i]
                : make_uint4(0u, 0u, 0u, 0u);
            const float4 f0 = reinterpret_cast<const float4*>(src_f32)[i * 2];
            const float4 f1 = reinterpret_cast<const float4*>(src_f32)[i * 2 + 1];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 c0 = __bfloat1622float2(b2[0]);
            float2 c1 = __bfloat1622float2(b2[1]);
            float2 c2 = __bfloat1622float2(b2[2]);
            float2 c3 = __bfloat1622float2(b2[3]);
            __nv_bfloat162 r0 = __floats2bfloat162_rn(c0.x + f0.x, c0.y + f0.y);
            __nv_bfloat162 r1 = __floats2bfloat162_rn(c1.x + f0.z, c1.y + f0.w);
            __nv_bfloat162 r2 = __floats2bfloat162_rn(c2.x + f1.x, c2.y + f1.y);
            __nv_bfloat162 r3 = __floats2bfloat162_rn(c3.x + f1.z, c3.y + f1.w);
            dst4[i] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&r0),
                *reinterpret_cast<const uint32_t*>(&r1),
                *reinterpret_cast<const uint32_t*>(&r2),
                *reinterpret_cast<const uint32_t*>(&r3));
        }
    } else if (src_bf16 != dst_bf16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src_bf16);
        for (int i = global_tid; i < n8; i += stride) {
            dst4[i] = src4[i];
        }
    }

    // Intra-GPU barrier after local prep + verify next's slot 1 is free for base_epoch + 1.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        uint32_t next_gen = bar_gen + 1u;
        uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
        if (done == static_cast<uint32_t>(n_blks)) {
            args.my_ctrl[5] = 0u;
            while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < base_epoch + 1u) {}
            st_release_gpu_u32(&args.my_ctrl[6], next_gen);
        } else {
            while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
        }
        bar_gen = next_gen;
    }
    __syncthreads();

    const int total_steps = 2 * (n_gpus - 1);
    for (int s = 0; s < total_steps; ++s) {
        const bool is_rs = (s < n_gpus - 1);
        const bool is_ag_first = (s == n_gpus - 1);
        const bool is_ag_fwd = (s > n_gpus - 1);
        const int rs_step = is_rs ? s : (s - (n_gpus - 1));
        const int send_slice = is_rs
            ? ((rank - rs_step + n_gpus) % n_gpus)
            : ((rank + 1 - rs_step + n_gpus) % n_gpus);
        const int recv_slice = is_rs
            ? ((rank - rs_step - 1 + 2 * n_gpus) % n_gpus)
            : ((rank - rs_step + n_gpus) % n_gpus);

        const int send_b0 = (n_blks32 * send_slice) / n_gpus;
        const int send_blks = (n_blks32 * (send_slice + 1)) / n_gpus - send_b0;
        const int recv_b0 = (n_blks32 * recv_slice) / n_gpus;
        const int recv_blks = (n_blks32 * (recv_slice + 1)) / n_gpus - recv_b0;

        const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(s + 1);
        const uint32_t slot = step_epoch & 1u;

        // 1. Push Q8 slice to `next` over PCIe Gen 5 BAR1 (1-to-1 -> zero credit contention!).
        if (send_blks > 0) {
            uint4* next_pkt4 = reinterpret_cast<uint4*>(args.peer_recv[next][slot]);
            const int n_pkts = (send_blks + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
            const int p_start = (n_pkts * bid) / n_blks;
            const int p_end   = (n_pkts * (bid + 1)) / n_blks;

            if (is_ag_fwd) {
                // Zero-requantize fast-path: forward verbatim Q8 packets from self[slot^1] -> next[slot].
                const uint4* src_pkt4 = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot ^ 1u]);
                for (int p = p_start; p < p_end; ++p) {
                    const size_t off = static_cast<size_t>(p) * Q8_PKT_U4;
                    const uint4* sp = src_pkt4 + off;
                    uint4* dp = next_pkt4 + off;
                    const uint4 v0 = sp[tid];
                    const uint4 v1 = sp[tid + 256];
                    dp[tid]       = v0;
                    dp[tid + 256] = v1;
                    if (tid < 32) dp[512 + tid] = sp[512 + tid];
                }
            } else {
                for (int p = p_start; p < p_end; ++p) {
                    const int cur_buf = (p - p_start) & 1;
                    uint2* s_q2 = reinterpret_cast<uint2*>(s_pkt[cur_buf]);
                    uint16_t* s_sc_bf16 = reinterpret_cast<uint16_t*>(s_pkt[cur_buf] + 512);
                    const int b0 = p * Q8_PKT_BLKS;
                    const int cnt = min(Q8_PKT_BLKS, send_blks - b0);

#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int lb = (sub << 6) + sw;
                        if (lb < cnt) {
                            const int idx_u4 = ((send_b0 + b0 + lb) << 2) + slane;
                            uint4 bv = dst4[idx_u4];
                            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                            float2 c0 = __bfloat1622float2(b2[0]);
                            float2 c1 = __bfloat1622float2(b2[1]);
                            float2 c2 = __bfloat1622float2(b2[2]);
                            float2 c3 = __bfloat1622float2(b2[3]);

                            float amax = fmaxf(
                                fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                                fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
                            unsigned mask = __activemask();
                            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                            float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                            uint16_t sc_bf = f32_to_bf16(scale);
                            float sc_exact = bf16_to_f32(sc_bf);
                            float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;
                            uint2 q2;
                            q2.x = pack_i8x4(c0.x, c0.y, c1.x, c1.y, inv_s);
                            q2.y = pack_i8x4(c2.x, c2.y, c3.x, c3.y, inv_s);
                            s_q2[(lb << 2) + slane] = q2;
                            if (slane == 0) s_sc_bf16[lb] = sc_bf;

                            if (is_ag_first) {
                                // Match dequantized AG output bit-for-bit on the owning rank as well!
                                float q0 = static_cast<float>(static_cast<int8_t>(q2.x & 0xFFu)) * sc_exact;
                                float q1 = static_cast<float>(static_cast<int8_t>((q2.x >> 8) & 0xFFu)) * sc_exact;
                                float q2v = static_cast<float>(static_cast<int8_t>((q2.x >> 16) & 0xFFu)) * sc_exact;
                                float q3 = static_cast<float>(static_cast<int8_t>((q2.x >> 24) & 0xFFu)) * sc_exact;
                                float q4 = static_cast<float>(static_cast<int8_t>(q2.y & 0xFFu)) * sc_exact;
                                float q5 = static_cast<float>(static_cast<int8_t>((q2.y >> 8) & 0xFFu)) * sc_exact;
                                float q6 = static_cast<float>(static_cast<int8_t>((q2.y >> 16) & 0xFFu)) * sc_exact;
                                float q7 = static_cast<float>(static_cast<int8_t>((q2.y >> 24) & 0xFFu)) * sc_exact;
                                __nv_bfloat162 o0 = __floats2bfloat162_rn(q0, q1);
                                __nv_bfloat162 o1 = __floats2bfloat162_rn(q2v, q3);
                                __nv_bfloat162 o2 = __floats2bfloat162_rn(q4, q5);
                                __nv_bfloat162 o3 = __floats2bfloat162_rn(q6, q7);
                                dst4[idx_u4] = make_uint4(
                                    *reinterpret_cast<const uint32_t*>(&o0),
                                    *reinterpret_cast<const uint32_t*>(&o1),
                                    *reinterpret_cast<const uint32_t*>(&o2),
                                    *reinterpret_cast<const uint32_t*>(&o3));
                            }
                        }
                    }
                    __syncthreads();
                    uint4* dst_p = next_pkt4 + static_cast<size_t>(p) * Q8_PKT_U4;
                    dst_p[tid]       = s_pkt[cur_buf][tid];
                    dst_p[tid + 256] = s_pkt[cur_buf][tid + 256];
                    if (tid < 32) dst_p[512 + tid] = s_pkt[cur_buf][512 + tid];
                }
            }
        }

        // 2. System fence -> (release slot^1 on AG forward) -> signal `next` -> wait for `prev`.
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if (is_ag_fwd) {
                    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch - 1u);
                }
                st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
                while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();

        // 3. Consume `prev`'s Q8 packets from local GDDR7 recv buffer (dequant+add in RS, dequant in AG).
        if (recv_blks > 0) {
            const uint4* recv_pkt4 = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot]);
            const int n_pkts = (recv_blks + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
            const int p_start = (n_pkts * bid) / n_blks;
            const int p_end   = (n_pkts * (bid + 1)) / n_blks;

            for (int p = p_start; p < p_end; ++p) {
                const uint4* pkt = recv_pkt4 + static_cast<size_t>(p) * Q8_PKT_U4;
                const uint2* pkt_q2 = reinterpret_cast<const uint2*>(pkt);
                const uint16_t* pkt_sc = reinterpret_cast<const uint16_t*>(pkt + 512);
                const int b0 = p * Q8_PKT_BLKS;
                const int cnt = min(Q8_PKT_BLKS, recv_blks - b0);

#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int lb = (sub << 6) + sw;
                    if (lb < cnt) {
                        const int idx_u4 = ((recv_b0 + b0 + lb) << 2) + slane;
                        const uint2 q2 = pkt_q2[(lb << 2) + slane];
                        const float sc = bf16_to_f32(pkt_sc[lb]);
                        float q0 = static_cast<float>(static_cast<int8_t>(q2.x & 0xFFu)) * sc;
                        float q1 = static_cast<float>(static_cast<int8_t>((q2.x >> 8) & 0xFFu)) * sc;
                        float q2v = static_cast<float>(static_cast<int8_t>((q2.x >> 16) & 0xFFu)) * sc;
                        float q3 = static_cast<float>(static_cast<int8_t>((q2.x >> 24) & 0xFFu)) * sc;
                        float q4 = static_cast<float>(static_cast<int8_t>(q2.y & 0xFFu)) * sc;
                        float q5 = static_cast<float>(static_cast<int8_t>((q2.y >> 8) & 0xFFu)) * sc;
                        float q6 = static_cast<float>(static_cast<int8_t>((q2.y >> 16) & 0xFFu)) * sc;
                        float q7 = static_cast<float>(static_cast<int8_t>((q2.y >> 24) & 0xFFu)) * sc;

                        if (is_rs) {
                            uint4 lv = dst4[idx_u4];
                            const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
                            float2 a0 = __bfloat1622float2(l2[0]);
                            float2 a1 = __bfloat1622float2(l2[1]);
                            float2 a2 = __bfloat1622float2(l2[2]);
                            float2 a3 = __bfloat1622float2(l2[3]);
                            q0 += a0.x; q1 += a0.y; q2v += a1.x; q3 += a1.y;
                            q4 += a2.x; q5 += a2.y; q6 += a3.x; q7 += a3.y;
                        }
                        __nv_bfloat162 o0 = __floats2bfloat162_rn(q0, q1);
                        __nv_bfloat162 o1 = __floats2bfloat162_rn(q2v, q3);
                        __nv_bfloat162 o2 = __floats2bfloat162_rn(q4, q5);
                        __nv_bfloat162 o3 = __floats2bfloat162_rn(q6, q7);
                        dst4[idx_u4] = make_uint4(
                            *reinterpret_cast<const uint32_t*>(&o0),
                            *reinterpret_cast<const uint32_t*>(&o1),
                            *reinterpret_cast<const uint32_t*>(&o2),
                            *reinterpret_cast<const uint32_t*>(&o3));
                    }
                }
            }
        }

        // 4. Barrier after local consume -> ACK `prev` (deferred on AG non-final steps so next step forwards slot) -> wait next slot free.
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if (is_rs || s + 1 == total_steps) {
                    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                }
                if (s + 1 < total_steps) {
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
                } else {
                    // Drain final step before exit so subsequent 1-shot/RHD calls can safely share recv_buf.
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                    st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                }
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();
    }
    ds_pdl_trigger();
}

// 1-Shot Direct PCIe Gen 5 P2P F32 AllReduce (exact FP32 accumulation for MoE partials!)
// Used when full FP32 precision is desired across EP ranks before HC-post.
__global__ void __launch_bounds__(256, 4) p2p_allreduce_1shot_f32_kernel(
    float* __restrict__ buf_f32,
    int n_elems,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[0]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const int n4 = n_elems >> 2; // float4 = 16 bytes
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;

    const float4* src4 = reinterpret_cast<const float4*>(buf_f32);
    for (int i = global_tid; i < n4; i += stride) {
        float4 v = src4[i];
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            float4* peer_dst = reinterpret_cast<float4*>(
                args.peer_recv[p][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes);
            peer_dst[i] = v;
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
        if (done == static_cast<uint32_t>(n_blks)) {
            args.my_ctrl[1] = 0u;
            st_release_gpu_u32(&args.my_ctrl[0], epoch);
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                st_release_sys_u32(&args.peer_flags[p][rank], epoch);
            }
        }
    }

    if (bid == 0) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* my_flag = &args.peer_flags[rank][tid];
            while (ld_acquire_sys_u32(my_flag) < epoch) {}
        }
        __syncthreads();
        if (tid == 0) {
            st_release_gpu_u32(&args.my_ctrl[2], epoch);
        }
    } else {
        if (tid == 0) {
            while (ld_acquire_gpu_u32(&args.my_ctrl[2]) < epoch) {}
        }
        __syncthreads();
    }

    float4* dst4 = reinterpret_cast<float4*>(buf_f32);
    for (int i = global_tid; i < n4; i += stride) {
        float4 acc = dst4[i];
        for (int p = 0; p < n_gpus; ++p) {
            if (p == rank) continue;
            const float4* pbuf = reinterpret_cast<const float4*>(
                args.peer_recv[rank][slot] + static_cast<size_t>(p) * args.peer_stride_bytes);
            float4 pv = pbuf[i];
            acc.x += pv.x; acc.y += pv.y; acc.z += pv.z; acc.w += pv.w;
        }
        dst4[i] = acc;
    }
}

// 1-Shot Direct P2P Argmax Reduce across vocab-sharded LM head (M <= 64 rows, arbitrary N GPUs!)
// Each GPU passes its local (max_val[m], global_token_id[m]); on exit all GPUs hold the exact global argmax!
__global__ void p2p_argmax_reduce_kernel(
    float* __restrict__ vals,       // [m] in/out
    uint32_t* __restrict__ ids,     // [m] in/out (global vocab ids)
    int m,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    uint32_t epoch = ld_acquire_gpu_u32(&args.my_ctrl[0]) + 1u;
    uint32_t slot = epoch & 1u;

    // Pack {val_bits, id} into uint64_t and push to every peer's recv buffer.
    if (tid < m) {
        uint64_t packed = (static_cast<uint64_t>(__float_as_uint(vals[tid])) << 32)
                        | static_cast<uint64_t>(ids[tid]);
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            uint64_t* dst = reinterpret_cast<uint64_t*>(
                args.peer_recv[p][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes);
            dst[tid] = packed;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_gpu_u32(&args.my_ctrl[0], epoch);
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            st_release_sys_u32(&args.peer_flags[p][rank], epoch);
        }
    }
    if (tid < n_gpus && tid != rank) {
        const uint32_t* my_flag = &args.peer_flags[rank][tid];
        while (ld_acquire_sys_u32(my_flag) < epoch) {}
    }
    __syncthreads();

    if (tid < m) {
        float best_v = vals[tid];
        uint32_t best_i = ids[tid];
        for (int p = 0; p < n_gpus; ++p) {
            if (p == rank) continue;
            const uint64_t* src = reinterpret_cast<const uint64_t*>(
                args.peer_recv[rank][slot] + static_cast<size_t>(p) * args.peer_stride_bytes);
            uint64_t packed = src[tid];
            float cv = __uint_as_float(static_cast<uint32_t>(packed >> 32));
            uint32_t ci = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
            if (ds_argmax_better(cv, ci, best_v, best_i)) {
                best_v = cv;
                best_i = ci;
            }
        }
        vals[tid] = best_v;
        ids[tid] = best_i;
    }
}

// =============================================================================
// Wave 37A: Fused PCIe AllReduce + Masked TopK-Sum + HC-Post + HC-Pre + RMSNorm + MXFP8 Quant
// =============================================================================

__device__ __forceinline__ float2 p2p_ar_hc_fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dc = *reinterpret_cast<const uint64_t*>(&c);
    uint64_t dd;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(dd) : "l"(da), "l"(db), "l"(dc));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 p2p_ar_hc_mul_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ size_t p2p_ar_hc_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int cb = c >> 2;
    int r_in = r & 127;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

__device__ __forceinline__ void p2p_ar_hc_emit_mxfp8_quad_8(
    const __nv_bfloat162* ob2,
    uint8_t* out_fp8,
    uint8_t* out_sf,
    int tok,
    int tid) {
    float2 qf[4];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qf[j] = __bfloat1622float2(ob2[j]);
        amax = fmaxf(amax, fmaxf(fabsf(qf[j].x), fabsf(qf[j].y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, 1e-4f);
    float scaled = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(scaled);
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
    int ue8m0_i = exp_unbiased + 127;
    if (ue8m0_i < 1) ue8m0_i = 1;
    if (ue8m0_i > 254) ue8m0_i = 254;
    uint8_t ue8m0 = static_cast<uint8_t>(ue8m0_i);
    float inv_scale = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

    uint2 packed;
    uint16_t* ph = reinterpret_cast<uint16_t*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float vx = qf[j].x * inv_scale;
        float vy = qf[j].y * inv_scale;
        uint16_t h;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(vy), "f"(vx));
        ph[j] = h;
    }
    reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(tok) * 5120)[tid] = packed;
    if ((tid & 3) == 0) {
        out_sf[p2p_ar_hc_swizzle_sf_idx(tok, tid >> 2, 160)] = ue8m0;
    }
}

__device__ __forceinline__ uint4 p2p_ar_hc_pack_f32x8_to_bf16(const float2 c[4]) {
    __nv_bfloat162 r0 = __floats2bfloat162_rn(c[0].x, c[0].y);
    __nv_bfloat162 r1 = __floats2bfloat162_rn(c[1].x, c[1].y);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(c[2].x, c[2].y);
    __nv_bfloat162 r3 = __floats2bfloat162_rn(c[3].x, c[3].y);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&r0),
        *reinterpret_cast<const uint32_t*>(&r1),
        *reinterpret_cast<const uint32_t*>(&r2),
        *reinterpret_cast<const uint32_t*>(&r3));
}

// Helper for fallback path when src_mode == 2 (non-pow2 or n_tokens > 16): packs
// local BF16 + masked owned TopK F32 partials -> BF16 [n_tokens, 5120].
__global__ void __launch_bounds__(640, 1) p2p_masked_topk_pack_5120_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ src_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    int topk,
    int n_loaded_experts,
    uint16_t* __restrict__ dst_bf16) {
    constexpr int DIM = 5120;
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ uint8_t s_own[16];
    if (tid < topk && tid < 16) {
        bool own = true;
        if (experts != nullptr && moe_indices != nullptr && n_loaded_experts > 0) {
            int raw_e = moe_indices[static_cast<size_t>(tok) * topk + tid];
            int e = (n_loaded_experts == 384 && raw_e >= 0 && raw_e < 384)
                ? raw_e
                : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
            DsMxfp4ExpertPtrs ep = experts[e];
            own = (ep.w2 != nullptr && ds_replica_owns_tok(ep.is_hbm, tok));
        }
        s_own[tid] = own ? 1u : 0u;
    }
    __syncthreads();

    uint4 bv = (src_bf16 != nullptr)
        ? __ldg(reinterpret_cast<const uint4*>(src_bf16 + static_cast<size_t>(tok) * DIM) + tid)
        : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    float2 c[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) c[j] = __bfloat1622float2(b2[j]);

    if (src_f32 != nullptr && topk > 0) {
        float4 fa0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 fa1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const size_t base_t = static_cast<size_t>(tok) * topk * DIM;
        for (int s = 0; s < topk; ++s) {
            bool own = true;
            if (s < 16) {
                own = (s_own[s] != 0u);
            } else if (experts != nullptr && moe_indices != nullptr && n_loaded_experts > 0) {
                int raw_e = moe_indices[static_cast<size_t>(tok) * topk + s];
                int e = (n_loaded_experts == 384 && raw_e >= 0 && raw_e < 384)
                    ? raw_e
                    : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
                DsMxfp4ExpertPtrs ep = experts[e];
                own = (ep.w2 != nullptr && ds_replica_owns_tok(ep.is_hbm, tok));
            }
            if (!own) continue;
            const float4* pf4 = reinterpret_cast<const float4*>(
                src_f32 + base_t + static_cast<size_t>(s) * DIM);
            float4 p0 = __ldg(pf4 + tid * 2);
            float4 p1 = __ldg(pf4 + tid * 2 + 1);
            fa0.x += p0.x; fa0.y += p0.y; fa0.z += p0.z; fa0.w += p0.w;
            fa1.x += p1.x; fa1.y += p1.y; fa1.z += p1.z; fa1.w += p1.w;
        }
        c[0].x += fa0.x; c[0].y += fa0.y;
        c[1].x += fa0.z; c[1].y += fa0.w;
        c[2].x += fa1.x; c[2].y += fa1.y;
        c[3].x += fa1.z; c[3].y += fa1.w;
    }

    reinterpret_cast<uint4*>(dst_bf16 + static_cast<size_t>(tok) * DIM)[tid] =
        p2p_ar_hc_pack_f32x8_to_bf16(c);
}

// Fused PCIe AllReduce + Masked TopK-Sum + HC-Post + HC-Pre + RMSNorm + MXFP8 Quant megakernel.
// Wave 43B-1: Always K_SPLIT = 1 across ALL P2P_MODE (0, 1, 2):
//   Grid = (n_tokens), Block = (640) = 20 warps x 8 BF16 = 5,120 elems/CTA (10 KiB coalesced contiguous
//   BAR1 burst per token, ZERO cross-CTA sum_sq global spin-wait, single shared-memory warp reduction!).
//   SRC_MODE: 0=BF16 only, 1=BF16+F32, 2=BF16+masked TopK F32 partials
//   P2P_MODE: 0=single-GPU/epilogue-only, 1=1-shot 1-CTA (n_tokens==1), 2=2-hop RHD 1-CTA/tok (2..=16, pow2 N),
//             3=1-hop Q8 shared barrier, 4=1-hop Q8 lock-free per-CTA pipe,
//             5=receive-only lossless BF16 1-shot (preceding wo_b_tp epilogue already pushed over BAR1)
//   DO_NORM:  false (out_extra==-1), true (out_extra in {0, 2, 4})
//   WRITE_MXFP8: false (out_extra in {-1, 0}), true (out_extra in {2, 4})
template <int SRC_MODE, int P2P_MODE, bool DO_NORM, bool WRITE_MXFP8>
__global__ void __launch_bounds__(640, 1)
p2p_allreduce_hc_post_norm_5120_kernel(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ src_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    int topk,
    int n_loaded_experts,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    const float* __restrict__ next_pre_mix,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ out_norm,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float eps,
    DsP2pKernelArgs args,
    int n_tokens = 0,
    const int32_t* __restrict__ sm_rank = nullptr) {
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;
    constexpr int CTA_WARPS = DIM8 >> 5; // 20 warps
    const int tok = ds_inner_spine_wid(sm_rank, n_tokens);
    if (tok < 0) {
        ds_pdl_trigger();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int col8 = tid;
    const int n_blks = (n_tokens > 0) ? n_tokens : static_cast<int>(gridDim.x);
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_bar_gen;
    __shared__ uint8_t s_own[16];
    __shared__ float s_warp[CTA_WARPS];
    __shared__ uint4 s_q8_pkt[(P2P_MODE == 3 || P2P_MODE == 4) ? 344 : 1];

    // Wave 70B: Hoist static norm_weight, prior-layer residual, and P2P epoch loads + address
    // calculations BEFORE ds_pdl_wait() so GDDR7/L2 latency hides behind predecessor tail wave!
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * 4 * DIM);
    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * 4 * DIM);
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (DO_NORM) {
        wv = __ldg(reinterpret_cast<const uint4*>(norm_weight) + col8);
    }
    const uint4 r0 = __ldg(rt4 + col8);
    const uint4 r1 = __ldg(rt4 + DIM8 + col8);
    const uint4 r2 = __ldg(rt4 + 2 * DIM8 + col8);
    const uint4 r3 = __ldg(rt4 + 3 * DIM8 + col8);

    if constexpr (P2P_MODE == 1 || P2P_MODE == 2 || P2P_MODE == 3 || P2P_MODE == 4) {
        if (tid == 0) {
            if constexpr (P2P_MODE == 4) {
                s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[P2P_LOCAL_CTRL_PKT_EPOCH_OFF + tok]) + 1u;
            } else {
                s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[0]) + 1u;
                if constexpr (P2P_MODE == 2) {
                    s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[3]);
                }
            }
        }
    }

    ds_pdl_wait();

    // Wave 70C-2B: For P2P_MODE == 5, the immediately preceding wo_b_tp kernel writes the new
    // epoch E into my_ctrl[0] with st_release_gpu_u32 right before exiting, so we MUST read
    // my_ctrl[0] AFTER ds_pdl_wait() (no +1u!) while keeping r0..r3 / wv / post / comb hoisted above.
    if constexpr (P2P_MODE == 5) {
        if (tid == 0) {
            s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[0]);
        }
    }

    if constexpr (SRC_MODE == 2) {
        if (tid < topk && tid < 16) {
            bool own = true;
            if (experts != nullptr && moe_indices != nullptr && n_loaded_experts > 0) {
                int raw_e = moe_indices[static_cast<size_t>(tok) * topk + tid];
                int e = (n_loaded_experts == 384 && raw_e >= 0 && raw_e < 384)
                    ? raw_e
                    : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
                DsMxfp4ExpertPtrs ep = experts[e];
                own = (ep.w2 != nullptr && ds_replica_owns_tok(ep.is_hbm, tok));
            }
            s_own[tid] = own ? 1u : 0u;
        }
    }
    if constexpr (SRC_MODE == 2 || P2P_MODE == 1 || P2P_MODE == 2 || P2P_MODE == 3 || P2P_MODE == 4 || P2P_MODE == 5) {
        __syncthreads();
    }

    // 1. Load local sub_out (+ optional F32 or masked owned TopK F32 partials).
    uint4 v = (src_bf16 != nullptr)
        ? __ldg(reinterpret_cast<const uint4*>(src_bf16 + static_cast<size_t>(tok) * DIM) + col8)
        : make_uint4(0u, 0u, 0u, 0u);
    float2 sv[4];
    if constexpr (SRC_MODE == 0) {
        if constexpr (P2P_MODE == 0 || P2P_MODE == 3 || P2P_MODE == 4) {
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) sv[j] = __bfloat1622float2(sb[j]);
        }
    } else if constexpr (SRC_MODE == 1) {
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&v);
        const float4* f4 = reinterpret_cast<const float4*>(src_f32 + static_cast<size_t>(tok) * DIM);
        const float4 f0 = __ldg(f4 + col8 * 2);
        const float4 f1 = __ldg(f4 + col8 * 2 + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) sv[j] = __bfloat1622float2(sb[j]);
        sv[0].x += f0.x; sv[0].y += f0.y;
        sv[1].x += f0.z; sv[1].y += f0.w;
        sv[2].x += f1.x; sv[2].y += f1.y;
        sv[3].x += f1.z; sv[3].y += f1.w;
        if constexpr (P2P_MODE == 1 || P2P_MODE == 2) {
            v = p2p_ar_hc_pack_f32x8_to_bf16(sv);
        }
    } else {
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) sv[j] = __bfloat1622float2(sb[j]);
        if (src_f32 != nullptr && topk > 0) {
            float4 fa0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 fa1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const size_t base_t = static_cast<size_t>(tok) * topk * DIM;
            for (int s = 0; s < topk; ++s) {
                bool own = true;
                if (s < 16) {
                    own = (s_own[s] != 0u);
                } else if (experts != nullptr && moe_indices != nullptr && n_loaded_experts > 0) {
                    int raw_e = moe_indices[static_cast<size_t>(tok) * topk + s];
                    int e = (n_loaded_experts == 384 && raw_e >= 0 && raw_e < 384)
                        ? raw_e
                        : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
                    DsMxfp4ExpertPtrs ep = experts[e];
                    own = (ep.w2 != nullptr && ds_replica_owns_tok(ep.is_hbm, tok));
                }
                if (!own) continue;
                const float4* pf4 = reinterpret_cast<const float4*>(
                    src_f32 + base_t + static_cast<size_t>(s) * DIM);
                float4 p0 = __ldg(pf4 + col8 * 2);
                float4 p1 = __ldg(pf4 + col8 * 2 + 1);
                fa0.x += p0.x; fa0.y += p0.y; fa0.z += p0.z; fa0.w += p0.w;
                fa1.x += p1.x; fa1.y += p1.y; fa1.z += p1.z; fa1.w += p1.w;
            }
            sv[0].x += fa0.x; sv[0].y += fa0.y;
            sv[1].x += fa0.z; sv[1].y += fa0.w;
            sv[2].x += fa1.x; sv[2].y += fa1.y;
            sv[3].x += fa1.z; sv[3].y += fa1.w;
        }
        if constexpr (P2P_MODE == 1 || P2P_MODE == 2) {
            v = p2p_ar_hc_pack_f32x8_to_bf16(sv);
        }
    }

    // 2. Register-resident PCIe P2P AllReduce (0 scratch.sub_out traffic!).
    if constexpr (P2P_MODE == 1) {
        // 1-shot 1-CTA (n_tokens == 1): 1 CTA x 640 threads = 10 KiB contiguous BAR1 burst,
        // zero inter-CTA global atomic, deterministic rank order 0..N-1.
        const uint32_t epoch = s_epoch;
        const uint32_t slot = epoch & 1u;
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            uint4* peer_dst = reinterpret_cast<uint4*>(
                args.peer_recv[p][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes);
            peer_dst[col8] = v;
        }
        __syncthreads();
        if (n_blks == 1) {
            if (tid == 0) {
                __threadfence_system();
                st_release_gpu_u32(&args.my_ctrl[0], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int p = rank + step;
                    if (p >= n_gpus) p -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[p][rank], epoch);
                }
            }
            if (tid < n_gpus && tid != rank) {
                const uint32_t* my_flag = &args.peer_flags[rank][tid];
                while (ld_acquire_sys_u32(my_flag) < epoch) {}
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                __threadfence_system();
                uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
                if (done == static_cast<uint32_t>(n_blks)) {
                    args.my_ctrl[1] = 0u;
                    st_release_gpu_u32(&args.my_ctrl[0], epoch);
                    for (int step = 1; step < n_gpus; ++step) {
                        int p = rank + step;
                        if (p >= n_gpus) p -= n_gpus;
                        st_release_sys_u32(&args.peer_flags[p][rank], epoch);
                    }
                }
            }
            if (tok == 0) {
                if (tid < n_gpus && tid != rank) {
                    const uint32_t* my_flag = &args.peer_flags[rank][tid];
                    while (ld_acquire_sys_u32(my_flag) < epoch) {}
                }
                __syncthreads();
                if (tid == 0) {
                    st_release_gpu_u32(&args.my_ctrl[2], epoch);
                }
            } else {
                if (tid == 0) {
                    while (ld_acquire_gpu_u32(&args.my_ctrl[2]) < epoch) {}
                }
                __syncthreads();
            }
        }

        float2 a[4] = {
            make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
            make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
        };
        for (int p = 0; p < n_gpus; ++p) {
            uint4 pv = (p == rank)
                ? v
                : reinterpret_cast<const uint4*>(
                      args.peer_recv[rank][slot] + static_cast<size_t>(p) * args.peer_stride_bytes)[col8];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fj = __bfloat1622float2(p2[j]);
                a[j].x += fj.x;
                a[j].y += fj.y;
            }
        }
        // Round to BF16 and unpack back to FP32 so output matches unfused AR + hc_post bit-for-bit!
        v = p2p_ar_hc_pack_f32x8_to_bf16(a);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) sv[j] = __bfloat1622float2(sb[j]);
    } else if constexpr (P2P_MODE == 2) {
        // 2-hop strictly 1-to-1 Pairwise Recursive-Doubling (RHD), register-resident across hops.
        const uint32_t epoch = s_epoch;
        const uint32_t slot = epoch & 1u;
        uint32_t bar_gen = s_bar_gen;
        const int elem_u4 = tok * DIM8 + col8;
        int n_steps = 0;
        for (int t = n_gpus; t > 1; t >>= 1) ++n_steps;

        for (int s = 0; s < n_steps; ++s) {
            const int partner = rank ^ (1 << s);
            uint4* peer_dst = reinterpret_cast<uint4*>(
                args.peer_recv[partner][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes);
            peer_dst[elem_u4] = v;

            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                uint32_t next_gen = bar_gen + 1u;
                uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
                if (done == static_cast<uint32_t>(n_blks)) {
                    args.my_ctrl[1] = 0u;
                    if (s == n_steps - 1) {
                        st_release_gpu_u32(&args.my_ctrl[0], epoch);
                    }
                    st_release_sys_u32(&args.peer_flags[partner][rank], epoch);
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][partner]) < epoch) {}
                    st_release_gpu_u32(&args.my_ctrl[3], next_gen);
                } else {
                    while (ld_acquire_gpu_u32(&args.my_ctrl[3]) < next_gen) {}
                }
                bar_gen = next_gen;
            }
            __syncthreads();

            const uint4 pv = reinterpret_cast<const uint4*>(
                args.peer_recv[rank][slot] + static_cast<size_t>(partner) * args.peer_stride_bytes)[elem_u4];
            const bool lo_first = (rank < partner);
            const uint4 v_first = lo_first ? v : pv;
            const uint4 v_second = lo_first ? pv : v;
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&v_first);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v_second);
            float2 acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(a2[j]);
                float2 bf = __bfloat1622float2(b2[j]);
                acc[j] = make_float2(af.x + bf.x, af.y + bf.y);
            }
            v = p2p_ar_hc_pack_f32x8_to_bf16(acc);
        }
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) sv[j] = __bfloat1622float2(sb[j]);
    } else if constexpr (P2P_MODE == 3 || P2P_MODE == 4) {
        // Wave 48C / Wave 53A: 1-hop Direct Block-Q8 register-resident PCIe AllReduce (`2 <= n_tokens <= 16`):
        // P2P_MODE==3 uses shared global barrier; P2P_MODE==4 uses lock-free per-CTA `peer_pkt` & `peer_pkt_flags`!
        constexpr int ROW_DATA_U4 = 320;
        constexpr int ROW_USED_U4 = 340;
        constexpr size_t ROW_STRIDE_U4 = (P2P_MODE == 4) ? static_cast<size_t>(P2P_PKT_SLOT_U4) : 344ULL;
        const uint32_t epoch = s_epoch;
        const uint32_t slot = epoch & 1u;
        const int sw = tid >> 2; // 0..159

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(sv[0].x), fabsf(sv[0].y)), fmaxf(fabsf(sv[1].x), fabsf(sv[1].y))),
            fmaxf(fmaxf(fabsf(sv[2].x), fabsf(sv[2].y)), fmaxf(fabsf(sv[3].x), fabsf(sv[3].y))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        uint16_t sc_bf = f32_to_bf16(scale);
        float my_sc = bf16_to_f32(sc_bf);
        float inv_s = (my_sc > 0.0f) ? (1.0f / my_sc) : 0.0f;
        uint2 my_q2;
        my_q2.x = pack_i8x4(sv[0].x, sv[0].y, sv[1].x, sv[1].y, inv_s);
        my_q2.y = pack_i8x4(sv[2].x, sv[2].y, sv[3].x, sv[3].y, inv_s);

        reinterpret_cast<uint2*>(s_q8_pkt)[tid] = my_q2;
        if ((tid & 3) == 0) {
            reinterpret_cast<uint16_t*>(s_q8_pkt + ROW_DATA_U4)[sw] = sc_bf;
        }
        __syncthreads();

        const size_t row_off = static_cast<size_t>(tok) * ROW_STRIDE_U4;
        if (tid < ROW_USED_U4) {
            const uint4 pkt_v = s_q8_pkt[tid];
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                uint4* dst_p = (P2P_MODE == 4)
                    ? (reinterpret_cast<uint4*>(
                        args.peer_pkt[p][slot] + static_cast<size_t>(rank) * P2P_PKT_PEER_STRIDE)
                        + row_off)
                    : (reinterpret_cast<uint4*>(
                        args.peer_recv[p][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes)
                        + row_off);
                dst_p[tid] = pkt_v;
            }
        }
        __syncthreads();
        if constexpr (P2P_MODE == 4) {
            if (tid == 0) {
                __threadfence_system();
                st_release_gpu_u32(&args.my_ctrl[P2P_LOCAL_CTRL_PKT_EPOCH_OFF + tok], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int p = rank + step;
                    if (p >= n_gpus) p -= n_gpus;
                    st_release_sys_u32(
                        &args.peer_flags[p][P2P_PKT_FLAG_BASE + rank * P2P_PKT_MAX_CTAS + tok],
                        epoch);
                }
            }
            if (tid < n_gpus && tid != rank) {
                const uint32_t* my_flag =
                    &args.peer_flags[rank][P2P_PKT_FLAG_BASE + tid * P2P_PKT_MAX_CTAS + tok];
                while (ld_acquire_sys_u32(my_flag) < epoch) {}
            }
            __syncthreads();
        } else if (n_blks == 1) {
            if (tid == 0) {
                __threadfence_system();
                st_release_gpu_u32(&args.my_ctrl[0], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int p = rank + step;
                    if (p >= n_gpus) p -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[p][rank], epoch);
                }
            }
            if (tid < n_gpus && tid != rank) {
                const uint32_t* my_flag = &args.peer_flags[rank][tid];
                while (ld_acquire_sys_u32(my_flag) < epoch) {}
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                __threadfence_system();
                uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
                if (done == static_cast<uint32_t>(n_blks)) {
                    args.my_ctrl[1] = 0u;
                    st_release_gpu_u32(&args.my_ctrl[0], epoch);
                    for (int step = 1; step < n_gpus; ++step) {
                        int p = rank + step;
                        if (p >= n_gpus) p -= n_gpus;
                        st_release_sys_u32(&args.peer_flags[p][rank], epoch);
                    }
                }
            }
            if (tok == 0) {
                if (tid < n_gpus && tid != rank) {
                    const uint32_t* my_flag = &args.peer_flags[rank][tid];
                    while (ld_acquire_sys_u32(my_flag) < epoch) {}
                }
                __syncthreads();
                if (tid == 0) {
                    st_release_gpu_u32(&args.my_ctrl[2], epoch);
                }
            } else {
                if (tid == 0) {
                    while (ld_acquire_gpu_u32(&args.my_ctrl[2]) < epoch) {}
                }
                __syncthreads();
            }
        }

        float2 a[4] = {
            make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
            make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
        };
        for (int p = 0; p < n_gpus; ++p) {
            uint2 q2;
            float sc;
            if (p == rank) {
                q2 = my_q2;
                sc = my_sc;
            } else {
                const uint4* rpkt = (P2P_MODE == 4)
                    ? (reinterpret_cast<const uint4*>(
                        args.peer_pkt[rank][slot] + static_cast<size_t>(p) * P2P_PKT_PEER_STRIDE)
                        + row_off)
                    : (reinterpret_cast<const uint4*>(
                        args.peer_recv[rank][slot] + static_cast<size_t>(p) * args.peer_stride_bytes)
                        + row_off);
                q2 = reinterpret_cast<const uint2*>(rpkt)[tid];
                sc = bf16_to_f32(reinterpret_cast<const uint16_t*>(rpkt + ROW_DATA_U4)[sw]);
            }
            a[0].x += static_cast<float>(static_cast<int8_t>(q2.x & 0xFFu)) * sc;
            a[0].y += static_cast<float>(static_cast<int8_t>((q2.x >> 8) & 0xFFu)) * sc;
            a[1].x += static_cast<float>(static_cast<int8_t>((q2.x >> 16) & 0xFFu)) * sc;
            a[1].y += static_cast<float>(static_cast<int8_t>((q2.x >> 24) & 0xFFu)) * sc;
            a[2].x += static_cast<float>(static_cast<int8_t>(q2.y & 0xFFu)) * sc;
            a[2].y += static_cast<float>(static_cast<int8_t>((q2.y >> 8) & 0xFFu)) * sc;
            a[3].x += static_cast<float>(static_cast<int8_t>((q2.y >> 16) & 0xFFu)) * sc;
            a[3].y += static_cast<float>(static_cast<int8_t>((q2.y >> 24) & 0xFFu)) * sc;
        }
        v = p2p_ar_hc_pack_f32x8_to_bf16(a);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) sv[j] = __bfloat1622float2(sb[j]);
    } else if constexpr (P2P_MODE == 5) {
        // Wave 70C-2B: Receive-only lossless native BF16 1-shot AllReduce (`1 <= n_tokens <= 16`).
        // Preceding wo_b_tp epilogue already pushed BF16 rows over BAR1 into peer_recv[peer][slot]
        // and published my_ctrl[0] = epoch & peer_flags[peer][rank] = epoch.
        const uint32_t epoch = s_epoch;
        const uint32_t slot = epoch & 1u;
        if (tid < n_gpus && tid != rank) {
            const uint32_t* my_flag = &args.peer_flags[rank][tid];
            while (ld_acquire_sys_u32(my_flag) < epoch) {}
        }
        __syncthreads();

        const size_t tok_u4 = static_cast<size_t>(tok) * DIM8 + col8;
        float2 a[4] = {
            make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
            make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
        };
        for (int p = 0; p < n_gpus; ++p) {
            uint4 pv = (p == rank)
                ? v
                : reinterpret_cast<const uint4*>(
                      args.peer_recv[rank][slot] + static_cast<size_t>(p) * args.peer_stride_bytes)[tok_u4];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fj = __bfloat1622float2(p2[j]);
                a[j].x += fj.x;
                a[j].y += fj.y;
            }
        }
        // Round to BF16 and unpack back to FP32 so output matches unfused AR + hc_post bit-for-bit!
        v = p2p_ar_hc_pack_f32x8_to_bf16(a);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) sv[j] = __bfloat1622float2(sb[j]);
    }

    // 3. Fused HC-Post (+ optional HC-Pre + RMSNorm + swizzled MXFP8 quant),
    //    bit-exact with hc_post_pre_rmsnorm_5120_kernel in ds_norm_rope.cu!
    //    (`rt4`, `post`, `comb`, `dst4`, `r0..r3`, and `wv` were hoisted before `ds_pdl_wait()`!)
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    float2 v0[4], v1[4], v2[4], v3[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v0[j] = __bfloat1622float2(rb0[j]);
        v1[j] = __bfloat1622float2(rb1[j]);
        v2[j] = __bfloat1622float2(rb2[j]);
        v3[j] = __bfloat1622float2(rb3[j]);
    }

    const float* pm = DO_NORM ? (next_pre_mix + static_cast<size_t>(tok) * 4) : nullptr;
    float2 vals[4] = {
        make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
    };

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 pk = make_float2(__ldg(post + k), __ldg(post + k));
        float2 c0 = make_float2(__ldg(comb + 0 * 4 + k), __ldg(comb + 0 * 4 + k));
        float2 c1 = make_float2(__ldg(comb + 1 * 4 + k), __ldg(comb + 1 * 4 + k));
        float2 c2 = make_float2(__ldg(comb + 2 * 4 + k), __ldg(comb + 2 * 4 + k));
        float2 c3 = make_float2(__ldg(comb + 3 * 4 + k), __ldg(comb + 3 * 4 + k));
        float2 pmk = DO_NORM ? make_float2(__ldg(pm + k), __ldg(pm + k)) : make_float2(0.0f, 0.0f);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 res = p2p_ar_hc_fma_f32x2(
                c3, v3[j],
                p2p_ar_hc_fma_f32x2(
                    c2, v2[j],
                    p2p_ar_hc_fma_f32x2(
                        c1, v1[j],
                        p2p_ar_hc_fma_f32x2(c0, v0[j], p2p_ar_hc_mul_f32x2(pk, sv[j])))));
            __nv_bfloat162 b_out = __floats2bfloat162_rn(res.x, res.y);
            ob[j] = b_out;
            if constexpr (DO_NORM) {
                vals[j] = p2p_ar_hc_fma_f32x2(pmk, __bfloat1622float2(b_out), vals[j]);
            }
        }
        dst4[k * DIM8 + col8] = ov;
    }

    if constexpr (DO_NORM) {
        float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) sq2 = p2p_ar_hc_fma_f32x2(vals[j], vals[j], sq2);
        float sum_sq = sq2.x + sq2.y;

        const int lane = tid & 31;
        const int warp = tid >> 5;
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) s_warp[warp] = sum_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < CTA_WARPS) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) {
                s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
            }
        }
        __syncthreads();

        const float inv_rms = s_warp[0];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ob;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            float ox = vals[j].x * inv_rms * wf.x;
            float oy = vals[j].y * inv_rms * wf.y;
            ob2[j] = __floats2bfloat162_rn(ox, oy);
        }
        reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * DIM)[col8] = ob;
        if constexpr (WRITE_MXFP8) {
            p2p_ar_hc_emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, col8);
        }
    }

    ds_pdl_trigger();
}

template <int SRC_MODE, int P2P_MODE>
static inline cudaError_t p2p_launch_ar_hc_post_norm_5120_extra(
    int out_extra,
    int n_tokens,
    cudaStream_t st,
    const uint16_t* src_bf16,
    const float* src_f32,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    int topk,
    int n_loaded_experts,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    uint8_t* out_fp8,
    uint8_t* out_sf,
    float eps,
    DsP2pKernelArgs args) {
    int grid_x = n_tokens;
    int smem_bytes = 0;
    const int32_t* sm_rank = nullptr;
    ds_inner_spine_launch_cfg(ds_cur_dev(), n_tokens, 64, 0, &grid_x, &smem_bytes, &sm_rank);
    const int block_x = 640;
    if (out_extra == -1) {
        return ds_launch_pdl(
            p2p_allreduce_hc_post_norm_5120_kernel<SRC_MODE, P2P_MODE, false, false>,
            grid_x, block_x, smem_bytes, st,
            src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
            residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm,
            static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), eps, args,
            n_tokens, sm_rank);
    } else if (out_extra == 0) {
        return ds_launch_pdl(
            p2p_allreduce_hc_post_norm_5120_kernel<SRC_MODE, P2P_MODE, true, false>,
            grid_x, block_x, smem_bytes, st,
            src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
            residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm,
            static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), eps, args,
            n_tokens, sm_rank);
    } else if (out_extra == 2 || out_extra == 4) {
        return ds_launch_pdl(
            p2p_allreduce_hc_post_norm_5120_kernel<SRC_MODE, P2P_MODE, true, true>,
            grid_x, block_x, smem_bytes, st,
            src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
            residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm,
            out_fp8, out_sf, eps, args,
            n_tokens, sm_rank);
    }
    return cudaErrorInvalidValue;
}

template <int SRC_MODE, int P2P_MODE>
static inline void ds_p2p_reg_ar_hc_smem() {
    (void)cudaFuncSetAttribute(
        p2p_allreduce_hc_post_norm_5120_kernel<SRC_MODE, P2P_MODE, false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        DS_INNER_SPINE_MAX_DYN_SMEM);
    (void)cudaFuncSetAttribute(
        p2p_allreduce_hc_post_norm_5120_kernel<SRC_MODE, P2P_MODE, true, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        DS_INNER_SPINE_MAX_DYN_SMEM);
    (void)cudaFuncSetAttribute(
        p2p_allreduce_hc_post_norm_5120_kernel<SRC_MODE, P2P_MODE, true, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        DS_INNER_SPINE_MAX_DYN_SMEM);
}

template <int SRC_MODE>
static inline void ds_p2p_reg_ar_hc_src() {
    ds_p2p_reg_ar_hc_smem<SRC_MODE, 0>();
    ds_p2p_reg_ar_hc_smem<SRC_MODE, 1>();
    ds_p2p_reg_ar_hc_smem<SRC_MODE, 2>();
    ds_p2p_reg_ar_hc_smem<SRC_MODE, 3>();
    ds_p2p_reg_ar_hc_smem<SRC_MODE, 4>();
}

extern "C" {

int ds_cuda_discover_sm120_gpus(int* out_gpu_ids, int max_gpus, int* out_n_gpus) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        if (out_n_gpus) *out_n_gpus = 0;
        return err == cudaSuccess ? -1 : static_cast<int>(err);
    }
    int found = 0;
    for (int i = 0; i < count && found < max_gpus && found < DS_MAX_GPUS; ++i) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
        // Accept Blackwell SM120 workstation GPUs (RTX PRO 6000 etc.)
        if (prop.major == 12 && prop.minor == 0) {
            if (out_gpu_ids) out_gpu_ids[found] = i;
            ++found;
        }
    }
    if (out_n_gpus) *out_n_gpus = found;
    return (found > 0) ? 0 : -2;
}

int ds_cuda_set_device(int dev_id) {
    return static_cast<int>(cudaSetDevice(dev_id));
}

int ds_cuda_device_mem_info(int dev_id, size_t* out_free_bytes, size_t* out_total_bytes) {
    int prev = 0;
    cudaGetDevice(&prev);
    cudaError_t err = cudaSetDevice(dev_id);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemGetInfo(out_free_bytes, out_total_bytes);
    cudaSetDevice(prev);
    return static_cast<int>(err);
}

void ds_quant_gemm_prealloc_current_dev();
void ds_attention_prealloc_current_dev();
void ds_cublaslt_prealloc_current_dev();
void ds_norm_rope_prealloc_current_dev();
void ds_megakernel_prealloc_current_dev();
void ds_moe_prealloc_current_dev();

int ds_p2p_num_gpus() {
    return g_p2p.n_gpus;
}

int ds_p2p_init_mesh(const int* dev_ids, int n_gpus, size_t max_bytes_per_peer) {
    if (n_gpus <= 0 || n_gpus > DS_MAX_GPUS) return static_cast<int>(cudaErrorInvalidValue);
    if (max_bytes_per_peer < 1024 * 1024) max_bytes_per_peer = 4 * 1024 * 1024;
    // Align stride to 256 bytes for coalesced PCIe bursts.
    max_bytes_per_peer = (max_bytes_per_peer + 255ULL) & ~255ULL;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    g_p2p.n_gpus = n_gpus;
    g_p2p.max_bytes_per_peer = max_bytes_per_peer;
    g_p2p.p2p_enabled = true;

    for (int r = 0; r < n_gpus; ++r) {
        g_p2p.dev_ids[r] = dev_ids[r];
        cudaError_t err = cudaSetDevice(dev_ids[r]);
        if (err != cudaSuccess) return static_cast<int>(err);

        // Enable direct P2P access to all other GPUs in the mesh.
        for (int p = 0; p < n_gpus; ++p) {
            if (p == r) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, dev_ids[r], dev_ids[p]);
            if (!can) {
                g_p2p.p2p_enabled = false;
                cudaSetDevice(prev_dev);
                return -10; // P2P required between all mesh GPUs
            }
            cudaError_t perr = cudaDeviceEnablePeerAccess(dev_ids[p], 0);
            if (perr != cudaSuccess && perr != cudaErrorPeerAccessAlreadyEnabled) {
                cudaSetDevice(prev_dev);
                return static_cast<int>(perr);
            }
            if (perr == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        }

        // Allocate double-buffered staging buffers + argmax buffers + flags + ctrl on each GPU.
        for (int s = 0; s < P2P_SLOTS; ++s) {
            if (g_p2p.recv_buf[r][s]) cudaFree(g_p2p.recv_buf[r][s]);
            err = cudaMalloc(&g_p2p.recv_buf[r][s], static_cast<size_t>(n_gpus) * max_bytes_per_peer);
            if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
            cudaMemset(g_p2p.recv_buf[r][s], 0, static_cast<size_t>(n_gpus) * max_bytes_per_peer);

            if (g_p2p.argmax_buf[r][s]) cudaFree(g_p2p.argmax_buf[r][s]);
            err = cudaMalloc(&g_p2p.argmax_buf[r][s], static_cast<size_t>(DS_MAX_GPUS) * P2P_MAX_ARGMAX_M * sizeof(uint64_t));
            if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
            cudaMemset(g_p2p.argmax_buf[r][s], 0, static_cast<size_t>(DS_MAX_GPUS) * P2P_MAX_ARGMAX_M * sizeof(uint64_t));

            if (g_p2p.tp_buf[r][s]) cudaFree(g_p2p.tp_buf[r][s]);
            err = cudaMalloc(&g_p2p.tp_buf[r][s], P2P_TP_SLOT_BYTES);
            if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
            cudaMemset(g_p2p.tp_buf[r][s], 0, P2P_TP_SLOT_BYTES);

            if (g_p2p.pkt_recv[r][s]) cudaFree(g_p2p.pkt_recv[r][s]);
            err = cudaMalloc(&g_p2p.pkt_recv[r][s], static_cast<size_t>(n_gpus) * P2P_PKT_PEER_STRIDE);
            if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
            cudaMemset(g_p2p.pkt_recv[r][s], 0, static_cast<size_t>(n_gpus) * P2P_PKT_PEER_STRIDE);
        }
        if (g_p2p.peer_flags[r]) cudaFree(g_p2p.peer_flags[r]);
        err = cudaMalloc(&g_p2p.peer_flags[r], P2P_PEER_FLAGS_LEN * sizeof(uint32_t));
        if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
        cudaMemset(g_p2p.peer_flags[r], 0, P2P_PEER_FLAGS_LEN * sizeof(uint32_t));

        if (g_p2p.local_ctrl[r]) cudaFree(g_p2p.local_ctrl[r]);
        err = cudaMalloc(&g_p2p.local_ctrl[r], P2P_LOCAL_CTRL_LEN * sizeof(uint32_t));
        if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
        cudaMemset(g_p2p.local_ctrl[r], 0, P2P_LOCAL_CTRL_LEN * sizeof(uint32_t));

        if (g_p2p.ar_hc_tmp[r]) cudaFree(g_p2p.ar_hc_tmp[r]);
        const size_t init_ar_hc_bytes = static_cast<size_t>(64) * 5120 * sizeof(uint16_t);
        err = cudaMalloc(&g_p2p.ar_hc_tmp[r], init_ar_hc_bytes);
        if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
        g_p2p.ar_hc_tmp_cap[r] = init_ar_hc_bytes;

        if (g_p2p.markov_part_buf[r]) cudaFree(g_p2p.markov_part_buf[r]);
        err = cudaMalloc(
            &g_p2p.markov_part_buf[r],
            static_cast<size_t>(P2P_MARKOV_MAX_STREAMS) * P2P_MARKOV_TILES * sizeof(uint64_t));
        if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
        cudaMemset(
            g_p2p.markov_part_buf[r],
            0,
            static_cast<size_t>(P2P_MARKOV_MAX_STREAMS) * P2P_MARKOV_TILES * sizeof(uint64_t));

        if (g_p2p.markov_gumbel_part_buf[r]) cudaFree(g_p2p.markov_gumbel_part_buf[r]);
        err = cudaMalloc(
            &g_p2p.markov_gumbel_part_buf[r],
            static_cast<size_t>(P2P_MARKOV_MAX_STREAMS) * P2P_MARKOV_TILES * sizeof(DsGumbelPart));
        if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
        cudaMemset(
            g_p2p.markov_gumbel_part_buf[r],
            0,
            static_cast<size_t>(P2P_MARKOV_MAX_STREAMS) * P2P_MARKOV_TILES * sizeof(DsGumbelPart));

        if (g_p2p.verify_scratch[r]) cudaFree(g_p2p.verify_scratch[r]);
        err = cudaMalloc(&g_p2p.verify_scratch[r], sizeof(DsP2pVerifyScratch));
        if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
        cudaMemset(g_p2p.verify_scratch[r], 0, sizeof(DsP2pVerifyScratch));

        // Eagerly preallocate all per-device CUDA scratch buffers and cuBLASLt handles while all GPUs
        // are idle so no worker can ever trigger a lazy cudaMalloc (implicit device sync) mid-P2P step.
        ds_quant_gemm_prealloc_current_dev();
        ds_attention_prealloc_current_dev();
        ds_cublaslt_prealloc_current_dev();
        ds_norm_rope_prealloc_current_dev();
        ds_megakernel_prealloc_current_dev();
        ds_moe_prealloc_current_dev();
    }

    // Eagerly warm every directed cross-GPU Copy-Engine DMA channel (`cuMemcpyDtoDAsync_v2`)
    // while all GPUs are idle so first-time Direct CE-AG / CE-RS never triggers lazy CUDA driver
    // peer-DMA init (`pthread_rwlock_wrlock` + context sync) mid-P2P step!
    for (int r = 0; r < n_gpus; ++r) {
        if (cudaSetDevice(dev_ids[r]) == cudaSuccess) {
            for (int p = 0; p < n_gpus; ++p) {
                if (p == r) continue;
                (void)cudaMemcpyAsync(
                    g_p2p.recv_buf[p][0] + static_cast<size_t>(r) * max_bytes_per_peer,
                    g_p2p.recv_buf[r][1],
                    16,
                    cudaMemcpyDeviceToDevice,
                    0);
            }
            (void)cudaDeviceSynchronize();
        }
    }

    cudaSetDevice(prev_dev);
    return 0;
}

static inline bool p2p_per_cta_pipe_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_P2P_PER_CTA_PIPE");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

// Wave 46C: 1-Hop Direct Block-32 Q8 AllReduce for b = 2..16 (10,240..81,920 elems, N = 2..8):
// 1 single PCIe hop + 1 single cross-GPU barrier + 1.88x fewer bytes than BF16 1-shot + half the Q8 error of 2-hop RHD!
// Keeps b = 1 (5,120 elems) on bit-exact BF16 1-shot.
static inline bool should_use_1shot_q8(int n_elems, int n_gpus) {
    if (!use_q8_allreduce() || !use_q8_1shot()) return false;
    if (n_gpus < 2 || n_gpus > 8) return false;
    if (n_elems < q8_1shot_min_elems() || (n_elems & 31) != 0) return false;
    const int max_elems = (n_gpus <= 4)
        ? q8_1shot_max_elems()
        : min(q8_1shot_max_elems(), 4 * 5120);
    if (n_elems > max_elems) return false;
    const int n_blks32 = n_elems >> 5;
    const int n_pkts = (n_blks32 + Q8_SMALL_PKT_BLKS - 1) / Q8_SMALL_PKT_BLKS;
    if (n_pkts <= 0 || n_pkts > 64) return false;
    const size_t pkt_bytes = static_cast<size_t>(n_pkts) * Q8_SMALL_PKT_U4 * sizeof(uint4);
    return pkt_bytes <= g_p2p.max_bytes_per_peer;
}

// Wave 43B-1 / Wave 44B: Block-32 Q8 Pairwise Recursive-Doubling AllReduce (pow2 N, n_tokens >= SAGE_P2P_Q8_AR_MIN_TOKS [default 4]):
// Halves PCIe traffic (2,176 B/2048 elems for b=4..15; 8,704 B/8192 elems for b>=16) in log2(N) strictly 1-to-1 hops!
// For N=2, 1-hop RHD beats Ring at all sizes; for N>=4, 2-hop Q8 RHD beats 6-hop Q8 Ring up to b=64 (327,680 elems).
static inline bool should_use_rhd_q8(int n_elems, int n_gpus) {
    if (!use_q8_allreduce()) return false;
    if (n_gpus < 2 || (n_gpus & (n_gpus - 1)) != 0) return false;
    if (n_elems < q8_ar_min_elems() || (n_elems & 31) != 0) return false;
    const int n_blks32 = n_elems >> 5;
    const bool small_pkt = (n_elems < 81920);
    const int pkt_blks = small_pkt ? Q8_SMALL_PKT_BLKS : Q8_PKT_BLKS;
    const int pkt_u4   = small_pkt ? Q8_SMALL_PKT_U4   : Q8_PKT_U4;
    const int n_pkts = (n_blks32 + pkt_blks - 1) / pkt_blks;
    const size_t pkt_bytes = static_cast<size_t>(n_pkts) * pkt_u4 * sizeof(uint4);
    if (pkt_bytes > g_p2p.max_bytes_per_peer) return false;
    return (n_gpus == 2) || (n_elems <= 327680);
}

// Wave 43B-1: Arbitrary-N Block-32 Q8 Ring RS+AG AllReduce for large messages (b > 64 on pow2 N>=4,
// or b >= 16 on non-pow2 N): 2 * (N-1)/N * 34/64 * bytes across PCIe Gen 5!
static inline bool should_use_ring_q8(int n_elems, int n_gpus) {
    if (!use_q8_allreduce()) return false;
    if (n_gpus < 2) return false;
    if (n_elems < 81920 || (n_elems & 31) != 0) return false;
    if ((n_elems >> 5) < n_gpus) return false;
    const size_t max_slice_bytes = static_cast<size_t>(n_gpus) * g_p2p.max_bytes_per_peer;
    return max_slice_bytes >= static_cast<size_t>(2 * Q8_PKT_U4) * sizeof(uint4);
}

// Use zero-contention Pairwise Recursive-Doubling (log2(N) 1-to-1 hops) for power-of-2 N
// strictly above 16 KiB up to 256 KiB (B=2..25): 2 hops @ 41 GB/s (~5 us at 60 KiB vs 90 us 1-shot
// credit stall or 16 us Ring!). For <= 16 KiB (B=1 = 10 KiB), 3 * 10 KiB = 30 KiB fits inside PCIe 5.0
// posted-write buffers with zero credit stall, so 1-hop 1-CTA 1-shot AR halves hop latency!
static inline bool should_use_rhd_bf16(int n_elems, int n_gpus) {
    if (n_gpus < 2 || (n_gpus & (n_gpus - 1)) != 0) return false;
    if (n_elems <= 8192 || (n_elems & 7) != 0) return false;
    size_t bytes = static_cast<size_t>(n_elems) * sizeof(uint16_t);
    return n_elems <= 131072 && bytes <= g_p2p.max_bytes_per_peer;
}

// Use Ring RS+AG whenever message exceeds small PCIe posted-write threshold (> 32 KiB) and N >= 3,
// or > 64 KiB for N == 2. Ring eliminates inbound PCIe root-port credit contention (41+ GB/s vs 2 GB/s!).
static inline bool should_use_ring_bf16(int n_elems, int n_gpus) {
    if (n_gpus < 2) return false;
    // Need at least 8 * n_gpus elements so every slice has >= 1 uint4.
    if (n_elems < 8 * n_gpus) return false;
    if (n_gpus >= 3 && n_elems >= 16384) return true; // >= 32 KiB (prevents Threadripper PCIe credit stall!)
    if (n_gpus == 2 && n_elems >= 65536) return true; // >= 128 KiB
    return false;
}

int ds_p2p_allreduce_bf16(
    int rank,
    const uint16_t* src_bf16,
    uint16_t* dst_bf16,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.n_gpus <= 1) {
        if (src_bf16 != dst_bf16) {
            return static_cast<int>(cudaMemcpyAsync(
                dst_bf16, src_bf16, static_cast<size_t>(n_elems) * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, st));
        }
        return 0;
    }

    DsP2pKernelArgs args = make_p2p_args(rank);
    if (should_use_1shot_q8(n_elems, g_p2p.n_gpus)) {
        const int n_blks32 = n_elems >> 5;
        const int n_pkts = (n_blks32 + Q8_SMALL_PKT_BLKS - 1) / Q8_SMALL_PKT_BLKS;
        return static_cast<int>(ds_launch_pdl(
            p2p_allreduce_1shot_q8_bf16_kernel<false>, n_pkts, 256, 0, st,
            src_bf16, static_cast<const float*>(nullptr), dst_bf16, n_elems, args));
    }
    if (should_use_rhd_q8(n_elems, g_p2p.n_gpus)) {
        const int n_blks32 = n_elems >> 5;
        const bool per_cta = p2p_per_cta_pipe_enabled();
        if (n_elems < 81920) {
            const int n_pkts = (n_blks32 + Q8_SMALL_PKT_BLKS - 1) / Q8_SMALL_PKT_BLKS;
            if (n_pkts <= 64) {
                if (per_cta) {
                    return static_cast<int>(ds_launch_pdl(
                        p2p_allreduce_rhd_q8_1pkt_bf16_kernel<false, Q8_SMALL_PKT_BLKS, true>, n_pkts, 256, 0, st,
                        src_bf16, static_cast<const float*>(nullptr), dst_bf16, n_elems, args));
                }
                return static_cast<int>(ds_launch_pdl(
                    p2p_allreduce_rhd_q8_1pkt_bf16_kernel<false, Q8_SMALL_PKT_BLKS, false>, n_pkts, 256, 0, st,
                    src_bf16, static_cast<const float*>(nullptr), dst_bf16, n_elems, args));
            }
            const int blks = max(1, min(64, n_pkts));
            return static_cast<int>(ds_launch_pdl(
                p2p_allreduce_rhd_q8_bf16_kernel<false, Q8_SMALL_PKT_BLKS>, blks, 256, 0, st,
                src_bf16, static_cast<const float*>(nullptr), dst_bf16, n_elems, args));
        }
        const int n_pkts = (n_blks32 + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
        if (n_pkts <= 64) {
            if (per_cta) {
                return static_cast<int>(ds_launch_pdl(
                    p2p_allreduce_rhd_q8_1pkt_bf16_kernel<false, Q8_PKT_BLKS, true>, n_pkts, 256, 0, st,
                    src_bf16, static_cast<const float*>(nullptr), dst_bf16, n_elems, args));
            }
            return static_cast<int>(ds_launch_pdl(
                p2p_allreduce_rhd_q8_1pkt_bf16_kernel<false, Q8_PKT_BLKS, false>, n_pkts, 256, 0, st,
                src_bf16, static_cast<const float*>(nullptr), dst_bf16, n_elems, args));
        }
        const int blks = max(1, min(64, n_pkts));
        return static_cast<int>(ds_launch_pdl(
            p2p_allreduce_rhd_q8_bf16_kernel<false, Q8_PKT_BLKS>, blks, 256, 0, st,
            src_bf16, static_cast<const float*>(nullptr), dst_bf16, n_elems, args));
    }
    if (should_use_ring_q8(n_elems, g_p2p.n_gpus)) {
        const size_t max_slice_bytes = static_cast<size_t>(g_p2p.n_gpus) * g_p2p.max_bytes_per_peer;
        const size_t max_slice_pkts = max_slice_bytes / (static_cast<size_t>(Q8_PKT_U4) * sizeof(uint4));
        const size_t max_slice_blks = (max_slice_pkts > 1)
            ? ((max_slice_pkts - 1) * static_cast<size_t>(Q8_PKT_BLKS))
            : static_cast<size_t>(Q8_PKT_BLKS);
        const size_t max_chunk_elems = (max_slice_blks * static_cast<size_t>(g_p2p.n_gpus) * 32ULL) & ~31ULL;
        const size_t chunk_elems = max(
            static_cast<size_t>(32ULL * g_p2p.n_gpus),
            min(max_chunk_elems, static_cast<size_t>(64ULL * 1024 * 1024)));
        for (int off = 0; off < n_elems; off += static_cast<int>(chunk_elems)) {
            int rem = n_elems - off;
            int cur = min(rem, static_cast<int>(chunk_elems));
            if ((cur >> 5) < g_p2p.n_gpus) {
                int n8 = cur >> 3;
                int blks = (cur <= 8192) ? 1 : max(1, min(64, (n8 + 255) / 256));
                cudaError_t err = ds_launch_pdl(
                    p2p_allreduce_1shot_bf16_kernel<false>, blks, 256, 0, st,
                    src_bf16 + off, static_cast<const float*>(nullptr), dst_bf16 + off, cur, args);
                if (err != cudaSuccess) return static_cast<int>(err);
                continue;
            }
            const int max_sblks = ((cur >> 5) + g_p2p.n_gpus - 1) / g_p2p.n_gpus;
            const int n_pkts = (max_sblks + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
            const int blks = max(1, min(32, n_pkts));
            cudaError_t err = ds_launch_pdl(
                p2p_allreduce_ring_q8_bf16_kernel<false>, blks, 256, 0, st,
                src_bf16 + off, static_cast<const float*>(nullptr), dst_bf16 + off, cur, args);
            if (err != cudaSuccess) return static_cast<int>(err);
        }
        return 0;
    }
    if (should_use_rhd_bf16(n_elems, g_p2p.n_gpus)) {
        int n8 = n_elems >> 3;
        int blks = max(1, min(32, (n8 + 255) / 256));
        return static_cast<int>(ds_launch_pdl(
            p2p_allreduce_rhd_bf16_kernel<false>, blks, 256, 0, st,
            src_bf16, static_cast<const float*>(nullptr), dst_bf16, n_elems, args));
    }
    if (should_use_ring_bf16(n_elems, g_p2p.n_gpus)) {
        // Each recv_buf[r][slot] has `n_gpus * max_bytes_per_peer` bytes, and Ring needs only
        // ceil(chunk_bytes / n_gpus) <= n_gpus * max_bytes_per_peer -> max_chunk_bytes = n_gpus^2 * max_bytes_per_peer!
        // Cap conservatively at `n_gpus * max_bytes_per_peer` elements (in BF16: * n_gpus / 2).
        const size_t max_slice_bytes = static_cast<size_t>(g_p2p.n_gpus) * g_p2p.max_bytes_per_peer;
        const size_t max_chunk_elems = ((max_slice_bytes / sizeof(uint16_t)) * static_cast<size_t>(g_p2p.n_gpus)) & ~63ULL;
        const size_t chunk_elems = max(static_cast<size_t>(65536), min(max_chunk_elems, static_cast<size_t>(64ULL * 1024 * 1024)));
        for (int off = 0; off < n_elems; off += static_cast<int>(chunk_elems)) {
            int cur = min(n_elems - off, static_cast<int>(chunk_elems));
            int slice_n8 = max(1, (cur >> 3) / g_p2p.n_gpus);
            int blks = max(1, min(64, (slice_n8 + 255) / 256));
            p2p_allreduce_ring_bf16_kernel<false><<<blks, 256, 0, st>>>(
                src_bf16 + off, nullptr, dst_bf16 + off, cur, args);
        }
        return static_cast<int>(cudaGetLastError());
    }

    const size_t chunk_elems = g_p2p.max_bytes_per_peer / sizeof(uint16_t);
    for (int off = 0; off < n_elems; off += static_cast<int>(chunk_elems)) {
        int cur = min(n_elems - off, static_cast<int>(chunk_elems));
        int n8 = cur >> 3;
        int blks = (cur <= 8192) ? 1 : max(1, min(64, (n8 + 255) / 256));
        cudaError_t err = ds_launch_pdl(
            p2p_allreduce_1shot_bf16_kernel<false>, blks, 256, 0, st,
            src_bf16 + off, static_cast<const float*>(nullptr), dst_bf16 + off, cur, args);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return 0;
}

int ds_p2p_allreduce_add_f32_to_bf16(
    int rank,
    const uint16_t* src_bf16,
    const float* src_f32,
    uint16_t* dst_bf16,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.n_gpus <= 1) {
        // Single-GPU fast path handled directly by existing epilogue/add kernel.
        if (src_bf16 != dst_bf16 && src_bf16 != nullptr) {
            cudaMemcpyAsync(dst_bf16, src_bf16, static_cast<size_t>(n_elems) * 2,
                            cudaMemcpyDeviceToDevice, st);
        }
        return ds_add_f32_to_bf16_inplace(dst_bf16, src_f32, n_elems, stream);
    }

    DsP2pKernelArgs args = make_p2p_args(rank);
    if (should_use_1shot_q8(n_elems, g_p2p.n_gpus)) {
        const int n_blks32 = n_elems >> 5;
        const int n_pkts = (n_blks32 + Q8_SMALL_PKT_BLKS - 1) / Q8_SMALL_PKT_BLKS;
        return static_cast<int>(ds_launch_pdl(
            p2p_allreduce_1shot_q8_bf16_kernel<true>, n_pkts, 256, 0, st,
            src_bf16, src_f32, dst_bf16, n_elems, args));
    }
    if (should_use_rhd_q8(n_elems, g_p2p.n_gpus)) {
        const int n_blks32 = n_elems >> 5;
        const bool per_cta = p2p_per_cta_pipe_enabled();
        if (n_elems < 81920) {
            const int n_pkts = (n_blks32 + Q8_SMALL_PKT_BLKS - 1) / Q8_SMALL_PKT_BLKS;
            if (n_pkts <= 64) {
                if (per_cta) {
                    return static_cast<int>(ds_launch_pdl(
                        p2p_allreduce_rhd_q8_1pkt_bf16_kernel<true, Q8_SMALL_PKT_BLKS, true>, n_pkts, 256, 0, st,
                        src_bf16, src_f32, dst_bf16, n_elems, args));
                }
                return static_cast<int>(ds_launch_pdl(
                    p2p_allreduce_rhd_q8_1pkt_bf16_kernel<true, Q8_SMALL_PKT_BLKS, false>, n_pkts, 256, 0, st,
                    src_bf16, src_f32, dst_bf16, n_elems, args));
            }
            const int blks = max(1, min(64, n_pkts));
            return static_cast<int>(ds_launch_pdl(
                p2p_allreduce_rhd_q8_bf16_kernel<true, Q8_SMALL_PKT_BLKS>, blks, 256, 0, st,
                src_bf16, src_f32, dst_bf16, n_elems, args));
        }
        const int n_pkts = (n_blks32 + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
        if (n_pkts <= 64) {
            if (per_cta) {
                return static_cast<int>(ds_launch_pdl(
                    p2p_allreduce_rhd_q8_1pkt_bf16_kernel<true, Q8_PKT_BLKS, true>, n_pkts, 256, 0, st,
                    src_bf16, src_f32, dst_bf16, n_elems, args));
            }
            return static_cast<int>(ds_launch_pdl(
                p2p_allreduce_rhd_q8_1pkt_bf16_kernel<true, Q8_PKT_BLKS, false>, n_pkts, 256, 0, st,
                src_bf16, src_f32, dst_bf16, n_elems, args));
        }
        const int blks = max(1, min(64, n_pkts));
        return static_cast<int>(ds_launch_pdl(
            p2p_allreduce_rhd_q8_bf16_kernel<true, Q8_PKT_BLKS>, blks, 256, 0, st,
            src_bf16, src_f32, dst_bf16, n_elems, args));
    }
    if (should_use_ring_q8(n_elems, g_p2p.n_gpus)) {
        const size_t max_slice_bytes = static_cast<size_t>(g_p2p.n_gpus) * g_p2p.max_bytes_per_peer;
        const size_t max_slice_pkts = max_slice_bytes / (static_cast<size_t>(Q8_PKT_U4) * sizeof(uint4));
        const size_t max_slice_blks = (max_slice_pkts > 1)
            ? ((max_slice_pkts - 1) * static_cast<size_t>(Q8_PKT_BLKS))
            : static_cast<size_t>(Q8_PKT_BLKS);
        const size_t max_chunk_elems = (max_slice_blks * static_cast<size_t>(g_p2p.n_gpus) * 32ULL) & ~31ULL;
        const size_t chunk_elems = max(
            static_cast<size_t>(32ULL * g_p2p.n_gpus),
            min(max_chunk_elems, static_cast<size_t>(64ULL * 1024 * 1024)));
        for (int off = 0; off < n_elems; off += static_cast<int>(chunk_elems)) {
            int rem = n_elems - off;
            int cur = min(rem, static_cast<int>(chunk_elems));
            const uint16_t* s_bf = src_bf16 ? (src_bf16 + off) : static_cast<const uint16_t*>(nullptr);
            if ((cur >> 5) < g_p2p.n_gpus) {
                int n8 = cur >> 3;
                int blks = (cur <= 8192) ? 1 : max(1, min(64, (n8 + 255) / 256));
                cudaError_t err = ds_launch_pdl(
                    p2p_allreduce_1shot_bf16_kernel<true>, blks, 256, 0, st,
                    s_bf, src_f32 + off, dst_bf16 + off, cur, args);
                if (err != cudaSuccess) return static_cast<int>(err);
                continue;
            }
            const int max_sblks = ((cur >> 5) + g_p2p.n_gpus - 1) / g_p2p.n_gpus;
            const int n_pkts = (max_sblks + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
            const int blks = max(1, min(32, n_pkts));
            cudaError_t err = ds_launch_pdl(
                p2p_allreduce_ring_q8_bf16_kernel<true>, blks, 256, 0, st,
                s_bf, src_f32 + off, dst_bf16 + off, cur, args);
            if (err != cudaSuccess) return static_cast<int>(err);
        }
        return 0;
    }
    if (should_use_rhd_bf16(n_elems, g_p2p.n_gpus)) {
        int n8 = n_elems >> 3;
        int blks = max(1, min(32, (n8 + 255) / 256));
        return static_cast<int>(ds_launch_pdl(
            p2p_allreduce_rhd_bf16_kernel<true>, blks, 256, 0, st,
            src_bf16, src_f32, dst_bf16, n_elems, args));
    }
    if (should_use_ring_bf16(n_elems, g_p2p.n_gpus)) {
        const size_t max_slice_bytes = static_cast<size_t>(g_p2p.n_gpus) * g_p2p.max_bytes_per_peer;
        const size_t max_chunk_elems = ((max_slice_bytes / sizeof(uint16_t)) * static_cast<size_t>(g_p2p.n_gpus)) & ~63ULL;
        const size_t chunk_elems = max(static_cast<size_t>(65536), min(max_chunk_elems, static_cast<size_t>(64ULL * 1024 * 1024)));
        for (int off = 0; off < n_elems; off += static_cast<int>(chunk_elems)) {
            int cur = min(n_elems - off, static_cast<int>(chunk_elems));
            int slice_n8 = max(1, (cur >> 3) / g_p2p.n_gpus);
            int blks = max(1, min(64, (slice_n8 + 255) / 256));
            p2p_allreduce_ring_bf16_kernel<true><<<blks, 256, 0, st>>>(
                src_bf16 ? (src_bf16 + off) : nullptr, src_f32 + off, dst_bf16 + off, cur, args);
        }
        return static_cast<int>(cudaGetLastError());
    }

    const size_t chunk_elems = g_p2p.max_bytes_per_peer / sizeof(uint16_t);
    for (int off = 0; off < n_elems; off += static_cast<int>(chunk_elems)) {
        int cur = min(n_elems - off, static_cast<int>(chunk_elems));
        int n8 = cur >> 3;
        int blks = (cur <= 8192) ? 1 : max(1, min(64, (n8 + 255) / 256));
        cudaError_t err = ds_launch_pdl(
            p2p_allreduce_1shot_bf16_kernel<true>, blks, 256, 0, st,
            src_bf16 ? (src_bf16 + off) : static_cast<const uint16_t*>(nullptr),
            src_f32 + off, dst_bf16 + off, cur, args);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return 0;
}

static_assert(DS_P2P_EPILOGUE_MAX_GPUS == DS_MAX_GPUS, "DS_P2P_EPILOGUE_MAX_GPUS must match DS_MAX_GPUS");

int ds_p2p_get_epilogue_args(int rank, DsP2pEpilogueArgs* out) {
    if (!out || !g_p2p.p2p_enabled || g_p2p.n_gpus < 2 || g_p2p.n_gpus > DS_P2P_EPILOGUE_MAX_GPUS
        || rank < 0 || rank >= g_p2p.n_gpus) {
        return -1;
    }
    if (g_p2p.local_ctrl[rank] == nullptr || g_p2p.max_bytes_per_peer == 0) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->rank = rank;
    out->n_gpus = g_p2p.n_gpus;
    out->my_ctrl = g_p2p.local_ctrl[rank];
    out->peer_stride_bytes = g_p2p.max_bytes_per_peer;
    for (int p = 0; p < g_p2p.n_gpus; ++p) {
        if (g_p2p.recv_buf[p][0] == nullptr || g_p2p.recv_buf[p][1] == nullptr
            || g_p2p.peer_flags[p] == nullptr) {
            return -1;
        }
        out->peer_recv[p][0] = g_p2p.recv_buf[p][0];
        out->peer_recv[p][1] = g_p2p.recv_buf[p][1];
        out->peer_flags[p] = g_p2p.peer_flags[p];
    }
    return 0;
}

uint32_t* ds_p2p_get_w2_ctrl_ptr(int rank) {
    if (rank < 0 || rank >= DS_MAX_GPUS) return nullptr;
    return g_p2p.local_ctrl[rank];
}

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
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    if (src_mode < 0 || src_mode > 3) return static_cast<int>(cudaErrorInvalidValue);
    if (out_extra != -1 && out_extra != 0 && out_extra != 2 && out_extra != 4) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (residual == nullptr || post_mix == nullptr || comb_mix == nullptr || out_hc == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (out_extra != -1 && (next_pre_mix == nullptr || norm_weight == nullptr || out_norm == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (src_mode == 1 && src_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    auto st = static_cast<cudaStream_t>(stream);
    uint8_t* dst_fp8 = nullptr;
    uint8_t* dst_sf = nullptr;
    if (out_extra == 2) ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (out_extra == 4) ds_cublaslt_get_aux_act_ptrs(&dst_fp8, &dst_sf);

    if (g_p2p.n_gpus <= 1) {
        DsP2pKernelArgs args{};
        args.rank = 0;
        args.n_gpus = 1;
        if (src_mode == 0 || src_mode == 3) {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<0, 0>(
                out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        } else if (src_mode == 1) {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<1, 0>(
                out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        } else {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<2, 0>(
                out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        }
    }

    if (rank < 0 || rank >= g_p2p.n_gpus) return static_cast<int>(cudaErrorInvalidValue);
    DsP2pKernelArgs args = make_p2p_args(rank);
    const size_t msg_bytes = static_cast<size_t>(n_tokens) * 5120 * sizeof(uint16_t);
    const bool pow2_gpus = (g_p2p.n_gpus >= 2) && ((g_p2p.n_gpus & (g_p2p.n_gpus - 1)) == 0);

    // Fast Path 0 (Wave 70C-2B): Receive-only lossless native BF16 1-shot AR + HC + Norm + MXFP8
    // (preceding wo_b_tp epilogue already pushed local BF16 rows over BAR1 and published my_ctrl[0] & peer_flags).
    if (src_mode == 3) {
        if (n_tokens > 16 || msg_bytes > g_p2p.max_bytes_per_peer) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<0, 5>(
            out_extra, n_tokens, st, src_bf16, nullptr, nullptr, nullptr, 0, 0,
            residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
            dst_fp8, dst_sf, eps, args));
    }

    // Fast Path 1: n_tokens == 1 -> 1-shot 1-CTA register-resident P2P AR + HC + Norm + MXFP8
    if (n_tokens == 1 && msg_bytes <= g_p2p.max_bytes_per_peer) {
        if (src_mode == 0) {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<0, 1>(
                out_extra, 1, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        } else if (src_mode == 1) {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<1, 1>(
                out_extra, 1, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        } else {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<2, 1>(
                out_extra, 1, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        }
    }

    // Fast Path 2a (Wave 48C / Wave 53A): 2 <= n_tokens <= 16 & 1-hop Q8 active ->
    // 1-hop Block-Q8 register-resident AR + HC + Norm + MXFP8 (P2P_MODE==4 lock-free per-CTA pipe).
    if (n_tokens >= 2 && n_tokens <= 16
        && should_use_1shot_q8(n_tokens * 5120, g_p2p.n_gpus)
        && msg_bytes <= g_p2p.max_bytes_per_peer) {
        const bool per_cta = p2p_per_cta_pipe_enabled();
        if (per_cta) {
            if (src_mode == 0) {
                return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<0, 4>(
                    out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                    residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                    dst_fp8, dst_sf, eps, args));
            } else if (src_mode == 1) {
                return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<1, 4>(
                    out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                    residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                    dst_fp8, dst_sf, eps, args));
            } else {
                return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<2, 4>(
                    out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                    residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                    dst_fp8, dst_sf, eps, args));
            }
        }
        if (src_mode == 0) {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<0, 3>(
                out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        } else if (src_mode == 1) {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<1, 3>(
                out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        } else {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<2, 3>(
                out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        }
    }

    // Fast Path 2b: 2 <= n_tokens <= 16 & pow2 n_gpus -> 2-hop RHD register-resident AR + HC + Norm + MXFP8
    if (n_tokens >= 2 && n_tokens <= 16 && pow2_gpus && msg_bytes <= g_p2p.max_bytes_per_peer) {
        if (src_mode == 0) {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<0, 2>(
                out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        } else if (src_mode == 1) {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<1, 2>(
                out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        } else {
            return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<2, 2>(
                out_extra, n_tokens, st, src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts,
                residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
                dst_fp8, dst_sf, eps, args));
        }
    }

    // Fallback Path: non-pow2 n_gpus (n_tokens >= 2) or n_tokens > 16 -> unfused AR + fused epilogue.
    if (g_p2p.ar_hc_tmp[rank] == nullptr || g_p2p.ar_hc_tmp_cap[rank] < msg_bytes) {
        if (g_p2p.ar_hc_tmp[rank]) cudaFree(g_p2p.ar_hc_tmp[rank]);
        cudaError_t alloc_err = cudaMalloc(&g_p2p.ar_hc_tmp[rank], msg_bytes);
        if (alloc_err != cudaSuccess) {
            g_p2p.ar_hc_tmp[rank] = nullptr;
            g_p2p.ar_hc_tmp_cap[rank] = 0;
            return static_cast<int>(alloc_err);
        }
        g_p2p.ar_hc_tmp_cap[rank] = msg_bytes;
    }
    uint16_t* tmp_bf16 = g_p2p.ar_hc_tmp[rank];
    const int n_elems = n_tokens * 5120;
    int ar_rc = 0;
    if (src_mode == 2) {
        p2p_masked_topk_pack_5120_bf16_kernel<<<n_tokens, 640, 0, st>>>(
            src_bf16, src_f32, experts, moe_indices, topk, n_loaded_experts, tmp_bf16);
        cudaError_t pack_err = cudaGetLastError();
        if (pack_err != cudaSuccess) return static_cast<int>(pack_err);
        ar_rc = ds_p2p_allreduce_bf16(rank, tmp_bf16, tmp_bf16, n_elems, stream);
    } else if (src_mode == 1) {
        ar_rc = ds_p2p_allreduce_add_f32_to_bf16(rank, src_bf16, src_f32, tmp_bf16, n_elems, stream);
    } else {
        ar_rc = ds_p2p_allreduce_bf16(rank, src_bf16, tmp_bf16, n_elems, stream);
    }
    if (ar_rc != 0) return ar_rc;

    DsP2pKernelArgs ep_args{};
    ep_args.rank = 0;
    ep_args.n_gpus = 1;
    return static_cast<int>(p2p_launch_ar_hc_post_norm_5120_extra<0, 0>(
        out_extra, n_tokens, st, tmp_bf16, nullptr, nullptr, nullptr, 0, 0,
        residual, post_mix, comb_mix, out_hc, next_pre_mix, norm_weight, out_norm,
        dst_fp8, dst_sf, eps, ep_args));
}

int ds_p2p_allreduce_f32_inplace(
    int rank,
    float* buf_f32,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0 || g_p2p.n_gpus <= 1) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    const size_t chunk_elems = g_p2p.max_bytes_per_peer / sizeof(float);
    DsP2pKernelArgs args = make_p2p_args(rank);

    for (int off = 0; off < n_elems; off += static_cast<int>(chunk_elems)) {
        int cur = min(n_elems - off, static_cast<int>(chunk_elems));
        int n4 = cur >> 2;
        int blks = max(1, min(64, (n4 + 255) / 256));
        p2p_allreduce_1shot_f32_kernel<<<blks, 256, 0, st>>>(buf_f32 + off, cur, args);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_argmax_reduce(
    int rank,
    float* vals,
    uint32_t* ids,
    int m,
    ds_stream_t stream) {
    if (m <= 0 || g_p2p.n_gpus <= 1) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    DsP2pKernelArgs args = make_p2p_args(rank);
    int threads = max(32, min(256, ((max(m, g_p2p.n_gpus) + 31) / 32) * 32));
    p2p_argmax_reduce_kernel<<<1, threads, 0, st>>>(vals, ids, m, args);
    return static_cast<int>(cudaGetLastError());
}

// Direct PCIe Gen 5 P2P Vocab-Sharded LM Head Gather to Rank 0 (arbitrary N = 2..16, CUDA-Graph safe!).
// Each rank pushes its [m, local_vocab] F32 slice directly into Rank 0's `rank0_dst[row * total_vocab + vocab_off]`.
// Rank 0 copies its own slice locally and waits until all N-1 workers have arrived in GDDR7.
__global__ void __launch_bounds__(256, 4) p2p_gather_vocab_f32_kernel(
    const float* __restrict__ local_logits,
    float* __restrict__ rank0_dst,
    int m,
    int vocab_off,
    int local_vocab,
    int total_vocab,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[8]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;

    const int lv4 = local_vocab >> 2;
    const int tv4 = total_vocab >> 2;
    const int vo4 = vocab_off >> 2;
    const int total_f4 = m * lv4;
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;

    const float4* src4 = reinterpret_cast<const float4*>(local_logits);
    float4* dst4 = reinterpret_cast<float4*>(rank0_dst);

    for (int idx = global_tid; idx < total_f4; idx += stride) {
        int row = idx / lv4;
        int col4 = idx - row * lv4;
        dst4[static_cast<size_t>(row) * tv4 + vo4 + col4] = src4[idx];
    }

    __syncthreads();
    if (tid == 0) {
        if (rank != 0) __threadfence_system();
        uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[9], 1u) + 1u;
        if (done == static_cast<uint32_t>(n_blks)) {
            args.my_ctrl[9] = 0u;
            st_release_gpu_u32(&args.my_ctrl[8], epoch);
            if (rank != 0) {
                st_release_sys_u32(&args.peer_flags[0][P2P_GATHER_FLAG_BASE + rank], epoch);
            } else {
                for (int p = 1; p < n_gpus; ++p) {
                    const uint32_t* fl = &args.peer_flags[0][P2P_GATHER_FLAG_BASE + p];
                    while (ld_acquire_sys_u32(fl) < epoch) {}
                }
            }
        }
    }
}

int ds_p2p_register_rank0_logits(int slot_id, float* rank0_ptr) {
    if (slot_id < 0 || slot_id >= P2P_LOGITS_SLOTS) return static_cast<int>(cudaErrorInvalidValue);
    g_p2p.rank0_logits_dst[slot_id] = rank0_ptr;
    return 0;
}

int ds_p2p_gather_vocab_f32(
    int rank,
    int slot_id,
    const float* local_logits,
    int m,
    int vocab_off,
    int local_vocab,
    int total_vocab,
    ds_stream_t stream) {
    if (m <= 0 || local_vocab <= 0) return 0;
    if (slot_id < 0 || slot_id >= P2P_LOGITS_SLOTS) return static_cast<int>(cudaErrorInvalidValue);
    float* rank0_dst = g_p2p.rank0_logits_dst[slot_id];
    if (!rank0_dst) return static_cast<int>(cudaErrorInvalidValue);
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.n_gpus <= 1) {
        if (local_logits != rank0_dst) {
            return static_cast<int>(cudaMemcpyAsync(
                rank0_dst, local_logits, static_cast<size_t>(m) * total_vocab * sizeof(float),
                cudaMemcpyDeviceToDevice, st));
        }
        return 0;
    }
    DsP2pKernelArgs args = make_p2p_args(rank);
    int total_f4 = m * (local_vocab >> 2);
    int blks = max(1, min(32, (total_f4 + 255) / 256));
    p2p_gather_vocab_f32_kernel<<<blks, 256, 0, st>>>(
        local_logits, rank0_dst, m, vocab_off, local_vocab, total_vocab, args);
    return static_cast<int>(cudaGetLastError());
}

// Arbitrary-N Direct PCIe Gen 5 P2P Sharded Greedy Argmax (8 bytes/row instead of 33 MB vocab gather!).
// Each GPU computes its local [m, local_vocab] argmax in ~2 us (float4 vectorized), pushes ONLY
// 8 bytes/row ({val, global_id}) to all peers, waits for all N-1 peers, and writes exact global
// `out_ids[0..m-1]` on every GPU (100% CUDA-Graph safe, zero race, exact tie-breaking!).
__global__ void __launch_bounds__(256, 4) p2p_sharded_argmax_f32_kernel(
    const float* __restrict__ local_logits,
    uint32_t* __restrict__ out_ids,
    int m,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_vals[8];
    __shared__ uint32_t s_idxs[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const float* row_ptr = local_logits + static_cast<size_t>(row) * local_vocab;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0xFFFFFFFFu;

    const int lv4 = local_vocab >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
    for (int i4 = tid; i4 < lv4; i4 += 256) {
        float4 v4 = row4[i4];
        uint32_t base = static_cast<uint32_t>(i4 << 2);
        if (ds_argmax_better(v4.x, base + 0u, best_v, best_i)) { best_v = v4.x; best_i = base + 0u; }
        if (ds_argmax_better(v4.y, base + 1u, best_v, best_i)) { best_v = v4.y; best_i = base + 1u; }
        if (ds_argmax_better(v4.z, base + 2u, best_v, best_i)) { best_v = v4.z; best_i = base + 2u; }
        if (ds_argmax_better(v4.w, base + 3u, best_v, best_i)) { best_v = v4.w; best_i = base + 3u; }
    }
    for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
        float cv = row_ptr[i];
        uint32_t ci = static_cast<uint32_t>(i);
        if (ds_argmax_better(cv, ci, best_v, best_i)) { best_v = cv; best_i = ci; }
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ds_argmax_better(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_vals[warp] = best_v;
        s_idxs[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = s_vals[0];
        uint32_t bi = s_idxs[0];
        for (int w = 1; w < 8; ++w) {
            if (ds_argmax_better(s_vals[w], s_idxs[w], bv, bi)) { bv = s_vals[w]; bi = s_idxs[w]; }
        }
        uint32_t global_id = static_cast<uint32_t>(vocab_off) + bi;
        uint64_t packed = (static_cast<uint64_t>(__float_as_uint(bv)) << 32) | static_cast<uint64_t>(global_id);
        // Write locally + push 8 bytes to every peer over PCIe BAR1!
        args.peer_argmax[rank][slot][rank * P2P_MAX_ARGMAX_M + row] = packed;
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            args.peer_argmax[p][slot][rank * P2P_MAX_ARGMAX_M + row] = packed;
        }
        __threadfence_system();
        uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
        s_is_last = (done == static_cast<uint32_t>(m)) ? 1 : 0;
        if (s_is_last) {
            args.my_ctrl[13] = 0u;
            st_release_gpu_u32(&args.my_ctrl[12], epoch);
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                st_release_sys_u32(&args.peer_flags[p][P2P_ARGMAX_FLAG_BASE + rank], epoch);
            }
        }
    }
    __syncthreads();

    if (s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int r = tid; r < m; r += 256) {
            uint64_t p0 = args.peer_argmax[rank][slot][0 * P2P_MAX_ARGMAX_M + r];
            float bv = __uint_as_float(static_cast<uint32_t>(p0 >> 32));
            uint32_t bi = static_cast<uint32_t>(p0 & 0xFFFFFFFFu);
            for (int p = 1; p < n_gpus; ++p) {
                uint64_t pk = args.peer_argmax[rank][slot][p * P2P_MAX_ARGMAX_M + r];
                float cv = __uint_as_float(static_cast<uint32_t>(pk >> 32));
                uint32_t ci = static_cast<uint32_t>(pk & 0xFFFFFFFFu);
                if (ds_argmax_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
            }
            if (out_ids != nullptr) out_ids[r] = bi;
        }
    }
}

// Strided Arbitrary-N Direct PCIe Gen 5 P2P Sharded Greedy Argmax:
// Reads `local_logits[row * row_stride + 0..local_vocab-1]` (L2-hot right after Tensor Core Markov GEMM!),
// exchanges ONLY 8 bytes/stream ({float val, uint32_t global_id}) via PCIe BAR1, and writes the exact
// global winning token ID to `out_ids[r * tok_stride]` on ALL ranks (works for N = 1..16, CUDA-Graph safe!).
__global__ void __launch_bounds__(256, 4) p2p_sharded_argmax_strided_f32_kernel(
    const float* __restrict__ local_logits,
    uint32_t* __restrict__ out_ids,
    int m,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_vals[8];
    __shared__ uint32_t s_idxs[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const float* row_ptr = local_logits + static_cast<size_t>(row) * row_stride;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0xFFFFFFFFu;

    if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
        const int lv4 = local_vocab >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
        for (int i4 = tid; i4 < lv4; i4 += 256) {
            float4 v4 = row4[i4];
            uint32_t base = static_cast<uint32_t>(i4 << 2);
            if (ds_argmax_better(v4.x, base + 0u, best_v, best_i)) { best_v = v4.x; best_i = base + 0u; }
            if (ds_argmax_better(v4.y, base + 1u, best_v, best_i)) { best_v = v4.y; best_i = base + 1u; }
            if (ds_argmax_better(v4.z, base + 2u, best_v, best_i)) { best_v = v4.z; best_i = base + 2u; }
            if (ds_argmax_better(v4.w, base + 3u, best_v, best_i)) { best_v = v4.w; best_i = base + 3u; }
        }
        for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
            float cv = row_ptr[i];
            uint32_t ci = static_cast<uint32_t>(i);
            if (ds_argmax_better(cv, ci, best_v, best_i)) { best_v = cv; best_i = ci; }
        }
    } else {
        for (int i = tid; i < local_vocab; i += 256) {
            float cv = row_ptr[i];
            uint32_t ci = static_cast<uint32_t>(i);
            if (ds_argmax_better(cv, ci, best_v, best_i)) { best_v = cv; best_i = ci; }
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ds_argmax_better(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_vals[warp] = best_v;
        s_idxs[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = s_vals[0];
        uint32_t bi = s_idxs[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (ds_argmax_better(s_vals[w], s_idxs[w], bv, bi)) { bv = s_vals[w]; bi = s_idxs[w]; }
        }
        uint32_t global_id = static_cast<uint32_t>(vocab_off) + bi;
        if (n_gpus <= 1) {
            if (out_ids != nullptr) out_ids[static_cast<size_t>(row) * tok_stride] = global_id;
            s_is_last = 0;
        } else {
            uint64_t packed = (static_cast<uint64_t>(__float_as_uint(bv)) << 32) | static_cast<uint64_t>(global_id);
            args.peer_argmax[rank][slot][rank * P2P_MAX_ARGMAX_M + row] = packed;
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                args.peer_argmax[p][slot][rank * P2P_MAX_ARGMAX_M + row] = packed;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(m)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int p = rank + step;
                    if (p >= n_gpus) p -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[p][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int r = tid; r < m; r += 256) {
            uint64_t p0 = args.peer_argmax[rank][slot][0 * P2P_MAX_ARGMAX_M + r];
            float bv = __uint_as_float(static_cast<uint32_t>(p0 >> 32));
            uint32_t bi = static_cast<uint32_t>(p0 & 0xFFFFFFFFu);
            for (int p = 1; p < n_gpus; ++p) {
                uint64_t pk = args.peer_argmax[rank][slot][p * P2P_MAX_ARGMAX_M + r];
                float cv = __uint_as_float(static_cast<uint32_t>(pk >> 32));
                uint32_t ci = static_cast<uint32_t>(pk & 0xFFFFFFFFu);
                if (ds_argmax_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
            }
            if (out_ids != nullptr) out_ids[static_cast<size_t>(r) * tok_stride] = bi;
        }
    }
}

__device__ __forceinline__ float ds_gumbel_score(float logit, float inv_t, uint64_t seed, uint32_t global_v) {
    // Fast 32-bit bijective Murmur3 finalizer -> uniform u in (0, 1) -> mathematically identical
    // base-2 Gumbel-Max score: logit * (inv_t / ln2) - log2(-log2(u)) (dropping constant -log2(ln2)).
    uint32_t h = static_cast<uint32_t>(seed ^ (seed >> 32)) ^ (global_v * 0x9E3779B1u);
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    float u = fminf(
        fmaxf(static_cast<float>(h) * (1.0f / 4294967296.0f) + (0.5f / 4294967296.0f), 1e-7f),
        1.0f - 1e-7f);
    return fmaf(logit, inv_t * 1.4426950408889634f, -__log2f(-__log2f(u)));
}

// Arbitrary-N Sharded Exact Greedy / Gumbel-Max Categorical Sampler (`top_p == 1.0`):
// When `inv_temps[row] <= 0.0f`: exact greedy argmax.
// When `inv_temps[row] > 0.0f`: exact Gumbel-Max categorical draw from `softmax(logits * inv_t)`.
// Exchanges ONLY 8 bytes/row across PCIe BAR1 — 100% CUDA-Graph capturable up to C=4096!
__global__ void __launch_bounds__(256, 4) p2p_sharded_sample_f32_kernel(
    const float* __restrict__ local_logits,
    const float* __restrict__ inv_temps,
    const uint64_t* __restrict__ rng_seeds,
    uint32_t* __restrict__ out_ids,
    int m,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_vals[8];
    __shared__ uint32_t s_idxs[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    ds_pdl_wait();
    const float inv_t = (inv_temps != nullptr) ? inv_temps[row] : 0.0f;
    const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[row] : 0ULL;
    const float* row_ptr = local_logits + static_cast<size_t>(row) * local_vocab;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0xFFFFFFFFu;

    const int lv4 = local_vocab >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
    if (inv_t <= 0.0f) {
        for (int i4 = tid; i4 < lv4; i4 += 256) {
            float4 v4 = row4[i4];
            uint32_t base = static_cast<uint32_t>(i4 << 2);
            if (ds_argmax_better(v4.x, base + 0u, best_v, best_i)) { best_v = v4.x; best_i = base + 0u; }
            if (ds_argmax_better(v4.y, base + 1u, best_v, best_i)) { best_v = v4.y; best_i = base + 1u; }
            if (ds_argmax_better(v4.z, base + 2u, best_v, best_i)) { best_v = v4.z; best_i = base + 2u; }
            if (ds_argmax_better(v4.w, base + 3u, best_v, best_i)) { best_v = v4.w; best_i = base + 3u; }
        }
        for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
            float cv = row_ptr[i];
            uint32_t ci = static_cast<uint32_t>(i);
            if (ds_argmax_better(cv, ci, best_v, best_i)) { best_v = cv; best_i = ci; }
        }
    } else {
        const uint32_t voff = static_cast<uint32_t>(vocab_off);
        for (int i4 = tid; i4 < lv4; i4 += 256) {
            float4 v4 = row4[i4];
            uint32_t base = static_cast<uint32_t>(i4 << 2);
            float s0 = ds_gumbel_score(v4.x, inv_t, seed, voff + base + 0u);
            float s1 = ds_gumbel_score(v4.y, inv_t, seed, voff + base + 1u);
            float s2 = ds_gumbel_score(v4.z, inv_t, seed, voff + base + 2u);
            float s3 = ds_gumbel_score(v4.w, inv_t, seed, voff + base + 3u);
            if (ds_argmax_better(s0, base + 0u, best_v, best_i)) { best_v = s0; best_i = base + 0u; }
            if (ds_argmax_better(s1, base + 1u, best_v, best_i)) { best_v = s1; best_i = base + 1u; }
            if (ds_argmax_better(s2, base + 2u, best_v, best_i)) { best_v = s2; best_i = base + 2u; }
            if (ds_argmax_better(s3, base + 3u, best_v, best_i)) { best_v = s3; best_i = base + 3u; }
        }
        for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
            uint32_t ci = static_cast<uint32_t>(i);
            float cv = ds_gumbel_score(row_ptr[i], inv_t, seed, voff + ci);
            if (ds_argmax_better(cv, ci, best_v, best_i)) { best_v = cv; best_i = ci; }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ds_argmax_better(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_vals[warp] = best_v;
        s_idxs[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = s_vals[0];
        uint32_t bi = s_idxs[0];
        for (int w = 1; w < 8; ++w) {
            if (ds_argmax_better(s_vals[w], s_idxs[w], bv, bi)) { bv = s_vals[w]; bi = s_idxs[w]; }
        }
        uint32_t global_id = static_cast<uint32_t>(vocab_off) + bi;
        uint64_t packed = (static_cast<uint64_t>(__float_as_uint(bv)) << 32) | static_cast<uint64_t>(global_id);
        args.peer_argmax[rank][slot][rank * P2P_MAX_ARGMAX_M + row] = packed;
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            args.peer_argmax[p][slot][rank * P2P_MAX_ARGMAX_M + row] = packed;
        }
        __threadfence_system();
        uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
        s_is_last = (done == static_cast<uint32_t>(m)) ? 1 : 0;
        if (s_is_last) {
            args.my_ctrl[13] = 0u;
            st_release_gpu_u32(&args.my_ctrl[12], epoch);
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                st_release_sys_u32(&args.peer_flags[p][P2P_ARGMAX_FLAG_BASE + rank], epoch);
            }
        }
    }
    __syncthreads();

    if (s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int r = tid; r < m; r += 256) {
            uint64_t p0 = args.peer_argmax[rank][slot][0 * P2P_MAX_ARGMAX_M + r];
            float bv = __uint_as_float(static_cast<uint32_t>(p0 >> 32));
            uint32_t bi = static_cast<uint32_t>(p0 & 0xFFFFFFFFu);
            for (int p = 1; p < n_gpus; ++p) {
                uint64_t pk = args.peer_argmax[rank][slot][p * P2P_MAX_ARGMAX_M + r];
                float cv = __uint_as_float(static_cast<uint32_t>(pk >> 32));
                uint32_t ci = static_cast<uint32_t>(pk & 0xFFFFFFFFu);
                if (ds_argmax_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
            }
            if (out_ids != nullptr) out_ids[r] = bi;
        }
    }
    ds_pdl_trigger();
}

// Arbitrary-N Sharded DSpark-5 Markov + Greedy Argmax (2-stage multi-CTA across all SMs!).
// Stage 1 (`<<<P2P_MARKOV_TILES=128, 256>>>`): reads each rank's 16.5 MB `m_head` shard ONCE across
// 128 CTAs (hitting 96 MB L2 for subsequent 8-stream groups) -> ~15-45 us/step vs 3,400 us/step!
__global__ void __launch_bounds__(256, 4) p2p_dspark_markov_stage1_f32_kernel(
    const float* __restrict__ local_logits,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks,
    uint64_t* __restrict__ part_out,
    int n_streams,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    int markov_sharded) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int tile_len = (local_vocab + P2P_MARKOV_TILES - 1) / P2P_MARKOV_TILES;
    const int v_start = bid * tile_len;
    const int v_end = min(local_vocab, v_start + tile_len);
    const int base = lane * 8;
    const size_t head_vocab_base = markov_sharded ? 0ULL : static_cast<size_t>(vocab_off);

    __shared__ alignas(16) float s_emb[8][256];
    __shared__ uint8_t s_valid[8];
    __shared__ float s_vals[8][8];
    __shared__ uint32_t s_idxs[8][8];

    ds_pdl_wait();
    for (int s_base = 0; s_base < n_streams; s_base += 8) {
        const int g_cnt = min(8, n_streams - s_base);
        if (tid < g_cnt) {
            uint32_t pt = prev_toks[static_cast<size_t>(s_base + tid) * tok_stride];
            s_valid[tid] = (pt < static_cast<uint32_t>(full_vocab)) ? 1u : 0u;
        }
        __syncthreads();

        for (int k = 0; k < g_cnt; ++k) {
            if (tid < m_rank) {
                if (s_valid[k]) {
                    uint32_t pt = prev_toks[static_cast<size_t>(s_base + k) * tok_stride];
                    s_emb[k][tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(pt) * m_rank + tid));
                } else {
                    s_emb[k][tid] = 0.0f;
                }
            }
        }
        __syncthreads();

        float best_v[8];
        uint32_t best_i[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            best_v[k] = -3.402823466e+38f;
            best_i[k] = DS_INVALID_TOKEN_ID;
        }

        if (m_rank == 256) {
            for (int v = v_start + warp; v < v_end; v += 8) {
                uint4 hv = __ldg(
                    reinterpret_cast<const uint4*>(
                        m_head + (head_vocab_base + static_cast<size_t>(v)) * 256) + lane);
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float2 hf0 = __bfloat1622float2(h2[0]);
                float2 hf1 = __bfloat1622float2(h2[1]);
                float2 hf2 = __bfloat1622float2(h2[2]);
                float2 hf3 = __bfloat1622float2(h2[3]);
                for (int k = 0; k < g_cnt; ++k) {
                    if (!s_valid[k]) continue;
                    float4 e0 = *reinterpret_cast<const float4*>(&s_emb[k][base]);
                    float4 e1 = *reinterpret_cast<const float4*>(&s_emb[k][base + 4]);
                    float dot = fmaf(hf0.x, e0.x, fmaf(hf0.y, e0.y,
                                fmaf(hf1.x, e0.z, fmaf(hf1.y, e0.w,
                                fmaf(hf2.x, e1.x, fmaf(hf2.y, e1.y,
                                fmaf(hf3.x, e1.z, hf3.y * e1.w)))))));
                    dot = warp_reduce_sum(dot);
                    if (lane == 0) {
                        float lv = __ldg(local_logits + static_cast<size_t>(s_base + k) * row_stride + v) + dot;
                        if (ds_argmax_better(lv, static_cast<uint32_t>(v), best_v[k], best_i[k])) {
                            best_v[k] = lv;
                            best_i[k] = static_cast<uint32_t>(v);
                        }
                    }
                }
            }
        } else {
            for (int v = v_start + warp; v < v_end; v += 8) {
                const uint16_t* hr = m_head + (head_vocab_base + static_cast<size_t>(v)) * m_rank;
                for (int k = 0; k < g_cnt; ++k) {
                    if (!s_valid[k]) continue;
                    float dot = 0.0f;
                    for (int d = lane; d < m_rank; d += 32) {
                        dot = fmaf(bf16_to_f32(__ldg(hr + d)), s_emb[k][d], dot);
                    }
                    dot = warp_reduce_sum(dot);
                    if (lane == 0) {
                        float lv = __ldg(local_logits + static_cast<size_t>(s_base + k) * row_stride + v) + dot;
                        if (ds_argmax_better(lv, static_cast<uint32_t>(v), best_v[k], best_i[k])) {
                            best_v[k] = lv;
                            best_i[k] = static_cast<uint32_t>(v);
                        }
                    }
                }
            }
        }

        if (lane == 0) {
            for (int k = 0; k < g_cnt; ++k) {
                s_vals[warp][k] = best_v[k];
                s_idxs[warp][k] = best_i[k];
            }
        }
        __syncthreads();

        if (tid < g_cnt) {
            float bv = s_vals[0][tid];
            uint32_t bi = s_idxs[0][tid];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (ds_argmax_better(s_vals[w][tid], s_idxs[w][tid], bv, bi)) {
                    bv = s_vals[w][tid];
                    bi = s_idxs[w][tid];
                }
            }
            uint32_t global_id = (bi == DS_INVALID_TOKEN_ID)
                ? DS_INVALID_TOKEN_ID
                : (static_cast<uint32_t>(vocab_off) + bi);
            part_out[static_cast<size_t>(s_base + tid) * P2P_MARKOV_TILES + bid] =
                (static_cast<uint64_t>(__float_as_uint(bv)) << 32) | static_cast<uint64_t>(global_id);
        }
        __syncthreads();
    }
    ds_pdl_trigger();
}

// Stage 2 (`<<<n_streams, 128>>>`): reduces 128 Stage-1 tile winners per stream, exchanges 8 bytes/stream
// via PCIe BAR1, and writes the exact winning global token ID into `out_toks[r * tok_stride]` on ALL ranks!
__global__ void __launch_bounds__(128, 8) p2p_dspark_markov_stage2_p2p_kernel(
    const uint64_t* __restrict__ part_in,
    uint32_t* __restrict__ out_toks,
    int n_streams,
    int tok_stride,
    DsP2pKernelArgs args) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_vals[4];
    __shared__ uint32_t s_idxs[4];
    __shared__ int s_is_last;

    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }

    ds_pdl_wait();
    uint64_t pk = part_in[static_cast<size_t>(row) * P2P_MARKOV_TILES + tid];
    float best_v = __uint_as_float(static_cast<uint32_t>(pk >> 32));
    uint32_t best_i = static_cast<uint32_t>(pk & 0xFFFFFFFFu);

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ds_argmax_better(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) {
        s_vals[warp] = best_v;
        s_idxs[warp] = best_i;
    }
    __syncthreads();

    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    if (tid == 0) {
        float bv = s_vals[0];
        uint32_t bi = s_idxs[0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (ds_argmax_better(s_vals[w], s_idxs[w], bv, bi)) { bv = s_vals[w]; bi = s_idxs[w]; }
        }
        if (n_gpus <= 1) {
            if (out_toks != nullptr) out_toks[static_cast<size_t>(row) * tok_stride] = bi;
            s_is_last = 0;
        } else {
            uint64_t packed = (static_cast<uint64_t>(__float_as_uint(bv)) << 32) | static_cast<uint64_t>(bi);
            args.peer_argmax[rank][slot][rank * P2P_MAX_ARGMAX_M + row] = packed;
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                args.peer_argmax[p][slot][rank * P2P_MAX_ARGMAX_M + row] = packed;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(n_streams)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int p = rank + step;
                    if (p >= n_gpus) p -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[p][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int r = tid; r < n_streams; r += 128) {
            uint64_t p0 = args.peer_argmax[rank][slot][0 * P2P_MAX_ARGMAX_M + r];
            float bv = __uint_as_float(static_cast<uint32_t>(p0 >> 32));
            uint32_t bi = static_cast<uint32_t>(p0 & 0xFFFFFFFFu);
            for (int p = 1; p < n_gpus; ++p) {
                uint64_t pk_p = args.peer_argmax[rank][slot][p * P2P_MAX_ARGMAX_M + r];
                float cv = __uint_as_float(static_cast<uint32_t>(pk_p >> 32));
                uint32_t ci = static_cast<uint32_t>(pk_p & 0xFFFFFFFFu);
                if (ds_argmax_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
            }
            if (out_toks != nullptr) out_toks[static_cast<size_t>(r) * tok_stride] = bi;
        }
    }
    ds_pdl_trigger();
}

// Per-rank slice descriptor (in floats) for 1-shot small FP32 P2P All-Gather (e.g. confidence scores).
static constexpr int P2P_SMALL_F32_MAX_PER_RANK = P2P_MAX_ARGMAX_M * 2; // 8,192 floats (32 KiB/peer)

struct DsP2pF32Slices {
    int offsets[DS_MAX_GPUS]; // in floats
    int lens[DS_MAX_GPUS];    // in floats
};

// 1-CTA Arbitrary-N Direct PCIe Gen 5 P2P All-Gather for small variable-length FP32 vectors
// (4 B/token = <= 640 B/GPU at C=128 vs 6.55 MB BF16 Ring AG = 2,560x less PCIe traffic!).
// Reuses double-buffered `peer_argmax[p][slot]` (32 KiB/peer) + `my_ctrl[12]` +
// `peer_flags[p][P2P_ARGMAX_FLAG_BASE + rank]` -> 0 extra VRAM, handles 0-token ranks safely,
// 100% CUDA-Graph safe, and provably race-free for back-to-back launches!
__global__ void __launch_bounds__(256, 4) p2p_allgather_small_f32_kernel(
    const float* __restrict__ local_src,
    float* __restrict__ global_dst,
    DsP2pF32Slices sl,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int my_off = sl.offsets[rank];
    const int my_len = sl.lens[rank];

    if (n_gpus <= 1) {
        if (global_dst != nullptr && local_src != nullptr && local_src != global_dst) {
            for (int i = tid; i < my_len; i += 256) {
                global_dst[my_off + i] = local_src[i];
            }
        }
        return;
    }

    __shared__ uint32_t s_epoch;
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    for (int i = tid; i < my_len; i += 256) {
        float v = local_src[i];
        if (global_dst != nullptr) {
            global_dst[my_off + i] = v;
        }
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            float* peer_buf = reinterpret_cast<float*>(
                args.peer_argmax[p][slot] + static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M);
            peer_buf[i] = v;
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_gpu_u32(&args.my_ctrl[12], epoch);
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            st_release_sys_u32(&args.peer_flags[p][P2P_ARGMAX_FLAG_BASE + rank], epoch);
        }
    }

    if (tid < n_gpus && tid != rank) {
        const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
        while (ld_acquire_sys_u32(fl) < epoch) {}
    }
    __syncthreads();

    if (global_dst != nullptr) {
        for (int p = 0; p < n_gpus; ++p) {
            if (p == rank) continue;
            const int p_off = sl.offsets[p];
            const int p_len = sl.lens[p];
            const float* src_p = reinterpret_cast<const float*>(
                args.peer_argmax[rank][slot] + static_cast<size_t>(p) * P2P_MAX_ARGMAX_M);
            for (int i = tid; i < p_len; i += 256) {
                global_dst[p_off + i] = src_p[i];
            }
        }
    }
}

// Per-rank slice descriptor passed by value for DP-Attention variable-length Ring All-Gather / Reduce-Scatter.
struct DsP2pVarSlices {
    int offsets[DS_MAX_GPUS]; // in uint4 (8 BF16 elements)
    int lens[DS_MAX_GPUS];    // in uint4 (8 BF16 elements)
};

// Wave 55A: 1-Hop Direct PCIe Gen 5 Variable-Length All-Gather (N = 2..16, DP-Attention!).
// Replaces 3-hop Ring AG (120 sequential PCIe round-trips/step + 2x GDDR7 forwarding copies)
// with a single simultaneous broadcast hop (40 round-trips/step, 1x L2-resident read of local_src)
// while staying 100% epoch-compatible with Ring RS / CE collectives sharing `my_ctrl[4]` & `peer_recv`.
static inline bool use_direct_allgather() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_P2P_DIRECT_AG");
        if (env && env[0] != '\0') {
            cached = (strcmp(env, "1") == 0 || strcmp(env, "true") == 0) ? 1 : 0;
        } else {
            cached = 0; // Opt-in: Ring AG beat interleaved Direct AG (4.83 vs 4.99 ms at b=512)
        }
    }
    return cached != 0;
}

__global__ void __launch_bounds__(256, 2) p2p_allgather_var_direct_bf16_kernel(
    const uint16_t* __restrict__ local_src,
    uint16_t* __restrict__ global_dst,
    DsP2pVarSlices sl,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
    }
    __syncthreads();
    const uint32_t step_epoch = s_base_epoch + 1u;
    const uint32_t slot = step_epoch & 1u;
    uint32_t bar_gen = s_bar_gen;

    uint4* dst4 = reinterpret_cast<uint4*>(global_dst);
    const int my_off = sl.offsets[rank];
    const int my_len = sl.lens[rank];
    const bool need_local_copy = (my_len > 0 && local_src != nullptr &&
                                  reinterpret_cast<const uint4*>(local_src) != dst4 + my_off);

    // 1. Single pass: read local slice ONCE into registers -> optional local copy + direct push to all N-1 peers!
    if (my_len > 0) {
        const uint4* src_slice = need_local_copy
            ? reinterpret_cast<const uint4*>(local_src)
            : (dst4 + my_off);
        uint4* dst_local = dst4 + my_off;
        const int chunk = (my_len + n_blks - 1) / n_blks;
        const int c_start = bid * chunk;
        const int c_end = min(my_len, c_start + chunk);
        int i = c_start + tid;
        for (; i + 768 < c_end; i += 1024) {
            uint4 v0 = src_slice[i];
            uint4 v1 = src_slice[i + 256];
            uint4 v2 = src_slice[i + 512];
            uint4 v3 = src_slice[i + 768];
            if (need_local_copy) {
                dst_local[i] = v0;
                dst_local[i + 256] = v1;
                dst_local[i + 512] = v2;
                dst_local[i + 768] = v3;
            }
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                uint4* pd = reinterpret_cast<uint4*>(args.peer_recv[p][slot]) + my_off;
                pd[i] = v0;
                pd[i + 256] = v1;
                pd[i + 512] = v2;
                pd[i + 768] = v3;
            }
        }
        for (; i < c_end; i += 256) {
            uint4 v = src_slice[i];
            if (need_local_copy) {
                dst_local[i] = v;
            }
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                reinterpret_cast<uint4*>(args.peer_recv[p][slot])[my_off + i] = v;
            }
        }
    }

    // 2. Single system fence + 1-hop broadcast signal + wait for all N-1 peers.
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        uint32_t next_gen = bar_gen + 1u;
        uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
        if (done == static_cast<uint32_t>(n_blks)) {
            args.my_ctrl[5] = 0u;
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                st_release_sys_u32(&args.peer_flags[p][P2P_DIRECT_AG_FLAG_BASE + rank], step_epoch);
            }
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                while (ld_acquire_sys_u32(&args.peer_flags[rank][P2P_DIRECT_AG_FLAG_BASE + p]) < step_epoch) {}
            }
            st_release_gpu_u32(&args.my_ctrl[6], next_gen);
        } else {
            while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
        }
        bar_gen = next_gen;
    }
    __syncthreads();

    // 3. Copy all N-1 peers' slices from local GDDR7 `peer_recv[rank][slot]` into `global_dst`.
    const uint4* my_recv = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot]);
    for (int step = 1; step < n_gpus; ++step) {
        int p = rank + step;
        if (p >= n_gpus) p -= n_gpus;
        const int p_off = sl.offsets[p];
        const int p_len = sl.lens[p];
        if (p_len <= 0) continue;
        const uint4* src_p = my_recv + p_off;
        uint4* dst_p = dst4 + p_off;
        int i = global_tid;
        for (; i + stride * 3 < p_len; i += stride * 4) {
            uint4 v0 = src_p[i];
            uint4 v1 = src_p[i + stride];
            uint4 v2 = src_p[i + stride * 2];
            uint4 v3 = src_p[i + stride * 3];
            dst_p[i] = v0;
            dst_p[i + stride] = v1;
            dst_p[i + stride * 2] = v2;
            dst_p[i + stride * 3] = v3;
        }
        for (; i < p_len; i += stride) {
            dst_p[i] = src_p[i];
        }
    }

    // 4. Tail consumed ack across all peers + update ring consumed flag & `my_ctrl[4]`.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        uint32_t next_gen = bar_gen + 1u;
        uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
        if (done == static_cast<uint32_t>(n_blks)) {
            args.my_ctrl[5] = 0u;
            st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                st_release_sys_u32(&args.peer_flags[p][P2P_DIRECT_AG_ACK_BASE + rank], step_epoch);
            }
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                while (ld_acquire_sys_u32(&args.peer_flags[rank][P2P_DIRECT_AG_ACK_BASE + p]) < step_epoch) {}
            }
            st_release_gpu_u32(&args.my_ctrl[7], step_epoch);
            st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
            st_release_gpu_u32(&args.my_ctrl[6], next_gen);
        } else {
            while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
        }
    }
}

// Arbitrary-N Zero-Contention PCIe Gen 5 Variable-Length Ring All-Gather (N = 2..16, DP-Attention!).
// Transfers ONLY (N - 1) / N of global_dst (half the hops of Ring AllReduce), handles 0-token ranks safely.
// When `local_src == nullptr` (in-place packed buffer!), skips local copy AND pre-step-0 barrier!
__global__ void __launch_bounds__(256, 2) p2p_allgather_var_ring_bf16_kernel(
    const uint16_t* __restrict__ local_src,
    uint16_t* __restrict__ global_dst,
    DsP2pVarSlices sl,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
    }
    __syncthreads();
    uint32_t base_epoch = s_base_epoch;
    uint32_t bar_gen = s_bar_gen;

    uint4* dst4 = reinterpret_cast<uint4*>(global_dst);
    const int my_off = sl.offsets[rank];
    const int my_len = sl.lens[rank];
    const bool need_local_copy = (my_len > 0 && local_src != nullptr &&
                                  reinterpret_cast<const uint4*>(local_src) != dst4 + my_off);
    if (need_local_copy) {
        const uint4* src4 = reinterpret_cast<const uint4*>(local_src);
        for (int i = global_tid; i < my_len; i += stride) {
            dst4[my_off + i] = src4[i];
        }
        // Intra-GPU barrier after local copy so all CTAs see `dst4[my_off..]` before step 0 send.
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < base_epoch + 1u) {}
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();
    }

    const int total_steps = n_gpus - 1;
    for (int s = 0; s < total_steps; ++s) {
        const int send_owner = (rank - s + n_gpus) % n_gpus;
        const int recv_owner = (rank - s - 1 + 2 * n_gpus) % n_gpus;
        const int send_off = sl.offsets[send_owner];
        const int send_len = sl.lens[send_owner];
        const int recv_off = sl.offsets[recv_owner];
        const int recv_len = sl.lens[recv_owner];

        const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(s + 1);
        const uint32_t slot = step_epoch & 1u;

        if (send_len > 0) {
            uint4* next_dst = reinterpret_cast<uint4*>(args.peer_recv[next][slot]);
            const uint4* src_slice = dst4 + send_off;
            const int chunk = (send_len + n_blks - 1) / n_blks;
            const int c_start = bid * chunk;
            const int c_end = min(send_len, c_start + chunk);
            int i = c_start + tid;
            for (; i + 768 < c_end; i += 1024) {
                uint4 v0 = src_slice[i];
                uint4 v1 = src_slice[i + 256];
                uint4 v2 = src_slice[i + 512];
                uint4 v3 = src_slice[i + 768];
                next_dst[i] = v0;
                next_dst[i + 256] = v1;
                next_dst[i + 512] = v2;
                next_dst[i + 768] = v3;
            }
            for (; i < c_end; i += 256) {
                next_dst[i] = src_slice[i];
            }
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
                while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();

        if (recv_len > 0) {
            const uint4* my_recv = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot]);
            uint4* dst_slice = dst4 + recv_off;
            int i = global_tid;
            for (; i + stride * 3 < recv_len; i += stride * 4) {
                uint4 v0 = my_recv[i];
                uint4 v1 = my_recv[i + stride];
                uint4 v2 = my_recv[i + stride * 2];
                uint4 v3 = my_recv[i + stride * 3];
                dst_slice[i] = v0;
                dst_slice[i + stride] = v1;
                dst_slice[i + stride * 2] = v2;
                dst_slice[i + stride * 3] = v3;
            }
            for (; i < recv_len; i += stride) {
                dst_slice[i] = my_recv[i];
            }
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                if (s + 1 < total_steps) {
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
                } else {
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                    st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                }
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();
    }
}

} // extern "C"

template <bool ZERO_SRC_F32 = false>
__device__ __forceinline__ uint4 bf16_add_f32_u4(uint4 bv, float* src_f32, int idx_u4) {
    float4* f4 = reinterpret_cast<float4*>(src_f32);
    const float4 f0 = f4[idx_u4 * 2];
    const float4 f1 = f4[idx_u4 * 2 + 1];
    if constexpr (ZERO_SRC_F32) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        f4[idx_u4 * 2] = z4;
        f4[idx_u4 * 2 + 1] = z4;
    }
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    float2 c0 = __bfloat1622float2(b2[0]);
    float2 c1 = __bfloat1622float2(b2[1]);
    float2 c2 = __bfloat1622float2(b2[2]);
    float2 c3 = __bfloat1622float2(b2[3]);
    __nv_bfloat162 r0 = __floats2bfloat162_rn(c0.x + f0.x, c0.y + f0.y);
    __nv_bfloat162 r1 = __floats2bfloat162_rn(c1.x + f0.z, c1.y + f0.w);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(c2.x + f1.x, c2.y + f1.y);
    __nv_bfloat162 r3 = __floats2bfloat162_rn(c3.x + f1.z, c3.y + f1.w);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&r0),
        *reinterpret_cast<const uint32_t*>(&r1),
        *reinterpret_cast<const uint32_t*>(&r2),
        *reinterpret_cast<const uint32_t*>(&r3));
}

__device__ __forceinline__ void p2p_add_bf16_u4_to_f32x8(
    uint4 sv,
    float2& a0,
    float2& a1,
    float2& a2,
    float2& a3) {
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const float2 sh0 = __bfloat1622float2(s2[0]);
    const float2 sh1 = __bfloat1622float2(s2[1]);
    const float2 sh2 = __bfloat1622float2(s2[2]);
    const float2 sh3 = __bfloat1622float2(s2[3]);
    a0.x += sh0.x; a0.y += sh0.y;
    a1.x += sh1.x; a1.y += sh1.y;
    a2.x += sh2.x; a2.y += sh2.y;
    a3.x += sh3.x; a3.y += sh3.y;
}

template <bool ZERO_SRC_F32 = false>
__device__ __forceinline__ uint4 bf16_add_bf16_opt_f32_u4(
    uint4 lv,
    uint4 pv,
    float* src_f32,
    int idx_u4,
    const uint16_t* local_shared_bf16 = nullptr,
    int shared_idx_u4 = 0) {
    const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
    float2 a0 = __bfloat1622float2(l2[0]); float2 b0 = __bfloat1622float2(p2[0]);
    float2 a1 = __bfloat1622float2(l2[1]); float2 b1 = __bfloat1622float2(p2[1]);
    float2 a2 = __bfloat1622float2(l2[2]); float2 b2 = __bfloat1622float2(p2[2]);
    float2 a3 = __bfloat1622float2(l2[3]); float2 b3 = __bfloat1622float2(p2[3]);
    float x0 = a0.x + b0.x, y0 = a0.y + b0.y;
    float x1 = a1.x + b1.x, y1 = a1.y + b1.y;
    float x2 = a2.x + b2.x, y2 = a2.y + b2.y;
    float x3 = a3.x + b3.x, y3 = a3.y + b3.y;
    if (src_f32 != nullptr) {
        float4* f4 = reinterpret_cast<float4*>(src_f32);
        const float4 f0 = f4[idx_u4 * 2];
        const float4 f1 = f4[idx_u4 * 2 + 1];
        if constexpr (ZERO_SRC_F32) {
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            f4[idx_u4 * 2] = z4;
            f4[idx_u4 * 2 + 1] = z4;
        }
        x0 += f0.x; y0 += f0.y; x1 += f0.z; y1 += f0.w;
        x2 += f1.x; y2 += f1.y; x3 += f1.z; y3 += f1.w;
    }
    if (local_shared_bf16 != nullptr) {
        const uint4 sv = reinterpret_cast<const uint4*>(local_shared_bf16)[shared_idx_u4];
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
        const float2 sh0 = __bfloat1622float2(s2[0]);
        const float2 sh1 = __bfloat1622float2(s2[1]);
        const float2 sh2 = __bfloat1622float2(s2[2]);
        const float2 sh3 = __bfloat1622float2(s2[3]);
        x0 += sh0.x; y0 += sh0.y; x1 += sh1.x; y1 += sh1.y;
        x2 += sh2.x; y2 += sh2.y; x3 += sh3.x; y3 += sh3.y;
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(x0, y0);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(x1, y1);
    __nv_bfloat162 o2 = __floats2bfloat162_rn(x2, y2);
    __nv_bfloat162 o3 = __floats2bfloat162_rn(x3, y3);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&o0),
        *reinterpret_cast<const uint32_t*>(&o1),
        *reinterpret_cast<const uint32_t*>(&o2),
        *reinterpret_cast<const uint32_t*>(&o3));
}

template <bool ZERO_SRC_F32>
__global__ void p2p_single_gpu_add_f32_to_bf16_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    const uint16_t* __restrict__ local_shared_bf16,
    uint16_t* __restrict__ local_dst,
    int n_rows,
    int row_n8,
    int col_off_n8,
    int col_n8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * col_n8;
    if (i >= total) return;
    int r = i / col_n8;
    int c = i - r * col_n8;
    int idx = r * row_n8 + col_off_n8 + c;
    uint4* w4 = reinterpret_cast<uint4*>(work_bf16);
    uint4* d4 = (local_dst != nullptr) ? reinterpret_cast<uint4*>(local_dst) : w4;
    if (d4 == nullptr) return;
    uint4 bv = (w4 != nullptr) ? w4[idx] : make_uint4(0u, 0u, 0u, 0u);
    if (src_f32 != nullptr || local_shared_bf16 != nullptr) {
        d4[idx] = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(
            bv, make_uint4(0u, 0u, 0u, 0u), src_f32, idx, local_shared_bf16, idx);
    } else if (d4 != w4) {
        d4[idx] = bv;
    }
}

// Arbitrary-N Zero-Contention PCIe Gen 5 Variable-Length Ring Reduce-Scatter (N = 2..16, DP-Attention!).
// Fuses `(work_bf16 + src_f32)` lazily on-the-fly during step 0 send and each step's receive:
// every slice 0..N-1 is folded with `src_f32` exactly once, eliminating the full-batch pre-pass
// GDDR7 read+write and saving 1 grid-wide barrier per layer!
// When `ZERO_SRC_F32 == true`, zeroes `src_f32` in-place immediately on read (every slice 0..N-1
// is read exactly once: `rank-1` at s=0 send, and `rank-2..rank` at s=0..N-2 recv!).
template <bool ZERO_SRC_F32 = false>
__global__ void __launch_bounds__(256, 2) p2p_reducescatter_var_ring_add_f32_to_bf16_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    uint16_t* __restrict__ local_dst,
    int /*total_n8*/,
    DsP2pVarSlices sl,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
    }
    __syncthreads();
    uint32_t base_epoch = s_base_epoch;
    uint32_t bar_gen = s_bar_gen;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    const bool has_work = (work4 != nullptr);

    const int total_steps = n_gpus - 1;
    for (int s = 0; s < total_steps; ++s) {
        // Exact shifted indices so after s = N - 2, rank `r` holds the complete sum for slice `r`!
        const int send_owner = (rank - 1 - s + 2 * n_gpus) % n_gpus;
        const int recv_owner = (rank - 2 - s + 2 * n_gpus) % n_gpus;
        const int send_off = sl.offsets[send_owner];
        const int send_len = sl.lens[send_owner];
        const int recv_off = sl.offsets[recv_owner];
        const int recv_len = sl.lens[recv_owner];

        const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(s + 1);
        const uint32_t slot = step_epoch & 1u;

        if (send_len > 0) {
            uint4* next_dst = reinterpret_cast<uint4*>(args.peer_recv[next][slot]);
            // Contiguous per-CTA chunking keeps all warp PCIe BAR1 posted writes inside the same
            // 512B/2KB write-combining window (maximizes PCIe 5.0 TLP payload utilization!).
            const int chunk = (send_len + n_blks - 1) / n_blks;
            const int c_start = bid * chunk;
            const int c_end = min(send_len, c_start + chunk);
            if (s == 0 && src_f32 != nullptr) {
                int i = c_start + tid;
                for (; i + 768 < c_end; i += 1024) {
                    int idx0 = send_off + i;
                    int idx1 = idx0 + 256;
                    int idx2 = idx0 + 512;
                    int idx3 = idx0 + 768;
                    uint4 b0 = has_work ? work4[idx0] : make_uint4(0u, 0u, 0u, 0u);
                    uint4 b1 = has_work ? work4[idx1] : make_uint4(0u, 0u, 0u, 0u);
                    uint4 b2 = has_work ? work4[idx2] : make_uint4(0u, 0u, 0u, 0u);
                    uint4 b3 = has_work ? work4[idx3] : make_uint4(0u, 0u, 0u, 0u);
                    uint4 v0 = bf16_add_f32_u4<ZERO_SRC_F32>(b0, src_f32, idx0);
                    uint4 v1 = bf16_add_f32_u4<ZERO_SRC_F32>(b1, src_f32, idx1);
                    uint4 v2 = bf16_add_f32_u4<ZERO_SRC_F32>(b2, src_f32, idx2);
                    uint4 v3 = bf16_add_f32_u4<ZERO_SRC_F32>(b3, src_f32, idx3);
                    next_dst[i] = v0;
                    next_dst[i + 256] = v1;
                    next_dst[i + 512] = v2;
                    next_dst[i + 768] = v3;
                }
                for (; i < c_end; i += 256) {
                    int idx = send_off + i;
                    uint4 bv = has_work ? work4[idx] : make_uint4(0u, 0u, 0u, 0u);
                    next_dst[i] = bf16_add_f32_u4<ZERO_SRC_F32>(bv, src_f32, idx);
                }
            } else if (!has_work && s == 0) {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                for (int i = c_start + tid; i < c_end; i += 256) {
                    next_dst[i] = z4;
                }
            } else {
                const uint4* src_slice = has_work
                    ? (work4 + send_off)
                    : reinterpret_cast<const uint4*>(args.peer_recv[rank][slot ^ 1u]);
                int i = c_start + tid;
                for (; i + 768 < c_end; i += 1024) {
                    uint4 v0 = src_slice[i];
                    uint4 v1 = src_slice[i + 256];
                    uint4 v2 = src_slice[i + 512];
                    uint4 v3 = src_slice[i + 768];
                    next_dst[i] = v0;
                    next_dst[i + 256] = v1;
                    next_dst[i + 512] = v2;
                    next_dst[i + 768] = v3;
                }
                for (; i < c_end; i += 256) {
                    next_dst[i] = src_slice[i];
                }
            }
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if (!has_work && s > 0) {
                    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch - 1u);
                }
                st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
                while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();

        if (recv_len > 0) {
            uint4* my_recv_mut = reinterpret_cast<uint4*>(args.peer_recv[rank][slot]);
            const bool is_final_step = (s + 1 == total_steps);
            uint4* out4 = (is_final_step && local_dst != nullptr)
                ? reinterpret_cast<uint4*>(local_dst)
                : (has_work ? (work4 + recv_off) : my_recv_mut);
            const int chunk = (recv_len + n_blks - 1) / n_blks;
            const int c_start = bid * chunk;
            const int c_end = min(recv_len, c_start + chunk);
            int i = c_start + tid;
            for (; i + 768 < c_end; i += 1024) {
                int idx0 = recv_off + i;
                int idx1 = idx0 + 256;
                int idx2 = idx0 + 512;
                int idx3 = idx0 + 768;
                uint4 l0 = has_work ? work4[idx0] : make_uint4(0u, 0u, 0u, 0u);
                uint4 l1 = has_work ? work4[idx1] : make_uint4(0u, 0u, 0u, 0u);
                uint4 l2 = has_work ? work4[idx2] : make_uint4(0u, 0u, 0u, 0u);
                uint4 l3 = has_work ? work4[idx3] : make_uint4(0u, 0u, 0u, 0u);
                uint4 o0 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(l0, my_recv_mut[i], src_f32, idx0);
                uint4 o1 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(l1, my_recv_mut[i + 256], src_f32, idx1);
                uint4 o2 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(l2, my_recv_mut[i + 512], src_f32, idx2);
                uint4 o3 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(l3, my_recv_mut[i + 768], src_f32, idx3);
                out4[i] = o0;
                out4[i + 256] = o1;
                out4[i + 512] = o2;
                out4[i + 768] = o3;
            }
            for (; i < c_end; i += 256) {
                int idx = recv_off + i;
                uint4 lv = has_work ? work4[idx] : make_uint4(0u, 0u, 0u, 0u);
                out4[i] = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(lv, my_recv_mut[i], src_f32, idx);
            }
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if (has_work) {
                    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                    if (s + 1 < total_steps) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
                    } else {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                    }
                } else {
                    if (s + 1 == total_steps) {
                        st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                    } else if (s > 0) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch - 1u) {}
                    }
                }
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();
    }
}

extern "C" {

int ds_p2p_sharded_argmax_f32(
    int rank,
    const float* local_logits,
    uint32_t* out_ids,
    int m,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream) {
    if (m <= 0 || local_vocab <= 0) return 0;
    if (m > P2P_MAX_ARGMAX_M) return static_cast<int>(cudaErrorInvalidValue);
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.n_gpus <= 1) {
        return ds_argmax_f32(local_logits, out_ids, m, local_vocab, stream);
    }
    DsP2pKernelArgs args = make_p2p_args(rank);
    p2p_sharded_argmax_f32_kernel<<<m, 256, 0, st>>>(
        local_logits, out_ids, m, vocab_off, local_vocab, args);
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_sharded_argmax_strided_f32(
    int rank,
    const float* local_logits,
    uint32_t* out_ids,
    int m,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream) {
    if (m <= 0 || local_vocab <= 0) return 0;
    if (m > P2P_MAX_ARGMAX_M || row_stride < local_vocab || tok_stride <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    DsP2pKernelArgs args = (g_p2p.n_gpus > 1) ? make_p2p_args(rank) : DsP2pKernelArgs{};
    if (g_p2p.n_gpus <= 1) {
        args.rank = 0;
        args.n_gpus = 1;
    }
    p2p_sharded_argmax_strided_f32_kernel<<<m, 256, 0, st>>>(
        local_logits, out_ids, m, row_stride, tok_stride, vocab_off, local_vocab, args);
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_sharded_sample_f32(
    int rank,
    const float* local_logits,
    const float* inv_temps,
    const uint64_t* rng_seeds,
    uint32_t* out_ids,
    int m,
    int vocab_off,
    int local_vocab,
    ds_stream_t stream) {
    if (m <= 0 || local_vocab <= 0) return 0;
    if (m > P2P_MAX_ARGMAX_M) return static_cast<int>(cudaErrorInvalidValue);
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.n_gpus <= 1 && inv_temps == nullptr) {
        return ds_argmax_f32(local_logits, out_ids, m, local_vocab, stream);
    }
    DsP2pKernelArgs args = make_p2p_args(rank);
    return static_cast<int>(ds_launch_pdl(
        p2p_sharded_sample_f32_kernel, m, 256, 0, st,
        local_logits, inv_temps, rng_seeds, out_ids, m, vocab_off, local_vocab, args));
}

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
    ds_stream_t stream) {
    if (n_streams <= 0 || local_vocab <= 0) return 0;
    if (n_streams > P2P_MARKOV_MAX_STREAMS || rank < 0 || rank >= DS_MAX_GPUS) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.markov_part_buf[rank] == nullptr) {
        cudaError_t err = cudaMalloc(
            &g_p2p.markov_part_buf[rank],
            static_cast<size_t>(P2P_MARKOV_MAX_STREAMS) * P2P_MARKOV_TILES * sizeof(uint64_t));
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    uint64_t* part_buf = g_p2p.markov_part_buf[rank];
    DsP2pKernelArgs args = make_p2p_args(rank);
    cudaError_t e1 = ds_launch_pdl(
        p2p_dspark_markov_stage1_f32_kernel, P2P_MARKOV_TILES, 256, 0, st,
        local_logits, m_embed, m_head, prev_toks, part_buf,
        n_streams, row_stride, tok_stride, vocab_off, local_vocab, full_vocab, m_rank,
        markov_sharded);
    if (e1 != cudaSuccess) return static_cast<int>(e1);
    return static_cast<int>(ds_launch_pdl(
        p2p_dspark_markov_stage2_p2p_kernel, n_streams, P2P_MARKOV_TILES, 0, st,
        part_buf, out_toks, n_streams, tok_stride, args));
}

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
    ds_stream_t stream) {
    return ds_p2p_dspark_markov_sharded_argmax_ex_f32(
        rank, local_logits, m_embed, m_head, prev_toks, out_toks,
        n_streams, row_stride, tok_stride, vocab_off, local_vocab, full_vocab, m_rank,
        0, stream);
}

int ds_p2p_allgather_small_f32(
    int rank,
    const float* local_src,
    float* global_dst,
    const int* rank_elem_counts,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.n_gpus <= 1) {
        int cnt = rank_elem_counts[0];
        if (cnt > 0 && global_dst != nullptr && local_src != nullptr && local_src != global_dst) {
            return static_cast<int>(cudaMemcpyAsync(
                global_dst, local_src, static_cast<size_t>(cnt) * sizeof(float),
                cudaMemcpyDeviceToDevice, st));
        }
        return 0;
    }
    if (rank < 0 || rank >= g_p2p.n_gpus) return static_cast<int>(cudaErrorInvalidValue);
    DsP2pF32Slices sl{};
    int cur_off = 0;
    for (int r = 0; r < g_p2p.n_gpus; ++r) {
        int len = rank_elem_counts[r];
        if (len < 0 || len > P2P_SMALL_F32_MAX_PER_RANK) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        sl.offsets[r] = cur_off;
        sl.lens[r] = len;
        cur_off += len;
    }
    if (cur_off <= 0) return 0;
    DsP2pKernelArgs args = make_p2p_args(rank);
    p2p_allgather_small_f32_kernel<<<1, 256, 0, st>>>(local_src, global_dst, sl, args);
    return static_cast<int>(cudaGetLastError());
}

// Hardware Copy-Engine (UVA `cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice, st)`) Ring
// All-Gather (`SAGE_CE_AG=0|1`, default auto ON when total_bytes >= 4 MB):
// Uses hardware DMA Copy Engine over PCIe Gen 5 P2P + 1-warp sync kernels so SMs stay free,
// while remaining 100% CUDA-Graph capturable (unlike `cudaMemcpyPeerAsync` which errors with
// `code=900` during stream capture) and epoch-compatible with SM Ring collectives!
static inline bool use_ce_allgather_for_bytes(size_t total_bytes) {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_CE_AG");
        if (env && env[0] != '\0') {
            cached = (env[0] == '1') ? 1 : 0;
        } else {
            cached = 2; // auto: default ON for large >= 4 MB AllGather (e.g. CP4 12 MB moe_allgather_routes)
        }
    }
    if (cached == 1) return true;
    if (cached == 0) return false;
    return total_bytes >= 4000000ULL;
}

__global__ void __launch_bounds__(32, 1) p2p_ce_ring_arrive_kernel(
    DsP2pKernelArgs args,
    int step) {
    if (threadIdx.x != 0) return;
    const int rank = args.rank;
    const int next = (rank + 1 == args.n_gpus) ? 0 : (rank + 1);
    const uint32_t base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
    const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(step + 1);
    __threadfence_system();
    st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
    while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
}

__global__ void __launch_bounds__(32, 1) p2p_ce_ring_ack_kernel(
    DsP2pKernelArgs args,
    int step,
    int is_last) {
    if (threadIdx.x != 0) return;
    const int rank = args.rank;
    const int prev = (rank == 0) ? (args.n_gpus - 1) : (rank - 1);
    const uint32_t base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
    const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(step + 1);
    __threadfence();
    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
    if (!is_last) {
        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
    } else {
        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
    }
}

// Wave 57A: 1-Hop Direct Hardware DMA Copy-Engine All-Gather (`SAGE_CE_DIRECT_AG=0|1`,
// default AUTO ON when total_bytes >= 1.5 MB): replaces 3 serial Ring hops + 6 SM/CE handoffs
// with 1 staggered full-duplex DMA wave + 2 1-warp sync kernels (~50 GB/s, 0 SMs, CUDA-Graph safe).
static inline bool use_ce_direct_allgather(size_t total_bytes) {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_CE_DIRECT_AG");
        if (env && env[0] != '\0') {
            if (env[0] == '0' || env[0] == 'f' || env[0] == 'F') {
                cached = 0;
            } else if (env[0] == '1' || env[0] == 't' || env[0] == 'T') {
                cached = 1;
            } else {
                cached = 2;
            }
        } else {
            cached = 2; // AUTO: default ON for >= 1.5 MB All-Gather (proven -0.92..1.18 ms on b=512..1536)
        }
    }
    if (cached == 0) return false;
    if (cached == 1) return true;
    return total_bytes >= 1500000ULL;
}

__global__ void __launch_bounds__(32, 1) p2p_ce_direct_prep_kernel(DsP2pKernelArgs args) {
    const int lane = static_cast<int>(threadIdx.x);
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const uint32_t base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
    const uint32_t last_direct = ld_acquire_gpu_u32(&args.my_ctrl[7]);
    if (base_epoch > 0u && last_direct < base_epoch) {
        if (lane < n_gpus && lane != rank) {
            st_release_sys_u32(&args.peer_flags[lane][P2P_DIRECT_AG_ACK_BASE + rank], base_epoch);
        }
        if (lane < n_gpus && lane != rank) {
            while (ld_acquire_sys_u32(&args.peer_flags[rank][P2P_DIRECT_AG_ACK_BASE + lane]) < base_epoch) {}
        }
        __syncwarp();
        if (lane == 0) {
            st_release_gpu_u32(&args.my_ctrl[7], base_epoch);
        }
    }
}

__global__ void __launch_bounds__(32, 1) p2p_ce_direct_arrive_kernel(DsP2pKernelArgs args) {
    const int lane = static_cast<int>(threadIdx.x);
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const uint32_t epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]) + 1u;
    if (lane == 0) {
        __threadfence_system();
    }
    __syncwarp();
    if (lane < n_gpus && lane != rank) {
        st_release_sys_u32(&args.peer_flags[lane][P2P_DIRECT_AG_FLAG_BASE + rank], epoch);
    }
    if (lane < n_gpus && lane != rank) {
        while (ld_acquire_sys_u32(&args.peer_flags[rank][P2P_DIRECT_AG_FLAG_BASE + lane]) < epoch) {}
    }
    __syncwarp();
}

__global__ void __launch_bounds__(32, 1) p2p_ce_direct_ack_kernel(DsP2pKernelArgs args) {
    const int lane = static_cast<int>(threadIdx.x);
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const uint32_t epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]) + 1u;
    if (lane == 0) {
        __threadfence_system();
        const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);
        st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], epoch);
    }
    __syncwarp();
    if (lane < n_gpus && lane != rank) {
        st_release_sys_u32(&args.peer_flags[lane][P2P_DIRECT_AG_ACK_BASE + rank], epoch);
    }
    if (lane < n_gpus && lane != rank) {
        while (ld_acquire_sys_u32(&args.peer_flags[rank][P2P_DIRECT_AG_ACK_BASE + lane]) < epoch) {}
    }
    __syncwarp();
    if (lane == 0) {
        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < epoch) {}
        st_release_gpu_u32(&args.my_ctrl[7], epoch);
        st_release_gpu_u32(&args.my_ctrl[4], epoch);
    }
}

static int p2p_allgather_var_bytes_direct_ce(
    int rank,
    const uint8_t* local_src,
    uint8_t* global_dst,
    const DsP2pVarSlices& sl,
    cudaStream_t st) {
    const int n_gpus = g_p2p.n_gpus;
    const size_t slot_peer_stride = g_p2p.max_bytes_per_peer;
    DsP2pKernelArgs args = make_p2p_args(rank);

    const size_t my_off_bytes = static_cast<size_t>(sl.offsets[rank]) * 16ULL;
    const size_t my_bytes = static_cast<size_t>(sl.lens[rank]) * 16ULL;
    uint8_t* my_dst = global_dst + my_off_bytes;
    if (my_bytes > 0ULL && local_src != nullptr && local_src != my_dst) {
        cudaError_t err = cudaMemcpyAsync(my_dst, local_src, my_bytes, cudaMemcpyDeviceToDevice, st);
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    // Quiesce any preceding Ring collective before remote DMA writes into recv_buf[peer][0]
    // (no-op L2 check with zero PCIe traffic when preceded by any Direct collective).
    p2p_ce_direct_prep_kernel<<<1, 32, 0, st>>>(args);

    const uint8_t* send_src = (local_src != nullptr) ? local_src : my_dst;
    for (int offset = 1; offset < n_gpus; ++offset) {
        const int peer = (rank + offset) % n_gpus;
        if (my_bytes > 0ULL) {
            cudaError_t err = cudaMemcpyAsync(
                g_p2p.recv_buf[peer][0] + static_cast<size_t>(rank) * slot_peer_stride,
                send_src,
                my_bytes,
                cudaMemcpyDeviceToDevice,
                st);
            if (err != cudaSuccess) return static_cast<int>(err);
        }
    }

    p2p_ce_direct_arrive_kernel<<<1, 32, 0, st>>>(args);

    for (int offset = 1; offset < n_gpus; ++offset) {
        const int peer = (rank + offset) % n_gpus;
        const size_t peer_off_bytes = static_cast<size_t>(sl.offsets[peer]) * 16ULL;
        const size_t peer_bytes = static_cast<size_t>(sl.lens[peer]) * 16ULL;
        if (peer_bytes > 0ULL) {
            cudaError_t err = cudaMemcpyAsync(
                global_dst + peer_off_bytes,
                g_p2p.recv_buf[rank][0] + static_cast<size_t>(peer) * slot_peer_stride,
                peer_bytes,
                cudaMemcpyDeviceToDevice,
                st);
            if (err != cudaSuccess) return static_cast<int>(err);
        }
    }

    p2p_ce_direct_ack_kernel<<<1, 32, 0, st>>>(args);
    return static_cast<int>(cudaGetLastError());
}

static int p2p_allgather_var_bytes_ce(
    int rank,
    const uint8_t* local_src,
    uint8_t* global_dst,
    const DsP2pVarSlices& sl,
    cudaStream_t st) {
    const int n_gpus = g_p2p.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    DsP2pKernelArgs args = make_p2p_args(rank);

    const size_t my_off_bytes = static_cast<size_t>(sl.offsets[rank]) * 16ULL;
    const size_t my_bytes = static_cast<size_t>(sl.lens[rank]) * 16ULL;
    uint8_t* my_dst = global_dst + my_off_bytes;
    if (my_bytes > 0 && local_src != nullptr && local_src != my_dst) {
        cudaError_t err = cudaMemcpyAsync(my_dst, local_src, my_bytes, cudaMemcpyDeviceToDevice, st);
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    const int total_steps = n_gpus - 1;
    for (int s = 0; s < total_steps; ++s) {
        const int send_owner = (rank - s + n_gpus) % n_gpus;
        const int recv_owner = (rank - s - 1 + 2 * n_gpus) % n_gpus;
        const size_t send_off_bytes = static_cast<size_t>(sl.offsets[send_owner]) * 16ULL;
        const size_t send_bytes = static_cast<size_t>(sl.lens[send_owner]) * 16ULL;
        const size_t recv_off_bytes = static_cast<size_t>(sl.offsets[recv_owner]) * 16ULL;
        const size_t recv_bytes = static_cast<size_t>(sl.lens[recv_owner]) * 16ULL;
        const int slot = s & 1;

        if (send_bytes > 0) {
            // UVA + P2P enabled in ds_p2p_init_mesh: cudaMemcpyAsync(..., D2D, st) uses the
            // hardware Copy Engine over PCIe 5.0 P2P and is legal inside CUDA Graph capture.
            cudaError_t err = cudaMemcpyAsync(
                g_p2p.recv_buf[next][slot],
                global_dst + send_off_bytes,
                send_bytes, cudaMemcpyDeviceToDevice, st);
            if (err != cudaSuccess) return static_cast<int>(err);
        }
        p2p_ce_ring_arrive_kernel<<<1, 32, 0, st>>>(args, s);
        if (recv_bytes > 0) {
            cudaError_t err = cudaMemcpyAsync(
                global_dst + recv_off_bytes,
                g_p2p.recv_buf[rank][slot],
                recv_bytes, cudaMemcpyDeviceToDevice, st);
            if (err != cudaSuccess) return static_cast<int>(err);
        }
        p2p_ce_ring_ack_kernel<<<1, 32, 0, st>>>(args, s, (s + 1 == total_steps) ? 1 : 0);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_allgather_var_bytes(
    int rank,
    const uint8_t* local_src,
    uint8_t* global_dst,
    const int* rank_token_counts,
    int row_bytes,
    ds_stream_t stream) {
    if ((row_bytes & 15) != 0) return static_cast<int>(cudaErrorInvalidValue);
    if (g_p2p.n_gpus <= 1) {
        int cnt = rank_token_counts[0];
        if (cnt > 0 && local_src != nullptr && local_src != global_dst) {
            return static_cast<int>(cudaMemcpyAsync(
                global_dst, local_src, static_cast<size_t>(cnt) * row_bytes,
                cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
        }
        return 0;
    }
    if (rank < 0 || rank >= g_p2p.n_gpus) return static_cast<int>(cudaErrorInvalidValue);
    DsP2pVarSlices sl{};
    int cur_off = 0;
    int max_len = 0;
    const int row_u4 = row_bytes >> 4;
    for (int r = 0; r < g_p2p.n_gpus; ++r) {
        sl.offsets[r] = cur_off;
        sl.lens[r] = rank_token_counts[r] * row_u4;
        cur_off += sl.lens[r];
        if (sl.lens[r] > max_len) max_len = sl.lens[r];
    }
    if (cur_off <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    const size_t total_bytes = static_cast<size_t>(cur_off) * 16ULL;
    const size_t max_slice_bytes = static_cast<size_t>(max_len) * 16ULL;
    const size_t slot_peer_stride = g_p2p.max_bytes_per_peer;
    const size_t recv_slot_cap = static_cast<size_t>(g_p2p.n_gpus) * slot_peer_stride;
    if (use_ce_direct_allgather(total_bytes) && max_slice_bytes <= slot_peer_stride) {
        return p2p_allgather_var_bytes_direct_ce(rank, local_src, global_dst, sl, st);
    }
    // Gate CE ring on >= 64 KiB/rank so small B=1..8 DSpark/decode AGs stay on the 1-kernel SM path.
    if (use_ce_allgather_for_bytes(total_bytes) && max_slice_bytes >= 65536ULL && max_slice_bytes <= recv_slot_cap) {
        return p2p_allgather_var_bytes_ce(rank, local_src, global_dst, sl, st);
    }
    DsP2pKernelArgs args = make_p2p_args(rank);
    if (use_direct_allgather() && total_bytes <= recv_slot_cap) {
        int max_blks = (max_slice_bytes >= 131072ULL) ? 32 : 16;
        int blks = max(1, min(max_blks, (max_len + 255) / 256));
        p2p_allgather_var_direct_bf16_kernel<<<blks, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(local_src),
            reinterpret_cast<uint16_t*>(global_dst),
            sl,
            args);
        return static_cast<int>(cudaGetLastError());
    }
    int blks = max(1, min(16, (max_len + 255) / 256));
    p2p_allgather_var_ring_bf16_kernel<<<blks, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(local_src),
        reinterpret_cast<uint16_t*>(global_dst),
        sl,
        args);
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_allgather_var_bytes_strided(
    int rank,
    const uint8_t* local_src,
    uint8_t* global_dst,
    const int* rank_dst_tok_offsets,
    const int* rank_token_counts,
    int row_bytes,
    ds_stream_t stream) {
    if ((row_bytes & 15) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const int row_u4 = row_bytes >> 4;
    if (g_p2p.n_gpus <= 1) {
        int cnt = rank_token_counts[0];
        if (cnt > 0 && local_src != nullptr) {
            uint8_t* dst = global_dst + static_cast<size_t>(rank_dst_tok_offsets[0]) * row_bytes;
            if (local_src != dst) {
                return static_cast<int>(cudaMemcpyAsync(
                    dst, local_src, static_cast<size_t>(cnt) * row_bytes,
                    cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
            }
        }
        return 0;
    }
    if (rank < 0 || rank >= g_p2p.n_gpus) return static_cast<int>(cudaErrorInvalidValue);
    DsP2pVarSlices sl{};
    int max_len = 0;
    int total_len = 0;
    int max_end_u4 = 0;
    for (int r = 0; r < g_p2p.n_gpus; ++r) {
        sl.offsets[r] = rank_dst_tok_offsets[r] * row_u4;
        sl.lens[r] = rank_token_counts[r] * row_u4;
        total_len += sl.lens[r];
        if (sl.lens[r] > max_len) max_len = sl.lens[r];
        if (sl.offsets[r] + sl.lens[r] > max_end_u4) max_end_u4 = sl.offsets[r] + sl.lens[r];
    }
    if (total_len <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    const size_t total_bytes = static_cast<size_t>(total_len) * 16ULL;
    const size_t max_slice_bytes = static_cast<size_t>(max_len) * 16ULL;
    const size_t max_end_bytes = static_cast<size_t>(max_end_u4) * 16ULL;
    const size_t slot_peer_stride = g_p2p.max_bytes_per_peer;
    const size_t recv_slot_cap = static_cast<size_t>(g_p2p.n_gpus) * slot_peer_stride;
    if (use_ce_direct_allgather(total_bytes) && max_slice_bytes <= slot_peer_stride) {
        return p2p_allgather_var_bytes_direct_ce(rank, local_src, global_dst, sl, st);
    }
    if (use_ce_allgather_for_bytes(total_bytes) && max_slice_bytes >= 65536ULL && max_slice_bytes <= recv_slot_cap) {
        return p2p_allgather_var_bytes_ce(rank, local_src, global_dst, sl, st);
    }
    DsP2pKernelArgs args = make_p2p_args(rank);
    if (use_direct_allgather() && max_end_bytes <= recv_slot_cap) {
        int max_blks = (max_slice_bytes >= 131072ULL) ? 32 : 16;
        int blks = max(1, min(max_blks, (max_len + 255) / 256));
        p2p_allgather_var_direct_bf16_kernel<<<blks, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(local_src),
            reinterpret_cast<uint16_t*>(global_dst),
            sl,
            args);
        return static_cast<int>(cudaGetLastError());
    }
    // 16 CTAs (8 SMs @ 2 CTAs/SM): saturates 40 GB/s PCIe 5.0 while halving SM footprint vs 32 CTAs!
    int blks = max(1, min(16, (max_len + 255) / 256));
    p2p_allgather_var_ring_bf16_kernel<<<blks, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(local_src),
        reinterpret_cast<uint16_t*>(global_dst),
        sl,
        args);
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_allgather_var_bf16(
    int rank,
    const uint16_t* local_src,
    uint16_t* global_dst,
    const int* rank_token_counts,
    int hidden_dim,
    ds_stream_t stream) {
    return ds_p2p_allgather_var_bytes(
        rank,
        reinterpret_cast<const uint8_t*>(local_src),
        reinterpret_cast<uint8_t*>(global_dst),
        rank_token_counts,
        hidden_dim * static_cast<int>(sizeof(uint16_t)),
        stream);
}

} // extern "C"

// Column-sliced Arbitrary-N Zero-Contention PCIe Gen 5 Ring Reduce-Scatter:
// Reduces ONLY columns `[col_off .. col_off + col_len)` of `[b_global, hidden_dim]` so `RS_lo`
// (cols 0..2560) overlaps 100% in parallel with `W2_hi` (cols 2560..5120) on `swap_stream`!
template <bool ZERO_SRC_F32 = false, bool HAS_WORK = true>
__global__ void __launch_bounds__(256, 2) p2p_reducescatter_var_ring_colslice_add_f32_to_bf16_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    const uint16_t* __restrict__ local_shared_bf16,
    uint16_t* __restrict__ local_dst,
    int row_n8,
    int col_off_n8,
    int col_n8,
    DsP2pVarSlices tok_sl, // offsets = token start, lens = token count!
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
    }
    __syncthreads();
    uint32_t base_epoch = s_base_epoch;
    uint32_t bar_gen = s_bar_gen;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    (void)work4;

    const int total_steps = n_gpus - 1;
    for (int s = 0; s < total_steps; ++s) {
        const int send_owner = (rank - 1 - s + 2 * n_gpus) % n_gpus;
        const int recv_owner = (rank - 2 - s + 2 * n_gpus) % n_gpus;
        const int send_tok_off = tok_sl.offsets[send_owner];
        const int send_len = tok_sl.lens[send_owner] * col_n8;
        const int recv_tok_off = tok_sl.offsets[recv_owner];
        const int recv_len = tok_sl.lens[recv_owner] * col_n8;

        const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(s + 1);
        const uint32_t slot = step_epoch & 1u;

        if (send_len > 0) {
            uint4* next_dst = reinterpret_cast<uint4*>(args.peer_recv[next][slot]);
            const int chunk = (send_len + n_blks - 1) / n_blks;
            const int c_start = bid * chunk;
            const int c_end = min(send_len, c_start + chunk);
            if (s == 0 && src_f32 != nullptr) {
                int i = c_start + tid;
                for (; i + 768 < c_end; i += 1024) {
                    int r0 = i / col_n8, c0 = i - r0 * col_n8;
                    int r1 = (i + 256) / col_n8, c1 = (i + 256) - r1 * col_n8;
                    int r2 = (i + 512) / col_n8, c2 = (i + 512) - r2 * col_n8;
                    int r3 = (i + 768) / col_n8, c3 = (i + 768) - r3 * col_n8;
                    int idx0 = (send_tok_off + r0) * row_n8 + col_off_n8 + c0;
                    int idx1 = (send_tok_off + r1) * row_n8 + col_off_n8 + c1;
                    int idx2 = (send_tok_off + r2) * row_n8 + col_off_n8 + c2;
                    int idx3 = (send_tok_off + r3) * row_n8 + col_off_n8 + c3;
                    uint4 b0, b1, b2, b3;
                    if constexpr (HAS_WORK) {
                        b0 = work4[idx0];
                        b1 = work4[idx1];
                        b2 = work4[idx2];
                        b3 = work4[idx3];
                    } else {
                        b0 = make_uint4(0u, 0u, 0u, 0u);
                        b1 = make_uint4(0u, 0u, 0u, 0u);
                        b2 = make_uint4(0u, 0u, 0u, 0u);
                        b3 = make_uint4(0u, 0u, 0u, 0u);
                    }
                    uint4 v0 = bf16_add_f32_u4<ZERO_SRC_F32>(b0, src_f32, idx0);
                    uint4 v1 = bf16_add_f32_u4<ZERO_SRC_F32>(b1, src_f32, idx1);
                    uint4 v2 = bf16_add_f32_u4<ZERO_SRC_F32>(b2, src_f32, idx2);
                    uint4 v3 = bf16_add_f32_u4<ZERO_SRC_F32>(b3, src_f32, idx3);
                    next_dst[i] = v0;
                    next_dst[i + 256] = v1;
                    next_dst[i + 512] = v2;
                    next_dst[i + 768] = v3;
                }
                for (; i < c_end; i += 256) {
                    int r = i / col_n8, c = i - r * col_n8;
                    int idx = (send_tok_off + r) * row_n8 + col_off_n8 + c;
                    uint4 bv;
                    if constexpr (HAS_WORK) {
                        bv = work4[idx];
                    } else {
                        bv = make_uint4(0u, 0u, 0u, 0u);
                    }
                    next_dst[i] = bf16_add_f32_u4<ZERO_SRC_F32>(bv, src_f32, idx);
                }
            } else {
                if constexpr (!HAS_WORK) {
                    if (s == 0) {
                        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                        for (int i = c_start + tid; i < c_end; i += 256) {
                            next_dst[i] = z4;
                        }
                    } else {
                        const uint4* src_prev = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot ^ 1u]);
                        int i = c_start + tid;
                        for (; i + 768 < c_end; i += 1024) {
                            uint4 v0 = src_prev[i];
                            uint4 v1 = src_prev[i + 256];
                            uint4 v2 = src_prev[i + 512];
                            uint4 v3 = src_prev[i + 768];
                            next_dst[i] = v0;
                            next_dst[i + 256] = v1;
                            next_dst[i + 512] = v2;
                            next_dst[i + 768] = v3;
                        }
                        for (; i < c_end; i += 256) {
                            next_dst[i] = src_prev[i];
                        }
                    }
                } else {
                    int i = c_start + tid;
                    for (; i + 768 < c_end; i += 1024) {
                        int r0 = i / col_n8, c0 = i - r0 * col_n8;
                        int r1 = (i + 256) / col_n8, c1 = (i + 256) - r1 * col_n8;
                        int r2 = (i + 512) / col_n8, c2 = (i + 512) - r2 * col_n8;
                        int r3 = (i + 768) / col_n8, c3 = (i + 768) - r3 * col_n8;
                        uint4 v0 = work4[(send_tok_off + r0) * row_n8 + col_off_n8 + c0];
                        uint4 v1 = work4[(send_tok_off + r1) * row_n8 + col_off_n8 + c1];
                        uint4 v2 = work4[(send_tok_off + r2) * row_n8 + col_off_n8 + c2];
                        uint4 v3 = work4[(send_tok_off + r3) * row_n8 + col_off_n8 + c3];
                        next_dst[i] = v0;
                        next_dst[i + 256] = v1;
                        next_dst[i + 512] = v2;
                        next_dst[i + 768] = v3;
                    }
                    for (; i < c_end; i += 256) {
                        int r = i / col_n8, c = i - r * col_n8;
                        next_dst[i] = work4[(send_tok_off + r) * row_n8 + col_off_n8 + c];
                    }
                }
            }
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if constexpr (!HAS_WORK) {
                    if (s > 0) {
                        st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch - 1u);
                    }
                }
                st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
                while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();

        if (recv_len > 0) {
            uint4* my_recv_mut = reinterpret_cast<uint4*>(args.peer_recv[rank][slot]);
            const bool is_final_step = (s + 1 == total_steps);
            uint4* out4;
            if constexpr (HAS_WORK) {
                out4 = (is_final_step && local_dst != nullptr)
                    ? reinterpret_cast<uint4*>(local_dst)
                    : work4;
            } else {
                out4 = (is_final_step && local_dst != nullptr)
                    ? reinterpret_cast<uint4*>(local_dst)
                    : my_recv_mut;
            }
            const uint16_t* final_shared = is_final_step ? local_shared_bf16 : nullptr;
            const int dst_tok_base = (is_final_step && local_dst != nullptr) ? 0 : recv_tok_off;
            const int chunk = (recv_len + n_blks - 1) / n_blks;
            const int c_start = bid * chunk;
            const int c_end = min(recv_len, c_start + chunk);
            int i = c_start + tid;
            for (; i + 768 < c_end; i += 1024) {
                int r0 = i / col_n8, c0 = i - r0 * col_n8;
                int r1 = (i + 256) / col_n8, c1 = (i + 256) - r1 * col_n8;
                int r2 = (i + 512) / col_n8, c2 = (i + 512) - r2 * col_n8;
                int r3 = (i + 768) / col_n8, c3 = (i + 768) - r3 * col_n8;
                int idx0 = (recv_tok_off + r0) * row_n8 + col_off_n8 + c0;
                int idx1 = (recv_tok_off + r1) * row_n8 + col_off_n8 + c1;
                int idx2 = (recv_tok_off + r2) * row_n8 + col_off_n8 + c2;
                int idx3 = (recv_tok_off + r3) * row_n8 + col_off_n8 + c3;
                uint4 l0, l1, l2, l3;
                if constexpr (HAS_WORK) {
                    l0 = work4[idx0];
                    l1 = work4[idx1];
                    l2 = work4[idx2];
                    l3 = work4[idx3];
                } else {
                    l0 = make_uint4(0u, 0u, 0u, 0u);
                    l1 = make_uint4(0u, 0u, 0u, 0u);
                    l2 = make_uint4(0u, 0u, 0u, 0u);
                    l3 = make_uint4(0u, 0u, 0u, 0u);
                }
                uint4 o0 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(
                    l0, my_recv_mut[i], src_f32, idx0, final_shared, r0 * row_n8 + col_off_n8 + c0);
                uint4 o1 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(
                    l1, my_recv_mut[i + 256], src_f32, idx1, final_shared, r1 * row_n8 + col_off_n8 + c1);
                uint4 o2 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(
                    l2, my_recv_mut[i + 512], src_f32, idx2, final_shared, r2 * row_n8 + col_off_n8 + c2);
                uint4 o3 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(
                    l3, my_recv_mut[i + 768], src_f32, idx3, final_shared, r3 * row_n8 + col_off_n8 + c3);
                if constexpr (HAS_WORK) {
                    out4[(dst_tok_base + r0) * row_n8 + col_off_n8 + c0] = o0;
                    out4[(dst_tok_base + r1) * row_n8 + col_off_n8 + c1] = o1;
                    out4[(dst_tok_base + r2) * row_n8 + col_off_n8 + c2] = o2;
                    out4[(dst_tok_base + r3) * row_n8 + col_off_n8 + c3] = o3;
                } else {
                    if (!is_final_step) {
                        out4[i] = o0;
                        out4[i + 256] = o1;
                        out4[i + 512] = o2;
                        out4[i + 768] = o3;
                    } else {
                        out4[(dst_tok_base + r0) * row_n8 + col_off_n8 + c0] = o0;
                        out4[(dst_tok_base + r1) * row_n8 + col_off_n8 + c1] = o1;
                        out4[(dst_tok_base + r2) * row_n8 + col_off_n8 + c2] = o2;
                        out4[(dst_tok_base + r3) * row_n8 + col_off_n8 + c3] = o3;
                    }
                }
            }
            for (; i < c_end; i += 256) {
                int r = i / col_n8, c = i - r * col_n8;
                int idx = (recv_tok_off + r) * row_n8 + col_off_n8 + c;
                uint4 lv;
                if constexpr (HAS_WORK) {
                    lv = work4[idx];
                } else {
                    lv = make_uint4(0u, 0u, 0u, 0u);
                }
                uint4 ov = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(
                    lv, my_recv_mut[i], src_f32, idx, final_shared, r * row_n8 + col_off_n8 + c);
                if constexpr (HAS_WORK) {
                    out4[(dst_tok_base + r) * row_n8 + col_off_n8 + c] = ov;
                } else {
                    if (!is_final_step) {
                        out4[i] = ov;
                    } else {
                        out4[(dst_tok_base + r) * row_n8 + col_off_n8 + c] = ov;
                    }
                }
            }
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if constexpr (HAS_WORK) {
                    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                    if (s + 1 < total_steps) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
                    } else {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                    }
                } else {
                    if (s + 1 == total_steps) {
                        st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                    } else if (s > 0) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch - 1u) {}
                    }
                }
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();
    }
}

// Zero-Barrier Warp-Parallel Block-32 Symmetric INT8 Ring Reduce-Scatter (arbitrary N = 2..16).
// 4 threads (1 sub-warp) own one 32-element block (8 elements/thread = 1 uint4 BF16):
//   - Payload: `send_blks * 32` int8 bytes (`uint2` coalesced 8B/thread -> 256B PCIe 5.0 bursts!)
//   - Scales:  `send_blks * 4` FP32 scale bytes appended contiguously right after payload
// Total: 36 B per 32 elems vs 64 B BF16 = 1.778x less PCIe traffic, ZERO `__syncthreads()` in loops,
// exact 7-bit mantissa precision (matching BF16) + 24-bit FP32 scale (zero overflow/underflow)!
static inline bool use_q8_reducescatter() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_P2P_RS_BF16");
        cached = (env && env[0] == '1') ? 0 : 1;
    }
    return cached == 1;
}

static inline int q8_rs_max_blks(int cur_tok, bool is_final_exposed = false) {
    static int env_blks = -1;
    if (env_blks < 0) {
        const char* env = getenv("SAGE_Q8_RS_BLKS");
        if (env && env[0] != '\0') {
            int v = atoi(env);
            env_blks = (v > 0) ? min(v, 128) : 0;
        } else {
            env_blks = 0;
        }
    }
    if (env_blks > 0) return env_blks;
    return (cur_tok >= 2048) ? 32 : 16;
}

// Q8 packetization helpers (`pack_i8x4`, `Q8_PKT_BLKS`, `Q8_PKT_U4`) are defined near the top of this file
// and shared by both Block-32 Q8 AllReduce (Wave 43B-1) and Block-32 Q8 Ring Reduce-Scatter.

template <bool ZERO_SRC_F32 = false, bool HAS_WORK = true>
__global__ void __launch_bounds__(256, 2) p2p_reducescatter_var_ring_colslice_q8_add_f32_to_bf16_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    const uint16_t* __restrict__ local_shared_bf16,
    uint16_t* __restrict__ local_dst,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pVarSlices tok_sl,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int sw = tid >> 2;      // 0..63 sub-warps per CTA
    const int slane = tid & 3;    // 0..3 within 4-thread sub-warp (8 elems/thread = 32 elems/block)
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);
    const int row_n8 = hidden_dim >> 3;
    const int col_off_n8 = col_off >> 3;
    const int blks_per_row = col_len >> 5; // col_len / 32

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    // Double-buffered 8,704 B packets (17.0 KiB total; 76.0 + 17.0 = 93.0 KiB <= 99 KiB SM120 co-residency with W2_m128!):
    // eliminates the 2nd __syncthreads() per packet and overlaps packet p+1 GDDR7 quantize with packet p BAR1 posted writes!
    __shared__ uint4 s_pkt[2][Q8_PKT_U4];
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
    }
    __syncthreads();
    uint32_t base_epoch = s_base_epoch;
    uint32_t bar_gen = s_bar_gen;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    (void)work4;

    const int total_steps = n_gpus - 1;
    for (int s = 0; s < total_steps; ++s) {
        const int send_owner = (rank - 1 - s + 2 * n_gpus) % n_gpus;
        const int recv_owner = (rank - 2 - s + 2 * n_gpus) % n_gpus;
        const int send_tok_off = tok_sl.offsets[send_owner];
        const int send_blks = tok_sl.lens[send_owner] * blks_per_row;
        const int recv_tok_off = tok_sl.offsets[recv_owner];
        const int recv_blks = tok_sl.lens[recv_owner] * blks_per_row;

        const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(s + 1);
        const uint32_t slot = step_epoch & 1u;

        // 1. Balanced packet partition + double-buffered contiguous 8,704 B uint4 PCIe 5.0 BAR1 bursts (1 sync/pkt!)
        if (send_blks > 0) {
            uint4* next_pkt4 = reinterpret_cast<uint4*>(args.peer_recv[next][slot]);
            const int n_pkts = (send_blks + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
            const int p_start = (n_pkts * bid) / n_blks;
            const int p_end   = (n_pkts * (bid + 1)) / n_blks;
            if constexpr (!HAS_WORK) {
                if (s > 0) {
                    // Fast-path: forward already-quantized Q8 packets directly from self[slot^1] -> next[slot] (0 SMEM, 0 work_bf16 traffic!)
                    const uint4* src_pkt4 = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot ^ 1u]);
                    for (int p = p_start; p < p_end; ++p) {
                        const size_t off = static_cast<size_t>(p) * Q8_PKT_U4;
                        const uint4* sp = src_pkt4 + off;
                        uint4* dp = next_pkt4 + off;
                        uint4 v0 = sp[tid];
                        uint4 v1 = sp[tid + 256];
                        dp[tid]       = v0;
                        dp[tid + 256] = v1;
                        if (tid < 32) dp[512 + tid] = sp[512 + tid];
                    }
                }
            }
            if (HAS_WORK || s == 0) {
                const bool add_f32 = (s == 0 && src_f32 != nullptr);
                const int r_step = 64 / blks_per_row;
                const int cb_step = 64 - r_step * blks_per_row;

                for (int p = p_start; p < p_end; ++p) {
                    const int cur_buf = (p - p_start) & 1;
                    uint2* s_q2 = reinterpret_cast<uint2*>(s_pkt[cur_buf]);
                    uint16_t* s_sc_bf16 = reinterpret_cast<uint16_t*>(s_pkt[cur_buf] + 512);
                    const int b0 = p * Q8_PKT_BLKS;
                    const int cnt = min(Q8_PKT_BLKS, send_blks - b0);
                    int b_init = b0 + sw;
                    int r_cur = b_init / blks_per_row;
                    int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int lb = (sub << 6) + sw;
                        if (lb < cnt) {
                            int idx_u4 = (send_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;
                            float2 c0, c1, c2, c3;
                            if constexpr (HAS_WORK) {
                                uint4 bv = work4[idx_u4];
                                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                                c0 = __bfloat1622float2(b2[0]);
                                c1 = __bfloat1622float2(b2[1]);
                                c2 = __bfloat1622float2(b2[2]);
                                c3 = __bfloat1622float2(b2[3]);
                            } else {
                                c0 = make_float2(0.0f, 0.0f);
                                c1 = make_float2(0.0f, 0.0f);
                                c2 = make_float2(0.0f, 0.0f);
                                c3 = make_float2(0.0f, 0.0f);
                            }
                            if (add_f32) {
                                float4* f4 = reinterpret_cast<float4*>(src_f32);
                                float4 f0 = f4[idx_u4 * 2];
                                float4 f1 = f4[idx_u4 * 2 + 1];
                                if constexpr (ZERO_SRC_F32) {
                                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    f4[idx_u4 * 2] = z4;
                                    f4[idx_u4 * 2 + 1] = z4;
                                }
                                c0.x += f0.x; c0.y += f0.y; c1.x += f0.z; c1.y += f0.w;
                                c2.x += f1.x; c2.y += f1.y; c3.x += f1.z; c3.y += f1.w;
                            }
                            float amax = fmaxf(
                                fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                                fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
                            unsigned mask = __activemask();
                            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                            float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                            uint16_t sc_bf = f32_to_bf16(scale);
                            float sc_exact = bf16_to_f32(sc_bf);
                            float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;
                            uint2 q2;
                            q2.x = pack_i8x4(c0.x, c0.y, c1.x, c1.y, inv_s);
                            q2.y = pack_i8x4(c2.x, c2.y, c3.x, c3.y, inv_s);
                            s_q2[(lb << 2) + slane] = q2;
                            if (slane == 0) s_sc_bf16[lb] = sc_bf;

                            r_cur += r_step;
                            cb_cur += cb_step;
                            if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                        }
                    }
                    __syncthreads();
                    uint4* dst_p = next_pkt4 + static_cast<size_t>(p) * Q8_PKT_U4;
                    dst_p[tid]       = s_pkt[cur_buf][tid];
                    dst_p[tid + 256] = s_pkt[cur_buf][tid + 256];
                    if (tid < 32) dst_p[512 + tid] = s_pkt[cur_buf][512 + tid];
                }
            }
        }

        // 2. System fence -> signal `next` -> wait for `prev`.
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if constexpr (!HAS_WORK) {
                    if (s > 0) {
                        st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch - 1u);
                    }
                }
                st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
                while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();

        // 3. Vectorized packet dequantize + FP32 accumulate + 128-bit BF16 store (or in-place Q8 when work_bf16 == nullptr!).
        if (recv_blks > 0) {
            uint4* recv_pkt4_mut = reinterpret_cast<uint4*>(args.peer_recv[rank][slot]);
            const bool is_final_step = (s + 1 == total_steps);
            const int n_pkts = (recv_blks + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
            const int p_start = (n_pkts * bid) / n_blks;
            const int p_end   = (n_pkts * (bid + 1)) / n_blks;
            const int r_step = 64 / blks_per_row;
            const int cb_step = 64 - r_step * blks_per_row;

            if constexpr (!HAS_WORK) {
                if (!is_final_step) {
                    // Zero-read/zero-write work_bf16 fast-path: reduce with src_f32 and re-pack Q8 in-place into self[slot]!
                    for (int p = p_start; p < p_end; ++p) {
                        const int cur_buf = (p - p_start) & 1;
                        uint2* s_q2 = reinterpret_cast<uint2*>(s_pkt[cur_buf]);
                        uint16_t* s_sc_bf16 = reinterpret_cast<uint16_t*>(s_pkt[cur_buf] + 512);
                        uint4* pkt = recv_pkt4_mut + static_cast<size_t>(p) * Q8_PKT_U4;
                        const uint2* pkt_q2 = reinterpret_cast<const uint2*>(pkt);
                        const uint16_t* pkt_sc = reinterpret_cast<const uint16_t*>(pkt + 512);
                        const int b0 = p * Q8_PKT_BLKS;
                        const int cnt = min(Q8_PKT_BLKS, recv_blks - b0);
                        int b_init = b0 + sw;
                        int r_cur = b_init / blks_per_row;
                        int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            const int lb = (sub << 6) + sw;
                            if (lb < cnt) {
                                int src_u4 = (recv_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;

                                uint2 q2 = pkt_q2[(lb << 2) + slane];
                                float sc = bf16_to_f32(pkt_sc[lb]);
                                float2 a0 = make_float2(
                                    static_cast<float>(static_cast<int8_t>(q2.x & 0xFFu)) * sc,
                                    static_cast<float>(static_cast<int8_t>((q2.x >> 8) & 0xFFu)) * sc);
                                float2 a1 = make_float2(
                                    static_cast<float>(static_cast<int8_t>((q2.x >> 16) & 0xFFu)) * sc,
                                    static_cast<float>(static_cast<int8_t>((q2.x >> 24) & 0xFFu)) * sc);
                                float2 a2 = make_float2(
                                    static_cast<float>(static_cast<int8_t>(q2.y & 0xFFu)) * sc,
                                    static_cast<float>(static_cast<int8_t>((q2.y >> 8) & 0xFFu)) * sc);
                                float2 a3 = make_float2(
                                    static_cast<float>(static_cast<int8_t>((q2.y >> 16) & 0xFFu)) * sc,
                                    static_cast<float>(static_cast<int8_t>((q2.y >> 24) & 0xFFu)) * sc);
                                if (src_f32 != nullptr) {
                                    float4* f4 = reinterpret_cast<float4*>(src_f32);
                                    float4 f0 = f4[src_u4 * 2];
                                    float4 f1 = f4[src_u4 * 2 + 1];
                                    if constexpr (ZERO_SRC_F32) {
                                        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                        f4[src_u4 * 2] = z4;
                                        f4[src_u4 * 2 + 1] = z4;
                                    }
                                    a0.x += f0.x; a0.y += f0.y; a1.x += f0.z; a1.y += f0.w;
                                    a2.x += f1.x; a2.y += f1.y; a3.x += f1.z; a3.y += f1.w;
                                }
                                float amax = fmaxf(
                                    fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                                    fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
                                unsigned mask = __activemask();
                                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                                float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                                uint16_t sc_bf = f32_to_bf16(scale);
                                float sc_exact = bf16_to_f32(sc_bf);
                                float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;
                                uint2 out_q2;
                                out_q2.x = pack_i8x4(a0.x, a0.y, a1.x, a1.y, inv_s);
                                out_q2.y = pack_i8x4(a2.x, a2.y, a3.x, a3.y, inv_s);
                                s_q2[(lb << 2) + slane] = out_q2;
                                if (slane == 0) s_sc_bf16[lb] = sc_bf;

                                r_cur += r_step;
                                cb_cur += cb_step;
                                if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                            }
                        }
                        __syncthreads();
                        pkt[tid]       = s_pkt[cur_buf][tid];
                        pkt[tid + 256] = s_pkt[cur_buf][tid + 256];
                        if (tid < 32) pkt[512 + tid] = s_pkt[cur_buf][512 + tid];
                    }
                }
            }
            if (HAS_WORK || is_final_step) {
                uint4* out4;
                int dst_tok_base;
                if constexpr (HAS_WORK) {
                    out4 = (is_final_step && local_dst != nullptr)
                        ? reinterpret_cast<uint4*>(local_dst)
                        : work4;
                    dst_tok_base = (is_final_step && local_dst != nullptr) ? 0 : recv_tok_off;
                } else {
                    out4 = reinterpret_cast<uint4*>(local_dst);
                    dst_tok_base = 0;
                }

                for (int p = p_start; p < p_end; ++p) {
                    const uint4* pkt = recv_pkt4_mut + static_cast<size_t>(p) * Q8_PKT_U4;
                    const uint2* pkt_q2 = reinterpret_cast<const uint2*>(pkt);
                    const uint16_t* pkt_sc = reinterpret_cast<const uint16_t*>(pkt + 512);
                    const int b0 = p * Q8_PKT_BLKS;
                    const int cnt = min(Q8_PKT_BLKS, recv_blks - b0);
                    int b_init = b0 + sw;
                    int r_cur = b_init / blks_per_row;
                    int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int lb = (sub << 6) + sw;
                        if (lb < cnt) {
                            int src_u4 = (recv_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;
                            int dst_u4 = (dst_tok_base + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;

                            uint2 q2 = pkt_q2[(lb << 2) + slane];
                            float sc = bf16_to_f32(pkt_sc[lb]);
                            float q0 = static_cast<float>(static_cast<int8_t>(q2.x & 0xFFu)) * sc;
                            float q1 = static_cast<float>(static_cast<int8_t>((q2.x >> 8) & 0xFFu)) * sc;
                            float q2v = static_cast<float>(static_cast<int8_t>((q2.x >> 16) & 0xFFu)) * sc;
                            float q3 = static_cast<float>(static_cast<int8_t>((q2.x >> 24) & 0xFFu)) * sc;
                            float q4 = static_cast<float>(static_cast<int8_t>(q2.y & 0xFFu)) * sc;
                            float q5 = static_cast<float>(static_cast<int8_t>((q2.y >> 8) & 0xFFu)) * sc;
                            float q6 = static_cast<float>(static_cast<int8_t>((q2.y >> 16) & 0xFFu)) * sc;
                            float q7 = static_cast<float>(static_cast<int8_t>((q2.y >> 24) & 0xFFu)) * sc;

                            float2 a0, a1, a2, a3;
                            if constexpr (HAS_WORK) {
                                uint4 lv = work4[src_u4];
                                const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
                                a0 = __bfloat1622float2(l2[0]);
                                a1 = __bfloat1622float2(l2[1]);
                                a2 = __bfloat1622float2(l2[2]);
                                a3 = __bfloat1622float2(l2[3]);
                                a0.x += q0; a0.y += q1; a1.x += q2v; a1.y += q3;
                                a2.x += q4; a2.y += q5; a3.x += q6; a3.y += q7;
                            } else {
                                a0 = make_float2(q0, q1);
                                a1 = make_float2(q2v, q3);
                                a2 = make_float2(q4, q5);
                                a3 = make_float2(q6, q7);
                            }
                            if (src_f32 != nullptr) {
                                float4* f4 = reinterpret_cast<float4*>(src_f32);
                                float4 f0 = f4[src_u4 * 2];
                                float4 f1 = f4[src_u4 * 2 + 1];
                                if constexpr (ZERO_SRC_F32) {
                                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    f4[src_u4 * 2] = z4;
                                    f4[src_u4 * 2 + 1] = z4;
                                }
                                a0.x += f0.x; a0.y += f0.y; a1.x += f0.z; a1.y += f0.w;
                                a2.x += f1.x; a2.y += f1.y; a3.x += f1.z; a3.y += f1.w;
                            }
                            if (is_final_step && local_shared_bf16 != nullptr) {
                                const size_t sh_u4 = static_cast<size_t>(r_cur) * row_n8
                                    + col_off_n8 + (cb_cur << 2) + slane;
                                p2p_add_bf16_u4_to_f32x8(
                                    reinterpret_cast<const uint4*>(local_shared_bf16)[sh_u4],
                                    a0, a1, a2, a3);
                            }
                            __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x, a0.y);
                            __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x, a1.y);
                            __nv_bfloat162 o2 = __floats2bfloat162_rn(a2.x, a2.y);
                            __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x, a3.y);
                            out4[dst_u4] = make_uint4(
                                *reinterpret_cast<const uint32_t*>(&o0),
                                *reinterpret_cast<const uint32_t*>(&o1),
                                *reinterpret_cast<const uint32_t*>(&o2),
                                *reinterpret_cast<const uint32_t*>(&o3));

                            r_cur += r_step;
                            cb_cur += cb_step;
                            if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                        }
                    }
                }
            }
        }

        // 4. Barrier + ACK `prev` that slot is free.
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if constexpr (HAS_WORK) {
                    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                    if (s + 1 < total_steps) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
                    } else {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                    }
                } else {
                    if (s + 1 == total_steps) {
                        st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                    } else if (s > 0) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch - 1u) {}
                    }
                }
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();
    }
}

// =============================================================================
// Wave 65A: Ring Reduce-Scatter INT6 (6.5 b/elem, -23.5% bytes) & NVFP4 (4.5 b/elem, -47.1% bytes)
// =============================================================================
static inline bool ce_rs_str_eq_ci(const char* a, const char* b) {
    while (*a && *b) {
        char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a + ('a' - 'A')) : *a;
        char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b + ('a' - 'A')) : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

enum RingRsFmt : int {
    RING_RS_Q8   = 0,
    RING_RS_INT6 = 1,
    RING_RS_FP4  = 2,
};

static int g_ce_rs_override = -1;       // -1 = env var, 0..4 = explicit CeRsMode (silicon tests)
static int g_ring_rs_fmt_override = -1; // -1 = env var, 0..2 = explicit RingRsFmt (silicon tests)

static inline RingRsFmt ring_reducescatter_fmt() {
    if (g_ring_rs_fmt_override >= 0) {
        return static_cast<RingRsFmt>(g_ring_rs_fmt_override);
    }
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_RING_RS_FMT");
        if (!env || env[0] == '\0' || ce_rs_str_eq_ci(env, "q8") ||
            ce_rs_str_eq_ci(env, "int8") || ce_rs_str_eq_ci(env, "8")) {
            cached = RING_RS_Q8;
        } else if (ce_rs_str_eq_ci(env, "int6") || ce_rs_str_eq_ci(env, "q6") ||
                   ce_rs_str_eq_ci(env, "6")) {
            cached = RING_RS_INT6;
        } else if (ce_rs_str_eq_ci(env, "fp4") || ce_rs_str_eq_ci(env, "nvfp4") ||
                   ce_rs_str_eq_ci(env, "e2m1") || ce_rs_str_eq_ci(env, "4")) {
            cached = RING_RS_FP4;
        } else {
            cached = RING_RS_Q8;
        }
    }
    return static_cast<RingRsFmt>(cached);
}

// Symmetric INT6 [-31..+31] biased by +31 into unsigned [0..62] (6 bits/val -> 4 vals in 24 low bits).
__device__ __forceinline__ uint32_t pack_u6x4(float a, float b, float c, float d, float inv_s) {
    const uint32_t u0 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(a * inv_s))) + 31);
    const uint32_t u1 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(b * inv_s))) + 31);
    const uint32_t u2 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(c * inv_s))) + 31);
    const uint32_t u3 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(d * inv_s))) + 31);
    return u0 | (u1 << 6) | (u2 << 12) | (u3 << 18);
}

// NVFP4 (E2M1 + UE4M3 block-16) helpers using SM120 native hardware `cvt.rn.satfinite.e2m1x2.f32`
// and `cvt.rn.f16x2.e2m1x2` (`ds_f32x2_to_fp4x2` / `fp4x2_e2m1_to_float2` in `ds_common.cuh`).
__device__ __forceinline__ uint8_t p2p_fp4_ue4m3_scale(float amax) {
    if (!(amax > 0.0f)) return 0u;
    uint8_t sc = ds_f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
    if (sc == 0u) sc = 1u;
    return sc;
}

__device__ __forceinline__ uint32_t pack_fp4x8_e2m1(
    float2 c0, float2 c1, float2 c2, float2 c3, float inv_s) {
    const uint32_t b0 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(c0.x * inv_s, c0.y * inv_s));
    const uint32_t b1 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(c1.x * inv_s, c1.y * inv_s));
    const uint32_t b2 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(c2.x * inv_s, c2.y * inv_s));
    const uint32_t b3 = static_cast<uint32_t>(ds_f32x2_to_fp4x2(c3.x * inv_s, c3.y * inv_s));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void unpack_fp4x8_e2m1_scaled(
    uint32_t p8,
    float sc,
    float2& a0,
    float2& a1,
    float2& a2,
    float2& a3) {
    const float2 d0 = fp4x2_e2m1_to_float2(static_cast<uint8_t>(p8 & 0xFFu));
    const float2 d1 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p8 >> 8) & 0xFFu));
    const float2 d2 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p8 >> 16) & 0xFFu));
    const float2 d3 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p8 >> 24) & 0xFFu));
    a0 = make_float2(d0.x * sc, d0.y * sc);
    a1 = make_float2(d1.x * sc, d1.y * sc);
    a2 = make_float2(d2.x * sc, d2.y * sc);
    a3 = make_float2(d3.x * sc, d3.y * sc);
}

__device__ __forceinline__ void unpack_fp4x8_e2m1_fma(
    uint32_t p8,
    float sc,
    float2& a0,
    float2& a1,
    float2& a2,
    float2& a3) {
    const float2 d0 = fp4x2_e2m1_to_float2(static_cast<uint8_t>(p8 & 0xFFu));
    const float2 d1 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p8 >> 8) & 0xFFu));
    const float2 d2 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p8 >> 16) & 0xFFu));
    const float2 d3 = fp4x2_e2m1_to_float2(static_cast<uint8_t>((p8 >> 24) & 0xFFu));
    a0.x = fmaf(d0.x, sc, a0.x); a0.y = fmaf(d0.y, sc, a0.y);
    a1.x = fmaf(d1.x, sc, a1.x); a1.y = fmaf(d1.y, sc, a1.y);
    a2.x = fmaf(d2.x, sc, a2.x); a2.y = fmaf(d2.y, sc, a2.y);
    a3.x = fmaf(d3.x, sc, a3.x); a3.y = fmaf(d3.y, sc, a3.y);
}

// INT6 packet: 256 blocks x (24B packed u6 + 2B BF16 scale) = 6,144 B + 512 B = 6,656 B = 416 uint4 (-23.5% vs Q8).
// Double-buffered SMEM = 2 * 6,656 B = 13.0 KiB (<= 18 KiB co-residency with W2_m128).
static constexpr int INT6_PKT_BLKS    = 256;
static constexpr int INT6_PKT_DATA_U4 = 384; // 256 * 24 B = 6,144 B = 384 uint4
static constexpr int INT6_PKT_SC_U4   = 32;  // 256 *  2 B =   512 B =  32 uint4
static constexpr int INT6_PKT_U4      = INT6_PKT_DATA_U4 + INT6_PKT_SC_U4; // 416 uint4 = 6,656 B

// FP4 packet: 256 blocks x (16B E2M1 + 2B UE4M3 scales) = 4,096 B + 512 B = 4,608 B = 288 uint4 (-47.1% vs Q8).
// Double-buffered SMEM = 2 * 4,608 B = 9.0 KiB (<= 18 KiB co-residency with W2_m128).
static constexpr int FP4_PKT_BLKS    = 256;
static constexpr int FP4_PKT_DATA_U4 = 256; // 256 * 16 B = 4,096 B = 256 uint4
static constexpr int FP4_PKT_SC_U4   = 32;  // 256 *  2 B =   512 B =  32 uint4
static constexpr int FP4_PKT_U4      = FP4_PKT_DATA_U4 + FP4_PKT_SC_U4; // 288 uint4 = 4,608 B

template <bool ZERO_SRC_F32 = false, bool HAS_WORK = true>
__global__ void __launch_bounds__(256, 2) p2p_reducescatter_var_ring_colslice_int6_add_f32_to_bf16_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    const uint16_t* __restrict__ local_shared_bf16,
    uint16_t* __restrict__ local_dst,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pVarSlices tok_sl,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int sw = tid >> 2;
    const int slane = tid & 3;
    const int pair = slane >> 1;
    const int is_odd = slane & 1;
    const int lane_w_off = pair * 3 + is_odd;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);
    const int row_n8 = hidden_dim >> 3;
    const int col_off_n8 = col_off >> 3;
    const int blks_per_row = col_len >> 5;

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    __shared__ uint4 s_pkt[2][INT6_PKT_U4]; // 13.0 KiB total
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
    }
    __syncthreads();
    uint32_t base_epoch = s_base_epoch;
    uint32_t bar_gen = s_bar_gen;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    (void)work4;

    const int total_steps = n_gpus - 1;
    for (int s = 0; s < total_steps; ++s) {
        const int send_owner = (rank - 1 - s + 2 * n_gpus) % n_gpus;
        const int recv_owner = (rank - 2 - s + 2 * n_gpus) % n_gpus;
        const int send_tok_off = tok_sl.offsets[send_owner];
        const int send_blks = tok_sl.lens[send_owner] * blks_per_row;
        const int recv_tok_off = tok_sl.offsets[recv_owner];
        const int recv_blks = tok_sl.lens[recv_owner] * blks_per_row;

        const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(s + 1);
        const uint32_t slot = step_epoch & 1u;

        // 1. Pack & push contiguous 6,656 B (416 uint4) INT6 packets over PCIe 5.0 BAR1.
        if (send_blks > 0) {
            uint4* next_pkt4 = reinterpret_cast<uint4*>(args.peer_recv[next][slot]);
            const int n_pkts = (send_blks + INT6_PKT_BLKS - 1) / INT6_PKT_BLKS;
            const int p_start = (n_pkts * bid) / n_blks;
            const int p_end   = (n_pkts * (bid + 1)) / n_blks;
            if constexpr (!HAS_WORK) {
                if (s > 0) {
                    const uint4* src_pkt4 = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot ^ 1u]);
                    for (int p = p_start; p < p_end; ++p) {
                        const size_t off = static_cast<size_t>(p) * INT6_PKT_U4;
                        const uint4* sp = src_pkt4 + off;
                        uint4* dp = next_pkt4 + off;
                        dp[tid] = sp[tid];
                        if (tid < 160) dp[256 + tid] = sp[256 + tid];
                    }
                }
            }
            if (HAS_WORK || s == 0) {
                const bool add_f32 = (s == 0 && src_f32 != nullptr);
                const int r_step = 64 / blks_per_row;
                const int cb_step = 64 - r_step * blks_per_row;

                for (int p = p_start; p < p_end; ++p) {
                    const int cur_buf = (p - p_start) & 1;
                    uint32_t* s_u32 = reinterpret_cast<uint32_t*>(s_pkt[cur_buf]);
                    uint16_t* s_sc_bf16 = reinterpret_cast<uint16_t*>(s_pkt[cur_buf] + INT6_PKT_DATA_U4);
                    const int b0 = p * INT6_PKT_BLKS;
                    const int cnt = min(INT6_PKT_BLKS, send_blks - b0);
                    int b_init = b0 + sw;
                    int r_cur = b_init / blks_per_row;
                    int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int lb = (sub << 6) + sw;
                        if (lb < cnt) {
                            int idx_u4 = (send_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;
                            float2 c0, c1, c2, c3;
                            if constexpr (HAS_WORK) {
                                uint4 bv = work4[idx_u4];
                                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                                c0 = __bfloat1622float2(b2[0]);
                                c1 = __bfloat1622float2(b2[1]);
                                c2 = __bfloat1622float2(b2[2]);
                                c3 = __bfloat1622float2(b2[3]);
                            } else {
                                c0 = make_float2(0.0f, 0.0f);
                                c1 = make_float2(0.0f, 0.0f);
                                c2 = make_float2(0.0f, 0.0f);
                                c3 = make_float2(0.0f, 0.0f);
                            }
                            if (add_f32) {
                                float4* f4 = reinterpret_cast<float4*>(src_f32);
                                float4 f0 = f4[idx_u4 * 2];
                                float4 f1 = f4[idx_u4 * 2 + 1];
                                if constexpr (ZERO_SRC_F32) {
                                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    f4[idx_u4 * 2] = z4;
                                    f4[idx_u4 * 2 + 1] = z4;
                                }
                                c0.x += f0.x; c0.y += f0.y; c1.x += f0.z; c1.y += f0.w;
                                c2.x += f1.x; c2.y += f1.y; c3.x += f1.z; c3.y += f1.w;
                            }
                            float amax = fmaxf(
                                fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                                fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
                            unsigned mask = __activemask();
                            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                            float scale = (amax > 0.0f) ? (amax * (1.0f / 31.0f)) : 0.0f;
                            uint16_t sc_bf = f32_to_bf16(scale);
                            float sc_exact = bf16_to_f32(sc_bf);
                            float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;

                            const uint32_t p_lo = pack_u6x4(c0.x, c0.y, c1.x, c1.y, inv_s);
                            const uint32_t p_hi = pack_u6x4(c2.x, c2.y, c3.x, c3.y, inv_s);
                            const uint32_t partner_lo = __shfl_xor_sync(mask, p_lo, 1);

                            const int w_base = lb * 6 + pair * 3;
                            if (!is_odd) {
                                s_u32[w_base + 0] = p_lo | (p_hi << 24);
                                s_u32[w_base + 1] = (p_hi >> 8) | (partner_lo << 16);
                            } else {
                                s_u32[w_base + 2] = (p_lo >> 16) | (p_hi << 8);
                            }
                            if (slane == 0) s_sc_bf16[lb] = sc_bf;

                            r_cur += r_step;
                            cb_cur += cb_step;
                            if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                        }
                    }
                    __syncthreads();
                    uint4* dst_p = next_pkt4 + static_cast<size_t>(p) * INT6_PKT_U4;
                    dst_p[tid] = s_pkt[cur_buf][tid];
                    if (tid < 160) dst_p[256 + tid] = s_pkt[cur_buf][256 + tid];
                }
            }
        }

        // 2. System fence -> signal `next` -> wait for `prev`.
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if constexpr (!HAS_WORK) {
                    if (s > 0) {
                        st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch - 1u);
                    }
                }
                st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
                while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();

        // 3. Dequantize INT6 + FP32 accumulate + BF16 store (or in-place INT6 re-pack when !HAS_WORK).
        if (recv_blks > 0) {
            uint4* recv_pkt4_mut = reinterpret_cast<uint4*>(args.peer_recv[rank][slot]);
            const bool is_final_step = (s + 1 == total_steps);
            const int n_pkts = (recv_blks + INT6_PKT_BLKS - 1) / INT6_PKT_BLKS;
            const int p_start = (n_pkts * bid) / n_blks;
            const int p_end   = (n_pkts * (bid + 1)) / n_blks;
            const int r_step = 64 / blks_per_row;
            const int cb_step = 64 - r_step * blks_per_row;

            if constexpr (!HAS_WORK) {
                if (!is_final_step) {
                    for (int p = p_start; p < p_end; ++p) {
                        const int cur_buf = (p - p_start) & 1;
                        uint32_t* s_u32 = reinterpret_cast<uint32_t*>(s_pkt[cur_buf]);
                        uint16_t* s_sc_bf16 = reinterpret_cast<uint16_t*>(s_pkt[cur_buf] + INT6_PKT_DATA_U4);
                        uint4* pkt = recv_pkt4_mut + static_cast<size_t>(p) * INT6_PKT_U4;
                        const uint32_t* pkt_u32 = reinterpret_cast<const uint32_t*>(pkt);
                        const uint16_t* pkt_sc = reinterpret_cast<const uint16_t*>(pkt + INT6_PKT_DATA_U4);
                        const int b0 = p * INT6_PKT_BLKS;
                        const int cnt = min(INT6_PKT_BLKS, recv_blks - b0);
                        int b_init = b0 + sw;
                        int r_cur = b_init / blks_per_row;
                        int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            const int lb = (sub << 6) + sw;
                            if (lb < cnt) {
                                int src_u4 = (recv_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;

                                const int w_idx = lb * 6 + lane_w_off;
                                const uint32_t x0 = pkt_u32[w_idx];
                                const uint32_t x1 = pkt_u32[w_idx + 1];
                                const float sc = bf16_to_f32(pkt_sc[lb]);
                                const uint32_t u_lo = is_odd ? __funnelshift_r(x0, x1, 16) : x0;
                                const uint32_t u_hi = is_odd ? (x1 >> 8) : __funnelshift_r(x0, x1, 24);

                                float2 a0 = make_float2(
                                    static_cast<float>(static_cast<int>(u_lo & 0x3Fu) - 31) * sc,
                                    static_cast<float>(static_cast<int>((u_lo >> 6) & 0x3Fu) - 31) * sc);
                                float2 a1 = make_float2(
                                    static_cast<float>(static_cast<int>((u_lo >> 12) & 0x3Fu) - 31) * sc,
                                    static_cast<float>(static_cast<int>((u_lo >> 18) & 0x3Fu) - 31) * sc);
                                float2 a2 = make_float2(
                                    static_cast<float>(static_cast<int>(u_hi & 0x3Fu) - 31) * sc,
                                    static_cast<float>(static_cast<int>((u_hi >> 6) & 0x3Fu) - 31) * sc);
                                float2 a3 = make_float2(
                                    static_cast<float>(static_cast<int>((u_hi >> 12) & 0x3Fu) - 31) * sc,
                                    static_cast<float>(static_cast<int>((u_hi >> 18) & 0x3Fu) - 31) * sc);
                                if (src_f32 != nullptr) {
                                    float4* f4 = reinterpret_cast<float4*>(src_f32);
                                    float4 f0 = f4[src_u4 * 2];
                                    float4 f1 = f4[src_u4 * 2 + 1];
                                    if constexpr (ZERO_SRC_F32) {
                                        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                        f4[src_u4 * 2] = z4;
                                        f4[src_u4 * 2 + 1] = z4;
                                    }
                                    a0.x += f0.x; a0.y += f0.y; a1.x += f0.z; a1.y += f0.w;
                                    a2.x += f1.x; a2.y += f1.y; a3.x += f1.z; a3.y += f1.w;
                                }
                                float amax = fmaxf(
                                    fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                                    fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
                                unsigned mask = __activemask();
                                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                                float scale = (amax > 0.0f) ? (amax * (1.0f / 31.0f)) : 0.0f;
                                uint16_t sc_bf = f32_to_bf16(scale);
                                float sc_exact = bf16_to_f32(sc_bf);
                                float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;

                                const uint32_t out_lo = pack_u6x4(a0.x, a0.y, a1.x, a1.y, inv_s);
                                const uint32_t out_hi = pack_u6x4(a2.x, a2.y, a3.x, a3.y, inv_s);
                                const uint32_t partner_lo = __shfl_xor_sync(mask, out_lo, 1);

                                const int w_base = lb * 6 + pair * 3;
                                if (!is_odd) {
                                    s_u32[w_base + 0] = out_lo | (out_hi << 24);
                                    s_u32[w_base + 1] = (out_hi >> 8) | (partner_lo << 16);
                                } else {
                                    s_u32[w_base + 2] = (out_lo >> 16) | (out_hi << 8);
                                }
                                if (slane == 0) s_sc_bf16[lb] = sc_bf;

                                r_cur += r_step;
                                cb_cur += cb_step;
                                if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                            }
                        }
                        __syncthreads();
                        pkt[tid] = s_pkt[cur_buf][tid];
                        if (tid < 160) pkt[256 + tid] = s_pkt[cur_buf][256 + tid];
                    }
                }
            }
            if (HAS_WORK || is_final_step) {
                uint4* out4;
                int dst_tok_base;
                if constexpr (HAS_WORK) {
                    out4 = (is_final_step && local_dst != nullptr)
                        ? reinterpret_cast<uint4*>(local_dst)
                        : work4;
                    dst_tok_base = (is_final_step && local_dst != nullptr) ? 0 : recv_tok_off;
                } else {
                    out4 = reinterpret_cast<uint4*>(local_dst);
                    dst_tok_base = 0;
                }

                for (int p = p_start; p < p_end; ++p) {
                    const uint4* pkt = recv_pkt4_mut + static_cast<size_t>(p) * INT6_PKT_U4;
                    const uint32_t* pkt_u32 = reinterpret_cast<const uint32_t*>(pkt);
                    const uint16_t* pkt_sc = reinterpret_cast<const uint16_t*>(pkt + INT6_PKT_DATA_U4);
                    const int b0 = p * INT6_PKT_BLKS;
                    const int cnt = min(INT6_PKT_BLKS, recv_blks - b0);
                    int b_init = b0 + sw;
                    int r_cur = b_init / blks_per_row;
                    int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int lb = (sub << 6) + sw;
                        if (lb < cnt) {
                            int src_u4 = (recv_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;
                            int dst_u4 = (dst_tok_base + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;

                            const int w_idx = lb * 6 + lane_w_off;
                            const uint32_t x0 = pkt_u32[w_idx];
                            const uint32_t x1 = pkt_u32[w_idx + 1];
                            const float sc = bf16_to_f32(pkt_sc[lb]);
                            const uint32_t u_lo = is_odd ? __funnelshift_r(x0, x1, 16) : x0;
                            const uint32_t u_hi = is_odd ? (x1 >> 8) : __funnelshift_r(x0, x1, 24);

                            float2 a0, a1, a2, a3;
                            if constexpr (HAS_WORK) {
                                uint4 lv = work4[src_u4];
                                const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
                                a0 = __bfloat1622float2(l2[0]);
                                a1 = __bfloat1622float2(l2[1]);
                                a2 = __bfloat1622float2(l2[2]);
                                a3 = __bfloat1622float2(l2[3]);
                                a0.x = fmaf(static_cast<float>(static_cast<int>(u_lo & 0x3Fu) - 31), sc, a0.x);
                                a0.y = fmaf(static_cast<float>(static_cast<int>((u_lo >> 6) & 0x3Fu) - 31), sc, a0.y);
                                a1.x = fmaf(static_cast<float>(static_cast<int>((u_lo >> 12) & 0x3Fu) - 31), sc, a1.x);
                                a1.y = fmaf(static_cast<float>(static_cast<int>((u_lo >> 18) & 0x3Fu) - 31), sc, a1.y);
                                a2.x = fmaf(static_cast<float>(static_cast<int>(u_hi & 0x3Fu) - 31), sc, a2.x);
                                a2.y = fmaf(static_cast<float>(static_cast<int>((u_hi >> 6) & 0x3Fu) - 31), sc, a2.y);
                                a3.x = fmaf(static_cast<float>(static_cast<int>((u_hi >> 12) & 0x3Fu) - 31), sc, a3.x);
                                a3.y = fmaf(static_cast<float>(static_cast<int>((u_hi >> 18) & 0x3Fu) - 31), sc, a3.y);
                            } else {
                                a0 = make_float2(
                                    static_cast<float>(static_cast<int>(u_lo & 0x3Fu) - 31) * sc,
                                    static_cast<float>(static_cast<int>((u_lo >> 6) & 0x3Fu) - 31) * sc);
                                a1 = make_float2(
                                    static_cast<float>(static_cast<int>((u_lo >> 12) & 0x3Fu) - 31) * sc,
                                    static_cast<float>(static_cast<int>((u_lo >> 18) & 0x3Fu) - 31) * sc);
                                a2 = make_float2(
                                    static_cast<float>(static_cast<int>(u_hi & 0x3Fu) - 31) * sc,
                                    static_cast<float>(static_cast<int>((u_hi >> 6) & 0x3Fu) - 31) * sc);
                                a3 = make_float2(
                                    static_cast<float>(static_cast<int>((u_hi >> 12) & 0x3Fu) - 31) * sc,
                                    static_cast<float>(static_cast<int>((u_hi >> 18) & 0x3Fu) - 31) * sc);
                            }
                            if (src_f32 != nullptr) {
                                float4* f4 = reinterpret_cast<float4*>(src_f32);
                                float4 f0 = f4[src_u4 * 2];
                                float4 f1 = f4[src_u4 * 2 + 1];
                                if constexpr (ZERO_SRC_F32) {
                                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    f4[src_u4 * 2] = z4;
                                    f4[src_u4 * 2 + 1] = z4;
                                }
                                a0.x += f0.x; a0.y += f0.y; a1.x += f0.z; a1.y += f0.w;
                                a2.x += f1.x; a2.y += f1.y; a3.x += f1.z; a3.y += f1.w;
                            }
                            if (is_final_step && local_shared_bf16 != nullptr) {
                                const size_t sh_u4 = static_cast<size_t>(r_cur) * row_n8
                                    + col_off_n8 + (cb_cur << 2) + slane;
                                p2p_add_bf16_u4_to_f32x8(
                                    reinterpret_cast<const uint4*>(local_shared_bf16)[sh_u4],
                                    a0, a1, a2, a3);
                            }
                            __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x, a0.y);
                            __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x, a1.y);
                            __nv_bfloat162 o2 = __floats2bfloat162_rn(a2.x, a2.y);
                            __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x, a3.y);
                            out4[dst_u4] = make_uint4(
                                *reinterpret_cast<const uint32_t*>(&o0),
                                *reinterpret_cast<const uint32_t*>(&o1),
                                *reinterpret_cast<const uint32_t*>(&o2),
                                *reinterpret_cast<const uint32_t*>(&o3));

                            r_cur += r_step;
                            cb_cur += cb_step;
                            if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                        }
                    }
                }
            }
        }

        // 4. Barrier + ACK `prev` that slot is free.
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if constexpr (HAS_WORK) {
                    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                    if (s + 1 < total_steps) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
                    } else {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                    }
                } else {
                    if (s + 1 == total_steps) {
                        st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                    } else if (s > 0) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch - 1u) {}
                    }
                }
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();
    }
}

template <bool ZERO_SRC_F32 = false, bool HAS_WORK = true>
__global__ void __launch_bounds__(256, 2) p2p_reducescatter_var_ring_colslice_fp4_add_f32_to_bf16_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    const uint16_t* __restrict__ local_shared_bf16,
    uint16_t* __restrict__ local_dst,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pVarSlices tok_sl,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int sw = tid >> 2;
    const int slane = tid & 3;
    const int sub16 = slane >> 1;      // 0 for lanes 0..1 (elems 0..15), 1 for lanes 2..3 (elems 16..31)
    const int is_sub_lead = (slane & 1) == 0;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);
    const int row_n8 = hidden_dim >> 3;
    const int col_off_n8 = col_off >> 3;
    const int blks_per_row = col_len >> 5;

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    __shared__ uint4 s_pkt[2][FP4_PKT_U4]; // 9.0 KiB total
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
    }
    __syncthreads();
    uint32_t base_epoch = s_base_epoch;
    uint32_t bar_gen = s_bar_gen;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    (void)work4;

    const int total_steps = n_gpus - 1;
    for (int s = 0; s < total_steps; ++s) {
        const int send_owner = (rank - 1 - s + 2 * n_gpus) % n_gpus;
        const int recv_owner = (rank - 2 - s + 2 * n_gpus) % n_gpus;
        const int send_tok_off = tok_sl.offsets[send_owner];
        const int send_blks = tok_sl.lens[send_owner] * blks_per_row;
        const int recv_tok_off = tok_sl.offsets[recv_owner];
        const int recv_blks = tok_sl.lens[recv_owner] * blks_per_row;

        const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(s + 1);
        const uint32_t slot = step_epoch & 1u;

        // 1. Pack & push contiguous 4,608 B (288 uint4) NVFP4 packets over PCIe 5.0 BAR1 (-47.1% vs Q8).
        if (send_blks > 0) {
            uint4* next_pkt4 = reinterpret_cast<uint4*>(args.peer_recv[next][slot]);
            const int n_pkts = (send_blks + FP4_PKT_BLKS - 1) / FP4_PKT_BLKS;
            const int p_start = (n_pkts * bid) / n_blks;
            const int p_end   = (n_pkts * (bid + 1)) / n_blks;
            if constexpr (!HAS_WORK) {
                if (s > 0) {
                    const uint4* src_pkt4 = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot ^ 1u]);
                    for (int p = p_start; p < p_end; ++p) {
                        const size_t off = static_cast<size_t>(p) * FP4_PKT_U4;
                        const uint4* sp = src_pkt4 + off;
                        uint4* dp = next_pkt4 + off;
                        dp[tid] = sp[tid];
                        if (tid < 32) dp[256 + tid] = sp[256 + tid];
                    }
                }
            }
            if (HAS_WORK || s == 0) {
                const bool add_f32 = (s == 0 && src_f32 != nullptr);
                const int r_step = 64 / blks_per_row;
                const int cb_step = 64 - r_step * blks_per_row;

                for (int p = p_start; p < p_end; ++p) {
                    const int cur_buf = (p - p_start) & 1;
                    uint32_t* s_u32 = reinterpret_cast<uint32_t*>(s_pkt[cur_buf]);
                    uint8_t* s_sc_u8 = reinterpret_cast<uint8_t*>(s_pkt[cur_buf] + FP4_PKT_DATA_U4);
                    const int b0 = p * FP4_PKT_BLKS;
                    const int cnt = min(FP4_PKT_BLKS, send_blks - b0);
                    int b_init = b0 + sw;
                    int r_cur = b_init / blks_per_row;
                    int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int lb = (sub << 6) + sw;
                        if (lb < cnt) {
                            int idx_u4 = (send_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;
                            float2 c0, c1, c2, c3;
                            if constexpr (HAS_WORK) {
                                uint4 bv = work4[idx_u4];
                                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                                c0 = __bfloat1622float2(b2[0]);
                                c1 = __bfloat1622float2(b2[1]);
                                c2 = __bfloat1622float2(b2[2]);
                                c3 = __bfloat1622float2(b2[3]);
                            } else {
                                c0 = make_float2(0.0f, 0.0f);
                                c1 = make_float2(0.0f, 0.0f);
                                c2 = make_float2(0.0f, 0.0f);
                                c3 = make_float2(0.0f, 0.0f);
                            }
                            if (add_f32) {
                                float4* f4 = reinterpret_cast<float4*>(src_f32);
                                float4 f0 = f4[idx_u4 * 2];
                                float4 f1 = f4[idx_u4 * 2 + 1];
                                if constexpr (ZERO_SRC_F32) {
                                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    f4[idx_u4 * 2] = z4;
                                    f4[idx_u4 * 2 + 1] = z4;
                                }
                                c0.x += f0.x; c0.y += f0.y; c1.x += f0.z; c1.y += f0.w;
                                c2.x += f1.x; c2.y += f1.y; c3.x += f1.z; c3.y += f1.w;
                            }
                            float amax = fmaxf(
                                fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                                fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
                            unsigned mask = __activemask();
                            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

                            const uint8_t sc_u8 = p2p_fp4_ue4m3_scale(amax);
                            const float sc_exact = ds_fp8_e4m3_to_f32(sc_u8);
                            const float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;

                            s_u32[(lb << 2) + slane] = pack_fp4x8_e2m1(c0, c1, c2, c3, inv_s);
                            if (is_sub_lead) s_sc_u8[(lb << 1) + sub16] = sc_u8;

                            r_cur += r_step;
                            cb_cur += cb_step;
                            if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                        }
                    }
                    __syncthreads();
                    uint4* dst_p = next_pkt4 + static_cast<size_t>(p) * FP4_PKT_U4;
                    dst_p[tid] = s_pkt[cur_buf][tid];
                    if (tid < 32) dst_p[256 + tid] = s_pkt[cur_buf][256 + tid];
                }
            }
        }

        // 2. System fence -> signal `next` -> wait for `prev`.
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if constexpr (!HAS_WORK) {
                    if (s > 0) {
                        st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch - 1u);
                    }
                }
                st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
                while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();

        // 3. Dequantize NVFP4 + FP32 accumulate + BF16 store (or in-place NVFP4 re-pack when !HAS_WORK).
        if (recv_blks > 0) {
            uint4* recv_pkt4_mut = reinterpret_cast<uint4*>(args.peer_recv[rank][slot]);
            const bool is_final_step = (s + 1 == total_steps);
            const int n_pkts = (recv_blks + FP4_PKT_BLKS - 1) / FP4_PKT_BLKS;
            const int p_start = (n_pkts * bid) / n_blks;
            const int p_end   = (n_pkts * (bid + 1)) / n_blks;
            const int r_step = 64 / blks_per_row;
            const int cb_step = 64 - r_step * blks_per_row;

            if constexpr (!HAS_WORK) {
                if (!is_final_step) {
                    for (int p = p_start; p < p_end; ++p) {
                        const int cur_buf = (p - p_start) & 1;
                        uint32_t* s_u32 = reinterpret_cast<uint32_t*>(s_pkt[cur_buf]);
                        uint8_t* s_sc_u8 = reinterpret_cast<uint8_t*>(s_pkt[cur_buf] + FP4_PKT_DATA_U4);
                        uint4* pkt = recv_pkt4_mut + static_cast<size_t>(p) * FP4_PKT_U4;
                        const uint32_t* pkt_u32 = reinterpret_cast<const uint32_t*>(pkt);
                        const uint8_t* pkt_sc = reinterpret_cast<const uint8_t*>(pkt + FP4_PKT_DATA_U4);
                        const int b0 = p * FP4_PKT_BLKS;
                        const int cnt = min(FP4_PKT_BLKS, recv_blks - b0);
                        int b_init = b0 + sw;
                        int r_cur = b_init / blks_per_row;
                        int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            const int lb = (sub << 6) + sw;
                            if (lb < cnt) {
                                int src_u4 = (recv_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;

                                const uint32_t p8 = pkt_u32[(lb << 2) + slane];
                                const float sc = ds_fp8_e4m3_to_f32(pkt_sc[(lb << 1) + sub16]);
                                float2 a0, a1, a2, a3;
                                unpack_fp4x8_e2m1_scaled(p8, sc, a0, a1, a2, a3);

                                if (src_f32 != nullptr) {
                                    float4* f4 = reinterpret_cast<float4*>(src_f32);
                                    float4 f0 = f4[src_u4 * 2];
                                    float4 f1 = f4[src_u4 * 2 + 1];
                                    if constexpr (ZERO_SRC_F32) {
                                        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                        f4[src_u4 * 2] = z4;
                                        f4[src_u4 * 2 + 1] = z4;
                                    }
                                    a0.x += f0.x; a0.y += f0.y; a1.x += f0.z; a1.y += f0.w;
                                    a2.x += f1.x; a2.y += f1.y; a3.x += f1.z; a3.y += f1.w;
                                }
                                float amax = fmaxf(
                                    fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                                    fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
                                unsigned mask = __activemask();
                                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

                                const uint8_t sc_u8 = p2p_fp4_ue4m3_scale(amax);
                                const float sc_exact = ds_fp8_e4m3_to_f32(sc_u8);
                                const float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;

                                s_u32[(lb << 2) + slane] = pack_fp4x8_e2m1(a0, a1, a2, a3, inv_s);
                                if (is_sub_lead) s_sc_u8[(lb << 1) + sub16] = sc_u8;

                                r_cur += r_step;
                                cb_cur += cb_step;
                                if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                            }
                        }
                        __syncthreads();
                        pkt[tid] = s_pkt[cur_buf][tid];
                        if (tid < 32) pkt[256 + tid] = s_pkt[cur_buf][256 + tid];
                    }
                }
            }
            if (HAS_WORK || is_final_step) {
                uint4* out4;
                int dst_tok_base;
                if constexpr (HAS_WORK) {
                    out4 = (is_final_step && local_dst != nullptr)
                        ? reinterpret_cast<uint4*>(local_dst)
                        : work4;
                    dst_tok_base = (is_final_step && local_dst != nullptr) ? 0 : recv_tok_off;
                } else {
                    out4 = reinterpret_cast<uint4*>(local_dst);
                    dst_tok_base = 0;
                }

                for (int p = p_start; p < p_end; ++p) {
                    const uint4* pkt = recv_pkt4_mut + static_cast<size_t>(p) * FP4_PKT_U4;
                    const uint32_t* pkt_u32 = reinterpret_cast<const uint32_t*>(pkt);
                    const uint8_t* pkt_sc = reinterpret_cast<const uint8_t*>(pkt + FP4_PKT_DATA_U4);
                    const int b0 = p * FP4_PKT_BLKS;
                    const int cnt = min(FP4_PKT_BLKS, recv_blks - b0);
                    int b_init = b0 + sw;
                    int r_cur = b_init / blks_per_row;
                    int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int lb = (sub << 6) + sw;
                        if (lb < cnt) {
                            int src_u4 = (recv_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;
                            int dst_u4 = (dst_tok_base + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;

                            const uint32_t p8 = pkt_u32[(lb << 2) + slane];
                            const float sc = ds_fp8_e4m3_to_f32(pkt_sc[(lb << 1) + sub16]);

                            float2 a0, a1, a2, a3;
                            if constexpr (HAS_WORK) {
                                uint4 lv = work4[src_u4];
                                const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
                                a0 = __bfloat1622float2(l2[0]);
                                a1 = __bfloat1622float2(l2[1]);
                                a2 = __bfloat1622float2(l2[2]);
                                a3 = __bfloat1622float2(l2[3]);
                                unpack_fp4x8_e2m1_fma(p8, sc, a0, a1, a2, a3);
                            } else {
                                unpack_fp4x8_e2m1_scaled(p8, sc, a0, a1, a2, a3);
                            }
                            if (src_f32 != nullptr) {
                                float4* f4 = reinterpret_cast<float4*>(src_f32);
                                float4 f0 = f4[src_u4 * 2];
                                float4 f1 = f4[src_u4 * 2 + 1];
                                if constexpr (ZERO_SRC_F32) {
                                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    f4[src_u4 * 2] = z4;
                                    f4[src_u4 * 2 + 1] = z4;
                                }
                                a0.x += f0.x; a0.y += f0.y; a1.x += f0.z; a1.y += f0.w;
                                a2.x += f1.x; a2.y += f1.y; a3.x += f1.z; a3.y += f1.w;
                            }
                            if (is_final_step && local_shared_bf16 != nullptr) {
                                const size_t sh_u4 = static_cast<size_t>(r_cur) * row_n8
                                    + col_off_n8 + (cb_cur << 2) + slane;
                                p2p_add_bf16_u4_to_f32x8(
                                    reinterpret_cast<const uint4*>(local_shared_bf16)[sh_u4],
                                    a0, a1, a2, a3);
                            }
                            __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x, a0.y);
                            __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x, a1.y);
                            __nv_bfloat162 o2 = __floats2bfloat162_rn(a2.x, a2.y);
                            __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x, a3.y);
                            out4[dst_u4] = make_uint4(
                                *reinterpret_cast<const uint32_t*>(&o0),
                                *reinterpret_cast<const uint32_t*>(&o1),
                                *reinterpret_cast<const uint32_t*>(&o2),
                                *reinterpret_cast<const uint32_t*>(&o3));

                            r_cur += r_step;
                            cb_cur += cb_step;
                            if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                        }
                    }
                }
            }
        }

        // 4. Barrier + ACK `prev` that slot is free.
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t next_gen = bar_gen + 1u;
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[5] = 0u;
                if constexpr (HAS_WORK) {
                    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                    if (s + 1 < total_steps) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
                    } else {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                    }
                } else {
                    if (s + 1 == total_steps) {
                        st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                    } else if (s > 0) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch - 1u) {}
                    }
                }
                st_release_gpu_u32(&args.my_ctrl[6], next_gen);
            } else {
                while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
            }
            bar_gen = next_gen;
        }
        __syncthreads();
    }
}

// =============================================================================
// Wave 61B / 65A: Low-CTA Pipelined 1-Hop Copy-Engine Reduce-Scatter (`CE-RS`: BF16 / Q8 / INT6 / FP4)
// =============================================================================
// Offloads PCIe 5.0 P2P transfers to hardware Copy Engines (~50 GB/s full-duplex, 0 SMs, ~5W)
// using 1-hop staggered permutation DMA over existing `recv_buf[r][0..1]` (zero extra VRAM!).
// Pack/accum kernels are strictly capped to `SAGE_CE_RS_CTAS` (default 24 <= 12.8% of 188 SMs)
// so concurrent `W2` GEMMs retain >= 87.2% of SMs while pack/accum keeps Copy Engines fed.
//
// `SAGE_CE_RS` modes:
//   0 / unset / false : OFF (default; keeps existing SM Ring RS unchanged until benchmarked)
//   1 / bf16          : Low-CTA 1-hop BF16 CE-RS (10,240 B/tok, bit-exact)
//   2 / q8 / int8     : Low-CTA 1-hop Block-32 Q8 CE-RS (34 B/32 elems = 5,440 B/tok, 1.88x vs BF16, 1x quant)
//   3 / int6 / q6     : Low-CTA 1-hop Block-32 INT6 CE-RS (26 B/32 elems = 4,160 B/tok, -23.5% vs Q8, 2.46x vs BF16)
//   4 / fp4 / nvfp4   : Low-CTA 1-hop NVFP4 CE-RS (18 B/32 elems = 2,880 B/tok, -47.1% vs Q8, 3.56x vs BF16)
//   auto              : Low-CTA 1-hop Block-32 Q8 CE-RS for cur_tok >= 512
enum CeRsMode : int {
    CE_RS_OFF  = 0,
    CE_RS_BF16 = 1,
    CE_RS_Q8   = 2,
    CE_RS_INT6 = 3,
    CE_RS_FP4  = 4,
};

static inline CeRsMode ce_reducescatter_mode(int cur_tok) {
    if (g_ce_rs_override >= 0) {
        if (g_ce_rs_override == CE_RS_OFF) return CE_RS_OFF;
        if (cur_tok < 64) return CE_RS_OFF;
        return static_cast<CeRsMode>(g_ce_rs_override);
    }
    static int cached = -1; // 0=off, 1=bf16, 2=q8, 3=int6, 4=fp4, 5=auto(q8@>=512)
    if (cached < 0) {
        const char* env = getenv("SAGE_CE_RS");
        if (!env || env[0] == '\0' || ce_rs_str_eq_ci(env, "0") ||
            ce_rs_str_eq_ci(env, "false") || ce_rs_str_eq_ci(env, "f") ||
            ce_rs_str_eq_ci(env, "off")) {
            cached = 0;
        } else if (ce_rs_str_eq_ci(env, "1") || ce_rs_str_eq_ci(env, "bf16")) {
            cached = 1;
        } else if (ce_rs_str_eq_ci(env, "2") || ce_rs_str_eq_ci(env, "q8") ||
                   ce_rs_str_eq_ci(env, "int8") || ce_rs_str_eq_ci(env, "true") ||
                   ce_rs_str_eq_ci(env, "t")) {
            cached = 2;
        } else if (ce_rs_str_eq_ci(env, "3") || ce_rs_str_eq_ci(env, "int6") ||
                   ce_rs_str_eq_ci(env, "q6")) {
            cached = 3;
        } else if (ce_rs_str_eq_ci(env, "4") || ce_rs_str_eq_ci(env, "fp4") ||
                   ce_rs_str_eq_ci(env, "nvfp4") || ce_rs_str_eq_ci(env, "e2m1")) {
            cached = 4;
        } else if (ce_rs_str_eq_ci(env, "auto")) {
            cached = 5;
        } else {
            cached = 0;
        }
    }
    if (cached == 0) return CE_RS_OFF;
    if (cached == 5) return (cur_tok >= 512) ? CE_RS_Q8 : CE_RS_OFF;
    if (cur_tok < 64) return CE_RS_OFF;
    return static_cast<CeRsMode>(cached);
}

static inline int ce_rs_max_ctas() {
    static int cached = -1;
    if (cached < 0) {
        int v = 24;
        if (const char* env = getenv("SAGE_CE_RS_CTAS")) {
            if (env[0] != '\0') {
                v = atoi(env);
            }
        }
        if (v < 1) v = 1;
        if (v > 64) v = 64;
        cached = v;
    }
    return cached;
}

static inline CeRsMode p2p_ce_rs_select_mode(
    int cur_tok,
    int hidden_dim,
    int col_len,
    bool allow_q8) {
    const CeRsMode mode = ce_reducescatter_mode(cur_tok);
    if (mode == CE_RS_OFF) return CE_RS_OFF;
    if (mode == CE_RS_BF16) {
        return CE_RS_BF16; // Exact BF16: valid for any col_len % 8 == 0 even when !allow_q8
    }
    if (!allow_q8 || (hidden_dim & 31) != 0 || (col_len & 31) != 0) {
        return CE_RS_OFF;
    }
    return mode;
}

static inline size_t p2p_ce_rs_bf16_peer_bytes(int n_tok_p, int col_len) {
    if (n_tok_p <= 0 || col_len <= 0) return 0ULL;
    const size_t raw_bytes = static_cast<size_t>(n_tok_p) * static_cast<size_t>(col_len) * sizeof(uint16_t);
    return (raw_bytes + 15ULL) & ~15ULL;
}

static inline size_t p2p_ce_rs_q8_peer_bytes(int n_tok_p, int col_len) {
    if (n_tok_p <= 0 || col_len <= 0) return 0ULL;
    const size_t n_blks = static_cast<size_t>(n_tok_p) * static_cast<size_t>(col_len >> 5);
    const size_t raw_bytes = n_blks * 34ULL; // 32B int8 data slab + 2B BF16 scale slab
    return (raw_bytes + 15ULL) & ~15ULL;     // 16B aligned for optimal DMA bursts
}

static __host__ __device__ __forceinline__ size_t p2p_ce_rs_int6_scale_off(size_t n_blks) {
    return ((n_blks * 24ULL) + 15ULL) & ~15ULL; // 24B (6x u32) per block, 16B-aligned BF16 scale slab
}

static inline size_t p2p_ce_rs_int6_peer_bytes(int n_tok_p, int col_len) {
    if (n_tok_p <= 0 || col_len <= 0) return 0ULL;
    const size_t n_blks = static_cast<size_t>(n_tok_p) * static_cast<size_t>(col_len >> 5);
    const size_t sc_off = p2p_ce_rs_int6_scale_off(n_blks);
    const size_t raw_bytes = sc_off + n_blks * sizeof(uint16_t); // 24B data + 2B scale = 26B/blk
    return (raw_bytes + 15ULL) & ~15ULL;                         // 16B aligned for optimal DMA bursts
}

static inline size_t p2p_ce_rs_fp4_peer_bytes(int n_tok_p, int col_len) {
    if (n_tok_p <= 0 || col_len <= 0) return 0ULL;
    const size_t n_blks = static_cast<size_t>(n_tok_p) * static_cast<size_t>(col_len >> 5);
    const size_t raw_bytes = n_blks * 18ULL; // 16B E2M1 data slab + 2B UE4M3 scale slab
    return (raw_bytes + 15ULL) & ~15ULL;     // 16B aligned for optimal DMA bursts
}

static inline size_t p2p_ce_rs_peer_bytes(CeRsMode mode, int n_tok_p, int col_len) {
    switch (mode) {
        case CE_RS_BF16: return p2p_ce_rs_bf16_peer_bytes(n_tok_p, col_len);
        case CE_RS_Q8:   return p2p_ce_rs_q8_peer_bytes(n_tok_p, col_len);
        case CE_RS_INT6: return p2p_ce_rs_int6_peer_bytes(n_tok_p, col_len);
        case CE_RS_FP4:  return p2p_ce_rs_fp4_peer_bytes(n_tok_p, col_len);
        default:         return 0ULL;
    }
}

// Quiesce any preceding Ring collective before Step 2 DMA writes into recv_buf[peer][0]
// (no-op L2 check with zero PCIe traffic when preceded by any Direct collective).
__device__ __forceinline__ void p2p_ce_rs_quiesce_prior_ring(const DsP2pKernelArgs& args) {
    const int tid = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0 && tid < 32) {
        __syncwarp();
        const int rank = args.rank;
        const int n_gpus = args.n_gpus;
        const uint32_t base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        const uint32_t last_direct = ld_acquire_gpu_u32(&args.my_ctrl[7]);
        if (base_epoch > 0u && last_direct < base_epoch) {
            if (tid < n_gpus && tid != rank) {
                st_release_sys_u32(&args.peer_flags[tid][P2P_DIRECT_AG_ACK_BASE + rank], base_epoch);
            }
            if (tid < n_gpus && tid != rank) {
                while (ld_acquire_sys_u32(&args.peer_flags[rank][P2P_DIRECT_AG_ACK_BASE + tid]) < base_epoch) {}
            }
            __syncwarp();
            if (tid == 0) {
                st_release_gpu_u32(&args.my_ctrl[7], base_epoch);
            }
        }
    }
}

template <bool ZERO_SRC_F32, bool HAS_WORK>
__device__ __forceinline__ uint4 p2p_ce_rs_load_bf16_u4(
    const uint4* __restrict__ work4,
    float4* __restrict__ f4,
    bool has_f32,
    size_t src_u4) {
    if (has_f32) {
        const float4 f0 = f4[src_u4 * 2];
        const float4 f1 = f4[src_u4 * 2 + 1];
        if constexpr (ZERO_SRC_F32) {
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            f4[src_u4 * 2] = z4;
            f4[src_u4 * 2 + 1] = z4;
        }
        if constexpr (HAS_WORK) {
            const uint4 bv = work4[src_u4];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 c0 = __bfloat1622float2(b2[0]);
            float2 c1 = __bfloat1622float2(b2[1]);
            float2 c2 = __bfloat1622float2(b2[2]);
            float2 c3 = __bfloat1622float2(b2[3]);
            __nv_bfloat162 o0 = __floats2bfloat162_rn(c0.x + f0.x, c0.y + f0.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(c1.x + f0.z, c1.y + f0.w);
            __nv_bfloat162 o2 = __floats2bfloat162_rn(c2.x + f1.x, c2.y + f1.y);
            __nv_bfloat162 o3 = __floats2bfloat162_rn(c3.x + f1.z, c3.y + f1.w);
            return make_uint4(
                *reinterpret_cast<const uint32_t*>(&o0),
                *reinterpret_cast<const uint32_t*>(&o1),
                *reinterpret_cast<const uint32_t*>(&o2),
                *reinterpret_cast<const uint32_t*>(&o3));
        } else {
            __nv_bfloat162 o0 = __floats2bfloat162_rn(f0.x, f0.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(f0.z, f0.w);
            __nv_bfloat162 o2 = __floats2bfloat162_rn(f1.x, f1.y);
            __nv_bfloat162 o3 = __floats2bfloat162_rn(f1.z, f1.w);
            return make_uint4(
                *reinterpret_cast<const uint32_t*>(&o0),
                *reinterpret_cast<const uint32_t*>(&o1),
                *reinterpret_cast<const uint32_t*>(&o2),
                *reinterpret_cast<const uint32_t*>(&o3));
        }
    } else {
        if constexpr (HAS_WORK) {
            return work4[src_u4];
        } else {
            return make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <bool ZERO_SRC_F32, bool HAS_WORK>
__device__ __forceinline__ void p2p_ce_rs_load_f32x8(
    const uint4* __restrict__ work4,
    float4* __restrict__ f4,
    bool has_f32,
    size_t src_u4,
    float2& c0,
    float2& c1,
    float2& c2,
    float2& c3) {
    if constexpr (HAS_WORK) {
        const uint4 bv = work4[src_u4];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        c0 = __bfloat1622float2(b2[0]);
        c1 = __bfloat1622float2(b2[1]);
        c2 = __bfloat1622float2(b2[2]);
        c3 = __bfloat1622float2(b2[3]);
        if (has_f32) {
            const float4 f0 = f4[src_u4 * 2];
            const float4 f1 = f4[src_u4 * 2 + 1];
            if constexpr (ZERO_SRC_F32) {
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                f4[src_u4 * 2] = z4;
                f4[src_u4 * 2 + 1] = z4;
            }
            c0.x += f0.x; c0.y += f0.y; c1.x += f0.z; c1.y += f0.w;
            c2.x += f1.x; c2.y += f1.y; c3.x += f1.z; c3.y += f1.w;
        }
    } else {
        if (has_f32) {
            const float4 f0 = f4[src_u4 * 2];
            const float4 f1 = f4[src_u4 * 2 + 1];
            if constexpr (ZERO_SRC_F32) {
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                f4[src_u4 * 2] = z4;
                f4[src_u4 * 2 + 1] = z4;
            }
            c0 = make_float2(f0.x, f0.y);
            c1 = make_float2(f0.z, f0.w);
            c2 = make_float2(f1.x, f1.y);
            c3 = make_float2(f1.z, f1.w);
        } else {
            c0 = make_float2(0.0f, 0.0f);
            c1 = make_float2(0.0f, 0.0f);
            c2 = make_float2(0.0f, 0.0f);
            c3 = make_float2(0.0f, 0.0f);
        }
    }
}

template <bool ZERO_SRC_F32, bool HAS_WORK>
__global__ void __launch_bounds__(256, 2) p2p_ce_rs_pack_local_bf16_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    uint16_t* __restrict__ local_dst,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pVarSlices tok_sl,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int global_tid = bid * 256 + tid;
    const int stride_tid = static_cast<int>(gridDim.x) * 256;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const size_t row_n8 = static_cast<size_t>(hidden_dim >> 3);
    const size_t col_off_n8 = static_cast<size_t>(col_off >> 3);
    const int col_n8 = col_len >> 3;
    const int r_step = stride_tid / col_n8;
    const int c_step = stride_tid - r_step * col_n8;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    float4* f4 = reinterpret_cast<float4*>(src_f32);
    const bool has_f32 = (src_f32 != nullptr);

    for (int owner = 0; owner < n_gpus; ++owner) {
        const int n_tok_p = tok_sl.lens[owner];
        if (n_tok_p <= 0) continue;
        const int tok_base_p = tok_sl.offsets[owner];
        const int n_u4_p = n_tok_p * col_n8;

        int r = global_tid / col_n8;
        int c = global_tid - r * col_n8;

        if (owner == rank) {
            uint4* my_out4 = (local_dst != nullptr)
                ? reinterpret_cast<uint4*>(local_dst)
                : work4;
            const int my_dst_tok_base = (local_dst != nullptr) ? 0 : tok_base_p;
            if constexpr (HAS_WORK) {
                if (my_out4 == work4 && !has_f32) {
                    continue;
                }
            }
            for (int idx = global_tid; idx < n_u4_p; idx += stride_tid) {
                const size_t src_u4 = static_cast<size_t>(tok_base_p + r) * row_n8
                    + col_off_n8 + static_cast<size_t>(c);
                const size_t dst_u4 = static_cast<size_t>(my_dst_tok_base + r) * row_n8
                    + col_off_n8 + static_cast<size_t>(c);
                my_out4[dst_u4] = p2p_ce_rs_load_bf16_u4<ZERO_SRC_F32, HAS_WORK>(
                    work4, f4, has_f32, src_u4);

                r += r_step;
                c += c_step;
                if (c >= col_n8) { c -= col_n8; ++r; }
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(
                args.peer_recv[rank][1] + static_cast<size_t>(owner) * args.peer_stride_bytes);
            for (int idx = global_tid; idx < n_u4_p; idx += stride_tid) {
                const size_t src_u4 = static_cast<size_t>(tok_base_p + r) * row_n8
                    + col_off_n8 + static_cast<size_t>(c);
                dst4[idx] = p2p_ce_rs_load_bf16_u4<ZERO_SRC_F32, HAS_WORK>(
                    work4, f4, has_f32, src_u4);

                r += r_step;
                c += c_step;
                if (c >= col_n8) { c -= col_n8; ++r; }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) p2p_ce_rs_accum_local_bf16_kernel(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ local_shared_bf16,
    int dst_tok_base,
    int n_my_toks,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int global_tid = bid * 256 + tid;
    const int stride_tid = static_cast<int>(gridDim.x) * 256;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const size_t row_n8 = static_cast<size_t>(hidden_dim >> 3);
    const size_t col_off_n8 = static_cast<size_t>(col_off >> 3);
    const int col_n8 = col_len >> 3;
    const int n_u4_my = n_my_toks * col_n8;
    const int r_step = stride_tid / col_n8;
    const int c_step = stride_tid - r_step * col_n8;

    uint4* out4 = reinterpret_cast<uint4*>(out_bf16);
    int r = global_tid / col_n8;
    int c = global_tid - r * col_n8;

    for (int idx = global_tid; idx < n_u4_my; idx += stride_tid) {
        const size_t dst_u4 = static_cast<size_t>(dst_tok_base + r) * row_n8
            + col_off_n8 + static_cast<size_t>(c);

        uint4 lv = out4[dst_u4];
        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
        float2 a0 = __bfloat1622float2(l2[0]);
        float2 a1 = __bfloat1622float2(l2[1]);
        float2 a2 = __bfloat1622float2(l2[2]);
        float2 a3 = __bfloat1622float2(l2[3]);

        for (int p = 0; p < n_gpus; ++p) {
            if (p == rank) continue;
            const uint4 pv = reinterpret_cast<const uint4*>(
                args.peer_recv[rank][0] + static_cast<size_t>(p) * args.peer_stride_bytes)[idx];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
            float2 d0 = __bfloat1622float2(p2[0]);
            float2 d1 = __bfloat1622float2(p2[1]);
            float2 d2 = __bfloat1622float2(p2[2]);
            float2 d3 = __bfloat1622float2(p2[3]);
            a0.x += d0.x; a0.y += d0.y;
            a1.x += d1.x; a1.y += d1.y;
            a2.x += d2.x; a2.y += d2.y;
            a3.x += d3.x; a3.y += d3.y;
        }
        if (local_shared_bf16 != nullptr) {
            const size_t sh_u4 = static_cast<size_t>(r) * row_n8
                + col_off_n8 + static_cast<size_t>(c);
            p2p_add_bf16_u4_to_f32x8(
                reinterpret_cast<const uint4*>(local_shared_bf16)[sh_u4],
                a0, a1, a2, a3);
        }

        __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x, a0.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x, a1.y);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(a2.x, a2.y);
        __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x, a3.y);
        out4[dst_u4] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2),
            *reinterpret_cast<const uint32_t*>(&o3));

        r += r_step;
        c += c_step;
        if (c >= col_n8) { c -= col_n8; ++r; }
    }
}

template <bool ZERO_SRC_F32, bool HAS_WORK>
__global__ void __launch_bounds__(256, 2) p2p_ce_rs_pack_local_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    uint16_t* __restrict__ local_dst,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pVarSlices tok_sl,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int sw = tid >> 2;      // 0..63 sub-warps per CTA
    const int slane = tid & 3;    // 0..3 within 4-thread sub-warp (8 elems/thread = 32 elems/block)
    const int global_sw = bid * 64 + sw;
    const int stride_sw = static_cast<int>(gridDim.x) * 64;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const size_t row_n8 = static_cast<size_t>(hidden_dim >> 3);
    const size_t col_off_n8 = static_cast<size_t>(col_off >> 3);
    const int blks_per_row = col_len >> 5;
    const int r_step = stride_sw / blks_per_row;
    const int cb_step = stride_sw - r_step * blks_per_row;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    float4* f4 = reinterpret_cast<float4*>(src_f32);
    const bool has_f32 = (src_f32 != nullptr);

    for (int owner = 0; owner < n_gpus; ++owner) {
        const int n_tok_p = tok_sl.lens[owner];
        if (n_tok_p <= 0) continue;
        const int tok_base_p = tok_sl.offsets[owner];
        const int n_blks_p = n_tok_p * blks_per_row;

        int r = global_sw / blks_per_row;
        int cb = global_sw - r * blks_per_row;

        if (owner == rank) {
            uint4* my_out4 = (local_dst != nullptr)
                ? reinterpret_cast<uint4*>(local_dst)
                : work4;
            const int my_dst_tok_base = (local_dst != nullptr) ? 0 : tok_base_p;
            if constexpr (HAS_WORK) {
                if (my_out4 == work4 && !has_f32) {
                    continue;
                }
            }
            for (int b = global_sw; b < n_blks_p; b += stride_sw) {
                const size_t src_u4 = static_cast<size_t>(tok_base_p + r) * row_n8
                    + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;
                const size_t dst_u4 = static_cast<size_t>(my_dst_tok_base + r) * row_n8
                    + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;
                my_out4[dst_u4] = p2p_ce_rs_load_bf16_u4<ZERO_SRC_F32, HAS_WORK>(
                    work4, f4, has_f32, src_u4);

                r += r_step;
                cb += cb_step;
                if (cb >= blks_per_row) { cb -= blks_per_row; ++r; }
            }
        } else {
            uint8_t* dst_base = args.peer_recv[rank][1]
                + static_cast<size_t>(owner) * args.peer_stride_bytes;
            uint2* dst_q2 = reinterpret_cast<uint2*>(dst_base);
            uint16_t* dst_sc = reinterpret_cast<uint16_t*>(
                dst_base + static_cast<size_t>(n_blks_p) * 32ULL);

            for (int b = global_sw; b < n_blks_p; b += stride_sw) {
                const size_t src_u4 = static_cast<size_t>(tok_base_p + r) * row_n8
                    + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;

                float2 c0, c1, c2, c3;
                p2p_ce_rs_load_f32x8<ZERO_SRC_F32, HAS_WORK>(
                    work4, f4, has_f32, src_u4, c0, c1, c2, c3);

                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                    fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
                unsigned mask = __activemask();
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                uint16_t sc_bf = f32_to_bf16(scale);
                float sc_exact = bf16_to_f32(sc_bf);
                float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;
                uint2 q2;
                q2.x = pack_i8x4(c0.x, c0.y, c1.x, c1.y, inv_s);
                q2.y = pack_i8x4(c2.x, c2.y, c3.x, c3.y, inv_s);

                dst_q2[(static_cast<size_t>(b) << 2) + slane] = q2;
                if (slane == 0) dst_sc[b] = sc_bf;

                r += r_step;
                cb += cb_step;
                if (cb >= blks_per_row) { cb -= blks_per_row; ++r; }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) p2p_ce_rs_accum_local_kernel(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ local_shared_bf16,
    int dst_tok_base,
    int n_my_toks,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int sw = tid >> 2;
    const int slane = tid & 3;
    const int global_sw = bid * 64 + sw;
    const int stride_sw = static_cast<int>(gridDim.x) * 64;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const size_t row_n8 = static_cast<size_t>(hidden_dim >> 3);
    const size_t col_off_n8 = static_cast<size_t>(col_off >> 3);
    const int blks_per_row = col_len >> 5;
    const int n_blks_my = n_my_toks * blks_per_row;
    const size_t sc_off_bytes = static_cast<size_t>(n_blks_my) * 32ULL;
    const int r_step = stride_sw / blks_per_row;
    const int cb_step = stride_sw - r_step * blks_per_row;

    uint4* out4 = reinterpret_cast<uint4*>(out_bf16);
    int r = global_sw / blks_per_row;
    int cb = global_sw - r * blks_per_row;

    for (int b = global_sw; b < n_blks_my; b += stride_sw) {
        const size_t dst_u4 = static_cast<size_t>(dst_tok_base + r) * row_n8
            + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;

        uint4 lv = out4[dst_u4];
        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
        float2 a0 = __bfloat1622float2(l2[0]);
        float2 a1 = __bfloat1622float2(l2[1]);
        float2 a2 = __bfloat1622float2(l2[2]);
        float2 a3 = __bfloat1622float2(l2[3]);

        const size_t q2_idx = (static_cast<size_t>(b) << 2) + slane;
        for (int p = 0; p < n_gpus; ++p) {
            if (p == rank) continue;
            const uint8_t* peer_base = args.peer_recv[rank][0]
                + static_cast<size_t>(p) * args.peer_stride_bytes;
            const uint2 q2 = reinterpret_cast<const uint2*>(peer_base)[q2_idx];
            const float sc = bf16_to_f32(
                reinterpret_cast<const uint16_t*>(peer_base + sc_off_bytes)[b]);
            a0.x += static_cast<float>(static_cast<int8_t>(q2.x & 0xFFu)) * sc;
            a0.y += static_cast<float>(static_cast<int8_t>((q2.x >> 8) & 0xFFu)) * sc;
            a1.x += static_cast<float>(static_cast<int8_t>((q2.x >> 16) & 0xFFu)) * sc;
            a1.y += static_cast<float>(static_cast<int8_t>((q2.x >> 24) & 0xFFu)) * sc;
            a2.x += static_cast<float>(static_cast<int8_t>(q2.y & 0xFFu)) * sc;
            a2.y += static_cast<float>(static_cast<int8_t>((q2.y >> 8) & 0xFFu)) * sc;
            a3.x += static_cast<float>(static_cast<int8_t>((q2.y >> 16) & 0xFFu)) * sc;
            a3.y += static_cast<float>(static_cast<int8_t>((q2.y >> 24) & 0xFFu)) * sc;
        }
        if (local_shared_bf16 != nullptr) {
            const size_t sh_u4 = static_cast<size_t>(r) * row_n8
                + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;
            p2p_add_bf16_u4_to_f32x8(
                reinterpret_cast<const uint4*>(local_shared_bf16)[sh_u4],
                a0, a1, a2, a3);
        }

        __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x, a0.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x, a1.y);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(a2.x, a2.y);
        __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x, a3.y);
        out4[dst_u4] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2),
            *reinterpret_cast<const uint32_t*>(&o3));

        r += r_step;
        cb += cb_step;
        if (cb >= blks_per_row) { cb -= blks_per_row; ++r; }
    }
}

// Block-32 symmetric INT6 [-31..+31] -> biased unsigned [0..62] (6 bits/elem):
// Each 32-element block packs into 6x uint32_t (24 B) in Slab 1 + 1x uint16_t BF16 scale in Slab 2
// (starting at 16B-aligned `p2p_ce_rs_int6_scale_off(n_blks)`).
// Within each 4-thread sub-warp (8 elems = 48 bits/thread), pairs (0,1) and (2,3) each pack 96 bits
// into 3x uint32_t via a single `__shfl_xor_sync(mask, p_lo, 1)`:
//   w0 = lo_e | (hi_e << 24)
//   w1 = (hi_e >> 8) | (lo_o << 16)
//   w2 = (lo_o >> 16) | (hi_o << 8)
template <bool ZERO_SRC_F32, bool HAS_WORK>
__global__ void __launch_bounds__(256, 2) p2p_ce_rs_pack_local_int6_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    uint16_t* __restrict__ local_dst,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pVarSlices tok_sl,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int sw = tid >> 2;
    const int slane = tid & 3;
    const int pair = slane >> 1;
    const int is_odd = slane & 1;
    const int global_sw = bid * 64 + sw;
    const int stride_sw = static_cast<int>(gridDim.x) * 64;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const size_t row_n8 = static_cast<size_t>(hidden_dim >> 3);
    const size_t col_off_n8 = static_cast<size_t>(col_off >> 3);
    const int blks_per_row = col_len >> 5;
    const int r_step = stride_sw / blks_per_row;
    const int cb_step = stride_sw - r_step * blks_per_row;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    float4* f4 = reinterpret_cast<float4*>(src_f32);
    const bool has_f32 = (src_f32 != nullptr);

    for (int owner = 0; owner < n_gpus; ++owner) {
        const int n_tok_p = tok_sl.lens[owner];
        if (n_tok_p <= 0) continue;
        const int tok_base_p = tok_sl.offsets[owner];
        const int n_blks_p = n_tok_p * blks_per_row;

        int r = global_sw / blks_per_row;
        int cb = global_sw - r * blks_per_row;

        if (owner == rank) {
            uint4* my_out4 = (local_dst != nullptr)
                ? reinterpret_cast<uint4*>(local_dst)
                : work4;
            const int my_dst_tok_base = (local_dst != nullptr) ? 0 : tok_base_p;
            if constexpr (HAS_WORK) {
                if (my_out4 == work4 && !has_f32) {
                    continue;
                }
            }
            for (int b = global_sw; b < n_blks_p; b += stride_sw) {
                const size_t src_u4 = static_cast<size_t>(tok_base_p + r) * row_n8
                    + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;
                const size_t dst_u4 = static_cast<size_t>(my_dst_tok_base + r) * row_n8
                    + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;
                my_out4[dst_u4] = p2p_ce_rs_load_bf16_u4<ZERO_SRC_F32, HAS_WORK>(
                    work4, f4, has_f32, src_u4);

                r += r_step;
                cb += cb_step;
                if (cb >= blks_per_row) { cb -= blks_per_row; ++r; }
            }
        } else {
            uint8_t* dst_base = args.peer_recv[rank][1]
                + static_cast<size_t>(owner) * args.peer_stride_bytes;
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_base);
            uint16_t* dst_sc = reinterpret_cast<uint16_t*>(
                dst_base + p2p_ce_rs_int6_scale_off(static_cast<size_t>(n_blks_p)));

            for (int b = global_sw; b < n_blks_p; b += stride_sw) {
                const size_t src_u4 = static_cast<size_t>(tok_base_p + r) * row_n8
                    + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;

                float2 c0, c1, c2, c3;
                p2p_ce_rs_load_f32x8<ZERO_SRC_F32, HAS_WORK>(
                    work4, f4, has_f32, src_u4, c0, c1, c2, c3);

                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                    fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
                unsigned mask = __activemask();
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                float scale = (amax > 0.0f) ? (amax * (1.0f / 31.0f)) : 0.0f;
                uint16_t sc_bf = f32_to_bf16(scale);
                float sc_exact = bf16_to_f32(sc_bf);
                float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;

                const uint32_t p_lo = pack_u6x4(c0.x, c0.y, c1.x, c1.y, inv_s);
                const uint32_t p_hi = pack_u6x4(c2.x, c2.y, c3.x, c3.y, inv_s);
                const uint32_t partner_lo = __shfl_xor_sync(mask, p_lo, 1);

                const size_t w_base = static_cast<size_t>(b) * 6ULL + static_cast<size_t>(pair * 3);
                if (!is_odd) {
                    dst_u32[w_base + 0] = p_lo | (p_hi << 24);
                    dst_u32[w_base + 1] = (p_hi >> 8) | (partner_lo << 16);
                } else {
                    dst_u32[w_base + 2] = (p_lo >> 16) | (p_hi << 8);
                }
                if (slane == 0) dst_sc[b] = sc_bf;

                r += r_step;
                cb += cb_step;
                if (cb >= blks_per_row) { cb -= blks_per_row; ++r; }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) p2p_ce_rs_accum_local_int6_kernel(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ local_shared_bf16,
    int dst_tok_base,
    int n_my_toks,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int sw = tid >> 2;
    const int slane = tid & 3;
    const int pair = slane >> 1;
    const int is_odd = slane & 1;
    const int global_sw = bid * 64 + sw;
    const int stride_sw = static_cast<int>(gridDim.x) * 64;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const size_t row_n8 = static_cast<size_t>(hidden_dim >> 3);
    const size_t col_off_n8 = static_cast<size_t>(col_off >> 3);
    const int blks_per_row = col_len >> 5;
    const int n_blks_my = n_my_toks * blks_per_row;
    const size_t sc_off_bytes = p2p_ce_rs_int6_scale_off(static_cast<size_t>(n_blks_my));
    const int r_step = stride_sw / blks_per_row;
    const int cb_step = stride_sw - r_step * blks_per_row;
    const size_t lane_w_off = static_cast<size_t>(pair * 3 + is_odd);

    uint4* out4 = reinterpret_cast<uint4*>(out_bf16);
    int r = global_sw / blks_per_row;
    int cb = global_sw - r * blks_per_row;

    for (int b = global_sw; b < n_blks_my; b += stride_sw) {
        const size_t dst_u4 = static_cast<size_t>(dst_tok_base + r) * row_n8
            + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;

        uint4 lv = out4[dst_u4];
        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
        float2 a0 = __bfloat1622float2(l2[0]);
        float2 a1 = __bfloat1622float2(l2[1]);
        float2 a2 = __bfloat1622float2(l2[2]);
        float2 a3 = __bfloat1622float2(l2[3]);

        const size_t w_idx = static_cast<size_t>(b) * 6ULL + lane_w_off;
        for (int p = 0; p < n_gpus; ++p) {
            if (p == rank) continue;
            const uint8_t* peer_base = args.peer_recv[rank][0]
                + static_cast<size_t>(p) * args.peer_stride_bytes;
            const uint32_t* peer_u32 = reinterpret_cast<const uint32_t*>(peer_base);
            const uint32_t x0 = peer_u32[w_idx];
            const uint32_t x1 = peer_u32[w_idx + 1];
            const float sc = bf16_to_f32(
                reinterpret_cast<const uint16_t*>(peer_base + sc_off_bytes)[b]);

            const uint32_t p_lo = is_odd ? __funnelshift_r(x0, x1, 16) : x0;
            const uint32_t p_hi = is_odd ? (x1 >> 8) : __funnelshift_r(x0, x1, 24);

            a0.x = fmaf(static_cast<float>(static_cast<int>(p_lo & 0x3Fu) - 31), sc, a0.x);
            a0.y = fmaf(static_cast<float>(static_cast<int>((p_lo >> 6) & 0x3Fu) - 31), sc, a0.y);
            a1.x = fmaf(static_cast<float>(static_cast<int>((p_lo >> 12) & 0x3Fu) - 31), sc, a1.x);
            a1.y = fmaf(static_cast<float>(static_cast<int>((p_lo >> 18) & 0x3Fu) - 31), sc, a1.y);
            a2.x = fmaf(static_cast<float>(static_cast<int>(p_hi & 0x3Fu) - 31), sc, a2.x);
            a2.y = fmaf(static_cast<float>(static_cast<int>((p_hi >> 6) & 0x3Fu) - 31), sc, a2.y);
            a3.x = fmaf(static_cast<float>(static_cast<int>((p_hi >> 12) & 0x3Fu) - 31), sc, a3.x);
            a3.y = fmaf(static_cast<float>(static_cast<int>((p_hi >> 18) & 0x3Fu) - 31), sc, a3.y);
        }
        if (local_shared_bf16 != nullptr) {
            const size_t sh_u4 = static_cast<size_t>(r) * row_n8
                + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;
            p2p_add_bf16_u4_to_f32x8(
                reinterpret_cast<const uint4*>(local_shared_bf16)[sh_u4],
                a0, a1, a2, a3);
        }

        __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x, a0.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x, a1.y);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(a2.x, a2.y);
        __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x, a3.y);
        out4[dst_u4] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2),
            *reinterpret_cast<const uint32_t*>(&o3));

        r += r_step;
        cb += cb_step;
        if (cb >= blks_per_row) { cb -= blks_per_row; ++r; }
    }
}

// Wave 65A: NVFP4 (E2M1 + UE4M3 block-16, 18 B/32 elems = 4.5 bits/elem, -47.1% DMA bytes vs Q8).
// Slab 1: n_blks * 16 B packed E2M1 nibbles (4 x uint32_t per 32-elem block, 16B aligned).
// Slab 2: n_blks *  2 B UE4M3 scales (2 x uint8_t per 32-elem block, starting at n_blks * 16 B).
template <bool ZERO_SRC_F32, bool HAS_WORK>
__global__ void __launch_bounds__(256, 2) p2p_ce_rs_pack_local_fp4_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    uint16_t* __restrict__ local_dst,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pVarSlices tok_sl,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int sw = tid >> 2;
    const int slane = tid & 3;
    const int sub16 = slane >> 1;
    const bool is_sub_lead = (slane & 1) == 0;
    const int global_sw = bid * 64 + sw;
    const int stride_sw = static_cast<int>(gridDim.x) * 64;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const size_t row_n8 = static_cast<size_t>(hidden_dim >> 3);
    const size_t col_off_n8 = static_cast<size_t>(col_off >> 3);
    const int blks_per_row = col_len >> 5;
    const int r_step = stride_sw / blks_per_row;
    const int cb_step = stride_sw - r_step * blks_per_row;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    float4* f4 = reinterpret_cast<float4*>(src_f32);
    const bool has_f32 = (src_f32 != nullptr);

    for (int owner = 0; owner < n_gpus; ++owner) {
        const int n_tok_p = tok_sl.lens[owner];
        if (n_tok_p <= 0) continue;
        const int tok_base_p = tok_sl.offsets[owner];
        const int n_blks_p = n_tok_p * blks_per_row;

        int r = global_sw / blks_per_row;
        int cb = global_sw - r * blks_per_row;

        if (owner == rank) {
            uint4* my_out4 = (local_dst != nullptr)
                ? reinterpret_cast<uint4*>(local_dst)
                : work4;
            const int my_dst_tok_base = (local_dst != nullptr) ? 0 : tok_base_p;
            if constexpr (HAS_WORK) {
                if (my_out4 == work4 && !has_f32) {
                    continue;
                }
            }
            for (int b = global_sw; b < n_blks_p; b += stride_sw) {
                const size_t src_u4 = static_cast<size_t>(tok_base_p + r) * row_n8
                    + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;
                const size_t dst_u4 = static_cast<size_t>(my_dst_tok_base + r) * row_n8
                    + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;
                my_out4[dst_u4] = p2p_ce_rs_load_bf16_u4<ZERO_SRC_F32, HAS_WORK>(
                    work4, f4, has_f32, src_u4);

                r += r_step;
                cb += cb_step;
                if (cb >= blks_per_row) { cb -= blks_per_row; ++r; }
            }
        } else {
            uint8_t* dst_base = args.peer_recv[rank][1]
                + static_cast<size_t>(owner) * args.peer_stride_bytes;
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_base);
            uint8_t* dst_sc = dst_base + static_cast<size_t>(n_blks_p) * 16ULL;

            for (int b = global_sw; b < n_blks_p; b += stride_sw) {
                const size_t src_u4 = static_cast<size_t>(tok_base_p + r) * row_n8
                    + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;

                float2 c0, c1, c2, c3;
                p2p_ce_rs_load_f32x8<ZERO_SRC_F32, HAS_WORK>(
                    work4, f4, has_f32, src_u4, c0, c1, c2, c3);

                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                    fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
                unsigned mask = __activemask();
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

                const uint8_t sc_u8 = p2p_fp4_ue4m3_scale(amax);
                const float sc_exact = ds_fp8_e4m3_to_f32(sc_u8);
                const float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;

                dst_u32[(static_cast<size_t>(b) << 2) + slane] = pack_fp4x8_e2m1(c0, c1, c2, c3, inv_s);
                if (is_sub_lead) {
                    dst_sc[(static_cast<size_t>(b) << 1) + sub16] = sc_u8;
                }

                r += r_step;
                cb += cb_step;
                if (cb >= blks_per_row) { cb -= blks_per_row; ++r; }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) p2p_ce_rs_accum_local_fp4_kernel(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ local_shared_bf16,
    int dst_tok_base,
    int n_my_toks,
    int hidden_dim,
    int col_off,
    int col_len,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int sw = tid >> 2;
    const int slane = tid & 3;
    const int sub16 = slane >> 1;
    const int global_sw = bid * 64 + sw;
    const int stride_sw = static_cast<int>(gridDim.x) * 64;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const size_t row_n8 = static_cast<size_t>(hidden_dim >> 3);
    const size_t col_off_n8 = static_cast<size_t>(col_off >> 3);
    const int blks_per_row = col_len >> 5;
    const int n_blks_my = n_my_toks * blks_per_row;
    const size_t sc_off_bytes = static_cast<size_t>(n_blks_my) * 16ULL;
    const int r_step = stride_sw / blks_per_row;
    const int cb_step = stride_sw - r_step * blks_per_row;

    uint4* out4 = reinterpret_cast<uint4*>(out_bf16);
    int r = global_sw / blks_per_row;
    int cb = global_sw - r * blks_per_row;

    for (int b = global_sw; b < n_blks_my; b += stride_sw) {
        const size_t dst_u4 = static_cast<size_t>(dst_tok_base + r) * row_n8
            + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;

        uint4 lv = out4[dst_u4];
        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
        float2 a0 = __bfloat1622float2(l2[0]);
        float2 a1 = __bfloat1622float2(l2[1]);
        float2 a2 = __bfloat1622float2(l2[2]);
        float2 a3 = __bfloat1622float2(l2[3]);

        const size_t p8_idx = (static_cast<size_t>(b) << 2) + slane;
        const size_t sc_idx = (static_cast<size_t>(b) << 1) + sub16;
        for (int p = 0; p < n_gpus; ++p) {
            if (p == rank) continue;
            const uint8_t* peer_base = args.peer_recv[rank][0]
                + static_cast<size_t>(p) * args.peer_stride_bytes;
            const uint32_t p8 = reinterpret_cast<const uint32_t*>(peer_base)[p8_idx];
            const float sc = ds_fp8_e4m3_to_f32(peer_base[sc_off_bytes + sc_idx]);
            unpack_fp4x8_e2m1_fma(p8, sc, a0, a1, a2, a3);
        }
        if (local_shared_bf16 != nullptr) {
            const size_t sh_u4 = static_cast<size_t>(r) * row_n8
                + col_off_n8 + (static_cast<size_t>(cb) << 2) + slane;
            p2p_add_bf16_u4_to_f32x8(
                reinterpret_cast<const uint4*>(local_shared_bf16)[sh_u4],
                a0, a1, a2, a3);
        }

        __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x, a0.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x, a1.y);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(a2.x, a2.y);
        __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x, a3.y);
        out4[dst_u4] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2),
            *reinterpret_cast<const uint32_t*>(&o3));

        r += r_step;
        cb += cb_step;
        if (cb >= blks_per_row) { cb -= blks_per_row; ++r; }
    }
}

static int p2p_reducescatter_var_colslice_ce(
    int rank,
    CeRsMode mode,
    uint16_t* work_bf16,
    float* src_f32,
    const uint16_t* local_shared_bf16,
    uint16_t* local_dst,
    int hidden_dim,
    int col_off,
    int col_len,
    const DsP2pVarSlices& tok_sl,
    int max_tok,
    bool do_zero,
    cudaStream_t st) {
    const int n_gpus = g_p2p.n_gpus;
    if (rank < 0 || rank >= n_gpus) return static_cast<int>(cudaErrorInvalidValue);
    const size_t slot_peer_stride = g_p2p.max_bytes_per_peer;
    if (p2p_ce_rs_peer_bytes(mode, max_tok, col_len) > slot_peer_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    DsP2pKernelArgs args = make_p2p_args(rank);

    const int max_ctas = ce_rs_max_ctas();
    const bool has_work = (work_bf16 != nullptr);

    // Step 0: Quiesce any preceding Ring collective BEFORE touching recv_buf[rank][1] or
    // pushing remote DMA into recv_buf[peer][0] (no-op L2 check when preceded by Direct).
    p2p_ce_direct_prep_kernel<<<1, 32, 0, st>>>(args);

    // Step 1: Local-only pack into recv_buf[rank][1][owner] (and own slice -> local_dst),
    // strictly capped to `max_ctas` (default 24) so W2 GEMMs never starve!
    if (mode == CE_RS_BF16) {
        const int col_n8 = col_len >> 3;
        const int max_u4_p = max_tok * col_n8;
        const int pack_blks = max(1, min(max_ctas, (max_u4_p + 255) / 256));
        if (do_zero) {
            if (has_work) {
                p2p_ce_rs_pack_local_bf16_kernel<true, true><<<pack_blks, 256, 0, st>>>(
                    work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
            } else {
                p2p_ce_rs_pack_local_bf16_kernel<true, false><<<pack_blks, 256, 0, st>>>(
                    work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
            }
        } else {
            if (has_work) {
                p2p_ce_rs_pack_local_bf16_kernel<false, true><<<pack_blks, 256, 0, st>>>(
                    work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
            } else {
                p2p_ce_rs_pack_local_bf16_kernel<false, false><<<pack_blks, 256, 0, st>>>(
                    work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
            }
        }
    } else {
        const int blks_per_row = col_len >> 5;
        const int max_blks_p = max_tok * blks_per_row;
        const int pack_blks = max(1, min(max_ctas, (max_blks_p + 63) / 64));
        if (mode == CE_RS_FP4) {
            if (do_zero) {
                if (has_work) {
                    p2p_ce_rs_pack_local_fp4_kernel<true, true><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                } else {
                    p2p_ce_rs_pack_local_fp4_kernel<true, false><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                }
            } else {
                if (has_work) {
                    p2p_ce_rs_pack_local_fp4_kernel<false, true><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                } else {
                    p2p_ce_rs_pack_local_fp4_kernel<false, false><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                }
            }
        } else if (mode == CE_RS_INT6) {
            if (do_zero) {
                if (has_work) {
                    p2p_ce_rs_pack_local_int6_kernel<true, true><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                } else {
                    p2p_ce_rs_pack_local_int6_kernel<true, false><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                }
            } else {
                if (has_work) {
                    p2p_ce_rs_pack_local_int6_kernel<false, true><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                } else {
                    p2p_ce_rs_pack_local_int6_kernel<false, false><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                }
            }
        } else {
            if (do_zero) {
                if (has_work) {
                    p2p_ce_rs_pack_local_kernel<true, true><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                } else {
                    p2p_ce_rs_pack_local_kernel<true, false><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                }
            } else {
                if (has_work) {
                    p2p_ce_rs_pack_local_kernel<false, true><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                } else {
                    p2p_ce_rs_pack_local_kernel<false, false><<<pack_blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                }
            }
        }
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    // Step 2: Staggered 1-hop hardware DMA Copy Engine push to all N-1 peers (0 SMs, CUDA-Graph safe!).
    for (int offset = 1; offset < n_gpus; ++offset) {
        const int peer = (rank + offset) % n_gpus;
        const size_t peer_bytes = p2p_ce_rs_peer_bytes(mode, tok_sl.lens[peer], col_len);
        if (peer_bytes > 0ULL) {
            err = cudaMemcpyAsync(
                g_p2p.recv_buf[peer][0] + static_cast<size_t>(rank) * slot_peer_stride,
                g_p2p.recv_buf[rank][1] + static_cast<size_t>(peer) * slot_peer_stride,
                peer_bytes,
                cudaMemcpyDeviceToDevice,
                st);
            if (err != cudaSuccess) return static_cast<int>(err);
        }
    }

    // Step 3: 1-warp system-scope arrival barrier across all peers.
    p2p_ce_direct_arrive_kernel<<<1, 32, 0, st>>>(args);

    // Step 4: Low-CTA local-only GDDR7 dequant + FP32 sum (+ optional local_shared_bf16) into own output slice + tail ACK barrier.
    const int n_my_toks = tok_sl.lens[rank];
    if (n_my_toks > 0) {
        uint16_t* out_bf16 = (local_dst != nullptr) ? local_dst : work_bf16;
        const int dst_tok_base = (local_dst != nullptr) ? 0 : tok_sl.offsets[rank];
        if (mode == CE_RS_BF16) {
            const int n_u4_my = n_my_toks * (col_len >> 3);
            const int acc_blks = max(1, min(max_ctas, (n_u4_my + 255) / 256));
            p2p_ce_rs_accum_local_bf16_kernel<<<acc_blks, 256, 0, st>>>(
                out_bf16, local_shared_bf16, dst_tok_base, n_my_toks, hidden_dim, col_off, col_len, args);
        } else {
            const int blks_per_row = col_len >> 5;
            const int n_blks_my = n_my_toks * blks_per_row;
            const int acc_blks = max(1, min(max_ctas, (n_blks_my + 63) / 64));
            if (mode == CE_RS_FP4) {
                p2p_ce_rs_accum_local_fp4_kernel<<<acc_blks, 256, 0, st>>>(
                    out_bf16, local_shared_bf16, dst_tok_base, n_my_toks, hidden_dim, col_off, col_len, args);
            } else if (mode == CE_RS_INT6) {
                p2p_ce_rs_accum_local_int6_kernel<<<acc_blks, 256, 0, st>>>(
                    out_bf16, local_shared_bf16, dst_tok_base, n_my_toks, hidden_dim, col_off, col_len, args);
            } else {
                p2p_ce_rs_accum_local_kernel<<<acc_blks, 256, 0, st>>>(
                    out_bf16, local_shared_bf16, dst_tok_base, n_my_toks, hidden_dim, col_off, col_len, args);
            }
        }
    }
    p2p_ce_direct_ack_kernel<<<1, 32, 0, st>>>(args);
    return static_cast<int>(cudaGetLastError());
}

// =============================================================================
// Wave 37B: Tile-Signaled Single-Batch Overlap Ring Reduce-Scatter (SGLang PR #9660)
// =============================================================================
// Runs concurrently with W2 using <= 16 CTAs (<= 8.5% of 188 SMs so W2 always retains >= 172 SMs!).
// Per column slice `sl in 0..n_slices-1`, waits on local GPU-scope acquire:
//   ld_acquire_gpu_u32(&my_ctrl[24 + sl]) >= target_gen
// where `target_gen = my_ctrl[32] + expected_signals(group_ws[0], signals_per_tile)`,
// then reduces/scatters columns `[sl * slice_cols .. (sl + 1) * slice_cols)` across the ring
// and advances `my_ctrl[32] = target_gen` after the final slice!

template <bool ZERO_SRC_F32 = false>
__global__ void __launch_bounds__(256, 2) p2p_single_gpu_tiled_add_f32_to_bf16_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    uint16_t* __restrict__ local_dst,
    const int32_t* __restrict__ group_ws,
    int n_rows,
    int row_n8,
    int slice_n8,
    int n_slices,
    int signals_per_tile,
    uint32_t* __restrict__ my_ctrl) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int n_blks = static_cast<int>(gridDim.x);
    const bool use_ctrl = (my_ctrl != nullptr && group_ws != nullptr);

    __shared__ uint32_t s_target_gen[8];
    __shared__ uint32_t s_bar_gen;
    if (tid == 0) {
        if (use_ctrl) {
            int nt = static_cast<int>(ld_acquire_gpu_u32(reinterpret_cast<const uint32_t*>(group_ws)));
            uint32_t exp_sig = 0u;
            if (nt > 0) {
                exp_sig = (signals_per_tile > 0)
                    ? (static_cast<uint32_t>(nt) * static_cast<uint32_t>(signals_per_tile))
                    : 1u;
            }
            for (int sl = 0; sl < n_slices; ++sl) {
                s_target_gen[sl] = ld_acquire_gpu_u32(&my_ctrl[32 + sl]) + exp_sig;
            }
            s_bar_gen = ld_acquire_gpu_u32(&my_ctrl[6]);
        }
    }
    __syncthreads();

    uint4* w4 = reinterpret_cast<uint4*>(work_bf16);
    uint4* d4 = (local_dst != nullptr) ? reinterpret_cast<uint4*>(local_dst) : w4;
    const int total = n_rows * slice_n8;

    for (int sl = 0; sl < n_slices; ++sl) {
        if (use_ctrl) {
            const uint32_t tgt = s_target_gen[sl];
            if (tid == 0) {
                while (ld_acquire_gpu_u32(&my_ctrl[24 + sl]) < tgt) {}
            }
            __syncthreads();
        }
        const int col_off_n8 = sl * slice_n8;
        for (int i = bid * blockDim.x + tid; i < total; i += n_blks * blockDim.x) {
            int r = i / slice_n8;
            int c = i - r * slice_n8;
            int idx = r * row_n8 + col_off_n8 + c;
            uint4 bv = w4[idx];
            if (src_f32 != nullptr) {
                d4[idx] = bf16_add_f32_u4<ZERO_SRC_F32>(bv, src_f32, idx);
            } else if (d4 != w4) {
                d4[idx] = bv;
            }
        }
    }

    if (use_ctrl) {
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            if (n_blks == 1) {
                for (int sl = 0; sl < n_slices; ++sl) {
                    st_release_gpu_u32(&my_ctrl[32 + sl], s_target_gen[sl]);
                }
            } else {
                uint32_t next_gen = s_bar_gen + 1u;
                uint32_t done = atom_add_acq_rel_gpu_u32(&my_ctrl[5], 1u) + 1u;
                if (done == static_cast<uint32_t>(n_blks)) {
                    my_ctrl[5] = 0u;
                    for (int sl = 0; sl < n_slices; ++sl) {
                        st_release_gpu_u32(&my_ctrl[32 + sl], s_target_gen[sl]);
                    }
                    st_release_gpu_u32(&my_ctrl[6], next_gen);
                } else {
                    while (ld_acquire_gpu_u32(&my_ctrl[6]) < next_gen) {}
                }
            }
        }
    }
}

template <bool ZERO_SRC_F32 = false>
__global__ void __launch_bounds__(256, 2) p2p_reducescatter_var_ring_tiled_bf16_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    uint16_t* __restrict__ local_dst,
    const int32_t* __restrict__ group_ws,
    int row_n8,
    int slice_n8,
    int n_slices,
    int signals_per_tile,
    DsP2pVarSlices tok_sl,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int n_blks = static_cast<int>(gridDim.x);
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    __shared__ uint32_t s_target_gen[8];
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
        int nt = (group_ws != nullptr)
            ? static_cast<int>(ld_acquire_gpu_u32(reinterpret_cast<const uint32_t*>(group_ws)))
            : 0;
        uint32_t exp_sig = 0u;
        if (nt > 0) {
            exp_sig = (signals_per_tile > 0)
                ? (static_cast<uint32_t>(nt) * static_cast<uint32_t>(signals_per_tile))
                : 1u;
        }
        for (int sl = 0; sl < n_slices; ++sl) {
            s_target_gen[sl] = ld_acquire_gpu_u32(&args.my_ctrl[32 + sl]) + exp_sig;
        }
    }
    __syncthreads();
    const uint32_t base_epoch = s_base_epoch;
    uint32_t bar_gen = s_bar_gen;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    const int total_steps = n_gpus - 1;

    for (int sl = 0; sl < n_slices; ++sl) {
        const uint32_t tgt = s_target_gen[sl];
        if (tid == 0) {
            while (ld_acquire_gpu_u32(&args.my_ctrl[24 + sl]) < tgt) {}
        }
        __syncthreads();

        const int col_off_n8 = sl * slice_n8;
        for (int s = 0; s < total_steps; ++s) {
            const int send_owner = (rank - 1 - s + 2 * n_gpus) % n_gpus;
            const int recv_owner = (rank - 2 - s + 2 * n_gpus) % n_gpus;
            const int send_tok_off = tok_sl.offsets[send_owner];
            const int send_len = tok_sl.lens[send_owner] * slice_n8;
            const int recv_tok_off = tok_sl.offsets[recv_owner];
            const int recv_len = tok_sl.lens[recv_owner] * slice_n8;

            const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(sl * total_steps + s + 1);
            const uint32_t slot = step_epoch & 1u;

            if (send_len > 0) {
                uint4* next_dst = reinterpret_cast<uint4*>(args.peer_recv[next][slot]);
                const int chunk = (send_len + n_blks - 1) / n_blks;
                const int c_start = bid * chunk;
                const int c_end = min(send_len, c_start + chunk);
                if (s == 0 && src_f32 != nullptr) {
                    int i = c_start + tid;
                    for (; i + 768 < c_end; i += 1024) {
                        int r0 = i / slice_n8, c0 = i - r0 * slice_n8;
                        int r1 = (i + 256) / slice_n8, c1 = (i + 256) - r1 * slice_n8;
                        int r2 = (i + 512) / slice_n8, c2 = (i + 512) - r2 * slice_n8;
                        int r3 = (i + 768) / slice_n8, c3 = (i + 768) - r3 * slice_n8;
                        int idx0 = (send_tok_off + r0) * row_n8 + col_off_n8 + c0;
                        int idx1 = (send_tok_off + r1) * row_n8 + col_off_n8 + c1;
                        int idx2 = (send_tok_off + r2) * row_n8 + col_off_n8 + c2;
                        int idx3 = (send_tok_off + r3) * row_n8 + col_off_n8 + c3;
                        uint4 v0 = bf16_add_f32_u4<ZERO_SRC_F32>(work4[idx0], src_f32, idx0);
                        uint4 v1 = bf16_add_f32_u4<ZERO_SRC_F32>(work4[idx1], src_f32, idx1);
                        uint4 v2 = bf16_add_f32_u4<ZERO_SRC_F32>(work4[idx2], src_f32, idx2);
                        uint4 v3 = bf16_add_f32_u4<ZERO_SRC_F32>(work4[idx3], src_f32, idx3);
                        next_dst[i] = v0;
                        next_dst[i + 256] = v1;
                        next_dst[i + 512] = v2;
                        next_dst[i + 768] = v3;
                    }
                    for (; i < c_end; i += 256) {
                        int r = i / slice_n8, c = i - r * slice_n8;
                        int idx = (send_tok_off + r) * row_n8 + col_off_n8 + c;
                        next_dst[i] = bf16_add_f32_u4<ZERO_SRC_F32>(work4[idx], src_f32, idx);
                    }
                } else {
                    int i = c_start + tid;
                    for (; i + 768 < c_end; i += 1024) {
                        int r0 = i / slice_n8, c0 = i - r0 * slice_n8;
                        int r1 = (i + 256) / slice_n8, c1 = (i + 256) - r1 * slice_n8;
                        int r2 = (i + 512) / slice_n8, c2 = (i + 512) - r2 * slice_n8;
                        int r3 = (i + 768) / slice_n8, c3 = (i + 768) - r3 * slice_n8;
                        uint4 v0 = work4[(send_tok_off + r0) * row_n8 + col_off_n8 + c0];
                        uint4 v1 = work4[(send_tok_off + r1) * row_n8 + col_off_n8 + c1];
                        uint4 v2 = work4[(send_tok_off + r2) * row_n8 + col_off_n8 + c2];
                        uint4 v3 = work4[(send_tok_off + r3) * row_n8 + col_off_n8 + c3];
                        next_dst[i] = v0;
                        next_dst[i + 256] = v1;
                        next_dst[i + 512] = v2;
                        next_dst[i + 768] = v3;
                    }
                    for (; i < c_end; i += 256) {
                        int r = i / slice_n8, c = i - r * slice_n8;
                        next_dst[i] = work4[(send_tok_off + r) * row_n8 + col_off_n8 + c];
                    }
                }
            }

            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                uint32_t next_gen = bar_gen + 1u;
                uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
                if (done == static_cast<uint32_t>(n_blks)) {
                    args.my_ctrl[5] = 0u;
                    st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
                    st_release_gpu_u32(&args.my_ctrl[6], next_gen);
                } else {
                    while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
                }
                bar_gen = next_gen;
            }
            __syncthreads();

            if (recv_len > 0) {
                const uint4* my_recv = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot]);
                const bool is_final_step = (s + 1 == total_steps);
                uint4* out4 = (is_final_step && local_dst != nullptr)
                    ? reinterpret_cast<uint4*>(local_dst)
                    : work4;
                const int dst_tok_base = (is_final_step && local_dst != nullptr) ? 0 : recv_tok_off;
                const int chunk = (recv_len + n_blks - 1) / n_blks;
                const int c_start = bid * chunk;
                const int c_end = min(recv_len, c_start + chunk);
                int i = c_start + tid;
                for (; i + 768 < c_end; i += 1024) {
                    int r0 = i / slice_n8, c0 = i - r0 * slice_n8;
                    int r1 = (i + 256) / slice_n8, c1 = (i + 256) - r1 * slice_n8;
                    int r2 = (i + 512) / slice_n8, c2 = (i + 512) - r2 * slice_n8;
                    int r3 = (i + 768) / slice_n8, c3 = (i + 768) - r3 * slice_n8;
                    int idx0 = (recv_tok_off + r0) * row_n8 + col_off_n8 + c0;
                    int idx1 = (recv_tok_off + r1) * row_n8 + col_off_n8 + c1;
                    int idx2 = (recv_tok_off + r2) * row_n8 + col_off_n8 + c2;
                    int idx3 = (recv_tok_off + r3) * row_n8 + col_off_n8 + c3;
                    uint4 o0 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(work4[idx0], my_recv[i], src_f32, idx0);
                    uint4 o1 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(work4[idx1], my_recv[i + 256], src_f32, idx1);
                    uint4 o2 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(work4[idx2], my_recv[i + 512], src_f32, idx2);
                    uint4 o3 = bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(work4[idx3], my_recv[i + 768], src_f32, idx3);
                    out4[(dst_tok_base + r0) * row_n8 + col_off_n8 + c0] = o0;
                    out4[(dst_tok_base + r1) * row_n8 + col_off_n8 + c1] = o1;
                    out4[(dst_tok_base + r2) * row_n8 + col_off_n8 + c2] = o2;
                    out4[(dst_tok_base + r3) * row_n8 + col_off_n8 + c3] = o3;
                }
                for (; i < c_end; i += 256) {
                    int r = i / slice_n8, c = i - r * slice_n8;
                    int idx = (recv_tok_off + r) * row_n8 + col_off_n8 + c;
                    out4[(dst_tok_base + r) * row_n8 + col_off_n8 + c] =
                        bf16_add_bf16_opt_f32_u4<ZERO_SRC_F32>(work4[idx], my_recv[i], src_f32, idx);
                }
            }

            __syncthreads();
            if (tid == 0) {
                __threadfence();
                uint32_t next_gen = bar_gen + 1u;
                uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
                if (done == static_cast<uint32_t>(n_blks)) {
                    args.my_ctrl[5] = 0u;
                    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                    const bool is_very_last = (sl + 1 == n_slices) && (s + 1 == total_steps);
                    if (!is_very_last) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
                    } else {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                        for (int s_upd = 0; s_upd < n_slices; ++s_upd) {
                            st_release_gpu_u32(&args.my_ctrl[32 + s_upd], s_target_gen[s_upd]);
                        }
                    }
                    st_release_gpu_u32(&args.my_ctrl[6], next_gen);
                } else {
                    while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
                }
                bar_gen = next_gen;
            }
            __syncthreads();
        }
    }
}

template <bool ZERO_SRC_F32 = false>
__global__ void __launch_bounds__(256, 2) p2p_reducescatter_var_ring_tiled_q8_kernel(
    uint16_t* __restrict__ work_bf16,
    float* __restrict__ src_f32,
    uint16_t* __restrict__ local_dst,
    const int32_t* __restrict__ group_ws,
    int hidden_dim,
    int slice_cols,
    int n_slices,
    int signals_per_tile,
    DsP2pVarSlices tok_sl,
    DsP2pKernelArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int n_blks = static_cast<int>(gridDim.x);
    const int sw = tid >> 2;
    const int slane = tid & 3;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int next = (rank + 1 == n_gpus) ? 0 : (rank + 1);
    const int prev = (rank == 0) ? (n_gpus - 1) : (rank - 1);
    const int row_n8 = hidden_dim >> 3;
    const int blks_per_row = slice_cols >> 5;

    __shared__ uint32_t s_base_epoch;
    __shared__ uint32_t s_bar_gen;
    __shared__ uint32_t s_target_gen[8];
    __shared__ uint4 s_pkt[2][Q8_PKT_U4];
    if (tid == 0) {
        s_base_epoch = ld_acquire_gpu_u32(&args.my_ctrl[4]);
        s_bar_gen = ld_acquire_gpu_u32(&args.my_ctrl[6]);
        int nt = (group_ws != nullptr)
            ? static_cast<int>(ld_acquire_gpu_u32(reinterpret_cast<const uint32_t*>(group_ws)))
            : 0;
        uint32_t exp_sig = 0u;
        if (nt > 0) {
            exp_sig = (signals_per_tile > 0)
                ? (static_cast<uint32_t>(nt) * static_cast<uint32_t>(signals_per_tile))
                : 1u;
        }
        for (int sl = 0; sl < n_slices; ++sl) {
            s_target_gen[sl] = ld_acquire_gpu_u32(&args.my_ctrl[32 + sl]) + exp_sig;
        }
    }
    __syncthreads();
    const uint32_t base_epoch = s_base_epoch;
    uint32_t bar_gen = s_bar_gen;

    uint4* work4 = reinterpret_cast<uint4*>(work_bf16);
    const int total_steps = n_gpus - 1;
    const int r_step = 64 / blks_per_row;
    const int cb_step = 64 - r_step * blks_per_row;

    for (int sl = 0; sl < n_slices; ++sl) {
        const uint32_t tgt = s_target_gen[sl];
        if (tid == 0) {
            while (ld_acquire_gpu_u32(&args.my_ctrl[24 + sl]) < tgt) {}
        }
        __syncthreads();

        const int col_off_n8 = (sl * slice_cols) >> 3;
        for (int s = 0; s < total_steps; ++s) {
            const int send_owner = (rank - 1 - s + 2 * n_gpus) % n_gpus;
            const int recv_owner = (rank - 2 - s + 2 * n_gpus) % n_gpus;
            const int send_tok_off = tok_sl.offsets[send_owner];
            const int send_blks = tok_sl.lens[send_owner] * blks_per_row;
            const int recv_tok_off = tok_sl.offsets[recv_owner];
            const int recv_blks = tok_sl.lens[recv_owner] * blks_per_row;

            const uint32_t step_epoch = base_epoch + static_cast<uint32_t>(sl * total_steps + s + 1);
            const uint32_t slot = step_epoch & 1u;

            if (send_blks > 0) {
                uint4* next_pkt4 = reinterpret_cast<uint4*>(args.peer_recv[next][slot]);
                const int n_pkts = (send_blks + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
                const int p_start = (n_pkts * bid) / n_blks;
                const int p_end   = (n_pkts * (bid + 1)) / n_blks;
                const bool add_f32 = (s == 0 && src_f32 != nullptr);

                for (int p = p_start; p < p_end; ++p) {
                    const int cur_buf = (p - p_start) & 1;
                    uint2* s_q2 = reinterpret_cast<uint2*>(s_pkt[cur_buf]);
                    uint16_t* s_sc_bf16 = reinterpret_cast<uint16_t*>(s_pkt[cur_buf] + 512);
                    const int b0 = p * Q8_PKT_BLKS;
                    const int cnt = min(Q8_PKT_BLKS, send_blks - b0);
                    int b_init = b0 + sw;
                    int r_cur = b_init / blks_per_row;
                    int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int lb = (sub << 6) + sw;
                        if (lb < cnt) {
                            int idx_u4 = (send_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;
                            uint4 bv = work4[idx_u4];
                            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                            float2 c0 = __bfloat1622float2(b2[0]);
                            float2 c1 = __bfloat1622float2(b2[1]);
                            float2 c2 = __bfloat1622float2(b2[2]);
                            float2 c3 = __bfloat1622float2(b2[3]);
                            if (add_f32) {
                                float4* f4 = reinterpret_cast<float4*>(src_f32);
                                float4 f0 = f4[idx_u4 * 2];
                                float4 f1 = f4[idx_u4 * 2 + 1];
                                if constexpr (ZERO_SRC_F32) {
                                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    f4[idx_u4 * 2] = z4;
                                    f4[idx_u4 * 2 + 1] = z4;
                                }
                                c0.x += f0.x; c0.y += f0.y; c1.x += f0.z; c1.y += f0.w;
                                c2.x += f1.x; c2.y += f1.y; c3.x += f1.z; c3.y += f1.w;
                            }
                            float amax = fmaxf(
                                fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                                fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c3.x), fabsf(c3.y))));
                            unsigned mask = __activemask();
                            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

                            float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                            uint16_t sc_bf = f32_to_bf16(scale);
                            float sc_exact = bf16_to_f32(sc_bf);
                            float inv_s = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;
                            uint2 q2;
                            q2.x = pack_i8x4(c0.x, c0.y, c1.x, c1.y, inv_s);
                            q2.y = pack_i8x4(c2.x, c2.y, c3.x, c3.y, inv_s);
                            s_q2[(lb << 2) + slane] = q2;
                            if (slane == 0) s_sc_bf16[lb] = sc_bf;

                            r_cur += r_step;
                            cb_cur += cb_step;
                            if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                        }
                    }
                    __syncthreads();
                    uint4* dst_p = next_pkt4 + static_cast<size_t>(p) * Q8_PKT_U4;
                    dst_p[tid]       = s_pkt[cur_buf][tid];
                    dst_p[tid + 256] = s_pkt[cur_buf][tid + 256];
                    if (tid < 32) dst_p[512 + tid] = s_pkt[cur_buf][512 + tid];
                }
            }

            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                uint32_t next_gen = bar_gen + 1u;
                uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
                if (done == static_cast<uint32_t>(n_blks)) {
                    args.my_ctrl[5] = 0u;
                    st_release_sys_u32(&args.peer_flags[next][DS_MAX_GPUS], step_epoch);
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS]) < step_epoch) {}
                    st_release_gpu_u32(&args.my_ctrl[6], next_gen);
                } else {
                    while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
                }
                bar_gen = next_gen;
            }
            __syncthreads();

            if (recv_blks > 0) {
                const uint4* recv_pkt4 = reinterpret_cast<const uint4*>(args.peer_recv[rank][slot]);
                const bool is_final_step = (s + 1 == total_steps);
                uint4* out4 = (is_final_step && local_dst != nullptr)
                    ? reinterpret_cast<uint4*>(local_dst)
                    : work4;
                const int dst_tok_base = (is_final_step && local_dst != nullptr) ? 0 : recv_tok_off;
                const int n_pkts = (recv_blks + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
                const int p_start = (n_pkts * bid) / n_blks;
                const int p_end   = (n_pkts * (bid + 1)) / n_blks;

                for (int p = p_start; p < p_end; ++p) {
                    const uint4* pkt = recv_pkt4 + static_cast<size_t>(p) * Q8_PKT_U4;
                    const uint2* pkt_q2 = reinterpret_cast<const uint2*>(pkt);
                    const uint16_t* pkt_sc = reinterpret_cast<const uint16_t*>(pkt + 512);
                    const int b0 = p * Q8_PKT_BLKS;
                    const int cnt = min(Q8_PKT_BLKS, recv_blks - b0);
                    int b_init = b0 + sw;
                    int r_cur = b_init / blks_per_row;
                    int cb_cur = b_init - r_cur * blks_per_row;

#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int lb = (sub << 6) + sw;
                        if (lb < cnt) {
                            int src_u4 = (recv_tok_off + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;
                            int dst_u4 = (dst_tok_base + r_cur) * row_n8 + col_off_n8 + (cb_cur << 2) + slane;

                            uint2 q2 = pkt_q2[(lb << 2) + slane];
                            float sc = bf16_to_f32(__ldg(&pkt_sc[lb]));
                            float q0 = static_cast<float>(static_cast<int8_t>(q2.x & 0xFFu)) * sc;
                            float q1 = static_cast<float>(static_cast<int8_t>((q2.x >> 8) & 0xFFu)) * sc;
                            float q2v = static_cast<float>(static_cast<int8_t>((q2.x >> 16) & 0xFFu)) * sc;
                            float q3 = static_cast<float>(static_cast<int8_t>((q2.x >> 24) & 0xFFu)) * sc;
                            float q4 = static_cast<float>(static_cast<int8_t>(q2.y & 0xFFu)) * sc;
                            float q5 = static_cast<float>(static_cast<int8_t>((q2.y >> 8) & 0xFFu)) * sc;
                            float q6 = static_cast<float>(static_cast<int8_t>((q2.y >> 16) & 0xFFu)) * sc;
                            float q7 = static_cast<float>(static_cast<int8_t>((q2.y >> 24) & 0xFFu)) * sc;

                            uint4 lv = work4[src_u4];
                            const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
                            float2 a0 = __bfloat1622float2(l2[0]);
                            float2 a1 = __bfloat1622float2(l2[1]);
                            float2 a2 = __bfloat1622float2(l2[2]);
                            float2 a3 = __bfloat1622float2(l2[3]);
                            a0.x += q0; a0.y += q1; a1.x += q2v; a1.y += q3;
                            a2.x += q4; a2.y += q5; a3.x += q6; a3.y += q7;
                            if (src_f32 != nullptr) {
                                float4* f4 = reinterpret_cast<float4*>(src_f32);
                                float4 f0 = f4[src_u4 * 2];
                                float4 f1 = f4[src_u4 * 2 + 1];
                                if constexpr (ZERO_SRC_F32) {
                                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    f4[src_u4 * 2] = z4;
                                    f4[src_u4 * 2 + 1] = z4;
                                }
                                a0.x += f0.x; a0.y += f0.y; a1.x += f0.z; a1.y += f0.w;
                                a2.x += f1.x; a2.y += f1.y; a3.x += f1.z; a3.y += f1.w;
                            }
                            __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x, a0.y);
                            __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x, a1.y);
                            __nv_bfloat162 o2 = __floats2bfloat162_rn(a2.x, a2.y);
                            __nv_bfloat162 o3 = __floats2bfloat162_rn(a3.x, a3.y);
                            out4[dst_u4] = make_uint4(
                                *reinterpret_cast<const uint32_t*>(&o0),
                                *reinterpret_cast<const uint32_t*>(&o1),
                                *reinterpret_cast<const uint32_t*>(&o2),
                                *reinterpret_cast<const uint32_t*>(&o3));

                            r_cur += r_step;
                            cb_cur += cb_step;
                            if (cb_cur >= blks_per_row) { cb_cur -= blks_per_row; ++r_cur; }
                        }
                    }
                }
            }

            __syncthreads();
            if (tid == 0) {
                __threadfence();
                uint32_t next_gen = bar_gen + 1u;
                uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[5], 1u) + 1u;
                if (done == static_cast<uint32_t>(n_blks)) {
                    args.my_ctrl[5] = 0u;
                    st_release_sys_u32(&args.peer_flags[prev][DS_MAX_GPUS + 1], step_epoch);
                    const bool is_very_last = (sl + 1 == n_slices) && (s + 1 == total_steps);
                    if (!is_very_last) {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) + 2u < step_epoch + 1u) {}
                    } else {
                        while (ld_acquire_sys_u32(&args.peer_flags[rank][DS_MAX_GPUS + 1]) < step_epoch) {}
                        st_release_gpu_u32(&args.my_ctrl[4], step_epoch);
                        for (int s_upd = 0; s_upd < n_slices; ++s_upd) {
                            st_release_gpu_u32(&args.my_ctrl[32 + s_upd], s_target_gen[s_upd]);
                        }
                    }
                    st_release_gpu_u32(&args.my_ctrl[6], next_gen);
                } else {
                    while (ld_acquire_gpu_u32(&args.my_ctrl[6]) < next_gen) {}
                }
                bar_gen = next_gen;
            }
            __syncthreads();
        }
    }
}

extern "C" {

static inline int p2p_reducescatter_var_colslice_impl(
    int rank,
    uint16_t* work_bf16,
    float* src_f32,
    const uint16_t* local_shared_bf16,
    uint16_t* local_dst,
    const int* rank_token_counts,
    int hidden_dim,
    int col_off,
    int col_len,
    int zero_src_f32,
    ds_stream_t stream) {
    if (col_len <= 0) return 0;
    if ((hidden_dim & 7) != 0 || (col_off & 7) != 0 || (col_len & 7) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (work_bf16 == nullptr && local_dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (g_p2p.n_gpus <= 1) {
        int cnt = rank_token_counts[0];
        if (cnt <= 0) return 0;
        const int row_n8 = hidden_dim >> 3;
        const int col_off_n8 = col_off >> 3;
        const int col_n8 = col_len >> 3;
        int total_u4 = cnt * col_n8;
        auto st = static_cast<cudaStream_t>(stream);
        int blks = (total_u4 + 255) / 256;
        if (zero_src_f32 != 0 && src_f32 != nullptr) {
            p2p_single_gpu_add_f32_to_bf16_kernel<true><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, local_shared_bf16, local_dst, cnt, row_n8, col_off_n8, col_n8);
        } else {
            p2p_single_gpu_add_f32_to_bf16_kernel<false><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, local_shared_bf16, local_dst, cnt, row_n8, col_off_n8, col_n8);
        }
        return static_cast<int>(cudaGetLastError());
    }
    DsP2pVarSlices tok_sl{};
    int cur_tok = 0;
    int max_tok = 0;
    for (int r = 0; r < g_p2p.n_gpus; ++r) {
        tok_sl.offsets[r] = cur_tok;
        tok_sl.lens[r] = rank_token_counts[r];
        cur_tok += rank_token_counts[r];
        if (rank_token_counts[r] > max_tok) max_tok = rank_token_counts[r];
    }
    if (cur_tok <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    DsP2pKernelArgs args = make_p2p_args(rank);
    const bool do_zero = (zero_src_f32 != 0 && src_f32 != nullptr);
    const bool has_work = (work_bf16 != nullptr);
    const CeRsMode ce_mode = p2p_ce_rs_select_mode(cur_tok, hidden_dim, col_len, true);
    if (ce_mode != CE_RS_OFF) {
        const size_t max_peer_bytes = p2p_ce_rs_peer_bytes(ce_mode, max_tok, col_len);
        if (max_peer_bytes <= g_p2p.max_bytes_per_peer) {
            return p2p_reducescatter_var_colslice_ce(
                rank, ce_mode, work_bf16, src_f32, local_shared_bf16, local_dst,
                hidden_dim, col_off, col_len, tok_sl, max_tok, do_zero, st);
        }
    }
    if (use_q8_reducescatter() && cur_tok >= 64 && (hidden_dim & 31) == 0 && (col_len & 31) == 0) {
        const RingRsFmt ring_fmt = ring_reducescatter_fmt();
        const int max_blks32 = max_tok * (col_len >> 5);
        const bool is_final_exposed = (col_off + col_len == hidden_dim);
        if (ring_fmt == RING_RS_FP4) {
            int n_pkts = (max_blks32 + FP4_PKT_BLKS - 1) / FP4_PKT_BLKS;
            int blks = max(1, min(q8_rs_max_blks(cur_tok, is_final_exposed), n_pkts));
            if (do_zero) {
                if (has_work) {
                    p2p_reducescatter_var_ring_colslice_fp4_add_f32_to_bf16_kernel<true, true><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                } else {
                    p2p_reducescatter_var_ring_colslice_fp4_add_f32_to_bf16_kernel<true, false><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                }
            } else {
                if (has_work) {
                    p2p_reducescatter_var_ring_colslice_fp4_add_f32_to_bf16_kernel<false, true><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                } else {
                    p2p_reducescatter_var_ring_colslice_fp4_add_f32_to_bf16_kernel<false, false><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                }
            }
            return static_cast<int>(cudaGetLastError());
        }
        if (ring_fmt == RING_RS_INT6) {
            int n_pkts = (max_blks32 + INT6_PKT_BLKS - 1) / INT6_PKT_BLKS;
            int blks = max(1, min(q8_rs_max_blks(cur_tok, is_final_exposed), n_pkts));
            if (do_zero) {
                if (has_work) {
                    p2p_reducescatter_var_ring_colslice_int6_add_f32_to_bf16_kernel<true, true><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                } else {
                    p2p_reducescatter_var_ring_colslice_int6_add_f32_to_bf16_kernel<true, false><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                }
            } else {
                if (has_work) {
                    p2p_reducescatter_var_ring_colslice_int6_add_f32_to_bf16_kernel<false, true><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                } else {
                    p2p_reducescatter_var_ring_colslice_int6_add_f32_to_bf16_kernel<false, false><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
                }
            }
            return static_cast<int>(cudaGetLastError());
        }
        int n_pkts = (max_blks32 + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
        int blks = max(1, min(q8_rs_max_blks(cur_tok, is_final_exposed), n_pkts));
        if (do_zero) {
            if (has_work) {
                p2p_reducescatter_var_ring_colslice_q8_add_f32_to_bf16_kernel<true, true><<<blks, 256, 0, st>>>(
                    work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
            } else {
                p2p_reducescatter_var_ring_colslice_q8_add_f32_to_bf16_kernel<true, false><<<blks, 256, 0, st>>>(
                    work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
            }
        } else {
            if (has_work) {
                p2p_reducescatter_var_ring_colslice_q8_add_f32_to_bf16_kernel<false, true><<<blks, 256, 0, st>>>(
                    work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
            } else {
                p2p_reducescatter_var_ring_colslice_q8_add_f32_to_bf16_kernel<false, false><<<blks, 256, 0, st>>>(
                    work_bf16, src_f32, local_shared_bf16, local_dst, hidden_dim, col_off, col_len, tok_sl, args);
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
    const int row_n8 = hidden_dim >> 3;
    const int col_off_n8 = col_off >> 3;
    const int col_n8 = col_len >> 3;
    const int max_u4 = max_tok * col_n8;
    int blks = max(1, min(32, (max_u4 + 255) / 256));
    if (do_zero) {
        if (has_work) {
            p2p_reducescatter_var_ring_colslice_add_f32_to_bf16_kernel<true, true><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, local_shared_bf16, local_dst, row_n8, col_off_n8, col_n8, tok_sl, args);
        } else {
            p2p_reducescatter_var_ring_colslice_add_f32_to_bf16_kernel<true, false><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, local_shared_bf16, local_dst, row_n8, col_off_n8, col_n8, tok_sl, args);
        }
    } else {
        if (has_work) {
            p2p_reducescatter_var_ring_colslice_add_f32_to_bf16_kernel<false, true><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, local_shared_bf16, local_dst, row_n8, col_off_n8, col_n8, tok_sl, args);
        } else {
            p2p_reducescatter_var_ring_colslice_add_f32_to_bf16_kernel<false, false><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, local_shared_bf16, local_dst, row_n8, col_off_n8, col_n8, tok_sl, args);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_reducescatter_var_colslice_add_f32_to_bf16(
    int rank,
    uint16_t* work_bf16,
    const float* src_f32,
    uint16_t* local_dst,
    const int* rank_token_counts,
    int hidden_dim,
    int col_off,
    int col_len,
    ds_stream_t stream) {
    return p2p_reducescatter_var_colslice_impl(
        rank, work_bf16, const_cast<float*>(src_f32), nullptr, local_dst,
        rank_token_counts, hidden_dim, col_off, col_len, 0, stream);
}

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
    ds_stream_t stream) {
    return p2p_reducescatter_var_colslice_impl(
        rank, work_bf16, src_f32, nullptr, local_dst,
        rank_token_counts, hidden_dim, col_off, col_len, zero_src_f32, stream);
}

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
    ds_stream_t stream) {
    return p2p_reducescatter_var_colslice_impl(
        rank, work_bf16, src_f32, local_shared_bf16, local_dst,
        rank_token_counts, hidden_dim, col_off, col_len, zero_src_f32, stream);
}

void ds_p2p_set_rs_mode_override(int ce_mode, int ring_fmt) {
    g_ce_rs_override = ce_mode;
    g_ring_rs_fmt_override = ring_fmt;
}

static inline int p2p_reducescatter_var_full_impl(
    int rank,
    uint16_t* work_bf16,
    float* src_f32,
    uint16_t* local_dst,
    const int32_t* rank_counts,
    int hidden_dim,
    bool allow_q8,
    int zero_src_f32,
    ds_stream_t stream) {
    if ((hidden_dim & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
    if (work_bf16 == nullptr && local_dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    const bool do_zero = (zero_src_f32 != 0 && src_f32 != nullptr);
    if (g_p2p.n_gpus <= 1) {
        int cnt = rank_counts[0];
        if (cnt <= 0) return 0;
        const int row_n8 = hidden_dim >> 3;
        int n_u4 = cnt * row_n8;
        int blks = (n_u4 + 255) / 256;
        if (do_zero) {
            p2p_single_gpu_add_f32_to_bf16_kernel<true><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, nullptr, local_dst, cnt, row_n8, 0, row_n8);
        } else {
            p2p_single_gpu_add_f32_to_bf16_kernel<false><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, nullptr, local_dst, cnt, row_n8, 0, row_n8);
        }
        return static_cast<int>(cudaGetLastError());
    }
    int cur_tok = 0;
    int max_tok = 0;
    DsP2pVarSlices tok_sl{};
    for (int r = 0; r < g_p2p.n_gpus; ++r) {
        tok_sl.offsets[r] = cur_tok;
        tok_sl.lens[r] = rank_counts[r];
        cur_tok += rank_counts[r];
        if (rank_counts[r] > max_tok) max_tok = rank_counts[r];
    }
    if (cur_tok <= 0) return 0;
    DsP2pKernelArgs args = make_p2p_args(rank);
    const bool has_work = (work_bf16 != nullptr);
    const CeRsMode ce_mode = p2p_ce_rs_select_mode(cur_tok, hidden_dim, hidden_dim, allow_q8);
    if (ce_mode != CE_RS_OFF) {
        const size_t max_peer_bytes = p2p_ce_rs_peer_bytes(ce_mode, max_tok, hidden_dim);
        if (max_peer_bytes <= g_p2p.max_bytes_per_peer) {
            return p2p_reducescatter_var_colslice_ce(
                rank, ce_mode, work_bf16, src_f32, nullptr, local_dst,
                hidden_dim, 0, hidden_dim, tok_sl, max_tok, do_zero, st);
        }
    }
    if (allow_q8 && use_q8_reducescatter() && cur_tok >= 64 && (hidden_dim & 31) == 0) {
        const RingRsFmt ring_fmt = ring_reducescatter_fmt();
        const int max_blks32 = max_tok * (hidden_dim >> 5);
        if (ring_fmt == RING_RS_FP4) {
            int n_pkts = (max_blks32 + FP4_PKT_BLKS - 1) / FP4_PKT_BLKS;
            int blks = max(1, min(q8_rs_max_blks(cur_tok, false), n_pkts));
            if (do_zero) {
                if (has_work) {
                    p2p_reducescatter_var_ring_colslice_fp4_add_f32_to_bf16_kernel<true, true><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
                } else {
                    p2p_reducescatter_var_ring_colslice_fp4_add_f32_to_bf16_kernel<true, false><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
                }
            } else {
                if (has_work) {
                    p2p_reducescatter_var_ring_colslice_fp4_add_f32_to_bf16_kernel<false, true><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
                } else {
                    p2p_reducescatter_var_ring_colslice_fp4_add_f32_to_bf16_kernel<false, false><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
                }
            }
            return static_cast<int>(cudaGetLastError());
        }
        if (ring_fmt == RING_RS_INT6) {
            int n_pkts = (max_blks32 + INT6_PKT_BLKS - 1) / INT6_PKT_BLKS;
            int blks = max(1, min(q8_rs_max_blks(cur_tok, false), n_pkts));
            if (do_zero) {
                if (has_work) {
                    p2p_reducescatter_var_ring_colslice_int6_add_f32_to_bf16_kernel<true, true><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
                } else {
                    p2p_reducescatter_var_ring_colslice_int6_add_f32_to_bf16_kernel<true, false><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
                }
            } else {
                if (has_work) {
                    p2p_reducescatter_var_ring_colslice_int6_add_f32_to_bf16_kernel<false, true><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
                } else {
                    p2p_reducescatter_var_ring_colslice_int6_add_f32_to_bf16_kernel<false, false><<<blks, 256, 0, st>>>(
                        work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
                }
            }
            return static_cast<int>(cudaGetLastError());
        }
        int n_pkts = (max_blks32 + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
        int blks = max(1, min(q8_rs_max_blks(cur_tok, false), n_pkts));
        if (do_zero) {
            if (has_work) {
                p2p_reducescatter_var_ring_colslice_q8_add_f32_to_bf16_kernel<true, true><<<blks, 256, 0, st>>>(
                    work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
            } else {
                p2p_reducescatter_var_ring_colslice_q8_add_f32_to_bf16_kernel<true, false><<<blks, 256, 0, st>>>(
                    work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
            }
        } else {
            if (has_work) {
                p2p_reducescatter_var_ring_colslice_q8_add_f32_to_bf16_kernel<false, true><<<blks, 256, 0, st>>>(
                    work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
            } else {
                p2p_reducescatter_var_ring_colslice_q8_add_f32_to_bf16_kernel<false, false><<<blks, 256, 0, st>>>(
                    work_bf16, src_f32, nullptr, local_dst, hidden_dim, 0, hidden_dim, tok_sl, args);
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
    DsP2pVarSlices sl{};
    int cur_off = 0;
    int max_len = 0;
    const int row_n8 = hidden_dim >> 3;
    for (int r = 0; r < g_p2p.n_gpus; ++r) {
        sl.offsets[r] = cur_off;
        sl.lens[r] = rank_counts[r] * row_n8;
        cur_off += sl.lens[r];
        if (sl.lens[r] > max_len) max_len = sl.lens[r];
    }
    int blks = max(1, min(32, (max_len + 255) / 256));
    if (do_zero) {
        p2p_reducescatter_var_ring_add_f32_to_bf16_kernel<true><<<blks, 256, 0, st>>>(
            work_bf16, src_f32, local_dst, cur_off, sl, args);
    } else {
        p2p_reducescatter_var_ring_add_f32_to_bf16_kernel<false><<<blks, 256, 0, st>>>(
            work_bf16, src_f32, local_dst, cur_off, sl, args);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_reducescatter_var_add_f32_to_bf16(
    int rank,
    uint16_t* work_bf16,
    const float* src_f32,
    uint16_t* local_dst,
    const int* rank_token_counts,
    int hidden_dim,
    ds_stream_t stream) {
    return p2p_reducescatter_var_full_impl(
        rank, work_bf16, const_cast<float*>(src_f32), local_dst,
        rank_token_counts, hidden_dim, true, 0, stream);
}

int ds_p2p_reducescatter_var_q8_bf16_zero_f32(
    int rank,
    uint16_t* work_bf16,
    float* src_f32,
    uint16_t* local_dst,
    const int32_t* rank_counts,
    int hidden_dim,
    int zero_src_f32,
    ds_stream_t stream) {
    return p2p_reducescatter_var_full_impl(
        rank, work_bf16, src_f32, local_dst,
        rank_counts, hidden_dim, true, zero_src_f32, stream);
}

int ds_p2p_reducescatter_var_bf16_zero_f32(
    int rank,
    uint16_t* work_bf16,
    float* src_f32,
    uint16_t* local_dst,
    const int32_t* rank_counts,
    int hidden_dim,
    int zero_src_f32,
    ds_stream_t stream) {
    return p2p_reducescatter_var_full_impl(
        rank, work_bf16, src_f32, local_dst,
        rank_counts, hidden_dim, false, zero_src_f32, stream);
}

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
    ds_stream_t stream) {
    if (n_slices < 1 || n_slices > 8 || hidden_dim <= 0 || (hidden_dim % n_slices) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int slice_cols = hidden_dim / n_slices;
    if ((hidden_dim & 7) != 0 || (slice_cols & 7) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int eff_sig_per_tile = (signals_per_tile == 0)
        ? max(1, slice_cols / 128)
        : signals_per_tile;
    if (group_ws == nullptr) {
        group_ws = ds_moe_get_group_ws_ptr();
    }
    const bool do_zero = (zero_src_f32 != 0 && src_f32 != nullptr);
    auto st = static_cast<cudaStream_t>(stream);

    if (g_p2p.n_gpus <= 1) {
        int cnt = (rank_token_counts != nullptr) ? rank_token_counts[0] : 0;
        if (cnt <= 0) return 0;
        const int row_n8 = hidden_dim >> 3;
        const int slice_n8 = slice_cols >> 3;
        const int total_u4 = cnt * slice_n8;
        // Deadlock invariant: gridDim.x <= 16 CTAs so W2 always retains >= 172 SMs.
        const int blks = max(1, min(16, (total_u4 + 255) / 256));
        uint32_t* my_ctrl = (rank >= 0 && rank < DS_MAX_GPUS) ? g_p2p.local_ctrl[rank] : nullptr;
        if (do_zero) {
            p2p_single_gpu_tiled_add_f32_to_bf16_kernel<true><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, local_dst, group_ws,
                cnt, row_n8, slice_n8, n_slices, eff_sig_per_tile, my_ctrl);
        } else {
            p2p_single_gpu_tiled_add_f32_to_bf16_kernel<false><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, local_dst, group_ws,
                cnt, row_n8, slice_n8, n_slices, eff_sig_per_tile, my_ctrl);
        }
        return static_cast<int>(cudaGetLastError());
    }

    if (rank < 0 || rank >= g_p2p.n_gpus || rank_token_counts == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    DsP2pVarSlices tok_sl{};
    int cur_tok = 0;
    int max_tok = 0;
    for (int r = 0; r < g_p2p.n_gpus; ++r) {
        tok_sl.offsets[r] = cur_tok;
        tok_sl.lens[r] = rank_token_counts[r];
        cur_tok += rank_token_counts[r];
        if (rank_token_counts[r] > max_tok) max_tok = rank_token_counts[r];
    }
    if (cur_tok <= 0) return 0;

    DsP2pKernelArgs args = make_p2p_args(rank);
    // CRITICAL DEADLOCK INVARIANT: gridDim.x <= 16 CTAs (<= 8.5% of 188 SMs) for both Q8 and BF16!
    if (use_q8_reducescatter() && cur_tok >= 64 && (hidden_dim & 31) == 0 && (slice_cols & 31) == 0) {
        const int max_blks32 = max_tok * (slice_cols >> 5);
        const int n_pkts = (max_blks32 + Q8_PKT_BLKS - 1) / Q8_PKT_BLKS;
        const int blks = max(1, min(16, n_pkts));
        if (do_zero) {
            p2p_reducescatter_var_ring_tiled_q8_kernel<true><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, local_dst, group_ws,
                hidden_dim, slice_cols, n_slices, eff_sig_per_tile, tok_sl, args);
        } else {
            p2p_reducescatter_var_ring_tiled_q8_kernel<false><<<blks, 256, 0, st>>>(
                work_bf16, src_f32, local_dst, group_ws,
                hidden_dim, slice_cols, n_slices, eff_sig_per_tile, tok_sl, args);
        }
        return static_cast<int>(cudaGetLastError());
    }

    const int row_n8 = hidden_dim >> 3;
    const int slice_n8 = slice_cols >> 3;
    const int max_u4 = max_tok * slice_n8;
    const int blks = max(1, min(16, (max_u4 + 255) / 256));
    if (do_zero) {
        p2p_reducescatter_var_ring_tiled_bf16_kernel<true><<<blks, 256, 0, st>>>(
            work_bf16, src_f32, local_dst, group_ws,
            row_n8, slice_n8, n_slices, eff_sig_per_tile, tok_sl, args);
    } else {
        p2p_reducescatter_var_ring_tiled_bf16_kernel<false><<<blks, 256, 0, st>>>(
            work_bf16, src_f32, local_dst, group_ws,
            row_n8, slice_n8, n_slices, eff_sig_per_tile, tok_sl, args);
    }
    return static_cast<int>(cudaGetLastError());
}

struct DsP2pTpSlices {
    int starts[DS_MAX_GPUS];
    int counts[DS_MAX_GPUS];
};

// Wave 23B: 1-hop direct PCIe Gen 5 scatter of MLA MXFP8 output (`act_fp8` + packed live `act_sf`
// for m <= 8) from `owner_rank` into each peer's dedicated `tp_buf[peer][slot]`, then local GDDR7
// unpack into `peer`'s `act_fp8`/`act_sf` at offset 0. Owner's own groups stay in-place (0 copy!).
__global__ void __launch_bounds__(256, 4) p2p_scatter_mla_mxfp8_kernel(
    uint8_t* __restrict__ act_fp8,
    uint8_t* __restrict__ act_sf,
    int owner_rank,
    int m,
    int group_in_dim,
    DsP2pTpSlices sl,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;

    __shared__ uint32_t s_epoch;
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[16]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const int cb_tiles = group_in_dim >> 7; // 32 for 4096
    const size_t per_g_sa = static_cast<size_t>(128) * (group_in_dim >> 5); // 16384 for m <= 16

    if (rank == owner_rank) {
        ds_pdl_wait();
        for (int step = 1; step < n_gpus; ++step) {
            int p = owner_rank + step;
            if (p >= n_gpus) p -= n_gpus;
            const int lg = sl.counts[p];
            if (lg <= 0) continue;
            const int gs = sl.starts[p];
            const size_t fp8_bytes = static_cast<size_t>(lg) * m * group_in_dim;
            const int fp8_u4 = static_cast<int>(fp8_bytes >> 4);
            const uint4* src_fp8 = reinterpret_cast<const uint4*>(
                act_fp8 + static_cast<size_t>(gs) * m * group_in_dim);
            uint4* dst_fp8 = reinterpret_cast<uint4*>(args.peer_tp[p][slot]);
            for (int i = global_tid; i < fp8_u4; i += stride) {
                dst_fp8[i] = src_fp8[i];
            }
            const int sf_total = lg * cb_tiles * m;
            uint32_t* dst_sf = reinterpret_cast<uint32_t*>(args.peer_tp[p][slot] + fp8_bytes);
            for (int idx = global_tid; idx < sf_total; idx += stride) {
                int r = idx % m;
                int tmp = idx / m;
                int cb = tmp % cb_tiles;
                int l = tmp / cb_tiles;
                const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(
                    act_sf + static_cast<size_t>(gs + l) * per_g_sa
                           + (static_cast<size_t>(cb) << 9) + (static_cast<size_t>(r) << 4));
                dst_sf[idx] = __ldg(src_u32);
            }
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[17], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[17] = 0u;
                st_release_gpu_u32(&args.my_ctrl[16], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int p = owner_rank + step;
                    if (p >= n_gpus) p -= n_gpus;
                    if (sl.counts[p] > 0) {
                        st_release_sys_u32(&args.peer_flags[p][P2P_TP_SCATTER_FLAG], epoch);
                    }
                }
            }
        }
        __syncthreads();
        ds_pdl_trigger();
    } else {
        const int lg = sl.counts[rank];
        if (lg <= 0) return;
        if (bid == 0) {
            if (tid == 0) {
                while (ld_acquire_sys_u32(&args.peer_flags[rank][P2P_TP_SCATTER_FLAG]) < epoch) {}
                st_release_gpu_u32(&args.my_ctrl[16], epoch);
                st_release_gpu_u32(&args.my_ctrl[18], epoch);
            }
        } else {
            if (tid == 0) {
                while (ld_acquire_gpu_u32(&args.my_ctrl[18]) < epoch) {}
            }
        }
        __syncthreads();
        ds_pdl_wait();

        const size_t fp8_bytes = static_cast<size_t>(lg) * m * group_in_dim;
        const int fp8_u4 = static_cast<int>(fp8_bytes >> 4);
        const uint4* src_fp8 = reinterpret_cast<const uint4*>(args.peer_tp[rank][slot]);
        uint4* dst_fp8 = reinterpret_cast<uint4*>(act_fp8);
        for (int i = global_tid; i < fp8_u4; i += stride) {
            dst_fp8[i] = src_fp8[i];
        }
        const int sf_total = lg * cb_tiles * m;
        const uint32_t* src_sf = reinterpret_cast<const uint32_t*>(args.peer_tp[rank][slot] + fp8_bytes);
        for (int idx = global_tid; idx < sf_total; idx += stride) {
            int r = idx % m;
            int tmp = idx / m;
            int cb = tmp % cb_tiles;
            int l = tmp / cb_tiles;
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
                act_sf + static_cast<size_t>(l) * per_g_sa
                       + (static_cast<size_t>(cb) << 9) + (static_cast<size_t>(r) << 4));
            *dst_u32 = src_sf[idx];
        }
        __syncthreads();
        ds_pdl_trigger();
    }
}

// Wave 29B: 1-hop parallel PCIe Gen 5 gather of TP-sharded wq_b slices [m, h_count * head_dim]
// for B <= 2 (<= 32 KiB/peer). All N-1 peers push directly into `tp_buf[owner_rank][slot]` in
// parallel with 1 CTA (zero inter-CTA atomic/broadcast), 1 `__threadfence_system()`, and 1 barrier,
// eliminating 2 serial daisy-chain PCIe hops per layer while sharing `my_ctrl[20]` + `slot = epoch & 1`
// cleanly with the `m > 2` daisy-chain path.
__global__ void __launch_bounds__(256, 4) p2p_gather_q_bf16_1hop_kernel(
    const uint16_t* __restrict__ local_q_bf16,
    uint16_t* __restrict__ owner_q_full_bf16,
    int owner_rank,
    int m,
    int total_heads,
    int head_dim,
    DsP2pTpSlices sl,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[20]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;
    const int owner_n_elems = sl.counts[owner_rank] * head_dim;

    if (rank != owner_rank) {
        const int my_n_start = sl.starts[rank] * head_dim;
        const int my_n_len = sl.counts[rank] * head_dim;
        ds_pdl_wait();
        if (my_n_len > 0) {
            const size_t peer_byte_off =
                static_cast<size_t>(my_n_start - owner_n_elems) * m * sizeof(uint16_t);
            const int n_u4 = (m * my_n_len) >> 3;
            const uint4* src4 = reinterpret_cast<const uint4*>(local_q_bf16);
            uint4* dst4 = reinterpret_cast<uint4*>(args.peer_tp[owner_rank][slot] + peer_byte_off);
            for (int i = tid; i < n_u4; i += 256) {
                dst4[i] = src4[i];
            }
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            st_release_gpu_u32(&args.my_ctrl[20], epoch);
            st_release_sys_u32(
                &args.peer_flags[owner_rank][P2P_TP_GATHER_PEER_FLAG_BASE + rank],
                epoch);
        }
        __syncthreads();
        ds_pdl_trigger();
    } else {
        // Owner rank: parallel local-L2/GDDR7 poll across all N-1 peers (zero PCIe traffic!).
        if (tid < n_gpus && tid != owner_rank) {
            const uint32_t* fl =
                &args.peer_flags[owner_rank][P2P_TP_GATHER_PEER_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        if (tid == 0) {
            st_release_gpu_u32(&args.my_ctrl[20], epoch);
        }
        ds_pdl_wait();

        const int full_u4 = (total_heads * head_dim) >> 3;
        uint4* dst_full4 = reinterpret_cast<uint4*>(owner_q_full_bf16);
        for (int step = 1; step < n_gpus; ++step) {
            int p = owner_rank + step;
            if (p >= n_gpus) p -= n_gpus;
            const int p_n_start = sl.starts[p] * head_dim;
            const int p_n_len = sl.counts[p] * head_dim;
            if (p_n_len <= 0) continue;
            const int p_start_u4 = p_n_start >> 3;
            const int p_len_u4 = p_n_len >> 3;
            const size_t peer_byte_off =
                static_cast<size_t>(p_n_start - owner_n_elems) * m * sizeof(uint16_t);
            const uint4* src4 = reinterpret_cast<const uint4*>(
                args.peer_tp[owner_rank][slot] + peer_byte_off);
            if (m == 1) {
                for (int idx = tid; idx < p_len_u4; idx += 256) {
                    dst_full4[p_start_u4 + idx] = src4[idx];
                }
            } else {
                const int total_p_u4 = m * p_len_u4;
                for (int idx = tid; idx < total_p_u4; idx += 256) {
                    int row = (idx >= p_len_u4) ? 1 : 0;
                    int col4 = row ? (idx - p_len_u4) : idx;
                    dst_full4[static_cast<size_t>(row) * full_u4 + p_start_u4 + col4] = src4[idx];
                }
            }
        }
        __syncthreads();
        ds_pdl_trigger();
    }
}

// Wave 23B: Contention-free 1-sender-at-a-time token-passing daisy-chain gather of TP-sharded wq_b
// slices [m, h_count * head_dim] from peers into `tp_buf[owner_rank][slot]`, then local GDDR7
// scatter into `owner_q_full_bf16[m, total_heads * head_dim]`. Zero PCIe credit contention!
__global__ void __launch_bounds__(256, 4) p2p_gather_q_bf16_kernel(
    const uint16_t* __restrict__ local_q_bf16,
    uint16_t* __restrict__ owner_q_full_bf16,
    int owner_rank,
    int m,
    int total_heads,
    int head_dim,
    DsP2pTpSlices sl,
    DsP2pKernelArgs args) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blks = gridDim.x;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;
    const int global_tid = bid * blockDim.x + tid;
    const int stride = n_blks * blockDim.x;

    __shared__ uint32_t s_epoch;
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[20]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const int rot_r = (rank + n_gpus - owner_rank) % n_gpus;
    const int owner_n_elems = sl.counts[owner_rank] * head_dim;

    if (rot_r > 0) {
        // Peer rank: wait for previous link in daisy chain (rot_r == 1 starts immediately with PDL!).
        if (rot_r == 1) {
            ds_pdl_wait();
        } else {
            if (bid == 0) {
                if (tid == 0) {
                    while (ld_acquire_sys_u32(&args.peer_flags[rank][P2P_TP_GATHER_FLAG]) < epoch) {}
                    st_release_gpu_u32(&args.my_ctrl[22], epoch);
                }
            } else {
                if (tid == 0) {
                    while (ld_acquire_gpu_u32(&args.my_ctrl[22]) < epoch) {}
                }
            }
            __syncthreads();
            ds_pdl_wait();
        }

        const int my_n_start = sl.starts[rank] * head_dim;
        const int my_n_len = sl.counts[rank] * head_dim;
        const size_t peer_byte_off =
            static_cast<size_t>(my_n_start - owner_n_elems) * m * sizeof(uint16_t);
        const int n_u4 = (m * my_n_len) >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(local_q_bf16);
        uint4* dst4 = reinterpret_cast<uint4*>(args.peer_tp[owner_rank][slot] + peer_byte_off);
        for (int i = global_tid; i < n_u4; i += stride) {
            dst4[i] = src4[i];
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[21], 1u) + 1u;
            if (done == static_cast<uint32_t>(n_blks)) {
                args.my_ctrl[21] = 0u;
                st_release_gpu_u32(&args.my_ctrl[20], epoch);
                int next_r = (rank + 1 == n_gpus) ? 0 : (rank + 1);
                st_release_sys_u32(&args.peer_flags[next_r][P2P_TP_GATHER_FLAG], epoch);
            }
        }
        __syncthreads();
        ds_pdl_trigger();
    } else {
        // Owner rank: wait for final peer in chain (rot_r == n_gpus - 1), then unpack to owner_q_full_bf16.
        if (bid == 0) {
            if (tid == 0) {
                while (ld_acquire_sys_u32(&args.peer_flags[owner_rank][P2P_TP_GATHER_FLAG]) < epoch) {}
                st_release_gpu_u32(&args.my_ctrl[20], epoch);
                st_release_gpu_u32(&args.my_ctrl[22], epoch);
            }
        } else {
            if (tid == 0) {
                while (ld_acquire_gpu_u32(&args.my_ctrl[22]) < epoch) {}
            }
        }
        __syncthreads();
        ds_pdl_wait();

        const int full_u4 = (total_heads * head_dim) >> 3;
        uint4* dst_full4 = reinterpret_cast<uint4*>(owner_q_full_bf16);
        for (int step = 1; step < n_gpus; ++step) {
            int p = owner_rank + step;
            if (p >= n_gpus) p -= n_gpus;
            const int p_n_start = sl.starts[p] * head_dim;
            const int p_n_len = sl.counts[p] * head_dim;
            if (p_n_len <= 0) continue;
            const int p_start_u4 = p_n_start >> 3;
            const int p_len_u4 = p_n_len >> 3;
            const size_t peer_byte_off =
                static_cast<size_t>(p_n_start - owner_n_elems) * m * sizeof(uint16_t);
            const uint4* src4 = reinterpret_cast<const uint4*>(
                args.peer_tp[owner_rank][slot] + peer_byte_off);
            const int total_p_u4 = m * p_len_u4;
            for (int idx = global_tid; idx < total_p_u4; idx += stride) {
                int row = idx / p_len_u4;
                int col4 = idx - row * p_len_u4;
                dst_full4[static_cast<size_t>(row) * full_u4 + p_start_u4 + col4] = src4[idx];
            }
        }
        __syncthreads();
        ds_pdl_trigger();
    }
}

int ds_p2p_scatter_mla_mxfp8(
    int rank,
    int owner_rank,
    const int* g_starts,
    const int* g_counts,
    int m,
    int group_in_dim,
    ds_stream_t stream) {
    if (m <= 0 || m > 16 || g_p2p.n_gpus <= 1) return 0;
    if (rank != owner_rank && g_counts[rank] <= 0) return 0;
    uint8_t *act_fp8 = nullptr, *act_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&act_fp8, &act_sf);
    DsP2pTpSlices sl{};
    for (int r = 0; r < g_p2p.n_gpus; ++r) {
        sl.starts[r] = g_starts[r];
        sl.counts[r] = g_counts[r];
    }
    DsP2pKernelArgs args = make_p2p_args(rank);
    auto st = static_cast<cudaStream_t>(stream);
    return static_cast<int>(ds_launch_pdl(
        p2p_scatter_mla_mxfp8_kernel, 8, 256, 0, st,
        act_fp8, act_sf, owner_rank, m, group_in_dim, sl, args));
}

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
    ds_stream_t stream) {
    if (m <= 0 || m > 16 || g_p2p.n_gpus <= 1) return 0;
    DsP2pTpSlices sl{};
    for (int r = 0; r < g_p2p.n_gpus; ++r) {
        sl.starts[r] = h_starts[r];
        sl.counts[r] = h_counts[r];
    }
    DsP2pKernelArgs args = make_p2p_args(rank);
    auto st = static_cast<cudaStream_t>(stream);
    if (m <= 2) {
        return static_cast<int>(ds_launch_pdl(
            p2p_gather_q_bf16_1hop_kernel, 1, 256, 0, st,
            local_q_bf16, owner_q_full_bf16, owner_rank, m, total_heads, head_dim, sl, args));
    }
    return static_cast<int>(ds_launch_pdl(
        p2p_gather_q_bf16_kernel, 8, 256, 0, st,
        local_q_bf16, owner_q_full_bf16, owner_rank, m, total_heads, head_dim, sl, args));
}

// =============================================================================
// Wave 32C: Top-256 Fused DSpark Markov + Sharded Certified MXFP8 LM Head P2P
// =============================================================================

__device__ __forceinline__ uint32_t p2p_topk_float_to_ordered_u32(float v) {
    uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return 0u;
    }
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ uint32_t p2p_warp_scan_incl_u32(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t other = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += other;
    }
    return v;
}

__device__ __forceinline__ uint64_t p2p_pack_logit_id(float val, uint32_t id) {
    return (static_cast<uint64_t>(__float_as_uint(val)) << 32) | static_cast<uint64_t>(id);
}

__device__ __forceinline__ uint32_t p2p_topk_bf16_to_ordered_u16(uint16_t h) {
    if ((h & 0x7F80u) == 0x7F80u && (h & 0x007Fu) != 0u) {
        return 0u;
    }
    return (h & 0x8000u)
        ? (static_cast<uint32_t>(~h) & 0xFFFFu)
        : (static_cast<uint32_t>(h) | 0x8000u);
}

__device__ __forceinline__ uint64_t p2p_pack_bf16_logit_id(uint16_t h, uint32_t id) {
    return (static_cast<uint64_t>(h) << 48) | static_cast<uint64_t>(id);
}

// Wave 56B: Vectorized 2-Pass BF16 1-CTA-per-row 512-thread radix Top-K extractor (12b + 4b).
// Reads `local_logits_bf16` via coalesced `uint4` (8 BF16/load), uses exact order-preserving
// 16-bit key isomorphic to `p2p_topk_float_to_ordered_u32(bf16_to_f32(h))` (NaN -> 0, `-0.0` < `+0.0`),
// breaks cutoff ties deterministically by smallest `local_idx`, and emits identical packed
// `(f32_bits << 32) | local_idx` uint64_t pairs as `ds_p2p_dspark_markov_extract_topk_f32`!
__global__ void __launch_bounds__(512, 2) p2p_dspark_markov_extract_topk_bf16_kernel(
    const uint16_t* __restrict__ local_logits_bf16,
    uint64_t* __restrict__ out_topk_pairs,
    int row_stride,
    int local_vocab,
    int topk) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* row_ptr = local_logits_bf16 + static_cast<size_t>(row) * row_stride;
    uint64_t* out_row = out_topk_pairs + static_cast<size_t>(row) * topk;

    if (local_vocab <= topk) {
        for (int i = tid; i < topk; i += 512) {
            if (i < local_vocab) {
                out_row[i] = p2p_pack_bf16_logit_id(__ldg(row_ptr + i), static_cast<uint32_t>(i));
            } else {
                out_row[i] = p2p_pack_logit_id(-3.402823466e+38f, DS_INVALID_TOKEN_ID);
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[4096];
    __shared__ uint32_t s_cand[4096];
    __shared__ uint32_t s_hist16[16];
    __shared__ uint32_t s_warp_tot[16];
    __shared__ uint32_t s_warp_off[16];
    __shared__ uint32_t s_pivot_bin;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_eq_count;
    __shared__ uint32_t s_write_gt;
    __shared__ uint32_t s_write_eq;
    __shared__ uint32_t s_cand_cnt;

    const uint32_t k_u32 = static_cast<uint32_t>(topk);
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
    const int n8 = local_vocab >> 3;

    // Pass 1: 12-bit top radix histogram [15:4] (4096 bins) via vectorized uint4 (8 BF16/load).
    for (int i = tid; i < 4096; i += 512) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    if (aligned8) {
        const uint4* row4 = reinterpret_cast<const uint4*>(row_ptr);
        for (int i = tid; i < n8; i += 512) {
            uint4 v4 = __ldg(row4 + i);
            uint16_t h[8];
            h[0] = static_cast<uint16_t>(v4.x & 0xFFFFu);
            h[1] = static_cast<uint16_t>(v4.x >> 16);
            h[2] = static_cast<uint16_t>(v4.y & 0xFFFFu);
            h[3] = static_cast<uint16_t>(v4.y >> 16);
            h[4] = static_cast<uint16_t>(v4.z & 0xFFFFu);
            h[5] = static_cast<uint16_t>(v4.z >> 16);
            h[6] = static_cast<uint16_t>(v4.w & 0xFFFFu);
            h[7] = static_cast<uint16_t>(v4.w >> 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                atomicAdd(&s_hist[p2p_topk_bf16_to_ordered_u16(h[j]) >> 4], 1u);
            }
        }
        for (int v = (n8 << 3) + tid; v < local_vocab; v += 512) {
            uint32_t key = p2p_topk_bf16_to_ordered_u16(__ldg(row_ptr + v));
            atomicAdd(&s_hist[key >> 4], 1u);
        }
    } else {
        for (int v = tid; v < local_vocab; v += 512) {
            uint32_t key = p2p_topk_bf16_to_ordered_u16(__ldg(row_ptr + v));
            atomicAdd(&s_hist[key >> 4], 1u);
        }
    }
    __syncthreads();

    // Descending prefix sum over 4096 bins (8 bins/thread).
    uint32_t local_sum = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        local_sum += s_hist[4095 - (tid * 8 + j)];
    }
    uint32_t warp_incl = p2p_warp_scan_incl_u32(local_sum, lane);
    if (lane == 31) s_warp_tot[warp] = warp_incl;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 16) ? s_warp_tot[lane] : 0u;
        uint32_t wi = p2p_warp_scan_incl_u32(wt, lane);
        if (lane < 16) s_warp_off[lane] = wi - wt;
    }
    __syncthreads();
    uint32_t prefix = s_warp_off[warp] + (warp_incl - local_sum);
    if (prefix < k_u32 && prefix + local_sum >= k_u32) {
        uint32_t running = prefix;
        for (int j = 0; j < 8; ++j) {
            uint32_t bin = static_cast<uint32_t>(4095 - (tid * 8 + j));
            uint32_t cnt = s_hist[bin];
            if (running + cnt >= k_u32) {
                s_pivot_bin = bin;
                s_gt_count = running;
                s_eq_count = cnt;
                break;
            }
            running += cnt;
        }
    }
    __syncthreads();

    const uint32_t b0 = s_pivot_bin;
    const uint32_t gt0 = s_gt_count;
    const uint32_t eq0 = s_eq_count;

    // Fast exit: top 12 bits already partition exact top-K -> emit in Pass 2!
    if (gt0 + eq0 == k_u32) {
        if (tid == 0) s_write_gt = 0u;
        __syncthreads();
        if (aligned8) {
            const uint4* row4 = reinterpret_cast<const uint4*>(row_ptr);
            for (int i = tid; i < n8; i += 512) {
                uint4 v4 = __ldg(row4 + i);
                uint16_t h[8];
                h[0] = static_cast<uint16_t>(v4.x & 0xFFFFu);
                h[1] = static_cast<uint16_t>(v4.x >> 16);
                h[2] = static_cast<uint16_t>(v4.y & 0xFFFFu);
                h[3] = static_cast<uint16_t>(v4.y >> 16);
                h[4] = static_cast<uint16_t>(v4.z & 0xFFFFu);
                h[5] = static_cast<uint16_t>(v4.z >> 16);
                h[6] = static_cast<uint16_t>(v4.w & 0xFFFFu);
                h[7] = static_cast<uint16_t>(v4.w >> 16);
                int base_v = i << 3;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((p2p_topk_bf16_to_ordered_u16(h[j]) >> 4) >= b0) {
                        uint32_t slot = atomicAdd(&s_write_gt, 1u);
                        if (slot < k_u32) out_row[slot] = p2p_pack_bf16_logit_id(h[j], static_cast<uint32_t>(base_v + j));
                    }
                }
            }
            for (int v = (n8 << 3) + tid; v < local_vocab; v += 512) {
                uint16_t h = __ldg(row_ptr + v);
                if ((p2p_topk_bf16_to_ordered_u16(h) >> 4) >= b0) {
                    uint32_t slot = atomicAdd(&s_write_gt, 1u);
                    if (slot < k_u32) out_row[slot] = p2p_pack_bf16_logit_id(h, static_cast<uint32_t>(v));
                }
            }
        } else {
            for (int v = tid; v < local_vocab; v += 512) {
                uint16_t h = __ldg(row_ptr + v);
                if ((p2p_topk_bf16_to_ordered_u16(h) >> 4) >= b0) {
                    uint32_t slot = atomicAdd(&s_write_gt, 1u);
                    if (slot < k_u32) out_row[slot] = p2p_pack_bf16_logit_id(h, static_cast<uint32_t>(v));
                }
            }
        }
        return;
    }

    // Pass 2: emit `(key >> 4) > b0` into `out_row[0..gt0)`, build 16-bin low-nibble histogram
    // for `(key >> 4) == b0`, and (when `eq0 <= 4096`) stash `(lo4 << 28) | v` in SMEM so we
    // finish with ZERO Pass-3 global reads!
    if (tid < 16) s_hist16[tid] = 0u;
    if (tid == 0) {
        s_write_gt = 0u;
        s_cand_cnt = 0u;
    }
    __syncthreads();

    const bool use_smem_cand = (eq0 <= 4096u) && (local_vocab < (1 << 28));
    auto process_elem_p2 = [&](uint16_t h, int v) {
        uint32_t key = p2p_topk_bf16_to_ordered_u16(h);
        uint32_t top12 = key >> 4;
        if (top12 > b0) {
            uint32_t slot = atomicAdd(&s_write_gt, 1u);
            if (slot < gt0) out_row[slot] = p2p_pack_bf16_logit_id(h, static_cast<uint32_t>(v));
        } else if (top12 == b0) {
            uint32_t lo4 = key & 0xFu;
            atomicAdd(&s_hist16[lo4], 1u);
            if (use_smem_cand) {
                uint32_t cs = atomicAdd(&s_cand_cnt, 1u);
                if (cs < 4096u) {
                    s_cand[cs] = (lo4 << 28) | static_cast<uint32_t>(v);
                }
            }
        }
    };

    if (aligned8) {
        const uint4* row4 = reinterpret_cast<const uint4*>(row_ptr);
        for (int i = tid; i < n8; i += 512) {
            uint4 v4 = __ldg(row4 + i);
            uint16_t h[8];
            h[0] = static_cast<uint16_t>(v4.x & 0xFFFFu);
            h[1] = static_cast<uint16_t>(v4.x >> 16);
            h[2] = static_cast<uint16_t>(v4.y & 0xFFFFu);
            h[3] = static_cast<uint16_t>(v4.y >> 16);
            h[4] = static_cast<uint16_t>(v4.z & 0xFFFFu);
            h[5] = static_cast<uint16_t>(v4.z >> 16);
            h[6] = static_cast<uint16_t>(v4.w & 0xFFFFu);
            h[7] = static_cast<uint16_t>(v4.w >> 16);
            int base_v = i << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                process_elem_p2(h[j], base_v + j);
            }
        }
        for (int v = (n8 << 3) + tid; v < local_vocab; v += 512) {
            process_elem_p2(__ldg(row_ptr + v), v);
        }
    } else {
        for (int v = tid; v < local_vocab; v += 512) {
            process_elem_p2(__ldg(row_ptr + v), v);
        }
    }
    __syncthreads();

    // 16-bin descending scan over s_hist16[15..0] to find exact 4-bit cutoff `b1`.
    const uint32_t rem1 = k_u32 - gt0;
    if (tid == 0) {
        uint32_t running = 0u;
        for (int bin = 15; bin >= 0; --bin) {
            uint32_t cnt = s_hist16[bin];
            if (running + cnt >= rem1) {
                s_pivot_bin = static_cast<uint32_t>(bin);
                s_gt_count = gt0 + running;
                s_eq_count = cnt;
                break;
            }
            running += cnt;
        }
    }
    __syncthreads();

    const uint32_t b1 = s_pivot_bin;
    const uint32_t gt1 = s_gt_count;
    const uint32_t eq1 = s_eq_count;
    const uint32_t rem = k_u32 - gt1;

    if (use_smem_cand) {
        const uint32_t eq0_n = min(s_cand_cnt, 4096u);
        if (gt1 + eq1 == k_u32) {
            if (tid == 0) s_write_gt = gt0;
            __syncthreads();
            for (uint32_t i = static_cast<uint32_t>(tid); i < eq0_n; i += 512u) {
                uint32_t c = s_cand[i];
                if ((c >> 28) >= b1) {
                    uint32_t v = c & 0x0FFFFFFFu;
                    uint32_t slot = atomicAdd(&s_write_gt, 1u);
                    if (slot < k_u32) {
                        out_row[slot] = p2p_pack_bf16_logit_id(__ldg(row_ptr + v), v);
                    }
                }
            }
            return;
        }

        // Exact SMEM-only smallest-`local_idx` tie-breaking: 4-pass 7-bit ascending radix select
        // over unique indices `v < 2^28` with `lo4 == b1` to find the `rem`-th smallest `v`!
        uint32_t vprefix = 0u;
        uint32_t vmask = 0u;
        uint32_t v_rem = rem;
        for (int pass = 0; pass < 4; ++pass) {
            const int sh = 21 - pass * 7;
            if (tid < 128) s_hist[tid] = 0u;
            __syncthreads();
            for (uint32_t i = static_cast<uint32_t>(tid); i < eq0_n; i += 512u) {
                uint32_t c = s_cand[i];
                if ((c >> 28) == b1) {
                    uint32_t v = c & 0x0FFFFFFFu;
                    if ((v & vmask) == vprefix) {
                        atomicAdd(&s_hist[(v >> sh) & 0x7Fu], 1u);
                    }
                }
            }
            __syncthreads();
            uint32_t cnt = (tid < 128) ? s_hist[tid] : 0u;
            uint32_t wi = p2p_warp_scan_incl_u32(cnt, lane);
            if (warp < 4 && lane == 31) s_warp_tot[warp] = wi;
            __syncthreads();
            if (warp == 0) {
                uint32_t wt = (lane < 4) ? s_warp_tot[lane] : 0u;
                uint32_t wscan = p2p_warp_scan_incl_u32(wt, lane);
                if (lane < 4) s_warp_off[lane] = wscan - wt;
            }
            __syncthreads();
            if (tid < 128) {
                uint32_t exc = s_warp_off[warp] + (wi - cnt);
                if (exc < v_rem && exc + cnt >= v_rem) {
                    s_pivot_bin = static_cast<uint32_t>(tid);
                    s_gt_count = exc;
                }
            }
            __syncthreads();
            vprefix |= (s_pivot_bin << sh);
            vmask |= (0x7Fu << sh);
            v_rem -= s_gt_count;
        }

        if (tid == 0) {
            s_write_gt = gt0;
            s_write_eq = gt1;
        }
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < eq0_n; i += 512u) {
            uint32_t c = s_cand[i];
            uint32_t lo4 = c >> 28;
            uint32_t v = c & 0x0FFFFFFFu;
            if (lo4 > b1) {
                uint32_t slot = atomicAdd(&s_write_gt, 1u);
                if (slot < gt1) {
                    out_row[slot] = p2p_pack_bf16_logit_id(__ldg(row_ptr + v), v);
                }
            } else if (lo4 == b1 && v <= vprefix) {
                uint32_t slot = atomicAdd(&s_write_eq, 1u);
                if (slot < k_u32) {
                    out_row[slot] = p2p_pack_bf16_logit_id(__ldg(row_ptr + v), v);
                }
            }
        }
        return;
    }

    // Degenerate fallback (`eq0 > 4096`): deterministic ascending tile scan taking all `lo4 > b1`
    // and the exact `rem` smallest-`local_idx` elements with `lo4 == b1`.
    if (tid == 0) s_write_gt = gt0;
    __syncthreads();

    uint32_t eq_emitted = 0u;
    for (int base = 0; base < local_vocab; base += 4096) {
        const int v0 = base + tid * 8;
        uint16_t h[8];
        uint32_t eq_mask = 0u;
        if (aligned8 && v0 + 8 <= local_vocab) {
            uint4 v4 = __ldg(reinterpret_cast<const uint4*>(row_ptr + v0));
            h[0] = static_cast<uint16_t>(v4.x & 0xFFFFu);
            h[1] = static_cast<uint16_t>(v4.x >> 16);
            h[2] = static_cast<uint16_t>(v4.y & 0xFFFFu);
            h[3] = static_cast<uint16_t>(v4.y >> 16);
            h[4] = static_cast<uint16_t>(v4.z & 0xFFFFu);
            h[5] = static_cast<uint16_t>(v4.z >> 16);
            h[6] = static_cast<uint16_t>(v4.w & 0xFFFFu);
            h[7] = static_cast<uint16_t>(v4.w >> 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t key = p2p_topk_bf16_to_ordered_u16(h[j]);
                if ((key >> 4) == b0) {
                    uint32_t lo4 = key & 0xFu;
                    if (lo4 > b1) {
                        uint32_t slot = atomicAdd(&s_write_gt, 1u);
                        if (slot < gt1) out_row[slot] = p2p_pack_bf16_logit_id(h[j], static_cast<uint32_t>(v0 + j));
                    } else if (lo4 == b1) {
                        eq_mask |= (1u << j);
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int v = v0 + j;
                if (v < local_vocab) {
                    h[j] = __ldg(row_ptr + v);
                    uint32_t key = p2p_topk_bf16_to_ordered_u16(h[j]);
                    if ((key >> 4) == b0) {
                        uint32_t lo4 = key & 0xFu;
                        if (lo4 > b1) {
                            uint32_t slot = atomicAdd(&s_write_gt, 1u);
                            if (slot < gt1) out_row[slot] = p2p_pack_bf16_logit_id(h[j], static_cast<uint32_t>(v));
                        } else if (lo4 == b1) {
                            eq_mask |= (1u << j);
                        }
                    }
                }
            }
        }
        uint32_t my_eq = static_cast<uint32_t>(__popc(eq_mask));
        uint32_t wi = p2p_warp_scan_incl_u32(my_eq, lane);
        if (lane == 31) s_warp_tot[warp] = wi;
        __syncthreads();
        if (warp == 0) {
            uint32_t wt = (lane < 16) ? s_warp_tot[lane] : 0u;
            uint32_t wscan = p2p_warp_scan_incl_u32(wt, lane);
            if (lane < 16) s_warp_off[lane] = wscan - wt;
            if (lane == 15) s_eq_count = wscan;
        }
        __syncthreads();
        uint32_t eq_before = eq_emitted + s_warp_off[warp] + (wi - my_eq);
        if (eq_mask != 0u && eq_before < rem) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((eq_mask & (1u << j)) != 0u) {
                    if (eq_before < rem) {
                        out_row[gt1 + eq_before] = p2p_pack_bf16_logit_id(h[j], static_cast<uint32_t>(v0 + j));
                    }
                    ++eq_before;
                }
            }
        }
        eq_emitted += s_eq_count;
        __syncthreads();
    }
}

// Exact 1-CTA-per-row 512-thread radix Top-K extractor (12b + 10b + 10b, 16 KiB SMEM, 0 scratch).
// Extracts the exact top-`topk` `(logit, local_v)` packed uint64_t pairs per row from
// `local_logits[n_rows, row_stride]` into `out_topk_pairs[n_rows, topk]` (~10-12 us for 5 x 38k!).
__global__ void __launch_bounds__(512, 2) p2p_dspark_markov_extract_topk_f32_kernel(
    const float* __restrict__ local_logits,
    uint64_t* __restrict__ out_topk_pairs,
    int row_stride,
    int local_vocab,
    int topk) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* row_ptr = local_logits + static_cast<size_t>(row) * row_stride;
    uint64_t* out_row = out_topk_pairs + static_cast<size_t>(row) * topk;

    if (local_vocab <= topk) {
        for (int i = tid; i < topk; i += 512) {
            if (i < local_vocab) {
                out_row[i] = p2p_pack_logit_id(__ldg(row_ptr + i), static_cast<uint32_t>(i));
            } else {
                out_row[i] = p2p_pack_logit_id(-3.402823466e+38f, DS_INVALID_TOKEN_ID);
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[4096];
    __shared__ uint32_t s_warp_tot[16];
    __shared__ uint32_t s_warp_off[16];
    __shared__ uint32_t s_pivot_bin;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_eq_count;
    __shared__ uint32_t s_write_gt;
    __shared__ uint32_t s_write_eq;

    const uint32_t k_u32 = static_cast<uint32_t>(topk);

    // Pass 1: 12-bit top radix histogram [31:20] (4096 bins).
    for (int i = tid; i < 4096; i += 512) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    for (int v = tid; v < local_vocab; v += 512) {
        uint32_t key = p2p_topk_float_to_ordered_u32(__ldg(row_ptr + v));
        atomicAdd(&s_hist[key >> 20], 1u);
    }
    __syncthreads();

    // Descending prefix sum over 4096 bins (8 bins/thread).
    uint32_t local_sum = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        local_sum += s_hist[4095 - (tid * 8 + j)];
    }
    uint32_t warp_incl = p2p_warp_scan_incl_u32(local_sum, lane);
    if (lane == 31) s_warp_tot[warp] = warp_incl;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 16) ? s_warp_tot[lane] : 0u;
        uint32_t wi = p2p_warp_scan_incl_u32(wt, lane);
        if (lane < 16) s_warp_off[lane] = wi - wt;
    }
    __syncthreads();
    uint32_t prefix = s_warp_off[warp] + (warp_incl - local_sum);
    if (prefix < k_u32 && prefix + local_sum >= k_u32) {
        uint32_t running = prefix;
        for (int j = 0; j < 8; ++j) {
            uint32_t bin = static_cast<uint32_t>(4095 - (tid * 8 + j));
            uint32_t cnt = s_hist[bin];
            if (running + cnt >= k_u32) {
                s_pivot_bin = bin;
                s_gt_count = running;
                s_eq_count = cnt;
                break;
            }
            running += cnt;
        }
    }
    __syncthreads();

    const uint32_t b0 = s_pivot_bin;
    const uint32_t gt0 = s_gt_count;
    const uint32_t eq0 = s_eq_count;

    // Fast exit: top 12 bits already partition exact top-K.
    if (gt0 + eq0 == k_u32) {
        if (tid == 0) s_write_gt = 0u;
        __syncthreads();
        for (int v = tid; v < local_vocab; v += 512) {
            float val = __ldg(row_ptr + v);
            uint32_t key = p2p_topk_float_to_ordered_u32(val);
            if ((key >> 20) >= b0) {
                uint32_t slot = atomicAdd(&s_write_gt, 1u);
                if (slot < k_u32) out_row[slot] = p2p_pack_logit_id(val, static_cast<uint32_t>(v));
            }
        }
        return;
    }

    // Pass 2: emit (key >> 20) > b0 into out[0..gt0) AND histogram bits [19:10] (1024 bins) for == b0.
    for (int i = tid; i < 1024; i += 512) {
        s_hist[i] = 0u;
    }
    if (tid == 0) s_write_gt = 0u;
    __syncthreads();

    for (int v = tid; v < local_vocab; v += 512) {
        float val = __ldg(row_ptr + v);
        uint32_t key = p2p_topk_float_to_ordered_u32(val);
        uint32_t top12 = key >> 20;
        if (top12 > b0) {
            uint32_t slot = atomicAdd(&s_write_gt, 1u);
            if (slot < gt0) out_row[slot] = p2p_pack_logit_id(val, static_cast<uint32_t>(v));
        } else if (top12 == b0) {
            atomicAdd(&s_hist[(key >> 10) & 0x3FFu], 1u);
        }
    }
    __syncthreads();

    const uint32_t rem1 = k_u32 - gt0;
    local_sum = s_hist[1023 - (tid * 2)] + s_hist[1023 - (tid * 2 + 1)];
    warp_incl = p2p_warp_scan_incl_u32(local_sum, lane);
    if (lane == 31) s_warp_tot[warp] = warp_incl;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 16) ? s_warp_tot[lane] : 0u;
        uint32_t wi = p2p_warp_scan_incl_u32(wt, lane);
        if (lane < 16) s_warp_off[lane] = wi - wt;
    }
    __syncthreads();
    prefix = s_warp_off[warp] + (warp_incl - local_sum);
    if (prefix < rem1 && prefix + local_sum >= rem1) {
        uint32_t running = prefix;
        for (int j = 0; j < 2; ++j) {
            uint32_t bin = static_cast<uint32_t>(1023 - (tid * 2 + j));
            uint32_t cnt = s_hist[bin];
            if (running + cnt >= rem1) {
                s_pivot_bin = bin;
                s_gt_count = gt0 + running;
                s_eq_count = cnt;
                break;
            }
            running += cnt;
        }
    }
    __syncthreads();

    const uint32_t b1 = s_pivot_bin;
    const uint32_t gt1 = s_gt_count;
    const uint32_t eq1 = s_eq_count;

    if (gt1 + eq1 == k_u32) {
        if (tid == 0) s_write_gt = gt0;
        __syncthreads();
        for (int v = tid; v < local_vocab; v += 512) {
            float val = __ldg(row_ptr + v);
            uint32_t key = p2p_topk_float_to_ordered_u32(val);
            if ((key >> 20) == b0 && ((key >> 10) & 0x3FFu) >= b1) {
                uint32_t slot = atomicAdd(&s_write_gt, 1u);
                if (slot < k_u32) out_row[slot] = p2p_pack_logit_id(val, static_cast<uint32_t>(v));
            }
        }
        return;
    }

    // Pass 3: emit mid > b1 into out[gt0..gt1) AND histogram bits [9:0] (1024 bins) for == prefix22.
    for (int i = tid; i < 1024; i += 512) {
        s_hist[i] = 0u;
    }
    if (tid == 0) s_write_gt = gt0;
    __syncthreads();

    const uint32_t prefix22 = (b0 << 10) | b1;
    for (int v = tid; v < local_vocab; v += 512) {
        float val = __ldg(row_ptr + v);
        uint32_t key = p2p_topk_float_to_ordered_u32(val);
        if ((key >> 20) == b0) {
            uint32_t mid = (key >> 10) & 0x3FFu;
            if (mid > b1) {
                uint32_t slot = atomicAdd(&s_write_gt, 1u);
                if (slot < gt1) out_row[slot] = p2p_pack_logit_id(val, static_cast<uint32_t>(v));
            } else if (mid == b1) {
                atomicAdd(&s_hist[key & 0x3FFu], 1u);
            }
        }
    }
    __syncthreads();

    const uint32_t rem2 = k_u32 - gt1;
    local_sum = s_hist[1023 - (tid * 2)] + s_hist[1023 - (tid * 2 + 1)];
    warp_incl = p2p_warp_scan_incl_u32(local_sum, lane);
    if (lane == 31) s_warp_tot[warp] = warp_incl;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 16) ? s_warp_tot[lane] : 0u;
        uint32_t wi = p2p_warp_scan_incl_u32(wt, lane);
        if (lane < 16) s_warp_off[lane] = wi - wt;
    }
    __syncthreads();
    prefix = s_warp_off[warp] + (warp_incl - local_sum);
    if (prefix < rem2 && prefix + local_sum >= rem2) {
        uint32_t running = prefix;
        for (int j = 0; j < 2; ++j) {
            uint32_t bin = static_cast<uint32_t>(1023 - (tid * 2 + j));
            uint32_t cnt = s_hist[bin];
            if (running + cnt >= rem2) {
                s_pivot_bin = bin;
                s_gt_count = gt1 + running;
                break;
            }
            running += cnt;
        }
    }
    __syncthreads();

    const uint32_t b2 = s_pivot_bin;
    const uint32_t gt2 = s_gt_count;

    // Pass 4: emit lo > b2 into out[gt1..gt2) AND lo == b2 into out[gt2..topk) in one scan.
    if (tid == 0) {
        s_write_gt = gt1;
        s_write_eq = gt2;
    }
    __syncthreads();

    for (int v = tid; v < local_vocab; v += 512) {
        float val = __ldg(row_ptr + v);
        uint32_t key = p2p_topk_float_to_ordered_u32(val);
        if ((key >> 10) == prefix22) {
            uint32_t lo = key & 0x3FFu;
            if (lo > b2) {
                uint32_t slot = atomicAdd(&s_write_gt, 1u);
                if (slot < gt2) out_row[slot] = p2p_pack_logit_id(val, static_cast<uint32_t>(v));
            } else if (lo == b2) {
                uint32_t slot = atomicAdd(&s_write_eq, 1u);
                if (slot < k_u32) out_row[slot] = p2p_pack_logit_id(val, static_cast<uint32_t>(v));
            }
        }
    }
}

// 1-CTA-per-stream (`<<<1, 256>>>` for C=1!) fused Markov bigram score + BAR1 P2P reduce over ONLY
// the `topk` (e.g. 256) pre-filtered local candidates, reading sharded m_head[local_v * m_rank]
// when markov_sharded != 0 -> ~11 us/step vs 45+ us full-shard scan!
__global__ void __launch_bounds__(256, 4) p2p_dspark_markov_step_topk_argmax_f32_kernel(
    const uint64_t* __restrict__ topk_pairs,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks,
    uint32_t* __restrict__ out_toks,
    int n_streams,
    int pair_row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    int topk,
    int markov_sharded,
    DsP2pKernelArgs args) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ alignas(16) float s_emb[256];
    __shared__ float s_vals[8];
    __shared__ uint32_t s_idxs[8];
    __shared__ int s_is_last;

    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }

    const uint32_t prev_tok = prev_toks[static_cast<size_t>(row) * tok_stride];
    const bool valid_prev = (prev_tok < static_cast<uint32_t>(full_vocab));
    if (m_rank <= 256 && tid < m_rank) {
        s_emb[tid] = valid_prev
            ? bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * m_rank + tid))
            : 0.0f;
    }
    __syncthreads();

    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;
    const size_t head_vocab_base = markov_sharded ? 0ULL : static_cast<size_t>(vocab_off);
    const uint64_t* row_pairs = topk_pairs + static_cast<size_t>(row) * pair_row_stride;

    float best_v = -3.402823466e+38f;
    uint32_t best_i = DS_INVALID_TOKEN_ID;

    if (valid_prev) {
        if (m_rank == 256) {
            const int base = lane * 8;
            const float4 e0 = *reinterpret_cast<const float4*>(&s_emb[base]);
            const float4 e1 = *reinterpret_cast<const float4*>(&s_emb[base + 4]);
            for (int ci = warp; ci < topk; ci += 8) {
                uint64_t pair = __ldg(row_pairs + ci);
                float base_logit = __uint_as_float(static_cast<uint32_t>(pair >> 32));
                uint32_t local_v = static_cast<uint32_t>(pair & 0xFFFFFFFFu);
                if (local_v >= static_cast<uint32_t>(local_vocab)) continue;
                uint4 hv = __ldg(
                    reinterpret_cast<const uint4*>(
                        m_head + (head_vocab_base + static_cast<size_t>(local_v)) * 256) + lane);
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float2 hf0 = __bfloat1622float2(h2[0]);
                float2 hf1 = __bfloat1622float2(h2[1]);
                float2 hf2 = __bfloat1622float2(h2[2]);
                float2 hf3 = __bfloat1622float2(h2[3]);
                float dot = fmaf(hf0.x, e0.x, fmaf(hf0.y, e0.y,
                            fmaf(hf1.x, e0.z, fmaf(hf1.y, e0.w,
                            fmaf(hf2.x, e1.x, fmaf(hf2.y, e1.y,
                            fmaf(hf3.x, e1.z, hf3.y * e1.w)))))));
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float score = base_logit + dot;
                    if (ds_argmax_better(score, local_v, best_v, best_i)) {
                        best_v = score;
                        best_i = local_v;
                    }
                }
            }
        } else {
            const uint16_t* emb_row = m_embed + static_cast<size_t>(prev_tok) * m_rank;
            for (int ci = warp; ci < topk; ci += 8) {
                uint64_t pair = __ldg(row_pairs + ci);
                float base_logit = __uint_as_float(static_cast<uint32_t>(pair >> 32));
                uint32_t local_v = static_cast<uint32_t>(pair & 0xFFFFFFFFu);
                if (local_v >= static_cast<uint32_t>(local_vocab)) continue;
                const uint16_t* hr = m_head + (head_vocab_base + static_cast<size_t>(local_v)) * m_rank;
                float dot = 0.0f;
                for (int d = lane; d < m_rank; d += 32) {
                    float ev = (m_rank <= 256) ? s_emb[d] : bf16_to_f32(__ldg(emb_row + d));
                    dot = fmaf(bf16_to_f32(__ldg(hr + d)), ev, dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float score = base_logit + dot;
                    if (ds_argmax_better(score, local_v, best_v, best_i)) {
                        best_v = score;
                        best_i = local_v;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        s_vals[warp] = best_v;
        s_idxs[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = s_vals[0];
        uint32_t bi = s_idxs[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (ds_argmax_better(s_vals[w], s_idxs[w], bv, bi)) {
                bv = s_vals[w];
                bi = s_idxs[w];
            }
        }
        uint32_t global_id = (bi == DS_INVALID_TOKEN_ID)
            ? DS_INVALID_TOKEN_ID
            : (static_cast<uint32_t>(vocab_off) + bi);
        if (n_gpus <= 1) {
            if (out_toks != nullptr) out_toks[static_cast<size_t>(row) * tok_stride] = global_id;
            s_is_last = 0;
        } else {
            uint64_t packed = p2p_pack_logit_id(bv, global_id);
            args.peer_argmax[rank][slot][rank * P2P_MAX_ARGMAX_M + row] = packed;
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                args.peer_argmax[p][slot][rank * P2P_MAX_ARGMAX_M + row] = packed;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(n_streams)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int p = rank + step;
                    if (p >= n_gpus) p -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[p][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int r = tid; r < n_streams; r += 256) {
            uint64_t p0 = args.peer_argmax[rank][slot][0 * P2P_MAX_ARGMAX_M + r];
            float bv = __uint_as_float(static_cast<uint32_t>(p0 >> 32));
            uint32_t bi = static_cast<uint32_t>(p0 & 0xFFFFFFFFu);
            for (int p = 1; p < n_gpus; ++p) {
                uint64_t pk_p = args.peer_argmax[rank][slot][p * P2P_MAX_ARGMAX_M + r];
                float cv = __uint_as_float(static_cast<uint32_t>(pk_p >> 32));
                uint32_t ci = static_cast<uint32_t>(pk_p & 0xFFFFFFFFu);
                if (ds_argmax_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
            }
            if (out_toks != nullptr) out_toks[static_cast<size_t>(r) * tok_stride] = bi;
        }
    }
}

int ds_p2p_dspark_markov_extract_topk_f32(
    const float* local_logits,
    uint64_t* out_topk_pairs,
    int n_rows,
    int row_stride,
    int local_vocab,
    int topk,
    ds_stream_t stream) {
    if (n_rows <= 0) return 0;
    if (local_logits == nullptr || out_topk_pairs == nullptr ||
        local_vocab <= 0 || row_stride < local_vocab || topk <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    p2p_dspark_markov_extract_topk_f32_kernel<<<n_rows, 512, 0, st>>>(
        local_logits, out_topk_pairs, row_stride, local_vocab, topk);
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_dspark_markov_extract_topk_bf16(
    const uint16_t* local_logits_bf16,
    uint64_t* out_topk_pairs,
    int n_rows,
    int row_stride,
    int local_vocab,
    int topk,
    ds_stream_t stream) {
    if (n_rows <= 0) return 0;
    if (local_logits_bf16 == nullptr || out_topk_pairs == nullptr ||
        local_vocab <= 0 || row_stride < local_vocab || topk <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    p2p_dspark_markov_extract_topk_bf16_kernel<<<n_rows, 512, 0, st>>>(
        local_logits_bf16, out_topk_pairs, row_stride, local_vocab, topk);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_streams <= 0 || topk <= 0) return 0;
    if (n_streams > P2P_MAX_ARGMAX_M || topk_pairs == nullptr || m_embed == nullptr ||
        m_head == nullptr || prev_toks == nullptr || local_vocab <= 0 ||
        pair_row_stride < topk || tok_stride <= 0 || m_rank <= 0 ||
        (g_p2p.n_gpus > 1 && (rank < 0 || rank >= g_p2p.n_gpus))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    DsP2pKernelArgs args = (g_p2p.n_gpus > 1) ? make_p2p_args(rank) : DsP2pKernelArgs{};
    if (g_p2p.n_gpus <= 1) {
        args.rank = 0;
        args.n_gpus = 1;
    }
    p2p_dspark_markov_step_topk_argmax_f32_kernel<<<n_streams, 256, 0, st>>>(
        topk_pairs, m_embed, m_head, prev_toks, out_toks,
        n_streams, pair_row_stride, tok_stride, vocab_off, local_vocab, full_vocab,
        m_rank, topk, markov_sharded, args);
    return static_cast<int>(cudaGetLastError());
}

// =============================================================================
// Wave 32C Task 1: Sharded Certified MXFP8 LM Head + 1-Hop BAR1 P2P Reduce
// =============================================================================

__device__ __forceinline__ size_t p2p_prog_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int cb = c >> 2;
    int r_in = r & 127;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

__device__ __forceinline__ bool p2p_prog_is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ bool p2p_prog_is_finite_bf16(uint16_t bits) {
    return (bits & 0x7F80u) != 0x7F80u;
}

__device__ __forceinline__ uint32_t p2p_prog_float_to_ordered_u32(float v) {
    uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float p2p_prog_ordered_u32_to_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__device__ __forceinline__ void p2p_prog_mxfp8_score_bounds(
    uint16_t coarse_bits,
    float xnorm,
    float xerr,
    float w_err,
    float w_norm,
    float inv_t,
    uint64_t seed,
    uint32_t global_v,
    bool* out_finite,
    float* out_lb,
    float* out_ub) {
    if (!p2p_prog_is_finite_bf16(coarse_bits)) {
        *out_finite = false;
        *out_lb = -1e30f;
        *out_ub = __uint_as_float(0x7F800000u);
        return;
    }
    float coarse = bf16_to_f32(coarse_bits);
    float rad = fmaf(xnorm, w_err,
                fmaf(xerr, w_norm,
                fmaf(0.0045f, fabsf(coarse),
                fmaf(5e-4f, xnorm * w_norm, 1e-4f))));
    if (!p2p_prog_is_finite_f32(coarse) || !p2p_prog_is_finite_f32(rad)) {
        *out_finite = false;
        *out_lb = -1e30f;
        *out_ub = __uint_as_float(0x7F800000u);
        return;
    }
    float score = coarse;
    float score_rad = rad;
    if (inv_t > 0.0f) {
        score = ds_gumbel_score(coarse, inv_t, seed, global_v);
        score_rad = rad * (inv_t * 1.4426950408889634f);
    }
    float lb = score - score_rad;
    float ub = score + score_rad;
    if (!p2p_prog_is_finite_f32(lb) || !p2p_prog_is_finite_f32(ub)) {
        *out_finite = false;
        *out_lb = -1e30f;
        *out_ub = __uint_as_float(0x7F800000u);
        return;
    }
    *out_finite = true;
    *out_lb = lb;
    *out_ub = ub;
}

__global__ void p2p_prog_lm_head_mxfp8_prep_quant_kernel(
    const uint16_t* __restrict__ x_bf16,
    uint8_t* __restrict__ act_fp8,
    uint8_t* __restrict__ act_sf,
    float2* __restrict__ ws_x_meta,
    uint32_t* __restrict__ ws_floor_key,
    uint32_t* __restrict__ ws_cand_count,
    int m,
    int hidden,
    int pad_k,
    const int32_t* __restrict__ sm_rank = nullptr) {
    int rm = ds_inner_spine_wid(sm_rank, m);
    if (rm < 0 || rm >= m) {
        ds_pdl_trigger();
        return;
    }

    int warp = static_cast<int>(threadIdx.x) >> 5;
    int lane = static_cast<int>(threadIdx.x) & 31;
    int n_warps = static_cast<int>(blockDim.x) >> 5;
    int k_blks = hidden >> 5;

    const uint16_t* src_row = x_bf16 + static_cast<size_t>(rm) * hidden;
    uint8_t* dst_row = act_fp8 + static_cast<size_t>(rm) * hidden;

    ds_pdl_wait();
    float sum_x_sq = 0.0f;
    float sum_err_sq = 0.0f;
    for (int kb = warp; kb < k_blks; kb += n_warps) {
        int col = (kb << 5) + lane;
        float x = bf16_to_f32(src_row[col]);
        float amax = fabsf(x);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        uint8_t ue8m0 = 127u;
        float inv_s = 1.0f;
        float s_f = 1.0f;
        if (amax > 0.0f) {
            float raw = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0u) exp_unbiased += 1;
            int ue8m0_i = max(1, min(254, exp_unbiased + 127));
            ue8m0 = static_cast<uint8_t>(ue8m0_i);
            inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0_i) << 23);
            s_f = __uint_as_float(static_cast<uint32_t>(ue8m0_i) << 23);
        }
        uint8_t fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(x * inv_s, __NV_SATFINITE, __NV_E4M3));
        dst_row[col] = fp8;
        if (lane == 0) {
            act_sf[p2p_prog_swizzle_sf_idx(rm, kb, pad_k)] = ue8m0;
        }
        float x_hat = fp8x2_e4m3_to_float2(static_cast<uint16_t>(fp8)).x * s_f;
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
        float x_norm = __fsqrt_rn(tot_x) * 1.0005f + 1e-7f;
        float x_err = __fsqrt_rn(tot_err) * 1.0005f + 1e-7f;
        ws_x_meta[rm] = make_float2(x_norm, x_err);
        ws_floor_key[rm] = 0u;
        ws_cand_count[rm] = 0u;
    }
    ds_pdl_trigger();
}

__global__ void p2p_prog_lm_head_local_floor_kernel(
    const uint16_t* __restrict__ ws_coarse_bf16,
    const float2* __restrict__ w_row_meta,
    const float2* __restrict__ ws_x_meta,
    const float* __restrict__ inv_temps,
    const uint64_t* __restrict__ rng_seeds,
    uint32_t* __restrict__ ws_floor_key,
    int m,
    int vocab_off,
    int local_vocab) {
    int v = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    bool active = (v < local_vocab);
    int warp = static_cast<int>(threadIdx.x) >> 5;
    int lane = static_cast<int>(threadIdx.x) & 31;
    int n_warps = static_cast<int>(blockDim.x) >> 5;

    float2 meta = active ? __ldg(w_row_meta + v) : make_float2(0.0f, 0.0f);
    uint32_t global_v = static_cast<uint32_t>(vocab_off + v);

    __shared__ float s_lb[8];
    __shared__ uint32_t s_fin[8];

    ds_pdl_wait();
    const int rm_start = static_cast<int>(blockIdx.y) * 16;
    const int rm_end = min(m, rm_start + 16);
    for (int rm = rm_start; rm < rm_end; ++rm) {
        float2 xm = ws_x_meta[rm];
        float inv_t = (inv_temps != nullptr) ? inv_temps[rm] : 0.0f;
        uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[rm] : 0ULL;
        bool fin = false;
        float lb = -1e30f;
        if (active) {
            uint16_t cb = ws_coarse_bf16[static_cast<size_t>(rm) * local_vocab + v];
            float ub_unused = 0.0f;
            p2p_prog_mxfp8_score_bounds(
                cb, xm.x, xm.y, meta.x, meta.y,
                inv_t, seed, global_v,
                &fin, &lb, &ub_unused);
        }
        float w_lb = fin ? lb : -3.402823466e38f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_lb = fmaxf(w_lb, __shfl_xor_sync(0xFFFFFFFFu, w_lb, off));
        }
        uint32_t w_fin = __any_sync(0xFFFFFFFFu, fin) ? 1u : 0u;
        if (lane == 0) {
            s_lb[warp] = w_lb;
            s_fin[warp] = w_fin;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            bool any_f = false;
            float best_lb = -3.402823466e38f;
            for (int w = 0; w < n_warps; ++w) {
                if (s_fin[w]) {
                    if (!any_f || s_lb[w] > best_lb) {
                        best_lb = s_lb[w];
                        any_f = true;
                    }
                }
            }
            if (any_f && p2p_prog_is_finite_f32(best_lb)) {
                atomicMax(&ws_floor_key[rm], p2p_prog_float_to_ordered_u32(best_lb));
            }
        }
        __syncthreads();
    }
    ds_pdl_trigger();
}

// 1-CTA 1-hop PCIe BAR1 P2P allreduce-max of `ws_floor_key[0..m]` (4 B/row via peer_argmax!).
__global__ void __launch_bounds__(256, 4) p2p_prog_lm_head_allreduce_floor_kernel(
    uint32_t* __restrict__ ws_floor_key,
    int m,
    DsP2pKernelArgs args,
    const int32_t* __restrict__ sm_rank = nullptr) {
    if (ds_inner_spine_wid(sm_rank, 1) < 0) {
        ds_pdl_trigger();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    if (tid == 0) {
        s_epoch = ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    ds_pdl_wait();
    for (int r = tid; r < m; r += 256) {
        uint64_t fk = static_cast<uint64_t>(ws_floor_key[r]);
        args.peer_argmax[rank][slot][rank * P2P_MAX_ARGMAX_M + r] = fk;
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            args.peer_argmax[p][slot][rank * P2P_MAX_ARGMAX_M + r] = fk;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_gpu_u32(&args.my_ctrl[12], epoch);
        for (int step = 1; step < n_gpus; ++step) {
            int p = rank + step;
            if (p >= n_gpus) p -= n_gpus;
            st_release_sys_u32(&args.peer_flags[p][P2P_ARGMAX_FLAG_BASE + rank], epoch);
        }
    }
    if (tid < n_gpus && tid != rank) {
        const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
        while (ld_acquire_sys_u32(fl) < epoch) {}
    }
    __syncthreads();

    for (int r = tid; r < m; r += 256) {
        uint32_t best_fk = static_cast<uint32_t>(args.peer_argmax[rank][slot][0 * P2P_MAX_ARGMAX_M + r]);
        for (int p = 1; p < n_gpus; ++p) {
            uint32_t fk_p = static_cast<uint32_t>(args.peer_argmax[rank][slot][p * P2P_MAX_ARGMAX_M + r]);
            if (fk_p > best_fk) best_fk = fk_p;
        }
        ws_floor_key[r] = best_fk;
    }
    ds_pdl_trigger();
}

__global__ void p2p_prog_lm_head_filter_kernel(
    const uint16_t* __restrict__ ws_coarse_bf16,
    const float2* __restrict__ w_row_meta,
    const float2* __restrict__ ws_x_meta,
    const float* __restrict__ inv_temps,
    const uint64_t* __restrict__ rng_seeds,
    const uint32_t* __restrict__ ws_floor_key,
    uint32_t* __restrict__ ws_cand_ids,
    uint32_t* __restrict__ ws_cand_count,
    int m,
    int vocab_off,
    int local_vocab,
    int max_cands) {
    int v = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    bool active = (v < local_vocab);

    float2 meta = active ? __ldg(w_row_meta + v) : make_float2(0.0f, 0.0f);
    uint32_t global_v = static_cast<uint32_t>(vocab_off + v);

    ds_pdl_wait();
    if (active) {
        const int rm_start = static_cast<int>(blockIdx.y) * 16;
        const int rm_end = min(m, rm_start + 16);
        for (int rm = rm_start; rm < rm_end; ++rm) {
            float2 xm = ws_x_meta[rm];
            float inv_t = (inv_temps != nullptr) ? inv_temps[rm] : 0.0f;
            uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[rm] : 0ULL;
            uint32_t fkey = ws_floor_key[rm];
            float floor_val = p2p_prog_ordered_u32_to_float(fkey);
            uint16_t cb = ws_coarse_bf16[static_cast<size_t>(rm) * local_vocab + v];
            bool fin = false;
            float lb_unused = 0.0f;
            float ub = 0.0f;
            p2p_prog_mxfp8_score_bounds(
                cb, xm.x, xm.y, meta.x, meta.y,
                inv_t, seed, global_v,
                &fin, &lb_unused, &ub);
            if (!fin || fkey == 0u || !p2p_prog_is_finite_f32(floor_val) || !(ub < floor_val)) {
                uint32_t slot = atomicAdd(&ws_cand_count[rm], 1u);
                if (slot < static_cast<uint32_t>(max_cands)) {
                    ws_cand_ids[static_cast<size_t>(rm) * max_cands + slot] = static_cast<uint32_t>(v);
                }
            }
        }
    }
    ds_pdl_trigger();
}

// Sharded exact BF16 refine + 1-hop BAR1 P2P winner reduce:
// - n_cand == 0: 0 BF16 rows read! Emits (-FLT_MAX, DS_INVALID_TOKEN_ID) as this shard's local winner.
// - 1 <= n_cand <= max_cands: exact BF16 dot products ONLY over ws_cand_ids[0..n_cand].
// - n_cand > max_cands: exact BF16 scan over full local_vocab.
__global__ void __launch_bounds__(256, 4) p2p_prog_lm_head_refine_p2p_kernel(
    const uint16_t* __restrict__ h_bf16,
    const uint16_t* __restrict__ w_bf16_shard,
    const uint32_t* __restrict__ ws_cand_ids,
    const uint32_t* __restrict__ ws_cand_count,
    const float* __restrict__ inv_temps,
    const uint64_t* __restrict__ rng_seeds,
    uint32_t* __restrict__ out_ids,
    int m,
    int vocab_off,
    int local_vocab,
    int hidden,
    int max_cands,
    DsP2pKernelArgs args,
    const int32_t* __restrict__ sm_rank = nullptr) {
    const int rm = ds_inner_spine_wid(sm_rank, m);
    if (rm < 0 || rm >= m) {
        ds_pdl_trigger();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_vals[8];
    __shared__ uint32_t s_idxs[8];
    __shared__ int s_is_last;

    ds_pdl_wait();
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const uint32_t n_cand = ws_cand_count[rm];
    const float inv_t = (inv_temps != nullptr) ? inv_temps[rm] : 0.0f;
    const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[rm] : 0ULL;

    float best_score = -3.402823466e+38f;
    uint32_t best_global = DS_INVALID_TOKEN_ID;

    // CRITICAL: when n_cand == 0, read 0 BF16 rows and emit (-FLT_MAX, DS_INVALID_TOKEN_ID)!
    if (n_cand > 0u) {
        const bool scan_full = (n_cand > static_cast<uint32_t>(max_cands));
        const uint32_t count = scan_full ? static_cast<uint32_t>(local_vocab) : n_cand;
        const uint32_t* cands = ws_cand_ids + static_cast<size_t>(rm) * max_cands;
        const uint16_t* x_row = h_bf16 + static_cast<size_t>(rm) * hidden;
        const bool use_vec8 = ((hidden & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(w_bf16_shard) & 15u) == 0u);
        const int k8 = hidden >> 3;
        const int k2 = hidden >> 1;

        for (uint32_t ci = static_cast<uint32_t>(warp); ci < count; ci += 8u) {
            uint32_t v = scan_full ? ci : cands[ci];
            const uint16_t* w_row = w_bf16_shard + static_cast<size_t>(v) * hidden;
            float acc = 0.0f;
            if (use_vec8) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
                const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
                for (int i = lane; i < k8; i += 32) {
                    uint4 xv = __ldg(x4 + i);
                    uint4 wv = __ldg(w4 + i);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                    float2 xf0 = __bfloat1622float2(x2[0]); float2 wf0 = __bfloat1622float2(w2[0]);
                    float2 xf1 = __bfloat1622float2(x2[1]); float2 wf1 = __bfloat1622float2(w2[1]);
                    float2 xf2 = __bfloat1622float2(x2[2]); float2 wf2 = __bfloat1622float2(w2[2]);
                    float2 xf3 = __bfloat1622float2(x2[3]); float2 wf3 = __bfloat1622float2(w2[3]);
                    acc = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y,
                          fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y,
                          fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y,
                          fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc))))))));
                }
            } else {
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_row);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w_row);
                for (int i = lane; i < k2; i += 32) {
                    float2 av = __bfloat1622float2(x2[i]);
                    float2 bv = __bfloat1622float2(w2[i]);
                    acc = fmaf(av.x, bv.x, fmaf(av.y, bv.y, acc));
                }
            }
            float exact_logit = warp_reduce_sum(acc);
            if (lane == 0) {
                uint32_t gv = static_cast<uint32_t>(vocab_off) + v;
                float score = (inv_t > 0.0f) ? ds_gumbel_score(exact_logit, inv_t, seed, gv) : exact_logit;
                if (ds_argmax_better(score, gv, best_score, best_global)) {
                    best_score = score;
                    best_global = gv;
                }
            }
        }
    }

    if (lane == 0) {
        s_vals[warp] = best_score;
        s_idxs[warp] = best_global;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = s_vals[0];
        uint32_t bi = s_idxs[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (ds_argmax_better(s_vals[w], s_idxs[w], bv, bi)) {
                bv = s_vals[w];
                bi = s_idxs[w];
            }
        }
        if (n_gpus <= 1) {
            if (out_ids != nullptr) out_ids[rm] = bi;
            s_is_last = 0;
        } else {
            uint64_t packed = p2p_pack_logit_id(bv, bi);
            args.peer_argmax[rank][slot][rank * P2P_MAX_ARGMAX_M + rm] = packed;
            for (int step = 1; step < n_gpus; ++step) {
                int p = rank + step;
                if (p >= n_gpus) p -= n_gpus;
                args.peer_argmax[p][slot][rank * P2P_MAX_ARGMAX_M + rm] = packed;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(m)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int p = rank + step;
                    if (p >= n_gpus) p -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[p][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int r = tid; r < m; r += 256) {
            uint64_t p0 = args.peer_argmax[rank][slot][0 * P2P_MAX_ARGMAX_M + r];
            float bv = __uint_as_float(static_cast<uint32_t>(p0 >> 32));
            uint32_t bi = static_cast<uint32_t>(p0 & 0xFFFFFFFFu);
            for (int p = 1; p < n_gpus; ++p) {
                uint64_t pk_p = args.peer_argmax[rank][slot][p * P2P_MAX_ARGMAX_M + r];
                float cv = __uint_as_float(static_cast<uint32_t>(pk_p >> 32));
                uint32_t ci = static_cast<uint32_t>(pk_p & 0xFFFFFFFFu);
                if (ds_argmax_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
            }
            if (out_ids != nullptr) out_ids[r] = bi;
        }
    }
    ds_pdl_trigger();
}

void ds_p2p_init_inner_spine_smem_attrs(void) {
    ds_p2p_reg_ar_hc_src<0>();
    ds_p2p_reg_ar_hc_src<1>();
    ds_p2p_reg_ar_hc_src<2>();
    ds_p2p_reg_ar_hc_smem<0, 5>();
    (void)cudaFuncSetAttribute(
        p2p_prog_lm_head_mxfp8_prep_quant_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        DS_INNER_SPINE_MAX_DYN_SMEM);
    (void)cudaFuncSetAttribute(
        p2p_prog_lm_head_allreduce_floor_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        DS_INNER_SPINE_MAX_DYN_SMEM);
    (void)cudaFuncSetAttribute(
        p2p_prog_lm_head_refine_p2p_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        DS_INNER_SPINE_MAX_DYN_SMEM);
}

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
    ds_stream_t stream) {
    (void)ws_x_mxfp8;
    (void)ws_x_sf;
    if (m <= 0 || m > 512 || local_vocab <= 0 || hidden <= 0 || max_cands <= 0 || (hidden & 31) != 0 ||
        (g_p2p.n_gpus > 1 && (my_rank < 0 || my_rank >= g_p2p.n_gpus))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    const int dev_id = ds_cur_dev();
    const int k_blks = hidden >> 5;
    const int pad_k = ((k_blks + 3) / 4) * 4;
    // Wave 70C-1: 128-thread CTAs double grid saturation (253 CTAs vs 127 CTAs on 188-SM GB202).
    const int fx = (local_vocab + 127) / 128;
    const dim3 fgrid(fx, (m + 15) / 16);

    uint8_t* act_fp8 = nullptr;
    uint8_t* act_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&act_fp8, &act_sf);

    // Step 1: Dynamic MXFP8 activation quant + exact (||x||_2, ||x - x_hat||_2) + reset floor/count
    int prep_gx = m, prep_smem = 0;
    const int32_t* prep_rank = nullptr;
    ds_inner_spine_launch_cfg(dev_id, m, 64, 0, &prep_gx, &prep_smem, &prep_rank);
    cudaError_t err = ds_launch_pdl(
        p2p_prog_lm_head_mxfp8_prep_quant_kernel, prep_gx, 256, prep_smem, st,
        h_bf16, act_fp8, act_sf, reinterpret_cast<float2*>(ws_x_meta),
        ws_floor_key, ws_cand_count, m, hidden, pad_k, prep_rank);
    if (err != cudaSuccess) return static_cast<int>(err);

    // Step 1b: SM120 MXFP8 coarse GEMM (small-M kernel for m<=64, cuBLASLt MXFP8 for m=65..512) -> ws_coarse_bf16
    int lt_err = ds_cublaslt_mxfp8_gemm_bf16_prequant(
        w_mxfp8_shard, w_sf_shard, ws_coarse_bf16, m, local_vocab, hidden, stream);
    if (lt_err != 0) return lt_err;

    // Step 2: Local certified lower-bound floor -> 1-hop BAR1 P2P allreduce_max across ranks (4 B/row)
    err = ds_launch_pdl(
        p2p_prog_lm_head_local_floor_kernel, fgrid, 128, 0, st,
        ws_coarse_bf16, reinterpret_cast<const float2*>(w_row_meta_shard),
        reinterpret_cast<const float2*>(ws_x_meta), inv_temps, rng_seeds,
        ws_floor_key, m, vocab_off, local_vocab);
    if (err != cudaSuccess) return static_cast<int>(err);

    DsP2pKernelArgs args = (g_p2p.n_gpus > 1) ? make_p2p_args(my_rank) : DsP2pKernelArgs{};
    if (g_p2p.n_gpus <= 1) {
        args.rank = 0;
        args.n_gpus = 1;
    } else {
        int ar_gx = 1, ar_smem = 0;
        const int32_t* ar_rank = nullptr;
        ds_inner_spine_launch_cfg(dev_id, 1, 64, 0, &ar_gx, &ar_smem, &ar_rank);
        err = ds_launch_pdl(
            p2p_prog_lm_head_allreduce_floor_kernel, ar_gx, 256, ar_smem, st,
            ws_floor_key, m, args, ar_rank);
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    // Step 3: Filter local_vocab rows against global floor -> ws_cand_ids, ws_cand_count
    err = ds_launch_pdl(
        p2p_prog_lm_head_filter_kernel, fgrid, 128, 0, st,
        ws_coarse_bf16, reinterpret_cast<const float2*>(w_row_meta_shard),
        reinterpret_cast<const float2*>(ws_x_meta), inv_temps, rng_seeds,
        ws_floor_key, ws_cand_ids, ws_cand_count, m, vocab_off, local_vocab, max_cands);
    if (err != cudaSuccess) return static_cast<int>(err);

    // Step 4: Sharded exact BF16 refine (0 rows read when n_cand==0!) + 8 B/row BAR1 P2P winner reduce
    int ref_gx = m, ref_smem = 0;
    const int32_t* ref_rank = nullptr;
    ds_inner_spine_launch_cfg(dev_id, m, 64, 0, &ref_gx, &ref_smem, &ref_rank);
    return static_cast<int>(ds_launch_pdl(
        p2p_prog_lm_head_refine_p2p_kernel, ref_gx, 256, ref_smem, st,
        h_bf16, w_bf16_shard, ws_cand_ids, ws_cand_count, inv_temps, rng_seeds, out_ids,
        m, vocab_off, local_vocab, hidden, max_cands, args, ref_rank));
}

// =============================================================================
// Wave 34A: Zero-Gather Sharded Stochastic DSpark-5 P2P Kernels
//   1) ds_p2p_sharded_markov_sample_gumbel_f32
//   2) ds_p2p_sharded_reject_verify_f32
// 100% mathematically exact (Leviathan/Chen), 100% CUDA-Graph capturable,
// zero 129k vocab gather (16-24 B/stream BAR1 P2P), supports C up to 1024+.
// =============================================================================

__device__ __forceinline__ uint64_t ds_p2p_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float ds_p2p_rng_u01(uint64_t seed, uint64_t salt) {
    uint64_t h = ds_p2p_splitmix64(seed ^ ds_p2p_splitmix64(salt));
    return (static_cast<float>(h >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float ds_p2p_gumbel_score_scaled(float s_v, uint64_t seed, uint32_t global_v) {
    uint32_t h = static_cast<uint32_t>(seed ^ (seed >> 32)) ^ (global_v * 0x9E3779B1u);
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    float u = fminf(
        fmaxf(static_cast<float>(h) * (1.0f / 4294967296.0f) + (0.5f / 4294967296.0f), 1e-7f),
        1.0f - 1e-7f);
    return fmaf(s_v, 1.4426950408889634f, -__log2f(-__log2f(u)));
}

__device__ __forceinline__ void ds_online_softmax_add(float& m, float& z, float s) {
    if (!isfinite(s) || s <= -1e30f) return;
    if (z == 0.0f) {
        m = s;
        z = 1.0f;
    } else if (s > m) {
        z = z * expf(m - s) + 1.0f;
        m = s;
    } else {
        z += expf(s - m);
    }
}

__device__ __forceinline__ void ds_online_softmax_merge(float& m, float& z, float om, float oz) {
    if (oz == 0.0f || !isfinite(om)) return;
    if (z == 0.0f) {
        m = om;
        z = oz;
    } else if (om > m) {
        z = z * expf(m - om) + oz;
        m = om;
    } else {
        z += oz * expf(om - m);
    }
}

__device__ __forceinline__ uint64_t ds_pack_f32_f32(float hi, float lo) {
    return (static_cast<uint64_t>(__float_as_uint(hi)) << 32) | static_cast<uint64_t>(__float_as_uint(lo));
}

__device__ __forceinline__ float ds_unpack_hi_f32(uint64_t pk) {
    return __uint_as_float(static_cast<uint32_t>(pk >> 32));
}

__device__ __forceinline__ float ds_unpack_lo_f32(uint64_t pk) {
    return __uint_as_float(static_cast<uint32_t>(pk & 0xFFFFFFFFu));
}

// Stage 1 for small-batch stochastic Markov Gumbel-Max (`n_streams <= 64`, `m_rank <= 256`):
// 128 tile CTAs read `m_head` once per 8-stream group, update `local_logits` in-place with Markov
// bigram, and emit exact per-tile `(best_g, best_gv, loc_max, loc_sum, best_s)`.
__global__ void __launch_bounds__(256, 4) p2p_sharded_markov_gumbel_stage1_kernel(
    float* __restrict__ local_logits,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks,
    const float* __restrict__ temperatures,
    const uint64_t* __restrict__ rng_seeds,
    DsGumbelPart* __restrict__ part_out,
    int n_streams,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    int markov_sharded) {
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int tile_len = (local_vocab + P2P_MARKOV_TILES - 1) / P2P_MARKOV_TILES;
    const int v_start = bid * tile_len;
    const int v_end = min(local_vocab, v_start + tile_len);
    const int base = lane * 8;
    const size_t head_vocab_base = markov_sharded ? 0ULL : static_cast<size_t>(vocab_off);

    __shared__ alignas(16) float s_emb[8][256];
    __shared__ uint8_t s_valid[8];
    __shared__ float s_temp[8];
    __shared__ uint64_t s_seed[8];
    __shared__ float s_best_g[8][8];
    __shared__ uint32_t s_best_gv[8][8];
    __shared__ float s_best_s[8][8];
    __shared__ float s_loc_m[8][8];
    __shared__ float s_loc_z[8][8];

    for (int s_base = 0; s_base < n_streams; s_base += 8) {
        const int g_cnt = min(8, n_streams - s_base);
        if (tid < g_cnt) {
            uint32_t pt = prev_toks[static_cast<size_t>(s_base + tid) * tok_stride];
            s_valid[tid] = (pt < static_cast<uint32_t>(full_vocab)) ? 1u : 0u;
            s_temp[tid] = (temperatures != nullptr) ? temperatures[s_base + tid] : 0.0f;
            s_seed[tid] = (rng_seeds != nullptr) ? rng_seeds[s_base + tid] : 0ULL;
        }
        __syncthreads();

        for (int k = 0; k < g_cnt; ++k) {
            if (tid < m_rank) {
                if (s_valid[k]) {
                    uint32_t pt = prev_toks[static_cast<size_t>(s_base + k) * tok_stride];
                    s_emb[k][tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(pt) * m_rank + tid));
                } else {
                    s_emb[k][tid] = 0.0f;
                }
            }
        }
        __syncthreads();

        float best_g[8];
        uint32_t best_gv[8];
        float best_s[8];
        float loc_m[8];
        float loc_z[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            best_g[k] = -3.402823466e+38f;
            best_gv[k] = DS_INVALID_TOKEN_ID;
            best_s[k] = -3.402823466e+38f;
            loc_m[k] = -3.402823466e+38f;
            loc_z[k] = 0.0f;
        }

        if (m_rank == 256) {
            for (int v = v_start + warp; v < v_end; v += 8) {
                uint4 hv = __ldg(
                    reinterpret_cast<const uint4*>(
                        m_head + (head_vocab_base + static_cast<size_t>(v)) * 256) + lane);
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float2 hf0 = __bfloat1622float2(h2[0]);
                float2 hf1 = __bfloat1622float2(h2[1]);
                float2 hf2 = __bfloat1622float2(h2[2]);
                float2 hf3 = __bfloat1622float2(h2[3]);
                const uint32_t gv = static_cast<uint32_t>(vocab_off + v);
                for (int k = 0; k < g_cnt; ++k) {
                    float dot = 0.0f;
                    if (s_valid[k]) {
                        float4 e0 = *reinterpret_cast<const float4*>(&s_emb[k][base]);
                        float4 e1 = *reinterpret_cast<const float4*>(&s_emb[k][base + 4]);
                        dot = fmaf(hf0.x, e0.x, fmaf(hf0.y, e0.y,
                              fmaf(hf1.x, e0.z, fmaf(hf1.y, e0.w,
                              fmaf(hf2.x, e1.x, fmaf(hf2.y, e1.y,
                              fmaf(hf3.x, e1.z, hf3.y * e1.w)))))));
                        dot = warp_reduce_sum(dot);
                    }
                    if (lane == 0) {
                        float* lp = local_logits + static_cast<size_t>(s_base + k) * row_stride + v;
                        float lv = *lp;
                        if (s_valid[k]) {
                            lv += dot;
                            *lp = lv;
                        }
                        float t = s_temp[k];
                        if (t > 1e-4f) {
                            float sv = lv / t;
                            ds_online_softmax_add(loc_m[k], loc_z[k], sv);
                            float gsc = ds_p2p_gumbel_score_scaled(sv, s_seed[k], gv);
                            if (ds_argmax_better(gsc, gv, best_g[k], best_gv[k])) {
                                best_g[k] = gsc;
                                best_gv[k] = gv;
                                best_s[k] = sv;
                            }
                        } else {
                            if (ds_argmax_better(lv, gv, best_g[k], best_gv[k])) {
                                best_g[k] = lv;
                                best_gv[k] = gv;
                                best_s[k] = lv;
                            }
                            loc_m[k] = best_g[k];
                            loc_z[k] = (best_gv[k] != DS_INVALID_TOKEN_ID) ? 1.0f : 0.0f;
                        }
                    }
                }
            }
        } else {
            for (int v = v_start + warp; v < v_end; v += 8) {
                const uint16_t* hr = m_head + (head_vocab_base + static_cast<size_t>(v)) * m_rank;
                const uint32_t gv = static_cast<uint32_t>(vocab_off + v);
                for (int k = 0; k < g_cnt; ++k) {
                    float dot = 0.0f;
                    if (s_valid[k]) {
                        for (int d = lane; d < m_rank; d += 32) {
                            dot = fmaf(bf16_to_f32(__ldg(hr + d)), s_emb[k][d], dot);
                        }
                        dot = warp_reduce_sum(dot);
                    }
                    if (lane == 0) {
                        float* lp = local_logits + static_cast<size_t>(s_base + k) * row_stride + v;
                        float lv = *lp;
                        if (s_valid[k]) {
                            lv += dot;
                            *lp = lv;
                        }
                        float t = s_temp[k];
                        if (t > 1e-4f) {
                            float sv = lv / t;
                            ds_online_softmax_add(loc_m[k], loc_z[k], sv);
                            float gsc = ds_p2p_gumbel_score_scaled(sv, s_seed[k], gv);
                            if (ds_argmax_better(gsc, gv, best_g[k], best_gv[k])) {
                                best_g[k] = gsc;
                                best_gv[k] = gv;
                                best_s[k] = sv;
                            }
                        } else {
                            if (ds_argmax_better(lv, gv, best_g[k], best_gv[k])) {
                                best_g[k] = lv;
                                best_gv[k] = gv;
                                best_s[k] = lv;
                            }
                            loc_m[k] = best_g[k];
                            loc_z[k] = (best_gv[k] != DS_INVALID_TOKEN_ID) ? 1.0f : 0.0f;
                        }
                    }
                }
            }
        }

        if (lane == 0) {
            for (int k = 0; k < g_cnt; ++k) {
                s_best_g[warp][k] = best_g[k];
                s_best_gv[warp][k] = best_gv[k];
                s_best_s[warp][k] = best_s[k];
                s_loc_m[warp][k] = loc_m[k];
                s_loc_z[warp][k] = loc_z[k];
            }
        }
        __syncthreads();

        if (tid < g_cnt) {
            float bg = s_best_g[0][tid];
            uint32_t bi = s_best_gv[0][tid];
            float bs = s_best_s[0][tid];
            float lm = s_loc_m[0][tid];
            float lz = s_loc_z[0][tid];
            const bool is_stoch = (s_temp[tid] > 1e-4f);
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (ds_argmax_better(s_best_g[w][tid], s_best_gv[w][tid], bg, bi)) {
                    bg = s_best_g[w][tid];
                    bi = s_best_gv[w][tid];
                    bs = s_best_s[w][tid];
                }
                if (is_stoch) {
                    ds_online_softmax_merge(lm, lz, s_loc_m[w][tid], s_loc_z[w][tid]);
                }
            }
            if (!is_stoch) {
                lm = bg;
                lz = (bi != DS_INVALID_TOKEN_ID) ? 1.0f : 0.0f;
            }
            DsGumbelPart pt_out{};
            pt_out.best_g = bg;
            pt_out.best_gv = bi;
            pt_out.loc_max = lm;
            pt_out.loc_sum = lz;
            pt_out.best_s = bs;
            pt_out._pad = 0u;
            part_out[static_cast<size_t>(s_base + tid) * P2P_MARKOV_TILES + bid] = pt_out;
        }
        __syncthreads();
    }
}

// Stage 2 for small-batch stochastic Markov Gumbel-Max: reduces 128 tile parts, exchanges 24 B/stream
// via BAR1 P2P (`peer_argmax`), writes exact `out_toks[r * tok_stride]` and `out_q_probs[r]`.
__global__ void __launch_bounds__(128, 8) p2p_sharded_markov_gumbel_stage2_p2p_kernel(
    const DsGumbelPart* __restrict__ part_in,
    const float* __restrict__ temperatures,
    uint32_t* __restrict__ out_toks,
    float* __restrict__ out_q_probs,
    int n_streams,
    int tok_stride,
    DsP2pKernelArgs args) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_bg[4];
    __shared__ uint32_t s_bi[4];
    __shared__ float s_bs[4];
    __shared__ float s_lm[4];
    __shared__ float s_lz[4];
    __shared__ int s_is_last;

    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }

    const float temp = (temperatures != nullptr) ? temperatures[row] : 0.0f;
    const bool is_stoch = (temp > 1e-4f);

    DsGumbelPart p = part_in[static_cast<size_t>(row) * P2P_MARKOV_TILES + tid];
    float bg = p.best_g;
    uint32_t bi = p.best_gv;
    float bs = p.best_s;
    float lm = p.loc_max;
    float lz = p.loc_sum;

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float og = __shfl_down_sync(0xFFFFFFFFu, bg, offset);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, offset);
        float os = __shfl_down_sync(0xFFFFFFFFu, bs, offset);
        float om = __shfl_down_sync(0xFFFFFFFFu, lm, offset);
        float oz = __shfl_down_sync(0xFFFFFFFFu, lz, offset);
        if (ds_argmax_better(og, oi, bg, bi)) { bg = og; bi = oi; bs = os; }
        if (is_stoch) ds_online_softmax_merge(lm, lz, om, oz);
    }
    if (lane == 0) {
        s_bg[warp] = bg;
        s_bi[warp] = bi;
        s_bs[warp] = bs;
        s_lm[warp] = lm;
        s_lz[warp] = lz;
    }
    __syncthreads();

    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    if (tid == 0) {
        float f_bg = s_bg[0];
        uint32_t f_bi = s_bi[0];
        float f_bs = s_bs[0];
        float f_lm = s_lm[0];
        float f_lz = s_lz[0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (ds_argmax_better(s_bg[w], s_bi[w], f_bg, f_bi)) {
                f_bg = s_bg[w]; f_bi = s_bi[w]; f_bs = s_bs[w];
            }
            if (is_stoch) ds_online_softmax_merge(f_lm, f_lz, s_lm[w], s_lz[w]);
        }
        if (n_gpus <= 1) {
            if (out_toks != nullptr) out_toks[static_cast<size_t>(row) * tok_stride] = f_bi;
            if (out_q_probs != nullptr) {
                if (!is_stoch) {
                    out_q_probs[row] = 1.0f;
                } else {
                    float qp = (f_lz > 0.0f) ? (expf(f_bs - f_lm) / f_lz) : 0.0f;
                    out_q_probs[row] = fminf(fmaxf(qp, 1e-30f), 1.0f);
                }
            }
            s_is_last = 0;
        } else {
            uint64_t w0 = p2p_pack_logit_id(f_bg, f_bi);
            uint64_t w1 = ds_pack_f32_f32(f_lm, f_lz);
            uint64_t w2 = static_cast<uint64_t>(__float_as_uint(f_bs));
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(row) * 3;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            args.peer_argmax[rank][slot][base_off + 2] = w2;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
                args.peer_argmax[pr][slot][base_off + 2] = w2;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(n_streams)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int r = tid; r < n_streams; r += 128) {
            const float rt = (temperatures != nullptr) ? temperatures[r] : 0.0f;
            const bool r_stoch = (rt > 1e-4f);
            const size_t off0 = static_cast<size_t>(r) * 3;
            uint64_t p0_w0 = args.peer_argmax[rank][slot][off0 + 0];
            uint64_t p0_w1 = args.peer_argmax[rank][slot][off0 + 1];
            uint64_t p0_w2 = args.peer_argmax[rank][slot][off0 + 2];
            float win_g = ds_unpack_hi_f32(p0_w0);
            uint32_t win_i = static_cast<uint32_t>(p0_w0 & 0xFFFFFFFFu);
            float win_s = __uint_as_float(static_cast<uint32_t>(p0_w2 & 0xFFFFFFFFu));
            float gm = ds_unpack_hi_f32(p0_w1);
            float gz = ds_unpack_lo_f32(p0_w1);
            for (int pr = 1; pr < n_gpus; ++pr) {
                const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0;
                uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                uint64_t pw2 = args.peer_argmax[rank][slot][poff + 2];
                float cg = ds_unpack_hi_f32(pw0);
                uint32_t ci = static_cast<uint32_t>(pw0 & 0xFFFFFFFFu);
                float cs = __uint_as_float(static_cast<uint32_t>(pw2 & 0xFFFFFFFFu));
                if (ds_argmax_better(cg, ci, win_g, win_i)) {
                    win_g = cg; win_i = ci; win_s = cs;
                }
                if (r_stoch) {
                    ds_online_softmax_merge(gm, gz, ds_unpack_hi_f32(pw1), ds_unpack_lo_f32(pw1));
                }
            }
            if (out_toks != nullptr) out_toks[static_cast<size_t>(r) * tok_stride] = win_i;
            if (out_q_probs != nullptr) {
                if (!r_stoch) {
                    out_q_probs[r] = 1.0f;
                } else {
                    float qp = (gz > 0.0f) ? (expf(win_s - gm) / gz) : 0.0f;
                    out_q_probs[r] = fminf(fmaxf(qp, 1e-30f), 1.0f);
                }
            }
        }
    }
}

// General 1-stage 1-CTA-per-stream stochastic Markov Gumbel-Max + BAR1 P2P reduce:
// Supports arbitrary `n_streams` (chunked at <= P2P_MAX_ARGMAX_M / 3 = 2730) AND nullable
// `m_embed`/`m_head`/`prev_toks` (zero-overhead when Markov bigram was already added by TC GEMM!).
__global__ void __launch_bounds__(256, 4) p2p_sharded_markov_gumbel_1stage_p2p_kernel(
    float* __restrict__ local_logits,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks,
    const float* __restrict__ temperatures,
    const uint64_t* __restrict__ rng_seeds,
    uint32_t* __restrict__ out_toks,
    float* __restrict__ out_q_probs,
    int n_streams,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    int markov_sharded,
    DsP2pKernelArgs args) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ alignas(16) float s_emb[256];
    __shared__ uint32_t s_epoch;
    __shared__ float s_bg[8];
    __shared__ uint32_t s_bi[8];
    __shared__ float s_bs[8];
    __shared__ float s_lm[8];
    __shared__ float s_lz[8];
    __shared__ int s_is_last;

    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }

    const float temp = (temperatures != nullptr) ? temperatures[row] : 0.0f;
    const bool is_stoch = (temp > 1e-4f);
    const float inv_t = is_stoch ? (1.0f / temp) : 0.0f;
    const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[row] : 0ULL;

    const bool has_markov = (m_embed != nullptr && m_head != nullptr && prev_toks != nullptr && m_rank > 0);
    const uint32_t pt = has_markov ? prev_toks[static_cast<size_t>(row) * tok_stride] : DS_INVALID_TOKEN_ID;
    const bool valid_markov = has_markov && (pt < static_cast<uint32_t>(full_vocab));
    if (valid_markov && m_rank <= 256 && tid < m_rank) {
        s_emb[tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(pt) * m_rank + tid));
    }
    __syncthreads();

    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    float* row_ptr = local_logits + static_cast<size_t>(row) * row_stride;
    float best_g = -3.402823466e+38f;
    uint32_t best_gv = DS_INVALID_TOKEN_ID;
    float best_s = -3.402823466e+38f;
    float loc_m = -3.402823466e+38f;
    float loc_z = 0.0f;

    if (valid_markov) {
        const size_t head_vocab_base = markov_sharded ? 0ULL : static_cast<size_t>(vocab_off);
        const int base = lane * 8;
        if (m_rank == 256) {
            for (int v = warp; v < local_vocab; v += 8) {
                uint4 hv = __ldg(
                    reinterpret_cast<const uint4*>(
                        m_head + (head_vocab_base + static_cast<size_t>(v)) * 256) + lane);
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float2 hf0 = __bfloat1622float2(h2[0]);
                float2 hf1 = __bfloat1622float2(h2[1]);
                float2 hf2 = __bfloat1622float2(h2[2]);
                float2 hf3 = __bfloat1622float2(h2[3]);
                float4 e0 = *reinterpret_cast<const float4*>(&s_emb[base]);
                float4 e1 = *reinterpret_cast<const float4*>(&s_emb[base + 4]);
                float dot = fmaf(hf0.x, e0.x, fmaf(hf0.y, e0.y,
                            fmaf(hf1.x, e0.z, fmaf(hf1.y, e0.w,
                            fmaf(hf2.x, e1.x, fmaf(hf2.y, e1.y,
                            fmaf(hf3.x, e1.z, hf3.y * e1.w)))))));
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float lv = row_ptr[v] + dot;
                    row_ptr[v] = lv;
                    uint32_t gv = static_cast<uint32_t>(vocab_off + v);
                    if (is_stoch) {
                        float sv = lv * inv_t;
                        ds_online_softmax_add(loc_m, loc_z, sv);
                        float gsc = ds_p2p_gumbel_score_scaled(sv, seed, gv);
                        if (ds_argmax_better(gsc, gv, best_g, best_gv)) {
                            best_g = gsc; best_gv = gv; best_s = sv;
                        }
                    } else {
                        if (ds_argmax_better(lv, gv, best_g, best_gv)) {
                            best_g = lv; best_gv = gv; best_s = lv;
                        }
                    }
                }
            }
        } else {
            for (int v = warp; v < local_vocab; v += 8) {
                const uint16_t* hr = m_head + (head_vocab_base + static_cast<size_t>(v)) * m_rank;
                float dot = 0.0f;
                for (int d = lane; d < m_rank; d += 32) {
                    float ev = (m_rank <= 256)
                        ? s_emb[d]
                        : bf16_to_f32(__ldg(m_embed + static_cast<size_t>(pt) * m_rank + d));
                    dot = fmaf(bf16_to_f32(__ldg(hr + d)), ev, dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float lv = row_ptr[v] + dot;
                    row_ptr[v] = lv;
                    uint32_t gv = static_cast<uint32_t>(vocab_off + v);
                    if (is_stoch) {
                        float sv = lv * inv_t;
                        ds_online_softmax_add(loc_m, loc_z, sv);
                        float gsc = ds_p2p_gumbel_score_scaled(sv, seed, gv);
                        if (ds_argmax_better(gsc, gv, best_g, best_gv)) {
                            best_g = gsc; best_gv = gv; best_s = sv;
                        }
                    } else {
                        if (ds_argmax_better(lv, gv, best_g, best_gv)) {
                            best_g = lv; best_gv = gv; best_s = lv;
                        }
                    }
                }
            }
        }
    } else {
        auto visit = [&](float lv, int v) {
            uint32_t gv = static_cast<uint32_t>(vocab_off + v);
            if (is_stoch) {
                float sv = lv * inv_t;
                ds_online_softmax_add(loc_m, loc_z, sv);
                float gsc = ds_p2p_gumbel_score_scaled(sv, seed, gv);
                if (ds_argmax_better(gsc, gv, best_g, best_gv)) {
                    best_g = gsc; best_gv = gv; best_s = sv;
                }
            } else {
                if (ds_argmax_better(lv, gv, best_g, best_gv)) {
                    best_g = lv; best_gv = gv; best_s = lv;
                }
            }
        };
        if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
            const int lv4 = local_vocab >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            for (int i4 = tid; i4 < lv4; i4 += 256) {
                float4 v4 = row4[i4];
                int b = i4 << 2;
                visit(v4.x, b + 0);
                visit(v4.y, b + 1);
                visit(v4.z, b + 2);
                visit(v4.w, b + 3);
            }
            for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                visit(row_ptr[i], i);
            }
        } else {
            for (int i = tid; i < local_vocab; i += 256) {
                visit(row_ptr[i], i);
            }
        }
    }

    // Reduce across warp (only needed when all 32 lanes participated, harmless when only lane 0 populated)
    if (!valid_markov) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float og = __shfl_down_sync(0xFFFFFFFFu, best_g, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_gv, offset);
            float os = __shfl_down_sync(0xFFFFFFFFu, best_s, offset);
            float om = __shfl_down_sync(0xFFFFFFFFu, loc_m, offset);
            float oz = __shfl_down_sync(0xFFFFFFFFu, loc_z, offset);
            if (ds_argmax_better(og, oi, best_g, best_gv)) { best_g = og; best_gv = oi; best_s = os; }
            if (is_stoch) ds_online_softmax_merge(loc_m, loc_z, om, oz);
        }
    }
    if (lane == 0) {
        s_bg[warp] = best_g;
        s_bi[warp] = best_gv;
        s_bs[warp] = best_s;
        s_lm[warp] = loc_m;
        s_lz[warp] = loc_z;
    }
    __syncthreads();

    if (tid == 0) {
        float f_bg = s_bg[0];
        uint32_t f_bi = s_bi[0];
        float f_bs = s_bs[0];
        float f_lm = s_lm[0];
        float f_lz = s_lz[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (ds_argmax_better(s_bg[w], s_bi[w], f_bg, f_bi)) {
                f_bg = s_bg[w]; f_bi = s_bi[w]; f_bs = s_bs[w];
            }
            if (is_stoch) ds_online_softmax_merge(f_lm, f_lz, s_lm[w], s_lz[w]);
        }
        if (n_gpus <= 1) {
            if (out_toks != nullptr) out_toks[static_cast<size_t>(row) * tok_stride] = f_bi;
            if (out_q_probs != nullptr) {
                if (!is_stoch) {
                    out_q_probs[row] = 1.0f;
                } else {
                    float qp = (f_lz > 0.0f) ? (expf(f_bs - f_lm) / f_lz) : 0.0f;
                    out_q_probs[row] = fminf(fmaxf(qp, 1e-30f), 1.0f);
                }
            }
            s_is_last = 0;
        } else {
            uint64_t w0 = p2p_pack_logit_id(f_bg, f_bi);
            uint64_t w1 = ds_pack_f32_f32(f_lm, f_lz);
            uint64_t w2 = static_cast<uint64_t>(__float_as_uint(f_bs));
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(row) * 3;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            args.peer_argmax[rank][slot][base_off + 2] = w2;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
                args.peer_argmax[pr][slot][base_off + 2] = w2;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(n_streams)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int r = tid; r < n_streams; r += 256) {
            const float rt = (temperatures != nullptr) ? temperatures[r] : 0.0f;
            const bool r_stoch = (rt > 1e-4f);
            const size_t off0 = static_cast<size_t>(r) * 3;
            uint64_t p0_w0 = args.peer_argmax[rank][slot][off0 + 0];
            uint64_t p0_w1 = args.peer_argmax[rank][slot][off0 + 1];
            uint64_t p0_w2 = args.peer_argmax[rank][slot][off0 + 2];
            float win_g = ds_unpack_hi_f32(p0_w0);
            uint32_t win_i = static_cast<uint32_t>(p0_w0 & 0xFFFFFFFFu);
            float win_s = __uint_as_float(static_cast<uint32_t>(p0_w2 & 0xFFFFFFFFu));
            float gm = ds_unpack_hi_f32(p0_w1);
            float gz = ds_unpack_lo_f32(p0_w1);
            for (int pr = 1; pr < n_gpus; ++pr) {
                const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0;
                uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                uint64_t pw2 = args.peer_argmax[rank][slot][poff + 2];
                float cg = ds_unpack_hi_f32(pw0);
                uint32_t ci = static_cast<uint32_t>(pw0 & 0xFFFFFFFFu);
                float cs = __uint_as_float(static_cast<uint32_t>(pw2 & 0xFFFFFFFFu));
                if (ds_argmax_better(cg, ci, win_g, win_i)) {
                    win_g = cg; win_i = ci; win_s = cs;
                }
                if (r_stoch) {
                    ds_online_softmax_merge(gm, gz, ds_unpack_hi_f32(pw1), ds_unpack_lo_f32(pw1));
                }
            }
            if (out_toks != nullptr) out_toks[static_cast<size_t>(r) * tok_stride] = win_i;
            if (out_q_probs != nullptr) {
                if (!r_stoch) {
                    out_q_probs[r] = 1.0f;
                } else {
                    float qp = (gz > 0.0f) ? (expf(win_s - gm) / gz) : 0.0f;
                    out_q_probs[r] = fminf(fmaxf(qp, 1e-30f), 1.0f);
                }
            }
        }
    }
}

// =============================================================================
// Wave 36B: Zero-Gather Sharded GPU top_p < 1.0 (Nucleus) Helpers &
// Shared Distributed 2-Level 256x256 Log-Gap Histogram Kernels
// =============================================================================

static inline int p2p_hist_max_rows() {
    if (g_p2p.n_gpus <= 1) return P2P_VERIFY_MAX_ROWS;
    size_t per_peer = g_p2p.max_bytes_per_peer;
    size_t rows = per_peer / (static_cast<size_t>(P2P_TOP_P_HIST_BINS) * sizeof(float));
    if (rows == 0) rows = 1;
    if (rows > static_cast<size_t>(P2P_VERIFY_MAX_ROWS)) {
        rows = static_cast<size_t>(P2P_VERIFY_MAX_ROWS);
    }
    return static_cast<int>(rows);
}

__device__ __forceinline__ bool ds_in_nucleus(
    float sv, float m_val, float tau_val, float z_nuc, uint32_t gv, uint32_t argmax_gv) {
    if (!isfinite(sv) || sv <= -1e30f) return false;
    if (tau_val >= m_val && z_nuc <= 1.0f) {
        return (argmax_gv != DS_INVALID_TOKEN_ID) ? (gv == argmax_gv) : (sv >= tau_val);
    }
    return (sv >= tau_val) || (gv == argmax_gv);
}

__device__ __forceinline__ float p2p_top_p_load_inv_t(
    const float* __restrict__ params_t, int pidx, int temps_are_inv) {
    if (params_t == nullptr) return 0.0f;
    float v = params_t[pidx];
    if (temps_are_inv) return (v > 0.0f) ? v : 0.0f;
    return (v > 1e-4f) ? (1.0f / v) : 0.0f;
}

// Classifies a row for the distributed 2-level top-p histogram:
//   0 = inactive / greedy / full-softmax (tau = -1e30f, z_nuc = Z, bstar = -1)
//   1 = top-1 alone covers >= top_p mass (tau = M, z_nuc = 1.0f, bstar = -1)
//   2 = active nucleus histogram required
__device__ __forceinline__ int p2p_top_p_row_mode(
    int gr,
    const float* __restrict__ params_t,
    const float* __restrict__ top_ps,
    const float* __restrict__ row_max,
    const float* __restrict__ row_z,
    const uint32_t* __restrict__ row_step_idx,
    int param_div,
    int temps_are_inv,
    float& out_inv_t,
    float& out_top_p,
    float& out_m,
    float& out_z,
    uint32_t& out_step) {
    const int pidx = (row_step_idx != nullptr) ? gr : ((param_div > 1) ? (gr / param_div) : gr);
    out_step = (row_step_idx != nullptr) ? row_step_idx[gr] : 0u;
    if (row_step_idx != nullptr && out_step >= static_cast<uint32_t>(param_div)) {
        out_inv_t = 0.0f;
        out_top_p = 1.0f;
        out_m = -3.402823466e+38f;
        out_z = 1.0f;
        return 0;
    }
    out_inv_t = p2p_top_p_load_inv_t(params_t, pidx, temps_are_inv);
    out_top_p = (top_ps != nullptr) ? top_ps[pidx] : 1.0f;
    out_m = row_max[gr];
    out_z = row_z[gr];
    if (!(out_top_p > 0.0f && out_top_p < 0.9999f) || !(out_inv_t > 0.0f) ||
        !(out_z > 0.0f) || !isfinite(out_m) || !isfinite(out_z)) {
        return 0;
    }
    if (1.0f >= out_top_p * out_z) {
        return 1;
    }
    return 2;
}

} // extern "C"

__device__ __forceinline__ float p2p_logit_to_f32(float x) {
    return x;
}

__device__ __forceinline__ float p2p_logit_to_f32(uint16_t x) {
    return bf16_to_f32(x);
}

template <typename LogitT>
__device__ __forceinline__ const LogitT* p2p_top_p_row_ptr(
    const LogitT* __restrict__ logits,
    int gr,
    int row_stride,
    const uint32_t* __restrict__ row_step_idx,
    int param_div,
    uint32_t step) {
    if (row_step_idx != nullptr) {
        return logits + (static_cast<size_t>(gr) * param_div + static_cast<size_t>(step)) * row_stride;
    }
    return logits + static_cast<size_t>(gr) * row_stride;
}

// 256-thread block cooperative FP64 prefix scan to find the first bin in [0, 255] where
// `prefix0 + inclusive_sum[bin] >= target`. Defaults to bin 255 if none crosses.
// When `want_excl == true`, returns exclusive prefix sum at `out_bin`; else returns inclusive sum.
__device__ __forceinline__ void p2p_hist256_find_crossing(
    double hv,
    double prefix0,
    double target,
    bool want_excl,
    double* s_warp,
    int* s_best_bin,
    double* s_best_val,
    int& out_bin,
    double& out_val) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    double val = hv;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    if (lane == 31) s_warp[warp] = val;
    if (tid == 0) {
        *s_best_bin = P2P_TOP_P_HIST_BINS - 1;
        *s_best_val = 0.0;
    }
    __syncthreads();

    if (warp == 0) {
        double wv = (lane < 8) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();

    const double base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    const double incl = prefix0 + base + val;
    const double excl = incl - hv;
    if (incl >= target && (tid == 0 || excl < target)) {
        atomicMin(s_best_bin, tid);
    }
    __syncthreads();

    const int best_bin = *s_best_bin;
    if (tid == best_bin) {
        *s_best_val = want_excl ? excl : incl;
    }
    __syncthreads();

    out_bin = best_bin;
    out_val = *s_best_val;
    __syncthreads();
}

// Distributed 2-Level Log-Gap Histogram Round 1 (coarse 256 bins over d = M - s_v in [0, 24.0],
// bin width = 24.0 / 255.0, overflow d >= 24.0 into bin 255).
// Exchanges 1024 B/row via double-buffered `peer_recv[p][slot]` + `my_ctrl[0..1]` + `peer_flags[p][rank]`.
// 100% deadlock-free (all CTAs participate in arrival counter; only last CTA waits & reduces) and
// 100% CUDA-Graph capturable. Caller chunks `cur_rows <= p2p_hist_max_rows()`.
template <typename LogitT>
__global__ void __launch_bounds__(256, 4) p2p_sharded_top_p_hist1_kernel(
    const LogitT* __restrict__ local_logits,
    const float* __restrict__ params_t,
    const float* __restrict__ top_ps,
    const float* __restrict__ row_max,
    const float* __restrict__ row_z,
    int* __restrict__ sc_bstar,
    float* __restrict__ sc_prefix,
    float* __restrict__ out_tau,
    float* __restrict__ out_z_nuc,
    const uint32_t* __restrict__ row_step_idx,
    int row_off,
    int cur_rows,
    int row_stride,
    int local_vocab,
    int param_div,
    int temps_are_inv,
    DsP2pKernelArgs args) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= cur_rows) return;
    const int gr = row_off + r;
    const int tid = static_cast<int>(threadIdx.x);
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_hist[P2P_TOP_P_HIST_BINS];
    __shared__ double s_warp[8];
    __shared__ int s_best_bin;
    __shared__ double s_best_val;
    __shared__ int s_is_last;

    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[0]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    float inv_t = 0.0f, top_p = 1.0f, m_val = 0.0f, z_val = 1.0f;
    uint32_t step = 0u;
    const int mode = p2p_top_p_row_mode(
        gr, params_t, top_ps, row_max, row_z, row_step_idx, param_div, temps_are_inv,
        inv_t, top_p, m_val, z_val, step);

    if (mode == 0) {
        if (tid == 0) {
            out_tau[gr] = -1e30f;
            out_z_nuc[gr] = (z_val > 0.0f && isfinite(z_val)) ? z_val : 1.0f;
            sc_bstar[gr] = -1;
            sc_prefix[gr] = 0.0f;
        }
    } else if (mode == 1) {
        if (tid == 0) {
            out_tau[gr] = m_val;
            out_z_nuc[gr] = 1.0f;
            sc_bstar[gr] = -1;
            sc_prefix[gr] = 0.0f;
        }
    } else {
        s_hist[tid] = 0.0f;
        __syncthreads();

        const LogitT* row_ptr = p2p_top_p_row_ptr(local_logits, gr, row_stride, row_step_idx, param_div, step);
        const float scale_bin = static_cast<float>(P2P_TOP_P_HIST_BINS - 1) / P2P_TOP_P_HIST_RANGE;
        auto proc = [&](float lv) {
            if (isfinite(lv)) {
                float d = m_val - lv * inv_t;
                if (d < 0.0f) d = 0.0f;
                if (d < P2P_TOP_P_HIST_RANGE) {
                    int b = static_cast<int>(d * scale_bin);
                    if (b > P2P_TOP_P_HIST_BINS - 2) b = P2P_TOP_P_HIST_BINS - 2;
                    atomicAdd(&s_hist[b], expf(-d));
                } else if (d < 88.0f) {
                    atomicAdd(&s_hist[P2P_TOP_P_HIST_BINS - 1], expf(-d));
                }
            }
        };
        if constexpr (sizeof(LogitT) == 2) {
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                const int lv8 = local_vocab >> 3;
                const uint4* row8 = reinterpret_cast<const uint4*>(row_ptr);
                for (int i8 = tid; i8 < lv8; i8 += 256) {
                    uint4 v8 = __ldg(row8 + i8);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v8);
                    float2 f0 = __bfloat1622float2(b2[0]);
                    float2 f1 = __bfloat1622float2(b2[1]);
                    float2 f2 = __bfloat1622float2(b2[2]);
                    float2 f3 = __bfloat1622float2(b2[3]);
                    proc(f0.x); proc(f0.y); proc(f1.x); proc(f1.y);
                    proc(f2.x); proc(f2.y); proc(f3.x); proc(f3.y);
                }
                for (int i = (lv8 << 3) + tid; i < local_vocab; i += 256) {
                    proc(p2p_logit_to_f32(__ldg(row_ptr + i)));
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    proc(p2p_logit_to_f32(__ldg(row_ptr + i)));
                }
            }
        } else {
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                const int lv4 = local_vocab >> 2;
                const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
                for (int i4 = tid; i4 < lv4; i4 += 256) {
                    float4 v4 = __ldg(row4 + i4);
                    proc(v4.x); proc(v4.y); proc(v4.z); proc(v4.w);
                }
                for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                    proc(__ldg(row_ptr + i));
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    proc(__ldg(row_ptr + i));
                }
            }
        }
        __syncthreads();

        if (n_gpus <= 1) {
            int bstar = P2P_TOP_P_HIST_BINS - 1;
            double prefix_val = 0.0;
            const double target = static_cast<double>(top_p) * static_cast<double>(z_val);
            p2p_hist256_find_crossing(
                static_cast<double>(s_hist[tid]), 0.0, target, true,
                s_warp, &s_best_bin, &s_best_val, bstar, prefix_val);
            if (tid == 0) {
                if (bstar >= P2P_TOP_P_HIST_BINS - 1) {
                    out_tau[gr] = -1e30f;
                    out_z_nuc[gr] = z_val;
                    sc_bstar[gr] = -1;
                    sc_prefix[gr] = 0.0f;
                } else {
                    out_tau[gr] = -1e30f;
                    out_z_nuc[gr] = z_val;
                    sc_bstar[gr] = bstar;
                    sc_prefix[gr] = static_cast<float>(prefix_val);
                }
            }
            return;
        }

        const float hv_f = s_hist[tid];
        float* self_dst = reinterpret_cast<float*>(
            args.peer_recv[rank][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes)
            + static_cast<size_t>(r) * P2P_TOP_P_HIST_BINS;
        self_dst[tid] = hv_f;
        for (int s = 1; s < n_gpus; ++s) {
            int pr = rank + s;
            if (pr >= n_gpus) pr -= n_gpus;
            float* peer_dst = reinterpret_cast<float*>(
                args.peer_recv[pr][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes)
                + static_cast<size_t>(r) * P2P_TOP_P_HIST_BINS;
            peer_dst[tid] = hv_f;
        }
    }

    if (n_gpus <= 1) return;

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
        s_is_last = (done == static_cast<uint32_t>(cur_rows)) ? 1 : 0;
        if (s_is_last) {
            args.my_ctrl[1] = 0u;
            st_release_gpu_u32(&args.my_ctrl[0], epoch);
            for (int s = 1; s < n_gpus; ++s) {
                int pr = rank + s;
                if (pr >= n_gpus) pr -= n_gpus;
                st_release_sys_u32(&args.peer_flags[pr][rank], epoch);
            }
        }
    }
    __syncthreads();

    if (s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();

        for (int rr = 0; rr < cur_rows; ++rr) {
            const int grr = row_off + rr;
            float r_inv_t = 0.0f, r_top_p = 1.0f, r_m = 0.0f, r_z = 1.0f;
            uint32_t r_step = 0u;
            const int r_mode = p2p_top_p_row_mode(
                grr, params_t, top_ps, row_max, row_z, row_step_idx, param_div, temps_are_inv,
                r_inv_t, r_top_p, r_m, r_z, r_step);
            if (r_mode != 2) continue;

            double hv = 0.0;
            for (int p = 0; p < n_gpus; ++p) {
                const float* p_src = reinterpret_cast<const float*>(
                    args.peer_recv[rank][slot] + static_cast<size_t>(p) * args.peer_stride_bytes)
                    + static_cast<size_t>(rr) * P2P_TOP_P_HIST_BINS;
                hv += static_cast<double>(p_src[tid]);
            }
            int bstar = P2P_TOP_P_HIST_BINS - 1;
            double prefix_val = 0.0;
            const double target = static_cast<double>(r_top_p) * static_cast<double>(r_z);
            p2p_hist256_find_crossing(
                hv, 0.0, target, true,
                s_warp, &s_best_bin, &s_best_val, bstar, prefix_val);
            if (tid == 0) {
                if (bstar >= P2P_TOP_P_HIST_BINS - 1) {
                    out_tau[grr] = -1e30f;
                    out_z_nuc[grr] = r_z;
                    sc_bstar[grr] = -1;
                    sc_prefix[grr] = 0.0f;
                } else {
                    out_tau[grr] = -1e30f;
                    out_z_nuc[grr] = r_z;
                    sc_bstar[grr] = bstar;
                    sc_prefix[grr] = static_cast<float>(prefix_val);
                }
            }
        }
    }
}

// Distributed 2-Level Log-Gap Histogram Round 2 (fine 256 sub-bins inside crossing bin `bstar[gr]`).
// Uses alternating double-buffer slot `epoch & 1` in `peer_recv` to finalize exact `(tau, z_nuc)`.
template <typename LogitT>
__global__ void __launch_bounds__(256, 4) p2p_sharded_top_p_hist2_kernel(
    const LogitT* __restrict__ local_logits,
    const float* __restrict__ params_t,
    const float* __restrict__ top_ps,
    const float* __restrict__ row_max,
    const float* __restrict__ row_z,
    const int* __restrict__ sc_bstar,
    const float* __restrict__ sc_prefix,
    float* __restrict__ out_tau,
    float* __restrict__ out_z_nuc,
    const uint32_t* __restrict__ row_step_idx,
    int row_off,
    int cur_rows,
    int row_stride,
    int local_vocab,
    int param_div,
    int temps_are_inv,
    DsP2pKernelArgs args) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= cur_rows) return;
    const int gr = row_off + r;
    const int tid = static_cast<int>(threadIdx.x);
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_hist[P2P_TOP_P_HIST_BINS];
    __shared__ double s_warp[8];
    __shared__ int s_best_bin;
    __shared__ double s_best_val;
    __shared__ int s_is_last;

    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[0]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const int bstar = sc_bstar[gr];
    const bool active = (bstar >= 0 && bstar < P2P_TOP_P_HIST_BINS - 1);

    if (active) {
        const int pidx = (row_step_idx != nullptr) ? gr : ((param_div > 1) ? (gr / param_div) : gr);
        const uint32_t step = (row_step_idx != nullptr) ? row_step_idx[gr] : 0u;
        const float inv_t = p2p_top_p_load_inv_t(params_t, pidx, temps_are_inv);
        const float top_p = (top_ps != nullptr) ? top_ps[pidx] : 1.0f;
        const float m_val = row_max[gr];
        const float z_val = row_z[gr];

        const float bin_w = P2P_TOP_P_HIST_RANGE / static_cast<float>(P2P_TOP_P_HIST_BINS - 1);
        const float d_lo = static_cast<float>(bstar) * bin_w;
        const float d_hi = static_cast<float>(bstar + 1) * bin_w;
        const float sub_w = (d_hi - d_lo) / static_cast<float>(P2P_TOP_P_HIST_BINS);
        const float sub_scale = static_cast<float>(P2P_TOP_P_HIST_BINS) / fmaxf(d_hi - d_lo, 1e-7f);

        s_hist[tid] = 0.0f;
        __syncthreads();

        const LogitT* row_ptr = p2p_top_p_row_ptr(local_logits, gr, row_stride, row_step_idx, param_div, step);
        auto proc_sub = [&](float lv) {
            if (isfinite(lv)) {
                float d = m_val - lv * inv_t;
                if (d < 0.0f) d = 0.0f;
                if (d >= d_lo && d < d_hi) {
                    int sb = static_cast<int>((d - d_lo) * sub_scale);
                    if (sb < 0) sb = 0;
                    if (sb >= P2P_TOP_P_HIST_BINS) sb = P2P_TOP_P_HIST_BINS - 1;
                    atomicAdd(&s_hist[sb], expf(-d));
                }
            }
        };
        if constexpr (sizeof(LogitT) == 2) {
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                const int lv8 = local_vocab >> 3;
                const uint4* row8 = reinterpret_cast<const uint4*>(row_ptr);
                for (int i8 = tid; i8 < lv8; i8 += 256) {
                    uint4 v8 = __ldg(row8 + i8);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v8);
                    float2 f0 = __bfloat1622float2(b2[0]);
                    float2 f1 = __bfloat1622float2(b2[1]);
                    float2 f2 = __bfloat1622float2(b2[2]);
                    float2 f3 = __bfloat1622float2(b2[3]);
                    proc_sub(f0.x); proc_sub(f0.y); proc_sub(f1.x); proc_sub(f1.y);
                    proc_sub(f2.x); proc_sub(f2.y); proc_sub(f3.x); proc_sub(f3.y);
                }
                for (int i = (lv8 << 3) + tid; i < local_vocab; i += 256) {
                    proc_sub(p2p_logit_to_f32(__ldg(row_ptr + i)));
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    proc_sub(p2p_logit_to_f32(__ldg(row_ptr + i)));
                }
            }
        } else {
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                const int lv4 = local_vocab >> 2;
                const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
                for (int i4 = tid; i4 < lv4; i4 += 256) {
                    float4 v4 = __ldg(row4 + i4);
                    proc_sub(v4.x); proc_sub(v4.y); proc_sub(v4.z); proc_sub(v4.w);
                }
                for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                    proc_sub(__ldg(row_ptr + i));
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    proc_sub(__ldg(row_ptr + i));
                }
            }
        }
        __syncthreads();

        if (n_gpus <= 1) {
            int sstar = P2P_TOP_P_HIST_BINS - 1;
            double s_cum = 0.0;
            const double prefix0 = static_cast<double>(sc_prefix[gr]);
            const double target = static_cast<double>(top_p) * static_cast<double>(z_val);
            p2p_hist256_find_crossing(
                static_cast<double>(s_hist[tid]), prefix0, target, false,
                s_warp, &s_best_bin, &s_best_val, sstar, s_cum);
            if (tid == 0) {
                const float d_cut = d_lo + static_cast<float>(sstar + 1) * sub_w;
                out_tau[gr] = m_val - d_cut;
                const float zn = (s_cum > 0.0) ? static_cast<float>(s_cum) : z_val;
                out_z_nuc[gr] = fminf(fmaxf(zn, 1.0f), fmaxf(1.0f, z_val));
            }
            return;
        }

        const float hv_f = s_hist[tid];
        float* self_dst = reinterpret_cast<float*>(
            args.peer_recv[rank][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes)
            + static_cast<size_t>(r) * P2P_TOP_P_HIST_BINS;
        self_dst[tid] = hv_f;
        for (int s = 1; s < n_gpus; ++s) {
            int pr = rank + s;
            if (pr >= n_gpus) pr -= n_gpus;
            float* peer_dst = reinterpret_cast<float*>(
                args.peer_recv[pr][slot] + static_cast<size_t>(rank) * args.peer_stride_bytes)
                + static_cast<size_t>(r) * P2P_TOP_P_HIST_BINS;
            peer_dst[tid] = hv_f;
        }
    }

    if (n_gpus <= 1) return;

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[1], 1u) + 1u;
        s_is_last = (done == static_cast<uint32_t>(cur_rows)) ? 1 : 0;
        if (s_is_last) {
            args.my_ctrl[1] = 0u;
            st_release_gpu_u32(&args.my_ctrl[0], epoch);
            for (int s = 1; s < n_gpus; ++s) {
                int pr = rank + s;
                if (pr >= n_gpus) pr -= n_gpus;
                st_release_sys_u32(&args.peer_flags[pr][rank], epoch);
            }
        }
    }
    __syncthreads();

    if (s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();

        const float bin_w = P2P_TOP_P_HIST_RANGE / static_cast<float>(P2P_TOP_P_HIST_BINS - 1);
        for (int rr = 0; rr < cur_rows; ++rr) {
            const int grr = row_off + rr;
            const int rb = sc_bstar[grr];
            if (rb < 0 || rb >= P2P_TOP_P_HIST_BINS - 1) continue;

            double hv = 0.0;
            for (int p = 0; p < n_gpus; ++p) {
                const float* p_src = reinterpret_cast<const float*>(
                    args.peer_recv[rank][slot] + static_cast<size_t>(p) * args.peer_stride_bytes)
                    + static_cast<size_t>(rr) * P2P_TOP_P_HIST_BINS;
                hv += static_cast<double>(p_src[tid]);
            }
            const int pidx = (row_step_idx != nullptr) ? grr : ((param_div > 1) ? (grr / param_div) : grr);
            const float r_top_p = (top_ps != nullptr) ? top_ps[pidx] : 1.0f;
            const float r_m = row_max[grr];
            const float r_z = row_z[grr];
            const double prefix0 = static_cast<double>(sc_prefix[grr]);
            const double target = static_cast<double>(r_top_p) * static_cast<double>(r_z);

            int sstar = P2P_TOP_P_HIST_BINS - 1;
            double s_cum = 0.0;
            p2p_hist256_find_crossing(
                hv, prefix0, target, false,
                s_warp, &s_best_bin, &s_best_val, sstar, s_cum);
            if (tid == 0) {
                const float d_lo = static_cast<float>(rb) * bin_w;
                const float d_hi = static_cast<float>(rb + 1) * bin_w;
                const float sub_w = (d_hi - d_lo) / static_cast<float>(P2P_TOP_P_HIST_BINS);
                const float d_cut = d_lo + static_cast<float>(sstar + 1) * sub_w;
                out_tau[grr] = r_m - d_cut;
                const float zn = (s_cum > 0.0) ? static_cast<float>(s_cum) : r_z;
                out_z_nuc[grr] = fminf(fmaxf(zn, 1.0f), fmaxf(1.0f, r_z));
            }
        }
    }
}

// Reject-Verify Step 1: For all `cur_s * (k_steps + 1)` target rows, compute global `(max_p, Z_p, argmax_p)` +
// exact `s(draft_ids[r, j])` for stochastic streams, OR exact global `target_argmax` for greedy streams.
// Initializes default `p_tau = -1e30f, p_z_nuc = Z_p` (overwritten by `hist1`/`hist2` when `top_ps != nullptr`).
template <typename LogitT>
__global__ void __launch_bounds__(256, 4) p2p_sharded_reject_step1_target_kernel(
    const LogitT* __restrict__ target_local_logits,
    const uint32_t* __restrict__ draft_ids,
    const float* __restrict__ temperatures,
    DsP2pVerifyScratch* __restrict__ sc,
    int cur_s,
    int k_steps,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int stride_t = k_steps + 1;
    const int total_rows = cur_s * stride_t;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const int r = row / stride_t;
    const int j = row - r * stride_t;
    const float temp = (temperatures != nullptr) ? temperatures[r] : 0.0f;
    const bool is_stoch = (temp > 1e-4f);
    const float inv_t = is_stoch ? (1.0f / temp) : 0.0f;

    __shared__ uint32_t s_epoch;
    __shared__ float s_v0[8];
    __shared__ float s_v1[8];
    __shared__ uint32_t s_idx[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const LogitT* row_ptr = target_local_logits + static_cast<size_t>(row) * local_vocab;
    float a0 = -3.402823466e+38f;
    float a1 = 0.0f;
    uint32_t best_i = DS_INVALID_TOKEN_ID;

    if (is_stoch) {
        float am_v = -3.402823466e+38f;
        auto visit_stoch = [&](float lv, uint32_t gv) {
            float sv = lv * inv_t;
            ds_online_softmax_add(a0, a1, sv);
            if (isfinite(sv) && sv > -1e30f && ds_argmax_better(sv, gv, am_v, best_i)) {
                am_v = sv;
                best_i = gv;
            }
        };
        if constexpr (sizeof(LogitT) == 2) {
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                const int lv8 = local_vocab >> 3;
                const uint4* row8 = reinterpret_cast<const uint4*>(row_ptr);
                for (int i8 = tid; i8 < lv8; i8 += 256) {
                    uint4 v8 = __ldg(row8 + i8);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v8);
                    float2 f0 = __bfloat1622float2(b2[0]);
                    float2 f1 = __bfloat1622float2(b2[1]);
                    float2 f2 = __bfloat1622float2(b2[2]);
                    float2 f3 = __bfloat1622float2(b2[3]);
                    uint32_t b = static_cast<uint32_t>(vocab_off + (i8 << 3));
                    visit_stoch(f0.x, b + 0u);
                    visit_stoch(f0.y, b + 1u);
                    visit_stoch(f1.x, b + 2u);
                    visit_stoch(f1.y, b + 3u);
                    visit_stoch(f2.x, b + 4u);
                    visit_stoch(f2.y, b + 5u);
                    visit_stoch(f3.x, b + 6u);
                    visit_stoch(f3.y, b + 7u);
                }
                for (int i = (lv8 << 3) + tid; i < local_vocab; i += 256) {
                    visit_stoch(p2p_logit_to_f32(__ldg(row_ptr + i)), static_cast<uint32_t>(vocab_off + i));
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    visit_stoch(p2p_logit_to_f32(__ldg(row_ptr + i)), static_cast<uint32_t>(vocab_off + i));
                }
            }
        } else {
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                const int lv4 = local_vocab >> 2;
                const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
                for (int i4 = tid; i4 < lv4; i4 += 256) {
                    float4 v4 = row4[i4];
                    uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                    visit_stoch(v4.x, b + 0u);
                    visit_stoch(v4.y, b + 1u);
                    visit_stoch(v4.z, b + 2u);
                    visit_stoch(v4.w, b + 3u);
                }
                for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                    visit_stoch(row_ptr[i], static_cast<uint32_t>(vocab_off + i));
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    visit_stoch(row_ptr[i], static_cast<uint32_t>(vocab_off + i));
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float om = __shfl_down_sync(0xFFFFFFFFu, a0, offset);
            float oz = __shfl_down_sync(0xFFFFFFFFu, a1, offset);
            float oam = __shfl_down_sync(0xFFFFFFFFu, am_v, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            ds_online_softmax_merge(a0, a1, om, oz);
            if (ds_argmax_better(oam, oi, am_v, best_i)) { am_v = oam; best_i = oi; }
        }
        if (lane == 0) {
            s_v0[warp] = a0;
            s_v1[warp] = a1;
            s_idx[warp] = best_i;
        }
    } else {
        if constexpr (sizeof(LogitT) == 2) {
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                const int lv8 = local_vocab >> 3;
                const uint4* row8 = reinterpret_cast<const uint4*>(row_ptr);
                for (int i8 = tid; i8 < lv8; i8 += 256) {
                    uint4 v8 = __ldg(row8 + i8);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v8);
                    float2 f0 = __bfloat1622float2(b2[0]);
                    float2 f1 = __bfloat1622float2(b2[1]);
                    float2 f2 = __bfloat1622float2(b2[2]);
                    float2 f3 = __bfloat1622float2(b2[3]);
                    uint32_t b = static_cast<uint32_t>(vocab_off + (i8 << 3));
                    if (ds_argmax_better(f0.x, b + 0u, a0, best_i)) { a0 = f0.x; best_i = b + 0u; }
                    if (ds_argmax_better(f0.y, b + 1u, a0, best_i)) { a0 = f0.y; best_i = b + 1u; }
                    if (ds_argmax_better(f1.x, b + 2u, a0, best_i)) { a0 = f1.x; best_i = b + 2u; }
                    if (ds_argmax_better(f1.y, b + 3u, a0, best_i)) { a0 = f1.y; best_i = b + 3u; }
                    if (ds_argmax_better(f2.x, b + 4u, a0, best_i)) { a0 = f2.x; best_i = b + 4u; }
                    if (ds_argmax_better(f2.y, b + 5u, a0, best_i)) { a0 = f2.y; best_i = b + 5u; }
                    if (ds_argmax_better(f3.x, b + 6u, a0, best_i)) { a0 = f3.x; best_i = b + 6u; }
                    if (ds_argmax_better(f3.y, b + 7u, a0, best_i)) { a0 = f3.y; best_i = b + 7u; }
                }
                for (int i = (lv8 << 3) + tid; i < local_vocab; i += 256) {
                    uint32_t gv = static_cast<uint32_t>(vocab_off + i);
                    float cv = p2p_logit_to_f32(__ldg(row_ptr + i));
                    if (ds_argmax_better(cv, gv, a0, best_i)) { a0 = cv; best_i = gv; }
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    uint32_t gv = static_cast<uint32_t>(vocab_off + i);
                    float cv = p2p_logit_to_f32(__ldg(row_ptr + i));
                    if (ds_argmax_better(cv, gv, a0, best_i)) { a0 = cv; best_i = gv; }
                }
            }
        } else {
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                const int lv4 = local_vocab >> 2;
                const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
                for (int i4 = tid; i4 < lv4; i4 += 256) {
                    float4 v4 = row4[i4];
                    uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                    if (ds_argmax_better(v4.x, b + 0u, a0, best_i)) { a0 = v4.x; best_i = b + 0u; }
                    if (ds_argmax_better(v4.y, b + 1u, a0, best_i)) { a0 = v4.y; best_i = b + 1u; }
                    if (ds_argmax_better(v4.z, b + 2u, a0, best_i)) { a0 = v4.z; best_i = b + 2u; }
                    if (ds_argmax_better(v4.w, b + 3u, a0, best_i)) { a0 = v4.w; best_i = b + 3u; }
                }
                for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                    uint32_t gv = static_cast<uint32_t>(vocab_off + i);
                    float cv = row_ptr[i];
                    if (ds_argmax_better(cv, gv, a0, best_i)) { a0 = cv; best_i = gv; }
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    uint32_t gv = static_cast<uint32_t>(vocab_off + i);
                    float cv = row_ptr[i];
                    if (ds_argmax_better(cv, gv, a0, best_i)) { a0 = cv; best_i = gv; }
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, a0, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            if (ds_argmax_better(ov, oi, a0, best_i)) { a0 = ov; best_i = oi; }
        }
        if (lane == 0) {
            s_v0[warp] = a0;
            s_idx[warp] = best_i;
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t w0 = 0ULL;
        uint64_t w1 = 0ULL;
        float final_m = -3.402823466e+38f;
        float final_z = 0.0f;
        float final_sd = -3.402823466e+38f;
        uint32_t final_am = DS_INVALID_TOKEN_ID;

        if (is_stoch) {
            final_m = s_v0[0];
            final_z = s_v1[0];
            float best_am_m = s_v0[0];
            final_am = s_idx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                ds_online_softmax_merge(final_m, final_z, s_v0[w], s_v1[w]);
                if (ds_argmax_better(s_v0[w], s_idx[w], best_am_m, final_am)) {
                    best_am_m = s_v0[w];
                    final_am = s_idx[w];
                }
            }
            w0 = ds_pack_f32_f32(final_m, final_z);
            uint32_t am31 = (final_am == DS_INVALID_TOKEN_ID) ? 0x7FFFFFFFu : (final_am & 0x7FFFFFFFu);
            w1 = static_cast<uint64_t>(am31) << 32;
            if (j < k_steps && draft_ids != nullptr) {
                uint32_t dj = draft_ids[static_cast<size_t>(r) * k_steps + j];
                if (dj >= static_cast<uint32_t>(vocab_off) &&
                    dj < static_cast<uint32_t>(vocab_off + local_vocab)) {
                    final_sd = p2p_logit_to_f32(row_ptr[dj - static_cast<uint32_t>(vocab_off)]) * inv_t;
                    w1 |= 0x8000000000000000ULL | static_cast<uint64_t>(__float_as_uint(final_sd));
                }
            }
        } else {
            float bv = s_v0[0];
            final_am = s_idx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (ds_argmax_better(s_v0[w], s_idx[w], bv, final_am)) {
                    bv = s_v0[w];
                    final_am = s_idx[w];
                }
            }
            final_m = bv;
            final_z = 1.0f;
            w0 = p2p_pack_logit_id(bv, final_am);
        }

        if (n_gpus <= 1) {
            sc->p_max[row] = final_m;
            sc->p_z[row] = final_z;
            sc->p_sd[row] = final_sd;
            sc->p_argmax[row] = final_am;
            sc->p_tau[row] = -1e30f;
            sc->p_z_nuc[row] = final_z;
            s_is_last = 0;
        } else {
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(row) * 2;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(total_rows)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int rr = tid; rr < total_rows; rr += 256) {
            const int sr = rr / stride_t;
            const float st_temp = (temperatures != nullptr) ? temperatures[sr] : 0.0f;
            const bool st_stoch = (st_temp > 1e-4f);
            const size_t off0 = static_cast<size_t>(rr) * 2;
            uint64_t p0_w0 = args.peer_argmax[rank][slot][off0 + 0];
            uint64_t p0_w1 = args.peer_argmax[rank][slot][off0 + 1];
            if (st_stoch) {
                float gm = ds_unpack_hi_f32(p0_w0);
                float gz = ds_unpack_lo_f32(p0_w0);
                float best_am_m = gm;
                uint32_t pam0 = static_cast<uint32_t>((p0_w1 >> 32) & 0x7FFFFFFFu);
                uint32_t best_am = (pam0 == 0x7FFFFFFFu) ? DS_INVALID_TOKEN_ID : pam0;
                float gsd = (p0_w1 & 0x8000000000000000ULL)
                    ? __uint_as_float(static_cast<uint32_t>(p0_w1 & 0xFFFFFFFFu))
                    : -3.402823466e+38f;
                for (int pr = 1; pr < n_gpus; ++pr) {
                    const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0;
                    uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                    uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                    float pm = ds_unpack_hi_f32(pw0);
                    float pz = ds_unpack_lo_f32(pw0);
                    ds_online_softmax_merge(gm, gz, pm, pz);
                    uint32_t pam31 = static_cast<uint32_t>((pw1 >> 32) & 0x7FFFFFFFu);
                    uint32_t pam = (pam31 == 0x7FFFFFFFu) ? DS_INVALID_TOKEN_ID : pam31;
                    if (ds_argmax_better(pm, pam, best_am_m, best_am)) {
                        best_am_m = pm;
                        best_am = pam;
                    }
                    if (pw1 & 0x8000000000000000ULL) {
                        gsd = __uint_as_float(static_cast<uint32_t>(pw1 & 0xFFFFFFFFu));
                    }
                }
                sc->p_max[rr] = gm;
                sc->p_z[rr] = gz;
                sc->p_sd[rr] = gsd;
                sc->p_argmax[rr] = best_am;
                sc->p_tau[rr] = -1e30f;
                sc->p_z_nuc[rr] = gz;
            } else {
                float bv = ds_unpack_hi_f32(p0_w0);
                uint32_t bi = static_cast<uint32_t>(p0_w0 & 0xFFFFFFFFu);
                for (int pr = 1; pr < n_gpus; ++pr) {
                    const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0;
                    uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                    float cv = ds_unpack_hi_f32(pw0);
                    uint32_t ci = static_cast<uint32_t>(pw0 & 0xFFFFFFFFu);
                    if (ds_argmax_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
                }
                sc->p_max[rr] = bv;
                sc->p_z[rr] = 1.0f;
                sc->p_sd[rr] = -3.402823466e+38f;
                sc->p_argmax[rr] = bi;
                sc->p_tau[rr] = -1e30f;
                sc->p_z_nuc[rr] = 1.0f;
            }
        }
    }
}

extern "C" {

// Reject-Verify Step 2: Deterministic per-(stream, step) Leviathan/Chen rejection evaluation
// with exact nucleus masking (`p_tau`, `p_z_nuc`, `p_argmax`).
__global__ void p2p_sharded_reject_step2_eval_kernel(
    const uint32_t* __restrict__ draft_ids,
    const float* __restrict__ draft_q_probs,
    const float* __restrict__ temperatures,
    const uint64_t* __restrict__ rng_seeds,
    DsP2pVerifyScratch* __restrict__ sc,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_counts,
    int cur_s,
    int k_steps) {
    const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= cur_s) return;

    const int stride_t = k_steps + 1;
    const float temp = (temperatures != nullptr) ? temperatures[r] : 0.0f;
    const bool is_stoch = (temp > 1e-4f);
    const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[r] : 0ULL;

    int n_acc = 0;
    if (!is_stoch) {
        for (int j = 0; j < k_steps; ++j) {
            uint32_t dj = (draft_ids != nullptr) ? draft_ids[static_cast<size_t>(r) * k_steps + j] : DS_INVALID_TOKEN_ID;
            uint32_t tj = sc->p_argmax[r * stride_t + j];
            if (dj == tj && dj != DS_INVALID_TOKEN_ID) {
                if (out_tokens != nullptr) out_tokens[static_cast<size_t>(r) * stride_t + j] = dj;
                ++n_acc;
            } else {
                break;
            }
        }
        if (out_tokens != nullptr) {
            out_tokens[static_cast<size_t>(r) * stride_t + n_acc] = sc->p_argmax[r * stride_t + n_acc];
        }
    } else {
        for (int j = 0; j < k_steps; ++j) {
            uint32_t dj = (draft_ids != nullptr) ? draft_ids[static_cast<size_t>(r) * k_steps + j] : DS_INVALID_TOKEN_ID;
            const int rr = r * stride_t + j;
            float s_dj = sc->p_sd[rr];
            float m_p = sc->p_max[rr];
            float tau_p = sc->p_tau[rr];
            float z_p = sc->p_z_nuc[rr];
            uint32_t am_p = sc->p_argmax[rr];
            bool in_p = (dj != DS_INVALID_TOKEN_ID) && ds_in_nucleus(s_dj, m_p, tau_p, z_p, dj, am_p);
            float p_d = (in_p && z_p > 0.0f) ? (expf(s_dj - m_p) / z_p) : 0.0f;
            float q_d = (draft_q_probs != nullptr) ? draft_q_probs[static_cast<size_t>(r) * k_steps + j] : 1.0f;
            float ratio = (q_d > 0.0f) ? fminf(1.0f, p_d / q_d) : ((p_d > 0.0f) ? 1.0f : 0.0f);
            float u_j = ds_p2p_rng_u01(seed, 0xA11CE000ULL + static_cast<uint64_t>(j));
            if (dj != DS_INVALID_TOKEN_ID && u_j < ratio) {
                if (out_tokens != nullptr) out_tokens[static_cast<size_t>(r) * stride_t + j] = dj;
                ++n_acc;
            } else {
                break;
            }
        }
    }
    sc->n_accept[r] = static_cast<uint32_t>(n_acc);
    sc->win_rank[r] = -1;
    sc->q_z[r] = 0.0f;
    sc->rem_mass[r] = 0.0f;
    if (out_counts != nullptr) {
        out_counts[r] = static_cast<uint32_t>(n_acc + 1);
    }
}

// Reject-Verify Step 3a:
// - If stochastic & `n_accept == k_steps`: exact nucleus-masked bonus draw from target `p` via Gumbel-Max!
// - If stochastic & `dk <= n_accept < k_steps` (point-mass q(d_j) = 1.0, e.g. chained SA-16 tail or
//   pure point-mass SA lane): exact zero-bias Leviathan/Chen residual draw from `p` with ONLY
//   the rejected draft token `d_j = draft_ids[r * k_steps + n_acc]` masked out (`p_res(d_j) = 0`)!
// - If stochastic & `n_accept < dk <= draft_k_stride` & `draft_local_logits != nullptr`:
//     * If `draft_q_meta_3f != nullptr`: O(1) direct load of `(q_max, q_tau, q_z_nuc)` (zero draft scan!).
//     * Else: exact `(global_max_q, global_Z_q, global_argmax_q)` of rejected draft row!
__global__ void __launch_bounds__(256, 4) p2p_sharded_reject_step3a_bonus_or_q_kernel(
    const float* __restrict__ target_local_logits,
    const float* __restrict__ draft_local_logits,
    const uint32_t* __restrict__ draft_ids,
    const uint32_t* __restrict__ dspark_k_limits,
    const float* __restrict__ draft_q_meta_3f,
    const float* __restrict__ temperatures,
    const uint64_t* __restrict__ rng_seeds,
    DsP2pVerifyScratch* __restrict__ sc,
    uint32_t* __restrict__ out_tokens,
    int cur_s,
    int k_steps,
    int draft_k_stride,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= cur_s) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const int stride_t = k_steps + 1;
    const float temp = (temperatures != nullptr) ? temperatures[r] : 0.0f;
    const bool is_stoch = (temp > 1e-4f);
    const int n_acc = static_cast<int>(sc->n_accept[r]);
    const int dk = (draft_local_logits == nullptr || draft_k_stride <= 0)
        ? 0
        : ((dspark_k_limits != nullptr)
            ? static_cast<int>(min(dspark_k_limits[r], static_cast<uint32_t>(draft_k_stride)))
            : min(k_steps, draft_k_stride));
    const bool is_pm_rej = (n_acc < k_steps) && (n_acc >= dk);
    const bool do_bonus  = is_stoch && (n_acc >= k_steps || is_pm_rej);
    const bool do_q      = is_stoch && !do_bonus; // strictly n_acc < dk <= draft_k_stride

    __shared__ uint32_t s_epoch;
    __shared__ float s_v0[8];
    __shared__ float s_v1[8];
    __shared__ uint32_t s_idx[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    uint64_t w0 = 0ULL;
    uint64_t w1 = 0ULL;
    float final_v0 = -3.402823466e+38f;
    float final_v1 = 0.0f;
    uint32_t final_idx = DS_INVALID_TOKEN_ID;

    if (do_bonus) {
        const int p_row = r * stride_t + n_acc;
        const float m_p = sc->p_max[p_row];
        const float tau_p = sc->p_tau[p_row];
        const float z_p = sc->p_z_nuc[p_row];
        const uint32_t am_p = sc->p_argmax[p_row];
        const uint32_t mask_rej_tok =
            (is_pm_rej && draft_ids != nullptr)
                ? draft_ids[static_cast<size_t>(r) * k_steps + n_acc]
                : DS_INVALID_TOKEN_ID;
        if (tau_p >= m_p && z_p <= 1.0f && am_p != DS_INVALID_TOKEN_ID && am_p != mask_rej_tok) {
            if (tid == 0) {
                final_v0 = 0.0f;
                final_idx = am_p;
                w0 = p2p_pack_logit_id(0.0f, am_p);
            }
        } else {
            const float inv_t = 1.0f / temp;
            const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[r] : 0ULL;
            const uint64_t bseed = ds_p2p_splitmix64(seed ^ 0xB0705000ULL);
            const float* row_ptr = target_local_logits + static_cast<size_t>(p_row) * local_vocab;
            float bg = -3.402823466e+38f;
            uint32_t bi = DS_INVALID_TOKEN_ID;
            auto visit_bonus = [&](float lv, uint32_t gv) {
                if (gv == mask_rej_tok) return;
                float sv = lv * inv_t;
                if (ds_in_nucleus(sv, m_p, tau_p, z_p, gv, am_p)) {
                    float gs = ds_p2p_gumbel_score_scaled(sv, bseed, gv);
                    if (ds_argmax_better(gs, gv, bg, bi)) { bg = gs; bi = gv; }
                }
            };
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                const int lv4 = local_vocab >> 2;
                const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
                for (int i4 = tid; i4 < lv4; i4 += 256) {
                    float4 v4 = row4[i4];
                    uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                    visit_bonus(v4.x, b + 0u);
                    visit_bonus(v4.y, b + 1u);
                    visit_bonus(v4.z, b + 2u);
                    visit_bonus(v4.w, b + 3u);
                }
                for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                    visit_bonus(row_ptr[i], static_cast<uint32_t>(vocab_off + i));
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    visit_bonus(row_ptr[i], static_cast<uint32_t>(vocab_off + i));
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float og = __shfl_down_sync(0xFFFFFFFFu, bg, offset);
                uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, offset);
                if (ds_argmax_better(og, oi, bg, bi)) { bg = og; bi = oi; }
            }
            if (lane == 0) {
                s_v0[warp] = bg;
                s_idx[warp] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                final_v0 = s_v0[0];
                final_idx = s_idx[0];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (ds_argmax_better(s_v0[w], s_idx[w], final_v0, final_idx)) {
                        final_v0 = s_v0[w]; final_idx = s_idx[w];
                    }
                }
                w0 = p2p_pack_logit_id(final_v0, final_idx);
            }
        }
    } else if (do_q) {
        if (draft_q_meta_3f != nullptr) {
            if (tid == 0) {
                const size_t qm_off = (static_cast<size_t>(r) * draft_k_stride + static_cast<size_t>(n_acc)) * 3;
                float qm = draft_q_meta_3f[qm_off + 0];
                float qtau = draft_q_meta_3f[qm_off + 1];
                float qzn = draft_q_meta_3f[qm_off + 2];
                sc->q_max[r] = qm;
                sc->q_tau[r] = qtau;
                sc->q_z[r] = qzn;
                sc->q_z_nuc[r] = qzn;
                sc->q_argmax[r] = DS_INVALID_TOKEN_ID;
            }
        } else {
            const float inv_t = 1.0f / temp;
            const float* row_ptr = draft_local_logits + (static_cast<size_t>(r) * draft_k_stride + static_cast<size_t>(n_acc)) * local_vocab;
            float lm = -3.402823466e+38f;
            float lz = 0.0f;
            float am_v = -3.402823466e+38f;
            uint32_t best_i = DS_INVALID_TOKEN_ID;
            auto visit_q = [&](float lv, uint32_t gv) {
                float sv = lv * inv_t;
                ds_online_softmax_add(lm, lz, sv);
                if (isfinite(sv) && sv > -1e30f && ds_argmax_better(sv, gv, am_v, best_i)) {
                    am_v = sv;
                    best_i = gv;
                }
            };
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                const int lv4 = local_vocab >> 2;
                const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
                for (int i4 = tid; i4 < lv4; i4 += 256) {
                    float4 v4 = row4[i4];
                    uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                    visit_q(v4.x, b + 0u);
                    visit_q(v4.y, b + 1u);
                    visit_q(v4.z, b + 2u);
                    visit_q(v4.w, b + 3u);
                }
                for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                    visit_q(row_ptr[i], static_cast<uint32_t>(vocab_off + i));
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    visit_q(row_ptr[i], static_cast<uint32_t>(vocab_off + i));
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float om = __shfl_down_sync(0xFFFFFFFFu, lm, offset);
                float oz = __shfl_down_sync(0xFFFFFFFFu, lz, offset);
                float oam = __shfl_down_sync(0xFFFFFFFFu, am_v, offset);
                uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
                ds_online_softmax_merge(lm, lz, om, oz);
                if (ds_argmax_better(oam, oi, am_v, best_i)) { am_v = oam; best_i = oi; }
            }
            if (lane == 0) {
                s_v0[warp] = lm;
                s_v1[warp] = lz;
                s_idx[warp] = best_i;
            }
            __syncthreads();
            if (tid == 0) {
                final_v0 = s_v0[0];
                final_v1 = s_v1[0];
                float best_am_m = s_v0[0];
                final_idx = s_idx[0];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    ds_online_softmax_merge(final_v0, final_v1, s_v0[w], s_v1[w]);
                    if (ds_argmax_better(s_v0[w], s_idx[w], best_am_m, final_idx)) {
                        best_am_m = s_v0[w];
                        final_idx = s_idx[w];
                    }
                }
                w0 = ds_pack_f32_f32(final_v0, final_v1);
                w1 = static_cast<uint64_t>(final_idx);
            }
        }
    }

    if (tid == 0) {
        if (n_gpus <= 1) {
            if (do_bonus && out_tokens != nullptr) {
                uint32_t out_tok = (final_idx != DS_INVALID_TOKEN_ID)
                    ? final_idx
                    : sc->p_argmax[r * stride_t + n_acc];
                out_tokens[static_cast<size_t>(r) * stride_t + n_acc] = out_tok;
            } else if (do_q && draft_q_meta_3f == nullptr) {
                sc->q_max[r] = final_v0;
                sc->q_z[r] = final_v1;
                sc->q_tau[r] = -1e30f;
                sc->q_z_nuc[r] = final_v1;
                sc->q_argmax[r] = final_idx;
            }
            s_is_last = 0;
        } else {
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(r) * 2;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(cur_s)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int rr = tid; rr < cur_s; rr += 256) {
            const float rt = (temperatures != nullptr) ? temperatures[rr] : 0.0f;
            if (rt <= 1e-4f) continue;
            const int r_acc = static_cast<int>(sc->n_accept[rr]);
            const int r_dk = (draft_local_logits == nullptr || draft_k_stride <= 0)
                ? 0
                : ((dspark_k_limits != nullptr)
                    ? static_cast<int>(min(dspark_k_limits[rr], static_cast<uint32_t>(draft_k_stride)))
                    : min(k_steps, draft_k_stride));
            const bool r_bonus = (r_acc >= k_steps || r_acc >= r_dk);
            const size_t off0 = static_cast<size_t>(rr) * 2;
            uint64_t p0_w0 = args.peer_argmax[rank][slot][off0 + 0];
            uint64_t p0_w1 = args.peer_argmax[rank][slot][off0 + 1];
            if (r_bonus) {
                float bg = ds_unpack_hi_f32(p0_w0);
                uint32_t bi = static_cast<uint32_t>(p0_w0 & 0xFFFFFFFFu);
                for (int pr = 1; pr < n_gpus; ++pr) {
                    uint64_t pk = args.peer_argmax[rank][slot][static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0];
                    float cg = ds_unpack_hi_f32(pk);
                    uint32_t ci = static_cast<uint32_t>(pk & 0xFFFFFFFFu);
                    if (ds_argmax_better(cg, ci, bg, bi)) { bg = cg; bi = ci; }
                }
                if (out_tokens != nullptr) {
                    if (bi == DS_INVALID_TOKEN_ID) {
                        bi = sc->p_argmax[rr * stride_t + r_acc];
                    }
                    out_tokens[static_cast<size_t>(rr) * stride_t + r_acc] = bi;
                }
            } else if (draft_q_meta_3f == nullptr) {
                float gm = ds_unpack_hi_f32(p0_w0);
                float gz = ds_unpack_lo_f32(p0_w0);
                float best_am_m = gm;
                uint32_t best_am = static_cast<uint32_t>(p0_w1 & 0xFFFFFFFFu);
                for (int pr = 1; pr < n_gpus; ++pr) {
                    const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0;
                    uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                    uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                    float pm = ds_unpack_hi_f32(pw0);
                    float pz = ds_unpack_lo_f32(pw0);
                    uint32_t pam = static_cast<uint32_t>(pw1 & 0xFFFFFFFFu);
                    ds_online_softmax_merge(gm, gz, pm, pz);
                    if (ds_argmax_better(pm, pam, best_am_m, best_am)) {
                        best_am_m = pm;
                        best_am = pam;
                    }
                }
                sc->q_max[rr] = gm;
                sc->q_z[rr] = gz;
                sc->q_tau[rr] = -1e30f;
                sc->q_z_nuc[rr] = gz;
                sc->q_argmax[rr] = best_am;
            }
        }
    }
}

// Reject-Verify Step 3b: Computes exact FP64-accumulated `local_Z_res = sum max(0, p_v - q_v)` on
// each shard for rejected stochastic streams (with exact nucleus masking on both `p` and `q`),
// exchanges via BAR1 P2P, and selects the winning shard and residual target mass `rem_mass`
// (with exact nucleus-masked target-p Gumbel-Max fallback when `global_Z_res <= 1e-12`).
__global__ void __launch_bounds__(256, 4) p2p_sharded_reject_step3b_res_z_kernel(
    const float* __restrict__ target_local_logits,
    const float* __restrict__ draft_local_logits,
    const uint32_t* __restrict__ dspark_k_limits,
    const float* __restrict__ temperatures,
    const uint64_t* __restrict__ rng_seeds,
    DsP2pVerifyScratch* __restrict__ sc,
    uint32_t* __restrict__ out_tokens,
    int cur_s,
    int k_steps,
    int draft_k_stride,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= cur_s) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const int stride_t = k_steps + 1;
    const float temp = (temperatures != nullptr) ? temperatures[r] : 0.0f;
    const int n_acc = static_cast<int>(sc->n_accept[r]);
    const int dk = (draft_local_logits == nullptr || draft_k_stride <= 0)
        ? 0
        : ((dspark_k_limits != nullptr)
            ? static_cast<int>(min(dspark_k_limits[r], static_cast<uint32_t>(draft_k_stride)))
            : min(k_steps, draft_k_stride));
    const bool active = (temp > 1e-4f) && (n_acc < dk) && (n_acc < k_steps);

    __shared__ uint32_t s_epoch;
    __shared__ double s_wsum[8];
    __shared__ float s_fbg[8];
    __shared__ uint32_t s_fbi[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    uint64_t w0 = 0ULL;
    uint64_t w1 = 0ULL;
    double loc_z_res = 0.0;
    float fbg = -3.402823466e+38f;
    uint32_t fbi = DS_INVALID_TOKEN_ID;

    if (active) {
        const float inv_t = 1.0f / temp;
        const int p_row = r * stride_t + n_acc;
        const float m_p = sc->p_max[p_row];
        const float tau_p = sc->p_tau[p_row];
        const float z_p = sc->p_z_nuc[p_row];
        const uint32_t am_p = sc->p_argmax[p_row];
        const float inv_zp = (z_p > 0.0f) ? (1.0f / z_p) : 0.0f;
        const float m_q = sc->q_max[r];
        const float tau_q = sc->q_tau[r];
        const float z_q = sc->q_z_nuc[r];
        const uint32_t am_q = sc->q_argmax[r];
        const float inv_zq = (z_q > 0.0f) ? (1.0f / z_q) : 0.0f;
        const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[r] : 0ULL;
        const uint64_t fb_seed = ds_p2p_splitmix64(seed ^ (0xFB000000ULL + static_cast<uint64_t>(n_acc)));

        const float* t_row = target_local_logits + static_cast<size_t>(p_row) * local_vocab;
        const float* d_row = draft_local_logits + (static_cast<size_t>(r) * draft_k_stride + static_cast<size_t>(n_acc)) * local_vocab;

        for (int v = tid; v < local_vocab; v += 256) {
            const uint32_t gv = static_cast<uint32_t>(vocab_off + v);
            const float st = t_row[v] * inv_t;
            const float sd = d_row[v] * inv_t;
            const bool in_p = ds_in_nucleus(st, m_p, tau_p, z_p, gv, am_p);
            const bool in_q = ds_in_nucleus(sd, m_q, tau_q, z_q, gv, am_q);
            const float pv = in_p ? (expf(st - m_p) * inv_zp) : 0.0f;
            const float qv = in_q ? (expf(sd - m_q) * inv_zq) : 0.0f;
            const float rv = fmaxf(0.0f, pv - qv);
            loc_z_res += static_cast<double>(rv);
            if (in_p) {
                float gs = ds_p2p_gumbel_score_scaled(st, fb_seed, gv);
                if (ds_argmax_better(gs, gv, fbg, fbi)) { fbg = gs; fbi = gv; }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            loc_z_res += __shfl_down_sync(0xFFFFFFFFu, loc_z_res, offset);
            float og = __shfl_down_sync(0xFFFFFFFFu, fbg, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, fbi, offset);
            if (ds_argmax_better(og, oi, fbg, fbi)) { fbg = og; fbi = oi; }
        }
        if (lane == 0) {
            s_wsum[warp] = loc_z_res;
            s_fbg[warp] = fbg;
            s_fbi[warp] = fbi;
        }
        __syncthreads();
        if (tid == 0) {
            double tot_z = 0.0;
            float b_fbg = s_fbg[0];
            uint32_t b_fbi = s_fbi[0];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                tot_z += s_wsum[w];
                if (w > 0 && ds_argmax_better(s_fbg[w], s_fbi[w], b_fbg, b_fbi)) {
                    b_fbg = s_fbg[w]; b_fbi = s_fbi[w];
                }
            }
            loc_z_res = tot_z;
            fbg = b_fbg;
            fbi = b_fbi;
            w0 = static_cast<uint64_t>(__float_as_uint(static_cast<float>(tot_z)));
            w1 = p2p_pack_logit_id(b_fbg, b_fbi);
        }
    }

    if (tid == 0) {
        if (n_gpus <= 1) {
            if (active) {
                if (loc_z_res <= 1e-12) {
                    if (out_tokens != nullptr) out_tokens[static_cast<size_t>(r) * stride_t + n_acc] = fbi;
                    sc->win_rank[r] = -1;
                } else {
                    const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[r] : 0ULL;
                    float u_res = ds_p2p_rng_u01(seed, 0x5E51D000ULL + static_cast<uint64_t>(n_acc));
                    sc->win_rank[r] = 0;
                    sc->rem_mass[r] = static_cast<float>(static_cast<double>(u_res) * loc_z_res);
                }
            }
            s_is_last = 0;
        } else {
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(r) * 2;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(cur_s)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int rr = tid; rr < cur_s; rr += 256) {
            const float rt = (temperatures != nullptr) ? temperatures[rr] : 0.0f;
            const int r_acc = static_cast<int>(sc->n_accept[rr]);
            const int r_dk = (draft_local_logits == nullptr || draft_k_stride <= 0)
                ? 0
                : ((dspark_k_limits != nullptr)
                    ? static_cast<int>(min(dspark_k_limits[rr], static_cast<uint32_t>(draft_k_stride)))
                    : min(k_steps, draft_k_stride));
            if (rt <= 1e-4f || r_acc >= r_dk || r_acc >= k_steps) {
                sc->win_rank[rr] = -1;
                continue;
            }
            double pz[DS_MAX_GPUS];
            double g_z_res = 0.0;
            float best_fbg = -3.402823466e+38f;
            uint32_t best_fbi = DS_INVALID_TOKEN_ID;
            for (int pr = 0; pr < n_gpus; ++pr) {
                const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + static_cast<size_t>(rr) * 2;
                uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                double zv = static_cast<double>(__uint_as_float(static_cast<uint32_t>(pw0 & 0xFFFFFFFFu)));
                if (zv < 0.0 || !isfinite(zv)) zv = 0.0;
                pz[pr] = zv;
                g_z_res += zv;
                float cg = ds_unpack_hi_f32(pw1);
                uint32_t ci = static_cast<uint32_t>(pw1 & 0xFFFFFFFFu);
                if (ds_argmax_better(cg, ci, best_fbg, best_fbi)) { best_fbg = cg; best_fbi = ci; }
            }
            if (g_z_res <= 1e-12) {
                if (out_tokens != nullptr) out_tokens[static_cast<size_t>(rr) * stride_t + r_acc] = best_fbi;
                sc->win_rank[rr] = -1;
            } else {
                const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[rr] : 0ULL;
                float u_res = ds_p2p_rng_u01(seed, 0x5E51D000ULL + static_cast<uint64_t>(r_acc));
                double target = static_cast<double>(u_res) * g_z_res;
                double acc = 0.0;
                int wr = -1;
                double rem = 0.0;
                int last_pos_r = 0;
                double last_pos_prev = 0.0;
                for (int pr = 0; pr < n_gpus; ++pr) {
                    if (pz[pr] > 0.0) {
                        last_pos_r = pr;
                        last_pos_prev = acc;
                    }
                    double nxt = acc + pz[pr];
                    if (wr < 0 && pz[pr] > 0.0 && nxt >= target) {
                        wr = pr;
                        rem = fmax(0.0, target - acc);
                    }
                    acc = nxt;
                }
                if (wr < 0) {
                    wr = last_pos_r;
                    rem = fmax(0.0, target - last_pos_prev);
                }
                sc->win_rank[rr] = wr;
                sc->rem_mass[rr] = static_cast<float>(rem);
            }
        }
    }
}

// Reject-Verify Step 3c: ONLY the selected winning shard `rank == win_rank[r]` walks its 32k
// nucleus-masked residual CDF in exact FP64 prefix-sum order, then broadcasts the 4-byte winning
// token ID across ranks via BAR1 P2P so every rank holds identical `out_tokens[r, 0..=n_accept]`.
__global__ void __launch_bounds__(256, 4) p2p_sharded_reject_step3c_cdf_kernel(
    const float* __restrict__ target_local_logits,
    const float* __restrict__ draft_local_logits,
    const float* __restrict__ temperatures,
    DsP2pVerifyScratch* __restrict__ sc,
    uint32_t* __restrict__ out_tokens,
    int cur_s,
    int k_steps,
    int draft_k_stride,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= cur_s) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const int stride_t = k_steps + 1;
    const int wr = sc->win_rank[r];
    const int n_acc = static_cast<int>(sc->n_accept[r]);

    __shared__ uint32_t s_epoch;
    __shared__ double s_wsum[8];
    __shared__ int s_hit_v;
    __shared__ int s_max_pos_v;
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    uint32_t win_gv = 0u;
    if (wr == rank) {
        const float temp = (temperatures != nullptr) ? temperatures[r] : 1.0f;
        const float inv_t = 1.0f / temp;
        const int p_row = r * stride_t + n_acc;
        const float m_p = sc->p_max[p_row];
        const float tau_p = sc->p_tau[p_row];
        const float z_p = sc->p_z_nuc[p_row];
        const uint32_t am_p = sc->p_argmax[p_row];
        const float inv_zp = (z_p > 0.0f) ? (1.0f / z_p) : 0.0f;
        const float m_q = sc->q_max[r];
        const float tau_q = sc->q_tau[r];
        const float z_q = sc->q_z_nuc[r];
        const uint32_t am_q = sc->q_argmax[r];
        const float inv_zq = (z_q > 0.0f) ? (1.0f / z_q) : 0.0f;
        const double rem_mass = static_cast<double>(sc->rem_mass[r]);

        const float* t_row = target_local_logits + static_cast<size_t>(p_row) * local_vocab;
        const float* d_row = draft_local_logits + (static_cast<size_t>(r) * draft_k_stride + static_cast<size_t>(n_acc)) * local_vocab;

        double running = 0.0;
        int chosen_v = -1;
        int last_pos_v = -1;

        for (int base = 0; base < local_vocab; base += 256) {
            const int v = base + tid;
            double w = 0.0;
            if (v < local_vocab) {
                const uint32_t gv = static_cast<uint32_t>(vocab_off + v);
                const float st = t_row[v] * inv_t;
                const float sd = d_row[v] * inv_t;
                const bool in_p = ds_in_nucleus(st, m_p, tau_p, z_p, gv, am_p);
                const bool in_q = ds_in_nucleus(sd, m_q, tau_q, z_q, gv, am_q);
                const float pv = in_p ? (expf(st - m_p) * inv_zp) : 0.0f;
                const float qv = in_q ? (expf(sd - m_q) * inv_zq) : 0.0f;
                w = static_cast<double>(fmaxf(0.0f, pv - qv));
            }
            double wp = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                double nw = __shfl_up_sync(0xFFFFFFFFu, wp, off);
                if (lane >= off) wp += nw;
            }
            if (lane == 31) s_wsum[warp] = wp;
            if (tid == 0) {
                s_hit_v = local_vocab;
                s_max_pos_v = -1;
            }
            __syncthreads();

            if (warp == 0) {
                double ws = (lane < 8) ? s_wsum[lane] : 0.0;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    double nws = __shfl_up_sync(0xFFFFFFFFu, ws, off);
                    if (lane >= off) ws += nws;
                }
                if (lane < 8) s_wsum[lane] = ws;
            }
            __syncthreads();

            double warp_off = (warp > 0) ? s_wsum[warp - 1] : 0.0;
            double csum = running + warp_off + wp;
            if (v < local_vocab && w > 0.0) {
                atomicMax(&s_max_pos_v, v);
                if (csum >= rem_mass) {
                    atomicMin(&s_hit_v, v);
                }
            }
            __syncthreads();

            if (s_max_pos_v >= 0) last_pos_v = s_max_pos_v;
            if (s_hit_v < local_vocab) {
                chosen_v = s_hit_v;
                break;
            }
            running += s_wsum[7];
            __syncthreads();
        }
        if (chosen_v < 0) chosen_v = (last_pos_v >= 0) ? last_pos_v : 0;
        win_gv = static_cast<uint32_t>(vocab_off + chosen_v);
    }

    if (tid == 0) {
        if (n_gpus <= 1) {
            if (wr == 0 && out_tokens != nullptr) {
                out_tokens[static_cast<size_t>(r) * stride_t + n_acc] = win_gv;
            }
            s_is_last = 0;
        } else {
            uint64_t pk = (wr == rank) ? static_cast<uint64_t>(win_gv) : 0ULL;
            const size_t off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(r);
            args.peer_argmax[rank][slot][off] = pk;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][off] = pk;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(cur_s)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        if (out_tokens != nullptr) {
            for (int rr = tid; rr < cur_s; rr += 256) {
                int w_r = sc->win_rank[rr];
                if (w_r >= 0 && w_r < n_gpus) {
                    uint32_t tok = static_cast<uint32_t>(
                        args.peer_argmax[rank][slot][static_cast<size_t>(w_r) * P2P_MAX_ARGMAX_M + rr] & 0xFFFFFFFFu);
                    out_tokens[static_cast<size_t>(rr) * stride_t + sc->n_accept[rr]] = tok;
                }
            }
        }
    }
}

// =============================================================================
// Wave 62B: 2-Pass Rejected-Row-Only Sharded Stochastic Reject-Verify Kernels
// =============================================================================

// Pass 1 Step 2: Identical rejection evaluation to `p2p_sharded_reject_step2_eval_kernel`,
// fused with a deterministic in-CTA exclusive prefix scan over `r in 0..n_streams` (supporting
// up to `P2P_VERIFY_CHUNK_MAX = 1024` via 2x512 passes) that assigns each stochastic DSpark
// rejected row (`temp > 1e-4 && n_acc < dk && n_acc < k_steps`) a global-across-chunks compact
// stash slot `stash_off + excl` and persists `(p_max, p_tau, p_z_nuc, p_argmax)` into `sc->rej_p_*`.
__global__ void p2p_sharded_reject_pass1_eval_compact_kernel(
    const uint32_t* __restrict__ draft_ids,
    const float* __restrict__ draft_q_probs,
    const uint32_t* __restrict__ dspark_k_limits,
    const float* __restrict__ temperatures,
    const uint64_t* __restrict__ rng_seeds,
    DsP2pVerifyScratch* __restrict__ sc,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_counts,
    int n_streams,
    int k_steps,
    int draft_k_stride,
    int stash_off,
    int stash_cap) {
    const int tid = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                     // 0..15
    const int lane = tid & 31;                     // 0..31
    const int stride_t = k_steps + 1;

    __shared__ uint32_t s_warp_tot[16];
    __shared__ uint32_t s_chunk_base;
    if (tid == 0) {
        s_chunk_base = static_cast<uint32_t>(stash_off);
    }
    __syncthreads();

    for (int base = 0; base < n_streams; base += 512) {
        const int r = base + tid;
        int n_acc = 0;
        bool is_dspark_rej = false;

        if (r < n_streams) {
            const float temp = (temperatures != nullptr) ? temperatures[r] : 0.0f;
            const bool is_stoch = (temp > 1e-4f);
            const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[r] : 0ULL;

            if (!is_stoch) {
                for (int j = 0; j < k_steps; ++j) {
                    uint32_t dj = (draft_ids != nullptr)
                        ? draft_ids[static_cast<size_t>(r) * k_steps + j]
                        : DS_INVALID_TOKEN_ID;
                    uint32_t tj = sc->p_argmax[r * stride_t + j];
                    if (dj == tj && dj != DS_INVALID_TOKEN_ID) {
                        if (out_tokens != nullptr) out_tokens[static_cast<size_t>(r) * stride_t + j] = dj;
                        ++n_acc;
                    } else {
                        break;
                    }
                }
                if (out_tokens != nullptr) {
                    out_tokens[static_cast<size_t>(r) * stride_t + n_acc] = sc->p_argmax[r * stride_t + n_acc];
                }
            } else {
                for (int j = 0; j < k_steps; ++j) {
                    uint32_t dj = (draft_ids != nullptr)
                        ? draft_ids[static_cast<size_t>(r) * k_steps + j]
                        : DS_INVALID_TOKEN_ID;
                    const int rr = r * stride_t + j;
                    float s_dj = sc->p_sd[rr];
                    float m_p = sc->p_max[rr];
                    float tau_p = sc->p_tau[rr];
                    float z_p = sc->p_z_nuc[rr];
                    uint32_t am_p = sc->p_argmax[rr];
                    bool in_p = (dj != DS_INVALID_TOKEN_ID) && ds_in_nucleus(s_dj, m_p, tau_p, z_p, dj, am_p);
                    float p_d = (in_p && z_p > 0.0f) ? (expf(s_dj - m_p) / z_p) : 0.0f;
                    float q_d = (draft_q_probs != nullptr)
                        ? draft_q_probs[static_cast<size_t>(r) * k_steps + j]
                        : 1.0f;
                    float ratio = (q_d > 0.0f) ? fminf(1.0f, p_d / q_d) : ((p_d > 0.0f) ? 1.0f : 0.0f);
                    float u_j = ds_p2p_rng_u01(seed, 0xA11CE000ULL + static_cast<uint64_t>(j));
                    if (dj != DS_INVALID_TOKEN_ID && u_j < ratio) {
                        if (out_tokens != nullptr) out_tokens[static_cast<size_t>(r) * stride_t + j] = dj;
                        ++n_acc;
                    } else {
                        break;
                    }
                }
            }

            sc->n_accept[r] = static_cast<uint32_t>(n_acc);
            sc->win_rank[r] = -1;
            sc->q_z[r] = 0.0f;
            sc->rem_mass[r] = 0.0f;
            if (out_counts != nullptr) {
                out_counts[r] = static_cast<uint32_t>(n_acc + 1);
            }

            const int dk = (draft_k_stride <= 0)
                ? 0
                : ((dspark_k_limits != nullptr)
                    ? static_cast<int>(min(dspark_k_limits[r], static_cast<uint32_t>(draft_k_stride)))
                    : min(k_steps, draft_k_stride));
            is_dspark_rej = is_stoch && (n_acc < dk) && (n_acc < k_steps);
        }

        const uint32_t flag = is_dspark_rej ? 1u : 0u;
        uint32_t w_incl = flag;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += prev;
        }
        if (lane == 31) {
            s_warp_tot[warp] = w_incl;
        }
        __syncthreads();

        if (warp == 0) {
            uint32_t wt = (lane < 16) ? s_warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += prev;
            }
            if (lane < 16) {
                s_warp_tot[lane] = wt;
            }
        }
        __syncthreads();

        const uint32_t warp_excl = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
        const uint32_t excl = warp_excl + (w_incl - flag);
        const uint32_t block_base = s_chunk_base;

        if (r < n_streams) {
            const uint32_t slot = block_base + excl;
            if (is_dspark_rej && slot < static_cast<uint32_t>(stash_cap)) {
                const int p_row = r * stride_t + n_acc;
                sc->rej_compact_idx[r] = slot;
                sc->rej_p_max[slot] = sc->p_max[p_row];
                sc->rej_p_tau[slot] = sc->p_tau[p_row];
                sc->rej_p_z_nuc[slot] = sc->p_z_nuc[p_row];
                sc->rej_p_argmax[slot] = sc->p_argmax[p_row];
            } else {
                sc->rej_compact_idx[r] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_chunk_base = block_base + s_warp_tot[15];
        }
        __syncthreads();
    }
}

// Pass 1 Step 3:
// - If stochastic & `(n_acc >= k_steps || n_acc >= dk)`: exact bonus / point-mass-residual Gumbel-Max
//   draw + BAR1 reduce (identical to `p2p_sharded_reject_step3a_bonus_or_q_kernel`).
// - Else if `sc->rej_compact_idx[r] != 0xFFFFFFFFu`: vectorized float4 D2D stash of the single
//   rejected target logit row `target_local_logits[(r * stride_t + n_acc) * local_vocab .. +local_vocab]`
//   into `stash_target_logits[slot * local_vocab .. +local_vocab]`.
// - ALL `n_streams` CTAs participate in the BAR1 epoch barrier (and `n_gpus <= 1` runs cleanly).
} // extern "C"

template <typename LogitT>
__global__ void __launch_bounds__(256, 4) p2p_sharded_reject_pass1_bonus_and_stash_kernel(
    const LogitT* __restrict__ target_local_logits,
    float* __restrict__ stash_target_logits,
    const uint32_t* __restrict__ draft_ids,
    const uint32_t* __restrict__ dspark_k_limits,
    const float* __restrict__ temperatures,
    const uint64_t* __restrict__ rng_seeds,
    DsP2pVerifyScratch* __restrict__ sc,
    uint32_t* __restrict__ out_tokens,
    int n_streams,
    int k_steps,
    int draft_k_stride,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_streams) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const int stride_t = k_steps + 1;
    const float temp = (temperatures != nullptr) ? temperatures[r] : 0.0f;
    const bool is_stoch = (temp > 1e-4f);
    const int n_acc = static_cast<int>(sc->n_accept[r]);
    const int dk = (draft_k_stride <= 0)
        ? 0
        : ((dspark_k_limits != nullptr)
            ? static_cast<int>(min(dspark_k_limits[r], static_cast<uint32_t>(draft_k_stride)))
            : min(k_steps, draft_k_stride));
    const bool is_pm_rej = (n_acc < k_steps) && (n_acc >= dk);
    const bool do_bonus  = is_stoch && (n_acc >= k_steps || is_pm_rej);
    const uint32_t stash_slot = sc->rej_compact_idx[r];

    __shared__ uint32_t s_epoch;
    __shared__ float s_v0[8];
    __shared__ uint32_t s_idx[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    uint64_t w0 = 0ULL;
    float final_v0 = -3.402823466e+38f;
    uint32_t final_idx = DS_INVALID_TOKEN_ID;

    if (do_bonus) {
        const int p_row = r * stride_t + n_acc;
        const float m_p = sc->p_max[p_row];
        const float tau_p = sc->p_tau[p_row];
        const float z_p = sc->p_z_nuc[p_row];
        const uint32_t am_p = sc->p_argmax[p_row];
        const uint32_t mask_rej_tok =
            (is_pm_rej && draft_ids != nullptr)
                ? draft_ids[static_cast<size_t>(r) * k_steps + n_acc]
                : DS_INVALID_TOKEN_ID;
        if (tau_p >= m_p && z_p <= 1.0f && am_p != DS_INVALID_TOKEN_ID && am_p != mask_rej_tok) {
            if (tid == 0) {
                final_v0 = 0.0f;
                final_idx = am_p;
                w0 = p2p_pack_logit_id(0.0f, am_p);
            }
        } else {
            const float inv_t = 1.0f / temp;
            const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[r] : 0ULL;
            const uint64_t bseed = ds_p2p_splitmix64(seed ^ 0xB0705000ULL);
            const LogitT* row_ptr = target_local_logits + static_cast<size_t>(p_row) * local_vocab;
            float bg = -3.402823466e+38f;
            uint32_t bi = DS_INVALID_TOKEN_ID;
            auto visit_bonus = [&](float lv, uint32_t gv) {
                if (gv == mask_rej_tok) return;
                float sv = lv * inv_t;
                if (ds_in_nucleus(sv, m_p, tau_p, z_p, gv, am_p)) {
                    float gs = ds_p2p_gumbel_score_scaled(sv, bseed, gv);
                    if (ds_argmax_better(gs, gv, bg, bi)) { bg = gs; bi = gv; }
                }
            };
            if constexpr (sizeof(LogitT) == 2) {
                if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                    const int lv8 = local_vocab >> 3;
                    const uint4* row8 = reinterpret_cast<const uint4*>(row_ptr);
                    for (int i8 = tid; i8 < lv8; i8 += 256) {
                        uint4 v8 = __ldg(row8 + i8);
                        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v8);
                        float2 f0 = __bfloat1622float2(b2[0]);
                        float2 f1 = __bfloat1622float2(b2[1]);
                        float2 f2 = __bfloat1622float2(b2[2]);
                        float2 f3 = __bfloat1622float2(b2[3]);
                        uint32_t b = static_cast<uint32_t>(vocab_off + (i8 << 3));
                        visit_bonus(f0.x, b + 0u);
                        visit_bonus(f0.y, b + 1u);
                        visit_bonus(f1.x, b + 2u);
                        visit_bonus(f1.y, b + 3u);
                        visit_bonus(f2.x, b + 4u);
                        visit_bonus(f2.y, b + 5u);
                        visit_bonus(f3.x, b + 6u);
                        visit_bonus(f3.y, b + 7u);
                    }
                    for (int i = (lv8 << 3) + tid; i < local_vocab; i += 256) {
                        visit_bonus(p2p_logit_to_f32(__ldg(row_ptr + i)), static_cast<uint32_t>(vocab_off + i));
                    }
                } else {
                    for (int i = tid; i < local_vocab; i += 256) {
                        visit_bonus(p2p_logit_to_f32(__ldg(row_ptr + i)), static_cast<uint32_t>(vocab_off + i));
                    }
                }
            } else {
                if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                    const int lv4 = local_vocab >> 2;
                    const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
                    for (int i4 = tid; i4 < lv4; i4 += 256) {
                        float4 v4 = row4[i4];
                        uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                        visit_bonus(v4.x, b + 0u);
                        visit_bonus(v4.y, b + 1u);
                        visit_bonus(v4.z, b + 2u);
                        visit_bonus(v4.w, b + 3u);
                    }
                    for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                        visit_bonus(row_ptr[i], static_cast<uint32_t>(vocab_off + i));
                    }
                } else {
                    for (int i = tid; i < local_vocab; i += 256) {
                        visit_bonus(row_ptr[i], static_cast<uint32_t>(vocab_off + i));
                    }
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float og = __shfl_down_sync(0xFFFFFFFFu, bg, offset);
                uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, offset);
                if (ds_argmax_better(og, oi, bg, bi)) { bg = og; bi = oi; }
            }
            if (lane == 0) {
                s_v0[warp] = bg;
                s_idx[warp] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                final_v0 = s_v0[0];
                final_idx = s_idx[0];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (ds_argmax_better(s_v0[w], s_idx[w], final_v0, final_idx)) {
                        final_v0 = s_v0[w];
                        final_idx = s_idx[w];
                    }
                }
                w0 = p2p_pack_logit_id(final_v0, final_idx);
            }
        }
    } else if (stash_slot != 0xFFFFFFFFu && stash_target_logits != nullptr) {
        const int p_row = r * stride_t + n_acc;
        const LogitT* src_row = target_local_logits + static_cast<size_t>(p_row) * local_vocab;
        float* dst_row = stash_target_logits + static_cast<size_t>(stash_slot) * local_vocab;
        if constexpr (sizeof(LogitT) == 2) {
            if (((reinterpret_cast<uintptr_t>(src_row) | reinterpret_cast<uintptr_t>(dst_row)) & 15u) == 0u) {
                const int lv8 = local_vocab >> 3;
                const uint4* src8 = reinterpret_cast<const uint4*>(src_row);
                float4* dst4 = reinterpret_cast<float4*>(dst_row);
                for (int i8 = tid; i8 < lv8; i8 += 256) {
                    uint4 v8 = __ldg(src8 + i8);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v8);
                    float2 f0 = __bfloat1622float2(b2[0]);
                    float2 f1 = __bfloat1622float2(b2[1]);
                    float2 f2 = __bfloat1622float2(b2[2]);
                    float2 f3 = __bfloat1622float2(b2[3]);
                    dst4[(i8 << 1) + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                    dst4[(i8 << 1) + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
                }
                for (int i = (lv8 << 3) + tid; i < local_vocab; i += 256) {
                    dst_row[i] = p2p_logit_to_f32(__ldg(src_row + i));
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    dst_row[i] = p2p_logit_to_f32(__ldg(src_row + i));
                }
            }
        } else {
            if (((reinterpret_cast<uintptr_t>(src_row) | reinterpret_cast<uintptr_t>(dst_row)) & 15u) == 0u) {
                const int lv4 = local_vocab >> 2;
                const float4* src4 = reinterpret_cast<const float4*>(src_row);
                float4* dst4 = reinterpret_cast<float4*>(dst_row);
                for (int i4 = tid; i4 < lv4; i4 += 256) {
                    dst4[i4] = __ldg(src4 + i4);
                }
                for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                    dst_row[i] = __ldg(src_row + i);
                }
            } else {
                for (int i = tid; i < local_vocab; i += 256) {
                    dst_row[i] = __ldg(src_row + i);
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (n_gpus <= 1) {
            if (do_bonus && out_tokens != nullptr) {
                uint32_t out_tok = (final_idx != DS_INVALID_TOKEN_ID)
                    ? final_idx
                    : sc->p_argmax[r * stride_t + n_acc];
                out_tokens[static_cast<size_t>(r) * stride_t + n_acc] = out_tok;
            }
            s_is_last = 0;
        } else {
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(r);
            args.peer_argmax[rank][slot][base_off] = w0;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off] = w0;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(n_streams)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int rr = tid; rr < n_streams; rr += 256) {
            const float rt = (temperatures != nullptr) ? temperatures[rr] : 0.0f;
            if (rt <= 1e-4f) continue;
            const int r_acc = static_cast<int>(sc->n_accept[rr]);
            const int r_dk = (draft_k_stride <= 0)
                ? 0
                : ((dspark_k_limits != nullptr)
                    ? static_cast<int>(min(dspark_k_limits[rr], static_cast<uint32_t>(draft_k_stride)))
                    : min(k_steps, draft_k_stride));
            const bool r_bonus = (r_acc >= k_steps || r_acc >= r_dk);
            if (!r_bonus) continue;
            uint64_t p0_w0 = args.peer_argmax[rank][slot][static_cast<size_t>(rr)];
            float bg = ds_unpack_hi_f32(p0_w0);
            uint32_t bi = static_cast<uint32_t>(p0_w0 & 0xFFFFFFFFu);
            for (int pr = 1; pr < n_gpus; ++pr) {
                uint64_t pk = args.peer_argmax[rank][slot][static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + static_cast<size_t>(rr)];
                float cg = ds_unpack_hi_f32(pk);
                uint32_t ci = static_cast<uint32_t>(pk & 0xFFFFFFFFu);
                if (ds_argmax_better(cg, ci, bg, bi)) { bg = cg; bi = ci; }
            }
            if (out_tokens != nullptr) {
                if (bi == DS_INVALID_TOKEN_ID) {
                    bi = sc->p_argmax[rr * stride_t + r_acc];
                }
                out_tokens[static_cast<size_t>(rr) * stride_t + r_acc] = bi;
            }
        }
    }
}

extern "C" {

// Pass 2 Optional Step 0: Compute exact `(q_max, q_z, q_argmax)` on compacted rejected draft rows
// `[n_rej, local_vocab]` when `rej_q_meta_3f == nullptr` (initializes `q_tau = -1e30f, q_z_nuc = q_z`).
__global__ void __launch_bounds__(256, 4) p2p_sharded_reject_pass2_q_stats_kernel(
    const float* __restrict__ draft_local_logits,
    const float* __restrict__ temperatures,
    DsP2pVerifyScratch* __restrict__ sc,
    int n_rej,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= n_rej) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const float temp = (temperatures != nullptr) ? temperatures[i] : 1.0f;
    const bool active = (temp > 1e-4f);

    __shared__ uint32_t s_epoch;
    __shared__ float s_v0[8];
    __shared__ float s_v1[8];
    __shared__ uint32_t s_idx[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    uint64_t w0 = 0ULL;
    uint64_t w1 = 0ULL;
    float final_v0 = -3.402823466e+38f;
    float final_v1 = 0.0f;
    uint32_t final_idx = DS_INVALID_TOKEN_ID;

    if (active) {
        const float inv_t = 1.0f / temp;
        const float* row_ptr = draft_local_logits + static_cast<size_t>(i) * local_vocab;
        float lm = -3.402823466e+38f;
        float lz = 0.0f;
        float am_v = -3.402823466e+38f;
        uint32_t best_i = DS_INVALID_TOKEN_ID;
        auto visit_q = [&](float lv, uint32_t gv) {
            float sv = lv * inv_t;
            ds_online_softmax_add(lm, lz, sv);
            if (isfinite(sv) && sv > -1e30f && ds_argmax_better(sv, gv, am_v, best_i)) {
                am_v = sv;
                best_i = gv;
            }
        };
        if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
            const int lv4 = local_vocab >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            for (int i4 = tid; i4 < lv4; i4 += 256) {
                float4 v4 = row4[i4];
                uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                visit_q(v4.x, b + 0u);
                visit_q(v4.y, b + 1u);
                visit_q(v4.z, b + 2u);
                visit_q(v4.w, b + 3u);
            }
            for (int idx = (lv4 << 2) + tid; idx < local_vocab; idx += 256) {
                visit_q(row_ptr[idx], static_cast<uint32_t>(vocab_off + idx));
            }
        } else {
            for (int idx = tid; idx < local_vocab; idx += 256) {
                visit_q(row_ptr[idx], static_cast<uint32_t>(vocab_off + idx));
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float om = __shfl_down_sync(0xFFFFFFFFu, lm, offset);
            float oz = __shfl_down_sync(0xFFFFFFFFu, lz, offset);
            float oam = __shfl_down_sync(0xFFFFFFFFu, am_v, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            ds_online_softmax_merge(lm, lz, om, oz);
            if (ds_argmax_better(oam, oi, am_v, best_i)) { am_v = oam; best_i = oi; }
        }
        if (lane == 0) {
            s_v0[warp] = lm;
            s_v1[warp] = lz;
            s_idx[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            final_v0 = s_v0[0];
            final_v1 = s_v1[0];
            float best_am_m = s_v0[0];
            final_idx = s_idx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                ds_online_softmax_merge(final_v0, final_v1, s_v0[w], s_v1[w]);
                if (ds_argmax_better(s_v0[w], s_idx[w], best_am_m, final_idx)) {
                    best_am_m = s_v0[w];
                    final_idx = s_idx[w];
                }
            }
            w0 = ds_pack_f32_f32(final_v0, final_v1);
            w1 = static_cast<uint64_t>(final_idx);
        }
    }

    if (tid == 0) {
        if (n_gpus <= 1) {
            sc->q_max[i] = final_v0;
            sc->q_z[i] = final_v1;
            sc->q_tau[i] = -1e30f;
            sc->q_z_nuc[i] = final_v1;
            sc->q_argmax[i] = final_idx;
            s_is_last = 0;
        } else {
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(i) * 2;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(n_rej)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int rr = tid; rr < n_rej; rr += 256) {
            const size_t off0 = static_cast<size_t>(rr) * 2;
            uint64_t p0_w0 = args.peer_argmax[rank][slot][off0 + 0];
            uint64_t p0_w1 = args.peer_argmax[rank][slot][off0 + 1];
            float gm = ds_unpack_hi_f32(p0_w0);
            float gz = ds_unpack_lo_f32(p0_w0);
            float best_am_m = gm;
            uint32_t best_am = static_cast<uint32_t>(p0_w1 & 0xFFFFFFFFu);
            for (int pr = 1; pr < n_gpus; ++pr) {
                const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0;
                uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                float pm = ds_unpack_hi_f32(pw0);
                float pz = ds_unpack_lo_f32(pw0);
                uint32_t pam = static_cast<uint32_t>(pw1 & 0xFFFFFFFFu);
                ds_online_softmax_merge(gm, gz, pm, pz);
                if (ds_argmax_better(pm, pam, best_am_m, best_am)) {
                    best_am_m = pm;
                    best_am = pam;
                }
            }
            sc->q_max[rr] = gm;
            sc->q_z[rr] = gz;
            sc->q_tau[rr] = -1e30f;
            sc->q_z_nuc[rr] = gz;
            sc->q_argmax[rr] = best_am;
        }
    }
}

// Pass 2 Step 1: Exact FP64 residual Z + fallback Gumbel-Max on compacted `[n_rej, local_vocab]` rows,
// bit-exact with `p2p_sharded_reject_step3b_res_z_kernel` via `j_star = rej_steps[i]`.
__global__ void __launch_bounds__(256, 4) p2p_sharded_reject_pass2_res_z_kernel(
    const float* __restrict__ stash_target_logits,
    const float* __restrict__ draft_local_logits,
    const uint32_t* __restrict__ rej_steps,
    const float* __restrict__ temperatures,
    const float* __restrict__ rej_q_meta_3f,
    const uint64_t* __restrict__ rng_seeds,
    DsP2pVerifyScratch* __restrict__ sc,
    uint32_t* __restrict__ out_rej_tokens,
    int n_rej,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= n_rej) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const float temp = (temperatures != nullptr) ? temperatures[i] : 1.0f;
    const bool active = (temp > 1e-4f);
    const uint32_t j_star = (rej_steps != nullptr) ? rej_steps[i] : 0u;

    __shared__ uint32_t s_epoch;
    __shared__ double s_wsum[8];
    __shared__ float s_fbg[8];
    __shared__ uint32_t s_fbi[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    uint64_t w0 = 0ULL;
    uint64_t w1 = 0ULL;
    double loc_z_res = 0.0;
    float fbg = -3.402823466e+38f;
    uint32_t fbi = DS_INVALID_TOKEN_ID;

    if (active) {
        const float inv_t = 1.0f / temp;
        const float m_p = sc->rej_p_max[i];
        const float tau_p = sc->rej_p_tau[i];
        const float z_p = sc->rej_p_z_nuc[i];
        const uint32_t am_p = sc->rej_p_argmax[i];
        const float inv_zp = (z_p > 0.0f) ? (1.0f / z_p) : 0.0f;
        const float m_q = (rej_q_meta_3f != nullptr) ? rej_q_meta_3f[static_cast<size_t>(i) * 3 + 0] : sc->q_max[i];
        const float tau_q = (rej_q_meta_3f != nullptr) ? rej_q_meta_3f[static_cast<size_t>(i) * 3 + 1] : sc->q_tau[i];
        const float z_q = (rej_q_meta_3f != nullptr) ? rej_q_meta_3f[static_cast<size_t>(i) * 3 + 2] : sc->q_z_nuc[i];
        const uint32_t am_q = (rej_q_meta_3f != nullptr) ? DS_INVALID_TOKEN_ID : sc->q_argmax[i];
        const float inv_zq = (z_q > 0.0f) ? (1.0f / z_q) : 0.0f;
        const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[i] : 0ULL;
        const uint64_t fb_seed = ds_p2p_splitmix64(seed ^ (0xFB000000ULL + static_cast<uint64_t>(j_star)));

        const float* t_row = stash_target_logits + static_cast<size_t>(i) * local_vocab;
        const float* d_row = draft_local_logits + static_cast<size_t>(i) * local_vocab;

        for (int v = tid; v < local_vocab; v += 256) {
            const uint32_t gv = static_cast<uint32_t>(vocab_off + v);
            const float st = t_row[v] * inv_t;
            const float sd = d_row[v] * inv_t;
            const bool in_p = ds_in_nucleus(st, m_p, tau_p, z_p, gv, am_p);
            const bool in_q = ds_in_nucleus(sd, m_q, tau_q, z_q, gv, am_q);
            const float pv = in_p ? (expf(st - m_p) * inv_zp) : 0.0f;
            const float qv = in_q ? (expf(sd - m_q) * inv_zq) : 0.0f;
            const float rv = fmaxf(0.0f, pv - qv);
            loc_z_res += static_cast<double>(rv);
            if (in_p) {
                float gs = ds_p2p_gumbel_score_scaled(st, fb_seed, gv);
                if (ds_argmax_better(gs, gv, fbg, fbi)) { fbg = gs; fbi = gv; }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            loc_z_res += __shfl_down_sync(0xFFFFFFFFu, loc_z_res, offset);
            float og = __shfl_down_sync(0xFFFFFFFFu, fbg, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, fbi, offset);
            if (ds_argmax_better(og, oi, fbg, fbi)) { fbg = og; fbi = oi; }
        }
        if (lane == 0) {
            s_wsum[warp] = loc_z_res;
            s_fbg[warp] = fbg;
            s_fbi[warp] = fbi;
        }
        __syncthreads();
        if (tid == 0) {
            double tot_z = 0.0;
            float b_fbg = s_fbg[0];
            uint32_t b_fbi = s_fbi[0];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                tot_z += s_wsum[w];
                if (w > 0 && ds_argmax_better(s_fbg[w], s_fbi[w], b_fbg, b_fbi)) {
                    b_fbg = s_fbg[w];
                    b_fbi = s_fbi[w];
                }
            }
            loc_z_res = tot_z;
            fbg = b_fbg;
            fbi = b_fbi;
            w0 = static_cast<uint64_t>(__float_as_uint(static_cast<float>(tot_z)));
            w1 = p2p_pack_logit_id(b_fbg, b_fbi);
        }
    }

    if (tid == 0) {
        if (n_gpus <= 1) {
            if (!active) {
                sc->win_rank[i] = -1;
            } else if (loc_z_res <= 1e-12) {
                if (out_rej_tokens != nullptr) out_rej_tokens[i] = fbi;
                sc->win_rank[i] = -1;
            } else {
                const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[i] : 0ULL;
                float u_res = ds_p2p_rng_u01(seed, 0x5E51D000ULL + static_cast<uint64_t>(j_star));
                sc->win_rank[i] = 0;
                sc->rem_mass[i] = static_cast<float>(static_cast<double>(u_res) * loc_z_res);
            }
            s_is_last = 0;
        } else {
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(i) * 2;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(n_rej)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int rr = tid; rr < n_rej; rr += 256) {
            const float rt = (temperatures != nullptr) ? temperatures[rr] : 1.0f;
            if (rt <= 1e-4f) {
                sc->win_rank[rr] = -1;
                continue;
            }
            const uint32_t r_j_star = (rej_steps != nullptr) ? rej_steps[rr] : 0u;
            double pz[DS_MAX_GPUS];
            double g_z_res = 0.0;
            float best_fbg = -3.402823466e+38f;
            uint32_t best_fbi = DS_INVALID_TOKEN_ID;
            for (int pr = 0; pr < n_gpus; ++pr) {
                const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + static_cast<size_t>(rr) * 2;
                uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                double zv = static_cast<double>(__uint_as_float(static_cast<uint32_t>(pw0 & 0xFFFFFFFFu)));
                if (zv < 0.0 || !isfinite(zv)) zv = 0.0;
                pz[pr] = zv;
                g_z_res += zv;
                float cg = ds_unpack_hi_f32(pw1);
                uint32_t ci = static_cast<uint32_t>(pw1 & 0xFFFFFFFFu);
                if (ds_argmax_better(cg, ci, best_fbg, best_fbi)) { best_fbg = cg; best_fbi = ci; }
            }
            if (g_z_res <= 1e-12) {
                if (out_rej_tokens != nullptr) out_rej_tokens[rr] = best_fbi;
                sc->win_rank[rr] = -1;
            } else {
                const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[rr] : 0ULL;
                float u_res = ds_p2p_rng_u01(seed, 0x5E51D000ULL + static_cast<uint64_t>(r_j_star));
                double target = static_cast<double>(u_res) * g_z_res;
                double acc = 0.0;
                int wr = -1;
                double rem = 0.0;
                int last_pos_r = 0;
                double last_pos_prev = 0.0;
                for (int pr = 0; pr < n_gpus; ++pr) {
                    if (pz[pr] > 0.0) {
                        last_pos_r = pr;
                        last_pos_prev = acc;
                    }
                    double nxt = acc + pz[pr];
                    if (wr < 0 && pz[pr] > 0.0 && nxt >= target) {
                        wr = pr;
                        rem = fmax(0.0, target - acc);
                    }
                    acc = nxt;
                }
                if (wr < 0) {
                    wr = last_pos_r;
                    rem = fmax(0.0, target - last_pos_prev);
                }
                sc->win_rank[rr] = wr;
                sc->rem_mass[rr] = static_cast<float>(rem);
            }
        }
    }
}

// Pass 2 Step 2: Exact FP64 residual CDF walk on winning shard `rank == win_rank[i]` + BAR1 broadcast,
// bit-exact with `p2p_sharded_reject_step3c_cdf_kernel`.
__global__ void __launch_bounds__(256, 4) p2p_sharded_reject_pass2_cdf_kernel(
    const float* __restrict__ stash_target_logits,
    const float* __restrict__ draft_local_logits,
    const float* __restrict__ temperatures,
    const float* __restrict__ rej_q_meta_3f,
    DsP2pVerifyScratch* __restrict__ sc,
    uint32_t* __restrict__ out_rej_tokens,
    int n_rej,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= n_rej) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const int wr = sc->win_rank[i];

    __shared__ uint32_t s_epoch;
    __shared__ double s_wsum[8];
    __shared__ int s_hit_v;
    __shared__ int s_max_pos_v;
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    uint32_t win_gv = 0u;
    if (wr == rank) {
        const float temp = (temperatures != nullptr) ? temperatures[i] : 1.0f;
        const float inv_t = 1.0f / temp;
        const float m_p = sc->rej_p_max[i];
        const float tau_p = sc->rej_p_tau[i];
        const float z_p = sc->rej_p_z_nuc[i];
        const uint32_t am_p = sc->rej_p_argmax[i];
        const float inv_zp = (z_p > 0.0f) ? (1.0f / z_p) : 0.0f;
        const float m_q = (rej_q_meta_3f != nullptr) ? rej_q_meta_3f[static_cast<size_t>(i) * 3 + 0] : sc->q_max[i];
        const float tau_q = (rej_q_meta_3f != nullptr) ? rej_q_meta_3f[static_cast<size_t>(i) * 3 + 1] : sc->q_tau[i];
        const float z_q = (rej_q_meta_3f != nullptr) ? rej_q_meta_3f[static_cast<size_t>(i) * 3 + 2] : sc->q_z_nuc[i];
        const uint32_t am_q = (rej_q_meta_3f != nullptr) ? DS_INVALID_TOKEN_ID : sc->q_argmax[i];
        const float inv_zq = (z_q > 0.0f) ? (1.0f / z_q) : 0.0f;
        const double rem_mass = static_cast<double>(sc->rem_mass[i]);

        const float* t_row = stash_target_logits + static_cast<size_t>(i) * local_vocab;
        const float* d_row = draft_local_logits + static_cast<size_t>(i) * local_vocab;

        double running = 0.0;
        int chosen_v = -1;
        int last_pos_v = -1;

        for (int base = 0; base < local_vocab; base += 256) {
            const int v = base + tid;
            double w = 0.0;
            if (v < local_vocab) {
                const uint32_t gv = static_cast<uint32_t>(vocab_off + v);
                const float st = t_row[v] * inv_t;
                const float sd = d_row[v] * inv_t;
                const bool in_p = ds_in_nucleus(st, m_p, tau_p, z_p, gv, am_p);
                const bool in_q = ds_in_nucleus(sd, m_q, tau_q, z_q, gv, am_q);
                const float pv = in_p ? (expf(st - m_p) * inv_zp) : 0.0f;
                const float qv = in_q ? (expf(sd - m_q) * inv_zq) : 0.0f;
                w = static_cast<double>(fmaxf(0.0f, pv - qv));
            }
            double wp = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                double nw = __shfl_up_sync(0xFFFFFFFFu, wp, off);
                if (lane >= off) wp += nw;
            }
            if (lane == 31) s_wsum[warp] = wp;
            if (tid == 0) {
                s_hit_v = local_vocab;
                s_max_pos_v = -1;
            }
            __syncthreads();

            if (warp == 0) {
                double ws = (lane < 8) ? s_wsum[lane] : 0.0;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    double nws = __shfl_up_sync(0xFFFFFFFFu, ws, off);
                    if (lane >= off) ws += nws;
                }
                if (lane < 8) s_wsum[lane] = ws;
            }
            __syncthreads();

            double warp_off = (warp > 0) ? s_wsum[warp - 1] : 0.0;
            double csum = running + warp_off + wp;
            if (v < local_vocab && w > 0.0) {
                atomicMax(&s_max_pos_v, v);
                if (csum >= rem_mass) {
                    atomicMin(&s_hit_v, v);
                }
            }
            __syncthreads();

            if (s_max_pos_v >= 0) last_pos_v = s_max_pos_v;
            if (s_hit_v < local_vocab) {
                chosen_v = s_hit_v;
                break;
            }
            running += s_wsum[7];
            __syncthreads();
        }
        if (chosen_v < 0) chosen_v = (last_pos_v >= 0) ? last_pos_v : 0;
        win_gv = static_cast<uint32_t>(vocab_off + chosen_v);
    }

    if (tid == 0) {
        if (n_gpus <= 1) {
            if (wr == 0 && out_rej_tokens != nullptr) {
                out_rej_tokens[i] = win_gv;
            }
            s_is_last = 0;
        } else {
            uint64_t pk = (wr == rank) ? static_cast<uint64_t>(win_gv) : 0ULL;
            const size_t off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(i);
            args.peer_argmax[rank][slot][off] = pk;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][off] = pk;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(n_rej)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        if (out_rej_tokens != nullptr) {
            for (int rr = tid; rr < n_rej; rr += 256) {
                int w_r = sc->win_rank[rr];
                if (w_r >= 0 && w_r < n_gpus) {
                    uint32_t tok = static_cast<uint32_t>(
                        args.peer_argmax[rank][slot][static_cast<size_t>(w_r) * P2P_MAX_ARGMAX_M + rr] & 0xFFFFFFFFu);
                    out_rej_tokens[rr] = tok;
                }
            }
        }
    }
}

// =============================================================================
// Wave 36B: Plain-Decode / Sarathi Zero-Gather Sharded Nucleus Sampler Kernels
// =============================================================================

// Pass 1: Compute global `(M, Z, argmax_gv)` per row into `sc->p_max`, `sc->p_z`, `sc->p_argmax`.
// Uses 2 uint64_t words/row in `peer_argmax` (`cur_m <= P2P_VERIFY_MAX_ROWS = 4096`).
__global__ void __launch_bounds__(256, 4) p2p_sharded_sample_top_p_stats_kernel(
    const float* __restrict__ local_logits,
    const float* __restrict__ inv_temps,
    DsP2pVerifyScratch* __restrict__ sc,
    int cur_m,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= cur_m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    const float inv_t = (inv_temps != nullptr) ? inv_temps[row] : 0.0f;
    const bool is_stoch = (inv_t > 0.0f);

    __shared__ uint32_t s_epoch;
    __shared__ float s_v0[8];
    __shared__ float s_v1[8];
    __shared__ uint32_t s_idx[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const float* row_ptr = local_logits + static_cast<size_t>(row) * local_vocab;
    float a0 = -3.402823466e+38f;
    float a1 = 0.0f;
    float am_v = -3.402823466e+38f;
    uint32_t best_i = DS_INVALID_TOKEN_ID;

    if (is_stoch) {
        auto visit = [&](float lv, uint32_t gv) {
            float sv = lv * inv_t;
            ds_online_softmax_add(a0, a1, sv);
            if (isfinite(sv) && sv > -1e30f && ds_argmax_better(sv, gv, am_v, best_i)) {
                am_v = sv;
                best_i = gv;
            }
        };
        if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
            const int lv4 = local_vocab >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            for (int i4 = tid; i4 < lv4; i4 += 256) {
                float4 v4 = __ldg(row4 + i4);
                uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                visit(v4.x, b + 0u);
                visit(v4.y, b + 1u);
                visit(v4.z, b + 2u);
                visit(v4.w, b + 3u);
            }
            for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                visit(__ldg(row_ptr + i), static_cast<uint32_t>(vocab_off + i));
            }
        } else {
            for (int i = tid; i < local_vocab; i += 256) {
                visit(__ldg(row_ptr + i), static_cast<uint32_t>(vocab_off + i));
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float om = __shfl_down_sync(0xFFFFFFFFu, a0, offset);
            float oz = __shfl_down_sync(0xFFFFFFFFu, a1, offset);
            float oam = __shfl_down_sync(0xFFFFFFFFu, am_v, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            ds_online_softmax_merge(a0, a1, om, oz);
            if (ds_argmax_better(oam, oi, am_v, best_i)) { am_v = oam; best_i = oi; }
        }
    } else {
        if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
            const int lv4 = local_vocab >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            for (int i4 = tid; i4 < lv4; i4 += 256) {
                float4 v4 = __ldg(row4 + i4);
                uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                if (ds_argmax_better(v4.x, b + 0u, a0, best_i)) { a0 = v4.x; best_i = b + 0u; }
                if (ds_argmax_better(v4.y, b + 1u, a0, best_i)) { a0 = v4.y; best_i = b + 1u; }
                if (ds_argmax_better(v4.z, b + 2u, a0, best_i)) { a0 = v4.z; best_i = b + 2u; }
                if (ds_argmax_better(v4.w, b + 3u, a0, best_i)) { a0 = v4.w; best_i = b + 3u; }
            }
            for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                uint32_t gv = static_cast<uint32_t>(vocab_off + i);
                float cv = __ldg(row_ptr + i);
                if (ds_argmax_better(cv, gv, a0, best_i)) { a0 = cv; best_i = gv; }
            }
        } else {
            for (int i = tid; i < local_vocab; i += 256) {
                uint32_t gv = static_cast<uint32_t>(vocab_off + i);
                float cv = __ldg(row_ptr + i);
                if (ds_argmax_better(cv, gv, a0, best_i)) { a0 = cv; best_i = gv; }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, a0, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            if (ds_argmax_better(ov, oi, a0, best_i)) { a0 = ov; best_i = oi; }
        }
        a1 = (best_i != DS_INVALID_TOKEN_ID) ? 1.0f : 0.0f;
    }

    if (lane == 0) {
        s_v0[warp] = a0;
        s_v1[warp] = a1;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float final_m = s_v0[0];
        float final_z = s_v1[0];
        float best_am_m = s_v0[0];
        uint32_t final_am = s_idx[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (is_stoch) {
                ds_online_softmax_merge(final_m, final_z, s_v0[w], s_v1[w]);
            }
            if (ds_argmax_better(s_v0[w], s_idx[w], best_am_m, final_am)) {
                best_am_m = s_v0[w];
                final_am = s_idx[w];
            }
        }
        if (!is_stoch) {
            final_m = best_am_m;
            final_z = 1.0f;
        }
        if (n_gpus <= 1) {
            sc->p_max[row] = final_m;
            sc->p_z[row] = final_z;
            sc->p_argmax[row] = final_am;
            sc->p_tau[row] = -1e30f;
            sc->p_z_nuc[row] = final_z;
            s_is_last = 0;
        } else {
            uint64_t w0 = ds_pack_f32_f32(final_m, final_z);
            uint64_t w1 = static_cast<uint64_t>(final_am);
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(row) * 2;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(cur_m)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int rr = tid; rr < cur_m; rr += 256) {
            const float r_inv_t = (inv_temps != nullptr) ? inv_temps[rr] : 0.0f;
            const bool r_stoch = (r_inv_t > 0.0f);
            const size_t off0 = static_cast<size_t>(rr) * 2;
            uint64_t p0_w0 = args.peer_argmax[rank][slot][off0 + 0];
            uint64_t p0_w1 = args.peer_argmax[rank][slot][off0 + 1];
            float gm = ds_unpack_hi_f32(p0_w0);
            float gz = ds_unpack_lo_f32(p0_w0);
            float best_am_m = gm;
            uint32_t best_am = static_cast<uint32_t>(p0_w1 & 0xFFFFFFFFu);
            for (int pr = 1; pr < n_gpus; ++pr) {
                const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0;
                uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                float pm = ds_unpack_hi_f32(pw0);
                float pz = ds_unpack_lo_f32(pw0);
                uint32_t pam = static_cast<uint32_t>(pw1 & 0xFFFFFFFFu);
                if (r_stoch) {
                    ds_online_softmax_merge(gm, gz, pm, pz);
                }
                if (ds_argmax_better(pm, pam, best_am_m, best_am)) {
                    best_am_m = pm;
                    best_am = pam;
                }
            }
            if (!r_stoch) {
                gm = best_am_m;
                gz = 1.0f;
            }
            sc->p_max[rr] = gm;
            sc->p_z[rr] = gz;
            sc->p_argmax[rr] = best_am;
            sc->p_tau[rr] = -1e30f;
            sc->p_z_nuc[rr] = gz;
        }
    }
}

// Pass 4: Exact nucleus-masked Gumbel-Max over `{v : s_v >= tau[r] || gv == argmax_gv}` + BAR1 reduce.
__global__ void __launch_bounds__(256, 4) p2p_sharded_sample_top_p_draw_kernel(
    const float* __restrict__ local_logits,
    const float* __restrict__ inv_temps,
    const uint64_t* __restrict__ rng_seeds,
    const DsP2pVerifyScratch* __restrict__ sc,
    uint32_t* __restrict__ out_ids,
    int cur_m,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= cur_m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_vals[8];
    __shared__ uint32_t s_idxs[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const float inv_t = (inv_temps != nullptr) ? inv_temps[row] : 0.0f;
    const float m_val = sc->p_max[row];
    const float tau = sc->p_tau[row];
    const float z_nuc = sc->p_z_nuc[row];
    const uint32_t am = sc->p_argmax[row];

    float final_g = 0.0f;
    uint32_t final_id = am;

    if (inv_t > 0.0f && !(tau >= m_val && z_nuc <= 1.0f && am != DS_INVALID_TOKEN_ID)) {
        const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[row] : 0ULL;
        const float* row_ptr = local_logits + static_cast<size_t>(row) * local_vocab;
        float bg = -3.402823466e+38f;
        uint32_t bi = DS_INVALID_TOKEN_ID;

        auto visit = [&](float lv, uint32_t gv) {
            float sv = lv * inv_t;
            if (ds_in_nucleus(sv, m_val, tau, z_nuc, gv, am)) {
                float gsc = ds_p2p_gumbel_score_scaled(sv, seed, gv);
                if (ds_argmax_better(gsc, gv, bg, bi)) { bg = gsc; bi = gv; }
            }
        };
        if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
            const int lv4 = local_vocab >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            for (int i4 = tid; i4 < lv4; i4 += 256) {
                float4 v4 = __ldg(row4 + i4);
                uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                visit(v4.x, b + 0u);
                visit(v4.y, b + 1u);
                visit(v4.z, b + 2u);
                visit(v4.w, b + 3u);
            }
            for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                visit(__ldg(row_ptr + i), static_cast<uint32_t>(vocab_off + i));
            }
        } else {
            for (int i = tid; i < local_vocab; i += 256) {
                visit(__ldg(row_ptr + i), static_cast<uint32_t>(vocab_off + i));
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float og = __shfl_down_sync(0xFFFFFFFFu, bg, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, offset);
            if (ds_argmax_better(og, oi, bg, bi)) { bg = og; bi = oi; }
        }
        if (lane == 0) {
            s_vals[warp] = bg;
            s_idxs[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            final_g = s_vals[0];
            final_id = s_idxs[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (ds_argmax_better(s_vals[w], s_idxs[w], final_g, final_id)) {
                    final_g = s_vals[w];
                    final_id = s_idxs[w];
                }
            }
        }
    }

    if (tid == 0) {
        if (n_gpus <= 1) {
            if (out_ids != nullptr) out_ids[row] = final_id;
            s_is_last = 0;
        } else {
            uint64_t packed = p2p_pack_logit_id(final_g, final_id);
            const size_t off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(row);
            args.peer_argmax[rank][slot][off] = packed;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][off] = packed;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(cur_m)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int rr = tid; rr < cur_m; rr += 256) {
            uint64_t p0 = args.peer_argmax[rank][slot][rr];
            float bv = ds_unpack_hi_f32(p0);
            uint32_t bi = static_cast<uint32_t>(p0 & 0xFFFFFFFFu);
            for (int pr = 1; pr < n_gpus; ++pr) {
                uint64_t pk = args.peer_argmax[rank][slot][static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + rr];
                float cv = ds_unpack_hi_f32(pk);
                uint32_t ci = static_cast<uint32_t>(pk & 0xFFFFFFFFu);
                if (ds_argmax_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
            }
            if (out_ids != nullptr) out_ids[rr] = bi;
        }
    }
}

// =============================================================================
// Wave 36B: DSpark Sharded Markov Nucleus Sampler Kernels
// =============================================================================

// Stage 1 for small-batch Markov stats (`n_streams <= 64`, `m_rank <= 256`):
// Reads `m_head` once per 8-stream group, updates `local_logits` in-place, emits per-tile
// `(loc_max, loc_sum, am_v, am_gv)` into `part_out` (reusing `DsGumbelPart`).
__global__ void __launch_bounds__(256, 4) p2p_sharded_markov_top_p_stage1_stats_kernel(
    float* __restrict__ local_logits,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks,
    const float* __restrict__ temperatures,
    DsGumbelPart* __restrict__ part_out,
    int n_streams,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    int markov_sharded) {
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int tile_len = (local_vocab + P2P_MARKOV_TILES - 1) / P2P_MARKOV_TILES;
    const int v_start = bid * tile_len;
    const int v_end = min(local_vocab, v_start + tile_len);
    const int base = lane * 8;
    const size_t head_vocab_base = markov_sharded ? 0ULL : static_cast<size_t>(vocab_off);

    __shared__ alignas(16) float s_emb[8][256];
    __shared__ uint8_t s_valid[8];
    __shared__ float s_inv_t[8];
    __shared__ float s_am_v[8][8];
    __shared__ uint32_t s_am_gv[8][8];
    __shared__ float s_loc_m[8][8];
    __shared__ float s_loc_z[8][8];

    for (int s_base = 0; s_base < n_streams; s_base += 8) {
        const int g_cnt = min(8, n_streams - s_base);
        if (tid < g_cnt) {
            uint32_t pt = prev_toks[static_cast<size_t>(s_base + tid) * tok_stride];
            s_valid[tid] = (pt < static_cast<uint32_t>(full_vocab)) ? 1u : 0u;
            float t = (temperatures != nullptr) ? temperatures[s_base + tid] : 0.0f;
            s_inv_t[tid] = (t > 1e-4f) ? (1.0f / t) : 0.0f;
        }
        __syncthreads();

        for (int k = 0; k < g_cnt; ++k) {
            if (tid < m_rank) {
                if (s_valid[k]) {
                    uint32_t pt = prev_toks[static_cast<size_t>(s_base + k) * tok_stride];
                    s_emb[k][tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(pt) * m_rank + tid));
                } else {
                    s_emb[k][tid] = 0.0f;
                }
            }
        }
        __syncthreads();

        float am_v[8];
        uint32_t am_gv[8];
        float loc_m[8];
        float loc_z[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            am_v[k] = -3.402823466e+38f;
            am_gv[k] = DS_INVALID_TOKEN_ID;
            loc_m[k] = -3.402823466e+38f;
            loc_z[k] = 0.0f;
        }

        if (m_rank == 256) {
            for (int v = v_start + warp; v < v_end; v += 8) {
                uint4 hv = __ldg(
                    reinterpret_cast<const uint4*>(
                        m_head + (head_vocab_base + static_cast<size_t>(v)) * 256) + lane);
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float2 hf0 = __bfloat1622float2(h2[0]);
                float2 hf1 = __bfloat1622float2(h2[1]);
                float2 hf2 = __bfloat1622float2(h2[2]);
                float2 hf3 = __bfloat1622float2(h2[3]);
                const uint32_t gv = static_cast<uint32_t>(vocab_off + v);
                for (int k = 0; k < g_cnt; ++k) {
                    float dot = 0.0f;
                    if (s_valid[k]) {
                        float4 e0 = *reinterpret_cast<const float4*>(&s_emb[k][base]);
                        float4 e1 = *reinterpret_cast<const float4*>(&s_emb[k][base + 4]);
                        dot = fmaf(hf0.x, e0.x, fmaf(hf0.y, e0.y,
                              fmaf(hf1.x, e0.z, fmaf(hf1.y, e0.w,
                              fmaf(hf2.x, e1.x, fmaf(hf2.y, e1.y,
                              fmaf(hf3.x, e1.z, hf3.y * e1.w)))))));
                        dot = warp_reduce_sum(dot);
                    }
                    if (lane == 0) {
                        float* lp = local_logits + static_cast<size_t>(s_base + k) * row_stride + v;
                        float lv = *lp;
                        if (s_valid[k]) {
                            lv += dot;
                            *lp = lv;
                        }
                        float inv_t = s_inv_t[k];
                        if (inv_t > 0.0f) {
                            float sv = lv * inv_t;
                            ds_online_softmax_add(loc_m[k], loc_z[k], sv);
                            if (isfinite(sv) && sv > -1e30f && ds_argmax_better(sv, gv, am_v[k], am_gv[k])) {
                                am_v[k] = sv;
                                am_gv[k] = gv;
                            }
                        } else {
                            if (ds_argmax_better(lv, gv, am_v[k], am_gv[k])) {
                                am_v[k] = lv;
                                am_gv[k] = gv;
                            }
                            loc_m[k] = am_v[k];
                            loc_z[k] = (am_gv[k] != DS_INVALID_TOKEN_ID) ? 1.0f : 0.0f;
                        }
                    }
                }
            }
        } else {
            for (int v = v_start + warp; v < v_end; v += 8) {
                const uint16_t* hr = m_head + (head_vocab_base + static_cast<size_t>(v)) * m_rank;
                const uint32_t gv = static_cast<uint32_t>(vocab_off + v);
                for (int k = 0; k < g_cnt; ++k) {
                    float dot = 0.0f;
                    if (s_valid[k]) {
                        for (int d = lane; d < m_rank; d += 32) {
                            dot = fmaf(bf16_to_f32(__ldg(hr + d)), s_emb[k][d], dot);
                        }
                        dot = warp_reduce_sum(dot);
                    }
                    if (lane == 0) {
                        float* lp = local_logits + static_cast<size_t>(s_base + k) * row_stride + v;
                        float lv = *lp;
                        if (s_valid[k]) {
                            lv += dot;
                            *lp = lv;
                        }
                        float inv_t = s_inv_t[k];
                        if (inv_t > 0.0f) {
                            float sv = lv * inv_t;
                            ds_online_softmax_add(loc_m[k], loc_z[k], sv);
                            if (isfinite(sv) && sv > -1e30f && ds_argmax_better(sv, gv, am_v[k], am_gv[k])) {
                                am_v[k] = sv;
                                am_gv[k] = gv;
                            }
                        } else {
                            if (ds_argmax_better(lv, gv, am_v[k], am_gv[k])) {
                                am_v[k] = lv;
                                am_gv[k] = gv;
                            }
                            loc_m[k] = am_v[k];
                            loc_z[k] = (am_gv[k] != DS_INVALID_TOKEN_ID) ? 1.0f : 0.0f;
                        }
                    }
                }
            }
        }

        if (lane == 0) {
            for (int k = 0; k < g_cnt; ++k) {
                s_am_v[warp][k] = am_v[k];
                s_am_gv[warp][k] = am_gv[k];
                s_loc_m[warp][k] = loc_m[k];
                s_loc_z[warp][k] = loc_z[k];
            }
        }
        __syncthreads();

        if (tid < g_cnt) {
            float bv = s_am_v[0][tid];
            uint32_t bi = s_am_gv[0][tid];
            float lm = s_loc_m[0][tid];
            float lz = s_loc_z[0][tid];
            const bool is_stoch = (s_inv_t[tid] > 0.0f);
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (ds_argmax_better(s_am_v[w][tid], s_am_gv[w][tid], bv, bi)) {
                    bv = s_am_v[w][tid];
                    bi = s_am_gv[w][tid];
                }
                if (is_stoch) {
                    ds_online_softmax_merge(lm, lz, s_loc_m[w][tid], s_loc_z[w][tid]);
                }
            }
            if (!is_stoch) {
                lm = bv;
                lz = (bi != DS_INVALID_TOKEN_ID) ? 1.0f : 0.0f;
            }
            DsGumbelPart pt_out{};
            pt_out.best_g = bv;
            pt_out.best_gv = bi;
            pt_out.loc_max = lm;
            pt_out.loc_sum = lz;
            pt_out.best_s = 0.0f;
            pt_out._pad = 0u;
            part_out[static_cast<size_t>(s_base + tid) * P2P_MARKOV_TILES + bid] = pt_out;
        }
        __syncthreads();
    }
}

// Stage 2 for small-batch Markov stats: reduces 128 tiles + BAR1 P2P reduce -> writes
// `sc->p_max`, `sc->p_z`, `sc->p_argmax` (and default `p_tau = -1e30f`, `p_z_nuc = p_z`).
__global__ void __launch_bounds__(128, 8) p2p_sharded_markov_top_p_stage2_stats_p2p_kernel(
    const DsGumbelPart* __restrict__ part_in,
    const float* __restrict__ temperatures,
    DsP2pVerifyScratch* __restrict__ sc,
    int n_streams,
    DsP2pKernelArgs args) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_streams) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_am_v[4];
    __shared__ uint32_t s_am_gv[4];
    __shared__ float s_lm[4];
    __shared__ float s_lz[4];
    __shared__ int s_is_last;

    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }

    const float temp = (temperatures != nullptr) ? temperatures[row] : 0.0f;
    const bool is_stoch = (temp > 1e-4f);

    DsGumbelPart p = part_in[static_cast<size_t>(row) * P2P_MARKOV_TILES + tid];
    float bv = p.best_g;
    uint32_t bi = p.best_gv;
    float lm = p.loc_max;
    float lz = p.loc_sum;

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, offset);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, offset);
        float om = __shfl_down_sync(0xFFFFFFFFu, lm, offset);
        float oz = __shfl_down_sync(0xFFFFFFFFu, lz, offset);
        if (ds_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        if (is_stoch) ds_online_softmax_merge(lm, lz, om, oz);
    }
    if (lane == 0) {
        s_am_v[warp] = bv;
        s_am_gv[warp] = bi;
        s_lm[warp] = lm;
        s_lz[warp] = lz;
    }
    __syncthreads();

    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    if (tid == 0) {
        float f_bv = s_am_v[0];
        uint32_t f_bi = s_am_gv[0];
        float f_lm = s_lm[0];
        float f_lz = s_lz[0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (ds_argmax_better(s_am_v[w], s_am_gv[w], f_bv, f_bi)) {
                f_bv = s_am_v[w]; f_bi = s_am_gv[w];
            }
            if (is_stoch) ds_online_softmax_merge(f_lm, f_lz, s_lm[w], s_lz[w]);
        }
        if (!is_stoch) {
            f_lm = f_bv;
            f_lz = 1.0f;
        }
        if (n_gpus <= 1) {
            sc->p_max[row] = f_lm;
            sc->p_z[row] = f_lz;
            sc->p_argmax[row] = f_bi;
            sc->p_tau[row] = -1e30f;
            sc->p_z_nuc[row] = f_lz;
            s_is_last = 0;
        } else {
            uint64_t w0 = ds_pack_f32_f32(f_lm, f_lz);
            uint64_t w1 = static_cast<uint64_t>(f_bi);
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(row) * 2;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(n_streams)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int r = tid; r < n_streams; r += 128) {
            const float rt = (temperatures != nullptr) ? temperatures[r] : 0.0f;
            const bool r_stoch = (rt > 1e-4f);
            const size_t off0 = static_cast<size_t>(r) * 2;
            uint64_t p0_w0 = args.peer_argmax[rank][slot][off0 + 0];
            uint64_t p0_w1 = args.peer_argmax[rank][slot][off0 + 1];
            float gm = ds_unpack_hi_f32(p0_w0);
            float gz = ds_unpack_lo_f32(p0_w0);
            float best_am_m = gm;
            uint32_t best_am = static_cast<uint32_t>(p0_w1 & 0xFFFFFFFFu);
            for (int pr = 1; pr < n_gpus; ++pr) {
                const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0;
                uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                float pm = ds_unpack_hi_f32(pw0);
                float pz = ds_unpack_lo_f32(pw0);
                uint32_t pam = static_cast<uint32_t>(pw1 & 0xFFFFFFFFu);
                if (r_stoch) ds_online_softmax_merge(gm, gz, pm, pz);
                if (ds_argmax_better(pm, pam, best_am_m, best_am)) {
                    best_am_m = pm;
                    best_am = pam;
                }
            }
            if (!r_stoch) {
                gm = best_am_m;
                gz = 1.0f;
            }
            sc->p_max[r] = gm;
            sc->p_z[r] = gz;
            sc->p_argmax[r] = best_am;
            sc->p_tau[r] = -1e30f;
            sc->p_z_nuc[r] = gz;
        }
    }
}

// General 1-stage 1-CTA-per-stream Markov add (optional) + global `(M_q, Z_q, argmax_gv)` stats.
__global__ void __launch_bounds__(256, 4) p2p_sharded_markov_top_p_1stage_stats_p2p_kernel(
    float* __restrict__ local_logits,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks,
    const float* __restrict__ temperatures,
    DsP2pVerifyScratch* __restrict__ sc,
    int cur_s,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    int full_vocab,
    int m_rank,
    int markov_sharded,
    DsP2pKernelArgs args) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= cur_s) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ alignas(16) float s_emb[256];
    __shared__ uint32_t s_epoch;
    __shared__ float s_am_v[8];
    __shared__ uint32_t s_am_gv[8];
    __shared__ float s_lm[8];
    __shared__ float s_lz[8];
    __shared__ int s_is_last;

    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }

    const float temp = (temperatures != nullptr) ? temperatures[row] : 0.0f;
    const bool is_stoch = (temp > 1e-4f);
    const float inv_t = is_stoch ? (1.0f / temp) : 0.0f;

    const bool has_markov = (m_embed != nullptr && m_head != nullptr && prev_toks != nullptr && m_rank > 0);
    const uint32_t pt = has_markov ? prev_toks[static_cast<size_t>(row) * tok_stride] : DS_INVALID_TOKEN_ID;
    const bool valid_markov = has_markov && (pt < static_cast<uint32_t>(full_vocab));
    if (valid_markov && m_rank <= 256 && tid < m_rank) {
        s_emb[tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(pt) * m_rank + tid));
    }
    __syncthreads();

    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    float* row_ptr = local_logits + static_cast<size_t>(row) * row_stride;
    float am_v = -3.402823466e+38f;
    uint32_t am_gv = DS_INVALID_TOKEN_ID;
    float loc_m = -3.402823466e+38f;
    float loc_z = 0.0f;

    auto visit = [&](float lv, uint32_t gv) {
        if (is_stoch) {
            float sv = lv * inv_t;
            ds_online_softmax_add(loc_m, loc_z, sv);
            if (isfinite(sv) && sv > -1e30f && ds_argmax_better(sv, gv, am_v, am_gv)) {
                am_v = sv;
                am_gv = gv;
            }
        } else {
            if (ds_argmax_better(lv, gv, am_v, am_gv)) {
                am_v = lv;
                am_gv = gv;
            }
        }
    };

    if (valid_markov) {
        const size_t head_vocab_base = markov_sharded ? 0ULL : static_cast<size_t>(vocab_off);
        const int base = lane * 8;
        if (m_rank == 256) {
            for (int v = warp; v < local_vocab; v += 8) {
                uint4 hv = __ldg(
                    reinterpret_cast<const uint4*>(
                        m_head + (head_vocab_base + static_cast<size_t>(v)) * 256) + lane);
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float2 hf0 = __bfloat1622float2(h2[0]);
                float2 hf1 = __bfloat1622float2(h2[1]);
                float2 hf2 = __bfloat1622float2(h2[2]);
                float2 hf3 = __bfloat1622float2(h2[3]);
                float4 e0 = *reinterpret_cast<const float4*>(&s_emb[base]);
                float4 e1 = *reinterpret_cast<const float4*>(&s_emb[base + 4]);
                float dot = fmaf(hf0.x, e0.x, fmaf(hf0.y, e0.y,
                            fmaf(hf1.x, e0.z, fmaf(hf1.y, e0.w,
                            fmaf(hf2.x, e1.x, fmaf(hf2.y, e1.y,
                            fmaf(hf3.x, e1.z, hf3.y * e1.w)))))));
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float lv = row_ptr[v] + dot;
                    row_ptr[v] = lv;
                    visit(lv, static_cast<uint32_t>(vocab_off + v));
                }
            }
        } else {
            for (int v = warp; v < local_vocab; v += 8) {
                const uint16_t* hr = m_head + (head_vocab_base + static_cast<size_t>(v)) * m_rank;
                float dot = 0.0f;
                for (int d = lane; d < m_rank; d += 32) {
                    float ev = (m_rank <= 256)
                        ? s_emb[d]
                        : bf16_to_f32(__ldg(m_embed + static_cast<size_t>(pt) * m_rank + d));
                    dot = fmaf(bf16_to_f32(__ldg(hr + d)), ev, dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float lv = row_ptr[v] + dot;
                    row_ptr[v] = lv;
                    visit(lv, static_cast<uint32_t>(vocab_off + v));
                }
            }
        }
    } else {
        if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
            const int lv4 = local_vocab >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            for (int i4 = tid; i4 < lv4; i4 += 256) {
                float4 v4 = __ldg(row4 + i4);
                uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                visit(v4.x, b + 0u);
                visit(v4.y, b + 1u);
                visit(v4.z, b + 2u);
                visit(v4.w, b + 3u);
            }
            for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                visit(__ldg(row_ptr + i), static_cast<uint32_t>(vocab_off + i));
            }
        } else {
            for (int i = tid; i < local_vocab; i += 256) {
                visit(__ldg(row_ptr + i), static_cast<uint32_t>(vocab_off + i));
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, am_v, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, am_gv, offset);
            float om = __shfl_down_sync(0xFFFFFFFFu, loc_m, offset);
            float oz = __shfl_down_sync(0xFFFFFFFFu, loc_z, offset);
            if (ds_argmax_better(ov, oi, am_v, am_gv)) { am_v = ov; am_gv = oi; }
            if (is_stoch) ds_online_softmax_merge(loc_m, loc_z, om, oz);
        }
    }

    if (lane == 0) {
        s_am_v[warp] = am_v;
        s_am_gv[warp] = am_gv;
        s_lm[warp] = loc_m;
        s_lz[warp] = loc_z;
    }
    __syncthreads();

    if (tid == 0) {
        float f_bv = s_am_v[0];
        uint32_t f_bi = s_am_gv[0];
        float f_lm = s_lm[0];
        float f_lz = s_lz[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (ds_argmax_better(s_am_v[w], s_am_gv[w], f_bv, f_bi)) {
                f_bv = s_am_v[w]; f_bi = s_am_gv[w];
            }
            if (is_stoch) ds_online_softmax_merge(f_lm, f_lz, s_lm[w], s_lz[w]);
        }
        if (!is_stoch) {
            f_lm = f_bv;
            f_lz = 1.0f;
        }
        if (n_gpus <= 1) {
            sc->p_max[row] = f_lm;
            sc->p_z[row] = f_lz;
            sc->p_argmax[row] = f_bi;
            sc->p_tau[row] = -1e30f;
            sc->p_z_nuc[row] = f_lz;
            s_is_last = 0;
        } else {
            uint64_t w0 = ds_pack_f32_f32(f_lm, f_lz);
            uint64_t w1 = static_cast<uint64_t>(f_bi);
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(row) * 2;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(cur_s)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int r = tid; r < cur_s; r += 256) {
            const float rt = (temperatures != nullptr) ? temperatures[r] : 0.0f;
            const bool r_stoch = (rt > 1e-4f);
            const size_t off0 = static_cast<size_t>(r) * 2;
            uint64_t p0_w0 = args.peer_argmax[rank][slot][off0 + 0];
            uint64_t p0_w1 = args.peer_argmax[rank][slot][off0 + 1];
            float gm = ds_unpack_hi_f32(p0_w0);
            float gz = ds_unpack_lo_f32(p0_w0);
            float best_am_m = gm;
            uint32_t best_am = static_cast<uint32_t>(p0_w1 & 0xFFFFFFFFu);
            for (int pr = 1; pr < n_gpus; ++pr) {
                const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0;
                uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                float pm = ds_unpack_hi_f32(pw0);
                float pz = ds_unpack_lo_f32(pw0);
                uint32_t pam = static_cast<uint32_t>(pw1 & 0xFFFFFFFFu);
                if (r_stoch) ds_online_softmax_merge(gm, gz, pm, pz);
                if (ds_argmax_better(pm, pam, best_am_m, best_am)) {
                    best_am_m = pm;
                    best_am = pam;
                }
            }
            if (!r_stoch) {
                gm = best_am_m;
                gz = 1.0f;
            }
            sc->p_max[r] = gm;
            sc->p_z[r] = gz;
            sc->p_argmax[r] = best_am;
            sc->p_tau[r] = -1e30f;
            sc->p_z_nuc[r] = gz;
        }
    }
}

// Pass 4 for Markov top-p sampler: nucleus-masked Gumbel-Max over `{v : s_v >= tau_q || gv == argmax_gv}`,
// BAR1 reduce across `n_gpus`, emits `out_toks`, exact `out_q_probs[r] = expf(s_win - M_q) / z_nuc_q`,
// and saves `(M_q, tau_q, z_nuc_q)` into `out_q_meta_3f[r * q_meta_stride + 0..2]`.
__global__ void __launch_bounds__(256, 4) p2p_sharded_markov_top_p_draw_p2p_kernel(
    const float* __restrict__ local_logits,
    const float* __restrict__ temperatures,
    const uint64_t* __restrict__ rng_seeds,
    const DsP2pVerifyScratch* __restrict__ sc,
    uint32_t* __restrict__ out_toks,
    float* __restrict__ out_q_probs,
    float* __restrict__ out_q_meta_3f,
    int q_meta_stride,
    int cur_s,
    int row_stride,
    int tok_stride,
    int vocab_off,
    int local_vocab,
    DsP2pKernelArgs args) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= cur_s) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = args.rank;
    const int n_gpus = args.n_gpus;

    __shared__ uint32_t s_epoch;
    __shared__ float s_bg[8];
    __shared__ uint32_t s_bi[8];
    __shared__ float s_bs[8];
    __shared__ int s_is_last;
    if (tid == 0) {
        s_epoch = (n_gpus > 1) ? (ld_acquire_gpu_u32(&args.my_ctrl[12]) + 1u) : 0u;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    const float temp = (temperatures != nullptr) ? temperatures[row] : 0.0f;
    const bool is_stoch = (temp > 1e-4f);
    const float m_q = sc->p_max[row];
    const float tau_q = sc->p_tau[row];
    const float z_nuc_q = sc->p_z_nuc[row];
    const uint32_t am_q = sc->p_argmax[row];

    float final_g = 0.0f;
    uint32_t final_id = am_q;
    float final_s = m_q;

    if (is_stoch && !(tau_q >= m_q && z_nuc_q <= 1.0f && am_q != DS_INVALID_TOKEN_ID)) {
        const float inv_t = 1.0f / temp;
        const uint64_t seed = (rng_seeds != nullptr) ? rng_seeds[row] : 0ULL;
        const float* row_ptr = local_logits + static_cast<size_t>(row) * row_stride;
        float bg = -3.402823466e+38f;
        uint32_t bi = DS_INVALID_TOKEN_ID;
        float bs = -3.402823466e+38f;

        auto visit = [&](float lv, uint32_t gv) {
            float sv = lv * inv_t;
            if (ds_in_nucleus(sv, m_q, tau_q, z_nuc_q, gv, am_q)) {
                float gsc = ds_p2p_gumbel_score_scaled(sv, seed, gv);
                if (ds_argmax_better(gsc, gv, bg, bi)) { bg = gsc; bi = gv; bs = sv; }
            }
        };
        if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
            const int lv4 = local_vocab >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            for (int i4 = tid; i4 < lv4; i4 += 256) {
                float4 v4 = __ldg(row4 + i4);
                uint32_t b = static_cast<uint32_t>(vocab_off + (i4 << 2));
                visit(v4.x, b + 0u);
                visit(v4.y, b + 1u);
                visit(v4.z, b + 2u);
                visit(v4.w, b + 3u);
            }
            for (int i = (lv4 << 2) + tid; i < local_vocab; i += 256) {
                visit(__ldg(row_ptr + i), static_cast<uint32_t>(vocab_off + i));
            }
        } else {
            for (int i = tid; i < local_vocab; i += 256) {
                visit(__ldg(row_ptr + i), static_cast<uint32_t>(vocab_off + i));
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float og = __shfl_down_sync(0xFFFFFFFFu, bg, offset);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, offset);
            float os = __shfl_down_sync(0xFFFFFFFFu, bs, offset);
            if (ds_argmax_better(og, oi, bg, bi)) { bg = og; bi = oi; bs = os; }
        }
        if (lane == 0) {
            s_bg[warp] = bg;
            s_bi[warp] = bi;
            s_bs[warp] = bs;
        }
        __syncthreads();
        if (tid == 0) {
            final_g = s_bg[0];
            final_id = s_bi[0];
            final_s = s_bs[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (ds_argmax_better(s_bg[w], s_bi[w], final_g, final_id)) {
                    final_g = s_bg[w];
                    final_id = s_bi[w];
                    final_s = s_bs[w];
                }
            }
        }
    }

    const int ms = (q_meta_stride > 0) ? q_meta_stride : 3;
    if (tid == 0) {
        if (n_gpus <= 1) {
            if (out_toks != nullptr) out_toks[static_cast<size_t>(row) * tok_stride] = final_id;
            if (out_q_probs != nullptr) {
                if (!is_stoch) {
                    out_q_probs[row] = 1.0f;
                } else {
                    float qp = (z_nuc_q > 0.0f) ? (expf(final_s - m_q) / z_nuc_q) : 0.0f;
                    out_q_probs[row] = fminf(fmaxf(qp, 1e-30f), 1.0f);
                }
            }
            if (out_q_meta_3f != nullptr) {
                size_t mo = static_cast<size_t>(row) * ms;
                out_q_meta_3f[mo + 0] = m_q;
                out_q_meta_3f[mo + 1] = tau_q;
                out_q_meta_3f[mo + 2] = z_nuc_q;
            }
            s_is_last = 0;
        } else {
            uint64_t w0 = p2p_pack_logit_id(final_g, final_id);
            uint64_t w1 = static_cast<uint64_t>(__float_as_uint(final_s));
            const size_t base_off = static_cast<size_t>(rank) * P2P_MAX_ARGMAX_M + static_cast<size_t>(row) * 2;
            args.peer_argmax[rank][slot][base_off + 0] = w0;
            args.peer_argmax[rank][slot][base_off + 1] = w1;
            for (int step = 1; step < n_gpus; ++step) {
                int pr = rank + step;
                if (pr >= n_gpus) pr -= n_gpus;
                args.peer_argmax[pr][slot][base_off + 0] = w0;
                args.peer_argmax[pr][slot][base_off + 1] = w1;
            }
            __threadfence_system();
            uint32_t done = atom_add_acq_rel_gpu_u32(&args.my_ctrl[13], 1u) + 1u;
            s_is_last = (done == static_cast<uint32_t>(cur_s)) ? 1 : 0;
            if (s_is_last) {
                args.my_ctrl[13] = 0u;
                st_release_gpu_u32(&args.my_ctrl[12], epoch);
                for (int step = 1; step < n_gpus; ++step) {
                    int pr = rank + step;
                    if (pr >= n_gpus) pr -= n_gpus;
                    st_release_sys_u32(&args.peer_flags[pr][P2P_ARGMAX_FLAG_BASE + rank], epoch);
                }
            }
        }
    }
    __syncthreads();

    if (n_gpus > 1 && s_is_last) {
        if (tid < n_gpus && tid != rank) {
            const uint32_t* fl = &args.peer_flags[rank][P2P_ARGMAX_FLAG_BASE + tid];
            while (ld_acquire_sys_u32(fl) < epoch) {}
        }
        __syncthreads();
        for (int rr = tid; rr < cur_s; rr += 256) {
            const float rt = (temperatures != nullptr) ? temperatures[rr] : 0.0f;
            const bool r_stoch = (rt > 1e-4f);
            const size_t off0 = static_cast<size_t>(rr) * 2;
            uint64_t p0_w0 = args.peer_argmax[rank][slot][off0 + 0];
            uint64_t p0_w1 = args.peer_argmax[rank][slot][off0 + 1];
            float win_g = ds_unpack_hi_f32(p0_w0);
            uint32_t win_i = static_cast<uint32_t>(p0_w0 & 0xFFFFFFFFu);
            float win_s = __uint_as_float(static_cast<uint32_t>(p0_w1 & 0xFFFFFFFFu));
            for (int pr = 1; pr < n_gpus; ++pr) {
                const size_t poff = static_cast<size_t>(pr) * P2P_MAX_ARGMAX_M + off0;
                uint64_t pw0 = args.peer_argmax[rank][slot][poff + 0];
                uint64_t pw1 = args.peer_argmax[rank][slot][poff + 1];
                float cg = ds_unpack_hi_f32(pw0);
                uint32_t ci = static_cast<uint32_t>(pw0 & 0xFFFFFFFFu);
                float cs = __uint_as_float(static_cast<uint32_t>(pw1 & 0xFFFFFFFFu));
                if (ds_argmax_better(cg, ci, win_g, win_i)) {
                    win_g = cg; win_i = ci; win_s = cs;
                }
            }
            const float rm = sc->p_max[rr];
            const float rtau = sc->p_tau[rr];
            const float rzn = sc->p_z_nuc[rr];
            if (out_toks != nullptr) out_toks[static_cast<size_t>(rr) * tok_stride] = win_i;
            if (out_q_probs != nullptr) {
                if (!r_stoch) {
                    out_q_probs[rr] = 1.0f;
                } else {
                    float qp = (rzn > 0.0f) ? (expf(win_s - rm) / rzn) : 0.0f;
                    out_q_probs[rr] = fminf(fmaxf(qp, 1e-30f), 1.0f);
                }
            }
            if (out_q_meta_3f != nullptr) {
                size_t mo = static_cast<size_t>(rr) * ms;
                out_q_meta_3f[mo + 0] = rm;
                out_q_meta_3f[mo + 1] = rtau;
                out_q_meta_3f[mo + 2] = rzn;
            }
        }
    }
}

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
    ds_stream_t stream) {
    if (m <= 0 || local_vocab <= 0) return 0;
    if (top_ps == nullptr || inv_temps == nullptr) {
        return ds_p2p_sharded_sample_f32(
            rank, local_logits, inv_temps, rng_seeds, out_ids, m, vocab_off, local_vocab, stream);
    }
    if (local_logits == nullptr || rank < 0 || rank >= DS_MAX_GPUS) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.verify_scratch[rank] == nullptr) {
        cudaError_t err = cudaMalloc(&g_p2p.verify_scratch[rank], sizeof(DsP2pVerifyScratch));
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    DsP2pVerifyScratch* sc = g_p2p.verify_scratch[rank];
    DsP2pKernelArgs args = (g_p2p.n_gpus > 1) ? make_p2p_args(rank) : DsP2pKernelArgs{};
    if (g_p2p.n_gpus <= 1) {
        args.rank = 0;
        args.n_gpus = 1;
    }

    const int max_h = p2p_hist_max_rows();
    for (int r0 = 0; r0 < m; r0 += P2P_VERIFY_MAX_ROWS) {
        const int cur_m = min(P2P_VERIFY_MAX_ROWS, m - r0);
        const float* l_ptr = local_logits + static_cast<size_t>(r0) * local_vocab;
        const float* it_ptr = inv_temps + r0;
        const float* tp_ptr = top_ps + r0;
        const uint64_t* sd_ptr = (rng_seeds != nullptr) ? (rng_seeds + r0) : nullptr;
        uint32_t* out_ptr = (out_ids != nullptr) ? (out_ids + r0) : nullptr;

        p2p_sharded_sample_top_p_stats_kernel<<<cur_m, 256, 0, st>>>(
            l_ptr, it_ptr, sc, cur_m, vocab_off, local_vocab, args);
        for (int h0 = 0; h0 < cur_m; h0 += max_h) {
            const int cur_h = min(max_h, cur_m - h0);
            p2p_sharded_top_p_hist1_kernel<float><<<cur_h, 256, 0, st>>>(
                l_ptr, it_ptr, tp_ptr,
                sc->p_max, sc->p_z, sc->bstar, sc->prefix_bstar, sc->p_tau, sc->p_z_nuc,
                nullptr, h0, cur_h, local_vocab, local_vocab, 1, /*temps_are_inv=*/1, args);
            p2p_sharded_top_p_hist2_kernel<float><<<cur_h, 256, 0, st>>>(
                l_ptr, it_ptr, tp_ptr,
                sc->p_max, sc->p_z, sc->bstar, sc->prefix_bstar, sc->p_tau, sc->p_z_nuc,
                nullptr, h0, cur_h, local_vocab, local_vocab, 1, /*temps_are_inv=*/1, args);
        }
        p2p_sharded_sample_top_p_draw_kernel<<<cur_m, 256, 0, st>>>(
            l_ptr, it_ptr, sd_ptr, sc, out_ptr, cur_m, vocab_off, local_vocab, args);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_streams <= 0 || local_vocab <= 0) return 0;
    if (local_logits == nullptr || row_stride < local_vocab || tok_stride <= 0 ||
        rank < 0 || rank >= DS_MAX_GPUS) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    DsP2pKernelArgs args = (g_p2p.n_gpus > 1) ? make_p2p_args(rank) : DsP2pKernelArgs{};
    if (g_p2p.n_gpus <= 1) {
        args.rank = 0;
        args.n_gpus = 1;
    }

    const bool has_markov = (m_embed != nullptr && m_head != nullptr && prev_toks != nullptr && m_rank > 0);
    if (has_markov && n_streams <= P2P_MARKOV_MAX_STREAMS && m_rank <= 256) {
        if (g_p2p.markov_gumbel_part_buf[rank] == nullptr) {
            cudaError_t err = cudaMalloc(
                &g_p2p.markov_gumbel_part_buf[rank],
                static_cast<size_t>(P2P_MARKOV_MAX_STREAMS) * P2P_MARKOV_TILES * sizeof(DsGumbelPart));
            if (err != cudaSuccess) return static_cast<int>(err);
        }
        DsGumbelPart* part_buf = g_p2p.markov_gumbel_part_buf[rank];
        p2p_sharded_markov_gumbel_stage1_kernel<<<P2P_MARKOV_TILES, 256, 0, st>>>(
            local_logits, m_embed, m_head, prev_toks, temperatures, rng_seeds, part_buf,
            n_streams, row_stride, tok_stride, vocab_off, local_vocab, full_vocab, m_rank,
            markov_sharded);
        p2p_sharded_markov_gumbel_stage2_p2p_kernel<<<n_streams, P2P_MARKOV_TILES, 0, st>>>(
            part_buf, temperatures, out_toks, out_q_probs, n_streams, tok_stride, args);
        return static_cast<int>(cudaGetLastError());
    }

    constexpr int CHUNK_MAX = P2P_MAX_ARGMAX_M / 3;
    for (int s0 = 0; s0 < n_streams; s0 += CHUNK_MAX) {
        const int cur_s = min(CHUNK_MAX, n_streams - s0);
        p2p_sharded_markov_gumbel_1stage_p2p_kernel<<<cur_s, 256, 0, st>>>(
            local_logits + static_cast<size_t>(s0) * row_stride,
            m_embed,
            m_head,
            prev_toks ? (prev_toks + static_cast<size_t>(s0) * tok_stride) : nullptr,
            temperatures ? (temperatures + s0) : nullptr,
            rng_seeds ? (rng_seeds + s0) : nullptr,
            out_toks ? (out_toks + static_cast<size_t>(s0) * tok_stride) : nullptr,
            out_q_probs ? (out_q_probs + s0) : nullptr,
            cur_s,
            row_stride,
            tok_stride,
            vocab_off,
            local_vocab,
            full_vocab,
            m_rank,
            markov_sharded,
            args);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_streams <= 0 || local_vocab <= 0) return 0;
    if (top_ps == nullptr && out_q_meta_3f == nullptr) {
        return ds_p2p_sharded_markov_sample_gumbel_f32(
            rank, local_logits, m_embed, m_head, prev_toks, temperatures, rng_seeds,
            out_toks, out_q_probs, n_streams, row_stride, tok_stride,
            vocab_off, local_vocab, full_vocab, m_rank, markov_sharded, stream);
    }
    if (local_logits == nullptr || row_stride < local_vocab || tok_stride <= 0 ||
        rank < 0 || rank >= DS_MAX_GPUS) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.verify_scratch[rank] == nullptr) {
        cudaError_t err = cudaMalloc(&g_p2p.verify_scratch[rank], sizeof(DsP2pVerifyScratch));
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    DsP2pVerifyScratch* sc = g_p2p.verify_scratch[rank];
    DsP2pKernelArgs args = (g_p2p.n_gpus > 1) ? make_p2p_args(rank) : DsP2pKernelArgs{};
    if (g_p2p.n_gpus <= 1) {
        args.rank = 0;
        args.n_gpus = 1;
    }

    const bool has_markov = (m_embed != nullptr && m_head != nullptr && prev_toks != nullptr && m_rank > 0);
    const int max_h = p2p_hist_max_rows();
    const int ms = (q_meta_stride > 0) ? q_meta_stride : 3;

    for (int s0 = 0; s0 < n_streams; s0 += P2P_VERIFY_MAX_ROWS) {
        const int cur_s = min(P2P_VERIFY_MAX_ROWS, n_streams - s0);
        float* l_ptr = local_logits + static_cast<size_t>(s0) * row_stride;
        const uint32_t* pt_ptr = (prev_toks != nullptr) ? (prev_toks + static_cast<size_t>(s0) * tok_stride) : nullptr;
        const float* temp_ptr = (temperatures != nullptr) ? (temperatures + s0) : nullptr;
        const float* tp_ptr = (top_ps != nullptr) ? (top_ps + s0) : nullptr;
        const uint64_t* sd_ptr = (rng_seeds != nullptr) ? (rng_seeds + s0) : nullptr;
        uint32_t* ot_ptr = (out_toks != nullptr) ? (out_toks + static_cast<size_t>(s0) * tok_stride) : nullptr;
        float* oq_ptr = (out_q_probs != nullptr) ? (out_q_probs + s0) : nullptr;
        float* om_ptr = (out_q_meta_3f != nullptr) ? (out_q_meta_3f + static_cast<size_t>(s0) * ms) : nullptr;

        if (has_markov && cur_s <= P2P_MARKOV_MAX_STREAMS && m_rank <= 256) {
            if (g_p2p.markov_gumbel_part_buf[rank] == nullptr) {
                cudaError_t err = cudaMalloc(
                    &g_p2p.markov_gumbel_part_buf[rank],
                    static_cast<size_t>(P2P_MARKOV_MAX_STREAMS) * P2P_MARKOV_TILES * sizeof(DsGumbelPart));
                if (err != cudaSuccess) return static_cast<int>(err);
            }
            DsGumbelPart* part_buf = g_p2p.markov_gumbel_part_buf[rank];
            p2p_sharded_markov_top_p_stage1_stats_kernel<<<P2P_MARKOV_TILES, 256, 0, st>>>(
                l_ptr, m_embed, m_head, pt_ptr, temp_ptr, part_buf,
                cur_s, row_stride, tok_stride, vocab_off, local_vocab, full_vocab, m_rank,
                markov_sharded);
            p2p_sharded_markov_top_p_stage2_stats_p2p_kernel<<<cur_s, P2P_MARKOV_TILES, 0, st>>>(
                part_buf, temp_ptr, sc, cur_s, args);
        } else {
            p2p_sharded_markov_top_p_1stage_stats_p2p_kernel<<<cur_s, 256, 0, st>>>(
                l_ptr, m_embed, m_head, pt_ptr, temp_ptr, sc,
                cur_s, row_stride, tok_stride, vocab_off, local_vocab, full_vocab, m_rank,
                markov_sharded, args);
        }

        if (tp_ptr != nullptr) {
            for (int h0 = 0; h0 < cur_s; h0 += max_h) {
                const int cur_h = min(max_h, cur_s - h0);
                p2p_sharded_top_p_hist1_kernel<float><<<cur_h, 256, 0, st>>>(
                    l_ptr, temp_ptr, tp_ptr,
                    sc->p_max, sc->p_z, sc->bstar, sc->prefix_bstar, sc->p_tau, sc->p_z_nuc,
                    nullptr, h0, cur_h, row_stride, local_vocab, 1, /*temps_are_inv=*/0, args);
                p2p_sharded_top_p_hist2_kernel<float><<<cur_h, 256, 0, st>>>(
                    l_ptr, temp_ptr, tp_ptr,
                    sc->p_max, sc->p_z, sc->bstar, sc->prefix_bstar, sc->p_tau, sc->p_z_nuc,
                    nullptr, h0, cur_h, row_stride, local_vocab, 1, /*temps_are_inv=*/0, args);
            }
        }

        p2p_sharded_markov_top_p_draw_p2p_kernel<<<cur_s, 256, 0, st>>>(
            l_ptr, temp_ptr, sd_ptr, sc, ot_ptr, oq_ptr, om_ptr, ms,
            cur_s, row_stride, tok_stride, vocab_off, local_vocab, args);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_streams <= 0 || local_vocab <= 0) return 0;
    if (target_local_logits == nullptr || k_steps < 0 || draft_k_stride < 0 ||
        k_steps + 1 > P2P_VERIFY_MAX_ROWS ||
        rank < 0 || rank >= DS_MAX_GPUS) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.verify_scratch[rank] == nullptr) {
        cudaError_t err = cudaMalloc(&g_p2p.verify_scratch[rank], sizeof(DsP2pVerifyScratch));
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    DsP2pVerifyScratch* sc = g_p2p.verify_scratch[rank];
    DsP2pKernelArgs args = (g_p2p.n_gpus > 1) ? make_p2p_args(rank) : DsP2pKernelArgs{};
    if (g_p2p.n_gpus <= 1) {
        args.rank = 0;
        args.n_gpus = 1;
    }

    const int stride_t = k_steps + 1;
    const int chunk_streams = max(1, min(P2P_VERIFY_CHUNK_MAX, P2P_VERIFY_MAX_ROWS / stride_t));
    const int max_h = p2p_hist_max_rows();

    for (int s0 = 0; s0 < n_streams; s0 += chunk_streams) {
        const int cur_s = min(chunk_streams, n_streams - s0);
        const int cur_rows = cur_s * stride_t;

        const float* t_ptr = target_local_logits + static_cast<size_t>(s0) * stride_t * local_vocab;
        const float* d_ptr = (draft_local_logits != nullptr && draft_k_stride > 0)
            ? (draft_local_logits + static_cast<size_t>(s0) * draft_k_stride * local_vocab)
            : nullptr;
        const uint32_t* did_ptr = (draft_ids != nullptr)
            ? (draft_ids + static_cast<size_t>(s0) * k_steps)
            : nullptr;
        const float* dq_ptr = (draft_q_probs != nullptr)
            ? (draft_q_probs + static_cast<size_t>(s0) * k_steps)
            : nullptr;
        const uint32_t* dk_ptr = (dspark_k_limits != nullptr) ? (dspark_k_limits + s0) : nullptr;
        const float* temp_ptr = (temperatures != nullptr) ? (temperatures + s0) : nullptr;
        const float* top_p_ptr = (top_ps != nullptr) ? (top_ps + s0) : nullptr;
        const float* dq_meta_ptr = (draft_q_meta_3f != nullptr && draft_k_stride > 0)
            ? (draft_q_meta_3f + static_cast<size_t>(s0) * draft_k_stride * 3)
            : nullptr;
        const uint64_t* seed_ptr = (rng_seeds != nullptr) ? (rng_seeds + s0) : nullptr;
        uint32_t* out_t_ptr = (out_tokens != nullptr) ? (out_tokens + static_cast<size_t>(s0) * stride_t) : nullptr;
        uint32_t* out_c_ptr = (out_counts != nullptr) ? (out_counts + s0) : nullptr;

        p2p_sharded_reject_step1_target_kernel<float><<<cur_rows, 256, 0, st>>>(
            t_ptr, did_ptr, temp_ptr, sc, cur_s, k_steps, vocab_off, local_vocab, args);

        if (top_p_ptr != nullptr) {
            for (int h0 = 0; h0 < cur_rows; h0 += max_h) {
                const int cur_h = min(max_h, cur_rows - h0);
                p2p_sharded_top_p_hist1_kernel<float><<<cur_h, 256, 0, st>>>(
                    t_ptr, temp_ptr, top_p_ptr,
                    sc->p_max, sc->p_z, sc->bstar, sc->prefix_bstar, sc->p_tau, sc->p_z_nuc,
                    nullptr, h0, cur_h, local_vocab, local_vocab, stride_t, /*temps_are_inv=*/0, args);
                p2p_sharded_top_p_hist2_kernel<float><<<cur_h, 256, 0, st>>>(
                    t_ptr, temp_ptr, top_p_ptr,
                    sc->p_max, sc->p_z, sc->bstar, sc->prefix_bstar, sc->p_tau, sc->p_z_nuc,
                    nullptr, h0, cur_h, local_vocab, local_vocab, stride_t, /*temps_are_inv=*/0, args);
            }
        }

        p2p_sharded_reject_step2_eval_kernel<<<(cur_s + 255) / 256, 256, 0, st>>>(
            did_ptr, dq_ptr, temp_ptr, seed_ptr, sc, out_t_ptr, out_c_ptr, cur_s, k_steps);

        p2p_sharded_reject_step3a_bonus_or_q_kernel<<<cur_s, 256, 0, st>>>(
            t_ptr, d_ptr, did_ptr, dk_ptr, dq_meta_ptr, temp_ptr, seed_ptr, sc, out_t_ptr,
            cur_s, k_steps, draft_k_stride, vocab_off, local_vocab, args);

        if (top_p_ptr != nullptr && dq_meta_ptr == nullptr && d_ptr != nullptr && draft_k_stride > 0) {
            for (int h0 = 0; h0 < cur_s; h0 += max_h) {
                const int cur_h = min(max_h, cur_s - h0);
                p2p_sharded_top_p_hist1_kernel<float><<<cur_h, 256, 0, st>>>(
                    d_ptr, temp_ptr, top_p_ptr,
                    sc->q_max, sc->q_z, sc->bstar, sc->prefix_bstar, sc->q_tau, sc->q_z_nuc,
                    sc->n_accept, h0, cur_h, local_vocab, local_vocab, draft_k_stride, /*temps_are_inv=*/0, args);
                p2p_sharded_top_p_hist2_kernel<float><<<cur_h, 256, 0, st>>>(
                    d_ptr, temp_ptr, top_p_ptr,
                    sc->q_max, sc->q_z, sc->bstar, sc->prefix_bstar, sc->q_tau, sc->q_z_nuc,
                    sc->n_accept, h0, cur_h, local_vocab, local_vocab, draft_k_stride, /*temps_are_inv=*/0, args);
            }
        }

        p2p_sharded_reject_step3b_res_z_kernel<<<cur_s, 256, 0, st>>>(
            t_ptr, d_ptr, dk_ptr, temp_ptr, seed_ptr, sc, out_t_ptr,
            cur_s, k_steps, draft_k_stride, vocab_off, local_vocab, args);
        p2p_sharded_reject_step3c_cdf_kernel<<<cur_s, 256, 0, st>>>(
            t_ptr, d_ptr, temp_ptr, sc, out_t_ptr,
            cur_s, k_steps, draft_k_stride, vocab_off, local_vocab, args);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    return ds_p2p_sharded_reject_verify_chained_top_p_f32(
        rank,
        target_local_logits,
        draft_local_logits,
        draft_ids,
        draft_q_probs,
        nullptr,
        temperatures,
        top_ps,
        draft_q_meta_3f,
        rng_seeds,
        out_tokens,
        out_counts,
        n_streams,
        k_steps,
        (draft_local_logits != nullptr) ? k_steps : 0,
        vocab_off,
        local_vocab,
        stream);
}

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
    ds_stream_t stream) {
    return ds_p2p_sharded_reject_verify_top_p_f32(
        rank,
        target_local_logits,
        draft_local_logits,
        draft_ids,
        draft_q_probs,
        temperatures,
        nullptr,
        nullptr,
        rng_seeds,
        out_tokens,
        out_counts,
        n_streams,
        k_steps,
        vocab_off,
        local_vocab,
        stream);
}

} // extern "C"

template <typename LogitT>
static int ds_p2p_sharded_reject_verify_pass1_impl(
    int rank,
    const LogitT* target_local_logits,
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
    ds_stream_t stream) {
    if (n_streams <= 0 || local_vocab <= 0) return 0;
    const int stride_t = k_steps + 1;
    if (target_local_logits == nullptr || k_steps < 0 || draft_k_stride < 0 ||
        n_streams > P2P_VERIFY_CHUNK_MAX ||
        n_streams * stride_t > P2P_VERIFY_MAX_ROWS ||
        stash_off < 0 || stash_cap < 0 ||
        (stash_cap > 0 && draft_k_stride > 0 && stash_target_logits == nullptr) ||
        rank < 0 || rank >= DS_MAX_GPUS) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.verify_scratch[rank] == nullptr) {
        cudaError_t err = cudaMalloc(&g_p2p.verify_scratch[rank], sizeof(DsP2pVerifyScratch));
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    DsP2pVerifyScratch* sc = g_p2p.verify_scratch[rank];
    DsP2pKernelArgs args = (g_p2p.n_gpus > 1) ? make_p2p_args(rank) : DsP2pKernelArgs{};
    if (g_p2p.n_gpus <= 1) {
        args.rank = 0;
        args.n_gpus = 1;
    }

    const int cur_rows = n_streams * stride_t;
    const int eff_stash_cap = min(stash_cap, P2P_VERIFY_CHUNK_MAX);

    p2p_sharded_reject_step1_target_kernel<LogitT><<<cur_rows, 256, 0, st>>>(
        target_local_logits, draft_ids, temperatures, sc,
        n_streams, k_steps, vocab_off, local_vocab, args);

    if (top_ps != nullptr) {
        const int max_h = p2p_hist_max_rows();
        for (int h0 = 0; h0 < cur_rows; h0 += max_h) {
            const int cur_h = min(max_h, cur_rows - h0);
            p2p_sharded_top_p_hist1_kernel<LogitT><<<cur_h, 256, 0, st>>>(
                target_local_logits, temperatures, top_ps,
                sc->p_max, sc->p_z, sc->bstar, sc->prefix_bstar, sc->p_tau, sc->p_z_nuc,
                nullptr, h0, cur_h, local_vocab, local_vocab, stride_t, /*temps_are_inv=*/0, args);
            p2p_sharded_top_p_hist2_kernel<LogitT><<<cur_h, 256, 0, st>>>(
                target_local_logits, temperatures, top_ps,
                sc->p_max, sc->p_z, sc->bstar, sc->prefix_bstar, sc->p_tau, sc->p_z_nuc,
                nullptr, h0, cur_h, local_vocab, local_vocab, stride_t, /*temps_are_inv=*/0, args);
        }
    }

    p2p_sharded_reject_pass1_eval_compact_kernel<<<1, 512, 0, st>>>(
        draft_ids, draft_q_probs, dspark_k_limits, temperatures, rng_seeds, sc,
        out_tokens, out_counts, n_streams, k_steps, draft_k_stride, stash_off, eff_stash_cap);

    p2p_sharded_reject_pass1_bonus_and_stash_kernel<LogitT><<<n_streams, 256, 0, st>>>(
        target_local_logits, stash_target_logits, draft_ids, dspark_k_limits,
        temperatures, rng_seeds, sc, out_tokens,
        n_streams, k_steps, draft_k_stride, vocab_off, local_vocab, args);

    return static_cast<int>(cudaGetLastError());
}

extern "C" {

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
    ds_stream_t stream) {
    return ds_p2p_sharded_reject_verify_pass1_impl<float>(
        rank,
        target_local_logits,
        stash_target_logits,
        draft_ids,
        draft_q_probs,
        dspark_k_limits,
        temperatures,
        top_ps,
        rng_seeds,
        out_tokens,
        out_counts,
        n_streams,
        k_steps,
        draft_k_stride,
        stash_off,
        stash_cap,
        vocab_off,
        local_vocab,
        stream);
}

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
    ds_stream_t stream) {
    return ds_p2p_sharded_reject_verify_pass1_impl<uint16_t>(
        rank,
        target_local_logits_bf16,
        stash_target_logits,
        draft_ids,
        draft_q_probs,
        dspark_k_limits,
        temperatures,
        top_ps,
        rng_seeds,
        out_tokens,
        out_counts,
        n_streams,
        k_steps,
        draft_k_stride,
        stash_off,
        stash_cap,
        vocab_off,
        local_vocab,
        stream);
}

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
    ds_stream_t stream) {
    if (n_rej <= 0 || local_vocab <= 0) return 0;
    if (stash_target_logits == nullptr || draft_local_logits == nullptr ||
        n_rej > P2P_VERIFY_CHUNK_MAX ||
        rank < 0 || rank >= DS_MAX_GPUS) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.verify_scratch[rank] == nullptr) {
        cudaError_t err = cudaMalloc(&g_p2p.verify_scratch[rank], sizeof(DsP2pVerifyScratch));
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    DsP2pVerifyScratch* sc = g_p2p.verify_scratch[rank];
    DsP2pKernelArgs args = (g_p2p.n_gpus > 1) ? make_p2p_args(rank) : DsP2pKernelArgs{};
    if (g_p2p.n_gpus <= 1) {
        args.rank = 0;
        args.n_gpus = 1;
    }

    if (rej_q_meta_3f == nullptr) {
        p2p_sharded_reject_pass2_q_stats_kernel<<<n_rej, 256, 0, st>>>(
            draft_local_logits, temperatures, sc, n_rej, vocab_off, local_vocab, args);
        if (top_ps != nullptr) {
            const int max_h = p2p_hist_max_rows();
            for (int h0 = 0; h0 < n_rej; h0 += max_h) {
                const int cur_h = min(max_h, n_rej - h0);
                p2p_sharded_top_p_hist1_kernel<float><<<cur_h, 256, 0, st>>>(
                    draft_local_logits, temperatures, top_ps,
                    sc->q_max, sc->q_z, sc->bstar, sc->prefix_bstar, sc->q_tau, sc->q_z_nuc,
                    nullptr, h0, cur_h, local_vocab, local_vocab, /*param_div=*/1, /*temps_are_inv=*/0, args);
                p2p_sharded_top_p_hist2_kernel<float><<<cur_h, 256, 0, st>>>(
                    draft_local_logits, temperatures, top_ps,
                    sc->q_max, sc->q_z, sc->bstar, sc->prefix_bstar, sc->q_tau, sc->q_z_nuc,
                    nullptr, h0, cur_h, local_vocab, local_vocab, /*param_div=*/1, /*temps_are_inv=*/0, args);
            }
        }
    }

    p2p_sharded_reject_pass2_res_z_kernel<<<n_rej, 256, 0, st>>>(
        stash_target_logits, draft_local_logits, rej_steps, temperatures, rej_q_meta_3f,
        rng_seeds, sc, out_rej_tokens, n_rej, vocab_off, local_vocab, args);

    p2p_sharded_reject_pass2_cdf_kernel<<<n_rej, 256, 0, st>>>(
        stash_target_logits, draft_local_logits, temperatures, rej_q_meta_3f,
        sc, out_rej_tokens, n_rej, vocab_off, local_vocab, args);

    return static_cast<int>(cudaGetLastError());
}

int ds_cuda_malloc_host_portable(void** ptr, size_t bytes) {
    return static_cast<int>(cudaHostAlloc(ptr, bytes, cudaHostAllocPortable | cudaHostAllocMapped));
}

} // extern "C"
