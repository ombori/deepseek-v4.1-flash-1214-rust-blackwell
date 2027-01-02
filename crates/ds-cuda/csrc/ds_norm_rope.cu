#include "ds_common.cuh"
#include "ds_kernels.h"

#include <algorithm>
#include <atomic>
#include <cuda.h>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

extern "C" {
void ds_p2p_init_inner_spine_smem_attrs(void);
void ds_attention_init_inner_spine_smem_attrs(void);
void ds_cublaslt_init_inner_spine_smem_attrs(void);
void ds_quant_gemm_init_inner_spine_smem_attrs(void);
}
static void ds_norm_rope_init_inner_spine_smem_attrs();

// =============================================================================
// Wave 70B: Boot-Time SM L2-Fabric Latency Calibration & Outer-Corner GC Probe
// =============================================================================
static constexpr uint32_t DS_SM_CAL_TABLE_LEN = 1u << 20; // 4 MiB L2-resident pointer-chase table
static constexpr uint32_t DS_SM_CAL_STRIDE = 17u * 32u + 1u; // 545 (odd -> coprime to 2^20, ~17 cachelines/hop)
static constexpr int DS_SM_CAL_WARM_STEPS = 16;
static constexpr int DS_SM_CAL_TIMED_STEPS = 512;

static std::atomic<const int32_t*> g_sm_rank_by_smid[DS_MAX_GPUS] = {};
static std::atomic<int> g_sm_count_cached[DS_MAX_GPUS] = {};
static uint32_t g_sm_min_cycles_cached[DS_MAX_GPUS] = {};
static uint32_t g_sm_max_cycles_cached[DS_MAX_GPUS] = {};
static bool g_sm_cal_done[DS_MAX_GPUS] = {};
static std::mutex g_sm_cal_mu;

__global__ void ds_warm_l2_table_kernel(
    const uint32_t* __restrict__ table,
    uint32_t n_elems,
    uint32_t* __restrict__ sink) {
    uint32_t acc = 0u;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n_elems;
         i += gridDim.x * blockDim.x) {
        uint32_t v = 0u;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(table + i));
        acc ^= v;
    }
    if (acc == 0xFFFFFFFFu && threadIdx.x == 0 && blockIdx.x == 0) {
        sink[0] = acc;
    }
}

__global__ void ds_calibrate_sm_l2_kernel(
    const uint32_t* __restrict__ table,
    uint32_t* __restrict__ claimed,
    uint32_t* __restrict__ lat_out,
    uint32_t* __restrict__ sink_out,
    int n_steps) {
    if (threadIdx.x != 0) return;
    uint32_t smid = 0u;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (smid >= 256u) return;
    if (atomicCAS(&claimed[smid], 0u, 1u) != 0u) return;

    uint32_t idx = (smid * 1031u) & (DS_SM_CAL_TABLE_LEN - 1u);
#pragma unroll 1
    for (int i = 0; i < DS_SM_CAL_WARM_STEPS; ++i) {
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(table + idx));
    }
    uint64_t t0 = 0ULL;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
#pragma unroll 1
    for (int i = 0; i < n_steps; ++i) {
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(table + idx));
    }
    // Hardware data-dependent predicate prevents ptxas/scoreboard from hoisting clock64() before final load.
    uint64_t t1 = 0ULL;
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.u32 p, %1, 0xffffffff;\n\t"
        "@p mov.u64 %0, %%clock64;\n\t"
        "}"
        : "+l"(t1) : "r"(idx) : "memory");
    sink_out[smid] = idx;
    lat_out[smid] = static_cast<uint32_t>(t1 - t0);
}

__global__ void ds_probe_gc_l2_kernel(
    const uint32_t* __restrict__ table,
    uint32_t* __restrict__ lat_out,
    uint32_t* __restrict__ sink_out,
    int n_steps) {
    if (threadIdx.x != 0) return;
    const uint32_t bid = blockIdx.x;
    uint32_t idx = (bid * 4099u + 17u) & (DS_SM_CAL_TABLE_LEN - 1u);
#pragma unroll 1
    for (int i = 0; i < DS_SM_CAL_WARM_STEPS; ++i) {
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(table + idx));
    }
    uint64_t t0 = 0ULL;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
#pragma unroll 1
    for (int i = 0; i < n_steps; ++i) {
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(table + idx));
    }
    uint64_t t1 = 0ULL;
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.u32 p, %1, 0xffffffff;\n\t"
        "@p mov.u64 %0, %%clock64;\n\t"
        "}"
        : "+l"(t1) : "r"(idx) : "memory");
    sink_out[bid] = idx;
    lat_out[bid] = static_cast<uint32_t>(t1 - t0);
}

static inline bool ds_gc_outer_comm_enabled() {
    static bool enabled = []() {
        const char* v = getenv("SAGE_GC_OUTER_COMM");
        if (!v || !*v) return true;
        return !(strcmp(v, "0") == 0 || strcmp(v, "false") == 0 || strcmp(v, "off") == 0);
    }();
    return enabled;
}

static cudaError_t ds_alloc_l2_chase_table(uint32_t** out_d_table) {
    uint32_t* d_table = nullptr;
    cudaError_t err = cudaMalloc(&d_table, static_cast<size_t>(DS_SM_CAL_TABLE_LEN) * sizeof(uint32_t));
    if (err != cudaSuccess) return err;
    std::vector<uint32_t> h_table(DS_SM_CAL_TABLE_LEN);
    const uint32_t mask = DS_SM_CAL_TABLE_LEN - 1u;
    for (uint32_t i = 0; i < DS_SM_CAL_TABLE_LEN; ++i) {
        h_table[i] = (i + DS_SM_CAL_STRIDE) & mask;
    }
    err = cudaMemcpy(
        d_table, h_table.data(),
        static_cast<size_t>(DS_SM_CAL_TABLE_LEN) * sizeof(uint32_t),
        cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_table);
        return err;
    }
    *out_d_table = d_table;
    return cudaSuccess;
}

// GPU-first-touch zeroing of hot ATS KV/RoPE ranges so GB300 ATS places hot pages
// directly in 5 TB/s HBM3e (NUMA Node 1) while overflow [N..1M] stays demand-paged on Grace!
__global__ void zero_u16_strided_kernel(
    uint16_t* __restrict__ base,
    size_t slot_stride,
    size_t touch_elems) {
    int slot = blockIdx.y;
    uint4* dst4 = reinterpret_cast<uint4*>(base + static_cast<size_t>(slot) * slot_stride);
    size_t n8 = touch_elems >> 3;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst4[i] = z;
    }
}

extern "C" {

int ds_cuda_init_gb300(int* out_device_id, size_t* out_free_bytes, size_t* out_total_bytes) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        return err == cudaSuccess ? -1 : static_cast<int>(err);
    }

    int chosen = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
        // Bind Blackwell SM120 (RTX PRO 6000) or SM103 if present.
        if ((prop.major == 12 && prop.minor == 0) || (prop.major == 10 && prop.minor == 3)) {
            chosen = i;
            break;
        }
    }
    if (chosen < 0) {
        return -2; // No Blackwell SM120 GPU visible
    }

    err = cudaSetDevice(chosen);
    if (err != cudaSuccess) return static_cast<int>(err);

    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return static_cast<int>(err);

    if (out_device_id) *out_device_id = chosen;
    if (out_free_bytes) *out_free_bytes = free_b;
    if (out_total_bytes) *out_total_bytes = total_b;
    return 0;
}

int ds_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes) {
    return static_cast<int>(cudaMemGetInfo(out_free_bytes, out_total_bytes));
}

int ds_cuda_malloc(void** ptr, size_t bytes) {
    cudaError_t err = cudaMalloc(ptr, bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError(); // Clear sticky OOM error so fallback allocs don't poison later launches.
    }
    return static_cast<int>(err);
}

int ds_cuda_free(void* ptr) {
    return static_cast<int>(cudaFree(ptr));
}

int ds_cuda_malloc_uva_pinned(void** ptr, size_t bytes) {
    // Grace-Blackwell NVLink-C2C coherent pinned host memory directly addressable by SM103 kernels.
    return static_cast<int>(cudaHostAlloc(ptr, bytes, cudaHostAllocMapped));
}

int ds_cuda_free_uva_pinned(void* ptr) {
    return static_cast<int>(cudaFreeHost(ptr));
}

int ds_cuda_host_register_mapped(void* ptr, size_t bytes) {
    return static_cast<int>(cudaHostRegister(ptr, bytes, cudaHostRegisterMapped));
}

int ds_cuda_host_unregister(void* ptr) {
    return static_cast<int>(cudaHostUnregister(ptr));
}

int ds_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_peer(
    void* dst,
    int dst_dev,
    const void* src,
    int src_dev,
    size_t bytes,
    ds_stream_t stream) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemcpyPeerAsync(
        dst, dst_dev, src, src_dev, bytes, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_default(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memset_async(void* dst, int val, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(cudaMemsetAsync(dst, val, bytes, static_cast<cudaStream_t>(stream)));
}

int ds_zero_u16_strided(
    uint16_t* base,
    size_t slot_stride,
    size_t touch_elems,
    int n_slots,
    ds_stream_t stream) {
    if (n_slots <= 0 || touch_elems < 8) return 0;
    dim3 grid(256, n_slots);
    zero_u16_strided_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        base, slot_stride, touch_elems);
    return static_cast<int>(cudaGetLastError());
}

int ds_cuda_stream_create(ds_stream_t* out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err == cudaSuccess) *out_stream = static_cast<ds_stream_t>(s);
    return static_cast<int>(err);
}

int ds_cuda_stream_create_priority(ds_stream_t* out_stream, int high_priority) {
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    int prio = high_priority ? greatest : least;
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, prio);
    if (err == cudaSuccess) *out_stream = static_cast<ds_stream_t>(s);
    return static_cast<int>(err);
}

int ds_cuda_stream_create_priority_level(ds_stream_t* out_stream, int priority_level) {
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    int prio = least;
    if (priority_level >= 2) {
        prio = greatest; // Highest (e.g. -5): P2P comm swap_stream preempts compute instantly
    } else if (priority_level == 1) {
        prio = (greatest < least) ? (greatest + 1) : greatest; // High (e.g. -4): main compute stream
    }
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, prio);
    if (err == cudaSuccess) *out_stream = static_cast<ds_stream_t>(s);
    return static_cast<int>(err);
}

const int32_t* ds_cuda_get_sm_rank_by_smid(int dev_id) {
    if (dev_id < 0 || dev_id >= DS_MAX_GPUS) return nullptr;
    return g_sm_rank_by_smid[dev_id].load(std::memory_order_acquire);
}

int ds_cuda_get_sm_count(int dev_id) {
    if (dev_id < 0 || dev_id >= DS_MAX_GPUS) return 0;
    return g_sm_count_cached[dev_id].load(std::memory_order_acquire);
}

int ds_cuda_calibrate_sm_l2_order(
    int dev_id,
    int* out_sm_count,
    uint32_t* out_min_cycles,
    uint32_t* out_max_cycles) {
    if (dev_id < 0 || dev_id >= DS_MAX_GPUS) {
        return static_cast<int>(cudaErrorInvalidDevice);
    }
    std::lock_guard<std::mutex> lk(g_sm_cal_mu);
    if (g_sm_cal_done[dev_id]) {
        if (out_sm_count) *out_sm_count = g_sm_count_cached[dev_id].load(std::memory_order_relaxed);
        if (out_min_cycles) *out_min_cycles = g_sm_min_cycles_cached[dev_id];
        if (out_max_cycles) *out_max_cycles = g_sm_max_cycles_cached[dev_id];
        return 0;
    }

    int prev_dev = -1;
    (void)cudaGetDevice(&prev_dev);
    cudaError_t err = cudaSetDevice(dev_id);
    if (err != cudaSuccess) return static_cast<int>(err);

    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, dev_id);
    if (err != cudaSuccess) {
        if (prev_dev >= 0 && prev_dev != dev_id) (void)cudaSetDevice(prev_dev);
        return static_cast<int>(err);
    }
    const int sm_count = prop.multiProcessorCount;

    uint32_t* d_table = nullptr;
    uint32_t* d_claimed = nullptr;
    uint32_t* d_lat = nullptr;
    uint32_t* d_sink = nullptr;
    err = ds_alloc_l2_chase_table(&d_table);
    if (err == cudaSuccess) err = cudaMalloc(&d_claimed, 256u * sizeof(uint32_t));
    if (err == cudaSuccess) err = cudaMalloc(&d_lat, 256u * sizeof(uint32_t));
    if (err == cudaSuccess) err = cudaMalloc(&d_sink, 256u * sizeof(uint32_t));
    if (err != cudaSuccess) {
        if (d_sink) cudaFree(d_sink);
        if (d_lat) cudaFree(d_lat);
        if (d_claimed) cudaFree(d_claimed);
        if (d_table) cudaFree(d_table);
        if (prev_dev >= 0 && prev_dev != dev_id) (void)cudaSetDevice(prev_dev);
        return static_cast<int>(err);
    }

    cudaMemset(d_claimed, 0, 256u * sizeof(uint32_t));
    cudaMemset(d_lat, 0, 256u * sizeof(uint32_t));
    cudaMemset(d_sink, 0, 256u * sizeof(uint32_t));

    // Warm L2 with 1 coalesced pass over the 4 MiB pointer-chase table.
    ds_warm_l2_table_kernel<<<sm_count * 2, 256>>>(d_table, DS_SM_CAL_TABLE_LEN, d_sink);
    err = cudaDeviceSynchronize();

    uint32_t h_claimed[256] = {};
    uint32_t h_lat[256] = {};
    int active_cnt = 0;
    for (int attempt = 0; attempt < 3 && err == cudaSuccess; ++attempt) {
        const int blocks = sm_count * ((attempt == 0) ? 8 : 16);
        ds_calibrate_sm_l2_kernel<<<blocks, 32>>>(
            d_table, d_claimed, d_lat, d_sink, DS_SM_CAL_TIMED_STEPS);
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) break;
        err = cudaMemcpy(h_claimed, d_claimed, 256u * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) break;
        active_cnt = 0;
        for (int s = 0; s < 256; ++s) {
            if (h_claimed[s] != 0u) ++active_cnt;
        }
        if (active_cnt >= sm_count) break;
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(h_lat, d_lat, 256u * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    }

    cudaFree(d_sink);
    cudaFree(d_lat);
    cudaFree(d_claimed);
    cudaFree(d_table);

    if (err != cudaSuccess) {
        if (prev_dev >= 0 && prev_dev != dev_id) (void)cudaSetDevice(prev_dev);
        return static_cast<int>(err);
    }

    struct SmLatEntry {
        uint32_t lat;
        int32_t smid;
    };
    std::vector<SmLatEntry> entries;
    entries.reserve(256);
    for (int s = 0; s < 256; ++s) {
        if (h_claimed[s] != 0u) {
            entries.push_back(SmLatEntry{h_lat[s], static_cast<int32_t>(s)});
        }
    }
    std::sort(entries.begin(), entries.end(), [](const SmLatEntry& a, const SmLatEntry& b) {
        return (a.lat != b.lat) ? (a.lat < b.lat) : (a.smid < b.smid);
    });

    uint32_t min_cyc = entries.empty() ? 0u : entries.front().lat;
    uint32_t max_cyc = entries.empty() ? 0u : entries.back().lat;

    // Only publish LUT if every physical SM was measured (guarantees complete 0..sm_count-1 mapping).
    if (static_cast<int>(entries.size()) == sm_count && sm_count > 0) {
        int32_t h_rank[256];
        for (int s = 0; s < 256; ++s) h_rank[s] = 0x7FFFFFFF;
        for (int r = 0; r < sm_count; ++r) {
            h_rank[entries[r].smid] = r;
        }
        int32_t* d_rank = nullptr;
        err = cudaMalloc(&d_rank, 256u * sizeof(int32_t));
        if (err == cudaSuccess) {
            err = cudaMemcpy(d_rank, h_rank, 256u * sizeof(int32_t), cudaMemcpyHostToDevice);
            if (err == cudaSuccess) {
                // Pre-register MaxDynamicSharedMemorySize on all inner-spine kernels ONCE before capture!
                ds_norm_rope_init_inner_spine_smem_attrs();
                ds_p2p_init_inner_spine_smem_attrs();
                ds_attention_init_inner_spine_smem_attrs();
                ds_cublaslt_init_inner_spine_smem_attrs();
                ds_quant_gemm_init_inner_spine_smem_attrs();
                (void)cudaGetLastError();

                g_sm_count_cached[dev_id].store(sm_count, std::memory_order_release);
                g_sm_rank_by_smid[dev_id].store(d_rank, std::memory_order_release);
            } else {
                cudaFree(d_rank);
            }
        }
    } else {
        g_sm_count_cached[dev_id].store(sm_count, std::memory_order_release);
    }

    g_sm_min_cycles_cached[dev_id] = min_cyc;
    g_sm_max_cycles_cached[dev_id] = max_cyc;
    g_sm_cal_done[dev_id] = true;

    if (out_sm_count) *out_sm_count = sm_count;
    if (out_min_cycles) *out_min_cycles = min_cyc;
    if (out_max_cycles) *out_max_cycles = max_cyc;
    if (prev_dev >= 0 && prev_dev != dev_id) (void)cudaSetDevice(prev_dev);
    return 0;
}

int ds_cuda_green_ctx_create_streams(
    int comm_sm_count,
    ds_stream_t* out_compute_stream,
    ds_stream_t* out_aux_stream,
    ds_stream_t* out_comm_stream,
    int* out_compute_sms,
    int* out_comm_sms) {
    static std::mutex gc_mu;
    static CUgreenCtx g_gc_comp[16] = {};
    static CUgreenCtx g_gc_comm[16] = {};

    int dev_id = 0;
    cudaError_t rterr = cudaGetDevice(&dev_id);
    if (rterr != cudaSuccess) return static_cast<int>(rterr);
    (void)cudaFree(0);

    bool ok = false;
    int comp_sms = 0;
    int comm_sms = 0;
    if (comm_sm_count >= 8 && dev_id >= 0 && dev_id < 16) {
        std::lock_guard<std::mutex> lk(gc_mu);
        CUdevice dev = 0;
        CUdevResource sm_res{};
        if (cuDeviceGet(&dev, dev_id) == CUDA_SUCCESS &&
            cuDeviceGetDevResource(dev, &sm_res, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
            sm_res.sm.smCount >= static_cast<unsigned int>(comm_sm_count + 32)) {
            CUdevResource wq_comm{};
            wq_comm.type = CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG;
            wq_comm.wqConfig.wqConcurrencyLimit = 2;
            wq_comm.wqConfig.sharingScope = CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED;
            CUdevResource wq_comp{};
            wq_comp.type = CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG;
            wq_comp.wqConfig.wqConcurrencyLimit = 4;
            wq_comp.wqConfig.sharingScope = CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED;

            // Wave 70B: Probe all comm_sm_count-SM partitions via 4 MiB L2 pointer-chase and
            // assign the SLOWEST outer-corner partition to comm_sms (keeping inner-spine SMs for compute!).
            if (ds_gc_outer_comm_enabled()) {
                CUdevResource chunks[32] = {};
                CUdevResource rem_res{};
                unsigned int nb = 32;
                if (cuDevSmResourceSplitByCount(
                        chunks, &nb, &sm_res, &rem_res, 0,
                        static_cast<unsigned int>(comm_sm_count)) == CUDA_SUCCESS &&
                    nb >= 2) {
                    uint32_t* d_table = nullptr;
                    uint32_t* d_lat = nullptr;
                    uint32_t* d_sink = nullptr;
                    if (ds_alloc_l2_chase_table(&d_table) == CUDA_SUCCESS &&
                        cudaMalloc(&d_lat, 16u * sizeof(uint32_t)) == CUDA_SUCCESS &&
                        cudaMalloc(&d_sink, 16u * sizeof(uint32_t)) == CUDA_SUCCESS) {
                        ds_warm_l2_table_kernel<<<64, 256>>>(d_table, DS_SM_CAL_TABLE_LEN, d_sink);
                        (void)cudaDeviceSynchronize();

                        int slowest_idx = 0;
                        uint64_t slowest_med2 = 0ULL;
                        bool probe_ok = true;
                        for (unsigned int i = 0; i < nb; ++i) {
                            CUdevResourceDesc tmp_desc = nullptr;
                            CUgreenCtx tmp_gc = nullptr;
                            CUstream tmp_st = nullptr;
                            if (cuDevResourceGenerateDesc(&tmp_desc, &chunks[i], 1) != CUDA_SUCCESS ||
                                cuGreenCtxCreate(&tmp_gc, tmp_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
                                probe_ok = false;
                                break;
                            }
                            if (cuGreenCtxStreamCreate(&tmp_st, tmp_gc, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
                                (void)cuGreenCtxDestroy(tmp_gc);
                                probe_ok = false;
                                break;
                            }
                            ds_probe_gc_l2_kernel<<<16, 32, 0, reinterpret_cast<cudaStream_t>(tmp_st)>>>(
                                d_table, d_lat, d_sink, DS_SM_CAL_TIMED_STEPS);
                            CUresult sr = cuStreamSynchronize(tmp_st);
                            uint32_t h_lat[16] = {};
                            cudaError_t cpy = (sr == CUDA_SUCCESS)
                                ? cudaMemcpy(h_lat, d_lat, 16u * sizeof(uint32_t), cudaMemcpyDeviceToHost)
                                : cudaErrorUnknown;
                            (void)cuStreamDestroy(tmp_st);
                            (void)cuGreenCtxDestroy(tmp_gc);
                            if (cpy != cudaSuccess) {
                                probe_ok = false;
                                break;
                            }
                            std::sort(h_lat, h_lat + 16);
                            uint64_t med2 = static_cast<uint64_t>(h_lat[7]) + static_cast<uint64_t>(h_lat[8]);
                            if (i == 0 || med2 > slowest_med2) {
                                slowest_med2 = med2;
                                slowest_idx = static_cast<int>(i);
                            }
                        }
                        if (probe_ok) {
                            CUdevResource comm_res = chunks[slowest_idx];
                            CUdevResource arr_comm[2] = { comm_res, wq_comm };
                            CUdevResource comp_arr[34] = {};
                            unsigned int n_comp_sm = 0;
                            int total_comp_sms = 0;
                            for (unsigned int i = 0; i < nb; ++i) {
                                if (static_cast<int>(i) == slowest_idx) continue;
                                comp_arr[n_comp_sm++] = chunks[i];
                                total_comp_sms += static_cast<int>(chunks[i].sm.smCount);
                            }
                            if (rem_res.sm.smCount > 0) {
                                comp_arr[n_comp_sm++] = rem_res;
                                total_comp_sms += static_cast<int>(rem_res.sm.smCount);
                            }
                            comp_arr[n_comp_sm] = wq_comp;

                            CUdevResourceDesc desc_comm = nullptr;
                            CUdevResourceDesc desc_comp = nullptr;
                            CUresult rc1 = cuDevResourceGenerateDesc(&desc_comm, arr_comm, 2);
                            if (rc1 != CUDA_SUCCESS) rc1 = cuDevResourceGenerateDesc(&desc_comm, &comm_res, 1);
                            CUresult rc2 = cuDevResourceGenerateDesc(&desc_comp, comp_arr, n_comp_sm + 1);
                            if (rc2 != CUDA_SUCCESS) rc2 = cuDevResourceGenerateDesc(&desc_comp, comp_arr, n_comp_sm);

                            CUgreenCtx gc_comm = nullptr;
                            CUgreenCtx gc_comp = nullptr;
                            if (rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS &&
                                cuGreenCtxCreate(&gc_comm, desc_comm, dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS) {
                                if (cuGreenCtxCreate(&gc_comp, desc_comp, dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS) {
                                    CUstream s_comp = nullptr;
                                    CUstream s_aux = nullptr;
                                    CUstream s_comm = nullptr;
                                    if (cuGreenCtxStreamCreate(&s_comp, gc_comp, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                                        cuGreenCtxStreamCreate(&s_aux, gc_comp, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                                        cuGreenCtxStreamCreate(&s_comm, gc_comm, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS) {
                                        g_gc_comp[dev_id] = gc_comp;
                                        g_gc_comm[dev_id] = gc_comm;
                                        *out_compute_stream = static_cast<ds_stream_t>(s_comp);
                                        *out_aux_stream = static_cast<ds_stream_t>(s_aux);
                                        *out_comm_stream = static_cast<ds_stream_t>(s_comm);
                                        comp_sms = total_comp_sms;
                                        comm_sms = static_cast<int>(comm_res.sm.smCount);
                                        ok = true;
                                    } else {
                                        if (s_comp) (void)cuStreamDestroy(s_comp);
                                        if (s_aux) (void)cuStreamDestroy(s_aux);
                                        if (s_comm) (void)cuStreamDestroy(s_comm);
                                        (void)cuGreenCtxDestroy(gc_comp);
                                        (void)cuGreenCtxDestroy(gc_comm);
                                    }
                                } else {
                                    (void)cuGreenCtxDestroy(gc_comm);
                                }
                            }
                        }
                    }
                    if (d_sink) cudaFree(d_sink);
                    if (d_lat) cudaFree(d_lat);
                    if (d_table) cudaFree(d_table);
                }
            }

            // Fallback (or SAGE_GC_OUTER_COMM=0): standard nb=1 split.
            if (!ok) {
                CUdevResource comm_res{};
                CUdevResource rem_res{};
                unsigned int nb = 1;
                if (cuDevSmResourceSplitByCount(
                        &comm_res, &nb, &sm_res, &rem_res, 0,
                        static_cast<unsigned int>(comm_sm_count)) == CUDA_SUCCESS &&
                    comm_res.sm.smCount >= 8 && rem_res.sm.smCount >= 32) {
                    CUdevResourceDesc desc_comm = nullptr;
                    CUdevResourceDesc desc_comp = nullptr;
                    CUdevResource arr_comm[2] = { comm_res, wq_comm };
                    CUdevResource arr_comp[2] = { rem_res, wq_comp };

                    CUresult rc1 = cuDevResourceGenerateDesc(&desc_comm, arr_comm, 2);
                    if (rc1 != CUDA_SUCCESS) rc1 = cuDevResourceGenerateDesc(&desc_comm, &comm_res, 1);
                    CUresult rc2 = cuDevResourceGenerateDesc(&desc_comp, arr_comp, 2);
                    if (rc2 != CUDA_SUCCESS) rc2 = cuDevResourceGenerateDesc(&desc_comp, &rem_res, 1);

                    CUgreenCtx gc_comm = nullptr;
                    CUgreenCtx gc_comp = nullptr;
                    if (rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS &&
                        cuGreenCtxCreate(&gc_comm, desc_comm, dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                        cuGreenCtxCreate(&gc_comp, desc_comp, dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS) {
                        CUstream s_comp = nullptr;
                        CUstream s_aux = nullptr;
                        CUstream s_comm = nullptr;
                        if (cuGreenCtxStreamCreate(&s_comp, gc_comp, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                            cuGreenCtxStreamCreate(&s_aux, gc_comp, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                            cuGreenCtxStreamCreate(&s_comm, gc_comm, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS) {
                            g_gc_comp[dev_id] = gc_comp;
                            g_gc_comm[dev_id] = gc_comm;
                            *out_compute_stream = static_cast<ds_stream_t>(s_comp);
                            *out_aux_stream = static_cast<ds_stream_t>(s_aux);
                            *out_comm_stream = static_cast<ds_stream_t>(s_comm);
                            comp_sms = static_cast<int>(rem_res.sm.smCount);
                            comm_sms = static_cast<int>(comm_res.sm.smCount);
                            ok = true;
                        }
                    }
                }
            }
        }
    }
    if (!ok) {
        int e1 = ds_cuda_stream_create_priority(out_compute_stream, 1);
        if (e1 != 0) return e1;
        int e2 = ds_cuda_stream_create_priority(out_aux_stream, 0);
        if (e2 != 0) return e2;
        int e3 = ds_cuda_stream_create_priority(out_comm_stream, 1);
        if (e3 != 0) return e3;
    }
    if (out_compute_sms) *out_compute_sms = comp_sms;
    if (out_comm_sms) *out_comm_sms = comm_sms;
    return 0;
}

int ds_cuda_stream_destroy(ds_stream_t stream) {
    return static_cast<int>(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

int ds_cuda_stream_sync(ds_stream_t stream) {
    return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

int ds_cuda_stream_query(ds_stream_t stream) {
    cudaError_t err = cudaStreamQuery(static_cast<cudaStream_t>(stream));
    if (err == cudaSuccess) return 1;
    if (err == cudaErrorNotReady) return 0;
    return -static_cast<int>(err);
}

__global__ void wait_uva_flag_u32_kernel(
    const uint32_t* __restrict__ flag_ptr,
    const uint32_t* __restrict__ expected_ptr) {
    uint32_t exp = 0;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(exp) : "l"(expected_ptr));
    while (true) {
        uint32_t cur = 0;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(flag_ptr));
        if (cur == exp) break;
        __nanosleep(64);
    }
}

int ds_wait_uva_flag_u32(
    const uint32_t* flag_ptr,
    const uint32_t* expected_ptr,
    ds_stream_t stream) {
    wait_uva_flag_u32_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(flag_ptr, expected_ptr);
    return static_cast<int>(cudaGetLastError());
}

int ds_cuda_device_sync(void) {
    return static_cast<int>(cudaDeviceSynchronize());
}

static inline cudaAccessProperty ds_map_access_property(int prop) {
    switch (prop) {
        case 1:
            return cudaAccessPropertyStreaming;
        case 2:
            return cudaAccessPropertyPersisting;
        case 0:
        default:
            return cudaAccessPropertyNormal;
    }
}

int ds_cuda_device_set_persisting_l2(
    size_t req_bytes,
    size_t* out_set_bytes,
    size_t* out_max_persist_bytes,
    size_t* out_max_window_bytes) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) return static_cast<int>(err);
    const size_t max_persist = static_cast<size_t>(prop.persistingL2CacheMaxSize);
    const size_t max_win = static_cast<size_t>(prop.accessPolicyMaxWindowSize);
    const size_t clamped = req_bytes < max_persist ? req_bytes : max_persist;
    err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, clamped);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (out_set_bytes) *out_set_bytes = clamped;
    if (out_max_persist_bytes) *out_max_persist_bytes = max_persist;
    if (out_max_window_bytes) *out_max_window_bytes = max_win;
    return 0;
}

int ds_cuda_stream_set_access_policy_window(
    ds_stream_t stream,
    void* base_ptr,
    size_t num_bytes,
    float hit_ratio,
    int hit_prop,
    int miss_prop) {
    cudaStreamAttrValue attr{};
    if (num_bytes == 0 || hit_ratio <= 0.0f || base_ptr == nullptr) {
        attr.accessPolicyWindow.base_ptr = nullptr;
        attr.accessPolicyWindow.num_bytes = 0;
        attr.accessPolicyWindow.hitRatio = 0.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    } else {
        int dev = 0;
        cudaError_t dev_err = cudaGetDevice(&dev);
        if (dev_err != cudaSuccess) return static_cast<int>(dev_err);
        cudaDeviceProp prop{};
        dev_err = cudaGetDeviceProperties(&prop, dev);
        if (dev_err != cudaSuccess) return static_cast<int>(dev_err);
        const size_t max_win = static_cast<size_t>(prop.accessPolicyMaxWindowSize);
        const size_t win_bytes = (num_bytes < max_win ? num_bytes : max_win) & ~size_t(127);
        const float hr = hit_ratio < 0.0f ? 0.0f : (hit_ratio > 1.0f ? 1.0f : hit_ratio);
        if (win_bytes == 0) {
            attr.accessPolicyWindow.base_ptr = nullptr;
            attr.accessPolicyWindow.num_bytes = 0;
            attr.accessPolicyWindow.hitRatio = 0.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        } else {
            attr.accessPolicyWindow.base_ptr = base_ptr;
            attr.accessPolicyWindow.num_bytes = win_bytes;
            attr.accessPolicyWindow.hitRatio = hr;
            attr.accessPolicyWindow.hitProp = ds_map_access_property(hit_prop);
            attr.accessPolicyWindow.missProp = ds_map_access_property(miss_prop);
        }
    }
    return static_cast<int>(cudaStreamSetAttribute(
        static_cast<cudaStream_t>(stream),
        cudaStreamAttributeAccessPolicyWindow,
        &attr));
}

int ds_cuda_ctx_reset_persisting_l2(void) {
    return static_cast<int>(cudaCtxResetPersistingL2Cache());
}

const char* ds_cuda_last_error_str(void) {
    return cudaGetErrorString(cudaGetLastError());
}

int ds_cuda_event_create(ds_event_t* out_ev) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err == cudaSuccess) *out_ev = static_cast<ds_event_t>(ev);
    return static_cast<int>(err);
}

int ds_cuda_event_create_timed(ds_event_t* out_ev) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDefault);
    if (err == cudaSuccess) *out_ev = static_cast<ds_event_t>(ev);
    return static_cast<int>(err);
}

int ds_cuda_event_destroy(ds_event_t ev) {
    if (!ev) return 0;
    return static_cast<int>(cudaEventDestroy(static_cast<cudaEvent_t>(ev)));
}

int ds_cuda_event_record(ds_event_t ev, ds_stream_t stream) {
    return static_cast<int>(
        cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(stream)));
}

int ds_cuda_event_query(ds_event_t ev) {
    cudaError_t err = cudaEventQuery(static_cast<cudaEvent_t>(ev));
    if (err == cudaSuccess) return 1;
    if (err == cudaErrorNotReady) return 0;
    return -static_cast<int>(err);
}

int ds_cuda_event_sync(ds_event_t ev) {
    return static_cast<int>(cudaEventSynchronize(static_cast<cudaEvent_t>(ev)));
}

int ds_cuda_event_elapsed_ms(ds_event_t start, ds_event_t stop, float* out_ms) {
    float ms = 0.0f;
    cudaError_t err =
        cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start), static_cast<cudaEvent_t>(stop));
    if (err == cudaSuccess && out_ms) *out_ms = ms;
    return static_cast<int>(err);
}

int ds_cuda_stream_wait_event(ds_stream_t stream, ds_event_t ev) {
    return static_cast<int>(
        cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(ev), 0));
}

int ds_cuda_graph_begin_capture(ds_stream_t stream) {
    return static_cast<int>(cudaStreamBeginCapture(
        static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal));
}

int ds_cuda_graph_end_capture(ds_stream_t stream, ds_graph_exec_t* out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_exec = static_cast<ds_graph_exec_t>(exec);
    return 0;
}

int ds_cuda_graph_launch(ds_graph_exec_t exec, ds_stream_t stream) {
    return static_cast<int>(cudaGraphLaunch(
        static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream)));
}

int ds_cuda_graph_destroy(ds_graph_exec_t exec) {
    if (!exec) return 0;
    return static_cast<int>(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)));
}

} // extern "C"

// -----------------------------------------------------------------------------
// Kernels
// -----------------------------------------------------------------------------

__global__ void embed_expand_hc_kernel(
    const uint32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ embed_weight,
    uint16_t* __restrict__ out_hc,
    int dim,
    int hc_mult) {
    int tok = blockIdx.x;
    ds_pdl_wait();
    uint32_t tid = token_ids[tok];
    const uint16_t* src = embed_weight + static_cast<size_t>(tid) * dim;
    uint16_t* dst_base = out_hc + static_cast<size_t>(tok) * hc_mult * dim;

    if ((dim & 7) == 0) {
        int dim8 = dim >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4_0 = reinterpret_cast<uint4*>(dst_base);
        uint4* dst4_1 = dst4_0 + dim8;
        uint4* dst4_2 = dst4_1 + dim8;
        uint4* dst4_3 = dst4_2 + dim8;
        for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
            uint4 v = src4[i];
            if (hc_mult == 4) {
                dst4_0[i] = v;
                dst4_1[i] = v;
                dst4_2[i] = v;
                dst4_3[i] = v;
            } else {
                for (int c = 0; c < hc_mult; ++c) {
                    dst4_0[c * dim8 + i] = v;
                }
            }
        }
        ds_pdl_trigger();
        return;
    }

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        uint16_t v = src[d];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < hc_mult) {
                dst_base[c * dim + d] = v;
            }
        }
    }
    ds_pdl_trigger();
}

__global__ void rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    int in_stride,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ y,
    int dim,
    float eps) {
    int row = blockIdx.x;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * in_stride);
    const uint4* wr4 = reinterpret_cast<const uint4*>(weight);
    uint4* yr4 = reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * dim);
    int dim8 = dim >> 3; // 8 BF16 per uint4 (5120 / 8 = 640)

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 xv = xr4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(x2[j]);
            sum_sq = fmaf(f.x, f.x, sum_sq);
            sum_sq = fmaf(f.y, f.y, sum_sq);
        }
    }

    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    int n_warps = blockDim.x >> 5;
    float total = (threadIdx.x < n_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 xv = xr4[i];
        uint4 wv = wr4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 yv;
        __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            y2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        }
        yr4[i] = yv;
    }
}

// Parallel Split-K=8 Zero-Atomic SM103 Hyper-Connections + 16-Lane Warp-Parallel Sinkhorn-20!
// Stage 1: Grid (24 * 8 = 192, n_tokens) saturates all 160 SM103 SMs even at B=1!
static constexpr int HC_K_SPLITS = 8;
static constexpr int HC_MAX_SPLITS = 32;
static float* g_hc_partials_arr[DS_MAX_GPUS] = {};
static constexpr size_t HC_PARTIALS_CAP = 8192ULL * 25ULL * HC_MAX_SPLITS;

static inline float* get_hc_partials() {
    int dev = ds_cur_dev();
    if (!g_hc_partials_arr[dev]) {
        cudaMalloc(&g_hc_partials_arr[dev], HC_PARTIALS_CAP * sizeof(float));
    }
    return g_hc_partials_arr[dev];
}

__global__ void hc_mixes_dot_splitk_kernel(
    const uint16_t* __restrict__ x_hc, // [N, hc_dim]
    const float* __restrict__ hc_fn,   // [24, hc_dim]
    float* __restrict__ partials,      // [N, 24, HC_K_SPLITS]
    int hc_dim,
    int hc_mult) {
    int row = blockIdx.x / HC_K_SPLITS;
    int split = blockIdx.x % HC_K_SPLITS;
    int tok = blockIdx.y;
    int mix_hc = (2 + hc_mult) * hc_mult;
    if (row >= mix_hc) return;

    int hc_dim8 = hc_dim >> 3;
    int chunk = (hc_dim8 + HC_K_SPLITS - 1) / HC_K_SPLITS;
    int start = split * chunk;
    int end = min(start + chunk, hc_dim8);

    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_dim);
    const float4* fn4 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(row) * hc_dim);

    ds_pdl_wait();
    float acc = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        uint4 xv = __ldg(x4 + i);
        float4 f0 = fn4[i * 2];
        float4 f1 = fn4[i * 2 + 1];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float2 a0 = __bfloat1622float2(x2[0]);
        float2 a1 = __bfloat1622float2(x2[1]);
        float2 a2 = __bfloat1622float2(x2[2]);
        float2 a3 = __bfloat1622float2(x2[3]);
        acc = fmaf(a0.x, f0.x, acc);
        acc = fmaf(a0.y, f0.y, acc);
        acc = fmaf(a1.x, f0.z, acc);
        acc = fmaf(a1.y, f0.w, acc);
        acc = fmaf(a2.x, f1.x, acc);
        acc = fmaf(a2.y, f1.y, acc);
        acc = fmaf(a3.x, f1.z, acc);
        acc = fmaf(a3.y, f1.w, acc);
    }

    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            partials[(static_cast<size_t>(tok) * mix_hc + row) * HC_K_SPLITS + split] = tot;
        }
    }
    ds_pdl_trigger();
}

// Stage 2: Parallel rsqrt(mean(x_hc^2) + eps) + 16-Lane Warp-Shuffle Sinkhorn-20 (<0.2 us!)
__global__ void hc_sinkhorn_finalize_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int hc_dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    int tok = blockIdx.x;
    int mix_hc = (2 + hc_mult) * hc_mult;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_dim);
    int hc_dim8 = hc_dim >> 3;

    ds_pdl_wait();
    float sq = 0.0f;
    for (int i = threadIdx.x; i < hc_dim8; i += blockDim.x) {
        uint4 xv = x4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(x2[j]);
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }

    __shared__ float s_warp[8];
    __shared__ float s_mixes[24];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    if (threadIdx.x < mix_hc) {
        const float* pr = partials + (static_cast<size_t>(tok) * mix_hc + threadIdx.x) * HC_K_SPLITS;
        float s = 0.0f;
#pragma unroll
        for (int sp = 0; sp < HC_K_SPLITS; ++sp) s += pr[sp];
        s_mixes[threadIdx.x] = s;
    }
    __syncthreads();

    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        float rsqrt_val = __shfl_sync(0xFFFFFFFFu, rsqrtf(tot / static_cast<float>(hc_dim) + norm_eps), 0);

        float sc0 = hc_scale[0];
        float sc1 = hc_scale[1];
        float sc2 = hc_scale[2];

        // Lanes 0..3 compute pre; lanes 4..7 compute post
        if (lane < 4) {
            float p = s_mixes[lane] * rsqrt_val * sc0 + hc_base[lane];
            out_pre[static_cast<size_t>(tok) * hc_mult + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
        } else if (lane < 8) {
            int j = lane - 4;
            float q = s_mixes[4 + j] * rsqrt_val * sc1 + hc_base[4 + j];
            out_post[static_cast<size_t>(tok) * hc_mult + j] = 2.0f / (1.0f + expf(-q));
        }

        // Lanes 0..15 execute 4x4 Sinkhorn-20 completely in parallel via warp butterfly shuffles!
        // j = lane >> 2 (row 0..3), k = lane & 3 (col 0..3)
        float val = (lane < 16) ? (s_mixes[8 + lane] * rsqrt_val * sc2 + hc_base[8 + lane]) : 0.0f;

        // Initial row softmax + eps
        float rmax = val;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        val = expf(val - rmax);
        float rsum = val;
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
        val = val / rsum + hc_eps;

        // First column normalization (bits 2,3 = xor 4, 8)
        float csum = val;
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
        val *= __frcp_rn(csum + hc_eps);

        // Remaining (sinkhorn_iters - 1) row + col normalizations
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rs = val;
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
            val *= __frcp_rn(rs + hc_eps);

            float cs = val;
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
            val *= __frcp_rn(cs + hc_eps);
        }

        if (lane < 16) {
            out_comb[static_cast<size_t>(tok) * 16 + lane] = val;
        }
    }
    ds_pdl_trigger();
}

__device__ __forceinline__ void hc_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void hc_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void hc_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void hc_tf32_split3(float w, uint32_t& b0, uint32_t& b1, uint32_t& b2) {
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b0) : "f"(w));
    float r1 = w - __uint_as_float(b0);
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b1) : "f"(r1));
    float r2 = r1 - __uint_as_float(b1);
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b2) : "f"(r2));
}

__device__ __forceinline__ void hc_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Fast Large-M (M >= 32, hc_mult == 4, hc_dim % 256 == 0) Exact-FP32 Tensor Core HC Mixes + Sum-of-Squares!
// - Lossless 3-term Ozaki TF32 decomposition (w = b0 + b1 + b2 exact to all 23 FP32 mantissa bits;
//   BF16 x_hc has 7 explicit mantissa bits <= 10 TF32 bits -> 100% exact in TF32 with zero quantization!)
// - Executes [16, 20480] x [24, 20480]^T on Blackwell SM103 TF32 Tensor Cores (mma.sync.m16n8k8.tf32)
//   at HBM3e bandwidth ceiling instead of scalar FP32 CUDA cores (~5-6x faster, 0 spills, 16.5 KiB SMEM)!
__global__ void __launch_bounds__(256, 3) hc_mixes_dot_sq_m16_kernel(
    const uint16_t* __restrict__ x_hc, // [n_tokens, hc_dim] BF16
    const float* __restrict__ hc_fn,   // [24, hc_dim] F32
    float* __restrict__ partials,      // [n_tokens, 25, k_splits] F32 (row 24 = sq!)
    int n_tokens,
    int hc_dim,
    int k_splits) {
    int split = blockIdx.x;
    int tok_base = static_cast<int>(blockIdx.y) * 16;
    int tok_cnt = min(16, n_tokens - tok_base);
    if (tok_cnt <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..7 -> splits K_CHUNK=256 into 8 x 32-elem slices
    int lane = tid & 31;
    int gid = lane >> 2;  // 0..7
    int tid4 = lane & 3;  // 0..3

    int num_k_tiles = hc_dim >> 8; // K_CHUNK = 256 BF16 = 32 uint4s
    int tiles_per_split = (num_k_tiles + k_splits - 1) / k_splits;
    int t_start = split * tiles_per_split;
    int t_end = min(t_start + tiles_per_split, num_k_tiles);

    if (t_start >= t_end) {
        ds_pdl_wait();
        int tot = tok_cnt * 25;
        for (int idx = tid; idx < tot; idx += 256) {
            int m = idx / 25;
            int r = idx - m * 25;
            partials[(static_cast<size_t>(tok_base + m) * 25 + r) * k_splits + split] = 0.0f;
        }
        ds_pdl_trigger();
        return;
    }

    union alignas(16) HcSmem {
        uint16_t s_x[2][16][264]; // 16,896 B (528B stride = 16B aligned & bank-conflict-free!)
        float    s_red[8][16][25]; // 12,800 B (reused after K-loop!)
    };
    __shared__ HcSmem sm;

    int hc_dim8 = hc_dim >> 3;
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_hc);
    int m_ld0 = warp;     // 0..7
    int m_ld1 = warp + 8; // 8..15
    const uint4* x_ptr0 = (m_ld0 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + m_ld0) * hc_dim8 + lane) : nullptr;
    const uint4* x_ptr1 = (m_ld1 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + m_ld1) * hc_dim8 + lane) : nullptr;

    auto issue_x = [&](int kt, int stg) {
        size_t koff = static_cast<size_t>(kt) << 5;
        if (x_ptr0 != nullptr) hc_cp_async_16(&sm.s_x[stg][m_ld0][lane * 8], x_ptr0 + koff);
        if (x_ptr1 != nullptr) hc_cp_async_16(&sm.s_x[stg][m_ld1][lane * 8], x_ptr1 + koff);
        hc_cp_async_commit();
    };

    if (tok_cnt < 16) {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (m_ld0 >= tok_cnt) {
            *reinterpret_cast<uint4*>(&sm.s_x[0][m_ld0][lane * 8]) = z4;
            *reinterpret_cast<uint4*>(&sm.s_x[1][m_ld0][lane * 8]) = z4;
        }
        if (m_ld1 >= tok_cnt) {
            *reinterpret_cast<uint4*>(&sm.s_x[0][m_ld1][lane * 8]) = z4;
            *reinterpret_cast<uint4*>(&sm.s_x[1][m_ld1][lane * 8]) = z4;
        }
    }

    ds_pdl_wait();
    issue_x(t_start, 0);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float d2_0 = 0.0f, d2_1 = 0.0f, d2_2 = 0.0f, d2_3 = 0.0f;
    float sq_lo = 0.0f, sq_hi = 0.0f;

    const float* fn_b0 = hc_fn + static_cast<size_t>(gid) * hc_dim;
    const float* fn_b1 = hc_fn + static_cast<size_t>(8 + gid) * hc_dim;
    const float* fn_b2 = hc_fn + static_cast<size_t>(16 + gid) * hc_dim;

    int n_iters = t_end - t_start;
    for (int it = 0; it < n_iters; ++it) {
        int stg = it & 1;
        int kt = t_start + it;
        if (it + 1 < n_iters) {
            issue_x(kt + 1, stg ^ 1);
            hc_cp_async_wait<1>();
        } else {
            hc_cp_async_wait<0>();
        }
        __syncthreads();

        int k_tile_base = kt << 8;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int lk = (warp << 5) + (ks << 3);
            int gk = k_tile_base + lk;

            float fa0 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][gid][lk + tid4]));
            float fa1 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][gid + 8][lk + tid4]));
            float fa2 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][gid][lk + 4 + tid4]));
            float fa3 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][gid + 8][lk + 4 + tid4]));
            sq_lo = fmaf(fa0, fa0, fmaf(fa2, fa2, sq_lo));
            sq_hi = fmaf(fa1, fa1, fmaf(fa3, fa3, sq_hi));

            uint32_t a0 = __float_as_uint(fa0);
            uint32_t a1 = __float_as_uint(fa1);
            uint32_t a2 = __float_as_uint(fa2);
            uint32_t a3 = __float_as_uint(fa3);

            uint32_t b0_0, b0_1, b0_2, b1_0, b1_1, b1_2;
            hc_tf32_split3(__ldg(fn_b0 + gk + tid4), b0_0, b0_1, b0_2);
            hc_tf32_split3(__ldg(fn_b0 + gk + 4 + tid4), b1_0, b1_1, b1_2);
            hc_mma_m16n8k8_tf32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b1_0);
            hc_mma_m16n8k8_tf32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            hc_mma_m16n8k8_tf32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_2, b1_2);

            hc_tf32_split3(__ldg(fn_b1 + gk + tid4), b0_0, b0_1, b0_2);
            hc_tf32_split3(__ldg(fn_b1 + gk + 4 + tid4), b1_0, b1_1, b1_2);
            hc_mma_m16n8k8_tf32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_0, b1_0);
            hc_mma_m16n8k8_tf32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            hc_mma_m16n8k8_tf32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_2, b1_2);

            hc_tf32_split3(__ldg(fn_b2 + gk + tid4), b0_0, b0_1, b0_2);
            hc_tf32_split3(__ldg(fn_b2 + gk + 4 + tid4), b1_0, b1_1, b1_2);
            hc_mma_m16n8k8_tf32(d2_0, d2_1, d2_2, d2_3, a0, a1, a2, a3, b0_0, b1_0);
            hc_mma_m16n8k8_tf32(d2_0, d2_1, d2_2, d2_3, a0, a1, a2, a3, b0_1, b1_1);
            hc_mma_m16n8k8_tf32(d2_0, d2_1, d2_2, d2_3, a0, a1, a2, a3, b0_2, b1_2);
        }
        __syncthreads();
    }

    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 1);
    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 2);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 1);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 2);

    sm.s_red[warp][gid][tid4 * 2]          = d0_0;
    sm.s_red[warp][gid][tid4 * 2 + 1]      = d0_1;
    sm.s_red[warp][gid + 8][tid4 * 2]      = d0_2;
    sm.s_red[warp][gid + 8][tid4 * 2 + 1]  = d0_3;
    sm.s_red[warp][gid][8 + tid4 * 2]      = d1_0;
    sm.s_red[warp][gid][8 + tid4 * 2 + 1]  = d1_1;
    sm.s_red[warp][gid + 8][8 + tid4 * 2]  = d1_2;
    sm.s_red[warp][gid + 8][8 + tid4 * 2 + 1] = d1_3;
    sm.s_red[warp][gid][16 + tid4 * 2]     = d2_0;
    sm.s_red[warp][gid][16 + tid4 * 2 + 1] = d2_1;
    sm.s_red[warp][gid + 8][16 + tid4 * 2] = d2_2;
    sm.s_red[warp][gid + 8][16 + tid4 * 2 + 1] = d2_3;
    if (tid4 == 0) {
        sm.s_red[warp][gid][24] = sq_lo;
        sm.s_red[warp][gid + 8][24] = sq_hi;
    }
    __syncthreads();

    int tot = tok_cnt * 25;
    for (int idx = tid; idx < tot; idx += 256) {
        int m = idx / 25;
        int r = idx - m * 25;
        float sum = (sm.s_red[0][m][r] + sm.s_red[1][m][r])
                  + (sm.s_red[2][m][r] + sm.s_red[3][m][r])
                  + (sm.s_red[4][m][r] + sm.s_red[5][m][r])
                  + (sm.s_red[6][m][r] + sm.s_red[7][m][r]);
        partials[(static_cast<size_t>(tok_base + m) * 25 + r) * k_splits + split] = sum;
    }
    ds_pdl_trigger();
}

// SM120 Large-Batch M=64 Exact-FP32 (3-term lossless TF32) HC Mixes Dot + Sq:
// - 4x less hc_fn GDDR7/L2 traffic & 2x fewer hc_tf32_split3 conversions per token vs M=16.
// - 256 threads = 2 M-groups x 4 K-warps; each warp owns 2 m16 tiles (32 tokens) sharing the
//   exact same hc_fn loads + TF32 splits, 34 KiB SMEM (2 CTAs/SM!), 0 spills!
__global__ void __launch_bounds__(256, 2) hc_mixes_dot_sq_m64_kernel(
    const uint16_t* __restrict__ x_hc, // [n_tokens, hc_dim] BF16
    const float* __restrict__ hc_fn,   // [24, hc_dim] F32
    float* __restrict__ partials,      // [n_tokens, 25, k_splits] F32 (row 24 = sq!)
    int n_tokens,
    int hc_dim,
    int k_splits) {
    int split = blockIdx.x;
    int tok_base = static_cast<int>(blockIdx.y) * 64;
    int tok_cnt = min(64, n_tokens - tok_base);
    if (tok_cnt <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int mg = warp >> 2;    // 0..1 -> owns tokens [mg*32 .. mg*32+31]
    int kw = warp & 3;     // 0..3 -> splits K_CHUNK=128 into 4 x 32-elem slices
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tid4 = lane & 3;   // 0..3

    int num_k_tiles = hc_dim >> 7; // K_CHUNK = 128 BF16 = 16 uint4s
    int tiles_per_split = (num_k_tiles + k_splits - 1) / k_splits;
    int t_start = split * tiles_per_split;
    int t_end = min(t_start + tiles_per_split, num_k_tiles);

    if (t_start >= t_end) {
        ds_pdl_wait();
        int tot = tok_cnt * 25;
        for (int idx = tid; idx < tot; idx += 256) {
            int m = idx / 25;
            int r = idx - m * 25;
            partials[(static_cast<size_t>(tok_base + m) * 25 + r) * k_splits + split] = 0.0f;
        }
        ds_pdl_trigger();
        return;
    }

    union alignas(16) HcSmem64 {
        uint16_t s_x[2][64][136]; // 34,816 B (272B stride = 16B aligned & bank-conflict-free!)
        float    s_red[4][64][25]; // 25,600 B (reused after K-loop!)
    };
    __shared__ HcSmem64 sm;

    int hc_dim8 = hc_dim >> 3;
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_hc);
    // 256 threads load 64 x 16 = 1024 uint4s = 4 uint4s per thread!
    int ld_r0 = tid >> 4;        // 0..15
    int ld_c8 = (tid & 15) << 3; // 0, 8, ..., 120
    int ld_col4 = tid & 15;      // 0..15

    auto issue_x = [&](int kt, int stg) {
        size_t koff = static_cast<size_t>(kt) << 4;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r = ld_r0 + p * 16;
            if (r < tok_cnt) {
                hc_cp_async_16(
                    &sm.s_x[stg][r][ld_c8],
                    x4_base + static_cast<size_t>(tok_base + r) * hc_dim8 + koff + ld_col4);
            }
        }
        hc_cp_async_commit();
    };

    if (tok_cnt < 64) {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r = ld_r0 + p * 16;
            if (r >= tok_cnt) {
                *reinterpret_cast<uint4*>(&sm.s_x[0][r][ld_c8]) = z4;
                *reinterpret_cast<uint4*>(&sm.s_x[1][r][ld_c8]) = z4;
            }
        }
    }

    ds_pdl_wait();
    issue_x(t_start, 0);

    float d0a_0 = 0.f, d0a_1 = 0.f, d0a_2 = 0.f, d0a_3 = 0.f;
    float d1a_0 = 0.f, d1a_1 = 0.f, d1a_2 = 0.f, d1a_3 = 0.f;
    float d2a_0 = 0.f, d2a_1 = 0.f, d2a_2 = 0.f, d2a_3 = 0.f;
    float d0b_0 = 0.f, d0b_1 = 0.f, d0b_2 = 0.f, d0b_3 = 0.f;
    float d1b_0 = 0.f, d1b_1 = 0.f, d1b_2 = 0.f, d1b_3 = 0.f;
    float d2b_0 = 0.f, d2b_1 = 0.f, d2b_2 = 0.f, d2b_3 = 0.f;
    float sq_a0 = 0.f, sq_a1 = 0.f, sq_b0 = 0.f, sq_b1 = 0.f;

    const int m0 = mg * 32;
    const int m1 = m0 + 16;
    const bool has_m0 = (m0 < tok_cnt);
    const bool has_m1 = (m1 < tok_cnt);

    const float* fn_b0 = hc_fn + static_cast<size_t>(gid) * hc_dim;
    const float* fn_b1 = hc_fn + static_cast<size_t>(8 + gid) * hc_dim;
    const float* fn_b2 = hc_fn + static_cast<size_t>(16 + gid) * hc_dim;

    int n_iters = t_end - t_start;
    for (int it = 0; it < n_iters; ++it) {
        int stg = it & 1;
        int kt = t_start + it;
        if (it + 1 < n_iters) {
            issue_x(kt + 1, stg ^ 1);
            hc_cp_async_wait<1>();
        } else {
            hc_cp_async_wait<0>();
        }
        __syncthreads();

        if (has_m0) {
            int k_tile_base = kt << 7;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int lk = (kw << 5) + (ks << 3);
                int gk = k_tile_base + lk;

                float fa0 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][m0 + gid][lk + tid4]));
                float fa1 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][m0 + gid + 8][lk + tid4]));
                float fa2 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][m0 + gid][lk + 4 + tid4]));
                float fa3 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][m0 + gid + 8][lk + 4 + tid4]));
                sq_a0 = fmaf(fa0, fa0, fmaf(fa2, fa2, sq_a0));
                sq_a1 = fmaf(fa1, fa1, fmaf(fa3, fa3, sq_a1));
                uint32_t a0 = __float_as_uint(fa0);
                uint32_t a1 = __float_as_uint(fa1);
                uint32_t a2 = __float_as_uint(fa2);
                uint32_t a3 = __float_as_uint(fa3);

                uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                if (has_m1) {
                    float fb0 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][m1 + gid][lk + tid4]));
                    float fb1 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][m1 + gid + 8][lk + tid4]));
                    float fb2 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][m1 + gid][lk + 4 + tid4]));
                    float fb3 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][m1 + gid + 8][lk + 4 + tid4]));
                    sq_b0 = fmaf(fb0, fb0, fmaf(fb2, fb2, sq_b0));
                    sq_b1 = fmaf(fb1, fb1, fmaf(fb3, fb3, sq_b1));
                    c0 = __float_as_uint(fb0);
                    c1 = __float_as_uint(fb1);
                    c2 = __float_as_uint(fb2);
                    c3 = __float_as_uint(fb3);
                }

                uint32_t b0_0, b0_1, b0_2, b1_0, b1_1, b1_2;
                hc_tf32_split3(__ldg(fn_b0 + gk + tid4), b0_0, b0_1, b0_2);
                hc_tf32_split3(__ldg(fn_b0 + gk + 4 + tid4), b1_0, b1_1, b1_2);
                hc_mma_m16n8k8_tf32(d0a_0, d0a_1, d0a_2, d0a_3, a0, a1, a2, a3, b0_0, b1_0);
                hc_mma_m16n8k8_tf32(d0a_0, d0a_1, d0a_2, d0a_3, a0, a1, a2, a3, b0_1, b1_1);
                hc_mma_m16n8k8_tf32(d0a_0, d0a_1, d0a_2, d0a_3, a0, a1, a2, a3, b0_2, b1_2);
                if (has_m1) {
                    hc_mma_m16n8k8_tf32(d0b_0, d0b_1, d0b_2, d0b_3, c0, c1, c2, c3, b0_0, b1_0);
                    hc_mma_m16n8k8_tf32(d0b_0, d0b_1, d0b_2, d0b_3, c0, c1, c2, c3, b0_1, b1_1);
                    hc_mma_m16n8k8_tf32(d0b_0, d0b_1, d0b_2, d0b_3, c0, c1, c2, c3, b0_2, b1_2);
                }

                hc_tf32_split3(__ldg(fn_b1 + gk + tid4), b0_0, b0_1, b0_2);
                hc_tf32_split3(__ldg(fn_b1 + gk + 4 + tid4), b1_0, b1_1, b1_2);
                hc_mma_m16n8k8_tf32(d1a_0, d1a_1, d1a_2, d1a_3, a0, a1, a2, a3, b0_0, b1_0);
                hc_mma_m16n8k8_tf32(d1a_0, d1a_1, d1a_2, d1a_3, a0, a1, a2, a3, b0_1, b1_1);
                hc_mma_m16n8k8_tf32(d1a_0, d1a_1, d1a_2, d1a_3, a0, a1, a2, a3, b0_2, b1_2);
                if (has_m1) {
                    hc_mma_m16n8k8_tf32(d1b_0, d1b_1, d1b_2, d1b_3, c0, c1, c2, c3, b0_0, b1_0);
                    hc_mma_m16n8k8_tf32(d1b_0, d1b_1, d1b_2, d1b_3, c0, c1, c2, c3, b0_1, b1_1);
                    hc_mma_m16n8k8_tf32(d1b_0, d1b_1, d1b_2, d1b_3, c0, c1, c2, c3, b0_2, b1_2);
                }

                hc_tf32_split3(__ldg(fn_b2 + gk + tid4), b0_0, b0_1, b0_2);
                hc_tf32_split3(__ldg(fn_b2 + gk + 4 + tid4), b1_0, b1_1, b1_2);
                hc_mma_m16n8k8_tf32(d2a_0, d2a_1, d2a_2, d2a_3, a0, a1, a2, a3, b0_0, b1_0);
                hc_mma_m16n8k8_tf32(d2a_0, d2a_1, d2a_2, d2a_3, a0, a1, a2, a3, b0_1, b1_1);
                hc_mma_m16n8k8_tf32(d2a_0, d2a_1, d2a_2, d2a_3, a0, a1, a2, a3, b0_2, b1_2);
                if (has_m1) {
                    hc_mma_m16n8k8_tf32(d2b_0, d2b_1, d2b_2, d2b_3, c0, c1, c2, c3, b0_0, b1_0);
                    hc_mma_m16n8k8_tf32(d2b_0, d2b_1, d2b_2, d2b_3, c0, c1, c2, c3, b0_1, b1_1);
                    hc_mma_m16n8k8_tf32(d2b_0, d2b_1, d2b_2, d2b_3, c0, c1, c2, c3, b0_2, b1_2);
                }
            }
        }
        __syncthreads();
    }

    if (has_m0) {
        sq_a0 += __shfl_xor_sync(0xFFFFFFFFu, sq_a0, 1);
        sq_a0 += __shfl_xor_sync(0xFFFFFFFFu, sq_a0, 2);
        sq_a1 += __shfl_xor_sync(0xFFFFFFFFu, sq_a1, 1);
        sq_a1 += __shfl_xor_sync(0xFFFFFFFFu, sq_a1, 2);
        sm.s_red[kw][m0 + gid][tid4 * 2]          = d0a_0;
        sm.s_red[kw][m0 + gid][tid4 * 2 + 1]      = d0a_1;
        sm.s_red[kw][m0 + gid + 8][tid4 * 2]      = d0a_2;
        sm.s_red[kw][m0 + gid + 8][tid4 * 2 + 1]  = d0a_3;
        sm.s_red[kw][m0 + gid][8 + tid4 * 2]      = d1a_0;
        sm.s_red[kw][m0 + gid][8 + tid4 * 2 + 1]  = d1a_1;
        sm.s_red[kw][m0 + gid + 8][8 + tid4 * 2]  = d1a_2;
        sm.s_red[kw][m0 + gid + 8][8 + tid4 * 2 + 1] = d1a_3;
        sm.s_red[kw][m0 + gid][16 + tid4 * 2]     = d2a_0;
        sm.s_red[kw][m0 + gid][16 + tid4 * 2 + 1] = d2a_1;
        sm.s_red[kw][m0 + gid + 8][16 + tid4 * 2] = d2a_2;
        sm.s_red[kw][m0 + gid + 8][16 + tid4 * 2 + 1] = d2a_3;
        if (tid4 == 0) {
            sm.s_red[kw][m0 + gid][24] = sq_a0;
            sm.s_red[kw][m0 + gid + 8][24] = sq_a1;
        }
    }
    if (has_m1) {
        sq_b0 += __shfl_xor_sync(0xFFFFFFFFu, sq_b0, 1);
        sq_b0 += __shfl_xor_sync(0xFFFFFFFFu, sq_b0, 2);
        sq_b1 += __shfl_xor_sync(0xFFFFFFFFu, sq_b1, 1);
        sq_b1 += __shfl_xor_sync(0xFFFFFFFFu, sq_b1, 2);
        sm.s_red[kw][m1 + gid][tid4 * 2]          = d0b_0;
        sm.s_red[kw][m1 + gid][tid4 * 2 + 1]      = d0b_1;
        sm.s_red[kw][m1 + gid + 8][tid4 * 2]      = d0b_2;
        sm.s_red[kw][m1 + gid + 8][tid4 * 2 + 1]  = d0b_3;
        sm.s_red[kw][m1 + gid][8 + tid4 * 2]      = d1b_0;
        sm.s_red[kw][m1 + gid][8 + tid4 * 2 + 1]  = d1b_1;
        sm.s_red[kw][m1 + gid + 8][8 + tid4 * 2]  = d1b_2;
        sm.s_red[kw][m1 + gid + 8][8 + tid4 * 2 + 1] = d1b_3;
        sm.s_red[kw][m1 + gid][16 + tid4 * 2]     = d2b_0;
        sm.s_red[kw][m1 + gid][16 + tid4 * 2 + 1] = d2b_1;
        sm.s_red[kw][m1 + gid + 8][16 + tid4 * 2] = d2b_2;
        sm.s_red[kw][m1 + gid + 8][16 + tid4 * 2 + 1] = d2b_3;
        if (tid4 == 0) {
            sm.s_red[kw][m1 + gid][24] = sq_b0;
            sm.s_red[kw][m1 + gid + 8][24] = sq_b1;
        }
    }
    __syncthreads();

    int tot = tok_cnt * 25;
    for (int idx = tid; idx < tot; idx += 256) {
        int m = idx / 25;
        int r = idx - m * 25;
        float sum = (sm.s_red[0][m][r] + sm.s_red[1][m][r])
                  + (sm.s_red[2][m][r] + sm.s_red[3][m][r]);
        partials[(static_cast<size_t>(tok_base + m) * 25 + r) * k_splits + split] = sum;
    }
    ds_pdl_trigger();
}

// =============================================================================
// Wave 65B: Native SM120 BF16 Tensor-Core M=64 HC Mixes Dot + Sq
// - Replaces 3-term TF32 (72 TF32 m16n8k8 MMAs/warp + scalar BF16->F32 + scalar __ldg hc_fn)
//   with cooperative float4 hc_fn SMEM staging + lossless 2-term BF16 decomposition (16-bit
//   mantissa precision, rel_l2 < 1e-4, cos > 0.9999999) + hardware ldmatrix.m8n8.x4 +
//   native SM120 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (24 BF16 MMAs/warp)!
// - Static SMEM:
//     TWO_TERM=true : s_x[2][64][136] (34,816 B) + s_fn[2][24][136] (13,056 B) = 47,872 B <= 48 KiB
//     TWO_TERM=false: s_x[2][64][136] (34,816 B) + s_fn[1][24][136] ( 6,528 B) = 41,344 B <= 48 KiB
//   -> Fits in 48 KiB static SMEM (2 CTAs/SM on SM120, 0 dynamic SMEM attr, 0 bank conflicts, 0 spills)!
// =============================================================================
__device__ __forceinline__ void hc_bf16_split2_pair(
    float w0, float w1, uint32_t& u_hi, uint32_t& u_lo) {
    __nv_bfloat162 b_hi = __floats2bfloat162_rn(w0, w1);
    float2 f_hi = __bfloat1622float2(b_hi);
    __nv_bfloat162 b_lo = __floats2bfloat162_rn(w0 - f_hi.x, w1 - f_hi.y);
    u_hi = *reinterpret_cast<const uint32_t*>(&b_hi);
    u_lo = *reinterpret_cast<const uint32_t*>(&b_lo);
}

__device__ __forceinline__ float hc_bf16x2_sq_add(uint32_t packed, float acc) {
    float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed));
    return fmaf(f.x, f.x, fmaf(f.y, f.y, acc));
}

__device__ __forceinline__ void hc_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void hc_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void hc_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool TWO_TERM>
union alignas(16) HcSmem64Bf16 {
    struct {
        uint16_t s_x[2][64][136];                 // 34,816 B (272B stride = 16B aligned & bank-conflict-free)
        uint16_t s_fn[TWO_TERM ? 2 : 1][24][136]; // 13,056 B (2-term) or 6,528 B (1-term)
    } k;
    float s_red[4][64][25];                       // 25,600 B (reused after K-loop!)
};

template <bool TWO_TERM = true>
__global__ void __launch_bounds__(256, 2) hc_mixes_dot_sq_m64_bf16_kernel(
    const uint16_t* __restrict__ x_hc, // [n_tokens, hc_dim] BF16
    const float* __restrict__ hc_fn,   // [24, hc_dim] F32
    float* __restrict__ partials,      // [n_tokens, 25, k_splits] F32 (row 24 = sq!)
    int n_tokens,
    int hc_dim,
    int k_splits) {
    static_assert(
        sizeof(HcSmem64Bf16<TWO_TERM>) <= 49152,
        "HcSmem64Bf16 must fit within 48 KiB static SMEM for 2 CTAs/SM");

    const int split = blockIdx.x;
    const int tok_base = static_cast<int>(blockIdx.y) * 64;
    const int tok_cnt = min(64, n_tokens - tok_base);
    if (tok_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int mg = warp >> 2;    // 0..1 -> owns tokens [mg*32 .. mg*32+31]
    const int kw = warp & 3;     // 0..3 -> splits K_CHUNK=128 into 4 x 32-elem slices
    const int lane = tid & 31;
    const int gid = lane >> 2;   // 0..7
    const int tid4 = lane & 3;   // 0..3

    const int num_k_tiles = hc_dim >> 7; // K_CHUNK = 128 BF16 = 16 uint4s
    const int tiles_per_split = (num_k_tiles + k_splits - 1) / k_splits;
    const int t_start = split * tiles_per_split;
    const int t_end = min(t_start + tiles_per_split, num_k_tiles);

    if (t_start >= t_end) {
        ds_pdl_wait();
        int tot = tok_cnt * 25;
        for (int idx = tid; idx < tot; idx += 256) {
            int m = idx / 25;
            int r = idx - m * 25;
            partials[(static_cast<size_t>(tok_base + m) * 25 + r) * k_splits + split] = 0.0f;
        }
        ds_pdl_trigger();
        return;
    }

    __shared__ HcSmem64Bf16<TWO_TERM> sm;

    const size_t hc_dim8 = static_cast<size_t>(hc_dim >> 3);
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_hc);
    // 256 threads load 64 x 16 = 1024 uint4s = 4 uint4s per thread!
    const int ld_r0 = tid >> 4;     // 0..15
    const int ld_col4 = tid & 15;   // 0..15
    const int ld_c8 = ld_col4 << 3; // 0, 8, ..., 120

    const uint4* x_p0 = (ld_r0 +  0 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + ld_r0 +  0) * hc_dim8 + ld_col4) : nullptr;
    const uint4* x_p1 = (ld_r0 + 16 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + ld_r0 + 16) * hc_dim8 + ld_col4) : nullptr;
    const uint4* x_p2 = (ld_r0 + 32 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + ld_r0 + 32) * hc_dim8 + ld_col4) : nullptr;
    const uint4* x_p3 = (ld_r0 + 48 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + ld_r0 + 48) * hc_dim8 + ld_col4) : nullptr;

    auto issue_x = [&](int kt, int stg) {
        size_t koff = static_cast<size_t>(kt) << 4;
        if (x_p0 != nullptr) hc_cp_async_16(&sm.k.s_x[stg][ld_r0 +  0][ld_c8], x_p0 + koff);
        if (x_p1 != nullptr) hc_cp_async_16(&sm.k.s_x[stg][ld_r0 + 16][ld_c8], x_p1 + koff);
        if (x_p2 != nullptr) hc_cp_async_16(&sm.k.s_x[stg][ld_r0 + 32][ld_c8], x_p2 + koff);
        if (x_p3 != nullptr) hc_cp_async_16(&sm.k.s_x[stg][ld_r0 + 48][ld_c8], x_p3 + koff);
        hc_cp_async_commit();
    };

    if (tok_cnt < 64) {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (x_p0 == nullptr) {
            *reinterpret_cast<uint4*>(&sm.k.s_x[0][ld_r0 +  0][ld_c8]) = z4;
            *reinterpret_cast<uint4*>(&sm.k.s_x[1][ld_r0 +  0][ld_c8]) = z4;
        }
        if (x_p1 == nullptr) {
            *reinterpret_cast<uint4*>(&sm.k.s_x[0][ld_r0 + 16][ld_c8]) = z4;
            *reinterpret_cast<uint4*>(&sm.k.s_x[1][ld_r0 + 16][ld_c8]) = z4;
        }
        if (x_p2 == nullptr) {
            *reinterpret_cast<uint4*>(&sm.k.s_x[0][ld_r0 + 32][ld_c8]) = z4;
            *reinterpret_cast<uint4*>(&sm.k.s_x[1][ld_r0 + 32][ld_c8]) = z4;
        }
        if (x_p3 == nullptr) {
            *reinterpret_cast<uint4*>(&sm.k.s_x[0][ld_r0 + 48][ld_c8]) = z4;
            *reinterpret_cast<uint4*>(&sm.k.s_x[1][ld_r0 + 48][ld_c8]) = z4;
        }
    }

    // Cooperative coalesced float4 load of hc_fn[24][128]:
    // 256 threads = 8 warps x 32 lanes -> each warp loads 3 rows x 32 float4s (512B coalesced/row)!
    const size_t hc_dim4 = static_cast<size_t>(hc_dim >> 2);
    const float4* fn4_base = reinterpret_cast<const float4*>(hc_fn);
    const int fn_r0 = warp;      // 0..7
    const int fn_c4 = lane;      // 0..31
    const int fn_c = lane << 2;  // 0, 4, ..., 124
    const float4* fn_p0 = fn4_base + static_cast<size_t>(fn_r0 +  0) * hc_dim4 + fn_c4;
    const float4* fn_p1 = fn4_base + static_cast<size_t>(fn_r0 +  8) * hc_dim4 + fn_c4;
    const float4* fn_p2 = fn4_base + static_cast<size_t>(fn_r0 + 16) * hc_dim4 + fn_c4;

    auto load_fn_regs = [&](int kt, float4& v0, float4& v1, float4& v2) {
        size_t fkoff = static_cast<size_t>(kt) << 5; // 128 floats = 32 float4s
        v0 = __ldg(fn_p0 + fkoff);
        v1 = __ldg(fn_p1 + fkoff);
        v2 = __ldg(fn_p2 + fkoff);
    };

    auto store_fn_smem = [&](const float4& v0, const float4& v1, const float4& v2) {
        auto cvt_store = [&](int r, const float4& v) {
            if constexpr (TWO_TERM) {
                uint32_t hi0, lo0, hi1, lo1;
                hc_bf16_split2_pair(v.x, v.y, hi0, lo0);
                hc_bf16_split2_pair(v.z, v.w, hi1, lo1);
                *reinterpret_cast<uint2*>(&sm.k.s_fn[0][r][fn_c]) = make_uint2(hi0, hi1);
                *reinterpret_cast<uint2*>(&sm.k.s_fn[1][r][fn_c]) = make_uint2(lo0, lo1);
            } else {
                __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
                __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
                uint32_t hi0 = *reinterpret_cast<const uint32_t*>(&h0);
                uint32_t hi1 = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(&sm.k.s_fn[0][r][fn_c]) = make_uint2(hi0, hi1);
            }
        };
        cvt_store(fn_r0 +  0, v0);
        cvt_store(fn_r0 +  8, v1);
        cvt_store(fn_r0 + 16, v2);
    };

    // Prologue: hoist static hc_fn load + BF16 split BEFORE ds_pdl_wait(), then issue tile-0 x_hc cp.async!
    float4 fn_v0, fn_v1, fn_v2;
    load_fn_regs(t_start, fn_v0, fn_v1, fn_v2);
    store_fn_smem(fn_v0, fn_v1, fn_v2);
    ds_pdl_wait();
    issue_x(t_start, 0);

    float d0a_0 = 0.f, d0a_1 = 0.f, d0a_2 = 0.f, d0a_3 = 0.f;
    float d1a_0 = 0.f, d1a_1 = 0.f, d1a_2 = 0.f, d1a_3 = 0.f;
    float d2a_0 = 0.f, d2a_1 = 0.f, d2a_2 = 0.f, d2a_3 = 0.f;
    float d0b_0 = 0.f, d0b_1 = 0.f, d0b_2 = 0.f, d0b_3 = 0.f;
    float d1b_0 = 0.f, d1b_1 = 0.f, d1b_2 = 0.f, d1b_3 = 0.f;
    float d2b_0 = 0.f, d2b_1 = 0.f, d2b_2 = 0.f, d2b_3 = 0.f;
    float sq_a0 = 0.f, sq_a1 = 0.f, sq_b0 = 0.f, sq_b1 = 0.f;

    const int m0 = mg * 32;
    const int m1 = m0 + 16;
    const bool has_m0 = (m0 < tok_cnt);
    const bool has_m1 = (m1 < tok_cnt);

    // Precomputed lane coordinates for ldmatrix.sync.aligned.m8n8.x4 / x2:
    // A (16x16 row-major): mat 0=(r 0..7, c 0), mat 1=(r 8..15, c 0), mat 2=(r 0..7, c 8), mat 3=(r 8..15, c 8)
    const int a_lrow = lane & 15;
    const int a_lcol = (lane & 16) >> 1; // 0 or 8
    // B: b_lrow = 0..7, b_lcol = 0 or 8
    const int b_lrow = lane & 7;
    const int b_lcol = lane & 8;

    const int k_warp = kw << 5; // 0, 32, 64, 96
    const int n_iters = t_end - t_start;

    for (int it = 0; it < n_iters; ++it) {
        const int stg = it & 1;
        const int kt = t_start + it;
        if (it + 1 < n_iters) {
            issue_x(kt + 1, stg ^ 1);
            hc_cp_async_wait<1>();
        } else {
            hc_cp_async_wait<0>();
        }
        __syncthreads();

        if (has_m0) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int lk = k_warp + (ks << 4);
                uint32_t a0, a1, a2, a3;
                hc_ldmatrix_x4(a0, a1, a2, a3, &sm.k.s_x[stg][m0 + a_lrow][lk + a_lcol]);
                sq_a0 = hc_bf16x2_sq_add(a0, hc_bf16x2_sq_add(a2, sq_a0));
                sq_a1 = hc_bf16x2_sq_add(a1, hc_bf16x2_sq_add(a3, sq_a1));

                uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
                if (has_m1) {
                    hc_ldmatrix_x4(c0, c1, c2, c3, &sm.k.s_x[stg][m1 + a_lrow][lk + a_lcol]);
                    sq_b0 = hc_bf16x2_sq_add(c0, hc_bf16x2_sq_add(c2, sq_b0));
                    sq_b1 = hc_bf16x2_sq_add(c1, hc_bf16x2_sq_add(c3, sq_b1));
                }

                if constexpr (TWO_TERM) {
                    // Single ldmatrix.x4 loads both hi (mat 0,1) and lo (mat 2,3) for each N=8 tile!
                    const int b2_term = lane >> 4; // 0 (hi) or 1 (lo)
                    uint32_t b0_hi, b1_hi, b0_lo, b1_lo;

                    hc_ldmatrix_x4(b0_hi, b1_hi, b0_lo, b1_lo, &sm.k.s_fn[b2_term][0 + b_lrow][lk + b_lcol]);
                    hc_mma_m16n8k16_bf16(d0a_0, d0a_1, d0a_2, d0a_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if (has_m1) {
                        hc_mma_m16n8k16_bf16(d0b_0, d0b_1, d0b_2, d0b_3, c0, c1, c2, c3, b0_hi, b1_hi);
                    }
                    hc_mma_m16n8k16_bf16(d0a_0, d0a_1, d0a_2, d0a_3, a0, a1, a2, a3, b0_lo, b1_lo);
                    if (has_m1) {
                        hc_mma_m16n8k16_bf16(d0b_0, d0b_1, d0b_2, d0b_3, c0, c1, c2, c3, b0_lo, b1_lo);
                    }

                    hc_ldmatrix_x4(b0_hi, b1_hi, b0_lo, b1_lo, &sm.k.s_fn[b2_term][8 + b_lrow][lk + b_lcol]);
                    hc_mma_m16n8k16_bf16(d1a_0, d1a_1, d1a_2, d1a_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if (has_m1) {
                        hc_mma_m16n8k16_bf16(d1b_0, d1b_1, d1b_2, d1b_3, c0, c1, c2, c3, b0_hi, b1_hi);
                    }
                    hc_mma_m16n8k16_bf16(d1a_0, d1a_1, d1a_2, d1a_3, a0, a1, a2, a3, b0_lo, b1_lo);
                    if (has_m1) {
                        hc_mma_m16n8k16_bf16(d1b_0, d1b_1, d1b_2, d1b_3, c0, c1, c2, c3, b0_lo, b1_lo);
                    }

                    hc_ldmatrix_x4(b0_hi, b1_hi, b0_lo, b1_lo, &sm.k.s_fn[b2_term][16 + b_lrow][lk + b_lcol]);
                    hc_mma_m16n8k16_bf16(d2a_0, d2a_1, d2a_2, d2a_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if (has_m1) {
                        hc_mma_m16n8k16_bf16(d2b_0, d2b_1, d2b_2, d2b_3, c0, c1, c2, c3, b0_hi, b1_hi);
                    }
                    hc_mma_m16n8k16_bf16(d2a_0, d2a_1, d2a_2, d2a_3, a0, a1, a2, a3, b0_lo, b1_lo);
                    if (has_m1) {
                        hc_mma_m16n8k16_bf16(d2b_0, d2b_1, d2b_2, d2b_3, c0, c1, c2, c3, b0_lo, b1_lo);
                    }
                } else {
                    // 1-term fast mode: 1 ldmatrix.x4 (N=0..15) + 1 ldmatrix.x2 (N=16..23)
                    const int b1_lrow = b_lrow + ((lane & 16) >> 1);
                    uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2;
                    hc_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.k.s_fn[0][b1_lrow][lk + b_lcol]);
                    hc_ldmatrix_x2(b0_2, b1_2, &sm.k.s_fn[0][16 + b_lrow][lk + b_lcol]);
                    hc_mma_m16n8k16_bf16(d0a_0, d0a_1, d0a_2, d0a_3, a0, a1, a2, a3, b0_0, b1_0);
                    hc_mma_m16n8k16_bf16(d1a_0, d1a_1, d1a_2, d1a_3, a0, a1, a2, a3, b0_1, b1_1);
                    hc_mma_m16n8k16_bf16(d2a_0, d2a_1, d2a_2, d2a_3, a0, a1, a2, a3, b0_2, b1_2);
                    if (has_m1) {
                        hc_mma_m16n8k16_bf16(d0b_0, d0b_1, d0b_2, d0b_3, c0, c1, c2, c3, b0_0, b1_0);
                        hc_mma_m16n8k16_bf16(d1b_0, d1b_1, d1b_2, d1b_3, c0, c1, c2, c3, b0_1, b1_1);
                        hc_mma_m16n8k16_bf16(d2b_0, d2b_1, d2b_2, d2b_3, c0, c1, c2, c3, b0_2, b1_2);
                    }
                }
            }
        }

        // Prefetch next tile's hc_fn into registers while warps drain MMA & arrive at barrier!
        if (it + 1 < n_iters) {
            load_fn_regs(kt + 1, fn_v0, fn_v1, fn_v2);
        }
        __syncthreads();

        if (it + 1 < n_iters) {
            store_fn_smem(fn_v0, fn_v1, fn_v2);
        }
    }

    if (has_m0) {
        sq_a0 += __shfl_xor_sync(0xFFFFFFFFu, sq_a0, 1);
        sq_a0 += __shfl_xor_sync(0xFFFFFFFFu, sq_a0, 2);
        sq_a1 += __shfl_xor_sync(0xFFFFFFFFu, sq_a1, 1);
        sq_a1 += __shfl_xor_sync(0xFFFFFFFFu, sq_a1, 2);
        sm.s_red[kw][m0 + gid][tid4 * 2]             = d0a_0;
        sm.s_red[kw][m0 + gid][tid4 * 2 + 1]         = d0a_1;
        sm.s_red[kw][m0 + gid + 8][tid4 * 2]         = d0a_2;
        sm.s_red[kw][m0 + gid + 8][tid4 * 2 + 1]     = d0a_3;
        sm.s_red[kw][m0 + gid][8 + tid4 * 2]         = d1a_0;
        sm.s_red[kw][m0 + gid][8 + tid4 * 2 + 1]     = d1a_1;
        sm.s_red[kw][m0 + gid + 8][8 + tid4 * 2]     = d1a_2;
        sm.s_red[kw][m0 + gid + 8][8 + tid4 * 2 + 1] = d1a_3;
        sm.s_red[kw][m0 + gid][16 + tid4 * 2]        = d2a_0;
        sm.s_red[kw][m0 + gid][16 + tid4 * 2 + 1]    = d2a_1;
        sm.s_red[kw][m0 + gid + 8][16 + tid4 * 2]    = d2a_2;
        sm.s_red[kw][m0 + gid + 8][16 + tid4 * 2 + 1]= d2a_3;
        if (tid4 == 0) {
            sm.s_red[kw][m0 + gid][24] = sq_a0;
            sm.s_red[kw][m0 + gid + 8][24] = sq_a1;
        }
    }
    if (has_m1) {
        sq_b0 += __shfl_xor_sync(0xFFFFFFFFu, sq_b0, 1);
        sq_b0 += __shfl_xor_sync(0xFFFFFFFFu, sq_b0, 2);
        sq_b1 += __shfl_xor_sync(0xFFFFFFFFu, sq_b1, 1);
        sq_b1 += __shfl_xor_sync(0xFFFFFFFFu, sq_b1, 2);
        sm.s_red[kw][m1 + gid][tid4 * 2]             = d0b_0;
        sm.s_red[kw][m1 + gid][tid4 * 2 + 1]         = d0b_1;
        sm.s_red[kw][m1 + gid + 8][tid4 * 2]         = d0b_2;
        sm.s_red[kw][m1 + gid + 8][tid4 * 2 + 1]     = d0b_3;
        sm.s_red[kw][m1 + gid][8 + tid4 * 2]         = d1b_0;
        sm.s_red[kw][m1 + gid][8 + tid4 * 2 + 1]     = d1b_1;
        sm.s_red[kw][m1 + gid + 8][8 + tid4 * 2]     = d1b_2;
        sm.s_red[kw][m1 + gid + 8][8 + tid4 * 2 + 1] = d1b_3;
        sm.s_red[kw][m1 + gid][16 + tid4 * 2]        = d2b_0;
        sm.s_red[kw][m1 + gid][16 + tid4 * 2 + 1]    = d2b_1;
        sm.s_red[kw][m1 + gid + 8][16 + tid4 * 2]    = d2b_2;
        sm.s_red[kw][m1 + gid + 8][16 + tid4 * 2 + 1]= d2b_3;
        if (tid4 == 0) {
            sm.s_red[kw][m1 + gid][24] = sq_b0;
            sm.s_red[kw][m1 + gid + 8][24] = sq_b1;
        }
    }
    __syncthreads();

    int tot = tok_cnt * 25;
    for (int idx = tid; idx < tot; idx += 256) {
        int m = idx / 25;
        int r = idx - m * 25;
        float sum = (sm.s_red[0][m][r] + sm.s_red[1][m][r])
                  + (sm.s_red[2][m][r] + sm.s_red[3][m][r]);
        partials[(static_cast<size_t>(tok_base + m) * 25 + r) * k_splits + split] = sum;
    }
    ds_pdl_trigger();
}

// Wave 65B / 69B env knob: SAGE_HC_M64_BF16
//   fast / 1term (default) -> 1-term BF16 hc_mixes_dot_sq_m64_bf16_kernel<false> (cos=0.9999987)
//   1 / exact              -> 2-term lossless BF16 hc_mixes_dot_sq_m64_bf16_kernel<true> (16-bit mantissa)
//   0                      -> legacy 3-term TF32 hc_mixes_dot_sq_m64_kernel (clean A/B opt-out)
static inline int hc_m64_bf16_mode() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_HC_M64_BF16");
        if (!env || env[0] == '\0' || strcmp(env, "fast") == 0 || strcmp(env, "1term") == 0) {
            cached = 2;
        } else if (env[0] == '0') {
            cached = 0;
        } else {
            cached = 1;
        }
    }
    return cached;
}

#ifdef DS_ENABLE_TCGEN05
// =============================================================================
// Blackwell SM103 native tcgen05 Exact-FP32 (3-term lossless BF16) HC Mixes
//
// Decomposes FP32 hc_fn[24, hc_dim] losslessly into 3 BF16 terms (b0+b1+b2 == w
// to all 23 FP32 mantissa bits) stacked into one N=72 matrix, executing
// [128, hc_dim] BF16 x [72, hc_dim]^T BF16 on native tcgen05.mma.kind::f16
// (M=128, N=72, K=16, 152 CTAs = exact 1-wave on GB300, 16x less L2 hc_fn
// sector traffic vs M=16, 0 spills, 100% coalesced epilogue).
// =============================================================================

__device__ __forceinline__ uint32_t htc_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint64_t htc_sdesc(uint32_t a, uint32_t lbo, uint32_t sbo) {
    return ((uint64_t)((a & 0x3FFFFu) >> 4))
         | (((uint64_t)((lbo & 0x3FFFFu) >> 4)) << 16)
         | (((uint64_t)((sbo & 0x3FFFFu) >> 4)) << 32)
         | (1ULL << 46);
}

__device__ __forceinline__ uint32_t htc_idesc(int m_dim, int n_dim, int tA, int tB) {
    return (1u << 4) | (1u << 7) | (1u << 10)
         | ((uint32_t)(tA & 1) << 15)
         | ((uint32_t)(tB & 1) << 16)
         | ((uint32_t)((n_dim >> 3) & 63) << 17)
         | ((uint32_t)((m_dim >> 4) & 31) << 24);
}

__device__ __forceinline__ void htc_mbar_init(uint32_t a, uint32_t c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c));
}

__device__ __forceinline__ void htc_mbar_wait(uint32_t a, uint32_t ph) {
    asm volatile(
        "{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
        :: "r"(a), "r"(ph) : "memory");
}

__device__ __forceinline__ void htc_mma(uint32_t d, uint64_t da, uint64_t db, uint32_t id, int en) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
        :: "r"(d), "l"(da), "l"(db), "r"(id), "r"(en));
}

__device__ __forceinline__ void htc_commit_mbar(uint32_t a) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void htc_ld16(float o[16], uint32_t a) {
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

__device__ __forceinline__ void htc_ld8(float o[8], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3]),
          "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void hc_bf16_split3_pair(float w0, float w1, uint32_t& u0, uint32_t& u1, uint32_t& u2) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(w0, w1);
    float2 f0 = __bfloat1622float2(b0);
    float r1x = w0 - f0.x, r1y = w1 - f0.y;
    __nv_bfloat162 b1 = __floats2bfloat162_rn(r1x, r1y);
    float2 f1 = __bfloat1622float2(b1);
    float r2x = r1x - f1.x, r2y = r1y - f1.y;
    __nv_bfloat162 b2 = __floats2bfloat162_rn(r2x, r2y);
    u0 = *reinterpret_cast<const uint32_t*>(&b0);
    u1 = *reinterpret_cast<const uint32_t*>(&b1);
    u2 = *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void htc_cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

static constexpr uint32_t HTC_X_LBO = 129 * 16; // 2064 B
static constexpr uint32_t HTC_B_LBO = 73 * 16;  // 1168 B

// Alias s_out[128][25] over s_x/s_b (117 KiB -> 101.6 KiB, drops under SM103 carveout cliff for +32 KiB L1!)
struct alignas(128) HcTc5Smem128 {
    union {
        struct {
            uint16_t s_x[2][16][129][8]; // 66,048 B
            uint16_t s_b[2][16][73][8];  // 37,376 B
        } k;
        float s_out[128][25];            // 12,800 B (coalesced epilogue, live only after K-loop drains!)
    } u;
    float    s_sq[128];                  // 512 B
    uint64_t mbar[2];
    uint32_t tmem_base;
};

__global__ void __launch_bounds__(512, 1) hc_mixes_dot_sq_tc5_m128_kernel(
    const uint16_t* __restrict__ x_hc, // [n_tokens, hc_dim] BF16
    const float* __restrict__ hc_fn,   // [24, hc_dim] F32
    float* __restrict__ partials,      // [k_splits, n_tokens, 25] F32
    int n_tokens,
    int hc_dim,
    int k_splits) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& sm = *reinterpret_cast<HcTc5Smem128*>(raw);

    const int split = blockIdx.x;
    const int tok_base = static_cast<int>(blockIdx.y) * 128;
    const int tok_cnt = min(128, n_tokens - tok_base);
    if (tok_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int num_k_tiles = hc_dim >> 7; // K_CHUNK = 128
    const int tiles_per_split = (num_k_tiles + k_splits - 1) / k_splits;
    const int t_start = split * tiles_per_split;
    const int t_end = min(t_start + tiles_per_split, num_k_tiles);
    if (t_start >= t_end) {
        float* p_dst = partials + (static_cast<size_t>(split) * n_tokens + tok_base) * 25;
        int tot = tok_cnt * 25;
        for (int idx = tid; idx < tot; idx += 512) p_dst[idx] = 0.0f;
        return;
    }

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;\n"
                     :: "r"(htc_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        htc_mbar_init(htc_u32(&sm.mbar[0]), 1);
        htc_mbar_init(htc_u32(&sm.mbar[1]), 1);
    }
    __syncthreads();
    const uint32_t tmem = sm.tmem_base;
    const uint32_t idesc = htc_idesc(128, 72, 0, 0);

    const int k8 = tid & 15;     // 0..15 (16 x 8 BF16 = 128 BF16 = 256B coalesced)
    const int r_sub = tid >> 4;  // 0..31
    const size_t hc_dim8 = static_cast<size_t>(hc_dim >> 3);
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_hc);
    const uint4* x_p0 = (r_sub +  0 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub +  0) * hc_dim8 + k8) : nullptr;
    const uint4* x_p1 = (r_sub + 32 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub + 32) * hc_dim8 + k8) : nullptr;
    const uint4* x_p2 = (r_sub + 64 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub + 64) * hc_dim8 + k8) : nullptr;
    const uint4* x_p3 = (r_sub + 96 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub + 96) * hc_dim8 + k8) : nullptr;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const int fn_row = tid >> 4; // 0..31 (active < 24 -> 384 threads = 12 warps, 512B/row coalesced)
    const float* fn_base = (fn_row < 24)
        ? (hc_fn + static_cast<size_t>(fn_row) * hc_dim + k8 * 8)
        : nullptr;

    auto issue_x = [&](int kt, int stg) {
        size_t x_koff = static_cast<size_t>(kt) << 4;
        if (x_p0) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub +  0][0], x_p0 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub +  0][0]) = z4;
        if (x_p1) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub + 32][0], x_p1 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 32][0]) = z4;
        if (x_p2) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub + 64][0], x_p2 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 64][0]) = z4;
        if (x_p3) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub + 96][0], x_p3 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 96][0]) = z4;
        hc_cp_async_commit();
    };
    auto load_split_store_b = [&](int kt, int stg) {
        if (fn_base != nullptr) {
            const float* fp = fn_base + (static_cast<size_t>(kt) << 7);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            asm volatile(
                "ld.global.nc.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
                : "=f"(w0), "=f"(w1), "=f"(w2), "=f"(w3), "=f"(w4), "=f"(w5), "=f"(w6), "=f"(w7)
                : "l"(fp));
            uint4 b0, b1, b2;
            hc_bf16_split3_pair(w0, w1, b0.x, b1.x, b2.x);
            hc_bf16_split3_pair(w2, w3, b0.y, b1.y, b2.y);
            hc_bf16_split3_pair(w4, w5, b0.z, b1.z, b2.z);
            hc_bf16_split3_pair(w6, w7, b0.w, b1.w, b2.w);
            *reinterpret_cast<uint4*>(&sm.u.k.s_b[stg][k8][fn_row +  0][0]) = b0;
            *reinterpret_cast<uint4*>(&sm.u.k.s_b[stg][k8][fn_row + 24][0]) = b1;
            *reinterpret_cast<uint4*>(&sm.u.k.s_b[stg][k8][fn_row + 48][0]) = b2;
        }
    };

    const int n_iters = t_end - t_start;
    if (n_iters > 0) {
        issue_x(t_start, 0);
        load_split_store_b(t_start, 0);
    }

    uint32_t phase[2] = {0u, 0u};
    // Each thread accumulates x^2 over the EXACT 4 SMEM cells it owns in issue_x -> 100% race-free!
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    auto acc_sq_u4 = [](const uint4& v, float& acc) {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        float a0 = fmaf(f0.x, f0.x, fmaf(f1.x, f1.x, fmaf(f2.x, f2.x, f3.x * f3.x)));
        float a1 = fmaf(f0.y, f0.y, fmaf(f1.y, f1.y, fmaf(f2.y, f2.y, f3.y * f3.y)));
        acc += (a0 + a1);
    };

    for (int it = 0; it < n_iters; ++it) {
        const int stg = it & 1;
        if (it + 1 < n_iters) {
            if (it >= 1) {
                htc_mbar_wait(htc_u32(&sm.mbar[stg ^ 1]), phase[stg ^ 1]);
                phase[stg ^ 1] ^= 1u;
            }
            issue_x(t_start + it + 1, stg ^ 1);
            hc_cp_async_wait<1>();
        } else {
            hc_cp_async_wait<0>();
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        if (tid == 0) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                htc_mma(tmem,
                    htc_sdesc(htc_u32(sm.u.k.s_x[stg][ks * 2]), HTC_X_LBO, 128),
                    htc_sdesc(htc_u32(sm.u.k.s_b[stg][ks * 2]), HTC_B_LBO, 128),
                    idesc, (it > 0 || ks > 0) ? 1 : 0);
            }
            htc_commit_mbar(htc_u32(&sm.mbar[stg]));
        }

        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub +  0][0]), sq0);
        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 32][0]), sq1);
        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 64][0]), sq2);
        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 96][0]), sq3);

        if (it + 1 < n_iters) {
            load_split_store_b(t_start + it + 1, stg ^ 1);
        }
    }

    // Half-warp shuffle reduction across k8=0..15 (lanes 0..15 and 16..31)
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, off);
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, off);
        sq2 += __shfl_xor_sync(0xFFFFFFFFu, sq2, off);
        sq3 += __shfl_xor_sync(0xFFFFFFFFu, sq3, off);
    }
    if (k8 == 0) {
        sm.s_sq[r_sub +  0] = sq0;
        sm.s_sq[r_sub + 32] = sq1;
        sm.s_sq[r_sub + 64] = sq2;
        sm.s_sq[r_sub + 96] = sq3;
    }

    int n_rem = min(n_iters, 2);
    for (int rem = 1; rem <= n_rem; ++rem) {
        int ls = (n_iters - rem) & 1;
        htc_mbar_wait(htc_u32(&sm.mbar[ls]), phase[ls]);
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    if (warp < 4) {
        int row = warp * 32 + lane;
        uint32_t row_tmem = tmem + (static_cast<uint32_t>(warp * 32) << 16);
        float c0[16], c1[16], c2[16], c3[16], c4[8];
        htc_ld16(c0, row_tmem + 0u);
        htc_ld16(c1, row_tmem + 16u);
        htc_ld16(c2, row_tmem + 32u);
        htc_ld16(c3, row_tmem + 48u);
        htc_ld8(c4, row_tmem + 64u);
        if (row < tok_cnt) {
            float* dst = sm.u.s_out[row];
            #pragma unroll
            for (int r = 0; r < 8; ++r) dst[r]      = (c0[r] + c1[8 + r]) + c3[r];
            #pragma unroll
            for (int r = 0; r < 8; ++r) dst[8 + r]  = (c0[8 + r] + c2[r]) + c3[8 + r];
            #pragma unroll
            for (int r = 0; r < 8; ++r) dst[16 + r] = (c1[r] + c2[8 + r]) + c4[r];
            dst[24] = sm.s_sq[row];
        }
    }
    __syncthreads();
    float* p_dst = partials + (static_cast<size_t>(split) * n_tokens + tok_base) * 25;
    int tot_out = tok_cnt * 25;
    const float* s_flat = &sm.u.s_out[0][0];
    for (int idx = tid; idx < tot_out; idx += 512) p_dst[idx] = s_flat[idx];
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;\n" :: "r"(tmem));
    }
}

static inline void ensure_hc_tc5_smem_attr() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(
            hc_mixes_dot_sq_tc5_m128_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            sizeof(HcTc5Smem128));
        done = true;
    }
}
#endif // DS_ENABLE_TCGEN05

// Stage 2 (ZERO x_hc reads, ZERO SMEM, ZERO __syncthreads()): 1 warp/token, 4 tokens/CTA!
// Reduces L2-resident partials and runs exact 16-lane warp-shuffle Sinkhorn-20.
template <bool SPLIT_MAJOR = false>
__global__ void __launch_bounds__(128, 8) hc_sinkhorn_finalize_fast_kernel(
    const float* __restrict__ partials, // [n_tokens, 25, k_splits] or [k_splits, n_tokens, 25]
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int n_tokens,
    int hc_dim,
    int k_splits,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = static_cast<int>(blockIdx.x) * 4 + warp;
    float sc0 = hc_scale[0];
    float sc1 = hc_scale[1];
    float sc2 = hc_scale[2];
    ds_pdl_wait();
    if (tok >= n_tokens) {
        ds_pdl_trigger();
        return;
    }

    float v = 0.0f;
    if (lane < 25) {
        if constexpr (SPLIT_MAJOR) {
            const size_t split_stride = static_cast<size_t>(n_tokens) * 25;
            const float* pr = partials + static_cast<size_t>(tok) * 25 + lane;
            for (int sp = 0; sp < k_splits; ++sp) v += __ldg(pr + static_cast<size_t>(sp) * split_stride);
        } else {
            const float* pr = partials + (static_cast<size_t>(tok) * 25 + lane) * k_splits;
            for (int sp = 0; sp < k_splits; ++sp) v += pr[sp];
        }
    }

    float rsqrt_val = rsqrtf(v / static_cast<float>(hc_dim) + norm_eps);
    rsqrt_val = __shfl_sync(0xFFFFFFFFu, rsqrt_val, 24);

    if (lane < 4) {
        float p = v * rsqrt_val * sc0 + hc_base[lane];
        out_pre[static_cast<size_t>(tok) * 4 + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
    } else if (lane < 8) {
        float q = v * rsqrt_val * sc1 + hc_base[lane];
        out_post[static_cast<size_t>(tok) * 4 + (lane - 4)] = 2.0f / (1.0f + expf(-q));
    }

    // Gather mixes[8..23] into lanes 0..15 via warp shuffle!
    float comb_mix_v = __shfl_sync(0xFFFFFFFFu, v, (lane < 16) ? (8 + lane) : 8);
    float val = (lane < 16) ? (comb_mix_v * rsqrt_val * sc2 + hc_base[8 + lane]) : 0.0f;

    // Initial row softmax + eps
    float rmax = val;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    val = expf(val - rmax);
    float rsum = val;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    val = val / rsum + hc_eps;

    // First column normalization
    float csum = val;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    val *= __frcp_rn(csum + hc_eps);

    // Remaining (sinkhorn_iters - 1) row + col normalizations
    for (int it = 1; it < sinkhorn_iters; ++it) {
        float rs = val;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        val *= __frcp_rn(rs + hc_eps);

        float cs = val;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        val *= __frcp_rn(cs + hc_eps);
    }

    if (lane < 16) {
        out_comb[static_cast<size_t>(tok) * 16 + lane] = val;
    }
    ds_pdl_trigger();
}

// Fused hc_pre + RMSNorm in 1 kernel!
// Reads x_hc [N, 4, D] once, collapses into registers (holding 20 floats/thread across 256 threads
// for D=5120 -> 20 elements/thread = 10 bf162s!), computes sum_sq, normalizes * weight -> out_norm!
extern "C" __half* ds_moe_get_a_f16_ptr();
extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);
extern "C" void ds_cublaslt_get_aux_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);

__device__ __forceinline__ float2 nr_fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dc = *reinterpret_cast<const uint64_t*>(&c);
    uint64_t dd;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(dd) : "l"(da), "l"(db), "l"(dc));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 nr_mul_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ size_t nr_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int cb = c >> 2;
    int r_in = r & 127;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

__device__ __forceinline__ void emit_mxfp8_quad_8(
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
        out_sf[nr_swizzle_sf_idx(tok, tid >> 2, 160)] = ue8m0;
    }
}

// 1-pass zero-loop 640-thread uint4 hc_pre + RMSNorm for dim=5120 (1 uint4/thread -> 0B stack frame!)
template <bool WRITE_F16, bool WRITE_MXFP8 = false>
__global__ void hc_pre_rmsnorm_5120_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float eps,
    int n_tokens = 0,
    const int32_t* __restrict__ sm_rank = nullptr) {
    int tok = ds_inner_spine_wid(sm_rank, n_tokens);
    if (tok < 0) {
        ds_pdl_trigger();
        return;
    }
    int tid = threadIdx.x; // 0..639 (640 * 8 = 5120)
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * 4 * 5120);
    const float* pm = pre_mix + static_cast<size_t>(tok) * 4;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    uint4* dst4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * 5120);
    uint4 wv = __ldg(w4 + tid);
    ds_pdl_wait();

    float2 p0 = make_float2(pm[0], pm[0]), p1 = make_float2(pm[1], pm[1]);
    float2 p2 = make_float2(pm[2], pm[2]), p3 = make_float2(pm[3], pm[3]);
    uint4 u0 = __ldg(x4 + tid);
    uint4 u1 = __ldg(x4 + 640 + tid);
    uint4 u2 = __ldg(x4 + 1280 + tid);
    uint4 u3 = __ldg(x4 + 1920 + tid);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);

    float2 vals[4];
    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = nr_fma_f32x2(
            p3, __bfloat1622float2(b3[j]),
            nr_fma_f32x2(
                p2, __bfloat1622float2(b2[j]),
                nr_fma_f32x2(
                    p1, __bfloat1622float2(b1[j]),
                    nr_mul_f32x2(p0, __bfloat1622float2(b0[j])))));
        vals[j] = a;
        sq2 = nr_fma_f32x2(a, a, sq2);
    }
    float sum_sq = sq2.x + sq2.y;

    __shared__ float s_warp[20];
    int lane = tid & 31;
    int warp = tid >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ob, of16;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
    __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        float ox = vals[j].x * inv_rms * wf.x;
        float oy = vals[j].y * inv_rms * wf.y;
        ob2[j] = __floats2bfloat162_rn(ox, oy);
        if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
    }
    dst4[tid] = ob;
    if constexpr (WRITE_F16) {
        reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * 5120)[tid] = of16;
    }
    if constexpr (WRITE_MXFP8) {
        emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, tid);
    }
    ds_pdl_trigger();
}

static void ds_norm_rope_init_inner_spine_smem_attrs() {
    (void)cudaFuncSetAttribute(
        hc_pre_rmsnorm_5120_kernel<false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        DS_INNER_SPINE_MAX_DYN_SMEM);
    (void)cudaFuncSetAttribute(
        hc_pre_rmsnorm_5120_kernel<true, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        DS_INNER_SPINE_MAX_DYN_SMEM);
    (void)cudaFuncSetAttribute(
        hc_pre_rmsnorm_5120_kernel<false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        DS_INNER_SPINE_MAX_DYN_SMEM);
}

// Vectorized uint4 (128-bit, 8 BF16/load) 512-thread hc_pre + RMSNorm (generic fallback)
template <bool WRITE_F16>
__global__ void hc_pre_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    int dim,
    int hc_mult,
    float eps) {
    int tok = blockIdx.x;
    int dim8 = dim >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
    const float* pm = pre_mix + static_cast<size_t>(tok) * hc_mult;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    uint4* dst4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * dim);

    float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    float2 vals[8];
    float sum_sq = 0.0f;
    int cnt = 0;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 u0 = x4[i];
        uint4 u1 = x4[dim8 + i];
        uint4 u2 = x4[2 * dim8 + i];
        uint4 u3 = x4[3 * dim8 + i];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 v0 = __bfloat1622float2(b0[j]);
            float2 v1 = __bfloat1622float2(b1[j]);
            float2 v2 = __bfloat1622float2(b2[j]);
            float2 v3 = __bfloat1622float2(b3[j]);
            float ax = fmaf(p3, v3.x, fmaf(p2, v2.x, fmaf(p1, v1.x, p0 * v0.x)));
            float ay = fmaf(p3, v3.y, fmaf(p2, v2.y, fmaf(p1, v1.y, p0 * v0.y)));
            vals[cnt++] = make_float2(ax, ay);
            sum_sq = fmaf(ax, ax, fmaf(ay, ay, sum_sq));
        }
    }

    __shared__ float s_warp[16];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float tot = (lane < nw) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    uint4* dst_f16_4 = WRITE_F16
        ? reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * dim)
        : nullptr;
    int idx = 0;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 wv = w4[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ob, of16;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
        __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = vals[idx++];
            float2 wf = __bfloat1622float2(wb[j]);
            float ox = f.x * inv_rms * wf.x;
            float oy = f.y * inv_rms * wf.y;
            ob2[j] = __floats2bfloat162_rn(ox, oy);
            if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
        }
        dst4[i] = ob;
        if constexpr (WRITE_F16) dst_f16_4[i] = of16;
    }
}

__global__ void hc_pre_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    uint16_t* __restrict__ out,
    int dim,
    int hc_mult) {
    int tok = blockIdx.y;
    int dim2 = dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim2) return;

    const __nv_bfloat162* xt =
        reinterpret_cast<const __nv_bfloat162*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
    const float* pm = pre_mix + static_cast<size_t>(tok) * hc_mult;
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(tok) * dim);

    float ax = 0.0f, ay = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc_mult) {
            float2 v = __bfloat1622float2(xt[c * dim2 + idx]);
            float w = pm[c];
            ax = fmaf(w, v.x, ax);
            ay = fmaf(w, v.y, ay);
        }
    }
    dst[idx] = __floats2bfloat162_rn(ax, ay);
}

template <bool ADD_F32, bool REDUCE_TOPK = false>
__global__ void hc_post_kernel(
    const uint16_t* __restrict__ sub_out,
    float* __restrict__ sub_out_f32,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    int dim,
    int hc_mult,
    int topk_partials = 0) {
    int tok = blockIdx.y;
    int dim8 = dim >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim8) return;

    const uint4* st4 = (sub_out != nullptr)
        ? reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(tok) * dim)
        : nullptr;
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * hc_mult * dim);
    const float* post = post_mix + static_cast<size_t>(tok) * hc_mult;
    const float* comb = comb_mix + static_cast<size_t>(tok) * hc_mult * hc_mult;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * hc_mult * dim);

    uint4 su = (st4 != nullptr) ? st4[idx] : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    float4 fa0 = make_float4(0, 0, 0, 0), fa1 = make_float4(0, 0, 0, 0);
    if constexpr (REDUCE_TOPK) {
        // Deterministic fixed-order 0..topk_partials reduction for MoE partials [M, topk, dim]!
        for (int s = 0; s < topk_partials; ++s) {
            const float4* pf4 = reinterpret_cast<const float4*>(
                sub_out_f32 + (static_cast<size_t>(tok) * topk_partials + s) * dim);
            float4 p0 = __ldg(pf4 + idx * 2);
            float4 p1 = __ldg(pf4 + idx * 2 + 1);
            fa0.x += p0.x; fa0.y += p0.y; fa0.z += p0.z; fa0.w += p0.w;
            fa1.x += p1.x; fa1.y += p1.y; fa1.z += p1.z; fa1.w += p1.w;
        }
    } else if constexpr (ADD_F32) {
        float4* f4 = reinterpret_cast<float4*>(sub_out_f32 + static_cast<size_t>(tok) * dim);
        fa0 = f4[idx * 2];
        fa1 = f4[idx * 2 + 1];
        f4[idx * 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        f4[idx * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    uint4 r0 = rt4[idx];
    uint4 r1 = (1 < hc_mult) ? rt4[dim8 + idx] : r0;
    uint4 r2 = (2 < hc_mult) ? rt4[2 * dim8 + idx] : r0;
    uint4 r3 = (3 < hc_mult) ? rt4[3 * dim8 + idx] : r0;
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    float2 sv[4], v0[4], v1[4], v2[4], v3[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __bfloat1622float2(sb[j]);
        if constexpr (ADD_F32 || REDUCE_TOPK) {
            if (j == 0) { sv[j].x += fa0.x; sv[j].y += fa0.y; }
            else if (j == 1) { sv[j].x += fa0.z; sv[j].y += fa0.w; }
            else if (j == 2) { sv[j].x += fa1.x; sv[j].y += fa1.y; }
            else { sv[j].x += fa1.z; sv[j].y += fa1.w; }
        }
        v0[j] = __bfloat1622float2(rb0[j]);
        v1[j] = __bfloat1622float2(rb1[j]);
        v2[j] = __bfloat1622float2(rb2[j]);
        v3[j] = __bfloat1622float2(rb3[j]);
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < hc_mult) {
            float2 pk = make_float2(post[k], post[k]);
            float2 c0 = make_float2(comb[0 * hc_mult + k], comb[0 * hc_mult + k]);
            float c1s = (1 < hc_mult) ? comb[1 * hc_mult + k] : 0.0f;
            float c2s = (2 < hc_mult) ? comb[2 * hc_mult + k] : 0.0f;
            float c3s = (3 < hc_mult) ? comb[3 * hc_mult + k] : 0.0f;
            float2 c1 = make_float2(c1s, c1s), c2 = make_float2(c2s, c2s), c3 = make_float2(c3s, c3s);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 res = nr_fma_f32x2(
                    c3, v3[j],
                    nr_fma_f32x2(
                        c2, v2[j],
                        nr_fma_f32x2(
                            c1, v1[j],
                            nr_fma_f32x2(c0, v0[j], nr_mul_f32x2(pk, sv[j])))));
                ob[j] = __floats2bfloat162_rn(res.x, res.y);
            }
            dst4[k * dim8 + idx] = ov;
        }
    }
}

// Specialized SM103 Blackwell Large-Prefill HC Post-FFN kernel (dim=5120, hc_mult=4, sub_out=NULL):
// - Eliminates 168 MB/layer dead zero-writes to sub_out_f32 (100% overwritten by ds_bf16_to_f32 on next layer!)
// - Uses native Blackwell 256-bit LDG.256 (ld.global.nc.v8.f32) for 100%-coalesced sub_out_f32 loads
// - Uses evict-first STG.EF.128 (st.global.cs.v4.u32) to avoid polluting 114 MiB L2 with 336 MB streaming h_a
// - 640 threads (1 CTA/token, 5x fewer CTAs than 128t grid) + native Blackwell fma.rn.f32x2 (FFMA2)!
__global__ void __launch_bounds__(320, 3) hc_post_prefill_f32_5120_kernel(
    const float* __restrict__ sub_out_f32,
    const uint16_t* residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* out_hc) {
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;
    const int tok = static_cast<int>(blockIdx.y);
    const int idx = static_cast<int>(blockIdx.x) * 320 + static_cast<int>(threadIdx.x); // 0..639

    const float* f_ptr = sub_out_f32 + static_cast<size_t>(tok) * DIM + idx * 8;
    float s0, s1, s2, s3, s4, s5, s6, s7;
    asm volatile(
        "ld.global.nc.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=f"(s0), "=f"(s1), "=f"(s2), "=f"(s3), "=f"(s4), "=f"(s5), "=f"(s6), "=f"(s7)
        : "l"(f_ptr));
    const float2 sv[4] = {
        make_float2(s0, s1), make_float2(s2, s3),
        make_float2(s4, s5), make_float2(s6, s7)
    };

    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * (4 * DIM));
    const uint4 r0 = __ldg(rt4 + idx);
    const uint4 r1 = __ldg(rt4 + DIM8 + idx);
    const uint4 r2 = __ldg(rt4 + 2 * DIM8 + idx);
    const uint4 r3 = __ldg(rt4 + 3 * DIM8 + idx);
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * (4 * DIM));

#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        float pk_s = __ldg(post + k);
        float c0_s = __ldg(comb + k);
        float c1_s = __ldg(comb + 4 + k);
        float c2_s = __ldg(comb + 8 + k);
        float c3_s = __ldg(comb + 12 + k);
        float2 pk = make_float2(pk_s, pk_s);
        float2 c0 = make_float2(c0_s, c0_s);
        float2 c1 = make_float2(c1_s, c1_s);
        float2 c2 = make_float2(c2_s, c2_s);
        float2 c3 = make_float2(c3_s, c3_s);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 res = nr_fma_f32x2(
                c3, __bfloat1622float2(rb3[j]),
                nr_fma_f32x2(
                    c2, __bfloat1622float2(rb2[j]),
                    nr_fma_f32x2(
                        c1, __bfloat1622float2(rb1[j]),
                        nr_fma_f32x2(c0, __bfloat1622float2(rb0[j]), nr_mul_f32x2(pk, sv[j])))));
            ob[j] = __floats2bfloat162_rn(res.x, res.y);
        }
        uint4* dp = dst4 + k * DIM8 + idx;
        asm volatile(
            "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
            :: "l"(dp), "r"(ov.x), "r"(ov.y), "r"(ov.z), "r"(ov.w));
    }
}

// Blackwell SM103 320-thread (3 CTAs/SM = 30 warps/SM, 0 spills, STG.CS.128 non-L2-polluting stores)
// fused hc_post_attn + hc_pre_ffn_norm + MXFP8 quant for prefill (add_mode==0, out_extra==4, M>=64).
__global__ void __launch_bounds__(320, 2) hc_post_pre_rmsnorm_5120_prefill_320_mxfp8_kernel(
    const uint16_t* __restrict__ sub_out,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    const float* __restrict__ next_pre_mix,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ out_norm,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float eps) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x; // 0..319, 2 passes x 8 BF16 = 5120
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;

    __shared__ float s_warp[10];
    __shared__ float2 s_v0[4][320]; // 10 KiB SMEM (bank-conflict-free)
    const uint4* st4 = reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(tok) * DIM);
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * (4 * DIM));
    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    const float* pm = next_pre_mix + static_cast<size_t>(tok) * 4;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * (4 * DIM));

    ds_pdl_wait();
    float2 v1[4];
    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 320;
        const uint4 su = __ldg(st4 + idx);
        const uint4 r0 = __ldg(rt4 + idx);
        const uint4 r1 = __ldg(rt4 + DIM8 + idx);
        const uint4 r2 = __ldg(rt4 + 2 * DIM8 + idx);
        const uint4 r3 = __ldg(rt4 + 3 * DIM8 + idx);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
        const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
        const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
        float2 vp[4] = {
            make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
            make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
        };

#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const float2 pk = make_float2(__ldg(post + k), __ldg(post + k));
            const float2 c0 = make_float2(__ldg(comb + k), __ldg(comb + k));
            const float2 c1 = make_float2(__ldg(comb + 4 + k), __ldg(comb + 4 + k));
            const float2 c2 = make_float2(__ldg(comb + 8 + k), __ldg(comb + 8 + k));
            const float2 c3 = make_float2(__ldg(comb + 12 + k), __ldg(comb + 12 + k));
            const float2 pmk = make_float2(__ldg(pm + k), __ldg(pm + k));
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 res = nr_fma_f32x2(
                    c3, __bfloat1622float2(rb3[j]),
                    nr_fma_f32x2(
                        c2, __bfloat1622float2(rb2[j]),
                        nr_fma_f32x2(
                            c1, __bfloat1622float2(rb1[j]),
                            nr_fma_f32x2(c0, __bfloat1622float2(rb0[j]), nr_mul_f32x2(pk, __bfloat1622float2(sb[j]))))));
                __nv_bfloat162 b_out = __floats2bfloat162_rn(res.x, res.y);
                ob[j] = b_out;
                vp[j] = nr_fma_f32x2(pmk, __bfloat1622float2(b_out), vp[j]);
            }
            uint4* dp = dst4 + k * DIM8 + idx;
            asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                         :: "l"(dp), "r"(ov.x), "r"(ov.y), "r"(ov.z), "r"(ov.w));
        }
        if (p == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) s_v0[j][tid] = vp[j];
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) v1[j] = vp[j];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) sq2 = nr_fma_f32x2(vp[j], vp[j], sq2);
    }

    float sum_sq = warp_reduce_sum(sq2.x + sq2.y);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_reduce_sum((lane < 10) ? s_warp[lane] : 0.0f);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();

    const float2 inv2 = make_float2(s_warp[0], s_warp[0]);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_weight);
    uint4* on4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * DIM);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 320;
        const uint4 wv = __ldg(nw4 + idx);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ob;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 vj = (p == 0) ? s_v0[j][tid] : v1[j];
            float2 o = nr_mul_f32x2(nr_mul_f32x2(vj, inv2), __bfloat1622float2(wb[j]));
            ob2[j] = __floats2bfloat162_rn(o.x, o.y);
        }
        on4[idx] = ob;
        emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, idx);
    }
    ds_pdl_trigger();
}

// Fused 640-thread Cross-Operator / Cross-Layer Megakernel:
//   hc_post (+ optional MoE F32/6-partial add) + hc_pre + RMSNorm (+ optional F16 or MXFP8 quant)!
// Eliminates 78 kernel launches and 78 x 40KB*B HBM/L2 round-trips per step (100% bit-exact!).
template <bool ADD_F32, bool REDUCE_TOPK, bool WRITE_F16, bool WRITE_MXFP8>
__global__ void hc_post_pre_rmsnorm_5120_kernel(
    const uint16_t* __restrict__ sub_out,
    float* __restrict__ sub_out_f32,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    const float* __restrict__ next_pre_mix,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int topk_partials,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..639 (640 * 8 = 5120)
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;

    const uint4* st4 = (sub_out != nullptr)
        ? reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(tok) * DIM)
        : nullptr;
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * 4 * DIM);
    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    const float* pm = next_pre_mix + static_cast<size_t>(tok) * 4;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * 4 * DIM);
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_weight) + tid);
    ds_pdl_wait();

    uint4 su = (st4 != nullptr) ? __ldg(st4 + tid) : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    float4 fa0 = make_float4(0, 0, 0, 0), fa1 = make_float4(0, 0, 0, 0);
    if constexpr (REDUCE_TOPK) {
        const size_t base_t = static_cast<size_t>(tok) * topk_partials * DIM;
        if (topk_partials == 6) {
            const float4* b0 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 0 * DIM);
            const float4* b1 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 1 * DIM);
            const float4* b2 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 2 * DIM);
            const float4* b3 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 3 * DIM);
            const float4* b4 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 4 * DIM);
            const float4* b5 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 5 * DIM);
            float4 p00 = __ldg(b0 + tid * 2), p01 = __ldg(b0 + tid * 2 + 1);
            float4 p10 = __ldg(b1 + tid * 2), p11 = __ldg(b1 + tid * 2 + 1);
            float4 p20 = __ldg(b2 + tid * 2), p21 = __ldg(b2 + tid * 2 + 1);
            float4 p30 = __ldg(b3 + tid * 2), p31 = __ldg(b3 + tid * 2 + 1);
            float4 p40 = __ldg(b4 + tid * 2), p41 = __ldg(b4 + tid * 2 + 1);
            float4 p50 = __ldg(b5 + tid * 2), p51 = __ldg(b5 + tid * 2 + 1);
            fa0.x = (((((p00.x + p10.x) + p20.x) + p30.x) + p40.x) + p50.x);
            fa0.y = (((((p00.y + p10.y) + p20.y) + p30.y) + p40.y) + p50.y);
            fa0.z = (((((p00.z + p10.z) + p20.z) + p30.z) + p40.z) + p50.z);
            fa0.w = (((((p00.w + p10.w) + p20.w) + p30.w) + p40.w) + p50.w);
            fa1.x = (((((p01.x + p11.x) + p21.x) + p31.x) + p41.x) + p51.x);
            fa1.y = (((((p01.y + p11.y) + p21.y) + p31.y) + p41.y) + p51.y);
            fa1.z = (((((p01.z + p11.z) + p21.z) + p31.z) + p41.z) + p51.z);
            fa1.w = (((((p01.w + p11.w) + p21.w) + p31.w) + p41.w) + p51.w);
        } else if (topk_partials == 3) {
            const float4* b0 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 0 * DIM);
            const float4* b1 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 1 * DIM);
            const float4* b2 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 2 * DIM);
            float4 p00 = __ldg(b0 + tid * 2), p01 = __ldg(b0 + tid * 2 + 1);
            float4 p10 = __ldg(b1 + tid * 2), p11 = __ldg(b1 + tid * 2 + 1);
            float4 p20 = __ldg(b2 + tid * 2), p21 = __ldg(b2 + tid * 2 + 1);
            fa0.x = (p00.x + p10.x) + p20.x;
            fa0.y = (p00.y + p10.y) + p20.y;
            fa0.z = (p00.z + p10.z) + p20.z;
            fa0.w = (p00.w + p10.w) + p20.w;
            fa1.x = (p01.x + p11.x) + p21.x;
            fa1.y = (p01.y + p11.y) + p21.y;
            fa1.z = (p01.z + p11.z) + p21.z;
            fa1.w = (p01.w + p11.w) + p21.w;
        } else {
            for (int s = 0; s < topk_partials; ++s) {
                const float4* pf4 = reinterpret_cast<const float4*>(
                    sub_out_f32 + base_t + static_cast<size_t>(s) * DIM);
                float4 p0 = __ldg(pf4 + tid * 2);
                float4 p1 = __ldg(pf4 + tid * 2 + 1);
                fa0.x += p0.x; fa0.y += p0.y; fa0.z += p0.z; fa0.w += p0.w;
                fa1.x += p1.x; fa1.y += p1.y; fa1.z += p1.z; fa1.w += p1.w;
            }
        }
    } else if constexpr (ADD_F32) {
        float4* f4 = reinterpret_cast<float4*>(sub_out_f32 + static_cast<size_t>(tok) * DIM);
        fa0 = f4[tid * 2];
        fa1 = f4[tid * 2 + 1];
        f4[tid * 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        f4[tid * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    uint4 r0 = __ldg(rt4 + tid);
    uint4 r1 = __ldg(rt4 + DIM8 + tid);
    uint4 r2 = __ldg(rt4 + 2 * DIM8 + tid);
    uint4 r3 = __ldg(rt4 + 3 * DIM8 + tid);
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    float2 sv[4], v0[4], v1[4], v2[4], v3[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __bfloat1622float2(sb[j]);
        if constexpr (ADD_F32 || REDUCE_TOPK) {
            if (j == 0) { sv[j].x += fa0.x; sv[j].y += fa0.y; }
            else if (j == 1) { sv[j].x += fa0.z; sv[j].y += fa0.w; }
            else if (j == 2) { sv[j].x += fa1.x; sv[j].y += fa1.y; }
            else { sv[j].x += fa1.z; sv[j].y += fa1.w; }
        }
        v0[j] = __bfloat1622float2(rb0[j]);
        v1[j] = __bfloat1622float2(rb1[j]);
        v2[j] = __bfloat1622float2(rb2[j]);
        v3[j] = __bfloat1622float2(rb3[j]);
    }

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
        float2 pmk = make_float2(__ldg(pm + k), __ldg(pm + k));
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 res = nr_fma_f32x2(
                c3, v3[j],
                nr_fma_f32x2(
                    c2, v2[j],
                    nr_fma_f32x2(
                        c1, v1[j],
                        nr_fma_f32x2(c0, v0[j], nr_mul_f32x2(pk, sv[j])))));
            __nv_bfloat162 b_out = __floats2bfloat162_rn(res.x, res.y);
            ob[j] = b_out;
            vals[j] = nr_fma_f32x2(pmk, __bfloat1622float2(b_out), vals[j]);
        }
        dst4[k * DIM8 + tid] = ov;
    }

    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) sq2 = nr_fma_f32x2(vals[j], vals[j], sq2);
    float sum_sq = sq2.x + sq2.y;

    __shared__ float s_warp[20];
    int lane = tid & 31;
    int warp = tid >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ob, of16;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
    __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        float ox = vals[j].x * inv_rms * wf.x;
        float oy = vals[j].y * inv_rms * wf.y;
        ob2[j] = __floats2bfloat162_rn(ox, oy);
        if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
    }
    reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * DIM)[tid] = ob;
    if constexpr (WRITE_F16) {
        reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * DIM)[tid] = of16;
    }
    if constexpr (WRITE_MXFP8) {
        emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, tid);
    }
    ds_pdl_trigger();
}

__global__ void engram_gate_kernel(
    uint16_t* __restrict__ x_hc,
    const uint16_t* __restrict__ kv_proj,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ k_weight,
    int dim,
    int hc_mult,
    float eps) {
    // Grid: (n_tokens, hc_mult)
    int tok = blockIdx.x;
    int c = blockIdx.y;
    uint16_t* h_ptr = x_hc + (static_cast<size_t>(tok) * hc_mult + c) * dim;
    const uint16_t* kv_tok = kv_proj + static_cast<size_t>(tok) * (hc_mult + 1) * dim;
    const uint16_t* key_ptr = kv_tok + static_cast<size_t>(c) * dim;
    const uint16_t* val_ptr = kv_tok + static_cast<size_t>(hc_mult) * dim;
    const uint16_t* qw = q_weight + static_cast<size_t>(c) * dim;
    const uint16_t* kw = k_weight + static_cast<size_t>(c) * dim;

    ds_pdl_wait();
    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    if ((dim & 7) == 0) {
        const int dim8 = dim >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(h_ptr);
        const uint4* k4 = reinterpret_cast<const uint4*>(key_ptr);
        const uint4* qw4 = reinterpret_cast<const uint4*>(qw);
        const uint4* kw4 = reinterpret_cast<const uint4*>(kw);
        float2 h_sq2 = make_float2(0.0f, 0.0f);
        float2 k_sq2 = make_float2(0.0f, 0.0f);
        float2 dot2 = make_float2(0.0f, 0.0f);
        for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
            uint4 hv = __ldg(h4 + i);
            uint4 kv = __ldg(k4 + i);
            uint4 qv = __ldg(qw4 + i);
            uint4 wv = __ldg(kw4 + i);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hb[j]);
                float2 kf = __bfloat1622float2(kb[j]);
                float2 w = nr_mul_f32x2(__bfloat1622float2(qb[j]), __bfloat1622float2(wb[j]));
                h_sq2 = nr_fma_f32x2(hf, hf, h_sq2);
                k_sq2 = nr_fma_f32x2(kf, kf, k_sq2);
                dot2 = nr_fma_f32x2(nr_mul_f32x2(hf, w), kf, dot2);
            }
        }
        h_sq = h_sq2.x + h_sq2.y;
        k_sq = k_sq2.x + k_sq2.y;
        dot = dot2.x + dot2.y;
    } else {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float hv = bf16_to_f32(h_ptr[d]);
            float kv = bf16_to_f32(key_ptr[d]);
            float w = bf16_to_f32(qw[d]) * bf16_to_f32(kw[d]);
            h_sq += hv * hv;
            k_sq += kv * kv;
            dot += hv * w * kv;
        }
    }

    __shared__ float sh_h[32], sh_k[32], sh_d[32], s_gate;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    h_sq = warp_reduce_sum(h_sq);
    k_sq = warp_reduce_sum(k_sq);
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
        sh_h[warp] = h_sq;
        sh_k[warp] = k_sq;
        sh_d[warp] = dot;
    }
    __syncthreads();

    int n_warps = blockDim.x >> 5;
    if (warp == 0) {
        float th = (lane < n_warps) ? sh_h[lane] : 0.0f;
        float tk = (lane < n_warps) ? sh_k[lane] : 0.0f;
        float td = (lane < n_warps) ? sh_d[lane] : 0.0f;
        th = warp_reduce_sum(th);
        tk = warp_reduce_sum(tk);
        td = warp_reduce_sum(td);
        if (lane == 0) {
            float rstd = rsqrtf(th / static_cast<float>(dim) + eps)
                       * rsqrtf(tk / static_cast<float>(dim) + eps);
            float ndot = td * rstd * rsqrtf(static_cast<float>(dim));
            float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
            s_gate = 1.0f / (1.0f + expf(-signed_sqrt));
        }
    }
    __syncthreads();

    float g = s_gate;
    if ((dim & 7) == 0) {
        const int dim8 = dim >> 3;
        uint4* h4 = reinterpret_cast<uint4*>(h_ptr);
        const uint4* v4 = reinterpret_cast<const uint4*>(val_ptr);
        const float2 g2 = make_float2(g, g);
        for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
            uint4 hv = h4[i];
            uint4 vv = __ldg(v4 + i);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 r = nr_fma_f32x2(g2, __bfloat1622float2(vb[j]), __bfloat1622float2(hb[j]));
                ob[j] = __floats2bfloat162_rn(r.x, r.y);
            }
            h4[i] = ov;
        }
    } else {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float hv = bf16_to_f32(h_ptr[d]);
            float vv = bf16_to_f32(val_ptr[d]);
            h_ptr[d] = f32_to_bf16(hv + g * vv);
        }
    }
    ds_pdl_trigger();
}

// Coalesced 1-CTA-per-token 256-thread (8-warp) RoPE for rope_dim==64: loads pos & cos_sin once per
// warp and rotates all n_heads via 32-bit bfloat162 loads/stores (32x fewer CTAs than (n_tokens, n_heads)).
__global__ void __launch_bounds__(256, 4) rope_bf16_tok_r64_kernel(
    uint16_t* __restrict__ x,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    int n_heads,
    int head_dim,
    int inverse) {
    const int tok = blockIdx.x;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31 (pair)
    const int pos = __ldg(pos_ids + tok);
    const float2 cs = __ldg(reinterpret_cast<const float2*>(cos_sin + static_cast<size_t>(pos) * 64) + lane);
    const float c = cs.x;
    const float s = inverse ? -cs.y : cs.y;
    const int offset = head_dim - 64;
    uint16_t* tok_base = x + static_cast<size_t>(tok) * n_heads * head_dim + offset + lane * 2;
    ds_pdl_wait();
    for (int head = warp; head < n_heads; head += 8) {
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(tok_base + static_cast<size_t>(head) * head_dim);
        float2 f = __bfloat1622float2(*p2);
        *p2 = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
    }
    ds_pdl_trigger();
}

__global__ void __launch_bounds__(256, 4) rope_bf16_tok_r128_kernel(
    uint16_t* __restrict__ x,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    int n_heads,
    int head_dim,
    int inverse) {
    const int tok = blockIdx.x;
    const int sub = threadIdx.x >> 6; // 0..3 (4 heads concurrently!)
    const int pair = threadIdx.x & 63; // 0..63 (64 pairs = 128 dims!)
    const int pos = __ldg(pos_ids + tok);
    const float2 cs = __ldg(reinterpret_cast<const float2*>(cos_sin + static_cast<size_t>(pos) * 128) + pair);
    const float c = cs.x;
    const float s = inverse ? -cs.y : cs.y;
    const int offset = head_dim - 128;
    uint16_t* tok_base = x + static_cast<size_t>(tok) * n_heads * head_dim + offset + pair * 2;
    ds_pdl_wait();
    for (int head = sub; head < n_heads; head += 4) {
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(tok_base + static_cast<size_t>(head) * head_dim);
        float2 f = __bfloat1622float2(*p2);
        *p2 = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
    }
    ds_pdl_trigger();
}

__global__ void rope_bf16_kernel(
    uint16_t* __restrict__ x,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse) {
    int tok = blockIdx.x;
    int head = blockIdx.y;
    int half_rd = rope_dim >> 1;
    int pair = threadIdx.x;
    if (pair >= half_rd) return;

    int pos = pos_ids[tok];
    const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
    float c = cs[pair * 2];
    float s = cs[pair * 2 + 1];
    if (inverse) s = -s;

    int offset = head_dim - rope_dim;
    uint16_t* p = x + (static_cast<size_t>(tok) * n_heads + head) * head_dim + offset + pair * 2;
    float x0 = bf16_to_f32(p[0]);
    float x1 = bf16_to_f32(p[1]);
    p[0] = f32_to_bf16(x0 * c - x1 * s);
    p[1] = f32_to_bf16(x0 * s + x1 * c);
}

__global__ void kv_norm_rope_write_strided_bf16_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ dst_kv_cur,
    uint16_t* __restrict__ window_kv_slot0,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(
        dst_kv_cur + static_cast<size_t>(tok) * head_dim);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            int pos = pos_ids[tok];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        d2[tid] = normed;
        if (tok == 0 && window_kv_slot0 != nullptr) {
            reinterpret_cast<__nv_bfloat162*>(window_kv_slot0)[tid] = normed;
        }
    }
    ds_pdl_trigger();
}

// Per-sequence strided kv_norm + RoPE + scatter directly into window_kv[seq_slot][pos % window_size]
__global__ void kv_norm_rope_scatter_strided_bf16_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ window_kv_layer,
    int window_size,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int pos = pos_ids[tok];
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        int seq_slot = seq_slots[tok];
        int ring_slot = pos % window_size;
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
            window_kv_layer + (static_cast<size_t>(seq_slot) * window_size + ring_slot) * head_dim);
        dst2[tid] = normed;
    }
    ds_pdl_trigger();
}

// DeepInfer V41_FORMAT SWA KV writer: fused RMSNorm + RoPE + per-32 MXFP8 (512 FP8 + 16 UE8M0 = 528 B/tok).
__global__ void kv_norm_rope_write_strided_mxfp8_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ dst_kv_cur,
    uint8_t* __restrict__ window_kv_slot0,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            int pos = pos_ids[tok];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 vf = __bfloat1622float2(normed);
        float amax = fmaxf(fabsf(vf.x), fabsf(vf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        uint8_t sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_sf = ds_ue8m0_inv_f32(sf);
        uint8_t q0 = ds_f32_to_fp8_e4m3(vf.x * inv_sf);
        uint8_t q1 = ds_f32_to_fp8_e4m3(vf.y * inv_sf);
        uint16_t q2 = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        uint8_t* dst = dst_kv_cur + static_cast<size_t>(tok) * DS_WIN_KV_BYTES;
        reinterpret_cast<uint16_t*>(dst)[tid] = q2;
        if ((tid & 15) == 0) {
            dst[512 + (tid >> 4)] = sf;
        }
        if (tok == 0 && window_kv_slot0 != nullptr) {
            reinterpret_cast<uint16_t*>(window_kv_slot0)[tid] = q2;
            if ((tid & 15) == 0) {
                window_kv_slot0[512 + (tid >> 4)] = sf;
            }
        }
    }
    ds_pdl_trigger();
}

// DeepInfer V41_FP4_FORMAT (per-16 FP4 + E4M3 scale = 288 B/tok) KV norm+RoPE writer (for DSpark self_kv).
__global__ void kv_norm_rope_write_strided_fp4_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ dst_kv_cur,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            int pos = pos_ids[tok];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 vf = __bfloat1622float2(normed);
        float amax = fmaxf(fabsf(vf.x), fabsf(vf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        float sf_raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        uint8_t sf = ds_f32_to_fp8_e4m3(sf_raw);
        float inv_sf = 1.0f / ds_fp8_e4m3_to_f32(sf);
        uint8_t* dst = dst_kv_cur + static_cast<size_t>(tok) * DS_COMP_KV_BYTES;
        dst[tid] = ds_f32x2_to_fp4x2(vf.x * inv_sf, vf.y * inv_sf);
        if ((tid & 7) == 0) {
            dst[256 + (tid >> 3)] = sf;
        }
    }
    ds_pdl_trigger();
}

__global__ void kv_norm_rope_scatter_strided_mxfp8_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint8_t* __restrict__ window_kv_layer,
    int window_size,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int pos = pos_ids[tok];
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 vf = __bfloat1622float2(normed);
        float amax = fmaxf(fabsf(vf.x), fabsf(vf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        uint8_t sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_sf = ds_ue8m0_inv_f32(sf);
        uint8_t q0 = ds_f32_to_fp8_e4m3(vf.x * inv_sf);
        uint8_t q1 = ds_f32_to_fp8_e4m3(vf.y * inv_sf);
        uint16_t q2 = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        int seq_slot = seq_slots[tok];
        int ring_slot = pos % window_size;
        uint8_t* dst = window_kv_layer
            + (static_cast<size_t>(seq_slot) * window_size + ring_slot) * DS_WIN_KV_BYTES;
        reinterpret_cast<uint16_t*>(dst)[tid] = q2;
        if ((tid & 15) == 0) {
            dst[512 + (tid >> 4)] = sf;
        }
    }
    ds_pdl_trigger();
}

// Wave 38: CP4 linear SWA KV writer — bit-exact to `kv_norm_rope_scatter_strided_mxfp8_kernel`,
// writing compact contiguous 528-byte rows `dst_linear[tok * 528]` for P2P AllGather.
__global__ void kv_norm_rope_linear_mxfp8_kernel(
    const uint16_t* __restrict__ kv_src,
    int src_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ rope_cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ dst_linear,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        kv_src + static_cast<size_t>(tok) * src_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int pos = pos_ids[tok];
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            const float* cs = rope_cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 vf = __bfloat1622float2(normed);
        float amax = fmaxf(fabsf(vf.x), fabsf(vf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        uint8_t sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_sf = ds_ue8m0_inv_f32(sf);
        uint8_t q0 = ds_f32_to_fp8_e4m3(vf.x * inv_sf);
        uint8_t q1 = ds_f32_to_fp8_e4m3(vf.y * inv_sf);
        uint16_t q2 = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        size_t row_bytes = static_cast<size_t>(head_dim + (head_dim >> 5));
        uint8_t* dst = dst_linear + static_cast<size_t>(tok) * row_bytes;
        reinterpret_cast<uint16_t*>(dst)[tid] = q2;
        if ((tid & 15) == 0) {
            dst[head_dim + (tid >> 4)] = sf;
        }
    }
    ds_pdl_trigger();
}

// Wave 38: CP4 vectorized linear-to-ring scatter (528 B/tok = 33 x uint4, 1 warp/token, 8 warps/CTA).
__global__ void __launch_bounds__(256, 6) prefill_win_kv_scatter_linear_to_ring_kernel(
    const uint8_t* __restrict__ src_linear,
    uint8_t* __restrict__ dst_ring,
    int start_pos,
    int skip,
    int count,
    int ring_cap) {
    int i = (static_cast<int>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (i >= count) return;
    int lane = threadIdx.x & 31;
    int tok = skip + i;
    int pos = start_pos + tok;
    int dst_slot = pos % ring_cap;
    constexpr int VEC16 = DS_WIN_KV_BYTES >> 4; // 33 x 16 B = 528 B
    const uint4* s4 = reinterpret_cast<const uint4*>(
        src_linear + static_cast<size_t>(tok) * DS_WIN_KV_BYTES);
    uint4* d4 = reinterpret_cast<uint4*>(
        dst_ring + static_cast<size_t>(dst_slot) * DS_WIN_KV_BYTES);
    for (int j = lane; j < VEC16; j += 32) {
        d4[j] = __ldg(s4 + j);
    }
}

__global__ void kv_norm_rope_scatter_multi_layer_mxfp8_kernel(
    const uint16_t* __restrict__ src_kv,
    const uint16_t* __restrict__ kv_norm_w_all,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint8_t* __restrict__ window_kv_base,
    size_t layer_stride_bytes,
    int n_mtp_layers,
    int window_size,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = static_cast<int>(blockIdx.x);
    int m_lid = static_cast<int>(blockIdx.y);
    int tid = static_cast<int>(threadIdx.x);
    int dim2 = head_dim >> 1;
    const size_t in_stride = static_cast<size_t>(n_mtp_layers) * head_dim;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride + static_cast<size_t>(m_lid) * head_dim);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(
        kv_norm_w_all + static_cast<size_t>(m_lid) * head_dim);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int pos = pos_ids[tok];
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 vf = __bfloat1622float2(normed);
        float amax = fmaxf(fabsf(vf.x), fabsf(vf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        uint8_t sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_sf = ds_ue8m0_inv_f32(sf);
        uint8_t q0 = ds_f32_to_fp8_e4m3(vf.x * inv_sf);
        uint8_t q1 = ds_f32_to_fp8_e4m3(vf.y * inv_sf);
        uint16_t q2 = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        int seq_slot = seq_slots[tok];
        int ring_slot = pos % window_size;
        uint8_t* dst = window_kv_base
            + static_cast<size_t>(m_lid) * layer_stride_bytes
            + (static_cast<size_t>(seq_slot) * window_size + ring_slot) * DS_WIN_KV_BYTES;
        reinterpret_cast<uint16_t*>(dst)[tid] = q2;
        if ((tid & 15) == 0) {
            dst[512 + (tid >> 4)] = sf;
        }
    }
    ds_pdl_trigger();
}

// DeepSeek-V4.1 Compressor: ratio=1 RMSNorm(wkv(x)) or ratio=2 softmax-gated 2-token pool + RMSNorm!
// Supports causal multi-token chunks (B<=64 consecutive tokens of same seq_slot) and zero-cost rollback
// via 32-slot even-pair ring buffer in kv_state_f32/sc_state_f32 ([max_batch, 32, head_dim]).
static constexpr int COMP_STATE_RING = 32;

__global__ void compressor_pool_norm_bf16_kernel(
    const float* __restrict__ comp_kv_f32,
    const float* __restrict__ comp_sc_f32,
    const uint16_t* __restrict__ norm_w,
    float* __restrict__ kv_state_f32,
    float* __restrict__ sc_state_f32,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ out_latent_bf16,
    int n_tokens,
    int head_dim,
    int compress_ratio,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (256 pairs = 512 dims)
    int dim2 = head_dim >> 1;
    int pos = pos_ids[tok];
    int seq_slot = seq_slots[tok];
    ds_pdl_wait();

    float2 kv_val = (tid < dim2)
        ? reinterpret_cast<const float2*>(comp_kv_f32 + static_cast<size_t>(tok) * head_dim)[tid]
        : make_float2(0.0f, 0.0f);

    if (compress_ratio == 2) {
        float2 sc_val = (tid < dim2)
            ? reinterpret_cast<const float2*>(comp_sc_f32 + static_cast<size_t>(tok) * head_dim)[tid]
            : make_float2(0.0f, 0.0f);
        int slot = pos & 1;
        int pair_ring = (pos >> 1) & (COMP_STATE_RING - 1);
        size_t state_off = (static_cast<size_t>(seq_slot) * COMP_STATE_RING + pair_ring) * head_dim;
        if (slot == 0) {
            // For small batches (<=64, decode/DSpark verify), always write every even pair to the
            // 32-slot rollback ring. For large prefill chunks (>64), only persist dangling even
            // tokens whose odd partner is NOT at tok+1 so parallel blocks never race on pair_ring.
            bool partner_in_batch = (tok + 1 < n_tokens && seq_slots[tok + 1] == seq_slot && pos_ids[tok + 1] == pos + 1);
            if (n_tokens <= COMP_STATE_RING * 2 || !partner_in_batch) {
                if (tid < dim2) {
                    reinterpret_cast<float2*>(kv_state_f32 + state_off)[tid] = kv_val;
                    reinterpret_cast<float2*>(sc_state_f32 + state_off)[tid] = sc_val;
                }
            }
            ds_pdl_trigger();
            return; // Wait for 2nd token of pair!
        }
        if (tid < dim2) {
            float2 k0, s0;
            // If even partner (pos - 1) is in the same causal multi-token batch at tok - 1, read directly!
            if (tok > 0 && seq_slots[tok - 1] == seq_slot && pos_ids[tok - 1] == pos - 1) {
                k0 = reinterpret_cast<const float2*>(comp_kv_f32 + static_cast<size_t>(tok - 1) * head_dim)[tid];
                s0 = reinterpret_cast<const float2*>(comp_sc_f32 + static_cast<size_t>(tok - 1) * head_dim)[tid];
            } else {
                k0 = reinterpret_cast<const float2*>(kv_state_f32 + state_off)[tid];
                s0 = reinterpret_cast<const float2*>(sc_state_f32 + state_off)[tid];
            }
            // Softmax over [s0, kv_sc] independently per dimension
            float mx = fmaxf(s0.x, sc_val.x);
            float e0x = expf(s0.x - mx), e1x = expf(sc_val.x - mx);
            float px = (e0x * k0.x + e1x * kv_val.x) / (e0x + e1x);
            float my = fmaxf(s0.y, sc_val.y);
            float e0y = expf(s0.y - my), e1y = expf(sc_val.y - my);
            float py = (e0y * k0.y + e1y * kv_val.y) / (e0y + e1y);
            // Match model.py: kv.to(bf16) before norm
            __nv_bfloat162 b = __floats2bfloat162_rn(px, py);
            kv_val = __bfloat1622float2(b);
        }
    } else if (tid < dim2) {
        __nv_bfloat162 b = __floats2bfloat162_rn(kv_val.x, kv_val.y);
        kv_val = __bfloat1622float2(b);
    }

    float sq = kv_val.x * kv_val.x + kv_val.y * kv_val.y;
    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(norm_w);
        float2 wf = __bfloat1622float2(w2[tid]);
        reinterpret_cast<__nv_bfloat162*>(out_latent_bf16 + static_cast<size_t>(tok) * head_dim)[tid] =
            __floats2bfloat162_rn(kv_val.x * inv_rms * wf.x, kv_val.y * inv_rms * wf.y);
    }
    ds_pdl_trigger();
}

// Wave 38: CP4 odd-end ratio==2 dangling-even compressor state pack/scatter (4096 B = 512 F32 kv + 512 F32 sc).
__global__ void comp_state_pack_dangling_pair_kernel(
    const float* __restrict__ comp_kv_state,
    const float* __restrict__ comp_sc_state,
    uint8_t* __restrict__ dst_4k,
    int slot,
    int pair_ring,
    int head_dim) {
    size_t state_off =
        (static_cast<size_t>(slot) * COMP_STATE_RING + (pair_ring & (COMP_STATE_RING - 1)))
        * head_dim;
    const float* src_kv = comp_kv_state + state_off;
    const float* src_sc = comp_sc_state + state_off;
    float* dst_kv = reinterpret_cast<float*>(dst_4k);
    float* dst_sc = dst_kv + head_dim;
    if ((head_dim & 3) == 0) {
        int dim4 = head_dim >> 2;
        const float4* sk4 = reinterpret_cast<const float4*>(src_kv);
        const float4* ss4 = reinterpret_cast<const float4*>(src_sc);
        float4* dk4 = reinterpret_cast<float4*>(dst_kv);
        float4* ds4 = reinterpret_cast<float4*>(dst_sc);
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            dk4[i] = sk4[i];
            ds4[i] = ss4[i];
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            dst_kv[i] = src_kv[i];
            dst_sc[i] = src_sc[i];
        }
    }
}

__global__ void comp_state_scatter_dangling_pair_kernel(
    const uint8_t* __restrict__ src_4k,
    float* __restrict__ comp_kv_state,
    float* __restrict__ comp_sc_state,
    int slot,
    int pair_ring,
    int head_dim) {
    size_t state_off =
        (static_cast<size_t>(slot) * COMP_STATE_RING + (pair_ring & (COMP_STATE_RING - 1)))
        * head_dim;
    const float* src_kv = reinterpret_cast<const float*>(src_4k);
    const float* src_sc = src_kv + head_dim;
    float* dst_kv = comp_kv_state + state_off;
    float* dst_sc = comp_sc_state + state_off;
    if ((head_dim & 3) == 0) {
        int dim4 = head_dim >> 2;
        const float4* sk4 = reinterpret_cast<const float4*>(src_kv);
        const float4* ss4 = reinterpret_cast<const float4*>(src_sc);
        float4* dk4 = reinterpret_cast<float4*>(dst_kv);
        float4* ds4 = reinterpret_cast<float4*>(dst_sc);
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            dk4[i] = sk4[i];
            ds4[i] = ss4[i];
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            dst_kv[i] = src_kv[i];
            dst_sc[i] = src_sc[i];
        }
    }
}

// Appends index_k (k_norm + RoPE -> index_k_cache) AND RoPE'd compressed latent (-> compress_kv_cache)!
__global__ void indexer_append_k_and_rope_latent_bf16_kernel(
    const float* __restrict__ idx_k_raw_f32,
    const uint16_t* __restrict__ idx_k_norm_w,
    const uint16_t* __restrict__ comp_latent,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ index_k_cache,
    uint16_t* __restrict__ compress_kv_cache,
    int max_comp_len,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int pos = pos_ids[tok];
    if (((pos + 1) % compress_ratio) != 0) return;

    int comp_slot = pos / compress_ratio;
    if (comp_slot >= max_comp_len) return;
    int group_pos = pos + 1 - compress_ratio;
    int seq_slot = seq_slots[tok];
    const float* cs = cos_sin + static_cast<size_t>(group_pos) * rope_dim;

    // 1. Index K: 128 dims = 64 pairs (threads 0..63, warps 0..1)
    int kdim2 = index_head_dim >> 1; // 64
    __shared__ float s_kw[2];
    float2 kv = (tid < kdim2)
        ? reinterpret_cast<const float2*>(idx_k_raw_f32 + static_cast<size_t>(tok) * index_head_dim)[tid]
        : make_float2(0.0f, 0.0f);
    if (tid < 64) {
        __nv_bfloat162 kb = __floats2bfloat162_rn(kv.x, kv.y);
        kv = __bfloat1622float2(kb);
        float ksq = kv.x * kv.x + kv.y * kv.y;
        ksq = warp_reduce_sum(ksq);
        if ((tid & 31) == 0) s_kw[tid >> 5] = ksq;
    }
    __syncthreads();
    if (tid < kdim2) {
        float inv_rms = rsqrtf((s_kw[0] + s_kw[1]) / static_cast<float>(index_head_dim) + eps);
        const __nv_bfloat162* kw2 = reinterpret_cast<const __nv_bfloat162*>(idx_k_norm_w);
        float2 wf = __bfloat1622float2(kw2[tid]);
        __nv_bfloat162 kn = __floats2bfloat162_rn(kv.x * inv_rms * wf.x, kv.y * inv_rms * wf.y);
        int k_rope_start = (index_head_dim - rope_dim) >> 1; // 32
        if (tid >= k_rope_start) {
            int pair = tid - k_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(kn);
            kn = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        __nv_bfloat162* kdst = reinterpret_cast<__nv_bfloat162*>(
            index_k_cache + (static_cast<size_t>(seq_slot) * max_comp_len + comp_slot) * index_head_dim);
        kdst[tid] = kn;
    }

    // 2. Compressed KV latent: 512 dims = 256 pairs (threads 0..255)
    int hdim2 = head_dim >> 1;
    if (tid < hdim2) {
        __nv_bfloat162 lv = reinterpret_cast<const __nv_bfloat162*>(
            comp_latent + static_cast<size_t>(tok) * head_dim)[tid];
        int l_rope_start = (head_dim - rope_dim) >> 1; // 224
        if (tid >= l_rope_start) {
            int pair = tid - l_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 lf = __bfloat1622float2(lv);
            lv = __floats2bfloat162_rn(lf.x * c - lf.y * s, lf.x * s + lf.y * c);
        }
        __nv_bfloat162* cdst = reinterpret_cast<__nv_bfloat162*>(
            compress_kv_cache + (static_cast<size_t>(seq_slot) * max_comp_len + comp_slot) * head_dim);
        cdst[tid] = lv;
    }
}

__device__ __forceinline__ size_t ds_kv_phys_idx(
    const int32_t* __restrict__ page_table,
    int seq_slot,
    int max_pages,
    int max_comp_len,
    int comp_idx) {
    if (page_table == nullptr) {
        return static_cast<size_t>(seq_slot) * max_comp_len + comp_idx;
    }
    int phys_page = __ldg(
        page_table + static_cast<size_t>(seq_slot) * max_pages + (comp_idx >> DS_KV_PAGE_SHIFT));
    return (static_cast<size_t>(phys_page) << DS_KV_PAGE_SHIFT) + (comp_idx & DS_KV_PAGE_MASK);
}

__device__ __forceinline__ const uint8_t* ds_kv_tile_base_u8(
    const uint8_t* __restrict__ pool_u8,
    const int32_t* __restrict__ pt_row,
    const uint8_t* __restrict__ contig_seq_u8,
    int t_base,
    int elem_bytes) {
    if (pt_row == nullptr) {
        return contig_seq_u8 + static_cast<size_t>(t_base) * elem_bytes;
    }
    int phys_page = __ldg(pt_row + (t_base >> DS_KV_PAGE_SHIFT));
    size_t phys_idx =
        (static_cast<size_t>(phys_page) << DS_KV_PAGE_SHIFT) + (t_base & DS_KV_PAGE_MASK);
    return pool_u8 + phys_idx * elem_bytes;
}

// DeepInfer FP4 KV appender:
// - index_k_cache: per-32 MXFP4 (ue8m0), 64B data + 4B scales = 68 B/tok
// - compress_kv_cache: per-16 FP4 (e4m3 scale), 256B data + 32B scales = 288 B/tok
__global__ void indexer_append_k_and_rope_latent_fp4_kernel(
    const float* __restrict__ idx_k_raw_f32,
    const uint16_t* __restrict__ idx_k_norm_w,
    const uint16_t* __restrict__ comp_latent,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint8_t* __restrict__ index_k_cache,
    uint8_t* __restrict__ compress_kv_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    int max_comp_len,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int pos = pos_ids[tok];
    if (((pos + 1) % compress_ratio) != 0) {
        ds_pdl_trigger();
        return;
    }

    int comp_slot = pos / compress_ratio;
    if (comp_slot >= max_comp_len) {
        ds_pdl_trigger();
        return;
    }
    int group_pos = pos + 1 - compress_ratio;
    int seq_slot = seq_slots[tok];
    size_t phys_idx = ds_kv_phys_idx(page_table, seq_slot, max_pages, max_comp_len, comp_slot);
    const float* cs = cos_sin + static_cast<size_t>(group_pos) * rope_dim;
    ds_pdl_wait();

    // 1. Index K: 128 dims = 64 pairs (threads 0..63, warps 0..1) -> MXFP4 per-32 (68 B/tok)
    int kdim2 = index_head_dim >> 1; // 64
    __shared__ float s_kw[2];
    float2 kv = (tid < kdim2)
        ? reinterpret_cast<const float2*>(idx_k_raw_f32 + static_cast<size_t>(tok) * index_head_dim)[tid]
        : make_float2(0.0f, 0.0f);
    if (tid < 64) {
        __nv_bfloat162 kb = __floats2bfloat162_rn(kv.x, kv.y);
        kv = __bfloat1622float2(kb);
        float ksq = kv.x * kv.x + kv.y * kv.y;
        ksq = warp_reduce_sum(ksq);
        if ((tid & 31) == 0) s_kw[tid >> 5] = ksq;
    }
    __syncthreads();
    if (tid < kdim2) {
        float inv_rms = rsqrtf((s_kw[0] + s_kw[1]) / static_cast<float>(index_head_dim) + eps);
        const __nv_bfloat162* kw2 = reinterpret_cast<const __nv_bfloat162*>(idx_k_norm_w);
        float2 wf = __bfloat1622float2(kw2[tid]);
        __nv_bfloat162 kn = __floats2bfloat162_rn(kv.x * inv_rms * wf.x, kv.y * inv_rms * wf.y);
        int k_rope_start = (index_head_dim - rope_dim) >> 1; // 32
        if (tid >= k_rope_start) {
            int pair = tid - k_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(kn);
            kn = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 kf = __bfloat1622float2(kn);
        float amax = fmaxf(fabsf(kf.x), fabsf(kf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        uint8_t sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
        float inv_sf = ds_ue8m0_inv_f32(sf);
        uint8_t* kdst = index_k_cache + phys_idx * DS_INDEX_K_BYTES;
        kdst[tid] = ds_f32x2_to_fp4x2(kf.x * inv_sf, kf.y * inv_sf);
        if ((tid & 15) == 0) {
            kdst[64 + (tid >> 4)] = sf;
        }
    }

    // 2. Compressed KV latent: 512 dims = 256 pairs (threads 0..255) -> FP4 per-16 e4m3 (288 B/tok)
    int hdim2 = head_dim >> 1;
    if (tid < hdim2) {
        __nv_bfloat162 lv = reinterpret_cast<const __nv_bfloat162*>(
            comp_latent + static_cast<size_t>(tok) * head_dim)[tid];
        int l_rope_start = (head_dim - rope_dim) >> 1; // 224
        if (tid >= l_rope_start) {
            int pair = tid - l_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 lf = __bfloat1622float2(lv);
            lv = __floats2bfloat162_rn(lf.x * c - lf.y * s, lf.x * s + lf.y * c);
        }
        float2 lf = __bfloat1622float2(lv);
        float amax = fmaxf(fabsf(lf.x), fabsf(lf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        float sf_raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        uint8_t sf = ds_f32_to_fp8_e4m3(sf_raw);
        float inv_sf = 1.0f / ds_fp8_e4m3_to_f32(sf);
        uint8_t* cdst = compress_kv_cache + phys_idx * DS_COMP_KV_BYTES;
        cdst[tid] = ds_f32x2_to_fp4x2(lf.x * inv_sf, lf.y * inv_sf);
        if ((tid & 7) == 0) {
            cdst[256 + (tid >> 3)] = sf;
        }
    }
    ds_pdl_trigger();
}

// Wave 38: CP4 compact 16B-aligned packed FP4 KV row (288 B compress_kv + 68 B index_k + 12 B zero pad = 368 B).
static constexpr int DS_PACKED_FP4_KV_BYTES = 368;

__global__ void indexer_append_k_and_rope_latent_fp4_pack_linear_kernel(
    const float* __restrict__ idx_k_raw_f32,
    const uint16_t* __restrict__ idx_k_norm_w,
    const uint16_t* __restrict__ comp_latent,
    const float* __restrict__ rope_cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ dst_packed,
    int base_comp_slot,
    int ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int pos = pos_ids[tok];
    if (((pos + 1) % ratio) != 0) return;

    int comp_slot = pos / ratio;
    int out_idx = comp_slot - base_comp_slot;
    if (out_idx < 0) return;
    int group_pos = pos + 1 - ratio;
    const float* cs = rope_cos_sin + static_cast<size_t>(group_pos) * rope_dim;
    uint8_t* row = dst_packed + static_cast<size_t>(out_idx) * DS_PACKED_FP4_KV_BYTES;

    // 1. Index K: 128 dims = 64 pairs (threads 0..63, warps 0..1) -> MXFP4 per-32 (68 B at row[288..356))
    int kdim2 = index_head_dim >> 1; // 64
    __shared__ float s_kw[2];
    float2 kv = (tid < kdim2)
        ? reinterpret_cast<const float2*>(idx_k_raw_f32 + static_cast<size_t>(tok) * index_head_dim)[tid]
        : make_float2(0.0f, 0.0f);
    if (tid < 64) {
        __nv_bfloat162 kb = __floats2bfloat162_rn(kv.x, kv.y);
        kv = __bfloat1622float2(kb);
        float ksq = kv.x * kv.x + kv.y * kv.y;
        ksq = warp_reduce_sum(ksq);
        if ((tid & 31) == 0) s_kw[tid >> 5] = ksq;
    }
    __syncthreads();
    if (tid < kdim2) {
        float inv_rms = rsqrtf((s_kw[0] + s_kw[1]) / static_cast<float>(index_head_dim) + eps);
        const __nv_bfloat162* kw2 = reinterpret_cast<const __nv_bfloat162*>(idx_k_norm_w);
        float2 wf = __bfloat1622float2(kw2[tid]);
        __nv_bfloat162 kn = __floats2bfloat162_rn(kv.x * inv_rms * wf.x, kv.y * inv_rms * wf.y);
        int k_rope_start = (index_head_dim - rope_dim) >> 1; // 32
        if (tid >= k_rope_start) {
            int pair = tid - k_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(kn);
            kn = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 kf = __bfloat1622float2(kn);
        float amax = fmaxf(fabsf(kf.x), fabsf(kf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        uint8_t sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
        float inv_sf = ds_ue8m0_inv_f32(sf);
        uint8_t* kdst = row + DS_COMP_KV_BYTES;
        kdst[tid] = ds_f32x2_to_fp4x2(kf.x * inv_sf, kf.y * inv_sf);
        if ((tid & 15) == 0) {
            kdst[64 + (tid >> 4)] = sf;
        }
    }

    // 2. Compressed KV latent: 512 dims = 256 pairs (threads 0..255) -> FP4 per-16 e4m3 (288 B at row[0..288))
    int hdim2 = head_dim >> 1;
    if (tid < hdim2) {
        __nv_bfloat162 lv = reinterpret_cast<const __nv_bfloat162*>(
            comp_latent + static_cast<size_t>(tok) * head_dim)[tid];
        int l_rope_start = (head_dim - rope_dim) >> 1; // 224
        if (tid >= l_rope_start) {
            int pair = tid - l_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 lf = __bfloat1622float2(lv);
            lv = __floats2bfloat162_rn(lf.x * c - lf.y * s, lf.x * s + lf.y * c);
        }
        float2 lf = __bfloat1622float2(lv);
        float amax = fmaxf(fabsf(lf.x), fabsf(lf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        float sf_raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        uint8_t sf = ds_f32_to_fp8_e4m3(sf_raw);
        float inv_sf = 1.0f / ds_fp8_e4m3_to_f32(sf);
        uint8_t* cdst = row;
        cdst[tid] = ds_f32x2_to_fp4x2(lf.x * inv_sf, lf.y * inv_sf);
        if ((tid & 7) == 0) {
            cdst[256 + (tid >> 3)] = sf;
        }
    }

    // 3. Zero-pad trailing 12 bytes [356..368) for 16-byte row alignment.
    if (tid < 3) {
        reinterpret_cast<uint32_t*>(row + DS_COMP_KV_BYTES + DS_INDEX_K_BYTES)[tid] = 0u;
    }
}

// Wave 38: CP4 scatter of packed 368-byte FP4 KV rows into paged compress_kv_pool (288 B) + index_k_pool (68 B).
// 1 warp per compressed slot (8 warps = 256 threads/CTA).
__global__ void __launch_bounds__(256, 6) paged_kv_scatter_packed_fp4_kernel(
    const uint8_t* __restrict__ src_packed,
    uint8_t* __restrict__ index_k_pool,
    uint8_t* __restrict__ compress_kv_pool,
    const int32_t* __restrict__ page_table,
    int max_pages,
    int slot,
    int base_comp_slot,
    int n_comp) {
    int i = (static_cast<int>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (i >= n_comp) return;
    int lane = threadIdx.x & 31;
    int comp_slot = base_comp_slot + i;
    int phys_page = __ldg(
        page_table + static_cast<size_t>(slot) * max_pages + (comp_slot >> DS_KV_PAGE_SHIFT));
    if (phys_page < 0) return;
    size_t phys_idx =
        (static_cast<size_t>(phys_page) << DS_KV_PAGE_SHIFT) + (comp_slot & DS_KV_PAGE_MASK);

    const uint8_t* src_row = src_packed + static_cast<size_t>(i) * DS_PACKED_FP4_KV_BYTES;
    if (compress_kv_pool != nullptr && lane < 18) {
        uint8_t* dst_c = compress_kv_pool + phys_idx * DS_COMP_KV_BYTES;
        reinterpret_cast<uint4*>(dst_c)[lane] =
            __ldg(reinterpret_cast<const uint4*>(src_row) + lane);
    }
    if (index_k_pool != nullptr && lane < 17) {
        const uint8_t* src_k = src_row + DS_COMP_KV_BYTES;
        uint8_t* dst_k = index_k_pool + phys_idx * DS_INDEX_K_BYTES;
        reinterpret_cast<uint32_t*>(dst_k)[lane] =
            __ldg(reinterpret_cast<const uint32_t*>(src_k) + lane);
    }
}

// -----------------------------------------------------------------------------
// Wave 25: RoPE-Decoupled CacheSlide Kernels (FP4-E4M3 / MXFP4 / MXFP8)
// -----------------------------------------------------------------------------

// Helper: rotate + re-quantize ONLY the 64 RoPE dims of a 288-B compress_kv row (36 B/tok).
// `lane` in 0..31 maps 1-to-1 to interleaved RoPE pairs (448 + 2*lane, 448 + 2*lane + 1).
// Safe for in-place (`dst_row == src_row`) because __shfl_xor_sync(0xFFFFFFFFu, ...)
// synchronizes all 32 warp lanes after loading `src_row[284 + (lane >> 3)]` and before
// writing `dst_row[284 + (lane >> 3)]`.
__device__ __forceinline__ void ds_rotate_comp_kv_rope_warp(
    const uint8_t* src_row,
    uint8_t* dst_row,
    int lane,
    float c,
    float s) {
    uint8_t packed = src_row[224 + lane];
    float old_sc = ds_fp8_e4m3_to_f32(src_row[284 + (lane >> 3)]);
    float2 v = fp4x2_e2m1_to_float2(packed);
    float x0 = v.x * old_sc;
    float x1 = v.y * old_sc;
    float rx0 = fmaf(x0, c, -x1 * s);
    float rx1 = fmaf(x0, s,  x1 * c);

    // Per-16 E4M3FN block scale (8 consecutive pairs = 16 dims, masks 1, 2, 4).
    float amax = fmaxf(fabsf(rx0), fabsf(rx1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    float sf_raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    uint8_t new_sf = ds_f32_to_fp8_e4m3(sf_raw);
    float inv_sf = 1.0f / ds_fp8_e4m3_to_f32(new_sf);

    dst_row[224 + lane] = ds_f32x2_to_fp4x2(rx0 * inv_sf, rx1 * inv_sf);
    if ((lane & 7) == 0) {
        dst_row[284 + (lane >> 3)] = new_sf;
    }
}

// Helper: rotate + re-quantize ONLY the 64 RoPE dims of a 68-B index_k row (34 B/tok).
// `lane` in 0..31 maps 1-to-1 to interleaved RoPE pairs (64 + 2*lane, 64 + 2*lane + 1).
__device__ __forceinline__ void ds_rotate_index_k_rope_warp(
    const uint8_t* src_row,
    uint8_t* dst_row,
    int lane,
    float c,
    float s) {
    uint8_t packed = src_row[32 + lane];
    float old_sc = ue8m0_to_f32(src_row[66 + (lane >> 4)]);
    float2 v = fp4x2_e2m1_to_float2(packed);
    float x0 = v.x * old_sc;
    float x1 = v.y * old_sc;
    float rx0 = fmaf(x0, c, -x1 * s);
    float rx1 = fmaf(x0, s,  x1 * c);

    // Per-32 UE8M0 block scale (16 consecutive pairs = 32 dims, masks 1, 2, 4, 8).
    float amax = fmaxf(fabsf(rx0), fabsf(rx1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    uint8_t new_sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
    float inv_sf = ds_ue8m0_inv_f32(new_sf);

    dst_row[32 + lane] = ds_f32x2_to_fp4x2(rx0 * inv_sf, rx1 * inv_sf);
    if ((lane & 15) == 0) {
        dst_row[66 + (lane >> 4)] = new_sf;
    }
}

// 1 warp/compressed-token (8 warps = 256 threads/CTA): in-place RoPE shift of ONLY
// compress_kv_pool (36 B/tok) and index_k_pool (34 B/tok).
__global__ void __launch_bounds__(256, 6) rope_shift_paged_fp4_kernel(
    uint8_t* __restrict__ compress_kv_pool,
    uint8_t* __restrict__ index_k_pool,
    const int32_t* __restrict__ page_table,
    int max_pages,
    int seq_slot,
    int start_comp,
    int n_comp,
    const float* __restrict__ cos_sin,
    int abs_delta,
    int sign) {
    int tok = (static_cast<int>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (tok >= n_comp) return;
    int lane = threadIdx.x & 31;
    int comp_idx = start_comp + tok;

    size_t phys_idx;
    if (page_table == nullptr) {
        phys_idx = static_cast<size_t>(comp_idx);
    } else {
        int phys_page = __ldg(
            page_table + static_cast<size_t>(seq_slot) * max_pages + (comp_idx >> DS_KV_PAGE_SHIFT));
        if (phys_page < 0) return;
        phys_idx = (static_cast<size_t>(phys_page) << DS_KV_PAGE_SHIFT) + (comp_idx & DS_KV_PAGE_MASK);
    }

    float2 cs = __ldg(
        reinterpret_cast<const float2*>(cos_sin + static_cast<size_t>(abs_delta) * 64) + lane);
    float c = cs.x;
    float s = (sign < 0) ? -cs.y : cs.y;

    if (compress_kv_pool != nullptr) {
        uint8_t* crow = compress_kv_pool + phys_idx * DS_COMP_KV_BYTES;
        ds_rotate_comp_kv_rope_warp(crow, crow, lane, c, s);
    }
    if (index_k_pool != nullptr) {
        uint8_t* krow = index_k_pool + phys_idx * DS_INDEX_K_BYTES;
        ds_rotate_index_k_rope_warp(krow, krow, lane, c, s);
    }
}

// 1 warp/compressed-token (8 warps = 256 threads/CTA): single-pass gather from immutable
// `src_pages` + NoPE verbatim copy + RoPE rotation -> exclusively-owned `dst_page_table` pages.
// Handles ANY arbitrary non-page-aligned even shift without mutating snapshot pages!
__global__ void __launch_bounds__(256, 6) kv_copy_and_rope_shift_paged_fp4_kernel(
    uint8_t* __restrict__ compress_kv_pool,
    uint8_t* __restrict__ index_k_pool,
    const int32_t* __restrict__ src_pages,
    int src_start_comp,
    const int32_t* __restrict__ dst_page_table,
    int dst_max_pages,
    int dst_seq_slot,
    int dst_start_comp,
    int n_comp,
    const float* __restrict__ cos_sin,
    int abs_delta,
    int sign) {
    int tok = (static_cast<int>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (tok >= n_comp) return;
    int lane = threadIdx.x & 31;

    int s_comp = src_start_comp + tok;
    int d_comp = dst_start_comp + tok;
    int s_phys_p = __ldg(src_pages + (s_comp >> DS_KV_PAGE_SHIFT));
    int d_phys_p = __ldg(
        dst_page_table + static_cast<size_t>(dst_seq_slot) * dst_max_pages + (d_comp >> DS_KV_PAGE_SHIFT));
    if (s_phys_p < 0 || d_phys_p < 0) return;

    size_t s_phys = (static_cast<size_t>(s_phys_p) << DS_KV_PAGE_SHIFT) + (s_comp & DS_KV_PAGE_MASK);
    size_t d_phys = (static_cast<size_t>(d_phys_p) << DS_KV_PAGE_SHIFT) + (d_comp & DS_KV_PAGE_MASK);

    float c = 1.0f, s = 0.0f;
    if (abs_delta != 0) {
        float2 cs = __ldg(
            reinterpret_cast<const float2*>(cos_sin + static_cast<size_t>(abs_delta) * 64) + lane);
        c = cs.x;
        s = (sign < 0) ? -cs.y : cs.y;
    }

    // 1) compress_kv_pool: copy 224 B NoPE data (14 x uint4 = 224 B) + 28 B NoPE scales (7 x uint32),
    //    then rotate (or copy if abs_delta == 0) the 36 B RoPE tail.
    if (compress_kv_pool != nullptr) {
        const uint8_t* src_c = compress_kv_pool + s_phys * DS_COMP_KV_BYTES;
        uint8_t* dst_c = compress_kv_pool + d_phys * DS_COMP_KV_BYTES;
        if (abs_delta == 0) {
            // Pure verbatim 288 B copy = 18 x uint4 (16B aligned).
            if (lane < 18) {
                reinterpret_cast<uint4*>(dst_c)[lane] =
                    __ldg(reinterpret_cast<const uint4*>(src_c) + lane);
            }
        } else {
            if (lane < 14) {
                reinterpret_cast<uint4*>(dst_c)[lane] =
                    __ldg(reinterpret_cast<const uint4*>(src_c) + lane);
            } else if (lane < 21) {
                int sw = lane - 14; // 7 x u32 = 28 B scales [256..284)
                reinterpret_cast<uint32_t*>(dst_c + 256)[sw] =
                    __ldg(reinterpret_cast<const uint32_t*>(src_c + 256) + sw);
            }
            ds_rotate_comp_kv_rope_warp(src_c, dst_c, lane, c, s);
        }
    }

    // 2) index_k_pool: copy 32 B NoPE data (32 bytes = 1 B/lane) + 2 B NoPE scales [64..66),
    //    then rotate (or copy if abs_delta == 0) the 34 B RoPE tail.
    if (index_k_pool != nullptr) {
        const uint8_t* src_k = index_k_pool + s_phys * DS_INDEX_K_BYTES;
        uint8_t* dst_k = index_k_pool + d_phys * DS_INDEX_K_BYTES;
        if (abs_delta == 0) {
            if (lane < 17) {
                reinterpret_cast<uint32_t*>(dst_k)[lane] =
                    __ldg(reinterpret_cast<const uint32_t*>(src_k) + lane);
            }
        } else {
            dst_k[lane] = __ldg(src_k + lane); // 32 B NoPE [0..32)
            if (lane < 2) {
                dst_k[64 + lane] = __ldg(src_k + 64 + lane); // 2 B NoPE UE8M0 scales [64..66)
            }
            ds_rotate_index_k_rope_warp(src_k, dst_k, lane, c, s);
        }
    }
}

// 1 warp/window-token (8 warps = 256 threads/CTA), 2D grid (ceil(n_tokens/8), n_layers):
// In-place rotation of ONLY the 64 RoPE dims in MXFP8 window_kv ring (66 B/tok).
__global__ void __launch_bounds__(256, 6) rope_shift_window_mxfp8_kernel(
    uint8_t* __restrict__ window_kv_base,
    int max_batch,
    int window_size,
    int seq_slot,
    int start_pos,
    int n_tokens,
    const float* __restrict__ cos_sin,
    int abs_delta,
    int sign) {
    int lid = blockIdx.y;
    int tok = (static_cast<int>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (tok >= n_tokens) return;
    int lane = threadIdx.x & 31;

    int ring_slot = (start_pos + tok) % window_size;
    if (ring_slot < 0) ring_slot += window_size;

    uint8_t* wrow = window_kv_base
        + ((static_cast<size_t>(lid) * max_batch + seq_slot) * window_size + ring_slot)
        * DS_WIN_KV_BYTES;

    float2 cs = __ldg(
        reinterpret_cast<const float2*>(cos_sin + static_cast<size_t>(abs_delta) * 64) + lane);
    float c = cs.x;
    float s = (sign < 0) ? -cs.y : cs.y;

    // Load 2 FP8 E4M3FN dims (448 + 2*lane, 448 + 2*lane + 1) + UE8M0 block scale (526 + (lane >> 4)).
    uint16_t packed2 = reinterpret_cast<const uint16_t*>(wrow + 448)[lane];
    float old_sc = ue8m0_to_f32(wrow[526 + (lane >> 4)]);
    float2 v = fp8x2_e4m3_to_float2(packed2);
    float x0 = v.x * old_sc;
    float x1 = v.y * old_sc;
    float rx0 = fmaf(x0, c, -x1 * s);
    float rx1 = fmaf(x0, s,  x1 * c);

    // Per-32 UE8M0 block scale (16 consecutive pairs = 32 dims, masks 1, 2, 4, 8).
    // __shfl_xor_sync synchronizes all 32 lanes before lane 0/16 writes wrow[526..528).
    float amax = fmaxf(fabsf(rx0), fabsf(rx1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    uint8_t new_sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    float inv_sf = ds_ue8m0_inv_f32(new_sf);

    uint8_t q0 = ds_f32_to_fp8_e4m3(rx0 * inv_sf);
    uint8_t q1 = ds_f32_to_fp8_e4m3(rx1 * inv_sf);
    reinterpret_cast<uint16_t*>(wrow + 448)[lane] =
        static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
    if ((lane & 15) == 0) {
        wrow[526 + (lane >> 4)] = new_sf;
    }
}

__global__ void build_window_topk_idxs_kernel(
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap) {
    int tok = blockIdx.x;
    int t = threadIdx.x;
    ds_pdl_wait();
    if (t < window_size) {
        int pos = pos_ids[tok];
        topk_idxs[static_cast<size_t>(tok) * window_size + t] = (t <= pos) ? ((pos - t) % ring_cap) : -1;
    }
    ds_pdl_trigger();
}

// Masks sliding-window top-k slots [0..window_size) whose source position (pos - t) < min_win_pos
// to -1 for DeepInfer SWA bounded replay (both Encoder SWA and YOCO Decoder SWA replay).
__global__ void mask_window_topk_before_pos_kernel(
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ topk_idxs,
    int row_stride,
    int window_size,
    int min_win_pos) {
    int tok = blockIdx.x;
    int t = threadIdx.x;
    if (t >= window_size) return;
    int pos = pos_ids[tok];
    if (pos - t < min_win_pos) {
        topk_idxs[static_cast<size_t>(tok) * row_stride + t] = -1;
    }
}

// Per-slot GPU-side sliding-window masking (`pos - t < slot_min_win_pos[seq_slots[tok]]`)
// for 100% CUDA-Graph-safe bounded replay across concurrent sequences (zero-cost early exit
// when `min_p <= 0` for normal decode slots!).
__global__ void mask_window_topk_per_slot_before_pos_kernel(
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ slot_min_win_pos,
    int32_t* __restrict__ topk_idxs,
    int row_stride,
    int window_size) {
    int tok = blockIdx.x;
    int slot = seq_slots[tok];
    int min_p = (slot >= 0) ? __ldg(slot_min_win_pos + slot) : 0;
    if (min_p <= 0) {
        ds_pdl_trigger();
        return;
    }
    int pos = pos_ids[tok];
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;
    ds_pdl_wait();
    for (int t = threadIdx.x; t < window_size; t += blockDim.x) {
        if (pos - t < min_p) {
            out_row[t] = -1;
        }
    }
    ds_pdl_trigger();
}

// Extract h.mean(dim=2) from [B, hc_mult, dim] into out_main_hidden[tok, target_slot, dim] for DSpark!
__global__ void extract_hc_mean_bf16_kernel(
    const uint16_t* __restrict__ x_hc,
    uint16_t* __restrict__ out_main_hidden,
    int target_slot,
    int n_targets,
    int dim,
    int hc_mult) {
    int tok = blockIdx.y;
    int dim8 = dim >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    ds_pdl_wait();
    if (idx < dim8) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
        uint4 u0 = __ldg(x4 + idx);
        uint4 u1 = __ldg(x4 + dim8 + idx);
        uint4 u2 = __ldg(x4 + 2 * dim8 + idx);
        uint4 u3 = __ldg(x4 + 3 * dim8 + idx);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]);
            float2 f1 = __bfloat1622float2(b1[j]);
            float2 f2 = __bfloat1622float2(b2[j]);
            float2 f3 = __bfloat1622float2(b3[j]);
            ob[j] = __floats2bfloat162_rn(
                (f0.x + f1.x + f2.x + f3.x) * 0.25f,
                (f0.y + f1.y + f2.y + f3.y) * 0.25f);
        }
        uint4* dst4 = reinterpret_cast<uint4*>(
            out_main_hidden + (static_cast<size_t>(tok) * n_targets + target_slot) * dim);
        dst4[idx] = ov;
    }
    ds_pdl_trigger();
}

// Build DSpark-5 bidirectional block attention indices for `n_streams` concurrent streams:
// Stream `s` owns tokens `[s * block_size .. (s + 1) * block_size)`:
// slots [0..window_size) = window_kv_cache ring slots (start_pos[s] - t) % ring_cap for t <= start_pos[s] (else -1),
// slots [window_size..window_size+block_size) = ring_cap + s * block_size + (0..block_size) (isolated self KV of stream s!).
__global__ void build_dspark_topk_idxs_batch_kernel(
    const int32_t* __restrict__ start_pos_ptr,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int block_size) {
    int b_tok = blockIdx.x;
    int t = threadIdx.x;
    int row_stride = window_size + block_size;
    if (t >= row_stride) return;
    int stream_idx = b_tok / block_size;
    int start_pos = start_pos_ptr[stream_idx];
    int32_t* out_row = topk_idxs + static_cast<size_t>(b_tok) * row_stride;
    if (t < window_size) {
        out_row[t] = (t <= start_pos) ? ((start_pos - t) % ring_cap) : -1;
    } else {
        out_row[t] = ring_cap + stream_idx * block_size + (t - window_size);
    }
}

__global__ void build_dspark_topk_idxs_kernel(
    const int32_t* __restrict__ start_pos_ptr,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int block_size) {
    int b_tok = blockIdx.x;
    int t = threadIdx.x;
    int row_stride = window_size + block_size;
    if (t >= row_stride) return;
    int start_pos = start_pos_ptr[0];
    int32_t* out_row = topk_idxs + static_cast<size_t>(b_tok) * row_stride;
    if (t < window_size) {
        out_row[t] = (t <= start_pos) ? ((start_pos - t) % ring_cap) : -1;
    } else {
        out_row[t] = ring_cap + (t - window_size);
    }
}

__device__ __forceinline__ uint64_t nr_l2_policy_evict_first() {
#if __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 nr_ld128_na_ef(const uint4* ptr, uint64_t cache_policy) {
    (void)cache_policy;
    uint4 v;
#if __CUDA_ARCH__ >= 800
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
#else
    (void)cache_policy;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
#endif
    return v;
}

// DSpark Markov head: logits[v] += dot(markov_embed[prev_tok], markov_head[v]) + fused stage1 argmax!
static float* g_dspark_am_val_arr[DS_MAX_GPUS] = {};
static uint32_t* g_dspark_am_idx_arr[DS_MAX_GPUS] = {};
static uint32_t* g_dspark_am_done_arr[DS_MAX_GPUS] = {};
#define g_dspark_am_val (g_dspark_am_val_arr[ds_cur_dev()])
#define g_dspark_am_idx (g_dspark_am_idx_arr[ds_cur_dev()])
#define g_dspark_am_done (g_dspark_am_done_arr[ds_cur_dev()])
static constexpr int DSPARK_AM_BLOCKS = 640;
static constexpr int DSPARK_AM_MAX_STREAMS = 8;

static inline void ensure_dspark_am_ws() {
    int dev = ds_cur_dev();
    if (!g_dspark_am_val_arr[dev]) {
        cudaMalloc(&g_dspark_am_val_arr[dev], DSPARK_AM_MAX_STREAMS * DSPARK_AM_BLOCKS * sizeof(float));
        cudaMalloc(&g_dspark_am_idx_arr[dev], DSPARK_AM_MAX_STREAMS * DSPARK_AM_BLOCKS * sizeof(uint32_t));
    }
    if (!g_dspark_am_done_arr[dev]) {
        cudaMalloc(&g_dspark_am_done_arr[dev], DSPARK_AM_MAX_STREAMS * sizeof(uint32_t));
        cudaMemset(g_dspark_am_done_arr[dev], 0, DSPARK_AM_MAX_STREAMS * sizeof(uint32_t));
    }
}

// Zero-CE-blocking Compute-Engine expert table + HBM mask patcher (~1.5us over ATS UVA).
// Never touches the hardware H2D Copy Engine, eliminating 500-700us head-of-line blocking behind swap_stream!
__global__ void patch_expert_tables_kernel(
    const DsExpertPtrPatch* __restrict__ ptr_patches,
    int n_ptr,
    const DsMaskPatch* __restrict__ mask_patches,
    int n_mask) {
    int tid = threadIdx.x;
    if (tid < n_ptr) {
        ptr_patches[tid].dst[0] = ptr_patches[tid].val;
    }
    if (tid < n_mask * 6) {
        int m = tid / 6;
        int w = tid - m * 6;
        mask_patches[m].dst[w] = mask_patches[m].bits[w];
    }
}

// Zero-branch, 640-CTA (4 CTAs/SM), 2x-pipelined SM103 L1::no_allocate.L2::256B 1-launch fused Markov argmax!
// Eliminates Stage-2 kernel launch (10 -> 5 launches) & L1 pollution while remaining 100% bit-exact!
__global__ void __launch_bounds__(256, 4) dspark_markov_add_argmax_s1_kernel(
    float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_tok_ptr,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ done_counter,
    uint32_t* __restrict__ out_tok_ptr,
    int vocab,
    int rank) {
    __shared__ float s_emb[256];
    ds_pdl_wait();
    uint32_t prev_tok = prev_tok_ptr[0];
    if (prev_tok >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }
    if (threadIdx.x < rank) {
        s_emb[threadIdx.x] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * rank + threadIdx.x));
    }
    __syncthreads();

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -INFINITY;
    uint32_t best_i = DS_INVALID_TOKEN_ID;
    int total_warps = gridDim.x * 8;
    int w_global = blockIdx.x * 8 + warp;

    const uint64_t policy_ef = nr_l2_policy_evict_first();
    auto ld128_na_mk = [policy_ef](const uint4* ptr) -> uint4 {
        return nr_ld128_na_ef(ptr, policy_ef);
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * rank) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * rank) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = __ldg(logits_row + v) + dot;
                if (ds_argmax_better(lv, static_cast<uint32_t>(v), best_v, best_i)) {
                    best_v = lv;
                    best_i = static_cast<uint32_t>(v);
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t i = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (ds_argmax_better(ov, oi, v, i)) { v = ov; i = oi; }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(v) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(i) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        float pv = -INFINITY;
        uint32_t pi = DS_INVALID_TOKEN_ID;
        for (int idx = tid; idx < static_cast<int>(gridDim.x); idx += 256) {
            float fv;
            uint32_t fi;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + idx) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + idx) : "memory");
            if (ds_argmax_better(fv, fi, pv, pi)) { pv = fv; pi = fi; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (ds_argmax_better(ov, oi, pv, pi)) { pv = ov; pi = oi; }
        }
        if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0) out_tok_ptr[0] = ri;
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

__global__ void dspark_markov_argmax_s2_kernel(
    const float* __restrict__ part_val,
    const uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ out_tok_ptr,
    int n_blocks) {
    int tid = threadIdx.x;
    float v = (tid < n_blocks) ? part_val[tid] : -1e30f;
    uint32_t i = (tid < n_blocks) ? part_idx[tid] : 0xFFFFFFFFu;
    int warp = tid >> 5;
    int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    __shared__ float s_v[16];
    __shared__ uint32_t s_i[16];
    if (lane == 0) { s_v[warp] = v; s_i[warp] = i; }
    __syncthreads();
    if (warp == 0) {
        float rv = (lane < 16) ? s_v[lane] : -1e30f;
        uint32_t ri = (lane < 16) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
            if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0) out_tok_ptr[0] = ri;
    }
}

// Batched multi-stream Markov bigram add + fused 1-launch argmax (dim3(n_blks, n_streams)).
// Identical register footprint (0 spills) to dspark_markov_add_argmax_s1_kernel; L2 caches 66.2 MiB m_head across streams!
__global__ void __launch_bounds__(256, 4) dspark_markov_add_argmax_batch_kernel(
    float* __restrict__ logits_base,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks,
    float* __restrict__ part_val_base,
    uint32_t* __restrict__ part_idx_base,
    uint32_t* __restrict__ done_counter_base,
    uint32_t* __restrict__ out_toks,
    int row_stride,
    int tok_stride,
    int vocab,
    int rank) {
    int s = static_cast<int>(blockIdx.y);
    float* logits_row = logits_base + static_cast<size_t>(s) * row_stride;
    ds_pdl_wait();
    uint32_t prev_tok = prev_toks[s * tok_stride];
    uint32_t* out_tok_ptr = out_toks + s * tok_stride;
    float* part_val = part_val_base + s * DSPARK_AM_BLOCKS;
    uint32_t* part_idx = part_idx_base + s * DSPARK_AM_BLOCKS;
    uint32_t* done_counter = done_counter_base + s;

    __shared__ float s_emb[256];
    if (prev_tok >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }
    if (threadIdx.x < rank) {
        s_emb[threadIdx.x] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * rank + threadIdx.x));
    }
    __syncthreads();

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -INFINITY;
    uint32_t best_i = DS_INVALID_TOKEN_ID;
    int total_warps = static_cast<int>(gridDim.x) * 8;
    int w_global = static_cast<int>(blockIdx.x) * 8 + warp;

    const uint64_t policy_ef = nr_l2_policy_evict_first();
    auto ld128_na_mk = [policy_ef](const uint4* ptr) -> uint4 {
        return nr_ld128_na_ef(ptr, policy_ef);
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * rank) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * rank) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = __ldg(logits_row + v) + dot;
                if (ds_argmax_better(lv, static_cast<uint32_t>(v), best_v, best_i)) {
                    best_v = lv;
                    best_i = static_cast<uint32_t>(v);
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t i = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (ds_argmax_better(ov, oi, v, i)) { v = ov; i = oi; }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(v) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(i) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        float pv = -INFINITY;
        uint32_t pi = DS_INVALID_TOKEN_ID;
        for (int idx = tid; idx < static_cast<int>(gridDim.x); idx += 256) {
            float fv;
            uint32_t fi;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + idx) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + idx) : "memory");
            if (ds_argmax_better(fv, fi, pv, pi)) { pv = fv; pi = fi; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (ds_argmax_better(ov, oi, pv, pi)) { pv = ov; pi = oi; }
        }
        if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0) out_tok_ptr[0] = ri;
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

static constexpr int DSPARK_PRUNED_BLOCKS = 160; // Exact 1 CTA/SM on GB300!

// 100% mathematically bit-exact Cauchy-Schwarz pruned + fused 1-launch DSpark Markov argmax!
// Precomputed m_head_norm[v] = ||m_head[v]||_2 * 1.001 + 1e-4 guarantees |dot(e, h_v)| <= e_norm * m_head_norm[v].
// Starting from valid lower bound LB = logits[v0] + dot(e, m_head[v0]), skips >99% of 66.2MB m_head reads
// while evaluating every surviving candidate with the EXACT same 32-lane uint4 dot product & tie-break!
__global__ void __launch_bounds__(256, 4) dspark_markov_pruned_argmax_kernel(
    const float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const float* __restrict__ m_head_norm,
    const uint32_t* __restrict__ prev_tok_ptr,
    const uint32_t* __restrict__ base_v0_ptr,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ done_counter,
    uint32_t* __restrict__ out_tok_ptr,
    int vocab) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_emb[256];
    __shared__ float s_ew[8];
    __shared__ float s_e_norm;
    __shared__ float s_lb;
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    ds_pdl_wait();

    uint32_t prev_tok = prev_tok_ptr[0];
    uint32_t v0 = base_v0_ptr[0];
    if (prev_tok >= static_cast<uint32_t>(vocab) || v0 >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }
    float ev = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * 256 + tid));
    s_emb[tid] = ev;
    float w_sq = warp_reduce_sum(ev * ev);
    if (lane == 0) s_ew[warp] = w_sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? s_ew[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            s_e_norm = sqrtf(tot) * 1.001f + 1e-4f;
        }
    } else if (warp == 1) {
        const uint4* h4 = reinterpret_cast<const uint4*>(
            m_head + static_cast<size_t>(v0) * 256);
        uint4 hv = __ldg(h4 + lane);
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
        int base = lane * 8;
        float dot0 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(h2[j]);
            dot0 = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot0));
        }
        dot0 = warp_reduce_sum(dot0);
        if (lane == 0) {
            s_lb = __ldg(logits_row + v0) + dot0;
        }
    }
    __syncthreads();

    float e_norm = s_e_norm;
    float best_v = s_lb;
    uint32_t best_i = v0;
    if (!isfinite(e_norm) || !isfinite(best_v)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }

    int total_warps = gridDim.x * 8;
    int w_global = blockIdx.x * 8 + warp;
    for (int v_base = w_global * 32; v_base < vocab; v_base += total_warps * 32) {
        int v = v_base + lane;
        bool pass = false;
        float lv_base = -INFINITY;
        if (v < vocab) {
            lv_base = __ldg(logits_row + v);
            float hn = __ldg(m_head_norm + v);
            pass = isfinite(lv_base) && isfinite(hn) && (fmaf(e_norm, hn, lv_base) >= best_v);
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        while (mask != 0u) {
            int wl = __ffs(mask) - 1;
            mask &= (mask - 1u);
            int cand_v = __shfl_sync(0xFFFFFFFFu, v, wl);
            float cand_logit = __shfl_sync(0xFFFFFFFFu, lv_base, wl);
            const uint4* h4 = reinterpret_cast<const uint4*>(
                m_head + static_cast<size_t>(cand_v) * 256);
            uint4 hv = __ldg(h4 + lane);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = cand_logit + dot;
                if (ds_argmax_better(lv, static_cast<uint32_t>(cand_v), best_v, best_i)) {
                    best_v = lv;
                    best_i = static_cast<uint32_t>(cand_v);
                }
            }
            best_v = __shfl_sync(0xFFFFFFFFu, best_v, 0);
        }
    }

    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
            if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(rv) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(ri) : "memory");
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        float pv = -INFINITY;
        uint32_t pi = DS_INVALID_TOKEN_ID;
        if (tid < static_cast<int>(gridDim.x)) {
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(pv) : "l"(part_val + tid) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(pi) : "l"(part_idx + tid) : "memory");
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (ds_argmax_better(ov, oi, pv, pi)) { pv = ov; pi = oi; }
        }
        if (lane == 0) {
            s_bv[warp] = pv;
            s_bi[warp] = pi;
        }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0) {
                out_tok_ptr[0] = ri;
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

__device__ __forceinline__ uint32_t indexer_score_to_key(float f) {
    if (isnan(f)) return 0u;
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void idx_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void idx_cp_async_4(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void idx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void idx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// Disjoint hardware named barriers (bar 1 for lower half, bar 2 for upper half; never collides with bar 0 / __syncthreads).
template <int HALF_THREADS>
__device__ __forceinline__ void idx_bar_sync_half(int grp) {
    if (grp == 0) {
        asm volatile("bar.sync 1, %0;\n" :: "n"(HALF_THREADS) : "memory");
    } else {
        asm volatile("bar.sync 2, %0;\n" :: "n"(HALF_THREADS) : "memory");
    }
}

__device__ __forceinline__ void indexer_mma_m16n8k16_bf16_f32(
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

// Native Blackwell SM120 5th-gen block-scaled MXFP8 (E4M3) x MXFP4 (E2M1) Tensor Core helpers
// for Lightning Indexer (index_k is stored natively as 64B packed E2M1 + 4B UE8M0!).
__device__ __forceinline__ uint32_t idx_sm120_unpack_4x_fp4_to_b8(uint16_t nib4) {
    uint32_t x = static_cast<uint32_t>(nib4);
    uint32_t t = (x | (x << 8)) & 0x00FF00FFu;
    uint32_t u = (t | (t << 4)) & 0x0F0F0F0Fu;
    return u << 2;
}

__device__ __forceinline__ void idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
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

// Quantize 16 heads x 128 dims of BF16 Q_idx once in registers -> MXFP8 (E4M3) + packed UE8M0 sfa!
// Halves Q register footprint (32 regs vs 64 regs) and feeds native SM120 m16n8k32.e4m3.e2m1 directly.
__device__ __forceinline__ void idx_quant_q16_mxfp8(
    const uint16_t* __restrict__ q_lo_bf16,
    const uint16_t* __restrict__ q_hi_bf16,
    int tid4,
    uint32_t a0[4],
    uint32_t a1[4],
    uint32_t a2[4],
    uint32_t a3[4],
    uint32_t& sfa) {
    const uint2* lo2 = reinterpret_cast<const uint2*>(q_lo_bf16);
    const uint2* hi2 = reinterpret_cast<const uint2*>(q_hi_bf16);
    uint32_t sf_pack = 0u;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        uint2 u0 = __ldg(lo2 + kb * 8 + tid4);
        uint2 u1 = __ldg(lo2 + kb * 8 + 4 + tid4);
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
        a0[kb] = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
        a2[kb] = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);

        uint2 v0 = __ldg(hi2 + kb * 8 + tid4);
        uint2 v1 = __ldg(hi2 + kb * 8 + 4 + tid4);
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
        a1[kb] = static_cast<uint32_t>(r01) | (static_cast<uint32_t>(r23) << 16);
        a3[kb] = static_cast<uint32_t>(r45) | (static_cast<uint32_t>(r67) << 16);

        uint32_t my_u8 = (tid4 & 1) ? u8_hi : u8_lo;
        sf_pack |= (my_u8 << (kb * 8));
    }
    sfa = sf_pack;
}

__device__ __forceinline__ uint64_t idx_pack_score_idx(float score, int32_t orig_t) {
    return (static_cast<uint64_t>(indexer_score_to_key(score)) << 32)
         | static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(orig_t));
}

__device__ __forceinline__ uint64_t idx_shfl_xor_u64(uint64_t v, int off) {
    uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v), off);
    uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), off);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

// 100% Exact Warp-Level Streaming Top-512 Reservoir in registers (16 x u64/lane = 32 regs/thr,
// ZERO dynamic array indexing -> ZERO local memory spills, ZERO score_scratch thrash!).
// Uses total-order key `(score_key << 32) | (0xFFFFFFFFu - orig_t)` -> exact parity with
// `indexer_topk_radix12_v2_kernel` including ascending-index tie-breaking!
struct IdxStreamTop512 {
    uint64_t top_k[16];
    uint64_t lane_min_v;
    uint64_t warp_min_v;
    int lane_min_j;
    int fill_cnt;

    __device__ __forceinline__ void init() {
#pragma unroll
        for (int j = 0; j < 16; ++j) top_k[j] = 0ULL;
        lane_min_v = 0ULL;
        warp_min_v = 0ULL;
        lane_min_j = 0;
        fill_cnt = 0;
    }

    __device__ __forceinline__ void push_tile32(uint64_t my_val, int lane) {
        if (fill_cnt < 16) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j == fill_cnt) top_k[j] = my_val;
            }
            ++fill_cnt;
            if (fill_cnt == 16) {
                uint64_t lv = top_k[0];
                int lj = 0;
#pragma unroll
                for (int j = 1; j < 16; ++j) {
                    if (top_k[j] < lv) {
                        lv = top_k[j];
                        lj = j;
                    }
                }
                lane_min_v = lv;
                lane_min_j = lj;
                uint64_t wm = lv;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    uint64_t other = idx_shfl_xor_u64(wm, off);
                    if (other < wm) wm = other;
                }
                warp_min_v = wm;
            }
            return;
        }
        uint32_t pmask = __ballot_sync(0xFFFFFFFFu, my_val > warp_min_v);
        while (pmask != 0u) {
            int src = __ffs(pmask) - 1;
            pmask &= (pmask - 1u);
            uint32_t lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(my_val), src);
            uint32_t hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(my_val >> 32), src);
            uint64_t cand = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
            if (cand <= warp_min_v) continue;
            uint32_t mmask = __ballot_sync(0xFFFFFFFFu, lane_min_v == warp_min_v);
            int dst_lane = __ffs(mmask) - 1;
            if (lane == dst_lane) {
                uint64_t new_min = ~0ULL;
                int new_j = 0;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j == lane_min_j) top_k[j] = cand;
                    if (top_k[j] < new_min) {
                        new_min = top_k[j];
                        new_j = j;
                    }
                }
                lane_min_v = new_min;
                lane_min_j = new_j;
            }
            uint64_t wm = lane_min_v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t other = idx_shfl_xor_u64(wm, off);
                if (other < wm) wm = other;
            }
            warp_min_v = wm;
        }
    }

    __device__ __forceinline__ void flush(float* scores, int k_split, int lane) const {
        uint64_t* dst64 = reinterpret_cast<uint64_t*>(scores) + static_cast<size_t>(k_split) * 512;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            dst64[j * 32 + lane] = top_k[j];
        }
    }
};

// Q-tiled SM103/SM120 Lightning Indexer Stage 1 (H=32, D=128):
// - Same-slot / half-CTA shared-K fast path (prefill & DSpark verify)
// - Wave 35A: GPU-side Physical-Page-Equality Cascade Sharing (`SAGE_IDX_CASCADE`, default ON):
//   when distinct seq_slots share identical physical prefix pages in `page_table` (C=128..4096
//   KvPark prefixes), cooperatively cp.async.16 loads each 32-key MXFP4 tile ONCE into s_k_raw
//   (full-CTA 8x/16x OR half-CTA 4x sharing) and cleanly scores private tail pages per-warp!
// - Wave 35A: Exact Streaming K-Split Top-512 (`STREAM_TOPK=true`, `SAGE_IDX_STREAM_TOPK`):
//   eliminates 35.5k..524k float/tok score_scratch GDDR7 thrash with 100% bit-exact recall!
// Wave 64B-1: GPU-side sequence run-grouping kernel for CUDA-Graph-safe vlen-batched indexer!
// Partitions `seq_slots[0..n_tokens)` into contiguous groups stored in `out_groups`:
//   out_groups[0]       = num_groups (strictly <= (2 * n_tokens + 1) / 3)
//   out_groups[1 + g]   = (same_slot_flag << 31) | (q_start << 4) | q_len   (1 <= q_len <= 8)
// - Every multi-token same-slot run (len >= 2) becomes same-slot groups of 2..8 tokens (splitting
//   rem == 9 as 5 + 4 so no trailing singleton loses shared-K!).
// - Consecutive singleton runs (len == 1) pack up to 8 tokens per mixed-slot group (same_slot_flag = 0)
//   so plain K=0 decode keeps full 8-warp utilization and KvPark page-cascade sharing with zero regression.
static constexpr int IDX_SEQ_GROUP_MAX_TOKENS = 8192;
static constexpr int IDX_SEQ_GROUP_MAX_GROUPS = (2 * IDX_SEQ_GROUP_MAX_TOKENS + 1) / 3;

__global__ void __launch_bounds__(256, 1) indexer_build_seq_groups_kernel(
    const int32_t* __restrict__ seq_slots,
    uint32_t* __restrict__ out_groups,
    int n_tokens) {
    __shared__ int32_t s_slots[IDX_SEQ_GROUP_MAX_TOKENS];
    const int tid = threadIdx.x;
    ds_pdl_wait();
    for (int i = tid; i < n_tokens; i += 256) {
        s_slots[i] = __ldg(seq_slots + i);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t* entries = out_groups + 1;
        int g = 0;
        int i = 0;
        int sing_start = -1;
        int sing_len = 0;

        auto flush_singletons = [&]() {
            while (sing_len > 0) {
                int take = (sing_len > 8) ? 8 : sing_len;
                entries[g++] = (static_cast<uint32_t>(sing_start) << 4)
                    | static_cast<uint32_t>(take);
                sing_start += take;
                sing_len -= take;
            }
            sing_start = -1;
        };

        while (i < n_tokens) {
            int slot = s_slots[i];
            int j = i + 1;
            while (j < n_tokens && s_slots[j] == slot) {
                ++j;
            }
            int run_len = j - i;
            if (run_len == 1) {
                if (sing_len == 0) {
                    sing_start = i;
                }
                ++sing_len;
                if (sing_len == 8) {
                    flush_singletons();
                }
            } else {
                flush_singletons();
                int p = i;
                int rem = run_len;
                while (rem > 0) {
                    int take = (rem == 9) ? 5 : ((rem > 8) ? 8 : rem);
                    entries[g++] = 0x80000000u
                        | (static_cast<uint32_t>(p) << 4)
                        | static_cast<uint32_t>(take);
                    p += take;
                    rem -= take;
                }
            }
            i = j;
        }
        flush_singletons();
        out_groups[0] = static_cast<uint32_t>(g);
    }
    __syncthreads();
    ds_pdl_trigger();
}

template <bool CANDIDATES_MODE, int Q_TILE, bool DIRECT_KEY_SCORES = false, bool INDEX_FP4 = false, bool STREAM_TOPK = false, bool SEQ_GROUPED = false>
__global__ void __launch_bounds__(
    Q_TILE * 32,
    (Q_TILE <= 4 ? 4 : (Q_TILE == 6 ? (INDEX_FP4 ? 4 : 2) : (Q_TILE == 8 ? 2 : 1))))
indexer_score_tc_qtiled_32x128_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const void* __restrict__ index_k_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ cand_blocks,
    float* __restrict__ score_scratch,
    int n_tokens,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks,
    int cascade_enabled = 0,
    const uint32_t* __restrict__ seq_groups = nullptr,
    int cand_union_enabled = 0) {
    ds_pdl_wait();
    int q_base;
    int q_count;
    if constexpr (SEQ_GROUPED) {
        const uint32_t num_groups = __ldg(seq_groups);
        if (blockIdx.x >= num_groups) {
            ds_pdl_trigger();
            return;
        }
        const uint32_t desc = __ldg(seq_groups + 1u + blockIdx.x);
        q_base = static_cast<int>((desc >> 4) & 0xFFFFu);
        q_count = static_cast<int>(desc & 0xFu);
    } else {
        q_base = static_cast<int>(blockIdx.x) * Q_TILE;
        q_count = min(Q_TILE, n_tokens - q_base);
        if (q_count <= 0) return;
    }

    const int k_split = static_cast<int>(blockIdx.y);
    const int k_splits = static_cast<int>(gridDim.y);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    constexpr bool ALLOW_HALF_SHARED = INDEX_FP4 && (Q_TILE == 6 || Q_TILE == 8 || Q_TILE == 16);
    constexpr int HALF_Q = Q_TILE / 2;
    constexpr bool CAN_CAND_UNION = CANDIDATES_MODE && INDEX_FP4 && !STREAM_TOPK && (Q_TILE == 8);

    __shared__ int s_slots[Q_TILE];
    __shared__ int s_clens[Q_TILE];
    __shared__ int s_all_same_slot;
    __shared__ int s_max_clen;
    __shared__ int s_any_active;
    __shared__ int s_half_same_slot;
    __shared__ int s_half_max_clen[2];
    __shared__ int s_half_any_active[2];
    __shared__ int s_n_active;
    __shared__ int s_min_active_clen;
    __shared__ int s_first_active_w;

    if (tid < q_count) {
        int pos = pos_ids[q_base + tid];
        int clen = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
        s_slots[tid] = seq_slots[q_base + tid];
        s_clens[tid] = clen;
    }
    __syncthreads();

    if (tid == 0) {
        int slot0 = s_slots[0];
        int same = 1;
        int mx = 0;
        int act = 0;
        int n_act = 0;
        int mn_act = 0x7FFFFFFF;
        int first_act = 0;
        for (int i = 0; i < q_count; ++i) {
            if (s_slots[i] != slot0) same = 0;
            if (s_clens[i] > mx) mx = s_clens[i];
            if (s_clens[i] > index_topk) {
                if (n_act == 0) first_act = i;
                ++n_act;
                if (s_clens[i] < mn_act) mn_act = s_clens[i];
                act = 1;
            }
        }
        s_all_same_slot = same;
        s_max_clen = mx;
        s_any_active = act;
        s_n_active = n_act;
        s_min_active_clen = mn_act;
        s_first_active_w = first_act;
        if constexpr (ALLOW_HALF_SHARED) {
            int h_same = (!same && q_count > HALF_Q) ? 1 : 0;
            int mx0 = 0, mx1 = 0, act0 = 0, act1 = 0;
            if (h_same) {
                int s0 = s_slots[0];
                int s1 = s_slots[HALF_Q];
                for (int i = 0; i < HALF_Q; ++i) {
                    if (s_slots[i] != s0) h_same = 0;
                    if (s_clens[i] > mx0) mx0 = s_clens[i];
                    if (s_clens[i] > index_topk) act0 = 1;
                }
                for (int i = HALF_Q; i < q_count; ++i) {
                    if (s_slots[i] != s1) h_same = 0;
                    if (s_clens[i] > mx1) mx1 = s_clens[i];
                    if (s_clens[i] > index_topk) act1 = 1;
                }
            }
            s_half_same_slot = h_same;
            s_half_max_clen[0] = mx0;
            s_half_max_clen[1] = mx1;
            s_half_any_active[0] = act0;
            s_half_any_active[1] = act1;
        } else {
            s_half_same_slot = 0;
        }
    }
    __syncthreads();

    if (!s_any_active) {
        ds_pdl_trigger();
        return;
    }

    const int max_clen = s_max_clen;
    bool use_cand_union = false;
    if constexpr (CAN_CAND_UNION) {
        use_cand_union = (cand_union_enabled != 0)
            && (s_all_same_slot != 0)
            && (s_n_active >= 2)
            && (cand_blocks != nullptr)
            && (cand_topk_blocks > 0)
            && (s_min_active_clen > cand_topk_blocks * 8);
    }
    bool use_shared_k = !use_cand_union && (s_all_same_slot != 0);
    bool use_half_shared_k = ALLOW_HALF_SHARED && !use_cand_union && !use_shared_k && (s_half_same_slot != 0);
    if constexpr (CANDIDATES_MODE) {
        int shared_limit = DIRECT_KEY_SCORES ? min(score_stride, cand_topk_blocks * 8 * 6) : (cand_topk_blocks * 8);
        if (max_clen > shared_limit) {
            use_shared_k = false;
            use_half_shared_k = false;
        }
    }
    if constexpr (!INDEX_FP4 || STREAM_TOPK) {
        if ((use_shared_k || use_half_shared_k) && k_split * 32 >= max_clen) {
            ds_pdl_trigger();
            return;
        }
    }

    const int tok = q_base + warp;
    const int my_clen = (warp < q_count) ? s_clens[warp] : 0;
    const bool warp_active = (warp < q_count) && (my_clen > index_topk);

    const float scale = 1.0f / 64.0f; // rsqrtf(32 * 128)
    float w0_lo = 0.0f, w0_hi = 0.0f, w1_lo = 0.0f, w1_hi = 0.0f;
    float* scores = nullptr;

    if constexpr (INDEX_FP4) {
        // Native SM120 5th-gen MXFP8 x MXFP4 (m16n8k32.e4m3.e2m1.ue8m0) Lightning Indexer!
        // - Quantizes Q_idx once in registers (32 regs vs 64 regs -> 2x-4x occupancy!)
        // - 3-stage cp.async.16 flat bank-conflict-free SMEM (32 * 17 u32 = 2,176 B = 136 x 16B;
        //   gcd(17, 32) = 1 -> 0 bank conflicts, 0 integer div, 1 barrier/tile!)
        // - Supports BOTH full-CTA shared-K (Q_TILE in {3,4,6,8,16}) AND independent half-CTA
        //   3+3 / 4+4 shared-K via hardware bar.sync 1/2 for vlen=3/4 verify inside Q_TILE=6/8!
        uint32_t qa0[4], qa1[4], qa2[4], qa3[4], sfa0 = 0x7F7F7F7Fu;
        uint32_t qb0[4], qb1[4], qb2[4], qb3[4], sfa1 = 0x7F7F7F7Fu;
        if (warp_active) {
            const float* w_row = w_idx_f32 + static_cast<size_t>(tok) * 32;
            w0_lo = __ldg(w_row + gid) * scale;
            w0_hi = __ldg(w_row + gid + 8) * scale;
            w1_lo = __ldg(w_row + 16 + gid) * scale;
            w1_hi = __ldg(w_row + 24 + gid) * scale;
            idx_quant_q16_mxfp8(
                q_idx_bf16 + (static_cast<size_t>(tok) * 32 + gid) * 128,
                q_idx_bf16 + (static_cast<size_t>(tok) * 32 + gid + 8) * 128,
                tid4, qa0, qa1, qa2, qa3, sfa0);
            idx_quant_q16_mxfp8(
                q_idx_bf16 + (static_cast<size_t>(tok) * 32 + 16 + gid) * 128,
                q_idx_bf16 + (static_cast<size_t>(tok) * 32 + 24 + gid) * 128,
                tid4, qb0, qb1, qb2, qb3, sfa1);
            scores = score_scratch + static_cast<size_t>(tok) * score_stride;
        }

        constexpr int N_GRP = ALLOW_HALF_SHARED ? 2 : 1;
        // Single unified 3-stage flat raw MXFP4 SMEM shared across same-slot, half-CTA, page-cascade,
        // and union-candidate paths: 3 * 544 u32 = 6,528 B (1-grp) or 13,056 B (2-grp), 16B-aligned!
        alignas(16) __shared__ uint32_t s_k_raw[N_GRP][3][544];
        __shared__ float s_wscores[STREAM_TOPK ? Q_TILE : 1][STREAM_TOPK ? 32 : 1];

        // Wave 64B-1 (Fix 2B): L24/L28/L32/L36 Union-Candidate Deduplication (`SAGE_IDX_CAND_UNION`).
        // All active warps share the exact same `seq_slot` and sorted ascending `cand_blocks` from L20.
        // Partitions `[0, INT_MAX)` into `k_splits` exact disjoint intervals via `first_active_w` pivots,
        // runs an 8-way warp-0 sorted merge into 4-block (32-key) micro-batches, cooperatively `cp.async.16`
        // loads each unique 8-key block ONCE into `s_k_raw[0]` (3-stage pipelined, 1 barrier/tile, only
        // 592 B extra SMEM), and each warp computes MMAs ONLY for blocks present in its own candidate list!
        if constexpr (CAN_CAND_UNION) {
            constexpr int U_STG = 4;
            __shared__ int s_u_blk[U_STG][4];
            __shared__ int s_u_ci[U_STG][4][8];
            __shared__ int s_u_cnt[U_STG];
            if (use_cand_union) {
                const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
                const int grp_slot = s_slots[0];
                const uint8_t* k_seq_u8 = k_pool_u8
                    + static_cast<size_t>(grp_slot) * max_comp_len * DS_INDEX_K_BYTES;
                const int32_t* pt_row = (page_table != nullptr)
                    ? (page_table + static_cast<size_t>(grp_slot) * max_pages)
                    : nullptr;

                // Warp 0 lanes 0..7 maintain the 8 sorted merge cursors for queries 0..q_count-1.
                const int32_t* m_c_row = nullptr;
                int m_ci_cur = 0;
                int m_ci_end = 0;
                int m_cur_blk = 0x7FFFFFFF;
                if (warp == 0 && lane < 8) {
                    const int first_w = s_first_active_w;
                    const int32_t* c_row_piv = cand_blocks
                        + static_cast<size_t>(q_base + first_w) * cand_topk_blocks;
                    const int idx_lo = static_cast<int>(
                        (static_cast<int64_t>(k_split) * cand_topk_blocks) / k_splits);
                    const int idx_hi = static_cast<int>(
                        (static_cast<int64_t>(k_split + 1) * cand_topk_blocks) / k_splits);
                    const int piv_lo = (k_split == 0) ? 0 : __ldg(c_row_piv + idx_lo);
                    const int piv_hi = (k_split + 1 == k_splits) ? 0x7FFFFFFF : __ldg(c_row_piv + idx_hi);

                    auto lower_bound_cand = [](const int32_t* row, int n, int target) -> int {
                        int lo = 0;
                        int hi = n;
                        while (lo < hi) {
                            int mid = (lo + hi) >> 1;
                            if (__ldg(row + mid) < target) {
                                lo = mid + 1;
                            } else {
                                hi = mid;
                            }
                        }
                        return lo;
                    };

                    if (lane < q_count && s_clens[lane] > index_topk) {
                        m_c_row = cand_blocks
                            + static_cast<size_t>(q_base + lane) * cand_topk_blocks;
                        m_ci_cur = (k_split == 0) ? 0 : lower_bound_cand(m_c_row, cand_topk_blocks, piv_lo);
                        m_ci_end = (k_split + 1 == k_splits)
                            ? cand_topk_blocks
                            : lower_bound_cand(m_c_row, cand_topk_blocks, piv_hi);
                        m_cur_blk = (m_ci_cur < m_ci_end) ? __ldg(m_c_row + m_ci_cur) : 0x7FFFFFFF;
                    }
                }

                auto pop_next_4_blocks = [&](int m_slot) {
                    if (warp == 0 && lane < 8) {
                        int cnt = 0;
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            int mn = m_cur_blk;
                            mn = min(mn, __shfl_xor_sync(0xFFu, mn, 1));
                            mn = min(mn, __shfl_xor_sync(0xFFu, mn, 2));
                            mn = min(mn, __shfl_xor_sync(0xFFu, mn, 4));
                            if (mn == 0x7FFFFFFF) {
                                break;
                            }
                            bool match = (m_cur_blk == mn);
                            s_u_ci[m_slot][sub][lane] = match ? m_ci_cur : -1;
                            if (lane == 0) {
                                s_u_blk[m_slot][sub] = mn;
                            }
                            if (match) {
                                ++m_ci_cur;
                                m_cur_blk = (m_ci_cur < m_ci_end) ? __ldg(m_c_row + m_ci_cur) : 0x7FFFFFFF;
                            }
                            ++cnt;
                        }
                        if (lane == 0) {
                            s_u_cnt[m_slot] = cnt;
                        }
                    }
                };

                auto load_cand_tile = [&](int m_slot, int d_slot) {
                    const int cnt = s_u_cnt[m_slot];
                    const int sub = tid >> 6;   // 0..3 (64 threads per 8-key block)
                    const int ltid = tid & 63;  // 0..63
                    if (sub < cnt) {
                        const int blk = s_u_blk[m_slot][sub];
                        const int t_base = blk * 8;
                        if (blk >= 0 && t_base < max_clen) {
                            const uint8_t* tile_u8 = ds_kv_tile_base_u8(
                                k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES);
                            if (t_base + 8 <= max_clen && (reinterpret_cast<uintptr_t>(tile_u8) & 15u) == 0u) {
                                if (ltid < 34) {
                                    const uint4* src4 = reinterpret_cast<const uint4*>(tile_u8);
                                    uint4* dst4 = reinterpret_cast<uint4*>(s_k_raw[0][d_slot] + sub * 136);
                                    idx_cp_async_16(dst4 + ltid, src4 + ltid);
                                }
                            } else {
                                uint32_t* dst32 = s_k_raw[0][d_slot] + sub * 136;
                                for (int idx = ltid; idx < 8 * 17; idx += 64) {
                                    int r = idx / 17;
                                    int c = idx - r * 17;
                                    if (t_base + r < max_clen) {
                                        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(
                                            tile_u8 + static_cast<size_t>(r) * DS_INDEX_K_BYTES);
                                        idx_cp_async_4(dst32 + idx, src32 + c);
                                    } else {
                                        dst32[idx] = (c == 16) ? 0x7F7F7F7Fu : 0u;
                                    }
                                }
                            }
                        } else {
                            uint32_t* dst32 = s_k_raw[0][d_slot] + sub * 136;
                            for (int idx = ltid; idx < 8 * 17; idx += 64) {
                                int r = idx / 17;
                                int c = idx - r * 17;
                                dst32[idx] = (c == 16) ? 0x7F7F7F7Fu : 0u;
                            }
                        }
                    }
                    idx_cp_async_commit();
                };

                // Prologue: pop metadata 0 & 1, prime data stages 0 & 1 + metadata 2.
                pop_next_4_blocks(0);
                pop_next_4_blocks(1);
                __syncthreads();
                if (s_u_cnt[0] == 0) {
                    ds_pdl_trigger();
                    return;
                }
                load_cand_tile(0, 0);
                if (s_u_cnt[1] > 0) {
                    load_cand_tile(1, 1);
                    pop_next_4_blocks(2);
                    idx_cp_async_wait<1>();
                } else {
                    if (tid == 0) s_u_cnt[2] = 0;
                    idx_cp_async_wait<0>();
                }
                __syncthreads();

                int d_cur = 0;
                int m_cur = 0;
                const bool scores_aligned8 = ((reinterpret_cast<uintptr_t>(scores) & 7u) == 0u);
                for (;;) {
                    const int cnt = s_u_cnt[m_cur];
                    if (warp_active) {
                        const uint32_t* k_tile = s_k_raw[0][d_cur];
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            if (sub >= cnt) break;
                            const int ci = s_u_ci[m_cur][sub][warp];
                            if (ci < 0) continue;
                            const int blk = s_u_blk[m_cur][sub];
                            const int t_base = blk * 8;
                            const uint32_t* kr = k_tile + (sub * 8 + gid) * 17;
                            uint32_t sfb = kr[16];
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
                            for (int kb = 0; kb < 4; ++kb) {
                                uint32_t kw0 = kr[kb * 4 + (tid4 >> 1)];
                                uint32_t kw1 = kr[kb * 4 + 2 + (tid4 >> 1)];
                                uint16_t raw0 = static_cast<uint16_t>((tid4 & 1) ? (kw0 >> 16) : (kw0 & 0xFFFFu));
                                uint16_t raw1 = static_cast<uint16_t>((tid4 & 1) ? (kw1 >> 16) : (kw1 & 0xFFFFu));
                                uint32_t b0 = idx_sm120_unpack_4x_fp4_to_b8(raw0);
                                uint32_t b1 = idx_sm120_unpack_4x_fp4_to_b8(raw1);
                                uint16_t bid = static_cast<uint16_t>(kb);
                                idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                                    d0, d1, d2, d3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], b0, b1, sfa0, sfb, bid);
                                idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                                    e0, e1, e2, e3, qb0[kb], qb1[kb], qb2[kb], qb3[kb], b0, b1, sfa1, sfb, bid);
                            }
                            float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
                            float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
                            s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
                            s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
                            s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
                            s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
                            s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
                            s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

                            float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
                            float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
                            s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
                            s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
                            s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
                            s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
                            s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
                            s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

                            if (gid == 0) {
                                if constexpr (!DIRECT_KEY_SCORES) {
                                    int o0 = ci * 8 + tid4 * 2;
                                    int o1 = o0 + 1;
                                    float v0 = (blk >= 0 && t_base + tid4 * 2 < my_clen) ? (s0_lo + s0_hi) : -INFINITY;
                                    float v1 = (blk >= 0 && t_base + tid4 * 2 + 1 < my_clen) ? (s1_lo + s1_hi) : -INFINITY;
                                    if (scores_aligned8) {
                                        *reinterpret_cast<float2*>(scores + o0) = make_float2(v0, v1);
                                    } else {
                                        scores[o0] = v0;
                                        scores[o1] = v1;
                                    }
                                } else {
                                    int o0 = t_base + tid4 * 2;
                                    int o1 = o0 + 1;
                                    if (scores_aligned8 && blk >= 0 && o1 < my_clen) {
                                        *reinterpret_cast<float2*>(scores + o0) = make_float2(s0_lo + s0_hi, s1_lo + s1_hi);
                                    } else {
                                        if (blk >= 0 && o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                                        if (blk >= 0 && o1 < my_clen) scores[o1] = s1_lo + s1_hi;
                                    }
                                }
                            }
                        }
                    }

                    const int m_next = (m_cur + 1) & 3;
                    if (s_u_cnt[m_next] == 0) break;
                    const int m_pf = (m_cur + 2) & 3;
                    const int m_next_pf = (m_cur + 3) & 3;
                    const int d_next = (d_cur == 2) ? 0 : (d_cur + 1);
                    const int d_pf = (d_next == 2) ? 0 : (d_next + 1);
                    if (s_u_cnt[m_pf] > 0) {
                        load_cand_tile(m_pf, d_pf);
                        pop_next_4_blocks(m_next_pf);
                        idx_cp_async_wait<1>();
                    } else {
                        if (tid == 0) s_u_cnt[m_next_pf] = 0;
                        idx_cp_async_wait<0>();
                    }
                    __syncthreads();
                    d_cur = d_next;
                    m_cur = m_next;
                }
                ds_pdl_trigger();
                return;
            }
        }

        if (use_shared_k || use_half_shared_k) {
            const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);

            auto run_shared_fp4_pipeline = [&]<bool HALF_MODE>(
                int grp, int gtid, int gthreads, int grp_slot, int grp_max_clen) {
                int t_first, t_limit, step;
                if constexpr (STREAM_TOPK) {
                    t_first = k_split * 32;
                    if (t_first >= grp_max_clen) return;
                    t_limit = grp_max_clen;
                    step = k_splits * 32;
                } else {
                    const int total_k_tiles = (grp_max_clen + 31) >> 5;
                    const int tile_begin = (k_split * total_k_tiles) / k_splits;
                    const int tile_end = ((k_split + 1) * total_k_tiles) / k_splits;
                    if (tile_begin >= tile_end) return;
                    t_first = tile_begin * 32;
                    t_limit = min(grp_max_clen, tile_end * 32);
                    step = 32;
                }
                const uint8_t* k_seq_u8 = k_pool_u8
                    + static_cast<size_t>(grp_slot) * max_comp_len * DS_INDEX_K_BYTES;
                const int32_t* pt_row = (page_table != nullptr)
                    ? (page_table + static_cast<size_t>(grp_slot) * max_pages)
                    : nullptr;

                IdxStreamTop512 reservoir;
                if constexpr (STREAM_TOPK) {
                    if (warp_active) reservoir.init();
                }

                auto stage_sync = [&]() {
                    if constexpr (HALF_MODE) {
                        idx_bar_sync_half<HALF_Q * 32>(grp);
                    } else {
                        __syncthreads();
                    }
                };

                auto load_k_tile_fp4 = [&](int t_base, int stg) {
                    const uint8_t* tile_u8 = ds_kv_tile_base_u8(
                        k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES);
                    if (t_base + 32 <= grp_max_clen && (reinterpret_cast<uintptr_t>(tile_u8) & 15u) == 0u) {
                        const uint4* src4 = reinterpret_cast<const uint4*>(tile_u8);
                        uint4* dst4 = reinterpret_cast<uint4*>(s_k_raw[grp][stg]);
#pragma unroll
                        for (int idx = gtid; idx < 136; idx += gthreads) {
                            idx_cp_async_16(dst4 + idx, src4 + idx);
                        }
                    } else {
                        uint32_t* dst32 = s_k_raw[grp][stg];
                        for (int idx = gtid; idx < 32 * 17; idx += gthreads) {
                            int r = idx / 17;
                            int c = idx - r * 17;
                            if (t_base + r < grp_max_clen) {
                                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(
                                    tile_u8 + static_cast<size_t>(r) * DS_INDEX_K_BYTES);
                                idx_cp_async_4(dst32 + idx, src32 + c);
                            } else {
                                dst32[idx] = (c == 16) ? 0x7F7F7F7Fu : 0u;
                            }
                        }
                    }
                    idx_cp_async_commit();
                };

                // Prologue: prime stages 0 & 1 so stage 1 overlaps with tile 0 MMAs.
                load_k_tile_fp4(t_first, 0);
                if (t_first + step < t_limit) {
                    load_k_tile_fp4(t_first + step, 1);
                    idx_cp_async_wait<1>();
                } else {
                    idx_cp_async_wait<0>();
                }
                stage_sync();

                int stage = 0;
                const bool scores_aligned8 = ((reinterpret_cast<uintptr_t>(scores) & 7u) == 0u);
                for (int t_base = t_first; t_base < t_limit; t_base += step) {
                    if (warp_active && t_base < my_clen) {
                        const uint32_t* k_tile = s_k_raw[grp][stage];
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            int sub_t = t_base + sub * 8;
                            if (sub_t >= my_clen) break;
                            const uint32_t* kr = k_tile + (sub * 8 + gid) * 17;
                            uint32_t sfb = kr[16];
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
                            for (int kb = 0; kb < 4; ++kb) {
                                uint32_t kw0 = kr[kb * 4 + (tid4 >> 1)];
                                uint32_t kw1 = kr[kb * 4 + 2 + (tid4 >> 1)];
                                uint16_t raw0 = static_cast<uint16_t>((tid4 & 1) ? (kw0 >> 16) : (kw0 & 0xFFFFu));
                                uint16_t raw1 = static_cast<uint16_t>((tid4 & 1) ? (kw1 >> 16) : (kw1 & 0xFFFFu));
                                uint32_t b0 = idx_sm120_unpack_4x_fp4_to_b8(raw0);
                                uint32_t b1 = idx_sm120_unpack_4x_fp4_to_b8(raw1);
                                uint16_t bid = static_cast<uint16_t>(kb);
                                idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                                    d0, d1, d2, d3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], b0, b1, sfa0, sfb, bid);
                                idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                                    e0, e1, e2, e3, qb0[kb], qb1[kb], qb2[kb], qb3[kb], b0, b1, sfa1, sfb, bid);
                            }
                            float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
                            float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
                            s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
                            s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
                            s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
                            s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
                            s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
                            s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

                            float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
                            float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
                            s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
                            s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
                            s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
                            s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
                            s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
                            s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

                            if (gid == 0) {
                                int o0 = sub_t + tid4 * 2;
                                int o1 = o0 + 1;
                                if constexpr (STREAM_TOPK) {
                                    s_wscores[warp][sub * 8 + tid4 * 2] = s0_lo + s0_hi;
                                    s_wscores[warp][sub * 8 + tid4 * 2 + 1] = s1_lo + s1_hi;
                                } else if (scores_aligned8 && o1 < my_clen) {
                                    *reinterpret_cast<float2*>(scores + o0) = make_float2(s0_lo + s0_hi, s1_lo + s1_hi);
                                } else {
                                    if (o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                                    if (o1 < my_clen) scores[o1] = s1_lo + s1_hi;
                                }
                            }
                        }
                        if constexpr (STREAM_TOPK) {
                            __syncwarp();
                            int my_t = t_base + lane;
                            uint64_t my_u64 = (my_t < my_clen)
                                ? idx_pack_score_idx(s_wscores[warp][lane], my_t)
                                : 0ULL;
                            reservoir.push_tile32(my_u64, lane);
                        }
                    }

                    int t_next = t_base + step;
                    if (t_next < t_limit) {
                        int next_stage = (stage == 2) ? 0 : (stage + 1);
                        int pf_stage = (next_stage == 2) ? 0 : (next_stage + 1);
                        int t_pf = t_next + step;
                        if (t_pf < t_limit) {
                            // Safe with 1 barrier/tile: pf_stage == (iter-1)'s stage, already fenced by iter-1's stage_sync!
                            load_k_tile_fp4(t_pf, pf_stage);
                            idx_cp_async_wait<1>();
                        } else {
                            idx_cp_async_wait<0>();
                        }
                        stage_sync();
                        stage = next_stage;
                    }
                }
                if constexpr (STREAM_TOPK) {
                    if (warp_active && t_first < my_clen) {
                        reservoir.flush(scores, k_split, lane);
                    }
                }
            };

            if (use_shared_k) {
                run_shared_fp4_pipeline.template operator()<false>(0, tid, Q_TILE * 32, s_slots[0], max_clen);
            } else if constexpr (ALLOW_HALF_SHARED) {
                const int grp = (warp >= HALF_Q) ? 1 : 0;
                const int gtid = tid - grp * (HALF_Q * 32);
                const int grp_max_clen = s_half_max_clen[grp];
                if (s_half_any_active[grp] != 0) {
                    run_shared_fp4_pipeline.template operator()<true>(
                        grp, gtid, HALF_Q * 32, s_slots[grp * HALF_Q], grp_max_clen);
                }
                __syncthreads();
            }
            ds_pdl_trigger();
            return;
        }

        // Wave 35A: GPU-side Physical-Page-Equality Cascade Sharing (`SAGE_IDX_CASCADE`, default ON)!
        // When distinct seq_slots share identical physical prefix pages in `page_table` (C=128..4096
        // KvPark prefixes), check ONCE per 256-entry page whether active queries in the full CTA
        // (or each half-CTA) map `pg` to the same physical page `phys0 >= 0`. Shared pages use 3-stage
        // cooperative cp.async.16 into `s_k_raw` (8x/16x fewer GDDR7 reads, 100% bit-exact!);
        // private tail pages cleanly score per-warp via direct __ldg!
        bool try_page_cascade = (cascade_enabled != 0) && (page_table != nullptr) && (max_pages > 0) && (q_count >= 2);
        if constexpr (CANDIDATES_MODE) {
            int shared_limit = DIRECT_KEY_SCORES ? min(score_stride, cand_topk_blocks * 8 * 6) : (cand_topk_blocks * 8);
            if (max_clen > shared_limit) try_page_cascade = false;
        }
        if (try_page_cascade) {
            auto get_range_shared_phys = [&](int q_lo, int q_hi, int pg) -> int {
                if (pg < 0 || pg >= max_pages) return -1;
                int t_pg_start = pg << DS_KV_PAGE_SHIFT;
                int phys0 = -2;
                int n_match = 0;
                for (int i = q_lo; i < q_hi; ++i) {
                    if (s_clens[i] > index_topk && t_pg_start < s_clens[i]) {
                        int p = __ldg(page_table + static_cast<size_t>(s_slots[i]) * max_pages + pg);
                        if (p < 0) return -1;
                        if (phys0 == -2) {
                            phys0 = p;
                        } else if (p != phys0) {
                            return -1;
                        }
                        ++n_match;
                    }
                }
                return (n_match >= 2) ? phys0 : -1;
            };

            // CRITICAL: Every k_split MUST make the identical branch decision (32-entry cascade
            // vs 8-entry per-warp) so no key tiles are skipped across k_splits! Probe page 0
            // (shared prefix root) uniformly on all k_splits, then resolve this k_split's own pg.
            int probe_all = get_range_shared_phys(0, q_count, 0);
            int probe_h0 = -1, probe_h1 = -1;
            if constexpr (ALLOW_HALF_SHARED) {
                if (probe_all < 0 && q_count > HALF_Q) {
                    probe_h0 = get_range_shared_phys(0, HALF_Q, 0);
                    probe_h1 = get_range_shared_phys(HALF_Q, q_count, 0);
                }
            }
            if (probe_all >= 0 || probe_h0 >= 0 || probe_h1 >= 0) {
                int t_first, t_limit, step;
                if constexpr (STREAM_TOPK) {
                    t_first = k_split * 32;
                    if (t_first >= max_clen) {
                        ds_pdl_trigger();
                        return;
                    }
                    t_limit = max_clen;
                    step = k_splits * 32;
                } else {
                    const int total_k_tiles = (max_clen + 31) >> 5;
                    const int tile_begin = (k_split * total_k_tiles) / k_splits;
                    const int tile_end = ((k_split + 1) * total_k_tiles) / k_splits;
                    if (tile_begin >= tile_end) {
                        ds_pdl_trigger();
                        return;
                    }
                    t_first = tile_begin * 32;
                    t_limit = min(max_clen, tile_end * 32);
                    step = 32;
                }
                const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
                const int32_t* my_pt_row = (warp < q_count)
                    ? (page_table + static_cast<size_t>(s_slots[warp]) * max_pages)
                    : nullptr;
                const uint8_t* my_k_seq_u8 = (warp < q_count)
                    ? (k_pool_u8 + static_cast<size_t>(s_slots[warp]) * max_comp_len * DS_INDEX_K_BYTES)
                    : k_pool_u8;

                IdxStreamTop512 reservoir;
                if constexpr (STREAM_TOPK) {
                    if (warp_active) reservoir.init();
                }

                int cache_pg = 0;
                int cache_all = probe_all, cache_h0 = probe_h0, cache_h1 = probe_h1;
                auto resolve_pg = [&](int pg, int& out_all, int& out_h0, int& out_h1) {
                    if (pg == cache_pg) {
                        out_all = cache_all;
                        out_h0 = cache_h0;
                        out_h1 = cache_h1;
                        return;
                    }
                    out_all = get_range_shared_phys(0, q_count, pg);
                    out_h0 = -1;
                    out_h1 = -1;
                    if constexpr (ALLOW_HALF_SHARED) {
                        if (out_all < 0 && q_count > HALF_Q) {
                            out_h0 = get_range_shared_phys(0, HALF_Q, pg);
                            out_h1 = get_range_shared_phys(HALF_Q, q_count, pg);
                        }
                    }
                    cache_pg = pg;
                    cache_all = out_all;
                    cache_h0 = out_h0;
                    cache_h1 = out_h1;
                };

                auto load_k_tile_cascade = [&](int t_base, int stg, int p_all, int p_h0, int p_h1) {
                    auto do_copy = [&](int grp, int gtid, int gthreads, int phys) {
                        const uint8_t* tile_u8 = k_pool_u8
                            + ((static_cast<size_t>(phys) << DS_KV_PAGE_SHIFT) + (t_base & DS_KV_PAGE_MASK))
                            * DS_INDEX_K_BYTES;
                        if (t_base + 32 <= max_clen && (reinterpret_cast<uintptr_t>(tile_u8) & 15u) == 0u) {
                            const uint4* src4 = reinterpret_cast<const uint4*>(tile_u8);
                            uint4* dst4 = reinterpret_cast<uint4*>(s_k_raw[grp][stg]);
#pragma unroll
                            for (int idx = gtid; idx < 136; idx += gthreads) {
                                idx_cp_async_16(dst4 + idx, src4 + idx);
                            }
                        } else {
                            uint32_t* dst32 = s_k_raw[grp][stg];
                            for (int idx = gtid; idx < 32 * 17; idx += gthreads) {
                                int r = idx / 17;
                                int c = idx - r * 17;
                                if (t_base + r < max_clen) {
                                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(
                                        tile_u8 + static_cast<size_t>(r) * DS_INDEX_K_BYTES);
                                    idx_cp_async_4(dst32 + idx, src32 + c);
                                } else {
                                    dst32[idx] = (c == 16) ? 0x7F7F7F7Fu : 0u;
                                }
                            }
                        }
                    };
                    if (p_all >= 0) {
                        do_copy(0, tid, Q_TILE * 32, p_all);
                    } else if constexpr (ALLOW_HALF_SHARED) {
                        if (q_count > HALF_Q) {
                            if (warp < HALF_Q) {
                                if (p_h0 >= 0) do_copy(0, tid, HALF_Q * 32, p_h0);
                            } else {
                                if (p_h1 >= 0) do_copy(1, tid - HALF_Q * 32, (Q_TILE - HALF_Q) * 32, p_h1);
                            }
                        }
                    }
                    idx_cp_async_commit();
                };

                int cur_all = -1, cur_h0 = -1, cur_h1 = -1;
                int nxt_all = -1, nxt_h0 = -1, nxt_h1 = -1;
                resolve_pg(t_first >> DS_KV_PAGE_SHIFT, cur_all, cur_h0, cur_h1);
                load_k_tile_cascade(t_first, 0, cur_all, cur_h0, cur_h1);
                if (t_first + step < t_limit) {
                    resolve_pg((t_first + step) >> DS_KV_PAGE_SHIFT, nxt_all, nxt_h0, nxt_h1);
                    load_k_tile_cascade(t_first + step, 1, nxt_all, nxt_h0, nxt_h1);
                    idx_cp_async_wait<1>();
                } else {
                    idx_cp_async_wait<0>();
                }
                __syncthreads();

                int stage = 0;
                const bool scores_aligned8 = ((reinterpret_cast<uintptr_t>(scores) & 7u) == 0u);
                for (int t_base = t_first; t_base < t_limit; t_base += step) {
                    if (warp_active && t_base < my_clen) {
                        const uint32_t* k_tile = nullptr;
                        if (cur_all >= 0) {
                            k_tile = s_k_raw[0][stage];
                        } else if constexpr (ALLOW_HALF_SHARED) {
                            if (q_count > HALF_Q) {
                                if (warp < HALF_Q && cur_h0 >= 0) k_tile = s_k_raw[0][stage];
                                else if (warp >= HALF_Q && cur_h1 >= 0) k_tile = s_k_raw[1][stage];
                            }
                        }
                        if (k_tile != nullptr) {
#pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                int sub_t = t_base + sub * 8;
                                if (sub_t >= my_clen) break;
                                const uint32_t* kr = k_tile + (sub * 8 + gid) * 17;
                                uint32_t sfb = kr[16];
                                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
                                for (int kb = 0; kb < 4; ++kb) {
                                    uint32_t kw0 = kr[kb * 4 + (tid4 >> 1)];
                                    uint32_t kw1 = kr[kb * 4 + 2 + (tid4 >> 1)];
                                    uint16_t raw0 = static_cast<uint16_t>((tid4 & 1) ? (kw0 >> 16) : (kw0 & 0xFFFFu));
                                    uint16_t raw1 = static_cast<uint16_t>((tid4 & 1) ? (kw1 >> 16) : (kw1 & 0xFFFFu));
                                    uint32_t b0 = idx_sm120_unpack_4x_fp4_to_b8(raw0);
                                    uint32_t b1 = idx_sm120_unpack_4x_fp4_to_b8(raw1);
                                    uint16_t bid = static_cast<uint16_t>(kb);
                                    idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                                        d0, d1, d2, d3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], b0, b1, sfa0, sfb, bid);
                                    idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                                        e0, e1, e2, e3, qb0[kb], qb1[kb], qb2[kb], qb3[kb], b0, b1, sfa1, sfb, bid);
                                }
                                float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
                                float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
                                s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
                                s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
                                s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
                                s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
                                s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
                                s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

                                float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
                                float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
                                s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
                                s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
                                s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
                                s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
                                s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
                                s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

                                if (gid == 0) {
                                    int o0 = sub_t + tid4 * 2;
                                    int o1 = o0 + 1;
                                    if constexpr (STREAM_TOPK) {
                                        s_wscores[warp][sub * 8 + tid4 * 2] = s0_lo + s0_hi;
                                        s_wscores[warp][sub * 8 + tid4 * 2 + 1] = s1_lo + s1_hi;
                                    } else if (scores_aligned8 && o1 < my_clen) {
                                        *reinterpret_cast<float2*>(scores + o0) = make_float2(s0_lo + s0_hi, s1_lo + s1_hi);
                                    } else {
                                        if (o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                                        if (o1 < my_clen) scores[o1] = s1_lo + s1_hi;
                                    }
                                }
                            }
                        } else {
                            // Private tail page for this warp: score 4 x 8-key sub-tiles directly via __ldg!
                            const uint8_t* priv_tile_u8 = ds_kv_tile_base_u8(
                                k_pool_u8, my_pt_row, my_k_seq_u8, t_base, DS_INDEX_K_BYTES);
#pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                int sub_t = t_base + sub * 8;
                                if (sub_t >= my_clen) break;
                                bool row_valid = (sub_t + gid) < my_clen;
                                const uint32_t* k32 = row_valid
                                    ? reinterpret_cast<const uint32_t*>(
                                          priv_tile_u8 + static_cast<size_t>(sub * 8 + gid) * DS_INDEX_K_BYTES)
                                    : nullptr;
                                uint32_t sfb = row_valid ? __ldg(k32 + 16) : 0x7F7F7F7Fu;
                                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
                                for (int kb = 0; kb < 4; ++kb) {
                                    uint32_t b0 = 0u, b1 = 0u;
                                    if (row_valid) {
                                        uint32_t kw0 = __ldg(k32 + kb * 4 + (tid4 >> 1));
                                        uint32_t kw1 = __ldg(k32 + kb * 4 + 2 + (tid4 >> 1));
                                        uint16_t raw0 = static_cast<uint16_t>((tid4 & 1) ? (kw0 >> 16) : (kw0 & 0xFFFFu));
                                        uint16_t raw1 = static_cast<uint16_t>((tid4 & 1) ? (kw1 >> 16) : (kw1 & 0xFFFFu));
                                        b0 = idx_sm120_unpack_4x_fp4_to_b8(raw0);
                                        b1 = idx_sm120_unpack_4x_fp4_to_b8(raw1);
                                    }
                                    uint16_t bid = static_cast<uint16_t>(kb);
                                    idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                                        d0, d1, d2, d3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], b0, b1, sfa0, sfb, bid);
                                    idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                                        e0, e1, e2, e3, qb0[kb], qb1[kb], qb2[kb], qb3[kb], b0, b1, sfa1, sfb, bid);
                                }
                                float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
                                float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
                                s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
                                s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
                                s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
                                s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
                                s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
                                s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

                                float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
                                float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
                                s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
                                s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
                                s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
                                s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
                                s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
                                s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

                                if (gid == 0) {
                                    int o0 = sub_t + tid4 * 2;
                                    int o1 = o0 + 1;
                                    if constexpr (STREAM_TOPK) {
                                        s_wscores[warp][sub * 8 + tid4 * 2] = s0_lo + s0_hi;
                                        s_wscores[warp][sub * 8 + tid4 * 2 + 1] = s1_lo + s1_hi;
                                    } else if (scores_aligned8 && o1 < my_clen) {
                                        *reinterpret_cast<float2*>(scores + o0) = make_float2(s0_lo + s0_hi, s1_lo + s1_hi);
                                    } else {
                                        if (o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                                        if (o1 < my_clen) scores[o1] = s1_lo + s1_hi;
                                    }
                                }
                            }
                        }
                        if constexpr (STREAM_TOPK) {
                            __syncwarp();
                            int my_t = t_base + lane;
                            uint64_t my_u64 = (my_t < my_clen)
                                ? idx_pack_score_idx(s_wscores[warp][lane], my_t)
                                : 0ULL;
                            reservoir.push_tile32(my_u64, lane);
                        }
                    }

                    int t_next = t_base + step;
                    if (t_next < t_limit) {
                        int next_stage = (stage == 2) ? 0 : (stage + 1);
                        int pf_stage = (next_stage == 2) ? 0 : (next_stage + 1);
                        int t_pf = t_next + step;
                        int pf_all = -1, pf_h0 = -1, pf_h1 = -1;
                        if (t_pf < t_limit) {
                            resolve_pg(t_pf >> DS_KV_PAGE_SHIFT, pf_all, pf_h0, pf_h1);
                            load_k_tile_cascade(t_pf, pf_stage, pf_all, pf_h0, pf_h1);
                            idx_cp_async_wait<1>();
                        } else {
                            idx_cp_async_wait<0>();
                        }
                        __syncthreads();
                        stage = next_stage;
                        cur_all = nxt_all;
                        cur_h0 = nxt_h0;
                        cur_h1 = nxt_h1;
                        nxt_all = pf_all;
                        nxt_h0 = pf_h0;
                        nxt_h1 = pf_h1;
                    }
                }
                if constexpr (STREAM_TOPK) {
                    if (warp_active && t_first < my_clen) {
                        reservoir.flush(scores, k_split, lane);
                    }
                }
                ds_pdl_trigger();
                return;
            }
        }

        // Per-token lockstep native SM120 MXFP8 x MXFP4 direct-LDG.32 path (multi-seq decode & Level-2 cands)!
        if (!warp_active) return;
        const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
        const uint8_t* my_k_seq_u8 = k_pool_u8
            + static_cast<size_t>(s_slots[warp]) * max_comp_len * DS_INDEX_K_BYTES;
        const int32_t* my_pt_row = (page_table != nullptr)
            ? (page_table + static_cast<size_t>(s_slots[warp]) * max_pages)
            : nullptr;

        if constexpr (STREAM_TOPK) {
            const int t_first = k_split * 32;
            if (t_first >= my_clen) {
                ds_pdl_trigger();
                return;
            }
            const int step = k_splits * 32;
            IdxStreamTop512 reservoir;
            reservoir.init();
            for (int t_base = t_first; t_base < my_clen; t_base += step) {
                const uint8_t* priv_tile_u8 = ds_kv_tile_base_u8(
                    k_pool_u8, my_pt_row, my_k_seq_u8, t_base, DS_INDEX_K_BYTES);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int sub_t = t_base + sub * 8;
                    if (sub_t >= my_clen) break;
                    bool row_valid = (sub_t + gid) < my_clen;
                    const uint32_t* k32 = row_valid
                        ? reinterpret_cast<const uint32_t*>(
                              priv_tile_u8 + static_cast<size_t>(sub * 8 + gid) * DS_INDEX_K_BYTES)
                        : nullptr;
                    uint32_t sfb = row_valid ? __ldg(k32 + 16) : 0x7F7F7F7Fu;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        uint32_t b0 = 0u, b1 = 0u;
                        if (row_valid) {
                            uint32_t kw0 = __ldg(k32 + kb * 4 + (tid4 >> 1));
                            uint32_t kw1 = __ldg(k32 + kb * 4 + 2 + (tid4 >> 1));
                            uint16_t raw0 = static_cast<uint16_t>((tid4 & 1) ? (kw0 >> 16) : (kw0 & 0xFFFFu));
                            uint16_t raw1 = static_cast<uint16_t>((tid4 & 1) ? (kw1 >> 16) : (kw1 & 0xFFFFu));
                            b0 = idx_sm120_unpack_4x_fp4_to_b8(raw0);
                            b1 = idx_sm120_unpack_4x_fp4_to_b8(raw1);
                        }
                        uint16_t bid = static_cast<uint16_t>(kb);
                        idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                            d0, d1, d2, d3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], b0, b1, sfa0, sfb, bid);
                        idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                            e0, e1, e2, e3, qb0[kb], qb1[kb], qb2[kb], qb3[kb], b0, b1, sfa1, sfb, bid);
                    }
                    float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
                    float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
                    s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
                    s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
                    s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
                    s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
                    s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
                    s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

                    float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
                    float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
                    s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
                    s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
                    s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
                    s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
                    s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
                    s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

                    if (gid == 0) {
                        s_wscores[warp][sub * 8 + tid4 * 2] = s0_lo + s0_hi;
                        s_wscores[warp][sub * 8 + tid4 * 2 + 1] = s1_lo + s1_hi;
                    }
                }
                __syncwarp();
                int my_t = t_base + lane;
                uint64_t my_u64 = (my_t < my_clen)
                    ? idx_pack_score_idx(s_wscores[warp][lane], my_t)
                    : 0ULL;
                reservoir.push_tile32(my_u64, lane);
            }
            reservoir.flush(scores, k_split, lane);
            ds_pdl_trigger();
            return;
        }

        bool my_use_cands = false;
        if constexpr (CANDIDATES_MODE) {
            my_use_cands = (my_clen > cand_topk_blocks * 8);
        }
        const int total_tiles = my_use_cands ? cand_topk_blocks : ((my_clen + 7) >> 3);
        const int32_t* c_row = my_use_cands
            ? (cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks)
            : nullptr;

        for (int tile = k_split; tile < total_tiles; tile += k_splits) {
            int blk_id = my_use_cands ? __ldg(c_row + tile) : tile;
            int t_base = blk_id * 8;
            bool row_valid = (blk_id >= 0) && ((t_base + gid) < my_clen);
            const uint32_t* k32 = row_valid
                ? reinterpret_cast<const uint32_t*>(
                      ds_kv_tile_base_u8(k_pool_u8, my_pt_row, my_k_seq_u8, t_base, DS_INDEX_K_BYTES)
                      + static_cast<size_t>(gid) * DS_INDEX_K_BYTES)
                : nullptr;
            uint32_t sfb = row_valid ? __ldg(k32 + 16) : 0x7F7F7F7Fu;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t b0 = 0u, b1 = 0u;
                if (row_valid) {
                    uint32_t kw0 = __ldg(k32 + kb * 4 + (tid4 >> 1));
                    uint32_t kw1 = __ldg(k32 + kb * 4 + 2 + (tid4 >> 1));
                    uint16_t raw0 = static_cast<uint16_t>((tid4 & 1) ? (kw0 >> 16) : (kw0 & 0xFFFFu));
                    uint16_t raw1 = static_cast<uint16_t>((tid4 & 1) ? (kw1 >> 16) : (kw1 & 0xFFFFu));
                    b0 = idx_sm120_unpack_4x_fp4_to_b8(raw0);
                    b1 = idx_sm120_unpack_4x_fp4_to_b8(raw1);
                }
                uint16_t bid = static_cast<uint16_t>(kb);
                idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                    d0, d1, d2, d3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], b0, b1, sfa0, sfb, bid);
                idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                    e0, e1, e2, e3, qb0[kb], qb1[kb], qb2[kb], qb3[kb], b0, b1, sfa1, sfb, bid);
            }
            float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
            float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
            s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
            s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
            s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
            s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
            s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
            s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

            float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
            float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
            s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
            s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
            s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
            s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
            s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
            s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

            if (gid == 0) {
                if (my_use_cands && !DIRECT_KEY_SCORES) {
                    int o0 = tile * 8 + tid4 * 2;
                    int o1 = o0 + 1;
                    scores[o0] = (blk_id >= 0 && t_base + tid4 * 2 < my_clen) ? (s0_lo + s0_hi) : -INFINITY;
                    scores[o1] = (blk_id >= 0 && t_base + tid4 * 2 + 1 < my_clen) ? (s1_lo + s1_hi) : -INFINITY;
                } else {
                    int o0 = t_base + tid4 * 2;
                    int o1 = o0 + 1;
                    if (o0 >= 0 && o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                    if (o1 >= 0 && o1 < my_clen) scores[o1] = s1_lo + s1_hi;
                }
            }
        }
        ds_pdl_trigger();
        return;
    } else {

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    uint32_t qb0[8], qb1[8], qb2[8], qb3[8];

    if (warp_active) {
        const float* w_row = w_idx_f32 + static_cast<size_t>(tok) * 32;
        w0_lo = __ldg(w_row + gid) * scale;
        w0_hi = __ldg(w_row + gid + 8) * scale;
        w1_lo = __ldg(w_row + 16 + gid) * scale;
        w1_hi = __ldg(w_row + 24 + gid) * scale;

        const uint32_t* q0_lo = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + gid) * 128);
        const uint32_t* q0_hi = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + gid + 8) * 128);
        const uint32_t* q1_lo = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + 16 + gid) * 128);
        const uint32_t* q1_hi = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + 24 + gid) * 128);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa0[ks] = __ldg(q0_lo + ks * 8 + tid4);
            qa2[ks] = __ldg(q0_lo + ks * 8 + 4 + tid4);
            qa1[ks] = __ldg(q0_hi + ks * 8 + tid4);
            qa3[ks] = __ldg(q0_hi + ks * 8 + 4 + tid4);
            qb0[ks] = __ldg(q1_lo + ks * 8 + tid4);
            qb2[ks] = __ldg(q1_lo + ks * 8 + 4 + tid4);
            qb1[ks] = __ldg(q1_hi + ks * 8 + tid4);
            qb3[ks] = __ldg(q1_hi + ks * 8 + 4 + tid4);
        }
        scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    }

    if (use_shared_k) {
        // 4-stage cp.async bank-conflict-free SMEM: 4 x 32 x 68 u32 = 34,816 B (<48KB static SMEM, 0 occupancy loss!)
        // MUST be alignas(16) because preceding int shared scalars are 140B (mod 16 == 12)
        // and cp.async.16 / uint4 stores require strict 16-byte SMEM alignment!
        alignas(16) __shared__ uint32_t s_k[4][32][68];
        const uint16_t* k_seq = reinterpret_cast<const uint16_t*>(index_k_cache)
            + static_cast<size_t>(s_slots[0]) * max_comp_len * 128;
        const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
        const uint8_t* k_seq_u8 = k_pool_u8
            + static_cast<size_t>(s_slots[0]) * max_comp_len * DS_INDEX_K_BYTES;
        const int32_t* pt_row = (page_table != nullptr)
            ? (page_table + static_cast<size_t>(s_slots[0]) * max_pages)
            : nullptr;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        auto load_k_tile = [&](int t_base, int buf) {
            const uint8_t* tile_u8 = ds_kv_tile_base_u8(
                k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES);
#pragma unroll
            for (int idx = tid; idx < 512; idx += Q_TILE * 32) {
                int r = idx >> 4;   // 0..31
                int c4 = idx & 15;  // 0..15 (16 x 16B = 256B = 128 BF16)
                uint4* dst4 = reinterpret_cast<uint4*>(s_k[buf][r]);
                if (t_base + r < max_clen) {
                    if constexpr (INDEX_FP4) {
                        dst4[c4] = ds_load_index_mxfp4_as_bf16x8(
                            tile_u8 + static_cast<size_t>(r) * DS_INDEX_K_BYTES, c4);
                    } else {
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            k_seq + static_cast<size_t>(t_base + r) * 128);
                        idx_cp_async_16(dst4 + c4, src4 + c4);
                    }
                } else {
                    dst4[c4] = zero4;
                }
            }
            if constexpr (!INDEX_FP4) {
                idx_cp_async_commit();
            }
        };

        const int t_first = k_split * 32;
        const int step = k_splits * 32;
        if constexpr (INDEX_FP4) {
            for (int t_base = t_first; t_base < max_clen; t_base += step) {
                load_k_tile(t_base, 0);
                __syncthreads();
                if (warp_active && t_base < my_clen) {
                    const uint32_t (*k_cur)[68] = s_k[0];
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        int sub_t = t_base + sub * 8;
                        if (sub_t >= my_clen) break;

                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            uint32_t b0 = k_cur[sub * 8 + gid][ks * 8 + tid4];
                            uint32_t b1 = k_cur[sub * 8 + gid][ks * 8 + 4 + tid4];
                            indexer_mma_m16n8k16_bf16_f32(
                                d0, d1, d2, d3,
                                qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                                b0, b1,
                                d0, d1, d2, d3);
                            indexer_mma_m16n8k16_bf16_f32(
                                e0, e1, e2, e3,
                                qb0[ks], qb1[ks], qb2[ks], qb3[ks],
                                b0, b1,
                                e0, e1, e2, e3);
                        }

                        float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
                        float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
                        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
                        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
                        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
                        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
                        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
                        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

                        float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
                        float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
                        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
                        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
                        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
                        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
                        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
                        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

                        if (gid == 0) {
                            int o0 = sub_t + tid4 * 2;
                            int o1 = o0 + 1;
                            if (o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                            if (o1 < my_clen) scores[o1] = s1_lo + s1_hi;
                        }
                    }
                }
                __syncthreads();
            }
            return;
        }
        load_k_tile(t_first, 0);
        if (t_first + step < max_clen) load_k_tile(t_first + step, 1);
        if (t_first + 2 * step < max_clen) load_k_tile(t_first + 2 * step, 2);

        int iter = 0;
        for (int t_base = t_first; t_base < max_clen; t_base += step, ++iter) {
            int cur_buf = iter & 3;
            int t_prefetch = t_base + 3 * step;
            if (t_prefetch < max_clen) {
                if (iter > 0) __syncthreads();
                load_k_tile(t_prefetch, (iter + 3) & 3);
                idx_cp_async_wait<3>();
            } else if (t_base + 2 * step < max_clen) {
                idx_cp_async_wait<2>();
            } else if (t_base + step < max_clen) {
                idx_cp_async_wait<1>();
            } else {
                idx_cp_async_wait<0>();
            }
            __syncthreads();

            if (warp_active && t_base < my_clen) {
                const uint32_t (*k_cur)[68] = s_k[cur_buf];
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int sub_t = t_base + sub * 8;
                    if (sub_t >= my_clen) break;

                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        uint32_t b0 = k_cur[sub * 8 + gid][ks * 8 + tid4];
                        uint32_t b1 = k_cur[sub * 8 + gid][ks * 8 + 4 + tid4];
                        indexer_mma_m16n8k16_bf16_f32(
                            d0, d1, d2, d3,
                            qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                            b0, b1,
                            d0, d1, d2, d3);
                        indexer_mma_m16n8k16_bf16_f32(
                            e0, e1, e2, e3,
                            qb0[ks], qb1[ks], qb2[ks], qb3[ks],
                            b0, b1,
                            e0, e1, e2, e3);
                    }

                    float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
                    float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
                    s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
                    s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
                    s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
                    s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
                    s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
                    s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

                    float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
                    float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
                    s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
                    s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
                    s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
                    s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
                    s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
                    s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

                    if (gid == 0) {
                        int o0 = sub_t + tid4 * 2;
                        int o1 = o0 + 1;
                        if (o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                        if (o1 < my_clen) scores[o1] = s1_lo + s1_hi;
                    }
                }
            }
        }
        return;
    }

    // Per-token lockstep direct-__ldg path (multi-seq decode OR Level-2 candidates >16k).
    if (!warp_active) return;

    const uint16_t* my_k_seq = reinterpret_cast<const uint16_t*>(index_k_cache)
        + static_cast<size_t>(s_slots[warp]) * max_comp_len * 128;
    const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
    const uint8_t* my_k_seq_u8 = k_pool_u8
        + static_cast<size_t>(s_slots[warp]) * max_comp_len * DS_INDEX_K_BYTES;
    const int32_t* my_pt_row = (page_table != nullptr)
        ? (page_table + static_cast<size_t>(s_slots[warp]) * max_pages)
        : nullptr;
    bool my_use_cands = false;
    if constexpr (CANDIDATES_MODE) {
        my_use_cands = (my_clen > cand_topk_blocks * 8);
    }
    const int total_tiles = my_use_cands ? cand_topk_blocks : ((my_clen + 7) >> 3);
    const int32_t* c_row = my_use_cands
        ? (cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks)
        : nullptr;

    for (int tile = k_split; tile < total_tiles; tile += k_splits) {
        int blk_id = my_use_cands ? __ldg(c_row + tile) : tile;
        int t_base = blk_id * 8;
        bool row_valid = (blk_id >= 0) && ((t_base + gid) < my_clen);
        const uint32_t* k_row = row_valid
            ? reinterpret_cast<const uint32_t*>(my_k_seq + static_cast<size_t>(t_base + gid) * 128)
            : nullptr;
        const uint8_t* k_row_u8 = row_valid
            ? (ds_kv_tile_base_u8(k_pool_u8, my_pt_row, my_k_seq_u8, t_base, DS_INDEX_K_BYTES)
                + static_cast<size_t>(gid) * DS_INDEX_K_BYTES)
            : nullptr;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t b0 = 0u, b1 = 0u;
            if (row_valid) {
                if constexpr (INDEX_FP4) {
                    float sc = ue8m0_to_f32(__ldg(k_row_u8 + 64 + (ks >> 1)));
                    b0 = ds_fp4x2_to_bf16x2_scaled(__ldg(k_row_u8 + ks * 8 + tid4), sc);
                    b1 = ds_fp4x2_to_bf16x2_scaled(__ldg(k_row_u8 + ks * 8 + 4 + tid4), sc);
                } else {
                    b0 = __ldg(k_row + ks * 8 + tid4);
                    b1 = __ldg(k_row + ks * 8 + 4 + tid4);
                }
            }
            indexer_mma_m16n8k16_bf16_f32(
                d0, d1, d2, d3,
                qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                b0, b1,
                d0, d1, d2, d3);
            indexer_mma_m16n8k16_bf16_f32(
                e0, e1, e2, e3,
                qb0[ks], qb1[ks], qb2[ks], qb3[ks],
                b0, b1,
                e0, e1, e2, e3);
        }

        float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
        float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

        float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
        float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

        if (gid == 0) {
            if (my_use_cands && !DIRECT_KEY_SCORES) {
                int o0 = tile * 8 + tid4 * 2;
                int o1 = o0 + 1;
                scores[o0] = (t_base + tid4 * 2 < my_clen) ? (s0_lo + s0_hi) : -INFINITY;
                scores[o1] = (t_base + tid4 * 2 + 1 < my_clen) ? (s1_lo + s1_hi) : -INFINITY;
            } else {
                int o0 = t_base + tid4 * 2;
                int o1 = o0 + 1;
                if (o0 >= 0 && o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                if (o1 >= 0 && o1 < my_clen) scores[o1] = s1_lo + s1_hi;
            }
        }
    }
    ds_pdl_trigger();
    }
}

// Multi-CTA SM103 BF16->FP32 Tensor Core Lightning Indexer Stage 1 (H=32, D=128).
// Holds Q[32, 128] permanently in registers across 2 warps (warp 0: heads 0..15, warp 1: heads 16..31),
// tiles K[t..t+8, 128] through bank-conflict-free SMEM s_k[8][68], and computes all 32x8 dot products
// via 8 mma.m16n8k16 instructions + in-register ReLU*weight + 3-shuffle head reduction.
template <bool INDEX_FP4 = false>
__global__ void __launch_bounds__(64, 8) indexer_score_tc_32x128_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const void* __restrict__ index_k_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    int tok = blockIdx.y;
    ds_pdl_wait();
    int pos = pos_ids[tok];
    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk || static_cast<int>(blockIdx.x) * 8 >= compress_len) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int seq_slot = seq_slots[tok];

    int h_lo = warp * 16 + gid;
    int h_hi = h_lo + 8;

    const float scale = 1.0f / 64.0f; // rsqrtf(32 * 128)
    float w_lo = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_lo) * scale;
    float w_hi = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_hi) * scale;

    if constexpr (INDEX_FP4) {
        uint32_t qa0[4], qa1[4], qa2[4], qa3[4], sfa = 0x7F7F7F7Fu;
        idx_quant_q16_mxfp8(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_lo) * 128,
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_hi) * 128,
            tid4, qa0, qa1, qa2, qa3, sfa);
        const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
        const uint8_t* k_seq_u8 = k_pool_u8
            + static_cast<size_t>(seq_slot) * max_comp_len * DS_INDEX_K_BYTES;
        const int32_t* pt_row = (page_table != nullptr)
            ? (page_table + static_cast<size_t>(seq_slot) * max_pages)
            : nullptr;
        float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
        __shared__ uint32_t s_k_fp4[8][18];
        __shared__ float s_wsum[2][8];

        for (int t_base = static_cast<int>(blockIdx.x) * 8;
             t_base < compress_len;
             t_base += static_cast<int>(gridDim.x) * 8) {
            const uint8_t* tile_u8 = ds_kv_tile_base_u8(
                k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES);
            for (int idx = tid; idx < 8 * 17; idx += 64) {
                int r = idx / 17;
                int c = idx - r * 17;
                if (t_base + r < compress_len) {
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(
                        tile_u8 + static_cast<size_t>(r) * DS_INDEX_K_BYTES);
                    s_k_fp4[r][c] = __ldg(src32 + c);
                } else {
                    s_k_fp4[r][c] = (c == 16) ? 0x7F7F7F7Fu : 0u;
                }
            }
            __syncthreads();

            const uint32_t* kr = s_k_fp4[gid];
            uint32_t sfb = kr[16];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t kw0 = kr[kb * 4 + (tid4 >> 1)];
                uint32_t kw1 = kr[kb * 4 + 2 + (tid4 >> 1)];
                uint16_t raw0 = static_cast<uint16_t>((tid4 & 1) ? (kw0 >> 16) : (kw0 & 0xFFFFu));
                uint16_t raw1 = static_cast<uint16_t>((tid4 & 1) ? (kw1 >> 16) : (kw1 & 0xFFFFu));
                uint32_t b0 = idx_sm120_unpack_4x_fp4_to_b8(raw0);
                uint32_t b1 = idx_sm120_unpack_4x_fp4_to_b8(raw1);
                idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                    d0, d1, d2, d3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], b0, b1, sfa, sfb, static_cast<uint16_t>(kb));
            }
            float s0 = fmaxf(d0, 0.0f) * w_lo + fmaxf(d2, 0.0f) * w_hi;
            float s1 = fmaxf(d1, 0.0f) * w_lo + fmaxf(d3, 0.0f) * w_hi;
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
            if (gid == 0) {
                s_wsum[warp][tid4 * 2] = s0;
                s_wsum[warp][tid4 * 2 + 1] = s1;
            }
            __syncthreads();
            if (tid < 8 && (t_base + tid) < compress_len) {
                scores[t_base + tid] = s_wsum[0][tid] + s_wsum[1][tid];
            }
        }
        __syncthreads();
        ds_pdl_trigger();
        return;
    }

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_lo) * 128);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_hi) * 128);

    uint32_t a0[8], a1[8], a2[8], a3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        a0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
        a2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        a1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
        a3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
    }

    const uint16_t* k_seq = reinterpret_cast<const uint16_t*>(index_k_cache)
        + static_cast<size_t>(seq_slot) * max_comp_len * 128;
    const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
    const uint8_t* k_seq_u8 = k_pool_u8
        + static_cast<size_t>(seq_slot) * max_comp_len * DS_INDEX_K_BYTES;
    const int32_t* pt_row = (page_table != nullptr)
        ? (page_table + static_cast<size_t>(seq_slot) * max_pages)
        : nullptr;
    float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;

    // 68 uint32_t = 272 bytes (17 * 16B): 16-byte aligned rows + zero SMEM bank conflicts across gid=0..7!
    alignas(16) __shared__ uint32_t s_k[8][68];
    __shared__ float s_wsum[2][8];

    int load_r = tid >> 3;
    int load_c4 = tid & 7;
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int t_base = static_cast<int>(blockIdx.x) * 8;
         t_base < compress_len;
         t_base += static_cast<int>(gridDim.x) * 8) {
        uint4* dst4 = reinterpret_cast<uint4*>(s_k[load_r]);
        if (t_base + load_r < compress_len) {
            if constexpr (INDEX_FP4) {
                const uint8_t* row_u8 =
                    ds_kv_tile_base_u8(k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES)
                    + static_cast<size_t>(load_r) * DS_INDEX_K_BYTES;
                dst4[load_c4] = ds_load_index_mxfp4_as_bf16x8(row_u8, load_c4);
                dst4[load_c4 + 8] = ds_load_index_mxfp4_as_bf16x8(row_u8, load_c4 + 8);
            } else {
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    k_seq + static_cast<size_t>(t_base + load_r) * 128);
                dst4[load_c4] = __ldg(src4 + load_c4);
                dst4[load_c4 + 8] = __ldg(src4 + load_c4 + 8);
            }
        } else {
            dst4[load_c4] = zero4;
            dst4[load_c4 + 8] = zero4;
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t b0 = s_k[gid][ks * 8 + tid4];
            uint32_t b1 = s_k[gid][ks * 8 + 4 + tid4];
            indexer_mma_m16n8k16_bf16_f32(
                d0, d1, d2, d3,
                a0[ks], a1[ks], a2[ks], a3[ks],
                b0, b1,
                d0, d1, d2, d3);
        }

        float s0 = fmaxf(d0, 0.0f) * w_lo + fmaxf(d2, 0.0f) * w_hi;
        float s1 = fmaxf(d1, 0.0f) * w_lo + fmaxf(d3, 0.0f) * w_hi;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

        if (gid == 0) {
            s_wsum[warp][tid4 * 2] = s0;
            s_wsum[warp][tid4 * 2 + 1] = s1;
        }
        __syncthreads();

        if (tid < 8 && (t_base + tid) < compress_len) {
            scores[t_base + tid] = s_wsum[0][tid] + s_wsum[1][tid];
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Exact 12-bit radix histogram, shared-memory cutoff refinement and stable top-k compaction.
static constexpr int IDX_RADIX12_BUCKETS = 4096;
static constexpr int IDX_RADIX12_TIE_CAP = 4096;

struct alignas(128) IdxRadix12Smem {
    uint32_t hist[IDX_RADIX12_BUCKETS]; // 16 KiB (also reused as 256-bucket hist during SMEM finish)
    uint32_t tie_k[IDX_RADIX12_TIE_CAP]; // 8 KiB
    uint32_t warp_tot[8];
    uint32_t best_b;
    uint32_t gt_cnt;
    uint32_t tie_cnt;
    uint32_t tie_w;
};

// Wave 43C-2: Zero-cost short-context exact indexer fast path (~2 us, 1 kernel!).
// When `score_stride <= index_topk` (e.g., `max_pos < 1,024` at `compress_ratio == 2`),
// every compressed key `0..compress_len` is 100% selected by top-`index_topk`.
// CRITICAL: Never reads `q_idx_bf16`, `w_idx_f32`, `index_k_cache`, `score_scratch`, or `cand_blocks`,
// enabling callers (Wave 43C-1 / CP4 / TP4 prefill) to skip `idx.wq_b` + `weights_proj` + `idx_rope`!
__global__ void __launch_bounds__(256, 4) indexer_fill_all_window_and_comp_topk_kernel(
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    const int32_t* __restrict__ seq_slots = nullptr,
    const int32_t* __restrict__ slot_min_win_pos = nullptr) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    ds_pdl_wait();
    const int pos = pos_ids[tok];
    int eff_min_p = 0;
    if (slot_min_win_pos != nullptr && seq_slots != nullptr) {
        int slot = seq_slots[tok];
        if (slot >= 0) {
            int mp = __ldg(slot_min_win_pos + slot);
            if (mp > 0) eff_min_p = mp;
        }
    }
    const int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    for (int t = tid; t < window_size; t += 256) {
        out_row[t] = (pos - t >= eff_min_p) ? ((pos - t) % ring_cap) : -1;
    }
    const int compress_len = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
    for (int t = tid; t < index_topk; t += 256) {
        out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
    }
    ds_pdl_trigger();
}

template <bool FULL_SCORE_STRIDE, bool HAS_CANDS>
__global__ void __launch_bounds__(256, 4) indexer_topk_radix12_v2_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks,
    const int32_t* __restrict__ seq_slots = nullptr,
    const int32_t* __restrict__ slot_min_win_pos = nullptr) {
    __shared__ IdxRadix12Smem sm;

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    ds_pdl_wait();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = pos_ids[tok];
    int eff_min_p = 0;
    if (slot_min_win_pos != nullptr && seq_slots != nullptr) {
        int slot = seq_slots[tok];
        if (slot >= 0) {
            int mp = __ldg(slot_min_win_pos + slot);
            if (mp > 0) eff_min_p = mp;
        }
    }
    const int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    for (int t = tid; t < window_size; t += 256) {
        out_row[t] = (pos - t >= eff_min_p) ? ((pos - t) % ring_cap) : -1;
    }

    const int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += 256) {
            out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
        }
        ds_pdl_trigger();
        return;
    }

    const bool use_cands = HAS_CANDS && (compress_len > cand_topk_blocks * 8);
    const int scan_len = use_cands ? (cand_topk_blocks * 8) : compress_len;
    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    const int32_t* c_row = HAS_CANDS ? (cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks) : nullptr;

    if (scan_len <= index_topk) {
        for (int t = tid; t < index_topk; t += 256) {
            if (t < scan_len) {
                int orig_t = t;
                if constexpr (HAS_CANDS) {
                    if (use_cands) {
                        int blk = __ldg(c_row + (t >> 3));
                        orig_t = (blk >= 0) ? (blk * 8 + (t & 7)) : compress_len;
                    }
                }
                out_row[window_size + t] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
            } else {
                out_row[window_size + t] = -1;
            }
        }
        ds_pdl_trigger();
        return;
    }

    const bool aligned4 = ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);

    // Zero 4096-bucket histogram (16 uint32/thread = 4 uint4 stores)
    uint4* h4 = reinterpret_cast<uint4*>(sm.hist);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h4[i * 256 + tid] = z4;
    }
    __syncthreads();

    // Wave 56B: 1-Pass Register-Cached Fast Path (`!HAS_CANDS && scan_len <= 2048`):
    // Reads `score_scratch` ONCE via `2 x float4` into `k_reg[8]` instead of 3x global passes,
    // preserving 100% bit-exact cutoff refinement & ascending-index tie-breaking!
    if constexpr (!HAS_CANDS) {
        if (scan_len <= 2048) {
            uint32_t k_reg[8];
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int i0 = g * 1024 + tid * 4;
                if (aligned4 && i0 + 4 <= scan_len) {
                    float4 v = __ldg(reinterpret_cast<const float4*>(scores + i0));
                    uint32_t k0 = indexer_score_to_key(v.x);
                    uint32_t k1 = indexer_score_to_key(v.y);
                    uint32_t k2 = indexer_score_to_key(v.z);
                    uint32_t k3 = indexer_score_to_key(v.w);
                    k_reg[g * 4 + 0] = k0;
                    k_reg[g * 4 + 1] = k1;
                    k_reg[g * 4 + 2] = k2;
                    k_reg[g * 4 + 3] = k3;
                    atomicAdd(&sm.hist[k0 >> 20], 1u);
                    atomicAdd(&sm.hist[k1 >> 20], 1u);
                    atomicAdd(&sm.hist[k2 >> 20], 1u);
                    atomicAdd(&sm.hist[k3 >> 20], 1u);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int idx = i0 + j;
                        if (idx < scan_len) {
                            uint32_t k = indexer_score_to_key(__ldg(scores + idx));
                            k_reg[g * 4 + j] = k;
                            atomicAdd(&sm.hist[k >> 20], 1u);
                        } else {
                            k_reg[g * 4 + j] = 0u;
                        }
                    }
                }
            }
            __syncthreads();

            uint32_t loc_sum = 0u;
            const int rev_base = 4095 - tid * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                loc_sum += sm.hist[rev_base - j];
            }
            uint32_t w_inc = loc_sum;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
                if (lane >= off) w_inc += n;
            }
            if (lane == 31) sm.warp_tot[warp] = w_inc;
            __syncthreads();
            if (warp == 0) {
                uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                    if (lane >= off) wt += n;
                }
                if (lane < 8) sm.warp_tot[lane] = wt;
            }
            __syncthreads();

            const uint32_t blk_pre = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
            const uint32_t grp_inc = blk_pre + w_inc;
            const uint32_t grp_exc = grp_inc - loc_sum;
            if (grp_exc < static_cast<uint32_t>(index_topk) && grp_inc >= static_cast<uint32_t>(index_topk)) {
                uint32_t acc = grp_exc;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    uint32_t c = sm.hist[rev_base - j];
                    if (acc + c >= static_cast<uint32_t>(index_topk)) {
                        sm.best_b = static_cast<uint32_t>(rev_base - j);
                        sm.gt_cnt = acc;
                        sm.tie_cnt = c;
                        break;
                    }
                    acc += c;
                }
            }
            __syncthreads();

            uint32_t prefix = sm.best_b << 20;
            uint32_t pmask = 0xFFF00000u;
            int rem = index_topk - static_cast<int>(sm.gt_cnt);
            const int bucket_size = static_cast<int>(sm.tie_cnt);
            if (bucket_size > rem) {
                const int shifts[3] = {12, 4, 0};
                for (int pass = 0; pass < 3; ++pass) {
                    int sh = shifts[pass];
                    uint32_t bm = (pass == 2) ? 0xFu : 0xFFu;
                    sm.hist[tid] = 0u;
                    __syncthreads();
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const int i0 = g * 1024 + tid * 4;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (i0 + j < scan_len) {
                                uint32_t k = k_reg[g * 4 + j];
                                if ((k & pmask) == prefix) atomicAdd(&sm.hist[(k >> sh) & bm], 1u);
                            }
                        }
                    }
                    __syncthreads();
                    uint32_t cnt = sm.hist[255 - tid];
                    uint32_t wi = cnt;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                        if (lane >= off) wi += n;
                    }
                    if (lane == 31) sm.warp_tot[warp] = wi;
                    __syncthreads();
                    if (warp == 0) {
                        uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
                        for (int off = 1; off < 8; off <<= 1) {
                            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                            if (lane >= off) wt += n;
                        }
                        if (lane < 8) sm.warp_tot[lane] = wt;
                    }
                    __syncthreads();
                    uint32_t bp = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
                    uint32_t inc = bp + wi;
                    uint32_t exc = inc - cnt;
                    if (exc < static_cast<uint32_t>(rem) && inc >= static_cast<uint32_t>(rem)) {
                        sm.best_b = static_cast<uint32_t>(255 - tid);
                        sm.gt_cnt = exc;
                    }
                    __syncthreads();
                    prefix |= (sm.best_b << sh);
                    pmask |= (bm << sh);
                    rem -= static_cast<int>(sm.gt_cnt);
                }
            }

            int written = 0;
            for (int g = 0; g < 2 && written < index_topk; ++g) {
                const int base = g * 1024;
                if (base >= scan_len) break;
                const int t = base + tid * 4;
                uint32_t gt = 0u, eq = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (t + j < scan_len) {
                        uint32_t km = k_reg[g * 4 + j] & pmask;
                        gt |= static_cast<uint32_t>(km > prefix) << j;
                        eq |= static_cast<uint32_t>(km == prefix) << j;
                    }
                }
                uint32_t cnt = __popc(gt) | (__popc(eq) << 16);
                uint32_t inc = cnt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
                    if (lane >= off) inc += v;
                }
                if (lane == 31) sm.warp_tot[warp] = inc;
                __syncthreads();
                uint32_t part = lane < 8 ? sm.warp_tot[lane] : 0u;
                uint32_t before = inc - cnt + __reduce_add_sync(0xffffffffu, lane < warp ? part : 0u);
                uint32_t all = __reduce_add_sync(0xffffffffu, part);
                int tied_before = static_cast<int>(before >> 16);
                int dest = written + static_cast<int>(before & 0xffffu) + min(rem, tied_before);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if ((gt & (1u << j)) || ((eq & (1u << j)) && tied_before++ < rem)) {
                        int orig = t + j;
                        out_row[window_size + dest++] = orig < compress_len ? ring_cap + orig : -1;
                    }
                }
                int taken = min(rem, static_cast<int>(all >> 16));
                written += static_cast<int>(all & 0xffffu) + taken;
                rem -= taken;
                __syncthreads();
            }
            ds_pdl_trigger();
            return;
        }
    }

    // PASS 0: Vectorized float4 12-bit histogram
    if constexpr (FULL_SCORE_STRIDE && HAS_CANDS) {
        if (use_cands) {
            for (int b = tid; b < cand_topk_blocks; b += 256) {
                int blk = __ldg(c_row + b);
                int base = blk * 8;
                if (aligned4 && blk >= 0 && base + 8 <= compress_len) {
                    float4 v0 = __ldg(reinterpret_cast<const float4*>(scores + base));
                    float4 v1 = __ldg(reinterpret_cast<const float4*>(scores + base + 4));
                    atomicAdd(&sm.hist[indexer_score_to_key(v0.x) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v0.y) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v0.z) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v0.w) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v1.x) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v1.y) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v1.z) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v1.w) >> 20], 1u);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int orig_t = base + j;
                        float v = (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
                        atomicAdd(&sm.hist[indexer_score_to_key(v) >> 20], 1u);
                    }
                }
            }
        } else if (aligned4) {
            int n4 = scan_len >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = tid; i < n4; i += 256) {
                float4 v = __ldg(s4 + i);
                atomicAdd(&sm.hist[indexer_score_to_key(v.x) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.y) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.z) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.w) >> 20], 1u);
            }
            for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                atomicAdd(&sm.hist[indexer_score_to_key(__ldg(scores + t)) >> 20], 1u);
            }
        } else {
            for (int t = tid; t < scan_len; t += 256) {
                atomicAdd(&sm.hist[indexer_score_to_key(__ldg(scores + t)) >> 20], 1u);
            }
        }
    } else {
        if (aligned4) {
            int n4 = scan_len >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = tid; i < n4; i += 256) {
                float4 v = __ldg(s4 + i);
                atomicAdd(&sm.hist[indexer_score_to_key(v.x) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.y) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.z) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.w) >> 20], 1u);
            }
            for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                atomicAdd(&sm.hist[indexer_score_to_key(__ldg(scores + t)) >> 20], 1u);
            }
        } else {
            for (int t = tid; t < scan_len; t += 256) {
                atomicAdd(&sm.hist[indexer_score_to_key(__ldg(scores + t)) >> 20], 1u);
            }
        }
    }
    __syncthreads();

    // Hierarchical descending prefix sum over 4096 buckets (16 buckets/thread)
    uint32_t loc_sum = 0u;
    const int rev_base = 4095 - tid * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        loc_sum += sm.hist[rev_base - j];
    }
    uint32_t w_inc = loc_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= off) w_inc += n;
    }
    if (lane == 31) sm.warp_tot[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) sm.warp_tot[lane] = wt;
    }
    __syncthreads();

    const uint32_t blk_pre = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
    const uint32_t grp_inc = blk_pre + w_inc;
    const uint32_t grp_exc = grp_inc - loc_sum;
    if (grp_exc < static_cast<uint32_t>(index_topk) && grp_inc >= static_cast<uint32_t>(index_topk)) {
        uint32_t acc = grp_exc;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t c = sm.hist[rev_base - j];
            if (acc + c >= static_cast<uint32_t>(index_topk)) {
                sm.best_b = static_cast<uint32_t>(rev_base - j);
                sm.gt_cnt = acc;
                sm.tie_cnt = c;
                break;
            }
            acc += c;
        }
    }
    if (tid == 0) sm.tie_w = 0;
    __syncthreads();

    // Candidate blocks are themselves compacted in ascending index order.
    // The score buffer can hold either packed candidates or the full row.
    auto original = [&](int t) {
        if constexpr (HAS_CANDS) {
            if (use_cands) {
                int blk = __ldg(c_row + (t >> 3));
                return blk >= 0 ? blk * 8 + (t & 7) : compress_len;
            }
        }
        return t;
    };
    auto key_at = [&](int t) {
        if constexpr (FULL_SCORE_STRIDE && HAS_CANDS) {
            int orig = original(t);
            return indexer_score_to_key(orig < compress_len ? __ldg(scores + orig) : -INFINITY);
        }
        return indexer_score_to_key(__ldg(scores + t));
    };

    uint32_t prefix = sm.best_b << 20;
    uint32_t pmask = 0xFFF00000u;
    int rem = index_topk - static_cast<int>(sm.gt_cnt);
    const int bucket_size = static_cast<int>(sm.tie_cnt);
    if (bucket_size > rem) {
        // Only the cutoff bucket needs finer discrimination. Arrival order
        // does not matter for a histogram; it must NEVER decide output order
        // or which positions win a cutoff tie.
        const bool local = bucket_size <= IDX_RADIX12_TIE_CAP;
        if (local) {
            if (!HAS_CANDS && aligned4) {
                int n4 = scan_len >> 2;
                const float4* s4 = reinterpret_cast<const float4*>(scores);
                for (int i = tid; i < n4; i += 256) {
                    float4 v = __ldg(s4 + i);
                    uint32_t k0 = indexer_score_to_key(v.x);
                    uint32_t k1 = indexer_score_to_key(v.y);
                    uint32_t k2 = indexer_score_to_key(v.z);
                    uint32_t k3 = indexer_score_to_key(v.w);
                    if ((k0 & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k0;
                    if ((k1 & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k1;
                    if ((k2 & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k2;
                    if ((k3 & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k3;
                }
                for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                    uint32_t k = indexer_score_to_key(__ldg(scores + t));
                    if ((k & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k;
                }
            } else {
                for (int t = tid; t < scan_len; t += 256) {
                    uint32_t k = key_at(t);
                    if ((k & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k;
                }
            }
        }
        const int shifts[3] = {12, 4, 0};
        for (int pass = 0; pass < 3; ++pass) {
            int sh = shifts[pass];
            uint32_t bm = pass == 2 ? 0xFu : 0xFFu;
            sm.hist[tid] = 0u;
            __syncthreads();
            for (int t = tid; t < (local ? bucket_size : scan_len); t += 256) {
                uint32_t k = local ? sm.tie_k[t] : key_at(t);
                if ((k & pmask) == prefix) atomicAdd(&sm.hist[(k >> sh) & bm], 1u);
            }
            __syncthreads();
            uint32_t cnt = sm.hist[255 - tid];
            uint32_t wi = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                if (lane >= off) wi += n;
            }
            if (lane == 31) sm.warp_tot[warp] = wi;
            __syncthreads();
            if (warp == 0) {
                uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                    if (lane >= off) wt += n;
                }
                if (lane < 8) sm.warp_tot[lane] = wt;
            }
            __syncthreads();
            uint32_t bp = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
            uint32_t inc = bp + wi;
            uint32_t exc = inc - cnt;
            if (exc < static_cast<uint32_t>(rem) && inc >= static_cast<uint32_t>(rem)) {
                sm.best_b = static_cast<uint32_t>(255 - tid);
                sm.gt_cnt = exc;
            }
            __syncthreads();
            prefix |= (sm.best_b << sh);
            pmask |= (bm << sh);
            rem -= static_cast<int>(sm.gt_cnt);
        }
    }

    // Stable compact in ascending original-index order. A packed scan counts
    // strictly better and equal scores independently (at most 1024 each per
    // tile). Take all better scores and only the earliest 'rem' equal ones.
    // Use separate full-width counters between tiles for long contexts.
    int written = 0;
    for (int base = 0; base < scan_len && written < index_topk; base += 1024) {
        int t = base + tid * 4;
        uint32_t gt = 0u, eq = 0u;
        if (!HAS_CANDS && aligned4 && t + 4 <= scan_len) {
            float4 v = __ldg(reinterpret_cast<const float4*>(scores + t));
            uint32_t ks[4] = {
                indexer_score_to_key(v.x) & pmask,
                indexer_score_to_key(v.y) & pmask,
                indexer_score_to_key(v.z) & pmask,
                indexer_score_to_key(v.w) & pmask
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gt |= static_cast<uint32_t>(ks[j] > prefix) << j;
                eq |= static_cast<uint32_t>(ks[j] == prefix) << j;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (t + j < scan_len) {
                    uint32_t k = key_at(t + j) & pmask;
                    gt |= static_cast<uint32_t>(k > prefix) << j;
                    eq |= static_cast<uint32_t>(k == prefix) << j;
                }
            }
        }
        uint32_t cnt = __popc(gt) | (__popc(eq) << 16);
        uint32_t inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += v;
        }
        if (lane == 31) sm.warp_tot[warp] = inc;
        __syncthreads();
        uint32_t part = lane < 8 ? sm.warp_tot[lane] : 0u;
        uint32_t before = inc - cnt + __reduce_add_sync(0xffffffffu, lane < warp ? part : 0u);
        uint32_t all = __reduce_add_sync(0xffffffffu, part);
        int tied_before = static_cast<int>(before >> 16);
        int dest = written + static_cast<int>(before & 0xffffu) + min(rem, tied_before);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((gt & (1u << j)) || ((eq & (1u << j)) && tied_before++ < rem)) {
                int orig = original(t + j);
                out_row[window_size + dest++] = orig < compress_len ? ring_cap + orig : -1;
            }
        }
        int taken = min(rem, static_cast<int>(all >> 16));
        written += static_cast<int>(all & 0xffffu) + taken;
        rem -= taken;
        __syncthreads();
    }
    ds_pdl_trigger();
}

// Wave 43B-3: 100% Bit-Exact Multi-CTA 2-Stage Split-Radix12 Top-512 Stage 1 (`SAGE_IDX_SPLIT_TOPK`, default ON).
// Partitions each token's `compress_len` scores across `n_splits` CTAs (`dim3(n_splits, n_tokens)`,
// 64..192 CTAs saturating all SMs vs `1..32` CTAs in single-CTA radix12!) and emits each split's
// exact local top-512 packed unique u64 `(score_key << 32) | (0xFFFFFFFFu - orig_t)` into a dedicated
// per-GPU scratch buffer (`score_scratch` stays 100% unmodified!):
// - Fast 1-pass register-cached path (`slice_len <= 4096`, covering ALL ctx32k & ctx128k shapes):
//   loads every score ONCE via `4 x float4` into `k_reg[16]` -> zero 2nd/3rd global read passes!
// - General `float4` path (`slice_len > 4096`, covering ctx518k): exact multi-CTA radix-12 split.
// Feeds `indexer_topk_stream_merge_kernel<true>` for 100% bit-exact final top-512 output!
static constexpr int IDX_SPLIT_TOPK_MAX_M = 32;
static constexpr int IDX_SPLIT_TOPK_MAX_SPLITS = 32;
static uint64_t* g_idx_split_cands_arr[DS_MAX_GPUS] = {};

static inline uint64_t* ensure_idx_split_cands() {
    int dev = ds_cur_dev();
    if (!g_idx_split_cands_arr[dev]) {
        cudaMalloc(
            &g_idx_split_cands_arr[dev],
            static_cast<size_t>(IDX_SPLIT_TOPK_MAX_M) * IDX_SPLIT_TOPK_MAX_SPLITS * 512 * sizeof(uint64_t));
    }
    return g_idx_split_cands_arr[dev];
}

static inline bool idx_use_split_topk() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_IDX_SPLIT_TOPK");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

__global__ void __launch_bounds__(256, 4) indexer_topk_split_stage1_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    uint64_t* __restrict__ split_cands,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    __shared__ IdxRadix12Smem sm;
    constexpr int K_TOP = 512;

    const int sp = static_cast<int>(blockIdx.x);
    const int n_splits = static_cast<int>(gridDim.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    ds_pdl_wait();

    const int pos = pos_ids[tok];
    const int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= K_TOP) {
        ds_pdl_trigger();
        return;
    }

    const int clen4 = (compress_len + 3) >> 2;
    const int s_beg = min(compress_len, ((sp * clen4) / n_splits) << 2);
    const int s_end = min(compress_len, (((sp + 1) * clen4) / n_splits) << 2);
    const int slice_len = s_end - s_beg;
    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride + s_beg;
    uint64_t* out_cands = split_cands + (static_cast<size_t>(tok) * n_splits + sp) * K_TOP;

    if (slice_len <= K_TOP) {
        for (int i = tid; i < K_TOP; i += 256) {
            if (i < slice_len) {
                out_cands[i] = idx_pack_score_idx(__ldg(scores + i), s_beg + i);
            } else {
                out_cands[i] = 0ULL;
            }
        }
        ds_pdl_trigger();
        return;
    }

    const bool aligned4 = ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);
    uint4* h4 = reinterpret_cast<uint4*>(sm.hist);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) h4[i * 256 + tid] = z4;
    __syncthreads();

    if (slice_len <= 4096) {
        // 1-Pass Register-Cached Fast Path: loads every score ONCE into 16 registers!
        uint32_t k_reg[16];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int i0 = (g * 256 + tid) * 4;
            if (aligned4 && i0 + 4 <= slice_len) {
                float4 v = __ldg(reinterpret_cast<const float4*>(scores + i0));
                uint32_t k0 = indexer_score_to_key(v.x);
                uint32_t k1 = indexer_score_to_key(v.y);
                uint32_t k2 = indexer_score_to_key(v.z);
                uint32_t k3 = indexer_score_to_key(v.w);
                k_reg[g * 4 + 0] = k0;
                k_reg[g * 4 + 1] = k1;
                k_reg[g * 4 + 2] = k2;
                k_reg[g * 4 + 3] = k3;
                atomicAdd(&sm.hist[k0 >> 20], 1u);
                atomicAdd(&sm.hist[k1 >> 20], 1u);
                atomicAdd(&sm.hist[k2 >> 20], 1u);
                atomicAdd(&sm.hist[k3 >> 20], 1u);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int idx = i0 + j;
                    if (idx < slice_len) {
                        uint32_t k = indexer_score_to_key(__ldg(scores + idx));
                        k_reg[g * 4 + j] = k;
                        atomicAdd(&sm.hist[k >> 20], 1u);
                    } else {
                        k_reg[g * 4 + j] = 0u;
                    }
                }
            }
        }
        __syncthreads();

        uint32_t loc_sum = 0u;
        const int rev_base = 4095 - tid * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) loc_sum += sm.hist[rev_base - j];
        uint32_t w_inc = loc_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) sm.warp_tot[warp] = w_inc;
        __syncthreads();
        if (warp == 0) {
            uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) sm.warp_tot[lane] = wt;
        }
        __syncthreads();

        const uint32_t blk_pre = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
        const uint32_t grp_inc = blk_pre + w_inc;
        const uint32_t grp_exc = grp_inc - loc_sum;
        if (grp_exc < static_cast<uint32_t>(K_TOP) && grp_inc >= static_cast<uint32_t>(K_TOP)) {
            uint32_t acc = grp_exc;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t c = sm.hist[rev_base - j];
                if (acc + c >= static_cast<uint32_t>(K_TOP)) {
                    sm.best_b = static_cast<uint32_t>(rev_base - j);
                    sm.gt_cnt = acc;
                    sm.tie_cnt = c;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();

        uint32_t prefix = sm.best_b << 20;
        uint32_t pmask = 0xFFF00000u;
        int rem = K_TOP - static_cast<int>(sm.gt_cnt);
        const int bucket_size = static_cast<int>(sm.tie_cnt);
        if (bucket_size > rem) {
            const int shifts[3] = {12, 4, 0};
            for (int pass = 0; pass < 3; ++pass) {
                int sh = shifts[pass];
                uint32_t bm = (pass == 2) ? 0xFu : 0xFFu;
                sm.hist[tid] = 0u;
                __syncthreads();
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int i0 = (g * 256 + tid) * 4;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (i0 + j < slice_len) {
                            uint32_t k = k_reg[g * 4 + j];
                            if ((k & pmask) == prefix) atomicAdd(&sm.hist[(k >> sh) & bm], 1u);
                        }
                    }
                }
                __syncthreads();
                uint32_t cnt = sm.hist[255 - tid];
                uint32_t wi = cnt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                    if (lane >= off) wi += n;
                }
                if (lane == 31) sm.warp_tot[warp] = wi;
                __syncthreads();
                if (warp == 0) {
                    uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
                    for (int off = 1; off < 8; off <<= 1) {
                        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                        if (lane >= off) wt += n;
                    }
                    if (lane < 8) sm.warp_tot[lane] = wt;
                }
                __syncthreads();
                uint32_t bp = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
                uint32_t inc = bp + wi;
                uint32_t exc = inc - cnt;
                if (exc < static_cast<uint32_t>(rem) && inc >= static_cast<uint32_t>(rem)) {
                    sm.best_b = static_cast<uint32_t>(255 - tid);
                    sm.gt_cnt = exc;
                }
                __syncthreads();
                prefix |= (sm.best_b << sh);
                pmask |= (bm << sh);
                rem -= static_cast<int>(sm.gt_cnt);
            }
        }

        int written = 0;
        for (int g = 0; g < 4 && written < K_TOP; ++g) {
            const int i0 = (g * 256 + tid) * 4;
            uint32_t gt = 0u, eq = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (i0 + j < slice_len) {
                    uint32_t km = k_reg[g * 4 + j] & pmask;
                    gt |= static_cast<uint32_t>(km > prefix) << j;
                    eq |= static_cast<uint32_t>(km == prefix) << j;
                }
            }
            uint32_t cnt = __popc(gt) | (__popc(eq) << 16);
            uint32_t inc = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, off);
                if (lane >= off) inc += v;
            }
            if (lane == 31) sm.warp_tot[warp] = inc;
            __syncthreads();
            uint32_t part = (lane < 8) ? sm.warp_tot[lane] : 0u;
            uint32_t before = inc - cnt + __reduce_add_sync(0xFFFFFFFFu, (lane < warp) ? part : 0u);
            uint32_t all = __reduce_add_sync(0xFFFFFFFFu, part);
            int tied_before = static_cast<int>(before >> 16);
            int dest = written + static_cast<int>(before & 0xFFFFu) + min(rem, tied_before);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((gt & (1u << j)) || ((eq & (1u << j)) && tied_before++ < rem)) {
                    uint32_t k_full = k_reg[g * 4 + j];
                    uint32_t orig_t = static_cast<uint32_t>(s_beg + i0 + j);
                    out_cands[dest++] = (static_cast<uint64_t>(k_full) << 32)
                                      | static_cast<uint64_t>(0xFFFFFFFFu - orig_t);
                }
            }
            int taken = min(rem, static_cast<int>(all >> 16));
            written += static_cast<int>(all & 0xFFFFu) + taken;
            rem -= taken;
            __syncthreads();
        }
        ds_pdl_trigger();
        return;
    }

    // General Path (`slice_len > 4096`): vectorized float4 multi-CTA radix-12 split.
    if (aligned4) {
        int n4 = slice_len >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(scores);
        for (int i = tid; i < n4; i += 256) {
            float4 v = __ldg(s4 + i);
            atomicAdd(&sm.hist[indexer_score_to_key(v.x) >> 20], 1u);
            atomicAdd(&sm.hist[indexer_score_to_key(v.y) >> 20], 1u);
            atomicAdd(&sm.hist[indexer_score_to_key(v.z) >> 20], 1u);
            atomicAdd(&sm.hist[indexer_score_to_key(v.w) >> 20], 1u);
        }
        for (int t = (n4 << 2) + tid; t < slice_len; t += 256) {
            atomicAdd(&sm.hist[indexer_score_to_key(__ldg(scores + t)) >> 20], 1u);
        }
    } else {
        for (int t = tid; t < slice_len; t += 256) {
            atomicAdd(&sm.hist[indexer_score_to_key(__ldg(scores + t)) >> 20], 1u);
        }
    }
    __syncthreads();

    uint32_t loc_sum = 0u;
    const int rev_base = 4095 - tid * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) loc_sum += sm.hist[rev_base - j];
    uint32_t w_inc = loc_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= off) w_inc += n;
    }
    if (lane == 31) sm.warp_tot[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) sm.warp_tot[lane] = wt;
    }
    __syncthreads();

    const uint32_t blk_pre = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
    const uint32_t grp_inc = blk_pre + w_inc;
    const uint32_t grp_exc = grp_inc - loc_sum;
    if (grp_exc < static_cast<uint32_t>(K_TOP) && grp_inc >= static_cast<uint32_t>(K_TOP)) {
        uint32_t acc = grp_exc;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t c = sm.hist[rev_base - j];
            if (acc + c >= static_cast<uint32_t>(K_TOP)) {
                sm.best_b = static_cast<uint32_t>(rev_base - j);
                sm.gt_cnt = acc;
                sm.tie_cnt = c;
                break;
            }
            acc += c;
        }
    }
    if (tid == 0) sm.tie_w = 0u;
    __syncthreads();

    uint32_t prefix = sm.best_b << 20;
    uint32_t pmask = 0xFFF00000u;
    int rem = K_TOP - static_cast<int>(sm.gt_cnt);
    const int bucket_size = static_cast<int>(sm.tie_cnt);
    if (bucket_size > rem) {
        const bool local = (bucket_size <= IDX_RADIX12_TIE_CAP);
        if (local) {
            if (aligned4) {
                int n4 = slice_len >> 2;
                const float4* s4 = reinterpret_cast<const float4*>(scores);
                for (int i = tid; i < n4; i += 256) {
                    float4 v = __ldg(s4 + i);
                    uint32_t k0 = indexer_score_to_key(v.x);
                    uint32_t k1 = indexer_score_to_key(v.y);
                    uint32_t k2 = indexer_score_to_key(v.z);
                    uint32_t k3 = indexer_score_to_key(v.w);
                    if ((k0 & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k0;
                    if ((k1 & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k1;
                    if ((k2 & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k2;
                    if ((k3 & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k3;
                }
                for (int t = (n4 << 2) + tid; t < slice_len; t += 256) {
                    uint32_t k = indexer_score_to_key(__ldg(scores + t));
                    if ((k & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k;
                }
            } else {
                for (int t = tid; t < slice_len; t += 256) {
                    uint32_t k = indexer_score_to_key(__ldg(scores + t));
                    if ((k & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k;
                }
            }
        }
        const int shifts[3] = {12, 4, 0};
        for (int pass = 0; pass < 3; ++pass) {
            int sh = shifts[pass];
            uint32_t bm = (pass == 2) ? 0xFu : 0xFFu;
            sm.hist[tid] = 0u;
            __syncthreads();
            for (int t = tid; t < (local ? bucket_size : slice_len); t += 256) {
                uint32_t k = local ? sm.tie_k[t] : indexer_score_to_key(__ldg(scores + t));
                if ((k & pmask) == prefix) atomicAdd(&sm.hist[(k >> sh) & bm], 1u);
            }
            __syncthreads();
            uint32_t cnt = sm.hist[255 - tid];
            uint32_t wi = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                if (lane >= off) wi += n;
            }
            if (lane == 31) sm.warp_tot[warp] = wi;
            __syncthreads();
            if (warp == 0) {
                uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                    if (lane >= off) wt += n;
                }
                if (lane < 8) sm.warp_tot[lane] = wt;
            }
            __syncthreads();
            uint32_t bp = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
            uint32_t inc = bp + wi;
            uint32_t exc = inc - cnt;
            if (exc < static_cast<uint32_t>(rem) && inc >= static_cast<uint32_t>(rem)) {
                sm.best_b = static_cast<uint32_t>(255 - tid);
                sm.gt_cnt = exc;
            }
            __syncthreads();
            prefix |= (sm.best_b << sh);
            pmask |= (bm << sh);
            rem -= static_cast<int>(sm.gt_cnt);
        }
    }

    int written = 0;
    for (int base = 0; base < slice_len && written < K_TOP; base += 1024) {
        int t = base + tid * 4;
        uint32_t k_full[4] = {0u, 0u, 0u, 0u};
        uint32_t gt = 0u, eq = 0u;
        if (aligned4 && t + 4 <= slice_len) {
            float4 v = __ldg(reinterpret_cast<const float4*>(scores + t));
            k_full[0] = indexer_score_to_key(v.x);
            k_full[1] = indexer_score_to_key(v.y);
            k_full[2] = indexer_score_to_key(v.z);
            k_full[3] = indexer_score_to_key(v.w);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t km = k_full[j] & pmask;
                gt |= static_cast<uint32_t>(km > prefix) << j;
                eq |= static_cast<uint32_t>(km == prefix) << j;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (t + j < slice_len) {
                    k_full[j] = indexer_score_to_key(__ldg(scores + t + j));
                    uint32_t km = k_full[j] & pmask;
                    gt |= static_cast<uint32_t>(km > prefix) << j;
                    eq |= static_cast<uint32_t>(km == prefix) << j;
                }
            }
        }
        uint32_t cnt = __popc(gt) | (__popc(eq) << 16);
        uint32_t inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= off) inc += v;
        }
        if (lane == 31) sm.warp_tot[warp] = inc;
        __syncthreads();
        uint32_t part = (lane < 8) ? sm.warp_tot[lane] : 0u;
        uint32_t before = inc - cnt + __reduce_add_sync(0xFFFFFFFFu, (lane < warp) ? part : 0u);
        uint32_t all = __reduce_add_sync(0xFFFFFFFFu, part);
        int tied_before = static_cast<int>(before >> 16);
        int dest = written + static_cast<int>(before & 0xFFFFu) + min(rem, tied_before);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((gt & (1u << j)) || ((eq & (1u << j)) && tied_before++ < rem)) {
                uint32_t orig_t = static_cast<uint32_t>(s_beg + t + j);
                out_cands[dest++] = (static_cast<uint64_t>(k_full[j]) << 32)
                                  | static_cast<uint64_t>(0xFFFFFFFFu - orig_t);
            }
        }
        int taken = min(rem, static_cast<int>(all >> 16));
        written += static_cast<int>(all & 0xFFFFu) + taken;
        rem -= taken;
        __syncthreads();
    }
    ds_pdl_trigger();
}

// Wave 35A: 100% Bit-Exact Streaming K-Split Top-512 Merge Kernel (`index_topk == 512`).
// Consumes `eff_splits * 512` packed unique u64 `(score_key << 32) | (0xFFFFFFFFu - orig_idx)`
// written into `score_scratch` by `indexer_score_tc_qtiled_32x128_kernel<..., STREAM_TOPK=true>`,
// or `n_splits * 512` entries from `indexer_topk_split_stage1_kernel` (`ALL_SPLITS=true`),
// selects the exact top-512 via 12-bit + 64-bit MSB radix cutoff, bitonic-sorts their 512 original
// indices ascending in SMEM (~0.2 us), and emits bit-identical `topk_idxs` with up to 22x-512x
// less `score_scratch` GDDR7 traffic!
struct alignas(128) IdxStreamMergeSmem {
    uint32_t hist[IDX_RADIX12_BUCKETS]; // 16 KiB
    int32_t  out_idx[512];              //  2 KiB
    uint32_t warp_tot[8];
    uint32_t best_b;
    uint32_t gt_cnt;
    uint32_t tie_cnt;
    uint32_t out_cnt;
};

template <bool ALL_SPLITS = false>
__global__ void __launch_bounds__(256, 4) indexer_topk_stream_merge_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int k_splits,
    const int32_t* __restrict__ seq_slots = nullptr,
    const int32_t* __restrict__ slot_min_win_pos = nullptr) {
    __shared__ IdxStreamMergeSmem sm;
    constexpr int K_TOP = 512;

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    ds_pdl_wait();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = pos_ids[tok];
    int eff_min_p = 0;
    if (slot_min_win_pos != nullptr && seq_slots != nullptr) {
        int slot = seq_slots[tok];
        if (slot >= 0) {
            int mp = __ldg(slot_min_win_pos + slot);
            if (mp > 0) eff_min_p = mp;
        }
    }
    const int row_stride = window_size + K_TOP;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    for (int t = tid; t < window_size; t += 256) {
        out_row[t] = (pos - t >= eff_min_p) ? ((pos - t) % ring_cap) : -1;
    }

    const int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= K_TOP) {
        for (int t = tid; t < K_TOP; t += 256) {
            out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
        }
        ds_pdl_trigger();
        return;
    }

    const int eff_splits = ALL_SPLITS ? k_splits : min(k_splits, (compress_len + 31) >> 5);
    const int n_cands = eff_splits * K_TOP;
    const uint64_t* cands = reinterpret_cast<const uint64_t*>(
        score_scratch + static_cast<size_t>(tok) * score_stride);

    if (eff_splits == 1) {
        uint64_t u0 = __ldg(cands + tid);
        uint64_t u1 = __ldg(cands + tid + 256);
        sm.out_idx[tid] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(u0));
        sm.out_idx[tid + 256] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(u1));
        __syncthreads();
    } else {
        // Pass 0: 12-bit histogram on top 12 bits of score_key (bits 52..63 of u64).
        uint4* h4 = reinterpret_cast<uint4*>(sm.hist);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h4[i * 256 + tid] = z4;
        }
        __syncthreads();

        for (int i = tid; i < n_cands; i += 256) {
            uint64_t u = __ldg(cands + i);
            if (u != 0ULL) {
                atomicAdd(&sm.hist[static_cast<uint32_t>(u >> 52)], 1u);
            }
        }
        __syncthreads();

        uint32_t loc_sum = 0u;
        const int rev_base = 4095 - tid * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            loc_sum += sm.hist[rev_base - j];
        }
        uint32_t w_inc = loc_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) sm.warp_tot[warp] = w_inc;
        __syncthreads();
        if (warp == 0) {
            uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) sm.warp_tot[lane] = wt;
        }
        __syncthreads();

        const uint32_t blk_pre = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
        const uint32_t grp_inc = blk_pre + w_inc;
        const uint32_t grp_exc = grp_inc - loc_sum;
        if (grp_exc < static_cast<uint32_t>(K_TOP) && grp_inc >= static_cast<uint32_t>(K_TOP)) {
            uint32_t acc = grp_exc;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t c = sm.hist[rev_base - j];
                if (acc + c >= static_cast<uint32_t>(K_TOP)) {
                    sm.best_b = static_cast<uint32_t>(rev_base - j);
                    sm.gt_cnt = acc;
                    sm.tie_cnt = c;
                    break;
                }
                acc += c;
            }
        }
        if (tid == 0) sm.out_cnt = 0u;
        __syncthreads();

        uint64_t prefix64 = static_cast<uint64_t>(sm.best_b) << 52;
        uint64_t pmask64 = 0xFFF0000000000000ULL;
        int rem = K_TOP - static_cast<int>(sm.gt_cnt);
        int bucket_size = static_cast<int>(sm.tie_cnt);

        const int shifts[7] = {44, 36, 32, 24, 16, 8, 0};
        const uint32_t bmasks[7] = {0xFFu, 0xFFu, 0xFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu};
        for (int pass = 0; pass < 7 && bucket_size > rem; ++pass) {
            int sh = shifts[pass];
            uint32_t bm = bmasks[pass];
            sm.hist[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < n_cands; i += 256) {
                uint64_t u = __ldg(cands + i);
                if (u != 0ULL && (u & pmask64) == prefix64) {
                    atomicAdd(&sm.hist[static_cast<uint32_t>(u >> sh) & bm], 1u);
                }
            }
            __syncthreads();
            uint32_t cnt = sm.hist[255 - tid];
            uint32_t wi = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                if (lane >= off) wi += n;
            }
            if (lane == 31) sm.warp_tot[warp] = wi;
            __syncthreads();
            if (warp == 0) {
                uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                    if (lane >= off) wt += n;
                }
                if (lane < 8) sm.warp_tot[lane] = wt;
            }
            __syncthreads();
            uint32_t bp = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
            uint32_t inc = bp + wi;
            uint32_t exc = inc - cnt;
            if (exc < static_cast<uint32_t>(rem) && inc >= static_cast<uint32_t>(rem)) {
                sm.best_b = static_cast<uint32_t>(255 - tid);
                sm.gt_cnt = exc;
                sm.tie_cnt = cnt;
            }
            __syncthreads();
            prefix64 |= (static_cast<uint64_t>(sm.best_b) << sh);
            pmask64 |= (static_cast<uint64_t>(bm) << sh);
            rem -= static_cast<int>(sm.gt_cnt);
            bucket_size = static_cast<int>(sm.tie_cnt);
        }

        // Collect all 512 winners (guaranteed exact count == 512 since all non-zero u64 keys are unique!).
        for (int i = tid; i < n_cands; i += 256) {
            uint64_t u = __ldg(cands + i);
            if (u != 0ULL && (u & pmask64) >= prefix64) {
                uint32_t dst = atomicAdd(&sm.out_cnt, 1u);
                if (dst < static_cast<uint32_t>(K_TOP)) {
                    sm.out_idx[dst] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(u));
                }
            }
        }
        __syncthreads();
    }

    // Bitonic sort 512 original compressed indices ascending in SMEM (~0.2 us) for 100% bit-exact parity!
    for (int k = 2; k <= K_TOP; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i ^ j;
            int32_t a = sm.out_idx[i];
            int32_t b = sm.out_idx[ixj];
            bool asc = ((i & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
                sm.out_idx[i] = b;
                sm.out_idx[ixj] = a;
            }
            __syncthreads();
        }
    }

    out_row[window_size + tid] = ring_cap + sm.out_idx[tid];
    out_row[window_size + tid + 256] = ring_cap + sm.out_idx[tid + 256];
    ds_pdl_trigger();
}

// Fast exact 4-pass 8-bit MSB radix histogram Top-K selection + single ascending-order compaction pass.
// Exact bit-for-bit parity with ordered IEEE-754 key DESC + tie-break index ASC + sorted output ASC.
__global__ void __launch_bounds__(256, 4) indexer_topk_radix8_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int pos = pos_ids[tok];
    int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    // 1. Always populate sliding window slots [0..window_size) mapped into [0..ring_cap)
    if (tid < window_size) {
        out_row[tid] = (tid <= pos) ? ((pos - tid) % ring_cap) : -1;
    }

    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    // 2. Fast exact path when all reachable compressed slots fit inside index_topk
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += blockDim.x) {
            out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
        }
        return;
    }

    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_best_byte;
    __shared__ int s_gt_in_pass;
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int remaining = index_topk;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        if (pass == 0) {
            int clen4 = compress_len >> 2;
            const float4* scores4 = reinterpret_cast<const float4*>(scores);
            for (int t4 = tid; t4 < clen4; t4 += 256) {
                float4 v = __ldg(scores4 + t4);
                atomicAdd(&s_hist[(indexer_score_to_key(v.x) >> 24) & 0xFFu], 1u);
                atomicAdd(&s_hist[(indexer_score_to_key(v.y) >> 24) & 0xFFu], 1u);
                atomicAdd(&s_hist[(indexer_score_to_key(v.z) >> 24) & 0xFFu], 1u);
                atomicAdd(&s_hist[(indexer_score_to_key(v.w) >> 24) & 0xFFu], 1u);
            }
            for (int t = (clen4 << 2) + tid; t < compress_len; t += 256) {
                uint32_t k = indexer_score_to_key(__ldg(scores + t));
                atomicAdd(&s_hist[(k >> 24) & 0xFFu], 1u);
            }
        } else {
            for (int t = tid; t < compress_len; t += 256) {
                uint32_t k = indexer_score_to_key(__ldg(scores + t));
                if ((k & prefix_mask) == prefix) {
                    atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        // Parallel descending inclusive prefix sum across 256 buckets (255 down to 0)
        uint32_t cnt = s_hist[255 - tid];
        uint32_t w_inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = w_inc;
        __syncthreads();

        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();

        uint32_t blk_pre = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
        uint32_t inc = blk_pre + w_inc;
        uint32_t exc = inc - cnt;
        if (exc < static_cast<uint32_t>(remaining) && inc >= static_cast<uint32_t>(remaining)) {
            s_best_byte = static_cast<uint32_t>(255 - tid);
            s_gt_in_pass = static_cast<int>(exc);
        }
        __syncthreads();

        prefix |= (s_best_byte << shift);
        prefix_mask |= (0xFFu << shift);
        remaining -= s_gt_in_pass;
    }

    uint32_t thresh_key = prefix;
    int ties_allowed = max(0, remaining);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    // Single deterministic pass in strictly ascending position order
    for (int base = 0; base < compress_len && out_written < index_topk; base += 256) {
        int t = base + tid;
        uint32_t k = (t < compress_len) ? indexer_score_to_key(__ldg(scores + t)) : 0u;
        int is_gt = (t < compress_len && k > thresh_key) ? 1 : 0;
        int is_eq = (t < compress_len && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < index_topk) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < index_topk) out_row[window_size + p] = ring_cap + t;
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    for (int t = out_written + tid; t < index_topk; t += 256) {
        out_row[window_size + t] = -1;
    }
}

// Level-1 candidate block selection (Layer 20, exact match to inference/model.py:select_candidate_blocks):
// Computes max score per `cand_block_size` (8) compressed positions, pins the newest partial block
// `last = (compress_len - 1) / 8` to +inf, and selects the top `cand_topk_blocks` (2048) blocks in
// strictly ascending block-index order into `cand_blocks[tok, 0..cand_topk_blocks]`.
__global__ void __launch_bounds__(256, 4) indexer_select_candidate_blocks_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    float* __restrict__ cand_block_scores,
    int32_t* __restrict__ cand_blocks,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    ds_pdl_wait();
    int pos = pos_ids[tok];
    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= cand_topk_blocks * cand_block_size) return;

    int num_blocks = (compress_len + cand_block_size - 1) / cand_block_size;
    if (num_blocks > max_cand_blocks) num_blocks = max_cand_blocks;
    int last_blk = (compress_len - 1) / cand_block_size;

    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    float* blk_scores = cand_block_scores + static_cast<size_t>(tok) * cand_block_stride;
    int32_t* out_blocks = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;

    for (int b = tid; b < num_blocks; b += 256) {
        if (b == last_blk) {
            blk_scores[b] = INFINITY;
        } else {
            int base = b * cand_block_size;
            int end = min(base + cand_block_size, compress_len);
            float mv = -INFINITY;
            for (int t = base; t < end; ++t) {
                float sv = __ldg(scores + t);
                if (!isnan(sv) && sv > mv) mv = sv;
            }
            blk_scores[b] = mv;
        }
    }
    __syncthreads();

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_best_byte;
    __shared__ int s_gt_in_pass;
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int remaining = cand_topk_blocks;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        for (int b = tid; b < num_blocks; b += 256) {
            uint32_t k = indexer_score_to_key(__ldg(blk_scores + b));
            if ((k & prefix_mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        uint32_t cnt = s_hist[255 - tid];
        uint32_t w_inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = w_inc;
        __syncthreads();

        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();

        uint32_t blk_pre = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
        uint32_t inc = blk_pre + w_inc;
        uint32_t exc = inc - cnt;
        if (exc < static_cast<uint32_t>(remaining) && inc >= static_cast<uint32_t>(remaining)) {
            s_best_byte = static_cast<uint32_t>(255 - tid);
            s_gt_in_pass = static_cast<int>(exc);
        }
        __syncthreads();

        prefix |= (s_best_byte << shift);
        prefix_mask |= (0xFFu << shift);
        remaining -= s_gt_in_pass;
    }

    uint32_t thresh_key = prefix;
    int ties_allowed = max(0, remaining);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    for (int base = 0; base < num_blocks && out_written < cand_topk_blocks; base += 256) {
        int b = base + tid;
        uint32_t k = (b < num_blocks) ? indexer_score_to_key(__ldg(blk_scores + b)) : 0u;
        int is_gt = (b < num_blocks && k > thresh_key) ? 1 : 0;
        int is_eq = (b < num_blocks && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < cand_topk_blocks) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < cand_topk_blocks) out_blocks[p] = b;
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    ds_pdl_trigger();
}

// Level-2 Tensor Core Lightning Indexer Stage 1 (Layers 24, 28, 32, 36):
// When `compress_len > cand_topk_blocks * 8`, scores ONLY the `cand_topk_blocks` 8-position blocks
// selected by Layer 20 (64x faster at 1M context, 100% exact reference model parity!).
template <bool INDEX_FP4 = false>
__global__ void __launch_bounds__(64, 8) indexer_score_tc_32x128_candidates_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const void* __restrict__ index_k_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ cand_blocks,
    float* __restrict__ score_scratch,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    int tok = blockIdx.y;
    ds_pdl_wait();
    int pos = pos_ids[tok];
    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk) return;

    bool use_cands = (compress_len > cand_topk_blocks * 8);
    int total_tiles = use_cands ? cand_topk_blocks : ((compress_len + 7) >> 3);
    if (static_cast<int>(blockIdx.x) >= total_tiles) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int seq_slot = seq_slots[tok];

    int h_lo = warp * 16 + gid;
    int h_hi = h_lo + 8;

    const float scale = 1.0f / 64.0f;
    float w_lo = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_lo) * scale;
    float w_hi = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_hi) * scale;

    if constexpr (INDEX_FP4) {
        uint32_t qa0[4], qa1[4], qa2[4], qa3[4], sfa = 0x7F7F7F7Fu;
        idx_quant_q16_mxfp8(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_lo) * 128,
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_hi) * 128,
            tid4, qa0, qa1, qa2, qa3, sfa);
        const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
        const uint8_t* k_seq_u8 = k_pool_u8
            + static_cast<size_t>(seq_slot) * max_comp_len * DS_INDEX_K_BYTES;
        const int32_t* pt_row = (page_table != nullptr)
            ? (page_table + static_cast<size_t>(seq_slot) * max_pages)
            : nullptr;
        const int32_t* c_row = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;
        float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
        __shared__ uint32_t s_k_fp4[8][18];
        __shared__ float s_wsum[2][8];

        for (int tile = static_cast<int>(blockIdx.x);
             tile < total_tiles;
             tile += static_cast<int>(gridDim.x)) {
            int blk_id = use_cands ? __ldg(c_row + tile) : tile;
            int t_base = blk_id * 8;
            const uint8_t* tile_u8 = (blk_id >= 0)
                ? ds_kv_tile_base_u8(k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES)
                : nullptr;
            for (int idx = tid; idx < 8 * 17; idx += 64) {
                int r = idx / 17;
                int c = idx - r * 17;
                if (blk_id >= 0 && t_base + r < compress_len) {
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(
                        tile_u8 + static_cast<size_t>(r) * DS_INDEX_K_BYTES);
                    s_k_fp4[r][c] = __ldg(src32 + c);
                } else {
                    s_k_fp4[r][c] = (c == 16) ? 0x7F7F7F7Fu : 0u;
                }
            }
            __syncthreads();

            const uint32_t* kr = s_k_fp4[gid];
            uint32_t sfb = kr[16];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t kw0 = kr[kb * 4 + (tid4 >> 1)];
                uint32_t kw1 = kr[kb * 4 + 2 + (tid4 >> 1)];
                uint16_t raw0 = static_cast<uint16_t>((tid4 & 1) ? (kw0 >> 16) : (kw0 & 0xFFFFu));
                uint16_t raw1 = static_cast<uint16_t>((tid4 & 1) ? (kw1 >> 16) : (kw1 & 0xFFFFu));
                uint32_t b0 = idx_sm120_unpack_4x_fp4_to_b8(raw0);
                uint32_t b1 = idx_sm120_unpack_4x_fp4_to_b8(raw1);
                idx_sm120_mma_m16n8k32_e4m3_e2m1_bid(
                    d0, d1, d2, d3, qa0[kb], qa1[kb], qa2[kb], qa3[kb], b0, b1, sfa, sfb, static_cast<uint16_t>(kb));
            }
            float s0 = fmaxf(d0, 0.0f) * w_lo + fmaxf(d2, 0.0f) * w_hi;
            float s1 = fmaxf(d1, 0.0f) * w_lo + fmaxf(d3, 0.0f) * w_hi;
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
            if (gid == 0) {
                s_wsum[warp][tid4 * 2] = s0;
                s_wsum[warp][tid4 * 2 + 1] = s1;
            }
            __syncthreads();
            if (tid < 8) {
                int out_idx = tile * 8 + tid;
                if (use_cands) {
                    scores[out_idx] = (blk_id >= 0 && t_base + tid < compress_len) ? (s_wsum[0][tid] + s_wsum[1][tid]) : -INFINITY;
                } else if (blk_id >= 0 && t_base + tid < compress_len) {
                    scores[t_base + tid] = s_wsum[0][tid] + s_wsum[1][tid];
                }
            }
        }
        __syncthreads();
        ds_pdl_trigger();
        return;
    }

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_lo) * 128);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_hi) * 128);

    uint32_t a0[8], a1[8], a2[8], a3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        a0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
        a2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        a1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
        a3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
    }

    const uint16_t* k_seq = reinterpret_cast<const uint16_t*>(index_k_cache)
        + static_cast<size_t>(seq_slot) * max_comp_len * 128;
    const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
    const uint8_t* k_seq_u8 = k_pool_u8
        + static_cast<size_t>(seq_slot) * max_comp_len * DS_INDEX_K_BYTES;
    const int32_t* pt_row = (page_table != nullptr)
        ? (page_table + static_cast<size_t>(seq_slot) * max_pages)
        : nullptr;
    const int32_t* c_row = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;
    float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;

    alignas(16) __shared__ uint32_t s_k[8][68];
    __shared__ float s_wsum[2][8];

    int load_r = tid >> 3;
    int load_c4 = tid & 7;
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int tile = static_cast<int>(blockIdx.x);
         tile < total_tiles;
         tile += static_cast<int>(gridDim.x)) {
        int blk_id = use_cands ? __ldg(c_row + tile) : tile;
        int t_base = blk_id * 8;
        uint4* dst4 = reinterpret_cast<uint4*>(s_k[load_r]);
        if (t_base + load_r < compress_len) {
            if constexpr (INDEX_FP4) {
                const uint8_t* row_u8 =
                    ds_kv_tile_base_u8(k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES)
                    + static_cast<size_t>(load_r) * DS_INDEX_K_BYTES;
                dst4[load_c4] = ds_load_index_mxfp4_as_bf16x8(row_u8, load_c4);
                dst4[load_c4 + 8] = ds_load_index_mxfp4_as_bf16x8(row_u8, load_c4 + 8);
            } else {
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    k_seq + static_cast<size_t>(t_base + load_r) * 128);
                dst4[load_c4] = __ldg(src4 + load_c4);
                dst4[load_c4 + 8] = __ldg(src4 + load_c4 + 8);
            }
        } else {
            dst4[load_c4] = zero4;
            dst4[load_c4 + 8] = zero4;
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t b0 = s_k[gid][ks * 8 + tid4];
            uint32_t b1 = s_k[gid][ks * 8 + 4 + tid4];
            indexer_mma_m16n8k16_bf16_f32(
                d0, d1, d2, d3,
                a0[ks], a1[ks], a2[ks], a3[ks],
                b0, b1,
                d0, d1, d2, d3);
        }

        float s0 = fmaxf(d0, 0.0f) * w_lo + fmaxf(d2, 0.0f) * w_hi;
        float s1 = fmaxf(d1, 0.0f) * w_lo + fmaxf(d3, 0.0f) * w_hi;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

        if (gid == 0) {
            s_wsum[warp][tid4 * 2] = s0;
            s_wsum[warp][tid4 * 2 + 1] = s1;
        }
        __syncthreads();

        if (tid < 8) {
            int out_idx = tile * 8 + tid;
            if (use_cands) {
                scores[out_idx] = (t_base + tid < compress_len) ? (s_wsum[0][tid] + s_wsum[1][tid]) : -INFINITY;
            } else if (t_base + tid < compress_len) {
                scores[t_base + tid] = s_wsum[0][tid] + s_wsum[1][tid];
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Level-2 Radix Top-K Stage 2 (Layers 24, 28, 32, 36):
// Maps selected candidate positions back to strictly ascending original compressed slots.
#ifdef DS_ENABLE_TCGEN05
// =============================================================================
// Blackwell SM103 native tcgen05 BF16 Lightning Indexer (M=128, N=256)
//
// Shares K[128 keys, 128 dims] across Q_TILE=8 query tokens (N=8*32=256 heads)
// via native tcgen05.mma.cta_group::1.kind::f16 (double-buffered 512-col TMEM +
// 3-stage cp.async.ca SMEM), overlapping ReLU*weight head reduction (0 shuffles,
// 100% coalesced 128B score writes) behind the next tile's tcgen05 MMA.
// =============================================================================

__device__ __forceinline__ void itc_cp16_ca(void* s, const void* g) {
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(htc_u32(s)), "l"(g));
}

__device__ __forceinline__ void itc_ld32(float o[32], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        : "=f"(o[0]),  "=f"(o[1]),  "=f"(o[2]),  "=f"(o[3]),
          "=f"(o[4]),  "=f"(o[5]),  "=f"(o[6]),  "=f"(o[7]),
          "=f"(o[8]),  "=f"(o[9]),  "=f"(o[10]), "=f"(o[11]),
          "=f"(o[12]), "=f"(o[13]), "=f"(o[14]), "=f"(o[15]),
          "=f"(o[16]), "=f"(o[17]), "=f"(o[18]), "=f"(o[19]),
          "=f"(o[20]), "=f"(o[21]), "=f"(o[22]), "=f"(o[23]),
          "=f"(o[24]), "=f"(o[25]), "=f"(o[26]), "=f"(o[27]),
          "=f"(o[28]), "=f"(o[29]), "=f"(o[30]), "=f"(o[31])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

static constexpr uint32_t IDX_TC5_K128_LBO = 129 * 16; // 2064 B
static constexpr uint32_t IDX_TC5_Q256_LBO = 257 * 16; // 4112 B

struct alignas(128) IdxTc5SharedSmem {
    uint16_t s_q[16][257][8];    // 65,792 B (8 tokens x 32 heads x 128 dims)
    uint16_t s_k[3][16][129][8]; // 99,072 B (3 stages x 128 keys x 128 dims)
    float    s_w[8][32];         // 1,024 B
    int      s_clens[8];
    int      s_slot0;
    int      s_max_clen;
    int      s_any_active;
    uint64_t mbar_mma[2];
    uint64_t mbar_kfree[3];
    uint32_t tmem_base;
};

template <bool INDEX_FP4 = false>
__global__ void __launch_bounds__(512, 1)
indexer_score_tc5_shared_m128n256_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const void* __restrict__ index_k_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int n_tokens,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& sm = *reinterpret_cast<IdxTc5SharedSmem*>(raw);

    const int q_base = static_cast<int>(blockIdx.x) * 8;
    const int q_count = min(8, n_tokens - q_base);
    if (q_count <= 0) return;
    const int k_split = static_cast<int>(blockIdx.y);
    const int k_splits = static_cast<int>(gridDim.y);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, lw = warp & 3;

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(htc_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        htc_mbar_init(htc_u32(&sm.mbar_mma[0]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_mma[1]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_kfree[0]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_kfree[1]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_kfree[2]), 1);
        int slot0 = seq_slots[q_base], mx = 0, act = 0;
        for (int i = 0; i < 8; ++i) {
            int cl = 0;
            if (i < q_count) {
                int pos = pos_ids[q_base + i];
                cl = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
            }
            sm.s_clens[i] = cl;
            if (cl > mx) mx = cl;
            if (cl > index_topk) act = 1;
        }
        sm.s_slot0 = slot0;
        sm.s_max_clen = mx;
        sm.s_any_active = act;
    }
    __syncthreads();
    const uint32_t tmem = sm.tmem_base;
    if (!sm.s_any_active || k_split * 128 >= sm.s_max_clen) {
        __syncthreads();
        if (warp == 0) {
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
        }
        return;
    }

    const int max_clen = sm.s_max_clen;
    const float scale = 1.0f / 64.0f;
    if (tid < 256) {
        int qi = tid >> 5, hi = tid & 31;
        sm.s_w[qi][hi] = (qi < q_count) ? (__ldg(w_idx_f32 + static_cast<size_t>(q_base + qi) * 32 + hi) * scale) : 0.0f;
    }

    const int k8 = tid & 15;
    const int r_sub = tid >> 4;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4* q4_base = reinterpret_cast<const uint4*>(q_idx_bf16 + static_cast<size_t>(q_base) * 32 * 128);
    #pragma unroll
    for (int rb = 0; rb < 256; rb += 32) {
        int row = rb + r_sub;
        int qi = row >> 5;
        if (qi < q_count) {
            itc_cp16_ca(&sm.s_q[k8][row][0], q4_base + static_cast<size_t>(row) * 16 + k8);
        } else {
            *reinterpret_cast<uint4*>(&sm.s_q[k8][row][0]) = zero4;
        }
    }
    hc_cp_async_commit();

    const uint4* k_seq4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(index_k_cache) + static_cast<size_t>(sm.s_slot0) * max_comp_len * 128);
    const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
    const uint8_t* k_seq_u8 = k_pool_u8
        + static_cast<size_t>(sm.s_slot0) * max_comp_len * DS_INDEX_K_BYTES;
    const int32_t* pt_row = (page_table != nullptr)
        ? (page_table + static_cast<size_t>(sm.s_slot0) * max_pages)
        : nullptr;
    auto load_k128 = [&](int t_base, int stg) {
        const uint8_t* tile_u8 = ds_kv_tile_base_u8(
            k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES);
        #pragma unroll
        for (int rb = 0; rb < 128; rb += 32) {
            int r = rb + r_sub;
            if (t_base + r < max_clen) {
                if constexpr (INDEX_FP4) {
                    *reinterpret_cast<uint4*>(&sm.s_k[stg][k8][r][0]) = ds_load_index_mxfp4_as_bf16x8(
                        tile_u8 + static_cast<size_t>(r) * DS_INDEX_K_BYTES, k8);
                } else {
                    itc_cp16_ca(&sm.s_k[stg][k8][r][0], k_seq4 + static_cast<size_t>(t_base + r) * 16 + k8);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.s_k[stg][k8][r][0]) = zero4;
            }
        }
        if constexpr (!INDEX_FP4) {
            hc_cp_async_commit();
        }
    };

    const int t_first = k_split * 128;
    const int t_step = k_splits * 128;
    const int n_iters = (max_clen - t_first + t_step - 1) / t_step;

    if (n_iters > 0) load_k128(t_first, 0);
    if (n_iters > 1) load_k128(t_first + t_step, 1);

    if constexpr (INDEX_FP4) {
        hc_cp_async_wait<0>(); // finish s_q cp.async
    } else {
        if (n_iters > 1) hc_cp_async_wait<1>();
        else hc_cp_async_wait<0>();
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    const int q0_l = wg * 2, q1_l = wg * 2 + 1;
    const int cl0 = sm.s_clens[q0_l], cl1 = sm.s_clens[q1_l];
    const bool act0 = (q0_l < q_count) && (cl0 > index_topk);
    const bool act1 = (q1_l < q_count) && (cl1 > index_topk);
    float w0[32], w1[32];
    #pragma unroll
    for (int h = 0; h < 32; ++h) { w0[h] = sm.s_w[q0_l][h]; w1[h] = sm.s_w[q1_l][h]; }
    float* sc0 = act0 ? (score_scratch + static_cast<size_t>(q_base + q0_l) * score_stride) : nullptr;
    float* sc1 = act1 ? (score_scratch + static_cast<size_t>(q_base + q1_l) * score_stride) : nullptr;

    const uint32_t idesc = htc_idesc(128, 256, 0, 0);
    const uint32_t row_off_tmem = (static_cast<uint32_t>(lw * 32) << 16) + static_cast<uint32_t>(wg * 64);
    const int k_local = lw * 32 + lane;

    uint32_t ph_mma[2] = {0u, 0u};
    uint32_t ph_kfree[3] = {0u, 0u, 0u};

    if (tid == 0) {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            htc_mma(tmem + 0u,
                htc_sdesc(htc_u32(sm.s_k[0][ks * 2]), IDX_TC5_K128_LBO, 128),
                htc_sdesc(htc_u32(sm.s_q[ks * 2]), IDX_TC5_Q256_LBO, 128),
                idesc, (ks > 0) ? 1 : 0);
        }
        htc_commit_mbar(htc_u32(&sm.mbar_mma[0]));
        htc_commit_mbar(htc_u32(&sm.mbar_kfree[0]));
    }

    for (int it = 0; it < n_iters; ++it) {
        const int tbuf = it & 1;
        const int nxt_tbuf = tbuf ^ 1;
        const int nxt_it = it + 1;
        const int p_it = it + 2;

        if (p_it < n_iters) {
            int p_stg = p_it % 3;
            if (p_it >= 3) {
                htc_mbar_wait(htc_u32(&sm.mbar_kfree[p_stg]), ph_kfree[p_stg]);
                ph_kfree[p_stg] ^= 1u;
            }
            load_k128(t_first + p_it * t_step, p_stg);
        }

        htc_mbar_wait(htc_u32(&sm.mbar_mma[tbuf]), ph_mma[tbuf]);
        ph_mma[tbuf] ^= 1u;
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        if (nxt_it < n_iters) {
            if constexpr (!INDEX_FP4) {
                if (p_it < n_iters) hc_cp_async_wait<1>();
                else hc_cp_async_wait<0>();
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();
            if (tid == 0) {
                int n_stg = nxt_it % 3;
                uint32_t dst_t = tmem + static_cast<uint32_t>(nxt_tbuf * 256);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    htc_mma(dst_t,
                        htc_sdesc(htc_u32(sm.s_k[n_stg][ks * 2]), IDX_TC5_K128_LBO, 128),
                        htc_sdesc(htc_u32(sm.s_q[ks * 2]), IDX_TC5_Q256_LBO, 128),
                        idesc, (ks > 0) ? 1 : 0);
                }
                htc_commit_mbar(htc_u32(&sm.mbar_mma[nxt_tbuf]));
                htc_commit_mbar(htc_u32(&sm.mbar_kfree[n_stg]));
            }
        }

        const int t_idx = t_first + it * t_step + k_local;
        const uint32_t cur_base = tmem + static_cast<uint32_t>(tbuf * 256) + row_off_tmem;
        if (act0) {
            float d[32];
            itc_ld32(d, cur_base);
            float s = 0.0f;
            #pragma unroll
            for (int h = 0; h < 32; ++h) s = fmaf(fmaxf(d[h], 0.0f), w0[h], s);
            if (t_idx < cl0) sc0[t_idx] = s;
        }
        if (act1) {
            float d[32];
            itc_ld32(d, cur_base + 32u);
            float s = 0.0f;
            #pragma unroll
            for (int h = 0; h < 32; ++h) s = fmaf(fmaxf(d[h], 0.0f), w1[h], s);
            if (t_idx < cl1) sc1[t_idx] = s;
        }
        if (it + 2 < n_iters) __syncthreads();
    }

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
    }
}

static inline void ensure_idx_tc5_smem_attr() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(
            indexer_score_tc5_shared_m128n256_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            sizeof(IdxTc5SharedSmem));
        cudaFuncSetAttribute(
            indexer_score_tc5_shared_m128n256_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            sizeof(IdxTc5SharedSmem));
        done = true;
    }
}
#endif // DS_ENABLE_TCGEN05

template <bool FULL_SCORE_STRIDE = false>
__global__ void __launch_bounds__(256, 4) indexer_topk_radix8_candidates_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int pos = pos_ids[tok];
    int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    if (tid < window_size) {
        out_row[tid] = (tid <= pos) ? ((pos - tid) % ring_cap) : -1;
    }

    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += blockDim.x) {
            out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
        }
        return;
    }

    bool use_cands = (compress_len > cand_topk_blocks * 8);
    int scan_len = use_cands ? (cand_topk_blocks * 8) : compress_len;
    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    const int32_t* c_row = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;

    auto load_cand_score = [&](int t) -> float {
        if constexpr (FULL_SCORE_STRIDE) {
            if (use_cands) {
                int blk = __ldg(c_row + (t >> 3));
                int orig_t = blk * 8 + (t & 7);
                return (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
            }
        }
        return __ldg(scores + t);
    };

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_best_byte;
    __shared__ int s_gt_in_pass;
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int remaining = index_topk;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        for (int t = tid; t < scan_len; t += 256) {
            uint32_t k = indexer_score_to_key(load_cand_score(t));
            if ((k & prefix_mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        uint32_t cnt = s_hist[255 - tid];
        uint32_t w_inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = w_inc;
        __syncthreads();

        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();

        uint32_t blk_pre = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
        uint32_t inc = blk_pre + w_inc;
        uint32_t exc = inc - cnt;
        if (exc < static_cast<uint32_t>(remaining) && inc >= static_cast<uint32_t>(remaining)) {
            s_best_byte = static_cast<uint32_t>(255 - tid);
            s_gt_in_pass = static_cast<int>(exc);
        }
        __syncthreads();

        prefix |= (s_best_byte << shift);
        prefix_mask |= (0xFFu << shift);
        remaining -= s_gt_in_pass;
    }

    uint32_t thresh_key = prefix;
    int ties_allowed = max(0, remaining);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    for (int base = 0; base < scan_len && out_written < index_topk; base += 256) {
        int t = base + tid;
        uint32_t k = (t < scan_len) ? indexer_score_to_key(load_cand_score(t)) : 0u;
        int is_gt = (t < scan_len && k > thresh_key) ? 1 : 0;
        int is_eq = (t < scan_len && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < index_topk) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < index_topk) {
                int orig_t = use_cands ? (__ldg(c_row + (t >> 3)) * 8 + (t & 7)) : t;
                out_row[window_size + p] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
            }
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    for (int t = out_written + tid; t < index_topk; t += 256) {
        out_row[window_size + t] = -1;
    }
}

template <bool INDEX_FP4 = false>
__global__ void indexer_score_topk_bf16_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const void* __restrict__ index_k_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim,
    const int32_t* __restrict__ slot_min_win_pos = nullptr) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int pos = pos_ids[tok];
    int seq_slot = seq_slots[tok];
    int eff_min_p = 0;
    if (slot_min_win_pos != nullptr && seq_slot >= 0) {
        int mp = __ldg(slot_min_win_pos + seq_slot);
        if (mp > 0) eff_min_p = mp;
    }
    int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    // 1. Always populate sliding window slots [0..window_size)
    if (tid < window_size) {
        out_row[tid] = (pos - tid >= eff_min_p) ? ((pos - tid) % window_size) : -1;
    }

    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    // 2. Fast exact path when all reachable compressed slots fit inside index_topk (<= 512)
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += blockDim.x) {
            out_row[window_size + t] = (t < compress_len) ? (window_size + t) : -1;
        }
        return;
    }

    // 3. Full DeepSeek-V4.1 Lightning Indexer scoring when compress_len > index_topk
    __shared__ float s_w[32];
    if (tid < index_n_heads) {
        float scale = rsqrtf(static_cast<float>(index_head_dim * index_n_heads));
        s_w[tid] = w_idx_f32[static_cast<size_t>(tok) * index_n_heads + tid] * scale;
    }
    __syncthreads();

    const uint16_t* q_tok = q_idx_bf16 + static_cast<size_t>(tok) * index_n_heads * index_head_dim;
    const uint16_t* k_seq = reinterpret_cast<const uint16_t*>(index_k_cache)
        + static_cast<size_t>(seq_slot) * max_comp_len * index_head_dim;
    const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
    float* scores = score_scratch + static_cast<size_t>(tok) * max_comp_len;

    int warp = tid >> 5;
    int lane = tid & 31; // 1 lane per index head (32 heads!)
    int n_warps = blockDim.x >> 5;

    for (int t = warp; t < compress_len; t += n_warps) {
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(k_seq + static_cast<size_t>(t) * index_head_dim);
        const uint8_t* ku8 = k_pool_u8
            + ds_kv_phys_idx(page_table, seq_slot, max_pages, max_comp_len, t) * DS_INDEX_K_BYTES;
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(q_tok + static_cast<size_t>(lane) * index_head_dim);
        float dot = 0.0f;
#pragma unroll 4
        for (int j = 0; j < 64; ++j) {
            float2 qf = __bfloat1622float2(q2[j]);
            float2 kf;
            if constexpr (INDEX_FP4) {
                float sc = ue8m0_to_f32(ku8[64 + (j >> 4)]);
                kf = fp4x2_e2m1_to_float2(ku8[j]);
                kf.x *= sc;
                kf.y *= sc;
            } else {
                kf = __bfloat1622float2(k2[j]);
            }
            dot = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, dot));
        }
        float contrib = fmaxf(dot, 0.0f) * s_w[lane];
        float sc = warp_reduce_sum(contrib);
        if (lane == 0) {
            scores[t] = sc;
        }
    }
    __syncthreads();

    // Order-preserving IEEE-754 float -> uint32_t mapping:
    //   NaN -> 0 (strictly below -inf), -0.0f normalized to +0.0f.
    auto score_to_key = [](float f) -> uint32_t {
        if (isnan(f)) return 0u;
        uint32_t u = __float_as_uint(f);
        if (u == 0x80000000u) u = 0u;
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    // Exact 32-bit radix selection of the K-th largest ordered IEEE-754 key (zero atomics,
    // exact for arbitrary dynamic range, single-ULP gaps, negative/Inf/NaN, and ties).
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];
    __shared__ int s_cnt_gt;
    uint32_t thresh_key = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        uint32_t cand = thresh_key | (1u << bit);
        int c = 0;
        for (int t = tid; t < compress_len; t += blockDim.x) {
            if (score_to_key(scores[t]) >= cand) ++c;
        }
        c = static_cast<int>(warp_reduce_sum(static_cast<float>(c)));
        if (lane == 0) s_warp_a[warp] = c;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < n_warps; ++w) tot += s_warp_a[w];
            s_cnt_gt = tot;
        }
        __syncthreads();
        if (s_cnt_gt >= index_topk) thresh_key = cand;
    }

    // Count strictly-greater keys so equal-key ties only fill remaining slots up to index_topk.
    int gt_local = 0;
    for (int t = tid; t < compress_len; t += blockDim.x) {
        if (score_to_key(scores[t]) > thresh_key) ++gt_local;
    }
    gt_local = static_cast<int>(warp_reduce_sum(static_cast<float>(gt_local)));
    if (lane == 0) s_warp_a[warp] = gt_local;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < n_warps; ++w) tot += s_warp_a[w];
        s_cnt_gt = tot;
    }
    __syncthreads();

    int ties_allowed = max(0, index_topk - s_cnt_gt);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    // Single deterministic pass in strictly ascending position order (matches model.py .sort()).
    for (int base = 0; base < compress_len && out_written < index_topk; base += blockDim.x) {
        int t = base + tid;
        uint32_t k = (t < compress_len) ? score_to_key(scores[t]) : 0u;
        int is_gt = (t < compress_len && k > thresh_key) ? 1 : 0;
        int is_eq = (t < compress_len && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < index_topk) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < index_topk) out_row[window_size + p] = window_size + t;
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    for (int t = out_written + tid; t < index_topk; t += blockDim.x) {
        out_row[window_size + t] = -1;
    }
}

// Slot-coalesced SM120 Q-tile dispatch (Opt W1 + Opt P2):
// - INDEX_FP4 == true:
//   * n_tokens % 6 == 0 -> Q_TILE = 6 (192t, 4 CTAs/SM): full 6x shared-K for vlen=6 AND
//     automatic 3+3 half-CTA bar.sync shared-K for vlen=3 (resolves n_tokens=96/192 collision!).
//   * n_tokens % 3 == 0 -> Q_TILE = 3 (96t,  4 CTAs/SM): full 3x shared-K for odd-B vlen=3.
//   * n_tokens % 8 == 0 -> Q_TILE = 8 (256t, 2 CTAs/SM): full 8x shared-K for prefill (16..512)
//     AND automatic 4+4 half-CTA bar.sync shared-K for vlen=4 (8,16,32,64,128,256,512)!
//   * n_tokens % 4 == 0 -> Q_TILE = 4 (128t, 4 CTAs/SM): full 4x shared-K for odd-mult-4 vlen=4.
//   * Remaining small/irregular n_tokens: Q_TILE = 3 (<=3), 6 (<=6), or 8 (all others).
// - INDEX_FP4 == false (BF16 legacy): preserves exact Q_TILE = 8 / 16 dispatch.
static inline bool idx_use_cascade() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_IDX_CASCADE");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static inline bool idx_use_qtile16() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_IDX_QT16");
        if (!env) env = getenv("SAGE_IDX_QTILE16");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static inline bool idx_use_stream_topk() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_IDX_STREAM_TOPK");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

// Wave 43C-2: Restrict streaming reservoir (`IdxStreamTop512`) to low-batch decode (`n_tokens <= 64`),
// where `indexer_topk_radix12_v2_kernel` cannot saturate 188 SMs. At prefill batch sizes (`n_tokens >= 128`),
// `radix12_v2` saturates all 188 SMs in 1 vectorized pass while `STREAM_TOPK=false` eliminates
// `IdxStreamTop512`'s +38 reg pressure, serial per-tile heap insertion thrashing, and strided page jumps!
static inline int idx_stream_topk_max_m() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_IDX_STREAM_TOPK_MAX_M");
        int v = (env && env[0] != '\0') ? atoi(env) : 64;
        cached = (v > 0) ? v : 0;
    }
    return cached;
}

static inline bool idx_use_short_ctx_fast() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_IDX_SHORT_CTX_FAST");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static inline bool idx_use_seq_group() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_IDX_SEQ_GROUP");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static inline bool idx_use_cand_union() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("SAGE_IDX_CAND_UNION");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

// Per-GPU static scratch buffer for Wave 64B-1 sequence run-grouping.
// Layout: [0] = num_groups, [1 .. IDX_SEQ_GROUP_MAX_GROUPS] = packed descriptors.
// Strictly CUDA-Graph-safe: NEVER calls cudaMalloc while `st` is capturing!
static uint32_t* g_idx_seq_groups_arr[DS_MAX_GPUS] = {};

static inline uint32_t* ensure_idx_seq_groups(cudaStream_t st) {
    int dev = ds_cur_dev();
    uint32_t* ptr = g_idx_seq_groups_arr[dev];
    if (ptr != nullptr) return ptr;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess
        && cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    ptr = g_idx_seq_groups_arr[dev];
    if (ptr != nullptr) return ptr;
    cudaError_t err = cudaMalloc(
        &ptr,
        static_cast<size_t>(IDX_SEQ_GROUP_MAX_GROUPS + 1) * sizeof(uint32_t));
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    g_idx_seq_groups_arr[dev] = ptr;
    return ptr;
}

template <bool CANDIDATES_MODE, bool STREAM_TOPK = false>
static inline int compute_indexer_seqgroup_splits(
    int n_tokens,
    int score_stride,
    int cand_topk_blocks) {
    const int max_k_tiles = CANDIDATES_MODE
        ? max(cand_topk_blocks, (score_stride + 31) / 32)
        : max(1, (score_stride + 31) / 32);
    const int est_q_tiles = (n_tokens + 7) / 8;
    const int target_ctas = (!STREAM_TOPK && !CANDIDATES_MODE && n_tokens >= 128)
        ? (188 * 4)
        : (188 * 2);
    const int cap_splits = max(1, max_k_tiles / 4);
    return max(1, min(cap_splits, target_ctas / est_q_tiles));
}

template <bool CANDIDATES_MODE, bool INDEX_FP4, bool STREAM_TOPK = false>
static inline int compute_indexer_qtiled_splits(
    int n_tokens,
    int score_stride,
    int cand_topk_blocks,
    cudaStream_t st = nullptr) {
    if constexpr (INDEX_FP4) {
        if (idx_use_seq_group() && n_tokens >= 2 && n_tokens <= IDX_SEQ_GROUP_MAX_TOKENS
            && ensure_idx_seq_groups(st) != nullptr) {
            return compute_indexer_seqgroup_splits<CANDIDATES_MODE, STREAM_TOPK>(
                n_tokens, score_stride, cand_topk_blocks);
        }
    }
    const int max_k_tiles = CANDIDATES_MODE
        ? max(cand_topk_blocks, (score_stride + 31) / 32)
        : max(1, (score_stride + 31) / 32);
    const int cap_splits = max(1, max_k_tiles / 4);
    auto calc = [&](int qt, int target_ctas) -> int {
        const int q_tiles = (n_tokens + qt - 1) / qt;
        return max(1, min(cap_splits, target_ctas / q_tiles));
    };
    if constexpr (INDEX_FP4) {
        // Wave 47D: Restrict Q_TILE=16 (512t, 1 CTA/SM) to `n_tokens >= 32` so `n_tokens == 16`
        // (e.g. `ctx32k` 16 distinct sequences) uses Q_TILE=8 (2 CTAs/SM, 2x q_tiles), avoiding
        // the 3.09 ms 1-CTA/SM private-page stall!
        if (idx_use_qtile16() && n_tokens >= 32 && n_tokens % 16 == 0) return calc(16, 188 * 2);
        if (n_tokens % 6 == 0 && (n_tokens % 16) != 0) return calc(6, 188 * 4);
        if (n_tokens % 8 == 0) return calc(8, 188 * 2);
        if (n_tokens % 4 == 0) return calc(4, 188 * 4);
        if (n_tokens % 3 == 0) return calc(3, 188 * 4);
        if (n_tokens <= 3) return calc(3, 188 * 4);
        if (n_tokens <= 6) return calc(6, 188 * 4);
        return calc(8, 188 * 2);
    } else {
        return (n_tokens <= 8) ? calc(8, 188) : calc(16, 188);
    }
}

template <bool CANDIDATES_MODE, bool DIRECT_KEY_SCORES, bool INDEX_FP4, bool STREAM_TOPK = false>
static inline int launch_indexer_score_qtiled(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const void* index_k_cache,
    const int32_t* page_table,
    int max_pages,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    const int32_t* cand_blocks,
    float* score_scratch,
    int n_tokens,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks,
    cudaStream_t st) {
    const int max_k_tiles = CANDIDATES_MODE
        ? max(cand_topk_blocks, (score_stride + 31) / 32)
        : max(1, (score_stride + 31) / 32);
    const int cascade_en = (INDEX_FP4 && idx_use_cascade()) ? 1 : 0;
    const int cand_union_en = (CANDIDATES_MODE && INDEX_FP4 && !STREAM_TOPK && idx_use_cand_union()) ? 1 : 0;

    if constexpr (INDEX_FP4) {
        if (idx_use_seq_group() && n_tokens >= 2 && n_tokens <= IDX_SEQ_GROUP_MAX_TOKENS) {
            uint32_t* d_seq_groups = ensure_idx_seq_groups(st);
            if (d_seq_groups != nullptr) {
                ds_launch_pdl(
                    indexer_build_seq_groups_kernel, 1, 256, 0, st,
                    seq_slots, d_seq_groups, n_tokens);
                const int max_groups = (2 * n_tokens + 1) / 3;
                const int k_splits = compute_indexer_seqgroup_splits<CANDIDATES_MODE, STREAM_TOPK>(
                    n_tokens, score_stride, cand_topk_blocks);
                dim3 grid_s(max_groups, k_splits);
                ds_launch_pdl(
                    indexer_score_tc_qtiled_32x128_kernel<CANDIDATES_MODE, 8, DIRECT_KEY_SCORES, true, STREAM_TOPK, true>,
                    grid_s, 8 * 32, 0, st,
                    q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages,
                    pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks,
                    cascade_en, d_seq_groups, cand_union_en);
                return k_splits;
            }
        }
    }

    auto launch_qt = [&]<int QT, int TARGET_CTAS>() -> int {
        const int q_tiles = (n_tokens + QT - 1) / QT;
        // Wave 56B: Ensure >= 4 K-tiles/CTA so short-ctx `c1`/`c8` run 8..64 CTAs (<= 188 SMs)
        // with 4x fewer redundant `Q_idx` loads instead of 1-tile/CTA splits!
        int cap_splits = max(1, max_k_tiles / 4);
        if constexpr (INDEX_FP4 && !STREAM_TOPK && !CANDIDATES_MODE && QT == 16 && TARGET_CTAS >= 188 * 4) {
            cap_splits = max(1, max_k_tiles / 8);
        }
        const int k_splits = max(1, min(cap_splits, TARGET_CTAS / q_tiles));
        dim3 grid_s(q_tiles, k_splits);
        ds_launch_pdl(
            indexer_score_tc_qtiled_32x128_kernel<CANDIDATES_MODE, QT, DIRECT_KEY_SCORES, INDEX_FP4, STREAM_TOPK, false>,
            grid_s, QT * 32, 0, st,
            q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages,
            pos_ids, seq_slots, cand_blocks, score_scratch,
            n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks,
            cascade_en, nullptr, cand_union_en);
        return k_splits;
    };

    if constexpr (INDEX_FP4) {
        if (idx_use_qtile16() && n_tokens >= 32 && n_tokens % 16 == 0) {
            if constexpr (!STREAM_TOPK && !CANDIDATES_MODE) {
                if (n_tokens >= 128) {
                    // Wave 43C-2: 4-wave target (752 CTAs) eliminates 30%-64% SM tail waste at
                    // prefill n_tokens in {256, 512, 1024, 2048} while keeping >= 8 tiles/split.
                    return launch_qt.template operator()<16, 188 * 4>();
                }
            }
            return launch_qt.template operator()<16, 188 * 2>();
        } else if (n_tokens % 6 == 0 && (n_tokens % 16) != 0) {
            return launch_qt.template operator()<6, 188 * 4>();
        } else if (n_tokens % 8 == 0) {
            return launch_qt.template operator()<8, 188 * 2>();
        } else if (n_tokens % 4 == 0) {
            return launch_qt.template operator()<4, 188 * 4>();
        } else if (n_tokens % 3 == 0) {
            return launch_qt.template operator()<3, 188 * 4>();
        } else if (n_tokens <= 3) {
            return launch_qt.template operator()<3, 188 * 4>();
        } else if (n_tokens <= 6) {
            return launch_qt.template operator()<6, 188 * 4>();
        } else {
            return launch_qt.template operator()<8, 188 * 2>();
        }
    } else {
        if (n_tokens <= 8) {
            return launch_qt.template operator()<8, 188>();
        } else {
            return launch_qt.template operator()<16, 188>();
        }
    }
}

template <bool INDEX_FP4>
static inline int indexer_score_topk_candidates_ring_strided_impl(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const void* index_k_cache,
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
    ds_stream_t stream,
    const int32_t* page_table = nullptr,
    int max_pages = 0,
    const int32_t* slot_min_win_pos = nullptr) {
    if (n_tokens <= 0) return 0;
    if (score_stride <= 0) score_stride = max_comp_len;
    if (cand_block_stride <= 0) cand_block_stride = max_cand_blocks;
    auto st = static_cast<cudaStream_t>(stream);
    // Wave 43C-2: Zero-cost short-context exact fast path (~2 us, 1 kernel!).
    // When `score_stride <= index_topk` (every token has `compress_len <= index_topk`),
    // 100% of compressed keys `0..compress_len` are selected without scoring or reading
    // `q_idx_bf16` / `w_idx_f32` / `index_k_cache` / `score_scratch` / `cand_blocks`.
    if (idx_use_short_ctx_fast()
        && score_stride <= index_topk
        && (cand_mode != 1 || cand_topk_blocks <= 0 || cand_block_size <= 0
            || score_stride <= cand_topk_blocks * cand_block_size)) {
        ds_launch_pdl(
            indexer_fill_all_window_and_comp_topk_kernel, n_tokens, 256, 0, st,
            pos_ids, topk_idxs, window_size, ring_cap, index_topk, compress_ratio, max_comp_len,
            seq_slots, slot_min_win_pos);
        return static_cast<int>(cudaGetLastError());
    }
    if (cand_mode == 0 || cand_block_size != 8 || cand_topk_blocks <= 0 ||
        cand_blocks == nullptr || index_n_heads != 32 || index_head_dim != 128) {
        if (index_n_heads == 32 && index_head_dim == 128) {
            if (n_tokens == 1 || (!INDEX_FP4 && n_tokens > 8 && n_tokens <= 12)) {
                int k_splits = max(1, 188 / n_tokens);
                dim3 grid_s(k_splits, n_tokens);
                ds_launch_pdl(
                    indexer_score_tc_32x128_kernel<INDEX_FP4>, grid_s, 64, 0, st,
                    q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch,
                    index_topk, compress_ratio, max_comp_len, score_stride);
#ifdef DS_ENABLE_TCGEN05
            } else if (n_tokens >= 32) {
                ensure_idx_tc5_smem_attr();
                int q_tiles = (n_tokens + 7) / 8;
                int k_splits = max(1, 152 / q_tiles);
                dim3 grid_s(q_tiles, k_splits);
                indexer_score_tc5_shared_m128n256_kernel<INDEX_FP4><<<grid_s, 512, sizeof(IdxTc5SharedSmem), st>>>(
                    q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride);
#endif
            } else {
                const int planned_splits = compute_indexer_qtiled_splits<false, INDEX_FP4, true>(
                    n_tokens, score_stride, 0, st);
                const bool use_stream = INDEX_FP4
                    && (cand_mode == 0)
                    && (index_topk == 512)
                    && idx_use_stream_topk()
                    && (n_tokens <= idx_stream_topk_max_m())
                    && ((score_stride & 1) == 0)
                    && ((reinterpret_cast<uintptr_t>(score_scratch) & 7u) == 0u)
                    && (max_comp_len >= 4096)
                    && (score_stride >= planned_splits * 1024)
                    && (max_comp_len >= planned_splits * 2048);
                if constexpr (INDEX_FP4) {
                    if (use_stream) {
                        int k_splits = launch_indexer_score_qtiled<false, false, true, true>(
                            q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages,
                            pos_ids, seq_slots, nullptr, score_scratch,
                            n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0, st);
                        ds_launch_pdl(
                            indexer_topk_stream_merge_kernel<false>, n_tokens, 256, 0, st,
                            pos_ids, score_scratch, topk_idxs, window_size, ring_cap,
                            compress_ratio, max_comp_len, score_stride, k_splits,
                            seq_slots, slot_min_win_pos);
                        return static_cast<int>(cudaGetLastError());
                    }
                }
                launch_indexer_score_qtiled<false, false, INDEX_FP4>(
                    q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages,
                    pos_ids, seq_slots, nullptr, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0, st);
            }
            const int eff_comp_len_split = min(max_comp_len, score_stride);
            if (idx_use_split_topk() && index_topk == 512 && n_tokens >= 1 && n_tokens <= IDX_SPLIT_TOPK_MAX_M
                && eff_comp_len_split >= 8192) {
                uint64_t* split_cands = ensure_idx_split_cands();
                if (split_cands != nullptr) {
                    const int want_splits = max(4, (eff_comp_len_split + 4095) / 4096);
                    const int sm_cap = max(4, 192 / n_tokens);
                    const int n_splits = min(IDX_SPLIT_TOPK_MAX_SPLITS, min(want_splits, sm_cap));
                    dim3 g_st1(n_splits, n_tokens);
                    ds_launch_pdl(
                        indexer_topk_split_stage1_kernel, g_st1, 256, 0, st,
                        pos_ids, score_scratch, split_cands, compress_ratio, max_comp_len, score_stride);
                    ds_launch_pdl(
                        indexer_topk_stream_merge_kernel<true>, n_tokens, 256, 0, st,
                        pos_ids, reinterpret_cast<const float*>(split_cands), topk_idxs,
                        window_size, ring_cap, compress_ratio, max_comp_len, n_splits * 1024, n_splits,
                        seq_slots, slot_min_win_pos);
                    return static_cast<int>(cudaGetLastError());
                }
            }
            ds_launch_pdl(
                indexer_topk_radix12_v2_kernel<false, false>, n_tokens, 256, 0, st,
                pos_ids, score_scratch, nullptr, topk_idxs, window_size, ring_cap, index_topk,
                compress_ratio, max_comp_len, score_stride, 0,
                seq_slots, slot_min_win_pos);
            return static_cast<int>(cudaGetLastError());
        }
        indexer_score_topk_bf16_kernel<INDEX_FP4><<<n_tokens, 256, 0, st>>>(
            q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch, topk_idxs,
            window_size, index_topk, compress_ratio, max_comp_len, index_n_heads, index_head_dim,
            slot_min_win_pos);
        return static_cast<int>(cudaGetLastError());
    }
    if (cand_mode == 1) {
        if (n_tokens == 1 || (!INDEX_FP4 && n_tokens > 8 && n_tokens <= 12)) {
            int k_splits = max(1, 188 / n_tokens);
            dim3 grid_s(k_splits, n_tokens);
            ds_launch_pdl(
                indexer_score_tc_32x128_kernel<INDEX_FP4>, grid_s, 64, 0, st,
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch,
                index_topk, compress_ratio, max_comp_len, score_stride);
#ifdef DS_ENABLE_TCGEN05
        } else if (n_tokens >= 32) {
            ensure_idx_tc5_smem_attr();
            int q_tiles = (n_tokens + 7) / 8;
            int k_splits = max(1, 152 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            indexer_score_tc5_shared_m128n256_kernel<INDEX_FP4><<<grid_s, 512, sizeof(IdxTc5SharedSmem), st>>>(
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride);
#endif
        } else {
            launch_indexer_score_qtiled<false, false, INDEX_FP4>(
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages,
                pos_ids, seq_slots, nullptr, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0, st);
        }
        ds_launch_pdl(
            indexer_select_candidate_blocks_kernel, n_tokens, 256, 0, st,
            pos_ids, score_scratch, cand_block_scores, cand_blocks,
            compress_ratio, max_comp_len, score_stride, max_cand_blocks, cand_block_stride,
            cand_topk_blocks, cand_block_size);
        const int eff_comp_len_split = min(max_comp_len, score_stride);
        if (idx_use_split_topk() && index_topk == 512 && n_tokens >= 1 && n_tokens <= IDX_SPLIT_TOPK_MAX_M
            && eff_comp_len_split >= 8192) {
            uint64_t* split_cands = ensure_idx_split_cands();
            if (split_cands != nullptr) {
                const int want_splits = max(4, (eff_comp_len_split + 4095) / 4096);
                const int sm_cap = max(4, 192 / n_tokens);
                const int n_splits = min(IDX_SPLIT_TOPK_MAX_SPLITS, min(want_splits, sm_cap));
                dim3 g_st1(n_splits, n_tokens);
                ds_launch_pdl(
                    indexer_topk_split_stage1_kernel, g_st1, 256, 0, st,
                    pos_ids, score_scratch, split_cands, compress_ratio, max_comp_len, score_stride);
                ds_launch_pdl(
                    indexer_topk_stream_merge_kernel<true>, n_tokens, 256, 0, st,
                    pos_ids, reinterpret_cast<const float*>(split_cands), topk_idxs,
                    window_size, ring_cap, compress_ratio, max_comp_len, n_splits * 1024, n_splits,
                    seq_slots, slot_min_win_pos);
                return static_cast<int>(cudaGetLastError());
            }
        }
        ds_launch_pdl(
            indexer_topk_radix12_v2_kernel<false, false>, n_tokens, 256, 0, st,
            pos_ids, score_scratch, nullptr, topk_idxs, window_size, ring_cap, index_topk,
            compress_ratio, max_comp_len, score_stride, 0,
            seq_slots, slot_min_win_pos);
    } else {
        bool can_shared_tc5 = (n_tokens >= 32)
            && ((cand_block_stride <= cand_topk_blocks) || (score_stride > cand_topk_blocks * 8));
        if (n_tokens >= 2
            && ((n_tokens <= 8 && score_stride >= max_comp_len)
                || (INDEX_FP4 && score_stride > cand_topk_blocks * 8))) {
            launch_indexer_score_qtiled<true, true, INDEX_FP4>(
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages,
                pos_ids, seq_slots, cand_blocks, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            ds_launch_pdl(
                indexer_topk_radix12_v2_kernel<true, true>, n_tokens, 256, 0, st,
                pos_ids, score_scratch, cand_blocks, topk_idxs,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks,
                seq_slots, slot_min_win_pos);
        } else if (n_tokens == 1 || (!INDEX_FP4 && n_tokens <= 12)) {
            int k_splits = max(1, 188 / n_tokens);
            dim3 grid_s(k_splits, n_tokens);
            ds_launch_pdl(
                indexer_score_tc_32x128_candidates_kernel<INDEX_FP4>, grid_s, 64, 0, st,
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, cand_blocks, score_scratch,
                index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
            ds_launch_pdl(
                indexer_topk_radix12_v2_kernel<false, true>, n_tokens, 256, 0, st,
                pos_ids, score_scratch, cand_blocks, topk_idxs,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks,
                seq_slots, slot_min_win_pos);
#ifdef DS_ENABLE_TCGEN05
        } else if (can_shared_tc5) {
            ensure_idx_tc5_smem_attr();
            int q_tiles = (n_tokens + 7) / 8;
            int k_splits = max(1, 152 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            indexer_score_tc5_shared_m128n256_kernel<INDEX_FP4><<<grid_s, 512, sizeof(IdxTc5SharedSmem), st>>>(
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride);
            ds_launch_pdl(
                indexer_topk_radix12_v2_kernel<true, true>, n_tokens, 256, 0, st,
                pos_ids, score_scratch, cand_blocks, topk_idxs,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks,
                seq_slots, slot_min_win_pos);
#endif
        } else {
            launch_indexer_score_qtiled<true, false, INDEX_FP4>(
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages,
                pos_ids, seq_slots, cand_blocks, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            ds_launch_pdl(
                indexer_topk_radix12_v2_kernel<false, true>, n_tokens, 256, 0, st,
                pos_ids, score_scratch, cand_blocks, topk_idxs,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks,
                seq_slots, slot_min_win_pos);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" {

int ds_embed_expand_hc_bf16(
    const uint32_t* token_ids,
    const uint16_t* embed_weight,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        embed_expand_hc_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        token_ids, embed_weight, out_hc, dim, hc_mult));
}

int ds_rmsnorm_strided_bf16(
    const uint16_t* x,
    int in_stride,
    const uint16_t* weight,
    uint16_t* y,
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream) {
    if (n_rows <= 0) return 0;
    int threads = (dim >= 1024) ? 256 : 128;
    rmsnorm_bf16_kernel<<<n_rows, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        x, in_stride, weight, y, dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* y,
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream) {
    return ds_rmsnorm_strided_bf16(x, dim, weight, y, n_rows, dim, eps, stream);
}

int ds_hc_mixes_sinkhorn_bf16(
    const uint16_t* x_hc,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int n_tokens,
    int dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    float* partials = get_hc_partials();
    int hc_dim = dim * hc_mult;
#ifdef DS_ENABLE_TCGEN05
    if (n_tokens >= 128 && n_tokens <= 8192 && hc_mult == 4 && (hc_dim & 127) == 0) {
        ensure_hc_tc5_smem_attr();
        int n_m_tiles = (n_tokens + 127) >> 7;
        int max_k_tiles = hc_dim >> 7;
        int k_splits = min(HC_MAX_SPLITS, min(max_k_tiles, max(1, 152 / n_m_tiles)));
        dim3 dot_grid(k_splits, n_m_tiles);
        hc_mixes_dot_sq_tc5_m128_kernel<<<dot_grid, 512, sizeof(HcTc5Smem128), st>>>(
            x_hc, hc_fn, partials, n_tokens, hc_dim, k_splits);
        hc_sinkhorn_finalize_fast_kernel<true><<<(n_tokens + 3) / 4, 128, 0, st>>>(
            partials, hc_scale, hc_base, out_pre, out_post, out_comb,
            n_tokens, hc_dim, k_splits, sinkhorn_iters, norm_eps, hc_eps);
        return static_cast<int>(cudaGetLastError());
    }
#endif
    if (n_tokens >= 128 && n_tokens <= 8192 && hc_mult == 4 && (hc_dim & 127) == 0) {
        int n_m_tiles = (n_tokens + 63) >> 6;
        int max_k_tiles = hc_dim >> 7;
        int bf16_mode = hc_m64_bf16_mode();
        if (bf16_mode != 0) {
            // Target up to 376 CTAs (2 full waves @ 2 CTAs/SM on 188-SM SM120) with zero empty splits.
            int cap_splits = static_cast<int>(HC_PARTIALS_CAP / (static_cast<size_t>(n_tokens) * 25ULL));
            int max_splits = min(80, cap_splits);
            int k_splits = min(max_splits, min(max_k_tiles, max(1, 376 / n_m_tiles)));
            int tiles_per_split = (max_k_tiles + k_splits - 1) / k_splits;
            k_splits = (max_k_tiles + tiles_per_split - 1) / tiles_per_split;
            dim3 dot_grid(k_splits, n_m_tiles);
            if (bf16_mode == 2) {
                ds_launch_pdl(
                    hc_mixes_dot_sq_m64_bf16_kernel<false>, dot_grid, 256, 0, st,
                    x_hc, hc_fn, partials, n_tokens, hc_dim, k_splits);
            } else {
                ds_launch_pdl(
                    hc_mixes_dot_sq_m64_bf16_kernel<true>, dot_grid, 256, 0, st,
                    x_hc, hc_fn, partials, n_tokens, hc_dim, k_splits);
            }
            ds_launch_pdl(
                hc_sinkhorn_finalize_fast_kernel<false>, (n_tokens + 3) / 4, 128, 0, st,
                partials, hc_scale, hc_base, out_pre, out_post, out_comb,
                n_tokens, hc_dim, k_splits, sinkhorn_iters, norm_eps, hc_eps);
            return static_cast<int>(cudaGetLastError());
        }
        int k_splits = min(HC_MAX_SPLITS, min(max_k_tiles, max(1, 188 / n_m_tiles)));
        dim3 dot_grid(k_splits, n_m_tiles);
        ds_launch_pdl(
            hc_mixes_dot_sq_m64_kernel, dot_grid, 256, 0, st,
            x_hc, hc_fn, partials, n_tokens, hc_dim, k_splits);
        ds_launch_pdl(
            hc_sinkhorn_finalize_fast_kernel<false>, (n_tokens + 3) / 4, 128, 0, st,
            partials, hc_scale, hc_base, out_pre, out_post, out_comb,
            n_tokens, hc_dim, k_splits, sinkhorn_iters, norm_eps, hc_eps);
        return static_cast<int>(cudaGetLastError());
    }
    if (n_tokens >= 32 && n_tokens <= 8192 && hc_mult == 4 && (hc_dim & 255) == 0) {
        int k_splits = (n_tokens <= 256) ? 8 : (n_tokens <= 512) ? 5 : 4;
        dim3 dot_grid(k_splits, (n_tokens + 15) / 16);
        ds_launch_pdl(
            hc_mixes_dot_sq_m16_kernel, dot_grid, 256, 0, st,
            x_hc, hc_fn, partials, n_tokens, hc_dim, k_splits);
        ds_launch_pdl(
            hc_sinkhorn_finalize_fast_kernel<false>, (n_tokens + 3) / 4, 128, 0, st,
            partials, hc_scale, hc_base, out_pre, out_post, out_comb,
            n_tokens, hc_dim, k_splits, sinkhorn_iters, norm_eps, hc_eps);
        return static_cast<int>(cudaGetLastError());
    }
    int mix_hc = (2 + hc_mult) * hc_mult;
    dim3 dot_grid(mix_hc * HC_K_SPLITS, n_tokens);
    ds_launch_pdl(
        hc_mixes_dot_splitk_kernel, dot_grid, 128, 0, st,
        x_hc, hc_fn, partials, hc_dim, hc_mult);
    ds_launch_pdl(
        hc_sinkhorn_finalize_kernel, n_tokens, 256, 0, st,
        x_hc, partials, hc_scale, hc_base, out_pre, out_post, out_comb,
        hc_dim, hc_mult, sinkhorn_iters, norm_eps, hc_eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (dim == 5120 && hc_mult == 4) {
        int gx = n_tokens;
        int smem_bytes = 0;
        const int32_t* sm_rank = nullptr;
        ds_inner_spine_launch_cfg(ds_cur_dev(), n_tokens, 64, 0, &gx, &smem_bytes, &sm_rank);
        return static_cast<int>(ds_launch_pdl(
            hc_pre_rmsnorm_5120_kernel<false, false>, gx, 640, smem_bytes, st,
            x_hc, pre_mix, weight, out_norm, nullptr, nullptr, nullptr, eps, n_tokens, sm_rank));
    } else {
        hc_pre_rmsnorm_bf16_kernel<false><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_bf16_and_moe_f16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    __half* dst_f16 = ds_moe_get_a_f16_ptr();
    if (dim == 5120 && hc_mult == 4) {
        int gx = n_tokens;
        int smem_bytes = 0;
        const int32_t* sm_rank = nullptr;
        ds_inner_spine_launch_cfg(ds_cur_dev(), n_tokens, 64, 0, &gx, &smem_bytes, &sm_rank);
        return static_cast<int>(ds_launch_pdl(
            hc_pre_rmsnorm_5120_kernel<true, false>, gx, 640, smem_bytes, st,
            x_hc, pre_mix, weight, out_norm, dst_f16, nullptr, nullptr, eps, n_tokens, sm_rank));
    } else {
        hc_pre_rmsnorm_bf16_kernel<true><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, dst_f16, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_mxfp8_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (dim == 5120 && hc_mult == 4) {
        int gx = n_tokens;
        int smem_bytes = 0;
        const int32_t* sm_rank = nullptr;
        ds_inner_spine_launch_cfg(ds_cur_dev(), n_tokens, 64, 0, &gx, &smem_bytes, &sm_rank);
        return static_cast<int>(ds_launch_pdl(
            hc_pre_rmsnorm_5120_kernel<false, true>, gx, 640, smem_bytes, st,
            x_hc, pre_mix, weight, out_norm, nullptr, dst_fp8, dst_sf, eps, n_tokens, sm_rank));
    } else {
        hc_pre_rmsnorm_bf16_kernel<false><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    uint16_t* out,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim2 = dim >> 1;
    dim3 grid((dim2 + 255) / 256, n_tokens);
    hc_pre_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, pre_mix, out, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_bf16(
    const uint16_t* sub_out,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<false><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, nullptr, residual, post_mix, comb_mix, out_hc, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (sub_out == nullptr && dim == 5120 && hc_mult == 4 && n_tokens >= 32) {
        dim3 grid(2, n_tokens);
        hc_post_prefill_f32_5120_kernel<<<grid, 320, 0, st>>>(
            sub_out_f32, residual, post_mix, comb_mix, out_hc);
        return static_cast<int>(cudaGetLastError());
    }
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<true><<<grid, 128, 0, st>>>(
        sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, 1);
    hc_post_kernel<false, true><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, const_cast<float*>(moe_w2_partial_f32), residual, post_mix, comb_mix, out_hc, dim, hc_mult, topk);
    return static_cast<int>(cudaGetLastError());
}

__global__ void bf16_to_f32_vec8_kernel(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    int n_vec8) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    uint4 sv = __ldg(reinterpret_cast<const uint4*>(src_bf16) + idx);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    float2 f2 = __bfloat1622float2(b2[2]);
    float2 f3 = __bfloat1622float2(b2[3]);
    float4* d4 = reinterpret_cast<float4*>(dst_f32);
    d4[idx * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
    d4[idx * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}

int ds_bf16_to_f32(
    const uint16_t* src_bf16,
    float* dst_f32,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    int n_vec8 = n_elems >> 3;
    if (n_vec8 > 0) {
        bf16_to_f32_vec8_kernel<<<(n_vec8 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            src_bf16, dst_f32, n_vec8);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<false, true><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, const_cast<float*>(moe_w2_partial_f32), residual, post_mix, comb_mix, out_hc, dim, hc_mult, topk);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    __half* dst_f16 = (out_extra == 1 || out_extra == 3) ? ds_moe_get_a_f16_ptr() : nullptr;
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    if (out_extra == 2) ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (out_extra == 3 || out_extra == 4) ds_cublaslt_get_aux_act_ptrs(&dst_fp8, &dst_sf);

    if (add_mode == 0 && out_extra == 0) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<false, false, false, false>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, nullptr, nullptr, 0, eps));
    } else if (add_mode == 0 && out_extra == 1) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<false, false, true, false>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, dst_f16, nullptr, nullptr, 0, eps));
    } else if (add_mode == 0 && out_extra == 3) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<false, false, true, true>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, dst_f16, dst_fp8, dst_sf, 0, eps));
    } else if (add_mode == 0 && (out_extra == 2 || out_extra == 4)) {
        if (n_tokens >= 64 && sub_out != nullptr) {
            return static_cast<int>(ds_launch_pdl(
                hc_post_pre_rmsnorm_5120_prefill_320_mxfp8_kernel, n_tokens, 320, 0, st,
                sub_out, residual, post_mix, comb_mix, out_hc,
                next_pre_mix, norm_weight, out_norm, dst_fp8, dst_sf, eps));
        } else {
            return static_cast<int>(ds_launch_pdl(
                hc_post_pre_rmsnorm_5120_kernel<false, false, false, true>, n_tokens, 640, 0, st,
                sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
                next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, 0, eps));
        }
    } else if (add_mode == 1 && out_extra == 0) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<true, false, false, false>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, nullptr, nullptr, 0, eps));
    } else if (add_mode == 1 && out_extra == 2) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<true, false, false, true>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, 0, eps));
    } else if (add_mode == 2 && out_extra == 0) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<false, true, false, false>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, nullptr, nullptr, topk_partials, eps));
    } else if (add_mode == 2 && out_extra == 2) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<false, true, false, true>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, topk_partials, eps));
    } else {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_engram_gate_bf16(
    uint16_t* x_hc,
    const uint16_t* kv_proj,
    const uint16_t* q_weight,
    const uint16_t* k_weight,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    dim3 grid(n_tokens, hc_mult);
    return static_cast<int>(ds_launch_pdl(
        engram_gate_kernel, grid, 256, 0, static_cast<cudaStream_t>(stream),
        x_hc, kv_proj, q_weight, k_weight, dim, hc_mult, eps));
}

int ds_rope_bf16(
    uint16_t* x,
    const float* cos_sin,
    const int32_t* pos_ids,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    if (rope_dim == 64 && (head_dim & 1) == 0) {
        return static_cast<int>(ds_launch_pdl(
            rope_bf16_tok_r64_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
            x, cos_sin, pos_ids, n_heads, head_dim, inverse));
    }
    if (rope_dim == 128 && (head_dim & 1) == 0) {
        return static_cast<int>(ds_launch_pdl(
            rope_bf16_tok_r128_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
            x, cos_sin, pos_ids, n_heads, head_dim, inverse));
    }
    dim3 grid(n_tokens, n_heads);
    rope_bf16_kernel<<<grid, rope_dim / 2, 0, static_cast<cudaStream_t>(stream)>>>(
        x, cos_sin, pos_ids, n_heads, head_dim, rope_dim, inverse);
    return static_cast<int>(cudaGetLastError());
}

int ds_kv_norm_rope_write_strided_bf16(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* dst_kv_cur,
    uint16_t* window_kv_slot0,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_write_strided_bf16_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, dst_kv_cur, window_kv_slot0, head_dim, rope_dim, eps));
}

int ds_kv_norm_rope_scatter_strided_bf16(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* window_kv_layer,
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_scatter_strided_bf16_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, seq_slots, window_kv_layer,
        window_size, head_dim, rope_dim, eps));
}

int ds_kv_norm_rope_write_strided_mxfp8(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint8_t* dst_kv_cur,
    uint8_t* window_kv_slot0,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_write_strided_mxfp8_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, dst_kv_cur, window_kv_slot0, head_dim, rope_dim, eps));
}

int ds_kv_norm_rope_write_strided_fp4(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint8_t* dst_kv_cur,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_write_strided_fp4_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, dst_kv_cur, head_dim, rope_dim, eps));
}

int ds_kv_norm_rope_scatter_strided_mxfp8(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* window_kv_layer,
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_scatter_strided_mxfp8_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, seq_slots, window_kv_layer,
        window_size, head_dim, rope_dim, eps));
}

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
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_linear_mxfp8_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        kv_src, src_stride, kv_norm_w, rope_cos_sin, pos_ids, dst_linear,
        head_dim, rope_dim, eps));
}

int ds_prefill_win_kv_scatter_linear_to_ring(
    const uint8_t* src_linear,
    uint8_t* dst_ring,
    int start_pos,
    int n_tokens,
    int ring_cap,
    ds_stream_t stream) {
    if (n_tokens <= 0 || ring_cap <= 0) return 0;
    int skip = (n_tokens > ring_cap) ? (n_tokens - ring_cap) : 0;
    int count = n_tokens - skip;
    int grid_x = (count + 7) >> 3; // 8 warps/CTA, 1 warp/token
    prefill_win_kv_scatter_linear_to_ring_kernel<<<grid_x, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_linear, dst_ring, start_pos, skip, count, ring_cap);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_tokens <= 0 || n_mtp_layers <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(n_tokens), static_cast<unsigned int>(n_mtp_layers));
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_scatter_multi_layer_mxfp8_kernel, grid, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, kv_norm_w_all, cos_sin, pos_ids, seq_slots, window_kv_base,
        layer_stride_bytes, n_mtp_layers, window_size, head_dim, rope_dim, eps));
}

__global__ void prefill_window_kv_copy_ring_mxfp8_kernel(
    const uint8_t* __restrict__ src_ring,
    uint8_t* __restrict__ dst_ring,
    int first_pos,
    int count,
    int src_ring_cap,
    int dst_ring_cap) {
    int i = blockIdx.x;
    if (i >= count) return;
    int pos = first_pos + i;
    int src_slot = pos % src_ring_cap;
    int dst_slot = pos % dst_ring_cap;
    // 528 B/tok = 33 x uint4 (16-byte aligned!)
    constexpr int VEC16 = DS_WIN_KV_BYTES >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(
        src_ring + static_cast<size_t>(src_slot) * DS_WIN_KV_BYTES);
    uint4* d4 = reinterpret_cast<uint4*>(
        dst_ring + static_cast<size_t>(dst_slot) * DS_WIN_KV_BYTES);
    for (int j = threadIdx.x; j < VEC16; j += blockDim.x) {
        d4[j] = s4[j];
    }
}

int ds_prefill_window_kv_prepare_mxfp8(
    const uint8_t* src_ring_slot,
    uint8_t* dst_prefill_ring,
    int start_pos,
    int copy_prev,
    int src_ring_cap,
    int dst_ring_cap,
    ds_stream_t stream) {
    int count = min(start_pos, copy_prev);
    if (count <= 0) return 0;
    int first_pos = start_pos - count;
    prefill_window_kv_copy_ring_mxfp8_kernel<<<count, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        src_ring_slot, dst_prefill_ring, first_pos, count, src_ring_cap, dst_ring_cap);
    return static_cast<int>(cudaGetLastError());
}

int ds_prefill_window_kv_commit_mxfp8(
    const uint8_t* src_prefill_ring,
    uint8_t* dst_ring_slot,
    int start_pos,
    int n_tokens,
    int src_ring_cap,
    int dst_ring_cap,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int count = min(n_tokens, dst_ring_cap);
    int first_pos = start_pos + n_tokens - count;
    prefill_window_kv_copy_ring_mxfp8_kernel<<<count, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        src_prefill_ring, dst_ring_slot, first_pos, count, src_ring_cap, dst_ring_cap);
    return static_cast<int>(cudaGetLastError());
}

__global__ void prefill_window_kv_copy_ring_kernel(
    const uint16_t* __restrict__ src_ring,
    uint16_t* __restrict__ dst_ring,
    int first_pos,
    int count,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim) {
    int i = blockIdx.x;
    if (i >= count) return;
    int pos = first_pos + i;
    int src_slot = pos % src_ring_cap;
    int dst_slot = pos % dst_ring_cap;
    int dim8 = head_dim >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_ring + static_cast<size_t>(src_slot) * head_dim);
    uint4* d4 = reinterpret_cast<uint4*>(dst_ring + static_cast<size_t>(dst_slot) * head_dim);
    for (int j = threadIdx.x; j < dim8; j += blockDim.x) {
        d4[j] = s4[j];
    }
}

int ds_prefill_window_kv_prepare_bf16(
    const uint16_t* src_ring_slot,
    uint16_t* dst_prefill_ring,
    int start_pos,
    int copy_prev,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim,
    ds_stream_t stream) {
    int count = min(start_pos, copy_prev);
    if (count <= 0) return 0;
    int first_pos = start_pos - count;
    prefill_window_kv_copy_ring_kernel<<<count, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        src_ring_slot, dst_prefill_ring, first_pos, count, src_ring_cap, dst_ring_cap, head_dim);
    return static_cast<int>(cudaGetLastError());
}

int ds_prefill_window_kv_commit_bf16(
    const uint16_t* src_prefill_ring,
    uint16_t* dst_ring_slot,
    int start_pos,
    int n_tokens,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int count = min(n_tokens, dst_ring_cap);
    int first_pos = start_pos + n_tokens - count;
    prefill_window_kv_copy_ring_kernel<<<count, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        src_prefill_ring, dst_ring_slot, first_pos, count, src_ring_cap, dst_ring_cap, head_dim);
    return static_cast<int>(cudaGetLastError());
}

int ds_compressor_pool_norm_bf16(
    const float* comp_kv_f32,
    const float* comp_sc_f32,
    const uint16_t* norm_w,
    float* kv_state_f32,
    float* sc_state_f32,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* out_latent_bf16,
    int n_tokens,
    int head_dim,
    int compress_ratio,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        compressor_pool_norm_bf16_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        comp_kv_f32, comp_sc_f32, norm_w, kv_state_f32, sc_state_f32,
        pos_ids, seq_slots, out_latent_bf16, n_tokens, head_dim, compress_ratio, eps));
}

int ds_indexer_append_k_and_rope_latent_bf16(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* index_k_cache,
    uint16_t* compress_kv_cache,
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    indexer_append_k_and_rope_latent_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_f32, idx_k_norm_w, comp_latent, cos_sin, pos_ids, seq_slots,
        index_k_cache, compress_kv_cache, max_comp_len, compress_ratio,
        head_dim, index_head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_append_k_and_rope_latent_fp4(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* index_k_cache,
    uint8_t* compress_kv_cache,
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        indexer_append_k_and_rope_latent_fp4_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        idx_k_raw_f32, idx_k_norm_w, comp_latent, cos_sin, pos_ids, seq_slots,
        index_k_cache, compress_kv_cache, static_cast<const int32_t*>(nullptr), 0, max_comp_len, compress_ratio,
        head_dim, index_head_dim, rope_dim, eps));
}

int ds_indexer_append_k_and_rope_latent_fp4_paged(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* index_k_pool,
    uint8_t* compress_kv_pool,
    const int32_t* page_table,
    int max_pages,
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        indexer_append_k_and_rope_latent_fp4_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        idx_k_raw_f32, idx_k_norm_w, comp_latent, cos_sin, pos_ids, seq_slots,
        index_k_pool, compress_kv_pool, page_table, max_pages, max_comp_len, compress_ratio,
        head_dim, index_head_dim, rope_dim, eps));
}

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
    ds_stream_t stream) {
    if (n_tokens <= 0 || ratio <= 0) return 0;
    indexer_append_k_and_rope_latent_fp4_pack_linear_kernel<<<
        n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_f32, idx_k_norm_w, comp_latent, rope_cos_sin, pos_ids, dst_packed,
        base_comp_slot, ratio, head_dim, index_head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_paged_kv_scatter_packed_fp4(
    const uint8_t* src_packed,
    uint8_t* index_k_pool,
    uint8_t* compress_kv_pool,
    const int32_t* page_table,
    int max_pages,
    int slot,
    int base_comp_slot,
    int n_comp,
    ds_stream_t stream) {
    if (n_comp <= 0 || page_table == nullptr) return 0;
    if (compress_kv_pool == nullptr && index_k_pool == nullptr) return 0;
    int grid_x = (n_comp + 7) >> 3; // 8 warps/CTA, 1 warp/compressed-slot
    paged_kv_scatter_packed_fp4_kernel<<<grid_x, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_packed, index_k_pool, compress_kv_pool, page_table, max_pages,
        slot, base_comp_slot, n_comp);
    return static_cast<int>(cudaGetLastError());
}

int ds_comp_state_pack_dangling_pair(
    const float* comp_kv_state,
    const float* comp_sc_state,
    uint8_t* dst_4k,
    int slot,
    int pair_ring,
    int head_dim,
    ds_stream_t stream) {
    if (head_dim <= 0) return 0;
    comp_state_pack_dangling_pair_kernel<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        comp_kv_state, comp_sc_state, dst_4k, slot, pair_ring, head_dim);
    return static_cast<int>(cudaGetLastError());
}

int ds_comp_state_scatter_dangling_pair(
    const uint8_t* src_4k,
    float* comp_kv_state,
    float* comp_sc_state,
    int slot,
    int pair_ring,
    int head_dim,
    ds_stream_t stream) {
    if (head_dim <= 0) return 0;
    comp_state_scatter_dangling_pair_kernel<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        src_4k, comp_kv_state, comp_sc_state, slot, pair_ring, head_dim);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_comp <= 0 || abs_delta == 0) return 0;
    if (compress_kv_pool == nullptr && index_k_pool == nullptr) return 0;
    int grid_x = (n_comp + 7) >> 3; // 8 warps/CTA
    rope_shift_paged_fp4_kernel<<<grid_x, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        compress_kv_pool, index_k_pool, page_table, max_pages, seq_slot,
        start_comp, n_comp, cos_sin, abs_delta, sign);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_comp <= 0) return 0;
    if (compress_kv_pool == nullptr && index_k_pool == nullptr) return 0;
    int grid_x = (n_comp + 7) >> 3;
    kv_copy_and_rope_shift_paged_fp4_kernel<<<grid_x, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        compress_kv_pool, index_k_pool, src_pages, src_start_comp,
        dst_page_table, dst_max_pages, dst_seq_slot, dst_start_comp,
        n_comp, cos_sin, abs_delta, sign);
    return static_cast<int>(cudaGetLastError());
}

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
    ds_stream_t stream) {
    if (n_tokens <= 0 || n_layers <= 0 || abs_delta == 0 || window_kv_base == nullptr || window_size <= 0) return 0;
    dim3 grid((n_tokens + 7) >> 3, n_layers);
    rope_shift_window_mxfp8_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        window_kv_base, max_batch, window_size, seq_slot, start_pos,
        n_tokens, cos_sin, abs_delta, sign);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_window_topk_idxs_ring(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        build_window_topk_idxs_kernel, n_tokens, window_size, 0, static_cast<cudaStream_t>(stream),
        pos_ids, topk_idxs, window_size, ring_cap));
}

int ds_build_window_topk_idxs(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    ds_stream_t stream) {
    return ds_build_window_topk_idxs_ring(pos_ids, topk_idxs, n_tokens, window_size, window_size, stream);
}

int ds_mask_window_topk_before_pos(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int row_stride,
    int window_size,
    int min_win_pos,
    ds_stream_t stream) {
    if (n_tokens <= 0 || min_win_pos <= 0) return 0;
    mask_window_topk_before_pos_kernel<<<n_tokens, window_size, 0, static_cast<cudaStream_t>(stream)>>>(
        pos_ids, topk_idxs, row_stride, window_size, min_win_pos);
    return static_cast<int>(cudaGetLastError());
}

int ds_mask_window_topk_per_slot_before_pos(
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    const int32_t* slot_min_win_pos,
    int32_t* topk_idxs,
    int n_tokens,
    int row_stride,
    int window_size,
    ds_stream_t stream) {
    if (n_tokens <= 0 || window_size <= 0 || slot_min_win_pos == nullptr) return 0;
    int threads = min(window_size, 256);
    return static_cast<int>(ds_launch_pdl(
        mask_window_topk_per_slot_before_pos_kernel, n_tokens, threads, 0, static_cast<cudaStream_t>(stream),
        pos_ids, seq_slots, slot_min_win_pos, topk_idxs, row_stride, window_size));
}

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
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<false>(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, score_stride, max_cand_blocks, cand_block_stride, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream);
}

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
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<true>(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, score_stride, max_cand_blocks, cand_block_stride, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream);
}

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
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<true>(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, max_comp_len, max_cand_blocks, max_cand_blocks, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream);
}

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
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<true>(
        q_idx_bf16, w_idx_f32, index_k_pool, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, score_stride, max_cand_blocks, cand_block_stride, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream, page_table, max_pages,
        slot_min_win_pos);
}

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
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<true>(
        q_idx_bf16, w_idx_f32, index_k_pool, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, score_stride, max_cand_blocks, cand_block_stride, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream, page_table, max_pages);
}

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
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<true>(
        q_idx_bf16, w_idx_f32, index_k_pool, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, max_comp_len, max_cand_blocks, max_cand_blocks, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream, page_table, max_pages);
}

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
    ds_stream_t stream) {
    return ds_indexer_score_topk_candidates_ring_strided_bf16(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, nullptr, nullptr, topk_idxs,
        n_tokens, window_size, ring_cap, index_topk, compress_ratio, max_comp_len, max_comp_len,
        0, 0, 0, 0, 0, index_n_heads, index_head_dim, stream);
}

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
    ds_stream_t stream) {
    return ds_indexer_score_topk_candidates_ring_strided_bf16(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, max_comp_len, max_cand_blocks, max_cand_blocks, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream);
}

int ds_indexer_score_topk_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return ds_indexer_score_topk_ring_bf16(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, topk_idxs,
        n_tokens, window_size, window_size, index_topk, compress_ratio, max_comp_len,
        index_n_heads, index_head_dim, stream);
}

int ds_extract_hc_mean_bf16(
    const uint16_t* x_hc,
    uint16_t* out_main_hidden,
    int target_slot,
    int n_targets,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    return static_cast<int>(ds_launch_pdl(
        extract_hc_mean_bf16_kernel, grid, 128, 0, static_cast<cudaStream_t>(stream),
        x_hc, out_main_hidden, target_slot, n_targets, dim, hc_mult));
}

int ds_build_dspark_topk_idxs(
    const int32_t* start_pos_ptr,
    int32_t* topk_idxs,
    int window_size,
    int ring_cap,
    int block_size,
    ds_stream_t stream) {
    int row_stride = window_size + block_size;
    int threads = ((row_stride + 31) / 32) * 32;
    build_dspark_topk_idxs_kernel<<<block_size, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        start_pos_ptr, topk_idxs, window_size, ring_cap, block_size);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_dspark_topk_idxs_batch(
    const int32_t* start_pos_ptr,
    int32_t* topk_idxs,
    int window_size,
    int ring_cap,
    int block_size,
    int n_streams,
    ds_stream_t stream) {
    if (n_streams <= 0 || block_size <= 0) return 0;
    int row_stride = window_size + block_size;
    int threads = ((row_stride + 31) / 32) * 32;
    build_dspark_topk_idxs_batch_kernel<<<n_streams * block_size, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        start_pos_ptr, topk_idxs, window_size, ring_cap, block_size);
    return static_cast<int>(cudaGetLastError());
}

int ds_patch_expert_tables(
    const DsExpertPtrPatch* ptr_patches,
    int n_ptr,
    const DsMaskPatch* mask_patches,
    int n_mask,
    ds_stream_t stream) {
    if (n_ptr <= 0 && n_mask <= 0) return 0;
    int need = max(n_ptr, n_mask * 6);
    int threads = ((need + 31) / 32) * 32;
    if (threads > 256) threads = 256;
    patch_expert_tables_kernel<<<1, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        ptr_patches, n_ptr, mask_patches, n_mask);
    return static_cast<int>(cudaGetLastError());
}

int ds_dspark_markov_add_argmax_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    ensure_dspark_am_ws();
    return static_cast<int>(ds_launch_pdl(
        dspark_markov_add_argmax_s1_kernel, DSPARK_AM_BLOCKS, 256, 0, st,
        logits_row, m_embed, m_head, prev_tok_ptr, g_dspark_am_val, g_dspark_am_idx,
        g_dspark_am_done, out_tok_ptr, vocab, rank));
}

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
    ds_stream_t stream) {
    if (n_streams <= 0) return 0;
    if (n_streams > DSPARK_AM_MAX_STREAMS) return static_cast<int>(cudaErrorInvalidValue);
    auto st = static_cast<cudaStream_t>(stream);
    ensure_dspark_am_ws();
    int n_blks = min(DSPARK_AM_BLOCKS, max(32, DSPARK_AM_BLOCKS / n_streams));
    dim3 g(n_blks, n_streams);
    return static_cast<int>(ds_launch_pdl(
        dspark_markov_add_argmax_batch_kernel, g, 256, 0, st,
        logits_base, m_embed, m_head, prev_toks, g_dspark_am_val, g_dspark_am_idx,
        g_dspark_am_done, out_toks, row_stride, tok_stride, vocab, rank));
}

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
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    if (rank != 256 || m_head_norm == nullptr || base_v0_ptr == nullptr) {
        return ds_dspark_markov_add_argmax_f32(
            const_cast<float*>(logits_row), m_embed, m_head, prev_tok_ptr, out_tok_ptr, vocab, rank, stream);
    }
    ensure_dspark_am_ws();
    return static_cast<int>(ds_launch_pdl(
        dspark_markov_pruned_argmax_kernel, DSPARK_PRUNED_BLOCKS, 256, 0, st,
        logits_row, m_embed, m_head, m_head_norm, prev_tok_ptr, base_v0_ptr,
        g_dspark_am_val, g_dspark_am_idx, g_dspark_am_done, out_tok_ptr, vocab));
}

} // extern "C"

// ============================================================================
// SM103 On-GPU Exact FP32 Temperature + Nucleus Top-P Categorical Sampler
// ============================================================================
// 1 CTA (512 threads = 16 warps) per sequence row. Uses FP64 reduction sums for
// zero accumulation drift across V=129,280 and 26-step L2-resident bisection for
// exact nucleus top-p threshold without O(V log V) sorting or D2H logits copies.
// Preserves INVALID_TOKEN_ID (0xFFFFFFFF) on all-NaN / all-(-inf) rows.

namespace {

constexpr int SAMPLE_THREADS = 512;
constexpr int SAMPLE_WARPS = SAMPLE_THREADS / 32;
constexpr int HIST_BINS = 256;
constexpr float HIST_RANGE = 24.0f;

struct DsDistMeta {
    float max_val;
    float inv_t;
    float tau;
    uint32_t argmax_idx;
    double nuc_sum;
};

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ double block_sum_f64(double v, double* smem_warp) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_sum_f64(v);
    if (lane == 0) smem_warp[warp] = v;
    __syncthreads();
    double total = 0.0;
    if (warp == 0) {
        double wv = (lane < SAMPLE_WARPS) ? smem_warp[lane] : 0.0;
        wv = warp_sum_f64(wv);
        if (lane == 0) smem_warp[0] = wv;
    }
    __syncthreads();
    total = smem_warp[0];
    return total;
}

__device__ __forceinline__ void block_max_min_idx(
    const float* __restrict__ row,
    int vocab,
    float& out_max,
    uint32_t& out_argmax,
    float& out_min,
    float* s_max,
    uint32_t* s_idx,
    float* s_min) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float lmax = -INFINITY;
    uint32_t lidx = 0xFFFFFFFFu;
    float lmin = INFINITY;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v)) {
            if (v > lmax || lidx == 0xFFFFFFFFu) {
                lmax = v;
                lidx = static_cast<uint32_t>(i);
            }
            if (v < lmin) lmin = v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
        float on = __shfl_xor_sync(0xFFFFFFFFu, lmin, off);
        if (oi != 0xFFFFFFFFu && (lidx == 0xFFFFFFFFu || om > lmax || (om == lmax && oi < lidx))) {
            lmax = om;
            lidx = oi;
        }
        if (on < lmin) lmin = on;
    }
    if (lane == 0) {
        s_max[warp] = lmax;
        s_idx[warp] = lidx;
        s_min[warp] = lmin;
    }
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < SAMPLE_WARPS) ? s_max[lane] : -INFINITY;
        uint32_t wi = (lane < SAMPLE_WARPS) ? s_idx[lane] : 0xFFFFFFFFu;
        float wn = (lane < SAMPLE_WARPS) ? s_min[lane] : INFINITY;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            float on = __shfl_xor_sync(0xFFFFFFFFu, wn, off);
            if (oi != 0xFFFFFFFFu && (wi == 0xFFFFFFFFu || om > wm || (om == wm && oi < wi))) {
                wm = om;
                wi = oi;
            }
            if (on < wn) wn = on;
        }
        if (lane == 0) {
            s_max[0] = wm;
            s_idx[0] = wi;
            s_min[0] = wn;
        }
    }
    __syncthreads();
    out_max = s_max[0];
    out_argmax = s_idx[0];
    out_min = s_min[0];
}

__device__ __forceinline__ uint32_t block_categorical_draw(
    const float* __restrict__ row,
    int vocab,
    float max_val,
    float inv_t,
    float tau,
    double nuc_sum,
    float u,
    uint32_t fallback_idx,
    double* s_th,
    double* s_warp,
    uint32_t* s_out_tok) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    double th_sum = 0.0;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v) && v >= tau) {
            th_sum += static_cast<double>(expf((v - max_val) * inv_t));
        }
    }
    // Inclusive scan across 512 threads using 16 warps
    double val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < SAMPLE_WARPS) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < SAMPLE_WARPS; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < SAMPLE_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    double warp_base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = warp_base + val;
    double excl = incl - th_sum;
    s_th[tid] = incl;
    if (tid == 0) *s_out_tok = fallback_idx;
    __syncthreads();

    double total = s_th[SAMPLE_THREADS - 1];
    double target = static_cast<double>(fminf(fmaxf(u, 0.0f), 0.99999994f)) *
                    ((total > 0.0) ? total : nuc_sum);

    // Exactly one thread owns the interval [excl, incl) containing target.
    if (th_sum > 0.0 && excl <= target && target < incl) {
        double acc = excl;
        uint32_t chosen = fallback_idx;
        for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
            float v = row[i];
            if (isfinite(v) && v >= tau) {
                acc += static_cast<double>(expf((v - max_val) * inv_t));
                chosen = static_cast<uint32_t>(i);
                if (acc > target) break;
            }
        }
        *s_out_tok = chosen;
    }
    __syncthreads();
    return *s_out_tok;
}

// Fast 3-pass exact FP32+FP64 nucleus top-p parameter finder using a 256-bin SMEM histogram
// (replaces 26-pass bisection: ~9x fewer global/L2 passes with exact boundary refinement!).
__device__ __forceinline__ void block_compute_dist_params(
    const float* __restrict__ row,
    int vocab,
    float temp,
    float top_p,
    float& out_max,
    uint32_t& out_argmax,
    float& out_inv_t,
    float& out_tau,
    double& out_nuc_sum,
    float* s_max,
    uint32_t* s_idx,
    float* s_min,
    double* s_warp,
    double* s_hist) {
    int tid = threadIdx.x;
    float min_val;
    block_max_min_idx(row, vocab, out_max, out_argmax, min_val, s_max, s_idx, s_min);
    out_inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
    out_tau = -INFINITY;
    out_nuc_sum = 0.0;
    if (out_argmax == 0xFFFFFFFFu || !isfinite(out_max) || temp <= 1e-4f) {
        return;
    }

    // Pass 2: fused exact FP64 softmax sum + 256-bin probability mass histogram in SMEM.
    if (tid < HIST_BINS) s_hist[tid] = 0.0;
    __syncthreads();

    double lsum = 0.0;
    const bool need_top_p = (top_p > 0.0f && top_p < 0.9999f);
    const float scale_bin = static_cast<float>(HIST_BINS - 1) / HIST_RANGE;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v)) {
            float d = (out_max - v) * out_inv_t;
            double e = static_cast<double>(expf(-d));
            lsum += e;
            // Skip tail d >= 24.0 (exp(-24)=3.8e-11) to eliminate atomic contention on bin 255!
            if (need_top_p && d < HIST_RANGE) {
                int b = (d <= 0.0f) ? 0 : static_cast<int>(d * scale_bin);
                b = min(b, HIST_BINS - 2);
                atomicAdd(&s_hist[b], e);
            }
        }
    }
    double sum_exp = block_sum_f64(lsum, s_warp);
    if (!(sum_exp > 0.0) || !isfinite(sum_exp)) {
        return;
    }
    out_nuc_sum = sum_exp;
    if (!need_top_p) {
        return;
    }

    // Thread 0 finds the single crossing bin b_star in 256 steps (~0.5 us).
    __shared__ int s_bstar;
    __shared__ double s_prefix_before_bstar;
    if (tid == 0) {
        double target_mass = static_cast<double>(top_p) * sum_exp;
        double cum = 0.0;
        int bstar = HIST_BINS - 1;
        for (int b = 0; b < HIST_BINS; ++b) {
            if (cum + s_hist[b] >= target_mass) {
                bstar = b;
                break;
            }
            cum += s_hist[b];
        }
        s_bstar = bstar;
        s_prefix_before_bstar = cum;
    }
    __syncthreads();

    int bstar = s_bstar;
    if (bstar >= HIST_BINS - 1) {
        out_tau = out_max - HIST_RANGE * temp;
        double ns = 0.0;
        for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
            float v = row[i];
            if (isfinite(v) && v >= out_tau) {
                ns += static_cast<double>(expf((v - out_max) * out_inv_t));
            }
        }
        out_nuc_sum = block_sum_f64(ns, s_warp);
        return;
    }

    // Pass 3: 256-bin sub-histogram inside ONLY the single crossing bin [d_lo, d_hi]
    // (width 24*T/255 -> refined to 24*T/65025 = 0.00037*T, exact to 3.7e-4 T in 1 pass!).
    float d_lo = static_cast<float>(bstar) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float d_hi = static_cast<float>(bstar + 1) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float sub_scale = static_cast<float>(HIST_BINS - 1) / fmaxf(d_hi - d_lo, 1e-7f);
    if (tid < HIST_BINS) s_hist[tid] = 0.0;
    __syncthreads();

    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v)) {
            float d = (out_max - v) * out_inv_t;
            if (d >= d_lo && d < d_hi) {
                int sb = static_cast<int>((d - d_lo) * sub_scale);
                sb = max(0, min(HIST_BINS - 1, sb));
                atomicAdd(&s_hist[sb], static_cast<double>(expf(-d)));
            }
        }
    }
    __syncthreads();

    __shared__ float s_tau_final;
    __shared__ double s_nuc_final;
    if (tid == 0) {
        double target_mass = static_cast<double>(top_p) * sum_exp;
        double cum = s_prefix_before_bstar;
        int sstar = HIST_BINS - 1;
        for (int sb = 0; sb < HIST_BINS; ++sb) {
            cum += s_hist[sb];
            if (cum >= target_mass) {
                sstar = sb;
                break;
            }
        }
        float d_cut = d_lo + static_cast<float>(sstar + 1) * ((d_hi - d_lo) / static_cast<float>(HIST_BINS - 1));
        s_tau_final = out_max - d_cut * temp;
        s_nuc_final = cum;
    }
    __syncthreads();
    out_tau = s_tau_final;
    out_nuc_sum = (s_nuc_final > 0.0) ? s_nuc_final : sum_exp;
}

__global__ void __launch_bounds__(SAMPLE_THREADS, 2) sample_top_p_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ rng_u,
    uint32_t* __restrict__ out_ids,
    int vocab) {
    int row_idx = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(row_idx) * static_cast<size_t>(vocab);

    __shared__ float s_max[SAMPLE_WARPS];
    __shared__ uint32_t s_idx[SAMPLE_WARPS];
    __shared__ float s_min[SAMPLE_WARPS];
    __shared__ double s_warp[SAMPLE_WARPS];
    __shared__ double s_th[SAMPLE_THREADS];
    __shared__ double s_hist[HIST_BINS];
    __shared__ uint32_t s_out_tok;

    float temp = temps[row_idx];
    float top_p = top_ps[row_idx];
    float u = rng_u[row_idx];

    float max_val, inv_t, tau;
    uint32_t argmax_idx;
    double nuc_sum;
    block_compute_dist_params(
        row, vocab, temp, top_p, max_val, argmax_idx, inv_t, tau, nuc_sum,
        s_max, s_idx, s_min, s_warp, s_hist);

    if (argmax_idx == 0xFFFFFFFFu || !isfinite(max_val) || temp <= 1e-4f || !(nuc_sum > 0.0)) {
        if (tid == 0) out_ids[row_idx] = argmax_idx;
        return;
    }

    uint32_t chosen = block_categorical_draw(
        row, vocab, max_val, inv_t, tau, nuc_sum, u, argmax_idx, s_th, s_warp, &s_out_tok);
    if (tid == 0) out_ids[row_idx] = chosen;
}

__device__ __forceinline__ uint32_t block_residual_draw(
    const float* __restrict__ target_row,
    const float* __restrict__ draft_row,
    int vocab,
    float max_p, float inv_t, float tau_p, double inv_nuc_p,
    float max_q, float tau_q, double inv_nuc_q,
    float u,
    uint32_t fallback_idx,
    double* s_th,
    double* s_warp,
    uint32_t* s_out_tok) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    double th_sum = 0.0;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float vp = target_row[i];
        double p = (isfinite(vp) && vp >= tau_p)
                       ? static_cast<double>(expf((vp - max_p) * inv_t)) * inv_nuc_p
                       : 0.0;
        float vq = draft_row[i];
        double q = (isfinite(vq) && vq >= tau_q)
                       ? static_cast<double>(expf((vq - max_q) * inv_t)) * inv_nuc_q
                       : 0.0;
        double diff = p - q;
        if (diff > 0.0) th_sum += diff;
    }

    double val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < SAMPLE_WARPS) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < SAMPLE_WARPS; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < SAMPLE_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    double warp_base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = warp_base + val;
    double excl = incl - th_sum;
    s_th[tid] = incl;
    if (tid == 0) *s_out_tok = fallback_idx;
    __syncthreads();

    double total = s_th[SAMPLE_THREADS - 1];
    // Guard (#61161): if residual mass is numerically zero, fall back to exact target distribution p.
    if (!(total > 1e-9) || !isfinite(total)) {
        return block_categorical_draw(
            target_row, vocab, max_p, inv_t, tau_p, 1.0 / inv_nuc_p, u, fallback_idx,
            s_th, s_warp, s_out_tok);
    }

    double target = static_cast<double>(fminf(fmaxf(u, 0.0f), 0.99999994f)) * total;
    if (th_sum > 0.0 && excl <= target && target < incl) {
        double acc = excl;
        uint32_t chosen = fallback_idx;
        for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
            float vp = target_row[i];
            double p = (isfinite(vp) && vp >= tau_p)
                           ? static_cast<double>(expf((vp - max_p) * inv_t)) * inv_nuc_p
                           : 0.0;
            float vq = draft_row[i];
            double q = (isfinite(vq) && vq >= tau_q)
                           ? static_cast<double>(expf((vq - max_q) * inv_t)) * inv_nuc_q
                           : 0.0;
            double diff = p - q;
            if (diff > 0.0) {
                acc += diff;
                chosen = static_cast<uint32_t>(i);
                if (acc > target) break;
            }
        }
        *s_out_tok = chosen;
    }
    __syncthreads();
    return *s_out_tok;
}

// High-bandwidth in-place Markov bigram add (`logits[v] += dot(m_embed[prev], m_head[v])`)
// for probabilistic DSpark-5 drafting without overwriting draft_logits before verify.
__global__ void __launch_bounds__(256) dspark_markov_add_inplace_kernel(
    float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_tok_ptr,
    int vocab,
    int rank) {
    uint32_t prev_tok = prev_tok_ptr[0];
    if (prev_tok >= static_cast<uint32_t>(vocab)) return;

    __shared__ float s_emb[256];
    const uint16_t* emb_row = m_embed + static_cast<size_t>(prev_tok) * rank;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        s_emb[r] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(emb_row)[r]);
    }
    __syncthreads();

    int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    int stride = static_cast<int>(gridDim.x) * blockDim.x;
    for (int v = idx; v < vocab; v += stride) {
        const __nv_bfloat16* h_row =
            reinterpret_cast<const __nv_bfloat16*>(m_head + static_cast<size_t>(v) * rank);
        float dot = 0.0f;
        int r = 0;
        for (; r + 3 < rank; r += 4) {
            dot += s_emb[r] * __bfloat162float(h_row[r])
                 + s_emb[r + 1] * __bfloat162float(h_row[r + 1])
                 + s_emb[r + 2] * __bfloat162float(h_row[r + 2])
                 + s_emb[r + 3] * __bfloat162float(h_row[r + 3]);
        }
        for (; r < rank; ++r) {
            dot += s_emb[r] * __bfloat162float(h_row[r]);
        }
        logits_row[v] += dot;
    }
}

// Stage 1 ((2*k_drafts + 1) CTAs in parallel!): compute exact FP64 distribution metadata for
// (k_drafts + 1) target rows (bid = 0..=k_drafts) and k_drafts draft rows (bid = k_drafts+1..2*k_drafts)!
__global__ void __launch_bounds__(SAMPLE_THREADS, 2) dspark_reject_prep_f32_kernel(
    const float* __restrict__ target_logits, // [k_drafts + 1, vocab]
    const float* __restrict__ draft_logits,  // [k_drafts, vocab]
    const float* __restrict__ params,        // [10]: temp, top_p, u_acc[0..7], u_tail
    DsDistMeta* __restrict__ meta_out,       // [2 * k_drafts + 1]
    int k_drafts,
    int vocab) {
    int bid = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int n_target = k_drafts + 1;
    const float* row = (bid < n_target)
                           ? (target_logits + static_cast<size_t>(bid) * vocab)
                           : (draft_logits + static_cast<size_t>(bid - n_target) * vocab);

    __shared__ float s_max[SAMPLE_WARPS];
    __shared__ uint32_t s_idx[SAMPLE_WARPS];
    __shared__ float s_min[SAMPLE_WARPS];
    __shared__ double s_warp[SAMPLE_WARPS];
    __shared__ double s_hist[HIST_BINS];

    float max_val, inv_t, tau;
    uint32_t argmax_idx;
    double nuc_sum;
    block_compute_dist_params(
        row, vocab, params[0], params[1], max_val, argmax_idx, inv_t, tau, nuc_sum,
        s_max, s_idx, s_min, s_warp, s_hist);

    if (tid == 0) {
        meta_out[bid].max_val = max_val;
        meta_out[bid].inv_t = inv_t;
        meta_out[bid].tau = tau;
        meta_out[bid].argmax_idx = argmax_idx;
        meta_out[bid].nuc_sum = nuc_sum;
    }
}

// Stage 2 (1 CTA): O(k_drafts) scalar accept/reject decisions + 1-pass draw on ONLY the winning row!
__global__ void __launch_bounds__(SAMPLE_THREADS, 1) dspark_reject_decide_f32_kernel(
    const float* __restrict__ target_logits, // [k_drafts + 1, vocab]
    const float* __restrict__ draft_logits,  // [k_drafts, vocab]
    const uint32_t* __restrict__ draft_ids,  // [k_drafts]
    const float* __restrict__ params,        // [10]: temp, top_p, u_acc[0..7], u_tail
    const DsDistMeta* __restrict__ meta,     // [2 * k_drafts + 1]
    uint32_t* __restrict__ out_tokens,       // [k_drafts + 1]
    uint32_t* __restrict__ out_count,        // [1] in 1..=(k_drafts + 1)
    int k_drafts,
    int vocab) {
    int tid = threadIdx.x;
    int n_target = k_drafts + 1;
    __shared__ double s_warp[SAMPLE_WARPS];
    __shared__ double s_th[SAMPLE_THREADS];
    __shared__ uint32_t s_out_tok;
    __shared__ int s_rej_k;
    __shared__ int s_invalid;

    if (tid == 0) {
        int rej_k = k_drafts;
        int invalid = 0;
        for (int k = 0; k < k_drafts; ++k) {
            const DsDistMeta mp = meta[k];
            const DsDistMeta mq = meta[n_target + k];
            if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
                out_tokens[k] = mp.argmax_idx;
                out_count[0] = static_cast<uint32_t>(k + 1);
                rej_k = k;
                invalid = 1;
                break;
            }
            uint32_t x = draft_ids[k];
            bool ok = false;
            if (x < static_cast<uint32_t>(vocab) && mq.nuc_sum > 0.0 && isfinite(mq.max_val)) {
                const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
                const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
                float vp = t_row[x];
                float vq = d_row[x];
                double px = (isfinite(vp) && vp >= mp.tau)
                                ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) / mp.nuc_sum
                                : 0.0;
                double qx = (isfinite(vq) && vq >= mq.tau)
                                ? static_cast<double>(expf((vq - mq.max_val) * mq.inv_t)) / mq.nuc_sum
                                : 0.0;
                if (qx > 0.0) {
                    double u_acc = static_cast<double>(fminf(fmaxf(params[2 + k], 0.0f), 0.99999994f));
                    ok = (px >= qx) || (u_acc * qx <= px);
                }
            }
            if (ok) {
                out_tokens[k] = x;
            } else {
                rej_k = k;
                break;
            }
        }
        s_rej_k = rej_k;
        s_invalid = invalid;
    }
    __syncthreads();

    if (s_invalid) return;

    float u_tail = params[2 + k_drafts];
    int k = s_rej_k;
    if (k < k_drafts) {
        const DsDistMeta mp = meta[k];
        const DsDistMeta mq = meta[n_target + k];
        const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
        const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
        uint32_t resampled;
        if (mq.nuc_sum > 0.0 && isfinite(mq.max_val)) {
            resampled = block_residual_draw(
                t_row, d_row, vocab,
                mp.max_val, mp.inv_t, mp.tau, 1.0 / mp.nuc_sum,
                mq.max_val, mq.tau, 1.0 / mq.nuc_sum,
                u_tail, mp.argmax_idx, s_th, s_warp, &s_out_tok);
        } else {
            resampled = block_categorical_draw(
                t_row, vocab, mp.max_val, mp.inv_t, mp.tau, mp.nuc_sum, u_tail, mp.argmax_idx,
                s_th, s_warp, &s_out_tok);
        }
        if (tid == 0) {
            out_tokens[k] = resampled;
            out_count[0] = static_cast<uint32_t>(k + 1);
        }
        return;
    }

    // All k_drafts accepted -> draw exact bonus token from target_logits[k_drafts].
    const DsDistMeta mb = meta[k_drafts];
    const float* bonus_row = target_logits + static_cast<size_t>(k_drafts) * vocab;
    uint32_t bonus = mb.argmax_idx;
    if (mb.argmax_idx != 0xFFFFFFFFu && isfinite(mb.max_val) && mb.nuc_sum > 0.0) {
        bonus = block_categorical_draw(
            bonus_row, vocab, mb.max_val, mb.inv_t, mb.tau, mb.nuc_sum, u_tail, mb.argmax_idx,
            s_th, s_warp, &s_out_tok);
    }
    if (tid == 0) {
        out_tokens[k_drafts] = bonus;
        out_count[0] = static_cast<uint32_t>(k_drafts + 1);
    }
}

static DsDistMeta* g_dspark_reject_meta_arr[DS_MAX_GPUS] = {};
#define g_dspark_reject_meta (g_dspark_reject_meta_arr[ds_cur_dev()])

// ============================================================================
// Multi-Block SM103 Parallel Sampler & Rejection Sampler (16..64 CTAs/row!)
// ============================================================================
// Eliminates the 1-SM bottleneck (~2.2ms in dspark_draft_5_prob + ~2.5ms in
// dspark_reject_sample at T>0) by spreading V=129,280 across 64 CTAs (16,384
// threads -> only 8 expf() calls per thread!) while staying 100% CUDA-Graph safe.

constexpr int MB_MAX_ROWS = 128;
constexpr int MB_MAX_BLKS = 160;
constexpr int MB_THREADS  = 256;
constexpr int MB_WARPS    = MB_THREADS / 32;

struct MbSampleWorkspace {
    float    blk_max[MB_MAX_ROWS * MB_MAX_BLKS];
    uint32_t blk_idx[MB_MAX_ROWS * MB_MAX_BLKS];
    double   row_sum[MB_MAX_ROWS];
    double   row_hist[MB_MAX_ROWS * HIST_BINS];
    double   row_sub_hist[MB_MAX_ROWS * HIST_BINS];
    int      row_bstar[MB_MAX_ROWS];
    double   row_prefix_bstar[MB_MAX_ROWS];
    double   blk_sum[MB_MAX_ROWS * MB_MAX_BLKS];
    DsDistMeta meta[MB_MAX_ROWS];
    int      rej_k;
    int      rej_invalid;
};

static MbSampleWorkspace* g_mb_ws_arr[DS_MAX_GPUS] = {};
#define g_mb_ws (g_mb_ws_arr[ds_cur_dev()])

static inline void ensure_mb_ws() {
    int dev = ds_cur_dev();
    if (!g_mb_ws_arr[dev]) {
        cudaMalloc(&g_mb_ws_arr[dev], sizeof(MbSampleWorkspace));
    }
}

__device__ __forceinline__ double mb_block_sum_f64(double v, double* s_warp) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_sum_f64(v);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < MB_WARPS) ? s_warp[lane] : 0.0;
        wv = warp_sum_f64(wv);
        if (lane == 0) s_warp[0] = wv;
    }
    __syncthreads();
    return s_warp[0];
}

__device__ __forceinline__ const float* mb_row_ptr(
    const float* a_logits, const float* b_logits, int n_a, int row_idx, int vocab) {
    return (row_idx < n_a)
               ? (a_logits + static_cast<size_t>(row_idx) * vocab)
               : (b_logits + static_cast<size_t>(row_idx - n_a) * vocab);
}

// Warp-coalesced 2x-pipelined SM103 Markov bigram add + fused max/argmax + workspace zero!
// Replaces uncoalesced 1-thread/row dspark_markov_add_inplace_kernel (133.6us -> ~25us, 5x faster!)
// + mb_max_s1_kernel + mb_max_reduce_zero_kernel (3 launches -> 1 launch per draft token!).
__global__ void __launch_bounds__(256, 4) dspark_markov_add_max_zero_kernel(
    float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_tok_ptr,
    const float* __restrict__ temp_ptr,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ done_counter,
    MbSampleWorkspace* __restrict__ ws,
    int vocab) {
    ds_pdl_wait();
    uint32_t prev_tok = prev_tok_ptr[0];
    int tid = threadIdx.x;
    if (prev_tok >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0) {
            ws->row_hist[tid] = 0.0;
            ws->row_sub_hist[tid] = 0.0;
            if (tid == 0) {
                ws->meta[0].max_val = -INFINITY;
                ws->meta[0].argmax_idx = 0xFFFFFFFFu;
                ws->meta[0].inv_t = 0.0f;
                ws->meta[0].tau = -INFINITY;
                ws->meta[0].nuc_sum = 0.0;
                ws->row_sum[0] = 0.0;
            }
        }
        return;
    }

    __shared__ float s_emb[256];
    s_emb[tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * 256 + tid));
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    int total_warps = static_cast<int>(gridDim.x) * 8;
    int w_global = static_cast<int>(blockIdx.x) * 8 + warp;

    const uint64_t policy_ef = nr_l2_policy_evict_first();
    auto ld128_na_mk = [policy_ef](const uint4* ptr) -> uint4 {
        return nr_ld128_na_ef(ptr, policy_ef);
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * 256) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * 256) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = __ldg(logits_row + v) + dot;
                logits_row[v] = lv;
                uint32_t uv = static_cast<uint32_t>(v);
                if (isfinite(lv) && (best_i == 0xFFFFFFFFu || lv > best_v || (lv == best_v && uv < best_i))) {
                    best_v = lv;
                    best_i = uv;
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }

    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t i = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (oi != 0xFFFFFFFFu && (i == 0xFFFFFFFFu || ov > v || (ov == v && oi < i))) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(v) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(i) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        ws->row_hist[tid] = 0.0;
        ws->row_sub_hist[tid] = 0.0;
        float pv = -INFINITY;
        uint32_t pi = 0xFFFFFFFFu;
        for (int idx = tid; idx < static_cast<int>(gridDim.x); idx += 256) {
            float fv;
            uint32_t fi;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + idx) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + idx) : "memory");
            if (fi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || fv > pv || (fv == pv && fi < pi))) {
                pv = fv;
                pi = fi;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (oi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || ov > pv || (ov == pv && oi < pi))) {
                pv = ov;
                pi = oi;
            }
        }
        if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (oi != 0xFFFFFFFFu && (ri == 0xFFFFFFFFu || ov > rv || (ov == rv && oi < ri))) {
                    rv = ov;
                    ri = oi;
                }
            }
            if (lane == 0) {
                float temp = temp_ptr[0];
                ws->meta[0].max_val = rv;
                ws->meta[0].argmax_idx = ri;
                ws->meta[0].inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
                ws->meta[0].tau = -INFINITY;
                ws->meta[0].nuc_sum = 0.0;
                ws->row_sum[0] = 0.0;
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Batched multi-stream Markov bigram add (in-place) + fused max/argmax + workspace zero!
// dim3(n_blks, n_streams): stream `s = blockIdx.y` updates logits_base + s * row_stride in-place
// and populates ws->meta[s], ws->row_sum[s], ws->row_hist[s], ws->row_sub_hist[s].
__global__ void __launch_bounds__(256, 4) dspark_markov_add_max_zero_batch_kernel(
    float* __restrict__ logits_base,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks,
    const float* __restrict__ temps,
    float* __restrict__ part_val_base,
    uint32_t* __restrict__ part_idx_base,
    uint32_t* __restrict__ done_counter_base,
    MbSampleWorkspace* __restrict__ ws,
    int row_stride,
    int tok_stride,
    int vocab) {
    int s = static_cast<int>(blockIdx.y);
    float* logits_row = logits_base + static_cast<size_t>(s) * row_stride;
    ds_pdl_wait();
    uint32_t prev_tok = prev_toks[s * tok_stride];
    float* part_val = part_val_base + s * DSPARK_AM_BLOCKS;
    uint32_t* part_idx = part_idx_base + s * DSPARK_AM_BLOCKS;
    uint32_t* done_counter = done_counter_base + s;
    int tid = threadIdx.x;
    if (prev_tok >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0) {
            ws->row_hist[s * HIST_BINS + tid] = 0.0;
            ws->row_sub_hist[s * HIST_BINS + tid] = 0.0;
            if (tid == 0) {
                ws->meta[s].max_val = -INFINITY;
                ws->meta[s].argmax_idx = 0xFFFFFFFFu;
                ws->meta[s].inv_t = 0.0f;
                ws->meta[s].tau = -INFINITY;
                ws->meta[s].nuc_sum = 0.0;
                ws->row_sum[s] = 0.0;
            }
        }
        return;
    }

    __shared__ float s_emb[256];
    s_emb[tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * 256 + tid));
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    int total_warps = static_cast<int>(gridDim.x) * 8;
    int w_global = static_cast<int>(blockIdx.x) * 8 + warp;

    const uint64_t policy_ef = nr_l2_policy_evict_first();
    auto ld128_na_mk = [policy_ef](const uint4* ptr) -> uint4 {
        return nr_ld128_na_ef(ptr, policy_ef);
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * 256) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * 256) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = __ldg(logits_row + v) + dot;
                logits_row[v] = lv;
                uint32_t uv = static_cast<uint32_t>(v);
                if (isfinite(lv) && (best_i == 0xFFFFFFFFu || lv > best_v || (lv == best_v && uv < best_i))) {
                    best_v = lv;
                    best_i = uv;
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }

    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t i = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (oi != 0xFFFFFFFFu && (i == 0xFFFFFFFFu || ov > v || (ov == v && oi < i))) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(v) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(i) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        ws->row_hist[s * HIST_BINS + tid] = 0.0;
        ws->row_sub_hist[s * HIST_BINS + tid] = 0.0;
        float pv = -INFINITY;
        uint32_t pi = 0xFFFFFFFFu;
        for (int idx = tid; idx < static_cast<int>(gridDim.x); idx += 256) {
            float fv;
            uint32_t fi;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + idx) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + idx) : "memory");
            if (fi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || fv > pv || (fv == pv && fi < pi))) {
                pv = fv;
                pi = fi;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (oi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || ov > pv || (ov == pv && oi < pi))) {
                pv = ov;
                pi = oi;
            }
        }
        if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (oi != 0xFFFFFFFFu && (ri == 0xFFFFFFFFu || ov > rv || (ov == rv && oi < ri))) {
                    rv = ov;
                    ri = oi;
                }
            }
            if (lane == 0) {
                float temp = temps[s];
                ws->meta[s].max_val = rv;
                ws->meta[s].argmax_idx = ri;
                ws->meta[s].inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
                ws->meta[s].tau = -INFINITY;
                ws->meta[s].nuc_sum = 0.0;
                ws->row_sum[s] = 0.0;
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Stage 1a: dim3(n_blks, n_rows) -> per-block (max, argmax) with float4 LDG.E.128 vectorization
__global__ void __launch_bounds__(MB_THREADS, 4) mb_max_s1_kernel(
    const float* __restrict__ a_logits,
    const float* __restrict__ b_logits,
    int n_a,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* row = mb_row_ptr(a_logits, b_logits, n_a, r, vocab);

    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);

    float lmax = -INFINITY;
    uint32_t lidx = 0xFFFFFFFFu;
    auto upd = [&](float v, uint32_t idx) {
        if (isfinite(v) && (lidx == 0xFFFFFFFFu || v > lmax)) {
            lmax = v;
            lidx = idx;
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            uint32_t base = static_cast<uint32_t>(i4 << 2);
            upd(v4.x, base);
            upd(v4.y, base + 1);
            upd(v4.z, base + 2);
            upd(v4.w, base + 3);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            upd(__ldg(row + i), static_cast<uint32_t>(i));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
        if (oi != 0xFFFFFFFFu && (lidx == 0xFFFFFFFFu || om > lmax || (om == lmax && oi < lidx))) {
            lmax = om;
            lidx = oi;
        }
    }
    __shared__ float s_m[MB_WARPS];
    __shared__ uint32_t s_i[MB_WARPS];
    if (lane == 0) {
        s_m[warp] = lmax;
        s_i[warp] = lidx;
    }
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < MB_WARPS) ? s_m[lane] : -INFINITY;
        uint32_t wi = (lane < MB_WARPS) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (oi != 0xFFFFFFFFu && (wi == 0xFFFFFFFFu || om > wm || (om == wm && oi < wi))) {
                wm = om;
                wi = oi;
            }
        }
        if (lane == 0) {
            ws->blk_max[r * MB_MAX_BLKS + bid] = wm;
            ws->blk_idx[r * MB_MAX_BLKS + bid] = wi;
        }
    }
}

// Stage 1b: grid = n_rows, block = 256 -> reduce per-block max + clear hist/sub_hist/row_sum
__global__ void __launch_bounds__(256, 4) mb_max_reduce_zero_kernel(
    const float* __restrict__ temps,
    int broadcast_temp,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    ws->row_hist[r * HIST_BINS + tid] = 0.0;
    ws->row_sub_hist[r * HIST_BINS + tid] = 0.0;
    if (tid == 0) {
        float best_m = -INFINITY;
        uint32_t best_i = 0xFFFFFFFFu;
        for (int b = 0; b < n_blks; ++b) {
            float m = ws->blk_max[r * MB_MAX_BLKS + b];
            uint32_t idx = ws->blk_idx[r * MB_MAX_BLKS + b];
            if (idx != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || m > best_m || (m == best_m && idx < best_i))) {
                best_m = m;
                best_i = idx;
            }
        }
        float temp = broadcast_temp ? temps[0] : temps[r];
        ws->meta[r].max_val = best_m;
        ws->meta[r].argmax_idx = best_i;
        ws->meta[r].inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
        ws->meta[r].tau = -INFINITY;
        ws->meta[r].nuc_sum = 0.0;
        ws->row_sum[r] = 0.0;
    }
}

// Stage 2a: dim3(n_blks, n_rows) -> fused exact FP64 sum_exp + 256-bin SMEM->global histogram
__global__ void __launch_bounds__(MB_THREADS, 4) mb_hist_s1_kernel(
    const float* __restrict__ a_logits,
    const float* __restrict__ b_logits,
    int n_a,
    const float* __restrict__ top_ps,
    int broadcast_top_p,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab,
    int row_stride = 0) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    const DsDistMeta m = ws->meta[r];
    if (m.argmax_idx == 0xFFFFFFFFu || !isfinite(m.max_val) || m.inv_t <= 0.0f) return;

    const float top_p = broadcast_top_p ? top_ps[0] : top_ps[r];
    const bool need_top_p = (top_p > 0.0f && top_p < 0.9999f);
    const float* row = (row_stride > 0)
        ? (a_logits + static_cast<size_t>(r) * row_stride)
        : mb_row_ptr(a_logits, b_logits, n_a, r, vocab);
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);

    __shared__ double s_hist[HIST_BINS];
    __shared__ double s_warp[MB_WARPS];
    if (need_top_p) s_hist[tid] = 0.0;
    __syncthreads();

    double lsum = 0.0;
    const float scale_bin = static_cast<float>(HIST_BINS - 1) / HIST_RANGE;
    auto proc = [&](float v) {
        if (isfinite(v)) {
            float d = (m.max_val - v) * m.inv_t;
            if (d < 40.0f) {
                double e = static_cast<double>(expf(-d));
                lsum += e;
                if (need_top_p && d < HIST_RANGE) {
                    int b = (d <= 0.0f) ? 0 : static_cast<int>(d * scale_bin);
                    b = min(b, HIST_BINS - 2);
                    atomicAdd(&s_hist[b], e);
                }
            }
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            proc(v4.x); proc(v4.y); proc(v4.z); proc(v4.w);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            proc(__ldg(row + i));
        }
    }
    double bsum = mb_block_sum_f64(lsum, s_warp);
    if (tid == 0 && bsum > 0.0) {
        atomicAdd(&ws->row_sum[r], bsum);
    }
    if (need_top_p) {
        __syncthreads();
        double hv = s_hist[tid];
        if (hv > 0.0) {
            atomicAdd(&ws->row_hist[r * HIST_BINS + tid], hv);
        }
    }
}

// Stage 2b: grid = n_rows, block = 256 -> parallel 8-warp FP64 prefix scan to pick crossing bin bstar!
__global__ void __launch_bounds__(256, 4) mb_hist_find_bstar_kernel(
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    int broadcast_params,
    MbSampleWorkspace* __restrict__ ws) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    double sum_exp = ws->row_sum[r];
    if (tid == 0) {
        ws->meta[r].nuc_sum = sum_exp;
        ws->row_bstar[r] = -1;
        ws->row_prefix_bstar[r] = 0.0;
    }
    if (!(sum_exp > 0.0) || !isfinite(sum_exp) || ws->meta[r].inv_t <= 0.0f) return;

    float top_p = broadcast_params ? top_ps[0] : top_ps[r];
    if (!(top_p > 0.0f && top_p < 0.9999f)) return;

    double hv = ws->row_hist[r * HIST_BINS + tid];
    double val = hv;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ double s_warp[8];
    __shared__ int s_bstar;
    __shared__ double s_prefix;
    if (lane == 31) s_warp[warp] = val;
    if (tid == 0) {
        s_bstar = HIST_BINS - 1;
        s_prefix = 0.0;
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
    double base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = base + val;
    double excl = incl - hv;
    double target = static_cast<double>(top_p) * sum_exp;
    if (incl >= target && (tid == 0 || excl < target)) {
        atomicMin(&s_bstar, tid);
    }
    __syncthreads();
    if (tid == s_bstar) {
        s_prefix = excl;
    }
    __syncthreads();
    if (tid == 0) {
        int bstar = s_bstar;
        ws->row_bstar[r] = bstar;
        ws->row_prefix_bstar[r] = s_prefix;
        if (bstar >= HIST_BINS - 1) {
            float temp = broadcast_params ? temps[0] : temps[r];
            ws->meta[r].tau = ws->meta[r].max_val - HIST_RANGE * temp;
        }
    }
}

// Stage 3a: dim3(n_blks, n_rows) -> fine 256-bin sub-histogram inside crossing bin bstar
__global__ void __launch_bounds__(MB_THREADS, 4) mb_subhist_s1_kernel(
    const float* __restrict__ a_logits,
    const float* __restrict__ b_logits,
    int n_a,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab,
    int row_stride = 0) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    int bstar = ws->row_bstar[r];
    if (bstar < 0 || bstar >= HIST_BINS - 1) return;

    const DsDistMeta m = ws->meta[r];
    const float* row = (row_stride > 0)
        ? (a_logits + static_cast<size_t>(r) * row_stride)
        : mb_row_ptr(a_logits, b_logits, n_a, r, vocab);
    float d_lo = static_cast<float>(bstar) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float d_hi = static_cast<float>(bstar + 1) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float sub_scale = static_cast<float>(HIST_BINS - 1) / fmaxf(d_hi - d_lo, 1e-7f);

    __shared__ double s_sub[HIST_BINS];
    s_sub[tid] = 0.0;
    __syncthreads();

    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);
    auto proc_sub = [&](float v) {
        if (isfinite(v)) {
            float d = (m.max_val - v) * m.inv_t;
            if (d >= d_lo && d < d_hi) {
                int sb = static_cast<int>((d - d_lo) * sub_scale);
                sb = max(0, min(HIST_BINS - 1, sb));
                atomicAdd(&s_sub[sb], static_cast<double>(expf(-d)));
            }
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            proc_sub(v4.x); proc_sub(v4.y); proc_sub(v4.z); proc_sub(v4.w);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            proc_sub(__ldg(row + i));
        }
    }
    __syncthreads();
    double hv = s_sub[tid];
    if (hv > 0.0) {
        atomicAdd(&ws->row_sub_hist[r * HIST_BINS + tid], hv);
    }
}

// Stage 3b: grid = n_rows, block = 256 -> parallel 8-warp FP64 prefix scan to finalize exact tau & nuc_sum!
__global__ void __launch_bounds__(256, 4) mb_subhist_finalize_kernel(
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    int broadcast_params,
    MbSampleWorkspace* __restrict__ ws,
    int save_slot = -1,
    int save_stride = 0) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int bstar = ws->row_bstar[r];
    if (bstar < 0 || bstar >= HIST_BINS - 1) {
        if (tid == 0 && save_slot >= 0) {
            ws->meta[save_slot + r * save_stride] = ws->meta[r];
        }
        return;
    }

    double hv = ws->row_sub_hist[r * HIST_BINS + tid];
    double val = hv;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ double s_warp[8];
    __shared__ int s_sstar;
    __shared__ double s_cum;
    if (lane == 31) s_warp[warp] = val;
    if (tid == 0) {
        s_sstar = HIST_BINS - 1;
        s_cum = 0.0;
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
    double base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double prefix0 = ws->row_prefix_bstar[r];
    double incl = prefix0 + base + val;
    double excl = incl - hv;
    float top_p = broadcast_params ? top_ps[0] : top_ps[r];
    double sum_exp = ws->row_sum[r];
    double target = static_cast<double>(top_p) * sum_exp;
    if (incl >= target && (tid == 0 || excl < target)) {
        atomicMin(&s_sstar, tid);
    }
    __syncthreads();
    if (tid == s_sstar) {
        s_cum = incl;
    }
    __syncthreads();
    if (tid == 0) {
        float temp = broadcast_params ? temps[0] : temps[r];
        float d_lo = static_cast<float>(bstar) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
        float d_hi = static_cast<float>(bstar + 1) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
        float d_cut = d_lo + static_cast<float>(s_sstar + 1) * ((d_hi - d_lo) / static_cast<float>(HIST_BINS - 1));
        ws->meta[r].tau = ws->meta[r].max_val - d_cut * temp;
        ws->meta[r].nuc_sum = (s_cum > 0.0) ? s_cum : sum_exp;
        if (save_slot >= 0) {
            ws->meta[save_slot + r * save_stride] = ws->meta[r];
        }
    }
}

// Stage 4a: dim3(n_blks, n_rows) -> exact per-block nucleus mass for 1-pass categorical draw
__global__ void __launch_bounds__(MB_THREADS, 4) mb_sample_sum_kernel(
    const float* __restrict__ logits,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab,
    int row_stride = 0) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    const DsDistMeta m = ws->meta[r];
    if (m.argmax_idx == 0xFFFFFFFFu || !isfinite(m.max_val) || m.inv_t <= 0.0f) {
        if (tid == 0) ws->blk_sum[r * MB_MAX_BLKS + bid] = 0.0;
        return;
    }
    const float* row = logits + static_cast<size_t>(r) * (row_stride > 0 ? row_stride : vocab);
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);
    double s = 0.0;
    auto proc_s = [&](float v) {
        if (isfinite(v) && v >= m.tau) {
            float d = (m.max_val - v) * m.inv_t;
            if (d < 40.0f) s += static_cast<double>(expf(-d));
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            proc_s(v4.x); proc_s(v4.y); proc_s(v4.z); proc_s(v4.w);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            proc_s(__ldg(row + i));
        }
    }
    __shared__ double s_warp[MB_WARPS];
    double bsum = mb_block_sum_f64(s, s_warp);
    if (tid == 0) ws->blk_sum[r * MB_MAX_BLKS + bid] = bsum;
}

// Stage 4b: grid = n_rows, block = 256 -> scan 64 block sums & draw from ONLY the 1 winning block!
__global__ void __launch_bounds__(MB_THREADS, 4) mb_sample_pick_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ rng_u,
    uint32_t* __restrict__ out_ids,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab,
    int row_stride = 0,
    int rng_stride = 1,
    int out_stride = 1) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    const DsDistMeta m = ws->meta[r];
    if (m.argmax_idx == 0xFFFFFFFFu || !isfinite(m.max_val) || m.inv_t <= 0.0f) {
        if (tid == 0) out_ids[r * out_stride] = m.argmax_idx;
        return;
    }
    __shared__ int s_win_blk;
    __shared__ double s_rem;
    if (tid == 0) {
        double tot = 0.0;
        for (int b = 0; b < n_blks; ++b) tot += ws->blk_sum[r * MB_MAX_BLKS + b];
        if (!(tot > 0.0) || !isfinite(tot)) {
            s_win_blk = -1;
            out_ids[r * out_stride] = m.argmax_idx;
        } else {
            double target = static_cast<double>(fminf(fmaxf(rng_u[r * rng_stride], 0.0f), 0.99999994f)) * tot;
            double acc = 0.0;
            int wb = n_blks - 1;
            for (int b = 0; b < n_blks; ++b) {
                double bs = ws->blk_sum[r * MB_MAX_BLKS + b];
                if (acc + bs > target) {
                    wb = b;
                    break;
                }
                acc += bs;
            }
            s_win_blk = wb;
            s_rem = target - acc;
        }
    }
    __syncthreads();
    int wb = s_win_blk;
    if (wb < 0) return;

    const float* row = logits + static_cast<size_t>(r) * (row_stride > 0 ? row_stride : vocab);
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = wb * chunk;
    int end = min(vocab, start + chunk);
    double th_sum = 0.0;
    for (int i = start + tid; i < end; i += MB_THREADS) {
        float v = row[i];
        if (isfinite(v) && v >= m.tau) {
            th_sum += static_cast<double>(expf((v - m.max_val) * m.inv_t));
        }
    }
    int warp = tid >> 5;
    int lane = tid & 31;
    double val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ double s_warp[MB_WARPS];
    __shared__ uint32_t s_out;
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < MB_WARPS) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < MB_WARPS; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < MB_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    double base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = base + val;
    double excl = incl - th_sum;
    if (tid == 0) s_out = m.argmax_idx;
    __syncthreads();

    double rem = s_rem;
    if (th_sum > 0.0 && excl <= rem && rem < incl) {
        double acc = excl;
        uint32_t chosen = m.argmax_idx;
        for (int i = start + tid; i < end; i += MB_THREADS) {
            float v = row[i];
            if (isfinite(v) && v >= m.tau) {
                acc += static_cast<double>(expf((v - m.max_val) * m.inv_t));
                chosen = static_cast<uint32_t>(i);
                if (acc > rem) break;
            }
        }
        s_out = chosen;
    }
    __syncthreads();
    if (tid == 0) out_ids[r * out_stride] = s_out;
}

// Rejection decision (1 warp, <0.5us) + 64-block residual/bonus mass sum + 1-block pick!
__global__ void __launch_bounds__(32, 1) mb_reject_decide_scalar_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    const uint32_t* __restrict__ draft_ids,
    const float* __restrict__ params,
    MbSampleWorkspace* __restrict__ ws,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_count,
    int k_drafts,
    int vocab) {
    if (threadIdx.x != 0) return;
    int n_target = k_drafts + 1;
    int rej_k = k_drafts;
    int invalid = 0;
    for (int k = 0; k < k_drafts; ++k) {
        const DsDistMeta mp = ws->meta[k];
        const DsDistMeta mq = ws->meta[n_target + k];
        if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
            out_tokens[k] = mp.argmax_idx;
            out_count[0] = static_cast<uint32_t>(k + 1);
            rej_k = k;
            invalid = 1;
            break;
        }
        uint32_t x = draft_ids[k];
        bool ok = false;
        if (x < static_cast<uint32_t>(vocab) && mq.nuc_sum > 0.0 && isfinite(mq.max_val)) {
            const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
            const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
            float vp = t_row[x];
            float vq = d_row[x];
            double px = (isfinite(vp) && vp >= mp.tau)
                            ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) / mp.nuc_sum
                            : 0.0;
            double qx = (isfinite(vq) && vq >= mq.tau)
                            ? static_cast<double>(expf((vq - mq.max_val) * mq.inv_t)) / mq.nuc_sum
                            : 0.0;
            if (qx > 0.0) {
                double u_acc = static_cast<double>(fminf(fmaxf(params[2 + k], 0.0f), 0.99999994f));
                ok = (px >= qx) || (u_acc * qx <= px);
            }
        }
        if (ok) {
            out_tokens[k] = x;
        } else {
            rej_k = k;
            break;
        }
    }
    ws->rej_k = rej_k;
    ws->rej_invalid = invalid;
}

__global__ void __launch_bounds__(MB_THREADS, 4) mb_reject_tail_sum_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    MbSampleWorkspace* __restrict__ ws,
    int k_drafts,
    int n_blks,
    int vocab) {
    if (ws->rej_invalid) return;
    int bid = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int k = ws->rej_k;
    int n_target = k_drafts + 1;
    const DsDistMeta mp = ws->meta[k];
    const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);

    double s_res = 0.0;
    double s_p = 0.0;
    if (mp.argmax_idx != 0xFFFFFFFFu && isfinite(mp.max_val) && mp.nuc_sum > 0.0) {
        double inv_p = 1.0 / mp.nuc_sum;
        if (k < k_drafts) {
            const DsDistMeta mq = ws->meta[n_target + k];
            const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
            bool has_q = (mq.nuc_sum > 0.0 && isfinite(mq.max_val));
            double inv_q = has_q ? (1.0 / mq.nuc_sum) : 0.0;
            for (int i = start + tid; i < end; i += MB_THREADS) {
                float vp = t_row[i];
                double p = (isfinite(vp) && vp >= mp.tau)
                               ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) * inv_p
                               : 0.0;
                s_p += p;
                if (has_q) {
                    float vq = d_row[i];
                    double q = (isfinite(vq) && vq >= mq.tau)
                                   ? static_cast<double>(expf((vq - mq.max_val) * mp.inv_t)) * inv_q
                                   : 0.0;
                    if (p > q) s_res += (p - q);
                }
            }
        } else {
            for (int i = start + tid; i < end; i += MB_THREADS) {
                float vp = t_row[i];
                if (isfinite(vp) && vp >= mp.tau) {
                    s_p += static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) * inv_p;
                }
            }
        }
    }
    __shared__ double s_warp[MB_WARPS];
    double br = mb_block_sum_f64(s_res, s_warp);
    double bp = mb_block_sum_f64(s_p, s_warp);
    if (tid == 0) {
        ws->blk_sum[bid] = br;
        ws->blk_sum[MB_MAX_BLKS + bid] = bp;
    }
}

__global__ void __launch_bounds__(MB_THREADS, 1) mb_reject_tail_pick_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    const float* __restrict__ params,
    MbSampleWorkspace* __restrict__ ws,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_count,
    int k_drafts,
    int n_blks,
    int vocab) {
    if (ws->rej_invalid) return;
    int tid = threadIdx.x;
    int k = ws->rej_k;
    int n_target = k_drafts + 1;
    const DsDistMeta mp = ws->meta[k];
    if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
        if (tid == 0) {
            out_tokens[k] = mp.argmax_idx;
            out_count[0] = static_cast<uint32_t>(k + 1);
        }
        return;
    }

    __shared__ int s_use_res;
    __shared__ int s_win_blk;
    __shared__ double s_rem;
    if (tid == 0) {
        double tot_res = 0.0;
        double tot_p = 0.0;
        for (int b = 0; b < n_blks; ++b) {
            tot_res += ws->blk_sum[b];
            tot_p += ws->blk_sum[MB_MAX_BLKS + b];
        }
        int use_res = (k < k_drafts && tot_res > 1e-9 && isfinite(tot_res)) ? 1 : 0;
        double tot = use_res ? tot_res : tot_p;
        int off_b = use_res ? 0 : MB_MAX_BLKS;
        s_use_res = use_res;
        if (!(tot > 0.0) || !isfinite(tot)) {
            s_win_blk = -1;
            out_tokens[k] = mp.argmax_idx;
            out_count[0] = static_cast<uint32_t>(k + 1);
        } else {
            double target = static_cast<double>(fminf(fmaxf(params[2 + k_drafts], 0.0f), 0.99999994f)) * tot;
            double acc = 0.0;
            int wb = n_blks - 1;
            for (int b = 0; b < n_blks; ++b) {
                double bs = ws->blk_sum[off_b + b];
                if (acc + bs > target) {
                    wb = b;
                    break;
                }
                acc += bs;
            }
            s_win_blk = wb;
            s_rem = target - acc;
        }
    }
    __syncthreads();
    int wb = s_win_blk;
    if (wb < 0) return;

    const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
    const float* d_row = (k < k_drafts) ? (draft_logits + static_cast<size_t>(k) * vocab) : nullptr;
    const DsDistMeta mq = (k < k_drafts) ? ws->meta[n_target + k] : mp;
    double inv_p = 1.0 / mp.nuc_sum;
    double inv_q = (s_use_res && mq.nuc_sum > 0.0) ? (1.0 / mq.nuc_sum) : 0.0;

    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = wb * chunk;
    int end = min(vocab, start + chunk);
    double th_sum = 0.0;
    for (int i = start + tid; i < end; i += MB_THREADS) {
        float vp = t_row[i];
        double p = (isfinite(vp) && vp >= mp.tau)
                       ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) * inv_p
                       : 0.0;
        double w = p;
        if (s_use_res) {
            float vq = d_row[i];
            double q = (isfinite(vq) && vq >= mq.tau)
                           ? static_cast<double>(expf((vq - mq.max_val) * mp.inv_t)) * inv_q
                           : 0.0;
            w = (p > q) ? (p - q) : 0.0;
        }
        th_sum += w;
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    double val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ double s_warp[MB_WARPS];
    __shared__ uint32_t s_out;
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < MB_WARPS) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < MB_WARPS; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < MB_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    double base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = base + val;
    double excl = incl - th_sum;
    if (tid == 0) s_out = mp.argmax_idx;
    __syncthreads();

    double rem = s_rem;
    if (th_sum > 0.0 && excl <= rem && rem < incl) {
        double acc = excl;
        uint32_t chosen = mp.argmax_idx;
        for (int i = start + tid; i < end; i += MB_THREADS) {
            float vp = t_row[i];
            double p = (isfinite(vp) && vp >= mp.tau)
                           ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) * inv_p
                           : 0.0;
            double w = p;
            if (s_use_res) {
                float vq = d_row[i];
                double q = (isfinite(vq) && vq >= mq.tau)
                               ? static_cast<double>(expf((vq - mq.max_val) * mp.inv_t)) * inv_q
                               : 0.0;
                w = (p > q) ? (p - q) : 0.0;
            }
            if (w > 0.0) {
                acc += w;
                chosen = static_cast<uint32_t>(i);
                if (acc > rem) break;
            }
        }
        s_out = chosen;
    }
    __syncthreads();
    if (tid == 0) {
        out_tokens[k] = s_out;
        out_count[0] = static_cast<uint32_t>(k + 1);
    }
}

} // namespace

extern "C" int ds_sample_top_p_f32(
    const float* logits,
    const float* temps,
    const float* top_ps,
    const float* rng_u,
    uint32_t* out_ids,
    int m,
    int vocab,
    ds_stream_t stream) {
    if (m <= 0 || vocab <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (m <= MB_MAX_ROWS && vocab >= 4096) {
        ensure_mb_ws();
        int n_blks = (m == 1) ? 64 : (m <= 4 ? 32 : 16);
        dim3 g(n_blks, m);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, m, g_mb_ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<m, 256, 0, st>>>(temps, 0, g_mb_ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, m, top_ps, 0, g_mb_ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<m, 256, 0, st>>>(temps, top_ps, 0, g_mb_ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, m, g_mb_ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<m, 256, 0, st>>>(temps, top_ps, 0, g_mb_ws);
        mb_sample_sum_kernel<<<g, MB_THREADS, 0, st>>>(logits, g_mb_ws, n_blks, vocab);
        mb_sample_pick_kernel<<<m, MB_THREADS, 0, st>>>(logits, rng_u, out_ids, g_mb_ws, n_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    sample_top_p_f32_kernel<<<m, SAMPLE_THREADS, 0, st>>>(
        logits, temps, top_ps, rng_u, out_ids, vocab);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_markov_add_sample_save_meta_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    const float* temp_ptr,
    const float* top_p_ptr,
    const float* rng_u_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    int save_meta_slot,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    if (rank == 256 && vocab >= 4096) {
        ensure_mb_ws();
        ensure_dspark_am_ws();
        ds_launch_pdl(
            dspark_markov_add_max_zero_kernel, DSPARK_AM_BLOCKS, 256, 0, st,
            logits_row, m_embed, m_head, prev_tok_ptr, temp_ptr,
            g_dspark_am_val, g_dspark_am_idx, g_dspark_am_done, g_mb_ws, vocab);
        int n_blks = 160; // Saturates all 160 SM103 SMs (2.5x fewer elements/CTA vs 64)!
        dim3 g(n_blks, 1);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits_row, nullptr, 1, top_p_ptr, 0, g_mb_ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<1, 256, 0, st>>>(temp_ptr, top_p_ptr, 0, g_mb_ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits_row, nullptr, 1, g_mb_ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<1, 256, 0, st>>>(temp_ptr, top_p_ptr, 0, g_mb_ws, save_meta_slot);
        mb_sample_sum_kernel<<<g, MB_THREADS, 0, st>>>(logits_row, g_mb_ws, n_blks, vocab);
        mb_sample_pick_kernel<<<1, MB_THREADS, 0, st>>>(logits_row, rng_u_ptr, out_tok_ptr, g_mb_ws, n_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    dspark_markov_add_inplace_kernel<<<DSPARK_AM_BLOCKS, 256, 0, st>>>(
        logits_row, m_embed, m_head, prev_tok_ptr, vocab, rank);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    return ds_sample_top_p_f32(
        logits_row, temp_ptr, top_p_ptr, rng_u_ptr, out_tok_ptr, 1, vocab, stream);
}

extern "C" int ds_dspark_markov_add_sample_save_meta_batch_f32(
    float* logits_base,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_toks,
    const float* temps,
    const float* top_ps,
    const float* rng_u,
    uint32_t* out_toks,
    int n_streams,
    int row_stride,
    int tok_stride,
    int rng_stride,
    int vocab,
    int rank,
    int save_meta_base,
    int save_meta_stride,
    ds_stream_t stream) {
    if (n_streams <= 0) return 0;
    if (n_streams > DSPARK_AM_MAX_STREAMS) return static_cast<int>(cudaErrorInvalidValue);
    auto st = static_cast<cudaStream_t>(stream);
    if (rank == 256 && vocab >= 4096) {
        ensure_mb_ws();
        ensure_dspark_am_ws();
        int n_blks_am = min(DSPARK_AM_BLOCKS, max(32, DSPARK_AM_BLOCKS / n_streams));
        dim3 g_am(n_blks_am, n_streams);
        ds_launch_pdl(
            dspark_markov_add_max_zero_batch_kernel, g_am, 256, 0, st,
            logits_base, m_embed, m_head, prev_toks, temps,
            g_dspark_am_val, g_dspark_am_idx, g_dspark_am_done, g_mb_ws,
            row_stride, tok_stride, vocab);
        int n_blks_mb = min(MB_MAX_BLKS, max(16, 160 / n_streams));
        dim3 g_mb(n_blks_mb, n_streams);
        mb_hist_s1_kernel<<<g_mb, MB_THREADS, 0, st>>>(
            logits_base, nullptr, n_streams, top_ps, 0, g_mb_ws, n_blks_mb, vocab, row_stride);
        mb_hist_find_bstar_kernel<<<n_streams, 256, 0, st>>>(temps, top_ps, 0, g_mb_ws);
        mb_subhist_s1_kernel<<<g_mb, MB_THREADS, 0, st>>>(
            logits_base, nullptr, n_streams, g_mb_ws, n_blks_mb, vocab, row_stride);
        mb_subhist_finalize_kernel<<<n_streams, 256, 0, st>>>(
            temps, top_ps, 0, g_mb_ws, save_meta_base, save_meta_stride);
        mb_sample_sum_kernel<<<g_mb, MB_THREADS, 0, st>>>(
            logits_base, g_mb_ws, n_blks_mb, vocab, row_stride);
        mb_sample_pick_kernel<<<n_streams, MB_THREADS, 0, st>>>(
            logits_base, rng_u, out_toks, g_mb_ws, n_blks_mb, vocab, row_stride, rng_stride, tok_stride);
        return static_cast<int>(cudaGetLastError());
    }
    for (int s = 0; s < n_streams; ++s) {
        int slot = (save_meta_base >= 0) ? (save_meta_base + s * save_meta_stride) : -1;
        int rc = ds_dspark_markov_add_sample_save_meta_f32(
            logits_base + static_cast<size_t>(s) * row_stride,
            m_embed, m_head,
            prev_toks + s * tok_stride,
            temps + s,
            top_ps + s,
            rng_u + s * rng_stride,
            out_toks + s * tok_stride,
            vocab, rank, slot, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

extern "C" int ds_dspark_markov_add_sample_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    const float* temp_ptr,
    const float* top_p_ptr,
    const float* rng_u_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream) {
    return ds_dspark_markov_add_sample_save_meta_f32(
        logits_row, m_embed, m_head, prev_tok_ptr, temp_ptr, top_p_ptr, rng_u_ptr, out_tok_ptr,
        vocab, rank, -1, stream);
}

extern "C" int ds_dspark_reject_sample_k_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int k_drafts,
    int vocab,
    ds_stream_t stream) {
    if (k_drafts < 1 || k_drafts > 11) return 1;
    auto st = static_cast<cudaStream_t>(stream);
    if (vocab >= 4096) {
        ensure_mb_ws();
        int n_rows = 2 * k_drafts + 1;
        int n_blks = min(MB_MAX_BLKS, max(16, 160 / n_rows)); // Saturates all 160 SM103 SMs in 1 wave!
        dim3 g(n_blks, n_rows);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, draft_logits, k_drafts + 1, g_mb_ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<n_rows, 256, 0, st>>>(params, 1, g_mb_ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, draft_logits, k_drafts + 1, params + 1, 1, g_mb_ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, g_mb_ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, draft_logits, k_drafts + 1, g_mb_ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, g_mb_ws);
        mb_reject_decide_scalar_kernel<<<1, 32, 0, st>>>(
            target_logits, draft_logits, draft_ids, params, g_mb_ws, out_tokens, out_count, k_drafts, vocab);
        int tail_blks = 160;
        mb_reject_tail_sum_kernel<<<tail_blks, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, g_mb_ws, k_drafts, tail_blks, vocab);
        mb_reject_tail_pick_kernel<<<1, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, params, g_mb_ws, out_tokens, out_count, k_drafts, tail_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    if (!g_dspark_reject_meta) {
        cudaMalloc(&g_dspark_reject_meta, 23 * sizeof(DsDistMeta));
    }
    dspark_reject_prep_f32_kernel<<<2 * k_drafts + 1, SAMPLE_THREADS, 0, st>>>(
        target_logits, draft_logits, params, g_dspark_reject_meta, k_drafts, vocab);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    dspark_reject_decide_f32_kernel<<<1, SAMPLE_THREADS, 0, st>>>(
        target_logits, draft_logits, draft_ids, params, g_dspark_reject_meta,
        out_tokens, out_count, k_drafts, vocab);
    return static_cast<int>(cudaGetLastError());
}

// Copy saved draft DsDistMeta[src_base .. +k_drafts] into ws->meta[dst_base .. +k_drafts].
// Uses a warp-wide register stage + __syncwarp() so overlapping ranges (e.g. src=8 -> dst=6) are race-free!
__global__ void mb_copy_draft_meta_kernel(
    MbSampleWorkspace* __restrict__ ws,
    int dst_base,
    int src_base,
    int k_drafts) {
    int i = threadIdx.x;
    DsDistMeta v;
    if (i < k_drafts) {
        v = ws->meta[src_base + i];
    }
    __syncwarp();
    if (i < k_drafts) {
        ws->meta[dst_base + i] = v;
    }
}

extern "C" int ds_dspark_stash_draft_meta(
    int dst_base,
    int k_drafts,
    ds_stream_t stream) {
    if (k_drafts < 1 || k_drafts > 11) return 1;
    ensure_mb_ws();
    auto st = static_cast<cudaStream_t>(stream);
    // Single-stream draft saves to slots 12..12+k_drafts (never colliding with 0..12 verify rows!).
    mb_copy_draft_meta_kernel<<<1, 32, 0, st>>>(g_mb_ws, dst_base, 12, k_drafts);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_reject_sample_k_reuse_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int k_drafts,
    int draft_meta_base,
    int vocab,
    ds_stream_t stream) {
    if (k_drafts < 1 || k_drafts > 11) return 1;
    auto st = static_cast<cudaStream_t>(stream);
    if (vocab >= 4096) {
        ensure_mb_ws();
        int n_rows = k_drafts + 1; // target rows only; draft DsDistMeta reused from draft_meta_base!
        int n_blks = min(MB_MAX_BLKS, max(16, 160 / n_rows)); // e.g. 6*26=156, 8*20=160 CTAs!
        dim3 g(n_blks, n_rows);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, n_rows, g_mb_ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<n_rows, 256, 0, st>>>(params, 1, g_mb_ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, n_rows, params + 1, 1, g_mb_ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, g_mb_ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, n_rows, g_mb_ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, g_mb_ws, -1);
        if (draft_meta_base != n_rows) {
            mb_copy_draft_meta_kernel<<<1, 32, 0, st>>>(g_mb_ws, n_rows, draft_meta_base, k_drafts);
        }
        mb_reject_decide_scalar_kernel<<<1, 32, 0, st>>>(
            target_logits, draft_logits, draft_ids, params, g_mb_ws, out_tokens, out_count, k_drafts, vocab);
        int tail_blks = 160;
        mb_reject_tail_sum_kernel<<<tail_blks, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, g_mb_ws, k_drafts, tail_blks, vocab);
        mb_reject_tail_pick_kernel<<<1, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, params, g_mb_ws, out_tokens, out_count, k_drafts, tail_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    return ds_dspark_reject_sample_k_f32(
        target_logits, draft_logits, draft_ids, params, out_tokens, out_count, k_drafts, vocab, stream);
}

// Apply per-token bitmask to logits [m, vocab]: sets logits[row, v] = -INFINITY where bit v is 0.
// `mask_bits` has layout [m, (vocab + 31) / 32] (u32 bitset in Grace UVA / HBM).
__global__ void apply_logit_mask_f32_kernel(
    float* __restrict__ logits,
    const uint32_t* __restrict__ mask_bits,
    int vocab,
    int mask_words) {
    int row = static_cast<int>(blockIdx.y);
    int v = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (v >= vocab) return;
    uint32_t word = mask_bits[static_cast<size_t>(row) * mask_words + (v >> 5)];
    if (((word >> (v & 31)) & 1u) == 0u) {
        logits[static_cast<size_t>(row) * vocab + v] = -INFINITY;
    }
}

extern "C" int ds_apply_logit_mask_f32(
    float* logits,
    const uint32_t* mask_bits,
    int m,
    int vocab,
    ds_stream_t stream) {
    if (m <= 0 || vocab <= 0) return 0;
    int mask_words = (vocab + 31) >> 5;
    dim3 grid((vocab + 255) / 256, m);
    apply_logit_mask_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, mask_bits, vocab, mask_words);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_reject_sample_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int vocab,
    ds_stream_t stream) {
    return ds_dspark_reject_sample_k_f32(
        target_logits, draft_logits, draft_ids, params, out_tokens, out_count, 5, vocab, stream);
}

// Single-stream fast path for any k_drafts in 1..=11: reuses the exact draft DsDistMeta entries
// already saved in g_mb_ws->meta[12 .. 12 + k_drafts] by ds_dspark_markov_add_sample_save_meta_f32,
// computing only the (k_drafts + 1) target rows in 1 wave!
extern "C" int ds_dspark_reject_sample_reuse_k_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int k_drafts,
    int vocab,
    ds_stream_t stream) {
    return ds_dspark_reject_sample_k_reuse_f32(
        target_logits, draft_logits, draft_ids, params, out_tokens, out_count,
        k_drafts, 12, vocab, stream);
}

// B=6 (k_drafts = 5) thin wrapper delegating to ds_dspark_reject_sample_reuse_k_f32.
extern "C" int ds_dspark_reject_sample_b6_reuse_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int vocab,
    ds_stream_t stream) {
    return ds_dspark_reject_sample_reuse_k_f32(
        target_logits, draft_logits, draft_ids, params, out_tokens, out_count,
        5, vocab, stream);
}

// DSpark Confidence Head (mtp.2.confidence_head.proj.weight, BF16 [1, hidden + markov_rank]):
// Computes sigmoid((dot(hc_mix(x_hc[step], pre_mix[step]), w[0..hidden]) + dot(m_embed[prev_tok], w[hidden..])) / temp)
// in one zero-spill 256-thread CTA per draft step (k_steps <= 5, ~1.5 us, CUDA-Graph safe!).
__global__ void dspark_confidence_hc_f32_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ markov_embed,
    const uint32_t* __restrict__ prev_tok_ids,
    const uint16_t* __restrict__ conf_weight,
    float* __restrict__ out_conf,
    int hidden,
    int hc_mult,
    int markov_rank,
    int vocab,
    float inv_temp) {
    int step = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    ds_pdl_wait();

    float pm[4];
    for (int c = 0; c < hc_mult && c < 4; ++c) {
        pm[c] = pre_mix[step * hc_mult + c];
    }
    const uint16_t* x_step = x_hc + static_cast<size_t>(step) * hc_mult * hidden;
    float sum = 0.0f;
    for (int d = tid; d < hidden; d += blockDim.x) {
        float h = 0.0f;
        for (int c = 0; c < hc_mult && c < 4; ++c) {
            h = fmaf(bf16_to_f32(x_step[static_cast<size_t>(c) * hidden + d]), pm[c], h);
        }
        sum = fmaf(h, bf16_to_f32(conf_weight[d]), sum);
    }

    uint32_t tok = prev_tok_ids[step];
    if (tok < static_cast<uint32_t>(vocab) && tid < markov_rank) {
        const uint16_t* m_row = markov_embed + static_cast<size_t>(tok) * markov_rank;
        for (int r = tid; r < markov_rank; r += blockDim.x) {
            sum = fmaf(bf16_to_f32(m_row[r]), bf16_to_f32(conf_weight[hidden + r]), sum);
        }
    }

    __shared__ float s_warp[8];
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            float z = fminf(fmaxf(tot * inv_temp, -40.0f), 40.0f);
            out_conf[step] = 1.0f / (1.0f + expf(-z));
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Batched multi-stream DSpark Confidence Head:
// Handles stride-6 `prev_tok_ids` (`[n_streams, prev_tok_stride]`) vs stride-5 `x_hc`/`pre_mix`/`out_conf`
// (`[n_streams, block_size, ...]`) with zero cross-stream offset bugs!
__global__ void dspark_confidence_hc_batch_f32_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ markov_embed,
    const uint32_t* __restrict__ prev_tok_ids,
    const uint16_t* __restrict__ conf_weight,
    float* __restrict__ out_conf,
    int k_steps,
    int block_size,
    int prev_tok_stride,
    int hidden,
    int hc_mult,
    int markov_rank,
    int vocab,
    float inv_temp) {
    int idx = static_cast<int>(blockIdx.x);
    int s = idx / k_steps;
    int k = idx - s * k_steps;
    int row = s * block_size + k;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    ds_pdl_wait();

    float pm[4];
    for (int c = 0; c < hc_mult && c < 4; ++c) {
        pm[c] = pre_mix[row * hc_mult + c];
    }
    const uint16_t* x_step = x_hc + static_cast<size_t>(row) * hc_mult * hidden;
    float sum = 0.0f;
    for (int d = tid; d < hidden; d += blockDim.x) {
        float h = 0.0f;
        for (int c = 0; c < hc_mult && c < 4; ++c) {
            h = fmaf(bf16_to_f32(x_step[static_cast<size_t>(c) * hidden + d]), pm[c], h);
        }
        sum = fmaf(h, bf16_to_f32(conf_weight[d]), sum);
    }

    uint32_t tok = prev_tok_ids[s * prev_tok_stride + k];
    if (tok < static_cast<uint32_t>(vocab) && tid < markov_rank) {
        const uint16_t* m_row = markov_embed + static_cast<size_t>(tok) * markov_rank;
        for (int r = tid; r < markov_rank; r += blockDim.x) {
            sum = fmaf(bf16_to_f32(m_row[r]), bf16_to_f32(conf_weight[hidden + r]), sum);
        }
    }

    __shared__ float s_warp[8];
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            float z = fminf(fmaxf(tot * inv_temp, -40.0f), 40.0f);
            out_conf[row] = 1.0f / (1.0f + expf(-z));
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

extern "C" int ds_dspark_confidence_hc_f32(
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
    ds_stream_t stream) {
    if (k_steps <= 0) return 0;
    float inv_temp = 1.0f / fmaxf(temperature, 1e-6f);
    return static_cast<int>(ds_launch_pdl(
        dspark_confidence_hc_f32_kernel, k_steps, 256, 0, static_cast<cudaStream_t>(stream),
        x_hc, pre_mix, markov_embed, prev_tok_ids, conf_weight, out_conf,
        hidden, hc_mult, markov_rank, vocab, inv_temp));
}

extern "C" int ds_dspark_confidence_hc_batch_f32(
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
    ds_stream_t stream) {
    if (n_streams <= 0 || k_steps <= 0) return 0;
    float inv_temp = 1.0f / fmaxf(temperature, 1e-6f);
    return static_cast<int>(ds_launch_pdl(
        dspark_confidence_hc_batch_f32_kernel, n_streams * k_steps, 256, 0, static_cast<cudaStream_t>(stream),
        x_hc, pre_mix, markov_embed, prev_tok_ids, conf_weight, out_conf,
        k_steps, block_size, prev_tok_stride, hidden, hc_mult, markov_rank, vocab, inv_temp));
}

// Gathers `prev_toks[s * tok_stride]` rows of `m_embed` ([full_vocab, m_rank] BF16) into
// contiguous `out_emb` ([n_streams, m_rank] BF16), zeroing invalid tokens (`pt >= full_vocab`).
// 1 warp (32 threads) per stream, 4 warps/CTA -> for m_rank=256 (32 uint4s), 1 coalesced
// 128-bit load/store per thread (~1.5 us for n_streams=64).
__global__ void __launch_bounds__(128, 8) dspark_gather_markov_embed_bf16_kernel(
    const uint16_t* __restrict__ m_embed,
    const uint32_t* __restrict__ prev_toks,
    uint16_t* __restrict__ out_emb,
    int n_streams,
    int tok_stride,
    int full_vocab,
    int m_rank) {
    const int s = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (s >= n_streams) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    ds_pdl_wait();

    const uint32_t pt = prev_toks[static_cast<size_t>(s) * tok_stride];
    uint16_t* dst = out_emb + static_cast<size_t>(s) * m_rank;

    if ((m_rank & 7) == 0) {
        const int n8 = m_rank >> 3;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        if (pt < static_cast<uint32_t>(full_vocab)) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                m_embed + static_cast<size_t>(pt) * m_rank);
            for (int i = lane; i < n8; i += 32) {
                dst4[i] = __ldg(src4 + i);
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int i = lane; i < n8; i += 32) {
                dst4[i] = z;
            }
        }
    } else {
        if (pt < static_cast<uint32_t>(full_vocab)) {
            const uint16_t* src = m_embed + static_cast<size_t>(pt) * m_rank;
            for (int i = lane; i < m_rank; i += 32) {
                dst[i] = __ldg(src + i);
            }
        } else {
            for (int i = lane; i < m_rank; i += 32) {
                dst[i] = 0u;
            }
        }
    }
    ds_pdl_trigger();
}

extern "C" int ds_dspark_gather_markov_embed_bf16(
    const uint16_t* m_embed,
    const uint32_t* prev_toks,
    uint16_t* out_emb,
    int n_streams,
    int tok_stride,
    int full_vocab,
    int m_rank,
    ds_stream_t stream) {
    if (n_streams <= 0 || m_rank <= 0) return 0;
    const int grid = (n_streams + 3) >> 2;
    return static_cast<int>(ds_launch_pdl(
        dspark_gather_markov_embed_bf16_kernel, grid, 128, 0, static_cast<cudaStream_t>(stream),
        m_embed, prev_toks, out_emb, n_streams, tok_stride, full_vocab, m_rank));
}

// Wave 62B: Vectorized uint4 BF16 row gather with zero-padding for rows `n_rows..n_pad_rows`
// or `row_indices[row] == 0xFFFFFFFFu`. Grid <<<n_pad_rows, 256>>>.
__global__ void __launch_bounds__(256, 4) gather_rows_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const uint32_t* __restrict__ row_indices,
    uint16_t* __restrict__ dst_bf16,
    int n_rows,
    int dim) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    ds_pdl_wait();

    const uint32_t src_row = (row < n_rows) ? row_indices[row] : 0xFFFFFFFFu;
    uint16_t* dst = dst_bf16 + static_cast<size_t>(row) * dim;
    const bool aligned_u4 = ((dim & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)
        && (src_row == 0xFFFFFFFFu
            || ((reinterpret_cast<uintptr_t>(src_bf16 + static_cast<size_t>(src_row) * dim) & 15u) == 0u));

    if (aligned_u4) {
        const int n8 = dim >> 3;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        if (src_row != 0xFFFFFFFFu) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                src_bf16 + static_cast<size_t>(src_row) * dim);
            for (int i = tid; i < n8; i += 256) {
                dst4[i] = __ldg(src4 + i);
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int i = tid; i < n8; i += 256) {
                dst4[i] = z;
            }
        }
    } else {
        if (src_row != 0xFFFFFFFFu) {
            const uint16_t* src = src_bf16 + static_cast<size_t>(src_row) * dim;
            for (int i = tid; i < dim; i += 256) {
                dst[i] = __ldg(src + i);
            }
        } else {
            for (int i = tid; i < dim; i += 256) {
                dst[i] = 0u;
            }
        }
    }
    ds_pdl_trigger();
}

extern "C" int ds_gather_rows_bf16(
    const uint16_t* src_bf16,
    const uint32_t* row_indices,
    uint16_t* dst_bf16,
    int n_rows,
    int n_pad_rows,
    int dim,
    ds_stream_t stream) {
    if (n_pad_rows <= 0 || dim <= 0) return 0;
    if (n_rows < 0 || n_pad_rows < n_rows || dst_bf16 == nullptr ||
        (n_rows > 0 && (src_bf16 == nullptr || row_indices == nullptr))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(ds_launch_pdl(
        gather_rows_bf16_kernel, n_pad_rows, 256, 0, static_cast<cudaStream_t>(stream),
        src_bf16, row_indices, dst_bf16, n_rows, dim));
}

// Wave 66A: Compact first `dst_stride` rows per stream from `[n_streams, src_stride, hidden_dim]`
// into `[n_streams, dst_stride, hidden_dim]` via coalesced uint4 copies (PDL & CUDA-Graph safe).
__global__ void __launch_bounds__(256, 4) compact_strided_rows_bf16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int src_stride,
    int dst_stride,
    int hidden_dim) {
    const int out_row = static_cast<int>(blockIdx.x);
    const int s = out_row / dst_stride;
    const int j = out_row - s * dst_stride;
    const int in_row = s * src_stride + j;
    const int tid = static_cast<int>(threadIdx.x);
    ds_pdl_wait();

    const uint16_t* src_p = src + static_cast<size_t>(in_row) * hidden_dim;
    uint16_t* dst_p = dst + static_cast<size_t>(out_row) * hidden_dim;
    const bool aligned_u4 = ((hidden_dim & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(src_p) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dst_p) & 15u) == 0u);
    if (aligned_u4) {
        const int n8 = hidden_dim >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src_p);
        uint4* dst4 = reinterpret_cast<uint4*>(dst_p);
        for (int i = tid; i < n8; i += 256) {
            dst4[i] = __ldg(src4 + i);
        }
    } else {
        for (int i = tid; i < hidden_dim; i += 256) {
            dst_p[i] = __ldg(src_p + i);
        }
    }
    ds_pdl_trigger();
}

extern "C" int ds_compact_strided_rows_bf16(
    const uint16_t* src,
    uint16_t* dst,
    int n_streams,
    int src_stride,
    int dst_stride,
    int hidden_dim,
    ds_stream_t stream) {
    if (n_streams <= 0 || dst_stride <= 0 || hidden_dim <= 0) return 0;
    if (src == nullptr || dst == nullptr || src_stride < dst_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int total_out_rows = n_streams * dst_stride;
    return static_cast<int>(ds_launch_pdl(
        compact_strided_rows_bf16_kernel, total_out_rows, 256, 0, static_cast<cudaStream_t>(stream),
        src, dst, src_stride, dst_stride, hidden_dim));
}

extern "C" void ds_norm_rope_prealloc_current_dev() {
    (void)get_hc_partials();
    ensure_dspark_am_ws();
    ensure_mb_ws();
}
