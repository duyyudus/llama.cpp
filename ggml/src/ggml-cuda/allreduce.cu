#include "common-context.cuh"
#include "common-math.cuh"
#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"
#include "mm.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small/medium reductions): a single CUDA kernel
//     stages data through pinned host memory and performs the local sum.
//     On Volta+ CUDA, sender and receiver warps run concurrently across
//     pipelined waves for full-duplex PCIe overlap, with zero host sync.
//
//   * Copy-engine path (large reductions): separate D2H and H2D streams
//     drive full-duplex chunked cudaMemcpyAsync transfers overlapped on
//     both GPUs, followed by a vectorized device-side add kernel.
// ---------------------------------------------------------------------------

#if defined(GGML_USE_HIP)
static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}
#endif

// Byte spacing between adjacent arrival ints (one cache line prevents false sharing).
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Max blocks and pipeline waves for the chunked kernel.
static constexpr int GGML_CUDA_AR_KERNEL_MAX_BLOCKS = 16;
static constexpr int GGML_CUDA_AR_MAX_WAVES         = 4;

#if defined(GGML_USE_HIP)
// ---------------------------------------------------------------------------
// Fallback half-duplex chunked kernel (ROCm/HIP)
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token) {

    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system();

        while (ggml_cuda_ar_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#else
            NO_DEVICE_CODE;
#endif // GGML_USE_HIP
        }
    }

    __syncthreads();
    __threadfence_system();

    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

#else // !defined(GGML_USE_HIP)
// ---------------------------------------------------------------------------
// Full-duplex split-warp pipelined kernel (NVIDIA Volta+).
//
// Each 256-thread block splits into 4 sender warps (tid 0..127) and
// 4 receiver warps (tid 128..255) over N_WAVES contiguous waves of the
// block's slice.  Sender warps cast and push wave w to host_mine, mark
// local_sent[w], and release-store the arrival token at system scope.
// Receiver warps acquire-wait for peer's wave w and local_sent[w], then
// read host_other with L1-bypassing 16-byte loads (ld.global.cg.v4.u32)
// while sender warps push wave w+1.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __device__ __forceinline__ void ar_pack_store_vec(
        const T_dst * sendbuf, T_wire * host_mine, int off) {
    if constexpr (std::is_same_v<T_dst, float> && std::is_same_v<T_wire, nv_bfloat16>) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
        const float4 a = *reinterpret_cast<const float4 *>(&sendbuf[off + 0]);
        const float4 b = *reinterpret_cast<const float4 *>(&sendbuf[off + 4]);
        uint4 out;
        const nv_bfloat162 v0 = __floats2bfloat162_rn(a.x, a.y);
        const nv_bfloat162 v1 = __floats2bfloat162_rn(a.z, a.w);
        const nv_bfloat162 v2 = __floats2bfloat162_rn(b.x, b.y);
        const nv_bfloat162 v3 = __floats2bfloat162_rn(b.z, b.w);
        memcpy(&out.x, &v0, 4);
        memcpy(&out.y, &v1, 4);
        memcpy(&out.z, &v2, 4);
        memcpy(&out.w, &v3, 4);
        uint4 * dst_ptr = reinterpret_cast<uint4 *>(&host_mine[off]);
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dst_ptr), "r"(out.x), "r"(out.y), "r"(out.z), "r"(out.w));
#else
        constexpr int ELEMS = 16 / sizeof(T_wire);
        T_wire wire[ELEMS];
        #pragma unroll
        for (int k = 0; k < ELEMS; ++k) {
            wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
        }
        ggml_cuda_memcpy_1<16>(&host_mine[off], wire);
#endif
    } else if constexpr (std::is_same_v<T_dst, T_wire>) {
        const uint4 out = *reinterpret_cast<const uint4 *>(&sendbuf[off]);
        uint4 * dst_ptr = reinterpret_cast<uint4 *>(&host_mine[off]);
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dst_ptr), "r"(out.x), "r"(out.y), "r"(out.z), "r"(out.w));
    } else {
        constexpr int ELEMS = 16 / sizeof(T_wire);
        T_wire wire[ELEMS];
        #pragma unroll
        for (int k = 0; k < ELEMS; ++k) {
            wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
        }
        ggml_cuda_memcpy_1<16>(&host_mine[off], wire);
    }
}

static __device__ __forceinline__ uint4 ar_load_peer_vec(const void * ptr) {
    uint4 raw;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                 : "l"(ptr));
    return raw;
}

template <typename T_dst, typename T_wire>
static __device__ __forceinline__ void ar_add_store_vec(
        const T_dst * sendbuf, T_dst * recvbuf, uint4 peer_raw, int off) {
    if constexpr (std::is_same_v<T_dst, float> && std::is_same_v<T_wire, nv_bfloat16>) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
        const float4 a = *reinterpret_cast<const float4 *>(&sendbuf[off + 0]);
        const float4 b = *reinterpret_cast<const float4 *>(&sendbuf[off + 4]);
        nv_bfloat162 p0, p1, p2, p3;
        memcpy(&p0, &peer_raw.x, 4);
        memcpy(&p1, &peer_raw.y, 4);
        memcpy(&p2, &peer_raw.z, 4);
        memcpy(&p3, &peer_raw.w, 4);
        // Round local sendbuf through BF16 for bit-equivalence across both GPUs.
        const float2 l0 = __bfloat1622float2(__floats2bfloat162_rn(a.x, a.y));
        const float2 l1 = __bfloat1622float2(__floats2bfloat162_rn(a.z, a.w));
        const float2 l2 = __bfloat1622float2(__floats2bfloat162_rn(b.x, b.y));
        const float2 l3 = __bfloat1622float2(__floats2bfloat162_rn(b.z, b.w));
        const float2 r0 = __bfloat1622float2(p0);
        const float2 r1 = __bfloat1622float2(p1);
        const float2 r2 = __bfloat1622float2(p2);
        const float2 r3 = __bfloat1622float2(p3);
        *reinterpret_cast<float4 *>(&recvbuf[off + 0]) = make_float4(l0.x + r0.x, l0.y + r0.y, l1.x + r1.x, l1.y + r1.y);
        *reinterpret_cast<float4 *>(&recvbuf[off + 4]) = make_float4(l2.x + r2.x, l2.y + r2.y, l3.x + r3.x, l3.y + r3.y);
#else
        T_wire wire[8];
        memcpy(wire, &peer_raw, 16);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            recvbuf[off + k] = ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]);
        }
#endif
    } else if constexpr (std::is_same_v<T_dst, float> && std::is_same_v<T_wire, float>) {
        const float4 loc = *reinterpret_cast<const float4 *>(&sendbuf[off]);
        float4 peer;
        memcpy(&peer, &peer_raw, 16);
        *reinterpret_cast<float4 *>(&recvbuf[off]) = make_float4(loc.x + peer.x, loc.y + peer.y, loc.z + peer.z, loc.w + peer.w);
    } else {
        constexpr int ELEMS = 16 / sizeof(T_wire);
        T_wire wire[ELEMS];
        memcpy(wire, &peer_raw, 16);
        #pragma unroll
        for (int k = 0; k < ELEMS; ++k) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
        }
    }
}

template <typename T_dst, typename T_wire, int N_WAVES>
static __global__ void ggml_cuda_ar_kernel_fd(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    constexpr int ELEMS_PER_VEC = 16 / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int bid       = blockIdx.x;
    const int nblocks   = gridDim.x;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    const int count_cl = count_vec / 8;
    const int blk_beg  = ((count_cl * bid) / nblocks) * 8;
    const int blk_end  = (bid == nblocks - 1) ? count_vec : ((count_cl * (bid + 1)) / nblocks) * 8;
    const int blk_cl   = (blk_end - blk_beg) / 8;

    __shared__ volatile int local_sent[N_WAVES];
    if (tid < N_WAVES) {
        local_sent[tid] = 0;
    }
    __syncthreads();

    if (tid < 128) {
        // Sender warps (0..3)
        #pragma unroll
        for (int w = 0; w < N_WAVES; ++w) {
            const int w_beg = blk_beg + ((blk_cl * w) / N_WAVES) * 8;
            const int w_end = (w == N_WAVES - 1) ? blk_end : blk_beg + ((blk_cl * (w + 1)) / N_WAVES) * 8;
            for (int i = w_beg + tid; i < w_end; i += 128) {
                ar_pack_store_vec<T_dst, T_wire>(sendbuf, host_mine, i * ELEMS_PER_VEC);
            }
            if (bid == 0 && w == N_WAVES - 1 && tid < count - tail) {
                host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            }
            asm volatile("bar.sync 1, 128;");
            if (tid == 0) {
                local_sent[w] = 1;
                int * my_slot = arrival_mine + (bid * N_WAVES + w) * ARRIVAL_INTS;
                // st.release.sys orders all CTA writes prior to bar.sync at system scope.
                asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(my_slot), "r"(token) : "memory");
            }
        }
    } else {
        // Receiver warps (4..7)
        const int rtid = tid - 128;
        #pragma unroll
        for (int w = 0; w < N_WAVES; ++w) {
            if (rtid == 0) {
                const int * other_slot = arrival_other + (bid * N_WAVES + w) * ARRIVAL_INTS;
                int val;
                do {
                    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(val) : "l"(other_slot) : "memory");
                    if (val == token) {
                        break;
                    }
                    __nanosleep(40);
                } while (true);
                while (local_sent[w] == 0) {
                }
            }
            asm volatile("bar.sync 2, 128;");
            const int w_beg = blk_beg + ((blk_cl * w) / N_WAVES) * 8;
            const int w_end = (w == N_WAVES - 1) ? blk_end : blk_beg + ((blk_cl * (w + 1)) / N_WAVES) * 8;
            int i = w_beg + rtid;
            // Issue 2 PCIe loads in flight per thread to hide sysmem read latency.
            for (; i + 128 < w_end; i += 256) {
                const int off0 = i * ELEMS_PER_VEC;
                const int off1 = (i + 128) * ELEMS_PER_VEC;
                const uint4 p0 = ar_load_peer_vec(&host_other[off0]);
                const uint4 p1 = ar_load_peer_vec(&host_other[off1]);
                ar_add_store_vec<T_dst, T_wire>(sendbuf, recvbuf, p0, off0);
                ar_add_store_vec<T_dst, T_wire>(sendbuf, recvbuf, p1, off1);
            }
            if (i < w_end) {
                const int off0 = i * ELEMS_PER_VEC;
                const uint4 p0 = ar_load_peer_vec(&host_other[off0]);
                ar_add_store_vec<T_dst, T_wire>(sendbuf, recvbuf, p0, off0);
            }
            if (bid == 0 && w == N_WAVES - 1 && rtid < count - tail) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + rtid]);
                const T_wire p_val = *reinterpret_cast<const volatile T_wire *>(&host_other[tail + rtid]);
                recvbuf[tail + rtid] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(p_val));
            }
        }
    }
#else
    GGML_UNUSED_VARS(sendbuf, recvbuf, host_mine, host_other, count, arrival_mine, arrival_other, token);
    NO_DEVICE_CODE;
#endif
}
#endif // defined(GGML_USE_HIP)

// Vectorized load-convert-add kernel for the copy-engine path.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;

    if constexpr (std::is_same_v<T_dst, float> && std::is_same_v<T_src, nv_bfloat16>) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
        const int count4 = count / 4;
        for (int i = tid; i < count4; i += nt) {
            const float4 d = reinterpret_cast<const float4 *>(dst)[i];
            const uint2  s = reinterpret_cast<const uint2 *>(src)[i];
            nv_bfloat162 p0, p1;
            memcpy(&p0, &s.x, 4);
            memcpy(&p1, &s.y, 4);
            const float2 l0 = __bfloat1622float2(__floats2bfloat162_rn(d.x, d.y));
            const float2 l1 = __bfloat1622float2(__floats2bfloat162_rn(d.z, d.w));
            const float2 r0 = __bfloat1622float2(p0);
            const float2 r1 = __bfloat1622float2(p1);
            reinterpret_cast<float4 *>(dst)[i] = make_float4(l0.x + r0.x, l0.y + r0.y, l1.x + r1.x, l1.y + r1.y);
        }
        const int tail = count4 * 4;
        for (int i = tail + tid; i < count; i += nt) {
            const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
            dst[i] = ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]);
        }
#else
        for (int i = tid; i < count; i += nt) {
            const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
            dst[i] = ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]);
        }
#endif
    } else if constexpr (std::is_same_v<T_dst, float> && std::is_same_v<T_src, float>) {
        const int count4 = count / 4;
        for (int i = tid; i < count4; i += nt) {
            const float4 d = reinterpret_cast<const float4 *>(dst)[i];
            const float4 s = reinterpret_cast<const float4 *>(src)[i];
            reinterpret_cast<float4 *>(dst)[i] = make_float4(d.x + s.x, d.y + s.y, d.z + s.z, d.w + s.w);
        }
        const int tail = count4 * 4;
        for (int i = tail + tid; i < count; i += nt) {
            dst[i] += src[i];
        }
    } else {
        for (int i = tid; i < count; i += nt) {
            const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
            dst[i] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
        }
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// 4-slot ring avoids any CPU cudaEventSynchronize: lockstep guarantees peer
// completed slot (N-3)%4 before GPU i starts call N.
static constexpr int GGML_CUDA_AR_POOL_SIZE      = 4;
static constexpr int GGML_CUDA_AR_COPY_POOL_SIZE = 2;

static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 16 * 1024 * 1024; // 16 MB per inner call

static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 1024 * 1024; // 1 MB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 1024 * 1024; // 1 MB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_copy_slot {
    cudaEvent_t app = nullptr;
    cudaEvent_t conv[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};
    cudaEvent_t h2d[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};
    cudaEvent_t host_read_done = nullptr;
    bool        host_read_done_valid = false;
};

struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;
    uint8_t * dev  = nullptr;

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;
    size_t   copy_bytes;
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold;
    uint64_t call_count;
    uint64_t copy_call_count;

    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_COPY_POOL_SIZE];
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];
    cudaStream_t              streams_d2h[GGML_CUDA_MAX_DEVICES];
    cudaStream_t              streams_h2d[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_ar_copy_slot    copy_slots[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_COPY_POOL_SIZE];

    cudaEvent_t               dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                      dev_tmp_kernel_done_valid;

    ggml_cuda_ar_host_mapping arrival;
};

static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_MAX_BLOCKS * GGML_CUDA_AR_MAX_WAVES * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    // ~8-12 chunks overlap D2H and H2D tightly on full-duplex PCIe links.
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 12));
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices != 2) {
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Match NCCL's 2-rank threshold (32768 F32 elements = 131072 bytes): keep small reductions in exact F32.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 32768 * sizeof(float));
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        if (cudaStreamCreateWithFlags(&p->streams_d2h[i], cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&p->streams_h2d[i], cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n", __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }

        for (int s = 0; s < GGML_CUDA_AR_COPY_POOL_SIZE; ++s) {
            auto & cs = p->copy_slots[i][s];
            bool ok =
                cudaEventCreateWithFlags(&cs.app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&cs.host_read_done, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&cs.conv[c], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&cs.cpy[c],  cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&cs.h2d[c],  cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n", __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n", __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    const size_t arrival_bytes =
        (size_t) GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_KERNEL_MAX_BLOCKS * GGML_CUDA_AR_MAX_WAVES * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n", __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n", __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n", __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_COPY_POOL_SIZE; ++s) {
            if (p->host_large[i][s].alloc(p->copy_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n", __func__, p->copy_bytes);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }
        if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, p->copy_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    GGML_LOG_INFO("%s: initialized full-duplex AllReduce pipeline: %zu GPUs, "
                  "%zu KB kernel staging x%d + %zu MB copy-engine staging x%d per GPU\n",
                  __func__, n_devices, p->buf_bytes >> 10, GGML_CUDA_AR_POOL_SIZE,
                  p->copy_bytes >> 20, GGML_CUDA_AR_COPY_POOL_SIZE);

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->streams_d2h[i]) { CUDA_CHECK(cudaStreamSynchronize(p->streams_d2h[i])); }
        if (p->streams_h2d[i]) { CUDA_CHECK(cudaStreamSynchronize(p->streams_h2d[i])); }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        p->host_buf[i].free();
        for (int s = 0; s < GGML_CUDA_AR_COPY_POOL_SIZE; ++s) {
            p->host_large[i][s].free();
            auto & cs = p->copy_slots[i][s];
            if (cs.app) { CUDA_CHECK(cudaEventDestroy(cs.app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (cs.conv[c]) { CUDA_CHECK(cudaEventDestroy(cs.conv[c])); }
                if (cs.cpy[c])  { CUDA_CHECK(cudaEventDestroy(cs.cpy[c])); }
                if (cs.h2d[c])  { CUDA_CHECK(cudaEventDestroy(cs.h2d[c])); }
            }
            if (cs.host_read_done) { CUDA_CHECK(cudaEventDestroy(cs.host_read_done)); }
        }
        if (p->dev_tmp[i]) { CUDA_CHECK(cudaFree(p->dev_tmp[i])); }
        if (p->dev_tmp_kernel_done[i]) { CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i])); }
        if (p->streams_d2h[i]) { CUDA_CHECK(cudaStreamDestroy(p->streams_d2h[i])); }
        if (p->streams_h2d[i]) { CUDA_CHECK(cudaStreamDestroy(p->streams_h2d[i])); }
    }
    p->arrival.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Copy-engine full-duplex dual-stream AllReduce
// ---------------------------------------------------------------------------
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    constexpr bool convert_bf16 = std::is_same_v<T_src, nv_bfloat16> && std::is_same_v<T_dst, float>;
    const size_t chunk_bytes_raw = ggml_cuda_ar_chunk_bytes(p, nbytes);
    const size_t chunk_elems     = std::max<size_t>(1, (chunk_bytes_raw / sizeof(T_src)) & ~size_t(3));
    const size_t chunk_bytes     = chunk_elems * sizeof(T_src);

    const int slot = static_cast<int>(p->copy_call_count % GGML_CUDA_AR_COPY_POOL_SIZE);
    p->copy_call_count++;

    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};
    to_bf16_cuda_t to_bf16 = convert_bf16 ? ggml_get_to_bf16_cuda(GGML_TYPE_F32) : nullptr;

    // Stage 1: optionally convert F32->BF16 chunk-by-chunk on compute stream while
    // D2H stream pipelines each ready chunk to pinned host_large[i][slot].
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
        cudaStream_t stream = cuda_ctx[i]->stream();

        auto & cs = p->copy_slots[i][slot];
        if (!convert_bf16) {
            CUDA_CHECK(cudaEventRecord(cs.app, stream));
            CUDA_CHECK(cudaStreamWaitEvent(p->streams_d2h[i], cs.app));
        }

        if (p->copy_slots[peer][slot].host_read_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams_d2h[i], p->copy_slots[peer][slot].host_read_done));
        }

        if (!convert_bf16 && !compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams_d2h[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t elem_off  = c * chunk_elems;
            const size_t this_ne   = std::min<size_t>(chunk_elems, (size_t) ne - elem_off);
            const size_t offset    = elem_off * sizeof(T_src);
            const size_t this_bytes = this_ne * sizeof(T_src);

            if constexpr (convert_bf16) {
                if (compute[i]) {
                    to_bf16(dst_buf[i] + elem_off, src_buf[i] + elem_off, this_ne, stream);
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    CUDA_CHECK(cudaMemsetAsync(src_buf[i] + elem_off, 0, this_bytes, stream));
                }
                CUDA_CHECK(cudaEventRecord(cs.conv[c], stream));
                CUDA_CHECK(cudaStreamWaitEvent(p->streams_d2h[i], cs.conv[c]));
            }

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i][slot].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams_d2h[i]));
            CUDA_CHECK(cudaEventRecord(cs.cpy[c], p->streams_d2h[i]));
        }
    }

    // Stage 2: H2D stream pulls peer chunks concurrently with Stage 1 D2H,
    // and compute stream reduces each chunk as soon as its H2D finishes.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cudaStream_t stream = cuda_ctx[i]->stream();

        auto & cs_me   = p->copy_slots[i][slot];
        auto & cs_peer = p->copy_slots[peer][slot];

        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams_h2d[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t elem_off   = c * chunk_elems;
            const size_t this_ne    = std::min<size_t>(chunk_elems, (size_t) ne - elem_off);
            const size_t offset     = elem_off * sizeof(T_src);
            const size_t this_bytes = this_ne * sizeof(T_src);

            CUDA_CHECK(cudaStreamWaitEvent(p->streams_h2d[i], cs_peer.cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer][slot].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams_h2d[i]));
            CUDA_CHECK(cudaEventRecord(cs_me.h2d[c], p->streams_h2d[i]));
        }

        CUDA_CHECK(cudaEventRecord(cs_me.host_read_done, p->streams_h2d[i]));
        cs_me.host_read_done_valid = true;

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t elem_off = c * chunk_elems;
            const size_t this_ne  = std::min<size_t>(chunk_elems, (size_t) ne - elem_off);
            const size_t offset   = elem_off * sizeof(T_src);

            CUDA_CHECK(cudaStreamWaitEvent(stream, cs_me.h2d[c]));
            if constexpr (!convert_bf16) {
                // In-place src == dst: wait for our own chunk D2H before overwriting dst.
                CUDA_CHECK(cudaStreamWaitEvent(stream, cs_me.cpy[c]));
            }

            const int block_size = 256;
            int n_blocks = (int) (((this_ne + 3) / 4 + block_size - 1) / block_size);
            if (n_blocks > 1024) {
                n_blocks = 1024;
            }
            if (n_blocks < 1) {
                n_blocks = 1;
            }
            ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, stream>>>(
                dst_buf[i] + elem_off,
                reinterpret_cast<const T_src *>(p->dev_tmp[i] + offset),
                (int) this_ne);
            CUDA_CHECK(cudaGetLastError());
        }

        if constexpr (convert_bf16) {
            // Ensure own D2H finished reading bf16_tmp before pool release.
            CUDA_CHECK(cudaStreamWaitEvent(stream, cs_me.cpy[copy_chunks - 1]));
        }

        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], stream));
    }
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
            p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t input_nbytes = ggml_nbytes(tensors[0]);

    const bool use_bf16 =
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    const bool use_copy_engine =
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold;

    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_bf16) {
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, compute_flag, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, compute_flag, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, compute_flag, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, compute_flag, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems     = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes = chunk_elems * input_type_size;
            const size_t chunk_wire_bytes = chunk_elems * type_size;

            const int slot  = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
            p->call_count++;
            const int token = static_cast<int>(p->call_count);

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

#if !defined(GGML_USE_HIP)
                const int n_blocks = chunk_wire_bytes > 81920 ? GGML_CUDA_AR_KERNEL_MAX_BLOCKS : 8;
                const int n_waves  = chunk_wire_bytes >= 163840 ? 4 : (chunk_wire_bytes > 81920 ? 2 : 1);
#define LAUNCH_AR_FD(T_dst, T_wire, NW) \
                ggml_cuda_ar_kernel_fd<T_dst, T_wire, NW><<<dim3(n_blocks), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                    reinterpret_cast<const T_wire *>(p->host_buf[peer].dev + (size_t) slot * p->buf_bytes), \
                    static_cast<int>(chunk_elems), \
                    ggml_cuda_ar_arrival_ptr(p, slot, i), \
                    ggml_cuda_ar_arrival_ptr(p, slot, peer), \
                    token)

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                do { \
                    if (n_waves >= 4) { \
                        LAUNCH_AR_FD(T_dst, T_wire, 4); \
                    } else if (n_waves >= 2) { \
                        LAUNCH_AR_FD(T_dst, T_wire, 2); \
                    } else { \
                        LAUNCH_AR_FD(T_dst, T_wire, 1); \
                    } \
                } while (0)
#else
#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(8), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                    reinterpret_cast<const T_wire *>(p->host_buf[peer].dev + (size_t) slot * p->buf_bytes), \
                    static_cast<int>(chunk_elems), \
                    ggml_cuda_ar_arrival_ptr(p, slot, i), \
                    ggml_cuda_ar_arrival_ptr(p, slot, peer), \
                    token)
#endif

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
#if !defined(GGML_USE_HIP)
#undef LAUNCH_AR_FD
#endif
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }

    return ok;
}

template <typename T_src>
static bool ggml_cuda_ar_mul_mat_allreduce_pass(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor          ** nodes,
        int64_t                 tok_base,
        int64_t                 pass_tok,
        int                     n_chunks) {
    constexpr bool convert_bf16 = std::is_same_v<T_src, nv_bfloat16>;
    const int64_t ne0 = nodes[0]->ne[0];
    const int64_t pass_ne = ne0 * pass_tok;
    const size_t  pass_wire_bytes = (size_t) pass_ne * sizeof(T_src);
    GGML_ASSERT(pass_wire_bytes <= p->copy_bytes);
    GGML_ASSERT(n_chunks >= 2 && n_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    const int slot = static_cast<int>(p->copy_call_count % GGML_CUDA_AR_COPY_POOL_SIZE);
    p->copy_call_count++;

    ggml_backend_cuda_context * cuda_ctx[2] = {};
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[2];
    to_bf16_cuda_t to_bf16 = convert_bf16 ? ggml_get_to_bf16_cuda(GGML_TYPE_F32) : nullptr;

    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        if constexpr (convert_bf16) {
            bf16_tmp[i].pool = &cuda_ctx[i]->pool();
            bf16_tmp[i].alloc(pass_ne);
        }

        if (p->copy_slots[peer][slot].host_read_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams_d2h[i], p->copy_slots[peer][slot].host_read_done));
        }
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams_h2d[i], p->dev_tmp_kernel_done[i]));
        }
    }

    // Divide tokens into chunks aligned to 16 where possible so MMQ tiles stay full.
    int64_t chunk_tok_base = ((pass_tok + n_chunks - 1) / n_chunks + 15) & ~int64_t(15);
    int actual_chunks = 0;
    int64_t tok_starts[GGML_CUDA_AR_COPY_MAX_CHUNKS];
    int64_t tok_counts[GGML_CUDA_AR_COPY_MAX_CHUNKS];
    for (int64_t t = 0; t < pass_tok && actual_chunks < GGML_CUDA_AR_COPY_MAX_CHUNKS; ) {
        int64_t rem = pass_tok - t;
        int64_t cnt = (actual_chunks == GGML_CUDA_AR_COPY_MAX_CHUNKS - 1) ? rem : std::min(chunk_tok_base, rem);
        tok_starts[actual_chunks] = t;
        tok_counts[actual_chunks] = cnt;
        t += cnt;
        actual_chunks++;
    }

    // Stage 1: run MUL_MAT chunk c, convert to wire type if BF16, and queue D2H + peer H2D
    // before moving to chunk c+1 so compute overlaps with full-duplex PCIe DMA.
    for (int c = 0; c < actual_chunks; ++c) {
        const int64_t t_rel     = tok_starts[c];
        const int64_t t_cnt     = tok_counts[c];
        const int64_t t_abs     = tok_base + t_rel;
        const int64_t elem_off  = t_rel * ne0;
        const int64_t this_ne   = t_cnt * ne0;
        const size_t  wire_off  = (size_t) elem_off * sizeof(T_src);
        const size_t  wire_bytes = (size_t) this_ne * sizeof(T_src);

        for (int i = 0; i < 2; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            cudaStream_t stream = cuda_ctx[i]->stream();
            auto & cs = p->copy_slots[i][slot];

            ggml_tensor * dst  = nodes[i];
            ggml_tensor * src0 = dst->src[0];
            ggml_tensor * src1 = dst->src[1];

            ggml_tensor src1_sub = *src1;
            src1_sub.op        = GGML_OP_NONE;
            src1_sub.view_src  = nullptr;
            src1_sub.view_offs = 0;
            src1_sub.extra     = nullptr;
            src1_sub.ne[1]     = t_cnt;
            src1_sub.nb[2]     = (size_t) t_cnt * src1_sub.nb[1];
            src1_sub.nb[3]     = src1_sub.nb[2];
            src1_sub.data      = static_cast<char *>(src1->data) + (size_t) t_abs * src1->nb[1];

            ggml_tensor dst_sub = *dst;
            dst_sub.ne[1]  = t_cnt;
            dst_sub.nb[2]  = (size_t) t_cnt * dst_sub.nb[1];
            dst_sub.nb[3]  = dst_sub.nb[2];
            dst_sub.data   = static_cast<char *>(dst->data) + (size_t) t_abs * dst->nb[1];
            dst_sub.src[0] = src0;
            dst_sub.src[1] = &src1_sub;

            ggml_cuda_op_mul_mat(*cuda_ctx[i], &dst_sub);

            const void * d2h_src = nullptr;
            if constexpr (convert_bf16) {
                to_bf16(static_cast<const float *>(dst_sub.data), bf16_tmp[i].get() + elem_off, this_ne, stream);
                CUDA_CHECK(cudaGetLastError());
                d2h_src = bf16_tmp[i].get() + elem_off;
            } else {
                d2h_src = dst_sub.data;
            }

            CUDA_CHECK(cudaEventRecord(cs.conv[c], stream));
            CUDA_CHECK(cudaStreamWaitEvent(p->streams_d2h[i], cs.conv[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i][slot].host + wire_off, d2h_src, wire_bytes,
                cudaMemcpyDeviceToHost, p->streams_d2h[i]));
            CUDA_CHECK(cudaEventRecord(cs.cpy[c], p->streams_d2h[i]));
        }

        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            auto & cs_me   = p->copy_slots[i][slot];
            auto & cs_peer = p->copy_slots[peer][slot];

            CUDA_CHECK(cudaStreamWaitEvent(p->streams_h2d[i], cs_peer.cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + wire_off, p->host_large[peer][slot].host + wire_off, wire_bytes,
                cudaMemcpyHostToDevice, p->streams_h2d[i]));
            CUDA_CHECK(cudaEventRecord(cs_me.h2d[c], p->streams_h2d[i]));
        }
    }

    // Stage 2: reduce received chunks onto dst on compute stream.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cudaStream_t stream = cuda_ctx[i]->stream();
        auto & cs_me = p->copy_slots[i][slot];

        CUDA_CHECK(cudaEventRecord(cs_me.host_read_done, p->streams_h2d[i]));
        cs_me.host_read_done_valid = true;

        float * dst_pass = static_cast<float *>(nodes[i]->data) + tok_base * ne0;
        for (int c = 0; c < actual_chunks; ++c) {
            const int64_t elem_off = tok_starts[c] * ne0;
            const int64_t this_ne  = tok_counts[c] * ne0;
            const size_t  wire_off = (size_t) elem_off * sizeof(T_src);

            CUDA_CHECK(cudaStreamWaitEvent(stream, cs_me.h2d[c]));
            if constexpr (!convert_bf16) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, cs_me.cpy[c]));
            }

            const int block_size = 256;
            int n_blocks = (int) (((this_ne + 3) / 4 + block_size - 1) / block_size);
            if (n_blocks > 1024) {
                n_blocks = 1024;
            }
            if (n_blocks < 1) {
                n_blocks = 1;
            }
            ggml_cuda_ar_add_kernel<float, T_src><<<n_blocks, block_size, 0, stream>>>(
                dst_pass + elem_off,
                reinterpret_cast<const T_src *>(p->dev_tmp[i] + wire_off),
                (int) this_ne);
            CUDA_CHECK(cudaGetLastError());
        }

        if constexpr (convert_bf16) {
            // Wait for own D2H before bf16_tmp returns to the CUDA pool.
            CUDA_CHECK(cudaStreamWaitEvent(stream, cs_me.cpy[actual_chunks - 1]));
        }
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], stream));
    }
    p->dev_tmp_kernel_done_valid = true;
    return true;
}

bool ggml_cuda_ar_mul_mat_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor          ** nodes) {
    static const int overlap_enabled = []() {
        const char * env = std::getenv("GGML_CUDA_AR_OVERLAP");
        return env ? std::atoi(env) : 1;
    }();
    static const int overlap_chunks_env = []() {
        const char * env = std::getenv("GGML_CUDA_AR_OVERLAP_CHUNKS");
        return env ? std::atoi(env) : 0;
    }();
    if (!overlap_enabled || !p || p->n_devices != 2) {
        return false;
    }

    const int64_t ne0 = nodes[0]->ne[0];
    const int64_t ne1 = nodes[0]->ne[1];
    if (ne1 < 256 || (ne0 & 3) != 0) {
        return false;
    }

    for (int i = 0; i < 2; ++i) {
        ggml_tensor * dst = nodes[i];
        if (!dst || dst->op != GGML_OP_MUL_MAT || dst->type != GGML_TYPE_F32) {
            return false;
        }
        if ((dst->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (dst->ne[0] != ne0 || dst->ne[1] != ne1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
            return false;
        }
        if (dst->view_src != nullptr || dst->extra != nullptr || !ggml_is_contiguous(dst)) {
            return false;
        }
        if (((uintptr_t) dst->data & 0xF) != 0 || (dst->nb[1] & 0xF) != 0) {
            return false;
        }
        if (ggml_get_src_scale(dst, 0) != nullptr) {
            return false;
        }
        ggml_tensor * src0 = dst->src[0];
        ggml_tensor * src1 = dst->src[1];
        if (!src0 || !src1 || !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
            return false;
        }
        if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
            return false;
        }
        if (src1->ne[1] != ne1 || src1->type != GGML_TYPE_F32) {
            return false;
        }
        if (src0->ne[0] != src1->ne[0] || src0->ne[1] != ne0) {
            return false;
        }
    }

    const int64_t ne = ne0 * ne1;
    const size_t  input_nbytes = (size_t) ne * sizeof(float);
    const bool    use_bf16 = p->bf16_threshold > 0 && input_nbytes >= p->bf16_threshold;
    const size_t  wire_type_size = use_bf16 ? sizeof(nv_bfloat16) : sizeof(float);
    const size_t  total_wire_bytes = (size_t) ne * wire_type_size;

    if (p->copy_threshold == 0 || total_wire_bytes < p->copy_threshold) {
        return false;
    }

    const int64_t max_pass_tok = (int64_t) (p->copy_bytes / ((size_t) ne0 * wire_type_size));
    if (max_pass_tok < 128) {
        return false;
    }

    for (int64_t tok_base = 0; tok_base < ne1; tok_base += max_pass_tok) {
        const int64_t pass_tok = std::min(max_pass_tok, ne1 - tok_base);
        int n_chunks = overlap_chunks_env > 0
            ? overlap_chunks_env
            : (int) std::max<int64_t>(4, std::min<int64_t>(GGML_CUDA_AR_COPY_MAX_CHUNKS, pass_tok / 128));
        n_chunks = std::max(2, std::min(n_chunks, GGML_CUDA_AR_COPY_MAX_CHUNKS));

        bool ok = use_bf16
            ? ggml_cuda_ar_mul_mat_allreduce_pass<nv_bfloat16>(p, backends, nodes, tok_base, pass_tok, n_chunks)
            : ggml_cuda_ar_mul_mat_allreduce_pass<float>(p, backends, nodes, tok_base, pass_tok, n_chunks);
        if (!ok) {
            return false;
        }
    }
    return true;
}

#else // defined(GGML_USE_MUSA)

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_mul_mat_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}

#endif // !defined(GGML_USE_MUSA)
