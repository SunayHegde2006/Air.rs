// Air.rs Warp-Specialized GEMM Q4 CUDA Kernel (Double-Buffered Producer/Consumer)
// Target: NVIDIA RTX 3060 12GB (sm_86)
// Overlaps global load + Q4 dequantization (Warps 0-3) with FP32 dot product (Warps 4-7).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define TILE_N 128
#define TILE_K 64
#define SPLIT_K 8
#define BLOCK_SIZE 256

__device__ __forceinline__ void atomic_add_half(half* address, half val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    atomicAdd(address, val);
#else
    (void)address; (void)val;
#endif
}

__device__ __forceinline__ half unpack_q4_ws(uint8_t byte, int nibble_idx, half scale, half min_val) {
    uint8_t q = (nibble_idx == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
    return __hadd(__hmul(__int2half_rn(q), scale), min_val);
}

__device__ __forceinline__ void load_tile_to_smem(
    const half* __restrict__ A,
    const uint8_t* __restrict__ B_packed,
    const half* __restrict__ B_scales,
    const half* __restrict__ B_mins,
    half sA_buf[TILE_K],
    half sB_buf[TILE_K][TILE_N + 1],
    int n_offset, int k_offset, int N, int K,
    int packed_stride, int scale_stride,
    int worker_tid, int num_workers
) {
    for (int lk = worker_tid; lk < TILE_K; lk += num_workers) {
        int gk = k_offset + lk;
        sA_buf[lk] = (gk < K) ? __ldg(&A[gk]) : __float2half(0.0f);
    }

    for (int idx = worker_tid; idx < TILE_K * TILE_N; idx += num_workers) {
        int lk = idx / TILE_N;
        int ln = idx % TILE_N;
        int global_n = n_offset + ln;
        int global_k = k_offset + lk;
        if (global_n < N && global_k < K) {
            uint8_t byte_val = __ldg(&B_packed[global_n * packed_stride + (global_k >> 1)]);
            int scale_idx = global_n * scale_stride + (global_k >> 5);
            half scale = __ldg(&B_scales[scale_idx]);
            half min_val = (B_mins != nullptr) ? __ldg(&B_mins[scale_idx]) : __float2half(0.0f);
            sB_buf[lk][ln] = unpack_q4_ws(byte_val, global_k & 1, scale, min_val);
        } else {
            sB_buf[lk][ln] = __float2half(0.0f);
        }
    }
}

__global__ void warp_specialized_gemm_q4(
    const half* __restrict__ A,           // [1, K] input
    const uint8_t* __restrict__ B_packed, // [N, (K+1)/2] packed 4-bit weights
    const half* __restrict__ B_scales,    // [N, (K+31)/32] scales
    const half* __restrict__ B_mins,      // [N, (K+31)/32] mins
    half* __restrict__ C,                 // [1, N] output
    const int N, const int K
) {
    const int n_offset = blockIdx.x * TILE_N;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int packed_stride = (K + 1) >> 1;
    const int scale_stride = (K + 31) >> 5;
    const int k_step = gridDim.y * TILE_K;

    __shared__ half sA[2][TILE_K];
    __shared__ half sB[2][TILE_K][TILE_N + 1];

    int buf = 0;
    int k_curr = blockIdx.y * TILE_K;

    // Prologue: all 256 threads cooperatively load the first tile into buffer 0
    if (k_curr < K) {
        load_tile_to_smem(
            A, B_packed, B_scales, B_mins,
            sA[buf], sB[buf],
            n_offset, k_curr, N, K,
            packed_stride, scale_stride,
            tid, BLOCK_SIZE
        );
    }
    __syncthreads();

    float acc = 0.0f;

    while (k_curr < K) {
        int k_next = k_curr + k_step;

        if (warp_id < 4) {
            // PRODUCER WARPS (0..3, 128 threads): prefetch & dequantize next tile into sB[buf ^ 1]
            if (k_next < K) {
                load_tile_to_smem(
                    A, B_packed, B_scales, B_mins,
                    sA[buf ^ 1], sB[buf ^ 1],
                    n_offset, k_next, N, K,
                    packed_stride, scale_stride,
                    tid, 128
                );
            }
        } else {
            // CONSUMER WARPS (4..7, 128 threads = 1 thread per N column): compute on sB[buf]
            int n_local = tid - 128;
            if (n_offset + n_local < N) {
                #pragma unroll 8
                for (int k = 0; k < TILE_K; k++) {
                    acc += __half2float(sA[buf][k]) * __half2float(sB[buf][k][n_local]);
                }
            }
        }

        __syncthreads();
        buf ^= 1;
        k_curr = k_next;
    }

    if (warp_id >= 4) {
        int out_n = n_offset + (tid - 128);
        if (out_n < N) {
            if (gridDim.y == 1) {
                C[out_n] = __float2half(acc);
            } else {
                atomic_add_half(&C[out_n], __float2half(acc));
            }
        }
    }
}

extern "C" {
    void launch_warp_specialized_gemm_q4(
        const void* A, const void* B_packed, const void* B_scales,
        const void* B_mins, void* C, int N, int K, cudaStream_t stream
    ) {
        if (N <= 0 || K <= 0) return;
        int k_tiles = (K + TILE_K - 1) / TILE_K;
        int split_k = (k_tiles < SPLIT_K) ? k_tiles : SPLIT_K;
        if (split_k > 1) {
            cudaMemsetAsync(C, 0, (size_t)N * sizeof(half), stream);
        }
        dim3 grid((N + TILE_N - 1) / TILE_N, split_k);
        dim3 block(BLOCK_SIZE);
        warp_specialized_gemm_q4<<<grid, block, 0, stream>>>(
            (const half*)A, (const uint8_t*)B_packed, (const half*)B_scales,
            (const half*)B_mins, (half*)C, N, K
        );
    }
}
