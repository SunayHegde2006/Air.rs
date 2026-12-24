// Air.rs GEMM F1 Q4_K_M / Q4_0 CUDA Kernel
// Target: NVIDIA RTX 3060 12GB (sm_86), 28 SMs, 360 GB/s Peak Bandwidth
// Decode Phase: M=1, N=dim, K=in_dim
// Tile Config: TILE_N=128, TILE_K=64, SPLIT_K=8, BLOCK_SIZE=256 (8 warps)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define TILE_N 128
#define TILE_K 64
#define SPLIT_K 8
#define BLOCK_SIZE 256  // 8 warps

__device__ __forceinline__ half unpack_q4(uint8_t byte, int nibble, half scale, half min_val) {
    int q = (nibble == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
    return __hadd(__hmul(__int2half_rn(q), scale), min_val);
}

__device__ __forceinline__ void atomic_add_half(half* address, half val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    atomicAdd(address, val);
#else
    (void)address; (void)val;
#endif
}

__global__ void gemm_f1_q4_decode(
    const half* __restrict__ A,           // [1, K] input activation vector
    const uint8_t* __restrict__ B_packed, // [N, (K+1)/2] packed 4-bit weights
    const half* __restrict__ B_scales,    // [N, (K+31)/32] per-block scale factors
    const half* __restrict__ B_mins,      // [N, (K+31)/32] per-block minimum values
    half* __restrict__ C,                 // [1, N] output logits / activations
    const int N, const int K
) {
    const int n_offset = blockIdx.x * TILE_N;
    const int tid = threadIdx.x;
    const int n_local = tid & (TILE_N - 1);   // 0..127
    const int k_half = tid >> 7;              // 0 or 1 (each covers 32 of TILE_K=64)

    const int packed_stride = (K + 1) >> 1;
    const int scale_stride = (K + 31) >> 5;

    __shared__ half sA[TILE_K];
    __shared__ half sB[TILE_K][TILE_N + 1];
    __shared__ float sReduce[TILE_N];

    float acc = 0.0f;

    for (int k_offset = blockIdx.y * TILE_K; k_offset < K; k_offset += gridDim.y * TILE_K) {
        if (tid < TILE_K) {
            int k_idx = k_offset + tid;
            sA[tid] = (k_idx < K) ? __ldg(&A[k_idx]) : __float2half(0.0f);
        }

        // Cooperatively load & dequantize 64 x 128 B tile (8192 elements = 32 per thread)
        #pragma unroll
        for (int idx = tid; idx < TILE_K * TILE_N; idx += BLOCK_SIZE) {
            int lk = idx / TILE_N;
            int ln = idx % TILE_N;
            int global_n = n_offset + ln;
            int global_k = k_offset + lk;
            if (global_n < N && global_k < K) {
                uint8_t byte_val = __ldg(&B_packed[global_n * packed_stride + (global_k >> 1)]);
                int scale_idx = global_n * scale_stride + (global_k >> 5);
                half scale = __ldg(&B_scales[scale_idx]);
                half min_val = (B_mins != nullptr) ? __ldg(&B_mins[scale_idx]) : __float2half(0.0f);
                sB[lk][ln] = unpack_q4(byte_val, global_k & 1, scale, min_val);
            } else {
                sB[lk][ln] = __float2half(0.0f);
            }
        }

        __syncthreads();

        // Load thread's 32 A values into register fragments (4 x 8) and accumulate in FP32
        const int k_start = k_half * 32;
        if (n_offset + n_local < N) {
            #pragma unroll
            for (int k_chunk = 0; k_chunk < 32; k_chunk += 8) {
                half a_frag[8];
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    a_frag[i] = sA[k_start + k_chunk + i];
                }
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    acc += __half2float(a_frag[i]) * __half2float(sB[k_start + k_chunk + i][n_local]);
                }
            }
        }

        __syncthreads();
    }

    if (k_half == 1) {
        sReduce[n_local] = acc;
    }
    __syncthreads();

    if (k_half == 0) {
        int out_n = n_offset + n_local;
        if (out_n < N) {
            float total = acc + sReduce[n_local];
            if (gridDim.y == 1) {
                C[out_n] = __float2half(total);
            } else {
                atomic_add_half(&C[out_n], __float2half(total));
            }
        }
    }
}

// C-ABI Export Wrapper for Rust HAL FFI
extern "C" {
    void launch_gemm_f1_q4(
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
        gemm_f1_q4_decode<<<grid, block, 0, stream>>>(
            (const half*)A, (const uint8_t*)B_packed,
            (const half*)B_scales, (const half*)B_mins,
            (half*)C, N, K
        );
    }
}
