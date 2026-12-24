// Air.rs GEMM F1 Q8_0 / Q8_K CUDA Kernel
// Target: NVIDIA RTX 3060 12GB (sm_86), 28 SMs
// Decode Phase: M=1, N=dim, K=in_dim

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define TILE_N 128
#define TILE_K 64
#define SPLIT_K 8
#define BLOCK_SIZE 256  // 8 warps; each warp handles 16 columns (128 / 8 = 16)

__device__ __forceinline__ void atomic_add_half(half* address, half val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    atomicAdd(address, val);
#else
    (void)address; (void)val;
#endif
}

__global__ void gemm_f1_q8_decode(
    const half* __restrict__ A,           // [1, K] input activations
    const int8_t* __restrict__ B_quant,   // [N, K] 8-bit quantized weights
    const half* __restrict__ B_scales,    // [N, (K+31)/32] per-block scales
    half* __restrict__ C,                 // [1, N] output
    const int N, const int K
) {
    const int n_offset = blockIdx.x * TILE_N;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..7
    const int lane_id = tid & 31;   // 0..31
    const int scale_stride = (K + 31) >> 5;

    // 8 warps handle 16 columns each = 128 columns total; 32 lanes coalesce along K
    const int cols_per_warp = TILE_N / (BLOCK_SIZE / 32); // 16
    const int warp_n_base = n_offset + warp_id * cols_per_warp;

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        acc[i] = 0.0f;
    }

    for (int k_offset = blockIdx.y * TILE_K; k_offset < K; k_offset += gridDim.y * TILE_K) {
        int gk0 = k_offset + lane_id;
        int gk1 = k_offset + 32 + lane_id;
        float a0 = (gk0 < K) ? __half2float(__ldg(&A[gk0])) : 0.0f;
        float a1 = (gk1 < K) ? __half2float(__ldg(&A[gk1])) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int global_n = warp_n_base + i;
            if (global_n < N) {
                if (gk0 < K) {
                    int8_t q0 = __ldg(&B_quant[global_n * K + gk0]);
                    float s0 = __half2float(__ldg(&B_scales[global_n * scale_stride + (gk0 >> 5)]));
                    acc[i] += a0 * ((float)q0 * s0);
                }
                if (gk1 < K) {
                    int8_t q1 = __ldg(&B_quant[global_n * K + gk1]);
                    float s1 = __half2float(__ldg(&B_scales[global_n * scale_stride + (gk1 >> 5)]));
                    acc[i] += a1 * ((float)q1 * s1);
                }
            }
        }
    }

    // Reduce each column's partial sum across the 32 warp lanes
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        float val = acc[i];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            int out_n = warp_n_base + i;
            if (out_n < N) {
                if (gridDim.y == 1) {
                    C[out_n] = __float2half(val);
                } else {
                    atomic_add_half(&C[out_n], __float2half(val));
                }
            }
        }
    }
}

extern "C" {
    void launch_gemm_f1_q8(
        const void* A, const void* B_quant, const void* B_scales,
        void* C, int N, int K, cudaStream_t stream
    ) {
        if (N <= 0 || K <= 0) return;
        int k_tiles = (K + TILE_K - 1) / TILE_K;
        int split_k = (k_tiles < SPLIT_K) ? k_tiles : SPLIT_K;
        if (split_k > 1) {
            cudaMemsetAsync(C, 0, (size_t)N * sizeof(half), stream);
        }
        dim3 grid((N + TILE_N - 1) / TILE_N, split_k);
        dim3 block(BLOCK_SIZE);
        gemm_f1_q8_decode<<<grid, block, 0, stream>>>(
            (const half*)A, (const int8_t*)B_quant, (const half*)B_scales,
            (half*)C, N, K
        );
    }
}
