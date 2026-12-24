// Air.rs GEMM F3 FP8 (FP8-E4M3FN) CUDA Kernel
// Target: NVIDIA RTX 3060 12GB (sm_86)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define TILE_N 128
#define TILE_K 64
#define SPLIT_K 8
#define BLOCK_SIZE 256

// Convert 8-bit FP8 (E4M3FN format: 1 sign, 4 exponent bias=7, 3 mantissa) to half
__device__ __forceinline__ half fp8_e4m3_to_half(uint8_t val) {
    uint8_t sign = (val >> 7) & 0x1;
    uint8_t exp = (val >> 3) & 0xF;
    uint8_t mant = val & 0x7;

    if (exp == 0 && mant == 0) return __float2half(0.0f);
    if (exp == 15 && mant == 7) return __float2half(0.0f); // NaN guard

    float res;
    if (exp == 0) {
        // Subnormal: (-1)^s * 2^(-6) * (mant / 8)
        res = ((float)mant * 0.125f) * ldexpf(1.0f, -6);
    } else {
        // Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
        res = (1.0f + (float)mant * 0.125f) * ldexpf(1.0f, (int)exp - 7);
    }
    if (sign) res = -res;
    return __float2half(res);
}

__device__ __forceinline__ void atomic_add_half(half* address, half val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    atomicAdd(address, val);
#else
    (void)address; (void)val;
#endif
}

__global__ void gemm_f3_fp8_decode(
    const half* __restrict__ A,          // [1, K] input
    const uint8_t* __restrict__ B_fp8,   // [N, K] FP8 weights
    const half* __restrict__ B_scales,   // [N, (K+31)/32] scales
    half* __restrict__ C,                // [1, N] output
    const int N, const int K
) {
    const int n_offset = blockIdx.x * TILE_N;
    const int tid = threadIdx.x;
    const int n_local = tid & (TILE_N - 1);
    const int k_half = tid >> 7;
    const int scale_stride = (K + 31) >> 5;
    const int global_n = n_offset + n_local;

    __shared__ half sA[TILE_K];
    __shared__ float sReduce[TILE_N];

    float acc = 0.0f;

    for (int k_offset = blockIdx.y * TILE_K; k_offset < K; k_offset += gridDim.y * TILE_K) {
        if (tid < TILE_K) {
            int gk = k_offset + tid;
            sA[tid] = (gk < K) ? __ldg(&A[gk]) : __float2half(0.0f);
        }
        __syncthreads();

        if (global_n < N) {
            const int k_start = k_half * 32;
            #pragma unroll 8
            for (int k = 0; k < 32; k++) {
                int global_k = k_offset + k_start + k;
                if (global_k < K) {
                    int b_idx = global_n * K + global_k;
                    int scale_idx = global_n * scale_stride + (global_k >> 5);
                    uint8_t fp8_val = __ldg(&B_fp8[b_idx]);
                    half scale = __ldg(&B_scales[scale_idx]);
                    float w_val = __half2float(__hmul(fp8_e4m3_to_half(fp8_val), scale));
                    acc += __half2float(sA[k_start + k]) * w_val;
                }
            }
        }
        __syncthreads();
    }

    if (k_half == 1) {
        sReduce[n_local] = acc;
    }
    __syncthreads();

    if (k_half == 0 && global_n < N) {
        float total = acc + sReduce[n_local];
        if (gridDim.y == 1) {
            C[global_n] = __float2half(total);
        } else {
            atomic_add_half(&C[global_n], __float2half(total));
        }
    }
}

extern "C" {
    void launch_gemm_f3_fp8(
        const void* A, const void* B_fp8, const void* B_scales,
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
        gemm_f3_fp8_decode<<<grid, block, 0, stream>>>(
            (const half*)A, (const uint8_t*)B_fp8, (const half*)B_scales,
            (half*)C, N, K
        );
    }
}
