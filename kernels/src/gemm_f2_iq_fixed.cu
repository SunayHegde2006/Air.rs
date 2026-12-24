// Air.rs IQ Codebook GEMM CUDA Kernel with Shared Memory LUT (FIX #2)
// Target: RTX 3060 sm_86, eliminates global memory random access overhead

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

__global__ void gemm_f2_iq_fixed(
    const half* __restrict__ A,              // [1, K] input
    const uint8_t* __restrict__ B_indices,   // [N, K] indices
    const half* __restrict__ B_scales,       // [N, (K+31)/32] scales
    const half* __restrict__ B_mins,         // [N, (K+31)/32] mins (nullable)
    half* __restrict__ C,                    // [1, N] output
    const int N, const int K,
    const half* __restrict__ codebook,       // [codebook_size] global codebook
    const int codebook_size
) {
    const int tid = threadIdx.x;
    const int n_off = blockIdx.x * TILE_N;
    const int n_local = tid & (TILE_N - 1);
    const int k_half = tid >> 7;
    const int scale_stride = (K + 31) >> 5;

    // Load codebook into shared memory (1 cycle SRAM lookup, broadcast)
    __shared__ half s_codebook[256];
    if (tid < 256) {
        s_codebook[tid] = (tid < codebook_size) ? __ldg(&codebook[tid]) : __float2half(0.0f);
    }

    __shared__ half sA[TILE_K];
    __shared__ half sB[TILE_K][TILE_N + 1];
    __shared__ float sReduce[TILE_N];

    __syncthreads();

    float acc = 0.0f;

    for (int k_off = blockIdx.y * TILE_K; k_off < K; k_off += gridDim.y * TILE_K) {
        if (tid < TILE_K) {
            int gk = k_off + tid;
            sA[tid] = (gk < K) ? __ldg(&A[gk]) : __float2half(0.0f);
        }

        #pragma unroll
        for (int idx = tid; idx < TILE_K * TILE_N; idx += BLOCK_SIZE) {
            int lk = idx / TILE_N;
            int ln = idx % TILE_N;
            int gn = n_off + ln;
            int gk = k_off + lk;
            if (gn < N && gk < K) {
                uint8_t cb_idx = __ldg(&B_indices[gn * K + gk]);
                half weight = (cb_idx < codebook_size) ? s_codebook[cb_idx] : __float2half(0.0f);
                int scale_idx = gn * scale_stride + (gk >> 5);
                half scale = __ldg(&B_scales[scale_idx]);
                half mn = (B_mins != nullptr) ? __ldg(&B_mins[scale_idx]) : __float2half(0.0f);
                sB[lk][ln] = __hadd(__hmul(weight, scale), mn);
            } else {
                sB[lk][ln] = __float2half(0.0f);
            }
        }
        __syncthreads();

        const int k_start = k_half * 32;
        if (n_off + n_local < N) {
            #pragma unroll 8
            for (int k = 0; k < 32; k++) {
                acc += __half2float(sA[k_start + k]) * __half2float(sB[k_start + k][n_local]);
            }
        }
        __syncthreads();
    }

    if (k_half == 1) {
        sReduce[n_local] = acc;
    }
    __syncthreads();

    if (k_half == 0) {
        int global_n = n_off + n_local;
        if (global_n < N) {
            float total = acc + sReduce[n_local];
            if (gridDim.y == 1) {
                C[global_n] = __float2half(total);
            } else {
                atomic_add_half(&C[global_n], __float2half(total));
            }
        }
    }
}

extern "C" {
    void launch_gemm_f2_iq_fixed(
        const void* A, const void* B_indices, const void* B_scales,
        const void* B_mins, void* C, int N, int K, const void* codebook,
        int codebook_size, cudaStream_t stream
    ) {
        if (N <= 0 || K <= 0) return;
        int k_tiles = (K + TILE_K - 1) / TILE_K;
        int split_k = (k_tiles < SPLIT_K) ? k_tiles : SPLIT_K;
        if (split_k > 1) {
            cudaMemsetAsync(C, 0, (size_t)N * sizeof(half), stream);
        }
        dim3 grid((N + TILE_N - 1) / TILE_N, split_k);
        dim3 block(BLOCK_SIZE);
        gemm_f2_iq_fixed<<<grid, block, 0, stream>>>(
            (const half*)A, (const uint8_t*)B_indices, (const half*)B_scales,
            (const half*)B_mins, (half*)C, N, K, (const half*)codebook,
            codebook_size
        );
    }

    // C-ABI alias matching Rust HAL CudaKernelLoader FnGemmF2Iq
    void launch_gemm_f2_iq(
        const void* A, const void* B_indices, const void* B_codebook,
        const void* B_scales, void* C, int N, int K, cudaStream_t stream
    ) {
        launch_gemm_f2_iq_fixed(A, B_indices, B_scales, nullptr, C, N, K, B_codebook, 256, stream);
    }
}
