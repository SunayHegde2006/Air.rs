// Air.rs Pipelined Sub-Bit GEMM CUDA Kernel (FIX #3)
// Target: RTX 3060 sm_86, pipelines 4x32-bit ternary word loads (16 2-bit trits per word = 64 weights/chunk)
// Encoding per 2-bit trit: 0b01 (+1), 0b10 (-1), 0b00/0b11 (0).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define TILE_N 128

__device__ __forceinline__ float decode_trit(uint32_t code) {
    // code & 1 -> +1 bit; (code >> 1) & 1 -> -1 bit
    return (float)((int)(code & 1u) - (int)((code >> 1) & 1u));
}

__global__ void gemm_f5_subbit_pipelined(
    const half* __restrict__ A,              // [1, K] activations
    const uint32_t* __restrict__ B_packed,   // [N, (K+15)/16] 16 2-bit trits per uint32_t
    const half* __restrict__ B_scales,       // [N, (K+31)/32] optional per-32 block scales (nullable)
    half* __restrict__ C,                    // [1, N] output
    const int N, const int K
) {
    const int tid = threadIdx.x;
    const int n = blockIdx.x * TILE_N + tid;
    if (n >= N) return;

    const int words_per_row = (K + 15) >> 4;
    const int scale_stride = (K + 31) >> 5;
    const int row_base = n * words_per_row;
    const int scale_row = n * scale_stride;

    float acc = 0.0f;

    // Pipeline 4 uint32_t words at a time (4 * 16 = 64 elements of K)
    int w = 0;
    for (; w + 4 <= words_per_row; w += 4) {
        uint32_t b_reg[4];
        b_reg[0] = __ldg(&B_packed[row_base + w]);
        b_reg[1] = __ldg(&B_packed[row_base + w + 1]);
        b_reg[2] = __ldg(&B_packed[row_base + w + 2]);
        b_reg[3] = __ldg(&B_packed[row_base + w + 3]);

        #pragma unroll
        for (int c = 0; c < 4; c++) {
            uint32_t word = b_reg[c];
            int k_word_base = (w + c) * 16;
            float sc = (B_scales != nullptr)
                ? __half2float(__ldg(&B_scales[scale_row + (k_word_base >> 5)]))
                : 1.0f;

            #pragma unroll
            for (int i = 0; i < 16; i++) {
                int k_idx = k_word_base + i;
                if (k_idx < K) {
                    float t_val = decode_trit((word >> (2 * i)) & 0x3u);
                    acc += t_val * sc * __half2float(__ldg(&A[k_idx]));
                }
            }
        }
    }

    // Tail words (< 4 remaining)
    for (; w < words_per_row; w++) {
        uint32_t word = __ldg(&B_packed[row_base + w]);
        int k_word_base = w * 16;
        float sc = (B_scales != nullptr)
            ? __half2float(__ldg(&B_scales[scale_row + (k_word_base >> 5)]))
            : 1.0f;

        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int k_idx = k_word_base + i;
            if (k_idx < K) {
                float t_val = decode_trit((word >> (2 * i)) & 0x3u);
                acc += t_val * sc * __half2float(__ldg(&A[k_idx]));
            }
        }
    }

    C[n] = __float2half(acc);
}

// Decode 28B PTQ1_0 block (1.75 bpw = 128 ternary weights per block: [d: uint16 f16, trits: 26B base-243]).
__global__ void gemm_f5_ptq1_0_kernel(
    const half* __restrict__ A,
    const uint8_t* __restrict__ B_blocks,
    half* __restrict__ C,
    const int N, const int K
) {
    const int n = blockIdx.x * TILE_N + threadIdx.x;
    if (n >= N) return;

    const int blocks_per_row = (K + 127) >> 7;
    const size_t row_byte_base = (size_t)n * (size_t)blocks_per_row * 28u;
    float acc = 0.0f;

    for (int blk = 0; blk < blocks_per_row; ++blk) {
        const uint8_t* p = B_blocks + row_byte_base + (size_t)blk * 28u;
        uint16_t d_bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        half d_h;
        *reinterpret_cast<uint16_t*>(&d_h) = d_bits;
        float d = __half2float(d_h);

        int k_base = blk * 128;
        float blk_acc = 0.0f;
        #pragma unroll
        for (int b = 0; b < 26; ++b) {
            uint32_t rem = p[2 + b];
            #pragma unroll
            for (int t = 0; t < 5; ++t) {
                int k_idx = k_base + b * 5 + t;
                uint32_t q = rem % 3u;
                rem /= 3u;
                if (k_idx < k_base + 128 && k_idx < K) {
                    blk_acc += (float)((int)q - 1) * __half2float(__ldg(&A[k_idx]));
                }
            }
        }
        acc += d * blk_acc;
    }

    C[n] = __float2half(acc);
}

extern "C" {
    void launch_gemm_f5_subbit_pipelined(
        const void* A, const void* B_packed, const void* B_scales,
        void* C, int N, int K, cudaStream_t stream
    ) {
        if (N <= 0 || K <= 0) return;
        dim3 grid((N + TILE_N - 1) / TILE_N);
        dim3 block(TILE_N);
        gemm_f5_subbit_pipelined<<<grid, block, 0, stream>>>(
            (const half*)A, (const uint32_t*)B_packed, (const half*)B_scales, (half*)C, N, K
        );
    }

    // C-ABI alias matching Rust HAL CudaKernelLoader FnGemmF5Subbit (2.50 bpw 2-bit/trit + per-32 half scale)
    void launch_gemm_f5_subbit(
        const void* A, const void* B_packed, const void* B_scales,
        void* C, int N, int K, cudaStream_t stream
    ) {
        if (N <= 0 || K <= 0) return;
        dim3 grid((N + TILE_N - 1) / TILE_N);
        dim3 block(TILE_N);
        gemm_f5_subbit_pipelined<<<grid, block, 0, stream>>>(
            (const half*)A, (const uint32_t*)B_packed, (const half*)B_scales, (half*)C, N, K
        );
    }

    // True 1.75 bpw PTQ1_0 GEMV kernel (28B per 128 ternary weights)
    void launch_gemm_f5_ptq1_0(
        const void* A, const void* B_blocks,
        void* C, int N, int K, cudaStream_t stream
    ) {
        if (N <= 0 || K <= 0) return;
        dim3 grid((N + TILE_N - 1) / TILE_N);
        dim3 block(TILE_N);
        gemm_f5_ptq1_0_kernel<<<grid, block, 0, stream>>>(
            (const half*)A, (const uint8_t*)B_blocks, (half*)C, N, K
        );
    }
}
