// Naive Reference Baseline: F5 Sub-Bit Ternary GEMV (16.md Section 1.3)
// Single-thread-per-output FP32 oracle for verifying gemm_f5_subbit_pipelined.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void gemm_f5_subbit_ref_kernel(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B_packed,
    const half* __restrict__ B_scales,
    half* __restrict__ C,
    const int N, const int K
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const int words_per_row = (K + 15) >> 4;
    const int scale_stride = (K + 31) >> 5;
    float acc = 0.0f;

    for (int k = 0; k < K; ++k) {
        uint32_t word = B_packed[n * words_per_row + (k >> 4)];
        uint32_t code = (word >> ((k & 15) * 2)) & 0x3u;
        float t = (code == 1u) ? 1.0f : ((code == 2u) ? -1.0f : 0.0f);
        float sc = (B_scales != nullptr)
            ? __half2float(B_scales[n * scale_stride + (k >> 5)])
            : 1.0f;
        acc += __half2float(A[k]) * (t * sc);
    }
    C[n] = __float2half(acc);
}

extern "C" void launch_gemm_f5_subbit_ref(
    const void* A, const void* B_packed, const void* B_scales,
    void* C, int N, int K, cudaStream_t stream
) {
    if (N <= 0 || K <= 0) return;
    dim3 block(256);
    dim3 grid((N + 255) / 256);
    gemm_f5_subbit_ref_kernel<<<grid, block, 0, stream>>>(
        (const half*)A, (const uint32_t*)B_packed, (const half*)B_scales,
        (half*)C, N, K
    );
}
