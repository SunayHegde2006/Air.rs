// Naive Reference Baseline: F2 IQ Codebook GEMV (16.md Section 1.3)
// Single-thread-per-output FP32 oracle for verifying gemm_f2_iq_fixed.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void gemm_f2_iq_ref_kernel(
    const half* __restrict__ A,
    const uint8_t* __restrict__ B_indices,
    const half* __restrict__ B_scales,
    const half* __restrict__ B_mins,
    half* __restrict__ C,
    const int N, const int K,
    const half* __restrict__ codebook,
    const int codebook_size
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const int scale_stride = (K + 31) >> 5;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        uint8_t idx = B_indices[n * K + k];
        float cb = (idx < codebook_size) ? __half2float(codebook[idx]) : 0.0f;
        int si = n * scale_stride + (k >> 5);
        float sc = __half2float(B_scales[si]);
        float mn = (B_mins != nullptr) ? __half2float(B_mins[si]) : 0.0f;
        float w = cb * sc + mn;
        acc += __half2float(A[k]) * w;
    }
    C[n] = __float2half(acc);
}

extern "C" void launch_gemm_f2_iq_ref(
    const void* A, const void* B_indices, const void* B_scales,
    const void* B_mins, void* C, int N, int K,
    const void* codebook, int codebook_size, cudaStream_t stream
) {
    if (N <= 0 || K <= 0) return;
    dim3 block(256);
    dim3 grid((N + 255) / 256);
    gemm_f2_iq_ref_kernel<<<grid, block, 0, stream>>>(
        (const half*)A, (const uint8_t*)B_indices,
        (const half*)B_scales, (const half*)B_mins,
        (half*)C, N, K, (const half*)codebook, codebook_size
    );
}
