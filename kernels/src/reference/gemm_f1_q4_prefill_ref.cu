// Naive Reference Baseline: F1 Q4 Prefill GEMM (16.md Section 1.3)
// Single-thread-per-output FP32 oracle for verifying gemm_f1_q4_prefill_v3.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void gemm_f1_q4_prefill_ref_kernel(
    const half* __restrict__ A,
    const uint8_t* __restrict__ B_packed,
    const half* __restrict__ B_scales,
    const half* __restrict__ B_mins,
    half* __restrict__ C,
    const int M, const int N, const int K
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;

    const int packed_stride = (K + 1) >> 1;
    const int scale_stride = (K + 31) >> 5;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a_val = __half2float(A[m * K + k]);
        uint8_t byte_val = B_packed[n * packed_stride + (k >> 1)];
        int q = (k & 1) ? ((byte_val >> 4) & 0x0F) : (byte_val & 0x0F);
        int si = n * scale_stride + (k >> 5);
        float sc = __half2float(B_scales[si]);
        float mn = (B_mins != nullptr) ? __half2float(B_mins[si]) : 0.0f;
        float w = (float)q * sc + mn;
        acc += a_val * w;
    }
    C[m * N + n] = __float2half(acc);
}

extern "C" void launch_gemm_f1_q4_prefill_ref(
    const void* A, const void* B_packed, const void* B_scales,
    const void* B_mins, void* C, int M, int N, int K, cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    gemm_f1_q4_prefill_ref_kernel<<<grid, block, 0, stream>>>(
        (const half*)A, (const uint8_t*)B_packed,
        (const half*)B_scales, (const half*)B_mins,
        (half*)C, M, N, K
    );
}
