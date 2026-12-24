// Air.rs Sliding Window Attention (SWA) FlashDecode CUDA Kernel (16.md Section 4.7)
// Target: NVIDIA RTX 3060 12GB (sm_86) / portable compute_80 PTX
// Features:
//   - Block-skipping outside sliding window: kv_start = max(0, query_pos - window + 1)
//   - Optional logit softcapping: score = softcap * tanhf(score / softcap) before online softmax max
//   - GQA support via num_kv_heads and full head_dim warp + cross-warp dot-product reduction

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#define SWA_KV_BLOCK 16
#define SWA_THREADS 256
#define SWA_WARPS (SWA_THREADS / 32)
#define SWA_MAX_D_PER_THREAD 4  // Supports head_dim up to 1024

__global__ void swa_flash_decode_kernel(
    const half* __restrict__ Q,       // [batch_size, num_heads, head_dim]
    const half* __restrict__ K_cache, // [batch_size, num_kv_heads, seq_len, head_dim]
    const half* __restrict__ V_cache, // [batch_size, num_kv_heads, seq_len, head_dim]
    half* __restrict__ O,             // [batch_size, num_heads, head_dim]
    const float sm_scale,
    const float softcap,
    const int num_heads,
    const int num_kv_heads,
    const int seq_len,
    const int head_dim,
    const int query_pos,
    const int window
) {
    const int bh = blockIdx.x;
    const int b = bh / num_heads;
    const int h = bh % num_heads;
    const int gqa_ratio = (num_kv_heads > 0) ? (num_heads / num_kv_heads) : 1;
    const int kv_h = h / (gqa_ratio > 0 ? gqa_ratio : 1);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    if (head_dim <= 0 || seq_len <= 0) return;

    __shared__ float s_warp[SWA_WARPS];

    const half* q_ptr = Q + ((size_t)b * (size_t)num_heads + h) * (size_t)head_dim;
    const size_t kv_base = ((size_t)b * (size_t)num_kv_heads + kv_h) * (size_t)seq_len * (size_t)head_dim;
    const half* k_ptr = K_cache + kv_base;
    const half* v_ptr = V_cache + kv_base;
    half* o_ptr = O + ((size_t)b * (size_t)num_heads + h) * (size_t)head_dim;

    // Sliding window block-skipping bounds
    int kv_end = (query_pos < seq_len) ? query_pos : (seq_len - 1);
    int kv_start = (window > 0 && window <= query_pos) ? (query_pos - window + 1) : 0;
    if (kv_start < 0) kv_start = 0;

    int first_block = kv_start / SWA_KV_BLOCK;
    int last_block  = (kv_end >= kv_start) ? (kv_end / SWA_KV_BLOCK) : (first_block - 1);

    float q_reg[SWA_MAX_D_PER_THREAD];
    float acc_o[SWA_MAX_D_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < SWA_MAX_D_PER_THREAD; i++) {
        int d = tid + i * SWA_THREADS;
        q_reg[i] = (d < head_dim) ? __half2float(__ldg(&q_ptr[d])) : 0.0f;
        acc_o[i] = 0.0f;
    }

    float m_prev = -1e20f;
    float l_prev = 0.0f;

    // Skip all KV blocks outside [first_block, last_block]
    for (int blk = first_block; blk <= last_block; ++blk) {
        int t_begin = blk * SWA_KV_BLOCK;
        int t_limit = t_begin + SWA_KV_BLOCK;
        if (t_begin < kv_start) t_begin = kv_start;
        if (t_limit > kv_end + 1) t_limit = kv_end + 1;

        for (int t = t_begin; t < t_limit; ++t) {
            float partial_dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < SWA_MAX_D_PER_THREAD; i++) {
                int d = tid + i * SWA_THREADS;
                if (d < head_dim) {
                    partial_dot += q_reg[i] * __half2float(__ldg(&k_ptr[(size_t)t * (size_t)head_dim + d]));
                }
            }
            for (int d = tid + SWA_MAX_D_PER_THREAD * SWA_THREADS; d < head_dim; d += SWA_THREADS) {
                partial_dot += __half2float(__ldg(&q_ptr[d])) *
                               __half2float(__ldg(&k_ptr[(size_t)t * (size_t)head_dim + d]));
            }

            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                partial_dot += __shfl_xor_sync(0xffffffff, partial_dot, mask);
            }
            if (lane_id == 0) s_warp[warp_id] = partial_dot;
            __syncthreads();

            float full_dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < SWA_WARPS; w++) full_dot += s_warp[w];
            __syncthreads();

            float score = full_dot * sm_scale;
            if (softcap > 0.0f) {
                score = softcap * tanhf(score / softcap);
            }

            float m_curr = fmaxf(m_prev, score);
            float alpha = (l_prev > 0.0f) ? expf(m_prev - m_curr) : 0.0f;
            float p_val = expf(score - m_curr);
            l_prev = l_prev * alpha + p_val;
            m_prev = m_curr;

            #pragma unroll
            for (int i = 0; i < SWA_MAX_D_PER_THREAD; i++) {
                int d = tid + i * SWA_THREADS;
                if (d < head_dim) {
                    float v_val = __half2float(__ldg(&v_ptr[(size_t)t * (size_t)head_dim + d]));
                    acc_o[i] = acc_o[i] * alpha + p_val * v_val;
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < SWA_MAX_D_PER_THREAD; i++) {
        int d = tid + i * SWA_THREADS;
        if (d < head_dim) {
            o_ptr[d] = (l_prev > 0.0f) ? __float2half(acc_o[i] / l_prev) : __float2half(0.0f);
        }
    }
}

extern "C" void launch_swa_flash_decode(
    const void* Q, const void* K_cache, const void* V_cache, void* O,
    float sm_scale, float softcap,
    int batch_size, int num_heads, int num_kv_heads,
    int seq_len, int head_dim, int query_pos, int window,
    cudaStream_t stream
) {
    int total_heads = batch_size * num_heads;
    if (total_heads <= 0 || head_dim <= 0) return;
    swa_flash_decode_kernel<<<total_heads, SWA_THREADS, 0, stream>>>(
        (const half*)Q, (const half*)K_cache, (const half*)V_cache, (half*)O,
        sm_scale, softcap, num_heads, num_kv_heads, seq_len, head_dim, query_pos, window
    );
}
