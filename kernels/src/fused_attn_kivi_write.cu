// Air.rs Fused Quantize-Attention-KV Write CUDA Kernel (INVENTION #7)
// Target: RTX 3060 sm_86, reduces KV cache memory transactions from 3 to 2.
// Computes exact online-softmax attention over [seq_len, head_dim] while quantizing K/V to Q4 in registers.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#define KIVI_WARPS 8
#define KIVI_BLOCK_SIZE (KIVI_WARPS * 32)

__device__ __forceinline__ uint8_t quantize_q4_val(float val, float min_v, float inv_scale) {
    int q = (inv_scale > 0.0f) ? __float2int_rn((val - min_v) * inv_scale) : 0;
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    return (uint8_t)q;
}

__global__ void fused_attn_kivi_write(
    const half* __restrict__ Q,            // [1, head_dim]
    const half* __restrict__ K_fp16,       // [seq_len, head_dim]
    const half* __restrict__ V_fp16,       // [seq_len, head_dim]
    uint8_t* __restrict__ K_q4_out,        // [seq_len, head_dim / 2]
    uint8_t* __restrict__ V_q4_out,        // [seq_len, head_dim / 2]
    half* __restrict__ K_scales_out,       // [seq_len]
    half* __restrict__ V_scales_out,       // [seq_len]
    half* __restrict__ O,                  // [head_dim]
    const int seq_len, const int head_dim,
    const float sm_scale
) {
    extern __shared__ float smem[];
    float* s_m = smem;                               // [KIVI_WARPS]
    float* s_l = smem + KIVI_WARPS;                  // [KIVI_WARPS]
    float* s_o = smem + 2 * KIVI_WARPS;              // [KIVI_WARPS * head_dim]

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int d = lane; d < head_dim; d += 32) {
        s_o[warp * head_dim + d] = 0.0f;
    }

    float m_warp = -1e20f;
    float l_warp = 0.0f;
    const int half_dim = head_dim >> 1;

    for (int t = warp; t < seq_len; t += KIVI_WARPS) {
        // Phase 1: Coalesced dot product Q . K[t] and min/max reduction for K[t] and V[t]
        float dot = 0.0f;
        float k_min = 65504.0f, k_max = -65504.0f;
        float v_min = 65504.0f, v_max = -65504.0f;

        for (int d = lane; d < head_dim; d += 32) {
            float q_v = __half2float(__ldg(&Q[d]));
            float k_v = __half2float(__ldg(&K_fp16[t * head_dim + d]));
            float v_v = __half2float(__ldg(&V_fp16[t * head_dim + d]));
            dot += q_v * k_v;
            k_min = fminf(k_min, k_v);
            k_max = fmaxf(k_max, k_v);
            v_min = fminf(v_min, v_v);
            v_max = fmaxf(v_max, v_v);
        }

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot   += __shfl_xor_sync(0xffffffff, dot, mask);
            k_min  = fminf(k_min, __shfl_xor_sync(0xffffffff, k_min, mask));
            k_max  = fmaxf(k_max, __shfl_xor_sync(0xffffffff, k_max, mask));
            v_min  = fminf(v_min, __shfl_xor_sync(0xffffffff, v_min, mask));
            v_max  = fmaxf(v_max, __shfl_xor_sync(0xffffffff, v_max, mask));
        }

        float k_scale = (k_max - k_min) / 15.0f;
        float v_scale = (v_max - v_min) / 15.0f;
        float k_inv_s = (k_scale > 1e-7f) ? (1.0f / k_scale) : 0.0f;
        float v_inv_s = (v_scale > 1e-7f) ? (1.0f / v_scale) : 0.0f;

        if (lane == 0) {
            K_scales_out[t] = __float2half(k_scale);
            V_scales_out[t] = __float2half(v_scale);
        }

        // Phase 2 & 3: Quantize K[t] and V[t] to Q4 in packed nibble pairs
        for (int p = lane; p < half_dim; p += 32) {
            int d0 = p * 2;
            int d1 = d0 + 1;

            uint8_t kq0 = quantize_q4_val(__half2float(__ldg(&K_fp16[t * head_dim + d0])), k_min, k_inv_s);
            uint8_t kq1 = quantize_q4_val(__half2float(__ldg(&K_fp16[t * head_dim + d1])), k_min, k_inv_s);
            K_q4_out[t * half_dim + p] = (kq1 << 4) | (kq0 & 0x0F);

            uint8_t vq0 = quantize_q4_val(__half2float(__ldg(&V_fp16[t * head_dim + d0])), v_min, v_inv_s);
            uint8_t vq1 = quantize_q4_val(__half2float(__ldg(&V_fp16[t * head_dim + d1])), v_min, v_inv_s);
            V_q4_out[t * half_dim + p] = (vq1 << 4) | (vq0 & 0x0F);
        }

        // Online softmax update for this warp
        float score = dot * sm_scale;
        float m_curr = fmaxf(m_warp, score);
        float alpha = (l_warp > 0.0f) ? expf(m_warp - m_curr) : 0.0f;
        float p_val = expf(score - m_curr);
        l_warp = l_warp * alpha + p_val;
        m_warp = m_curr;

        for (int d = lane; d < head_dim; d += 32) {
            float v_v = __half2float(__ldg(&V_fp16[t * head_dim + d]));
            s_o[warp * head_dim + d] = s_o[warp * head_dim + d] * alpha + p_val * v_v;
        }
    }

    if (lane == 0) {
        s_m[warp] = m_warp;
        s_l[warp] = l_warp;
    }
    __syncthreads();

    // Cross-warp online softmax merge across all threads
    float m_global = -1e20f;
    #pragma unroll
    for (int w = 0; w < KIVI_WARPS; w++) {
        if (s_l[w] > 0.0f) {
            m_global = fmaxf(m_global, s_m[w]);
        }
    }

    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < KIVI_WARPS; w++) {
        if (s_l[w] > 0.0f) {
            l_global += s_l[w] * expf(s_m[w] - m_global);
        }
    }

    for (int d = tid; d < head_dim; d += KIVI_BLOCK_SIZE) {
        float o_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < KIVI_WARPS; w++) {
            if (s_l[w] > 0.0f) {
                o_sum += s_o[w * head_dim + d] * expf(s_m[w] - m_global);
            }
        }
        O[d] = (l_global > 0.0f) ? __float2half(o_sum / l_global) : __float2half(0.0f);
    }
}

extern "C" {
    void launch_fused_attn_kivi_write(
        const void* Q, const void* K_fp16, const void* V_fp16,
        void* K_q4_out, void* V_q4_out, void* K_scales_out,
        void* V_scales_out, void* O, int seq_len, int head_dim,
        float sm_scale, cudaStream_t stream
    ) {
        if (head_dim <= 0) return;
        size_t smem_bytes = (size_t)(2 * KIVI_WARPS + KIVI_WARPS * head_dim) * sizeof(float);
        fused_attn_kivi_write<<<1, KIVI_BLOCK_SIZE, smem_bytes, stream>>>(
            (const half*)Q, (const half*)K_fp16, (const half*)V_fp16,
            (uint8_t*)K_q4_out, (uint8_t*)V_q4_out, (half*)K_scales_out,
            (half*)V_scales_out, (half*)O, seq_len, head_dim, sm_scale
        );
    }
}
