// Naive Reference Baseline: Fused KIVI Attention + Q4 KV Write (16.md Section 1.3)
// Exact two-pass softmax + per-token Q4 quantization oracle.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__global__ void fused_kivi_quantize_ref_kernel(
    const half* __restrict__ K_fp16,
    const half* __restrict__ V_fp16,
    uint8_t* __restrict__ K_q4_out,
    uint8_t* __restrict__ V_q4_out,
    half* __restrict__ K_scales_out,
    half* __restrict__ V_scales_out,
    const int seq_len, const int head_dim
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= seq_len || head_dim <= 0) return;

    float k_min = 65504.0f, k_max = -65504.0f;
    float v_min = 65504.0f, v_max = -65504.0f;
    for (int d = 0; d < head_dim; ++d) {
        float kv = __half2float(K_fp16[t * head_dim + d]);
        float vv = __half2float(V_fp16[t * head_dim + d]);
        if (kv < k_min) k_min = kv;
        if (kv > k_max) k_max = kv;
        if (vv < v_min) v_min = vv;
        if (vv > v_max) v_max = vv;
    }
    float k_scale = (k_max - k_min) / 15.0f;
    float v_scale = (v_max - v_min) / 15.0f;
    K_scales_out[t] = __float2half(k_scale);
    V_scales_out[t] = __float2half(v_scale);

    int half_dim = head_dim >> 1;
    for (int p = 0; p < half_dim; ++p) {
        int d0 = p * 2, d1 = d0 + 1;
        int kq0 = (k_scale > 1e-7f) ? __float2int_rn((__half2float(K_fp16[t * head_dim + d0]) - k_min) / k_scale) : 0;
        int kq1 = (k_scale > 1e-7f) ? __float2int_rn((__half2float(K_fp16[t * head_dim + d1]) - k_min) / k_scale) : 0;
        kq0 = kq0 < 0 ? 0 : (kq0 > 15 ? 15 : kq0);
        kq1 = kq1 < 0 ? 0 : (kq1 > 15 ? 15 : kq1);
        K_q4_out[t * half_dim + p] = (uint8_t)((kq1 << 4) | (kq0 & 0x0F));

        int vq0 = (v_scale > 1e-7f) ? __float2int_rn((__half2float(V_fp16[t * head_dim + d0]) - v_min) / v_scale) : 0;
        int vq1 = (v_scale > 1e-7f) ? __float2int_rn((__half2float(V_fp16[t * head_dim + d1]) - v_min) / v_scale) : 0;
        vq0 = vq0 < 0 ? 0 : (vq0 > 15 ? 15 : vq0);
        vq1 = vq1 < 0 ? 0 : (vq1 > 15 ? 15 : vq1);
        V_q4_out[t * half_dim + p] = (uint8_t)((vq1 << 4) | (vq0 & 0x0F));
    }
}

__global__ void fused_kivi_attn_ref_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K_fp16,
    const half* __restrict__ V_fp16,
    half* __restrict__ O,
    const int seq_len, const int head_dim, const float sm_scale
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;

    float m_prev = -1e20f;
    float l_prev = 0.0f;
    float acc_o = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        float dot = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            dot += __half2float(Q[i]) * __half2float(K_fp16[t * head_dim + i]);
        }
        float score = dot * sm_scale;
        float m_curr = fmaxf(m_prev, score);
        float alpha = (l_prev > 0.0f) ? expf(m_prev - m_curr) : 0.0f;
        float p_val = expf(score - m_curr);
        l_prev = l_prev * alpha + p_val;
        acc_o = acc_o * alpha + p_val * __half2float(V_fp16[t * head_dim + d]);
        m_prev = m_curr;
    }

    O[d] = (l_prev > 0.0f) ? __float2half(acc_o / l_prev) : __float2half(0.0f);
}

extern "C" void launch_fused_kivi_attention_ref(
    const void* Q, const void* K_fp16, const void* V_fp16,
    void* K_q4_out, void* V_q4_out, void* K_scales_out,
    void* V_scales_out, void* O, int seq_len, int head_dim,
    float sm_scale, cudaStream_t stream
) {
    if (seq_len <= 0 || head_dim <= 0) return;
    fused_kivi_quantize_ref_kernel<<<(seq_len + 255) / 256, 256, 0, stream>>>(
        (const half*)K_fp16, (const half*)V_fp16,
        (uint8_t*)K_q4_out, (uint8_t*)V_q4_out,
        (half*)K_scales_out, (half*)V_scales_out,
        seq_len, head_dim
    );
    fused_kivi_attn_ref_kernel<<<(head_dim + 255) / 256, 256, 0, stream>>>(
        (const half*)Q, (const half*)K_fp16, (const half*)V_fp16,
        (half*)O, seq_len, head_dim, sm_scale
    );
}
