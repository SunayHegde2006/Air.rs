// Air.rs KIVI Scale Precompute & Optimized Fused Attention v2 (8.md Section 2.2)
// Precomputes min/max scales in a separate lightweight pass overlapped with attention computation,
// and computes exact online-softmax attention + Q4 K/V writeback.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#define HALF_MAX __float2half(65504.0f)
#define HALF_MIN __float2half(-65504.0f)
#define KIVI_V2_WARPS 8
#define KIVI_V2_MAX_HD 256

__device__ __forceinline__ uint8_t quantize_q4_precomp(float val, float min_v, float scale) {
    if (scale <= 1e-6f) return 0;
    int q = __float2int_rn((val - min_v) / scale);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    return (uint8_t)q;
}

extern "C" __global__ void kivi_precompute_scales(
    const half* __restrict__ K_fp16,   // [seq_len, head_dim]
    const half* __restrict__ V_fp16,
    half* __restrict__ K_scales,       // [seq_len] output
    half* __restrict__ V_scales,
    half* __restrict__ K_mins,
    half* __restrict__ V_mins,
    int seq_len, int head_dim
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= seq_len || head_dim <= 0) return;

    half k_min = HALF_MAX, k_max = HALF_MIN;
    half v_min = HALF_MAX, v_max = HALF_MIN;

    #pragma unroll 8
    for (int d = 0; d < head_dim; d++) {
        half kv = K_fp16[t * head_dim + d];
        half vv = V_fp16[t * head_dim + d];
        k_min = __hmin(k_min, kv);
        k_max = __hmax(k_max, kv);
        v_min = __hmin(v_min, vv);
        v_max = __hmax(v_max, vv);
    }

    // Scale = (max - min) / 15.0f for 4-bit quantization
    K_scales[t] = __hdiv(__hsub(k_max, k_min), __float2half(15.0f));
    K_mins[t] = k_min;
    V_scales[t] = __hdiv(__hsub(v_max, v_min), __float2half(15.0f));
    V_mins[t] = v_min;
}

extern "C" __global__ void fused_attn_kivi_write_v2(
    const half* __restrict__ Q,
    const half* __restrict__ K_fp16,
    const half* __restrict__ V_fp16,
    const half* __restrict__ K_scales,  // PRECOMPUTED
    const half* __restrict__ K_mins,    // PRECOMPUTED
    const half* __restrict__ V_scales,  // PRECOMPUTED
    const half* __restrict__ V_mins,    // PRECOMPUTED
    uint8_t* __restrict__ K_q4_out,
    uint8_t* __restrict__ V_q4_out,
    half* __restrict__ O,
    int seq_len, int head_dim
) {
    __shared__ float s_m[KIVI_V2_WARPS];
    __shared__ float s_l[KIVI_V2_WARPS];
    __shared__ float s_o[KIVI_V2_WARPS][KIVI_V2_MAX_HD];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp >= KIVI_V2_WARPS) return;

    const int eff_hd = (head_dim < KIVI_V2_MAX_HD) ? head_dim : KIVI_V2_MAX_HD;
    const int half_dim = head_dim >> 1;
    const float sm_scale = (head_dim > 0) ? rsqrtf((float)head_dim) : 1.0f;

    for (int d = lane; d < eff_hd; d += 32) {
        s_o[warp][d] = 0.0f;
    }

    float m_warp = -1e20f;
    float l_warp = 0.0f;

    for (int t = warp; t < seq_len; t += KIVI_V2_WARPS) {
        float ks = __half2float(__ldg(&K_scales[t]));
        float km = __half2float(__ldg(&K_mins[t]));
        float vs = __half2float(__ldg(&V_scales[t]));
        float vm = __half2float(__ldg(&V_mins[t]));

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot += __half2float(__ldg(&Q[d])) * __half2float(__ldg(&K_fp16[t * head_dim + d]));
        }

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, mask);
        }

        float score = dot * sm_scale;
        float m_curr = fmaxf(m_warp, score);
        float alpha = (l_warp > 0.0f) ? expf(m_warp - m_curr) : 0.0f;
        float p_val = expf(score - m_curr);
        l_warp = l_warp * alpha + p_val;
        m_warp = m_curr;

        for (int d = lane; d < eff_hd; d += 32) {
            float vv = __half2float(__ldg(&V_fp16[t * head_dim + d]));
            s_o[warp][d] = s_o[warp][d] * alpha + p_val * vv;
        }

        // Quantize K and V using PRECOMPUTED scales
        for (int p = lane; p < half_dim; p += 32) {
            int d0 = p * 2;
            int d1 = d0 + 1;
            uint8_t kq0 = quantize_q4_precomp(__half2float(__ldg(&K_fp16[t * head_dim + d0])), km, ks);
            uint8_t kq1 = quantize_q4_precomp(__half2float(__ldg(&K_fp16[t * head_dim + d1])), km, ks);
            K_q4_out[t * half_dim + p] = (kq1 << 4) | (kq0 & 0x0F);

            uint8_t vq0 = quantize_q4_precomp(__half2float(__ldg(&V_fp16[t * head_dim + d0])), vm, vs);
            uint8_t vq1 = quantize_q4_precomp(__half2float(__ldg(&V_fp16[t * head_dim + d1])), vm, vs);
            V_q4_out[t * half_dim + p] = (vq1 << 4) | (vq0 & 0x0F);
        }
    }

    if (lane == 0) {
        s_m[warp] = m_warp;
        s_l[warp] = l_warp;
    }
    __syncthreads();

    float m_global = -1e20f;
    #pragma unroll
    for (int w = 0; w < KIVI_V2_WARPS; w++) {
        if (s_l[w] > 0.0f) m_global = fmaxf(m_global, s_m[w]);
    }

    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < KIVI_V2_WARPS; w++) {
        if (s_l[w] > 0.0f) l_global += s_l[w] * expf(s_m[w] - m_global);
    }

    for (int d = tid; d < eff_hd; d += KIVI_V2_WARPS * 32) {
        float o_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < KIVI_V2_WARPS; w++) {
            if (s_l[w] > 0.0f) o_sum += s_o[w][d] * expf(s_m[w] - m_global);
        }
        O[d] = (l_global > 0.0f) ? __float2half(o_sum / l_global) : __float2half(0.0f);
    }
}

extern "C" void launch_kivi_precompute_and_write(
    const void* Q, const void* K_fp16, const void* V_fp16,
    void* K_scales, void* V_scales, void* K_mins, void* V_mins,
    void* K_q4_out, void* V_q4_out, void* O,
    int seq_len, int head_dim, cudaStream_t stream
) {
    if (seq_len <= 0 || head_dim <= 0) return;
    dim3 pre_grid((seq_len + 255) / 256);
    kivi_precompute_scales<<<pre_grid, 256, 0, stream>>>(
        (const half*)K_fp16, (const half*)V_fp16,
        (half*)K_scales, (half*)V_scales, (half*)K_mins, (half*)V_mins,
        seq_len, head_dim
    );
    fused_attn_kivi_write_v2<<<1, KIVI_V2_WARPS * 32, 0, stream>>>(
        (const half*)Q, (const half*)K_fp16, (const half*)V_fp16,
        (const half*)K_scales, (const half*)K_mins,
        (const half*)V_scales, (const half*)V_mins,
        (uint8_t*)K_q4_out, (uint8_t*)V_q4_out, (half*)O,
        seq_len, head_dim
    );
}
