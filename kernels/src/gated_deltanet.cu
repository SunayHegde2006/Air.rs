// Air.rs Gated DeltaNet CUDA Kernels (16.md Section 4.6)
// Target: NVIDIA RTX 3060 12GB (sm_86) / portable compute_80 PTX
// Implements:
//   1. Zero-centered QK-norm + partial RoPE: x * rms * (1.0 + w)
//   2. Single-step decode recurrence (FP16 state in global, FP32 accumulation):
//      alpha_t = exp(-softplus(A_log) * dt_t), beta_t = sigmoid(b_t)
//      u_t = beta_t * (v_t - S_{t-1}^T k_t)
//      S_t = alpha_t * S_{t-1} + k_t u_t^T
//      o_t = S_t^T q_t * (gate ? sigmoid(gate) : 1.0)
//   3. Chunked sequence state update (processes seq_len tokens in shared-memory state tiles).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#define GDN_TILE_DV 32
#define GDN_MAX_DK 256

__device__ __forceinline__ float gdn_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void gated_deltanet_qk_norm_rope_kernel(
    half* __restrict__ qk,             // [batch_heads, head_dim]
    const half* __restrict__ norm_w,   // [head_dim] (zero-centered: scale = 1 + w)
    const float* __restrict__ cos_tab, // [rope_dim / 2] (nullable)
    const float* __restrict__ sin_tab, // [rope_dim / 2] (nullable)
    const int head_dim,
    const int rope_dim,
    const float eps
) {
    const int bh = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ float s_warp[8];
    half* vec = qk + (size_t)bh * (size_t)head_dim;

    float sq_sum = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float x = __half2float(vec[d]);
        sq_sum += x * x;
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq_sum += __shfl_xor_sync(0xffffffff, sq_sum, mask);
    }
    if (lane_id == 0 && warp_id < 8) {
        s_warp[warp_id] = sq_sum;
    }
    __syncthreads();

    float total_sq = 0.0f;
    int nwarps = (blockDim.x + 31) >> 5;
    for (int w = 0; w < nwarps && w < 8; w++) total_sq += s_warp[w];
    float inv_rms = rsqrtf(total_sq / (float)(head_dim > 0 ? head_dim : 1) + eps);

    // Zero-centered RMS norm: x * inv_rms * (1.0 + w)
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float x = __half2float(vec[d]);
        float w = (norm_w != nullptr) ? __half2float(__ldg(&norm_w[d])) : 0.0f;
        vec[d] = __float2half(x * inv_rms * (1.0f + w));
    }
    __syncthreads();

    // Partial RoPE on [0, rope_dim)
    if (cos_tab != nullptr && sin_tab != nullptr && rope_dim > 0) {
        int half_rope = rope_dim >> 1;
        for (int p = tid; p < half_rope; p += blockDim.x) {
            float x0 = __half2float(vec[p]);
            float x1 = __half2float(vec[p + half_rope]);
            float c = __ldg(&cos_tab[p]);
            float s = __ldg(&sin_tab[p]);
            vec[p]             = __float2half(x0 * c - x1 * s);
            vec[p + half_rope] = __float2half(x0 * s + x1 * c);
        }
    }
}

__global__ void gated_deltanet_step_kernel(
    const half* __restrict__ q,      // [num_heads, d_k]
    const half* __restrict__ k,      // [num_heads, d_k]
    const half* __restrict__ v,      // [num_heads, d_v]
    const float* __restrict__ a_log, // [num_heads]
    const float* __restrict__ dt,    // [num_heads]
    const float* __restrict__ b,     // [num_heads]
    const half* __restrict__ gate,   // [num_heads, d_v] optional output gate (nullable)
    half* __restrict__ state,        // [num_heads, d_k, d_v] FP16 persistent state
    half* __restrict__ out,          // [num_heads, d_v]
    const int num_heads,
    const int d_k,
    const int d_v
) {
    const int h = blockIdx.x;
    const int j = blockIdx.y * GDN_TILE_DV + threadIdx.x;
    const int tx = threadIdx.x;

    if (h >= num_heads || d_k <= 0 || d_k > GDN_MAX_DK) return;

    __shared__ float s_q[GDN_MAX_DK];
    __shared__ float s_k[GDN_MAX_DK];

    const half* q_h = q + (size_t)h * (size_t)d_k;
    const half* k_h = k + (size_t)h * (size_t)d_k;
    for (int i = tx; i < d_k; i += GDN_TILE_DV) {
        s_q[i] = __half2float(__ldg(&q_h[i]));
        s_k[i] = __half2float(__ldg(&k_h[i]));
    }
    __syncthreads();

    if (j >= d_v) return;

    const float decay_rate = gdn_softplus(__ldg(&a_log[h])) * __ldg(&dt[h]);
    const float alpha_t = expf(-decay_rate);
    const float beta_t = gdn_sigmoid(__ldg(&b[h]));

    half* state_h = state + (size_t)h * (size_t)d_k * (size_t)d_v;

    // 1. Compute S_{t-1}^T k_t for column j
    float sk = 0.0f;
    for (int i = 0; i < d_k; ++i) {
        sk += __half2float(state_h[(size_t)i * (size_t)d_v + j]) * s_k[i];
    }

    // 2. Delta rule: u_j = beta_t * (v_j - S_{t-1}^T k_t)
    float v_j = __half2float(__ldg(&v[(size_t)h * (size_t)d_v + j]));
    float u_j = beta_t * (v_j - sk);

    // 3. State update and output query in a single fused pass
    float o_j = 0.0f;
    for (int i = 0; i < d_k; ++i) {
        size_t idx = (size_t)i * (size_t)d_v + j;
        float s_new = alpha_t * __half2float(state_h[idx]) + s_k[i] * u_j;
        state_h[idx] = __float2half(s_new);
        o_j += s_new * s_q[i];
    }

    if (gate != nullptr) {
        float g_val = __half2float(__ldg(&gate[(size_t)h * (size_t)d_v + j]));
        o_j *= gdn_sigmoid(g_val);
    }
    out[(size_t)h * (size_t)d_v + j] = __float2half(o_j);
}

__global__ void gated_deltanet_chunk_kernel(
    const half* __restrict__ q,      // [seq_len, num_heads, d_k]
    const half* __restrict__ k,      // [seq_len, num_heads, d_k]
    const half* __restrict__ v,      // [seq_len, num_heads, d_v]
    const float* __restrict__ a_log, // [num_heads]
    const float* __restrict__ dt,    // [seq_len, num_heads]
    const float* __restrict__ b,     // [seq_len, num_heads]
    const half* __restrict__ gate,   // [seq_len, num_heads, d_v] optional (nullable)
    half* __restrict__ state,        // [num_heads, d_k, d_v] FP16 persistent state
    half* __restrict__ out,          // [seq_len, num_heads, d_v]
    const int seq_len,
    const int num_heads,
    const int d_k,
    const int d_v
) {
    const int h = blockIdx.x;
    const int tx = threadIdx.x;
    const int j = blockIdx.y * GDN_TILE_DV + tx;

    if (h >= num_heads || d_k <= 0 || d_k > 128) return;

    __shared__ float s_state[128][GDN_TILE_DV + 1];
    __shared__ float s_q[128];
    __shared__ float s_k[128];

    half* state_h = state + (size_t)h * (size_t)d_k * (size_t)d_v;
    const float a_sp = gdn_softplus(__ldg(&a_log[h]));

    // Load initial persistent FP16 state into shared-memory tile
    if (j < d_v) {
        for (int i = 0; i < d_k; ++i) {
            s_state[i][tx] = __half2float(state_h[(size_t)i * (size_t)d_v + j]);
        }
    }
    __syncthreads();

    for (int t = 0; t < seq_len; ++t) {
        const size_t qk_off = ((size_t)t * (size_t)num_heads + h) * (size_t)d_k;
        const size_t v_off  = ((size_t)t * (size_t)num_heads + h) * (size_t)d_v;
        const size_t hg_off = (size_t)t * (size_t)num_heads + h;

        for (int i = tx; i < d_k; i += GDN_TILE_DV) {
            s_q[i] = __half2float(__ldg(&q[qk_off + i]));
            s_k[i] = __half2float(__ldg(&k[qk_off + i]));
        }
        __syncthreads();

        if (j < d_v) {
            float alpha_t = expf(-a_sp * __ldg(&dt[hg_off]));
            float beta_t = gdn_sigmoid(__ldg(&b[hg_off]));

            float sk = 0.0f;
            for (int i = 0; i < d_k; ++i) {
                sk += s_state[i][tx] * s_k[i];
            }

            float v_j = __half2float(__ldg(&v[v_off + j]));
            float u_j = beta_t * (v_j - sk);

            float o_j = 0.0f;
            for (int i = 0; i < d_k; ++i) {
                float s_new = alpha_t * s_state[i][tx] + s_k[i] * u_j;
                s_state[i][tx] = s_new;
                o_j += s_new * s_q[i];
            }

            if (gate != nullptr) {
                float g_val = __half2float(__ldg(&gate[v_off + j]));
                o_j *= gdn_sigmoid(g_val);
            }
            out[v_off + j] = __float2half(o_j);
        }
        __syncthreads();
    }

    // Write back final FP16 state
    if (j < d_v) {
        for (int i = 0; i < d_k; ++i) {
            state_h[(size_t)i * (size_t)d_v + j] = __float2half(s_state[i][tx]);
        }
    }
}

extern "C" {
    void launch_gated_deltanet_qk_norm_rope(
        void* qk, const void* norm_w, const float* cos_tab, const float* sin_tab,
        int batch_heads, int head_dim, int rope_dim, float eps, cudaStream_t stream
    ) {
        if (batch_heads <= 0 || head_dim <= 0) return;
        int block_sz = (head_dim < 256) ? ((head_dim + 31) & ~31) : 256;
        if (block_sz < 32) block_sz = 32;
        gated_deltanet_qk_norm_rope_kernel<<<batch_heads, block_sz, 0, stream>>>(
            (half*)qk, (const half*)norm_w, cos_tab, sin_tab, head_dim, rope_dim, eps
        );
    }

    void launch_gated_deltanet_step(
        const void* q, const void* k, const void* v,
        const float* a_log, const float* dt, const float* b,
        const void* gate, void* state, void* out,
        int num_heads, int d_k, int d_v, cudaStream_t stream
    ) {
        if (num_heads <= 0 || d_k <= 0 || d_v <= 0) return;
        dim3 grid(num_heads, (d_v + GDN_TILE_DV - 1) / GDN_TILE_DV);
        dim3 block(GDN_TILE_DV);
        gated_deltanet_step_kernel<<<grid, block, 0, stream>>>(
            (const half*)q, (const half*)k, (const half*)v,
            a_log, dt, b, (const half*)gate, (half*)state, (half*)out,
            num_heads, d_k, d_v
        );
    }

    void launch_gated_deltanet_chunk(
        const void* q, const void* k, const void* v,
        const float* a_log, const float* dt, const float* b,
        const void* gate, void* state, void* out,
        int seq_len, int num_heads, int d_k, int d_v, cudaStream_t stream
    ) {
        if (seq_len <= 0 || num_heads <= 0 || d_k <= 0 || d_v <= 0) return;
        dim3 grid(num_heads, (d_v + GDN_TILE_DV - 1) / GDN_TILE_DV);
        dim3 block(GDN_TILE_DV);
        gated_deltanet_chunk_kernel<<<grid, block, 0, stream>>>(
            (const half*)q, (const half*)k, (const half*)v,
            a_log, dt, b, (const half*)gate, (half*)state, (half*)out,
            seq_len, num_heads, d_k, d_v
        );
    }
}
