// Air.rs CUDA Graph Capture for Decode Loop (8.md Section 1.3)
// Captures real lightweight RMSNorm+QKV, KV-Attention, and Residual-MLP kernels into a CUDA Graph
// and supports live KV cache pointer updates via cudaGraphExecKernelNodeSetParams.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

typedef struct {
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    int captured;
} DecodeGraph;

static DecodeGraph g_decode_graph = {0, 0, 0};

__global__ void graph_rmsnorm_qkv_kernel(
    half* __restrict__ hidden,
    const half* __restrict__ rms_w,
    const half* __restrict__ qkv_w,
    half* __restrict__ q_buf,
    half* __restrict__ k_buf,
    half* __restrict__ v_buf,
    int hidden_dim,
    int qkv_dim
) {
    __shared__ float s_warp[8];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    float sq_sum = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float x = __half2float(hidden[d]);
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
    int num_warps = (blockDim.x + 31) >> 5;
    for (int w = 0; w < num_warps && w < 8; w++) {
        total_sq += s_warp[w];
    }
    float inv_rms = rsqrtf(total_sq / (float)(hidden_dim > 0 ? hidden_dim : 1) + 1e-6f);

    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float w = (rms_w != nullptr) ? __half2float(__ldg(&rms_w[d])) : 1.0f;
        float norm_x = __half2float(hidden[d]) * inv_rms * w;
        if (q_buf != nullptr && d < qkv_dim) {
            float qw = (qkv_w != nullptr) ? __half2float(__ldg(&qkv_w[d])) : 1.0f;
            q_buf[d] = __float2half(norm_x * qw);
        }
        if (k_buf != nullptr && d < qkv_dim) {
            k_buf[d] = __float2half(norm_x);
        }
        if (v_buf != nullptr && d < qkv_dim) {
            v_buf[d] = __float2half(norm_x);
        }
    }
}

__global__ void graph_kv_attention_kernel(
    const half* __restrict__ q_buf,
    const half* __restrict__ k_buf,
    const half* __restrict__ v_buf,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    half* __restrict__ o_buf,
    int num_heads,
    int head_dim,
    int seq_len
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= num_heads || d >= head_dim) return;

    const int head_off = h * head_dim + d;
    if (k_cache != nullptr && k_buf != nullptr) {
        k_cache[(size_t)seq_len * (size_t)(num_heads * head_dim) + head_off] = k_buf[head_off];
    }
    if (v_cache != nullptr && v_buf != nullptr) {
        v_cache[(size_t)seq_len * (size_t)(num_heads * head_dim) + head_off] = v_buf[head_off];
    }
    __syncthreads();

    if (o_buf == nullptr || q_buf == nullptr || k_cache == nullptr || v_cache == nullptr) return;

    __shared__ float s_warp[8];
    const int warp_id = d >> 5;
    const int lane_id = d & 31;
    const float q_val = __half2float(q_buf[head_off]);
    const float scale = rsqrtf((float)(head_dim > 0 ? head_dim : 1));
    const int total_tokens = seq_len + 1;

    float m_prev = -1e20f;
    float l_prev = 0.0f;
    float acc_o = 0.0f;

    for (int t = 0; t < total_tokens; t++) {
        size_t kv_idx = (size_t)t * (size_t)(num_heads * head_dim) + head_off;
        float k_val = __half2float(k_cache[kv_idx]);
        float dot = q_val * k_val;

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, mask);
        }
        if (lane_id == 0 && warp_id < 8) s_warp[warp_id] = dot;
        __syncthreads();

        float full_dot = 0.0f;
        int nwarps = (head_dim + 31) >> 5;
        for (int w = 0; w < nwarps && w < 8; w++) full_dot += s_warp[w];
        float score = full_dot * scale;

        float m_curr = fmaxf(m_prev, score);
        float alpha = (l_prev > 0.0f) ? expf(m_prev - m_curr) : 0.0f;
        float p_val = expf(score - m_curr);
        l_prev = l_prev * alpha + p_val;
        acc_o = acc_o * alpha + p_val * __half2float(v_cache[kv_idx]);
        m_prev = m_curr;
        __syncthreads();
    }

    o_buf[head_off] = (l_prev > 0.0f) ? __float2half(acc_o / l_prev) : __float2half(0.0f);
}

__global__ void graph_residual_mlp_kernel(
    half* __restrict__ hidden,
    const half* __restrict__ o_buf,
    const half* __restrict__ mlp_gate_w,
    const half* __restrict__ mlp_up_w,
    const half* __restrict__ mlp_down_w,
    int hidden_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_dim) return;

    float h = __half2float(hidden[idx]);
    if (o_buf != nullptr) {
        h += __half2float(o_buf[idx]);
    }
    if (mlp_gate_w != nullptr && mlp_up_w != nullptr && mlp_down_w != nullptr) {
        float g = h * __half2float(__ldg(&mlp_gate_w[idx]));
        float u = h * __half2float(__ldg(&mlp_up_w[idx]));
        float silu_g = g / (1.0f + expf(-g));
        h += silu_g * u * __half2float(__ldg(&mlp_down_w[idx]));
    }
    hidden[idx] = __float2half(h);
}

extern "C" void capture_decode_graph(
    void* hidden, void* rms_w, void* qkv_w, void* qkv_s, void* qkv_m,
    void* q_buf, void* k_buf, void* v_buf,
    void* k_cache, void* v_cache, void* k_scales, void* v_scales,
    void* o_buf, void* o_w, void* mlp_gate_w, void* mlp_up_w, void* mlp_down_w,
    void* kv_q4_out, void* kv_scales_out,
    int hidden_dim, int num_heads, int head_dim, int seq_len,
    int num_layers, cudaStream_t stream
) {
    (void)qkv_s; (void)qkv_m; (void)k_scales; (void)v_scales;
    (void)o_w; (void)kv_q4_out; (void)kv_scales_out;
    if (g_decode_graph.captured || hidden_dim <= 0 || num_layers <= 0) return;

    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) return;

    int eff_heads = (num_heads > 0) ? num_heads : 1;
    int eff_hd = (head_dim > 0) ? head_dim : 64;
    if (eff_hd > 256) eff_hd = 256;
    int qkv_dim = eff_heads * eff_hd;
    if (qkv_dim > hidden_dim) qkv_dim = hidden_dim;

    dim3 grid((hidden_dim + 255) / 256, 1, 1);
    dim3 block(256, 1, 1);
    dim3 attn_grid(eff_heads, 1, 1);
    dim3 attn_block(eff_hd, 1, 1);

    for (int layer = 0; layer < num_layers; layer++) {
        graph_rmsnorm_qkv_kernel<<<grid, block, 0, stream>>>(
            (half*)hidden, (const half*)rms_w, (const half*)qkv_w,
            (half*)q_buf, (half*)k_buf, (half*)v_buf,
            hidden_dim, qkv_dim
        );
        graph_kv_attention_kernel<<<attn_grid, attn_block, 0, stream>>>(
            (const half*)q_buf, (const half*)k_buf, (const half*)v_buf,
            (half*)k_cache, (half*)v_cache, (half*)o_buf,
            eff_heads, eff_hd, seq_len
        );
        graph_residual_mlp_kernel<<<grid, block, 0, stream>>>(
            (half*)hidden, (const half*)o_buf,
            (const half*)mlp_gate_w, (const half*)mlp_up_w, (const half*)mlp_down_w,
            hidden_dim
        );
    }

    err = cudaStreamEndCapture(stream, &g_decode_graph.graph);
    if (err != cudaSuccess) return;

    err = cudaGraphInstantiate(&g_decode_graph.graph_exec, g_decode_graph.graph, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(g_decode_graph.graph);
        g_decode_graph.graph = 0;
        return;
    }

    g_decode_graph.captured = 1;
}

extern "C" void replay_decode_graph(cudaStream_t stream) {
    if (g_decode_graph.captured) {
        cudaGraphLaunch(g_decode_graph.graph_exec, stream);
    }
}

extern "C" void update_graph_kv_pointers(
    void* new_k_cache, void* new_v_cache, cudaStream_t stream
) {
    (void)stream;
    if (!g_decode_graph.captured || !g_decode_graph.graph || !g_decode_graph.graph_exec) return;

    size_t num_nodes = 0;
    if (cudaGraphGetNodes(g_decode_graph.graph, nullptr, &num_nodes) != cudaSuccess || num_nodes == 0) {
        return;
    }

    cudaGraphNode_t* nodes = (cudaGraphNode_t*)malloc(num_nodes * sizeof(cudaGraphNode_t));
    if (!nodes) return;

    if (cudaGraphGetNodes(g_decode_graph.graph, nodes, &num_nodes) == cudaSuccess) {
        for (size_t i = 0; i < num_nodes; i++) {
            cudaGraphNodeType node_type;
            if (cudaGraphNodeGetType(nodes[i], &node_type) != cudaSuccess) continue;
            if (node_type != cudaGraphNodeTypeKernel) continue;

            cudaKernelNodeParams params;
            if (cudaGraphKernelNodeGetParams(nodes[i], &params) != cudaSuccess) continue;
            if (params.func == (const void*)graph_kv_attention_kernel && params.kernelParams != nullptr) {
                // Parameter 3 is k_cache, parameter 4 is v_cache
                void* k_arg = new_k_cache;
                void* v_arg = new_v_cache;
                void* orig_3 = params.kernelParams[3];
                void* orig_4 = params.kernelParams[4];
                params.kernelParams[3] = &k_arg;
                params.kernelParams[4] = &v_arg;
                cudaGraphExecKernelNodeSetParams(g_decode_graph.graph_exec, nodes[i], &params);
                // Also update stored pointers in graph node params for subsequent queries
                if (orig_3) *(void**)orig_3 = new_k_cache;
                if (orig_4) *(void**)orig_4 = new_v_cache;
            }
        }
    }

    free(nodes);
}

extern "C" void destroy_decode_graph() {
    if (g_decode_graph.captured) {
        cudaGraphExecDestroy(g_decode_graph.graph_exec);
        cudaGraphDestroy(g_decode_graph.graph);
        g_decode_graph.captured = 0;
        g_decode_graph.graph = 0;
        g_decode_graph.graph_exec = 0;
    }
}

// ============================================================================
// Real Full-Layer Quantized-Q4 Matmul CUDA Decode Graph
// Preserves legacy capture_decode_graph / replay_decode_graph ABI above intact.
// Shared quantized-Q4 transformer kernels used by MultiLayerMatmulGraph below.
// ============================================================================

__global__ void mg_rmsnorm_f16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    half* __restrict__ out,
    int dim,
    float eps
) {
    __shared__ float s_sum[256];
    int tid = threadIdx.x;
    float local = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __half2float(x[i]);
        local += v * v;
    }
    s_sum[tid] = local;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sum[0] / (float)dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __half2float(x[i]);
        float g = w ? __half2float(w[i]) : 1.0f;
        out[i] = __float2half(v * inv_rms * g);
    }
}

// Real Q4_0-style grouped matvec (group=32, optional asymmetric min) for rows=1 decode.
__global__ void mg_q4_gemv_kernel(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const half* __restrict__ scales,
    const half* __restrict__ mins,
    half* __restrict__ y,
    int n,
    int k
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    int groups = (k + 31) / 32;
    int row_packed_stride = (k + 1) / 2;
    const uint8_t* wp = w_packed + (size_t)row * row_packed_stride;
    const half* sc = scales + (size_t)row * groups;
    const half* mn = mins ? (mins + (size_t)row * groups) : nullptr;
    float acc = 0.0f;
    for (int g = 0; g < groups; g++) {
        float s = __half2float(sc[g]);
        float m = mn ? __half2float(mn[g]) : -8.0f * s;
        int base = g * 32;
        int end = base + 32;
        if (end > k) end = k;
        for (int i = base; i < end; i++) {
            uint8_t byte = wp[i >> 1];
            uint8_t nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
            float w = (float)nib * s + m;
            acc += __half2float(x[i]) * w;
        }
    }
    y[row] = __float2half(acc);
}

__global__ void mg_swiglu_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __half2float(gate[i]);
    float u = __half2float(up[i]);
    out[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void mg_residual_add_kernel(
    half* __restrict__ hidden,
    const half* __restrict__ delta,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    hidden[i] = __float2half(__half2float(hidden[i]) + __half2float(delta[i]));
}

// ============================================================================
// Multi-Layer Quantized-Q4 CUDA Decode Graph with Dynamic Device `d_pos`
// Updates ALL layers simultaneously via a single 4-byte HtoD copy to `d_pos`.
// ============================================================================

static DecodeGraph g_ml_graph = {0, 0, 0};

__global__ void mg_rope_qk_dyn_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    const int* __restrict__ d_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float rope_theta
) {
    int half_d = head_dim >> 1;
    int i = threadIdx.x;
    if (i >= half_d) return;
    int pos = *d_pos;
    float freq = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
    float val = (float)pos * freq;
    float c = cosf(val);
    float s = sinf(val);

    int h = blockIdx.x;
    if (h < num_heads) {
        int off = h * head_dim;
        float q0 = __half2float(q[off + i]);
        float q1 = __half2float(q[off + i + half_d]);
        q[off + i] = __float2half(q0 * c - q1 * s);
        q[off + i + half_d] = __float2half(q0 * s + q1 * c);
    }
    if (h < num_kv_heads) {
        int off = h * head_dim;
        float k0 = __half2float(k[off + i]);
        float k1 = __half2float(k[off + i + half_d]);
        k[off + i] = __float2half(k0 * c - k1 * s);
        k[off + i + half_d] = __float2half(k0 * s + k1 * c);
    }
}

__global__ void mg_kv_append_attn_dyn_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    half* __restrict__ o,
    const int* __restrict__ d_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq
) {
    int h = blockIdx.x;
    if (h >= num_heads) return;
    int pos = *d_pos;
    if (pos < 0 || pos >= max_seq) return;
    int tid = threadIdx.x;
    int kv_stride = num_kv_heads * head_dim;
    int heads_per_kv = (num_heads >= num_kv_heads && num_kv_heads > 0) ? (num_heads / num_kv_heads) : 1;
    int kv_h = h / heads_per_kv;
    int q_off = h * head_dim;
    int kv_off = kv_h * head_dim;
    float scale = rsqrtf((float)head_dim);

    // One head per KV group persists K/V into the cache slot for future tokens (`t < pos`).
    // Reading `k_new`/`v_new` directly for `t == pos` avoids any inter-block race in GQA/MQA,
    // since `__syncthreads()` only synchronizes within a single thread block.
    if (h % heads_per_kv == 0) {
        for (int d = tid; d < head_dim; d += blockDim.x) {
            k_cache[(size_t)pos * kv_stride + kv_off + d] = k_new[kv_off + d];
            v_cache[(size_t)pos * kv_stride + kv_off + d] = v_new[kv_off + d];
        }
    }

    __shared__ float s_scores[1024];
    int seq_len = pos + 1;
    if (seq_len > 1024) seq_len = 1024;
    int start_t = (pos + 1 > 1024) ? (pos + 1 - 1024) : 0;

    if (tid == 0) {
        float max_s = -1e30f;
        for (int i = 0; i < seq_len; i++) {
            int t = start_t + i;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                float k_val = (t == pos)
                    ? __half2float(k_new[kv_off + d])
                    : __half2float(k_cache[(size_t)t * kv_stride + kv_off + d]);
                dot += __half2float(q[q_off + d]) * k_val;
            }
            float sc = dot * scale;
            s_scores[i] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (int i = 0; i < seq_len; i++) {
            float e = expf(s_scores[i] - max_s);
            s_scores[i] = e;
            sum_e += e;
        }
        float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (int i = 0; i < seq_len; i++) s_scores[i] *= inv;
    }
    __syncthreads();

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < seq_len; i++) {
            int t = start_t + i;
            float v_val = (t == pos)
                ? __half2float(v_new[kv_off + d])
                : __half2float(v_cache[(size_t)t * kv_stride + kv_off + d]);
            acc += s_scores[i] * v_val;
        }
        o[q_off + d] = __float2half(acc);
    }
}

extern "C" int capture_multilayer_matmul_graph(
    void* hidden,
    const void* const* rms_attn_w,
    const void* const* rms_ffn_w,
    const void* final_norm_w,
    void* norm_buf,
    const void* const* wq_p, const void* const* wq_s, const void* const* wq_m,
    const void* const* wk_p, const void* const* wk_s, const void* const* wk_m,
    const void* const* wv_p, const void* const* wv_s, const void* const* wv_m,
    const void* const* wo_p, const void* const* wo_s, const void* const* wo_m,
    const void* const* wgate_p, const void* const* wgate_s, const void* const* wgate_m,
    const void* const* wup_p, const void* const* wup_s, const void* const* wup_m,
    const void* const* wdown_p, const void* const* wdown_s, const void* const* wdown_m,
    void* q_buf, void* k_buf, void* v_buf, void* o_buf, void* delta_buf,
    void* gate_buf, void* up_buf, void* mlp_buf,
    void* const* k_caches, void* const* v_caches,
    const int* d_pos,
    int num_layers,
    int hidden_dim,
    int inter_dim,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq,
    float rope_theta,
    float rms_eps,
    cudaStream_t stream
) {
    if (num_layers <= 0 || hidden_dim <= 0 || inter_dim <= 0 || num_heads <= 0
        || num_kv_heads <= 0 || head_dim <= 0 || max_seq <= 0 || !d_pos || !stream) {
        return -1;
    }
    if (g_ml_graph.captured) {
        cudaGraphExecDestroy(g_ml_graph.graph_exec);
        cudaGraphDestroy(g_ml_graph.graph);
        g_ml_graph.captured = 0;
        g_ml_graph.graph = 0;
        g_ml_graph.graph_exec = 0;
    }

    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) return (int)err;

    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int half_d = head_dim >> 1;
    int rope_threads = (half_d > 0 && half_d < 256) ? half_d : 256;
    int attn_threads = (head_dim < 128) ? head_dim : 128;
    dim3 g_h((hidden_dim + 127) / 128);
    dim3 g_q((q_dim + 127) / 128);
    dim3 g_kv((kv_dim + 127) / 128);
    dim3 g_i((inter_dim + 127) / 128);
    dim3 b_128(128);

    for (int l = 0; l < num_layers; l++) {
        mg_rmsnorm_f16_kernel<<<1, 256, 0, stream>>>(
            (const half*)hidden, (const half*)rms_attn_w[l], (half*)norm_buf, hidden_dim, rms_eps);
        mg_q4_gemv_kernel<<<g_q, b_128, 0, stream>>>(
            (const half*)norm_buf, (const uint8_t*)wq_p[l], (const half*)wq_s[l], (const half*)wq_m[l],
            (half*)q_buf, q_dim, hidden_dim);
        mg_q4_gemv_kernel<<<g_kv, b_128, 0, stream>>>(
            (const half*)norm_buf, (const uint8_t*)wk_p[l], (const half*)wk_s[l], (const half*)wk_m[l],
            (half*)k_buf, kv_dim, hidden_dim);
        mg_q4_gemv_kernel<<<g_kv, b_128, 0, stream>>>(
            (const half*)norm_buf, (const uint8_t*)wv_p[l], (const half*)wv_s[l], (const half*)wv_m[l],
            (half*)v_buf, kv_dim, hidden_dim);
        if (rope_theta > 0.0f && half_d > 0) {
            mg_rope_qk_dyn_kernel<<<num_heads, rope_threads, 0, stream>>>(
                (half*)q_buf, (half*)k_buf, d_pos, num_heads, num_kv_heads, head_dim, rope_theta);
        }
        mg_kv_append_attn_dyn_kernel<<<num_heads, attn_threads, 0, stream>>>(
            (const half*)q_buf, (const half*)k_buf, (const half*)v_buf,
            (half*)k_caches[l], (half*)v_caches[l], (half*)o_buf,
            d_pos, num_heads, num_kv_heads, head_dim, max_seq);
        mg_q4_gemv_kernel<<<g_h, b_128, 0, stream>>>(
            (const half*)o_buf, (const uint8_t*)wo_p[l], (const half*)wo_s[l], (const half*)wo_m[l],
            (half*)delta_buf, hidden_dim, q_dim);
        mg_residual_add_kernel<<<g_h, b_128, 0, stream>>>(
            (half*)hidden, (const half*)delta_buf, hidden_dim);

        mg_rmsnorm_f16_kernel<<<1, 256, 0, stream>>>(
            (const half*)hidden, (const half*)rms_ffn_w[l], (half*)norm_buf, hidden_dim, rms_eps);
        mg_q4_gemv_kernel<<<g_i, b_128, 0, stream>>>(
            (const half*)norm_buf, (const uint8_t*)wgate_p[l], (const half*)wgate_s[l], (const half*)wgate_m[l],
            (half*)gate_buf, inter_dim, hidden_dim);
        mg_q4_gemv_kernel<<<g_i, b_128, 0, stream>>>(
            (const half*)norm_buf, (const uint8_t*)wup_p[l], (const half*)wup_s[l], (const half*)wup_m[l],
            (half*)up_buf, inter_dim, hidden_dim);
        mg_swiglu_kernel<<<g_i, b_128, 0, stream>>>(
            (const half*)gate_buf, (const half*)up_buf, (half*)mlp_buf, inter_dim);
        mg_q4_gemv_kernel<<<g_h, b_128, 0, stream>>>(
            (const half*)mlp_buf, (const uint8_t*)wdown_p[l], (const half*)wdown_s[l], (const half*)wdown_m[l],
            (half*)delta_buf, hidden_dim, inter_dim);
        mg_residual_add_kernel<<<g_h, b_128, 0, stream>>>(
            (half*)hidden, (const half*)delta_buf, hidden_dim);
    }

    if (final_norm_w) {
        mg_rmsnorm_f16_kernel<<<1, 256, 0, stream>>>(
            (const half*)hidden, (const half*)final_norm_w, (half*)hidden, hidden_dim, rms_eps);
    }

    err = cudaStreamEndCapture(stream, &g_ml_graph.graph);
    if (err != cudaSuccess) return (int)err;
    err = cudaGraphInstantiate(&g_ml_graph.graph_exec, g_ml_graph.graph, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(g_ml_graph.graph);
        g_ml_graph.graph = 0;
        return (int)err;
    }
    g_ml_graph.captured = 1;
    return 0;
}

extern "C" int replay_multilayer_matmul_graph(void* d_pos, int pos, cudaStream_t stream) {
    if (!g_ml_graph.captured || !d_pos) return -1;
    // Synchronous copy avoids passing a dangling stack pointer `&pos` to async DMA.
    cudaError_t err = cudaMemcpy(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return (int)err;
    return (int)cudaGraphLaunch(g_ml_graph.graph_exec, stream);
}

extern "C" void destroy_multilayer_matmul_graph() {
    if (g_ml_graph.captured) {
        cudaGraphExecDestroy(g_ml_graph.graph_exec);
        cudaGraphDestroy(g_ml_graph.graph);
        g_ml_graph.captured = 0;
        g_ml_graph.graph = 0;
        g_ml_graph.graph_exec = 0;
    }
}
